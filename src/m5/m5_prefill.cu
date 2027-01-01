// Mistral 5 Nano (NemoChonk 95B-A7B) batched prefill kernels + engine.
// New standalone module (see experiments/mistral5/PREFILL_GEMM.md).
#include "m5/m5_prefill.h"
#include "m5/m5_kv_vmm.h"
#include "m5/m5_fast_kv.cuh"
#include "m5/m5_fast_q4t_unrepack.cuh"

#include "m5/m5_quant.h"
#include "m5/m5_host_avx512.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <immintrin.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

namespace m5 {
namespace {

constexpr int kH = 3072;
constexpr int kNG = 24;
constexpr int kKD = 128;
constexpr int kVD = 64;
constexpr int kR = 3;
constexpr int kQDim = kNG * kKD;             // 3072
constexpr int kKDim = kNG * kR * kKD;        // 9216
constexpr int kVDim = kNG * kR * kVD;        // 4608
constexpr int kGDim = kNG * kVD;             // 1536
constexpr int kConvCh = kQDim + kKDim + kVDim;  // 16896
constexpr int kQHeads = 16;
constexpr int kHeadDim = 256;
constexpr int kKVDim = 2 * kHeadDim;         // 512
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxTopK = 2048;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kLatent = 768;
constexpr int kExpertHidden = 4096;
constexpr int kDenseFFN = 12288;
constexpr int kGdnAttnIn = kH;               // GDP projection input dim
constexpr int kGdnProjOut = kQDim + kKDim + kVDim + kGDim;  // 18432

#define M5PF_TRY(expr)                                                                   \
    do {                                                                                 \
        cudaError_t m5pf_err_ = (expr);                                                  \
        if (m5pf_err_ != cudaSuccess)                                                    \
            throw std::runtime_error(std::string(#expr " failed: ") +                    \
                                     cudaGetErrorString(m5pf_err_));                     \
    } while (0)

// Advise transparent huge pages on host expert mappings/buffers so CPU
// AVX-512 access and PCIe zero-copy reads see 2 MiB TLB entries instead of
// 4 KiB pages. Best-effort (failures are ignored).
static inline void pf_advise_huge(const void* p, size_t len) {
    if (!p || len == 0) return;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(4095);
    const uintptr_t b = (reinterpret_cast<uintptr_t>(p) + len + 4095) & ~uintptr_t(4095);
    if (b > a) (void)madvise(reinterpret_cast<void*>(a), b - a, MADV_HUGEPAGE);
}

// AVX2 BF16 row -> F32 conversion (host embed staging; 16 elements/iter).
__attribute__((target("avx2"))) static inline void pf_bf16_row_to_f32(const uint8_t* src,
                                                                     float* dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 2 * i));
        const __m256i lo = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(v));
        const __m256i hi = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1));
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(lo, 16)));
        _mm256_storeu_ps(dst + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(hi, 16)));
    }
    for (; i < n; ++i) dst[i] = bf16_to_f32(ld_u16(src + 2 * i));
}

// ---------------------------------------------------------------------------
// Quant codebooks in device memory (unique symbol names, independent of
// m5_gpu.cu so both TUs can link together).
// ---------------------------------------------------------------------------
__device__ uint64_t m5pf_iq2xxs_grid[256];
__device__ uint64_t m5pf_iq2xs_grid[512];
__device__ uint64_t m5pf_iq2s_grid[1024];
__device__ uint32_t m5pf_iq3xxs_grid[256];
__device__ uint32_t m5pf_iq3s_grid[512];
__device__ uint8_t m5pf_ksigns_iq2xs[128];
__device__ int8_t m5pf_kvalues_iq4nl[16];

__device__ __forceinline__ float pf_fp16_ld(const uint8_t* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return __half2float(__ushort_as_half(u));
}
__device__ __forceinline__ float pf_sgn_bit(uint32_t signs, int bit) {
    return (signs & (1u << bit)) ? -1.f : 1.f;
}
__device__ __forceinline__ float pf_clamp_relu2(float x) {
    float c = 16.0f * tanhf(x / 16.0f);
    if (c < 0.0f) c = 0.0f;
    return c * c;
}
__device__ __forceinline__ float pf_silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float pf_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float pf_softplus(float x) {
    return x > 20.f ? x : (x < -20.f ? expf(x) : log1pf(expf(x)));
}

template <int TYPE>
struct PfBlockInfo;
template <>
struct PfBlockInfo<T_Q8_0> { static constexpr int kElems = 32; static constexpr int kBytes = 34; static constexpr int kChunk = 1; };
template <>
struct PfBlockInfo<T_Q4_K> { static constexpr int kElems = 256; static constexpr int kBytes = 144; static constexpr int kChunk = 8; };
template <>
struct PfBlockInfo<T_IQ2_XXS> { static constexpr int kElems = 256; static constexpr int kBytes = 66; static constexpr int kChunk = 8; };
template <>
struct PfBlockInfo<T_IQ2_XS> { static constexpr int kElems = 256; static constexpr int kBytes = 74; static constexpr int kChunk = 8; };
template <>
struct PfBlockInfo<T_IQ2_S> { static constexpr int kElems = 256; static constexpr int kBytes = 82; static constexpr int kChunk = 8; };
template <>
struct PfBlockInfo<T_IQ3_XXS> { static constexpr int kElems = 256; static constexpr int kBytes = 98; static constexpr int kChunk = 8; };
template <>
struct PfBlockInfo<T_IQ3_S> { static constexpr int kElems = 256; static constexpr int kBytes = 110; static constexpr int kChunk = 8; };
template <>
struct PfBlockInfo<T_IQ4_XS> { static constexpr int kElems = 256; static constexpr int kBytes = 136; static constexpr int kChunk = 8; };

// Exact GGUF block decode (matches src/m5/m5_quant.cpp dequant_row).
template <int TYPE>
__device__ __forceinline__ void pf_decode_lane(const uint8_t* p, int lane, float* out);

template <>
__device__ __forceinline__ void pf_decode_lane<T_Q8_0>(const uint8_t* p, int lane, float* out) {
    out[0] = pf_fp16_ld(p) * float(int8_t(p[2 + lane]));
}

template <>
__device__ __forceinline__ void pf_decode_lane<T_Q4_K>(const uint8_t* p, int lane, float* out) {
    const float d = pf_fp16_ld(p);
    const float dmin = pf_fp16_ld(p + 2);
    const uint8_t* sc = p + 4;
    const uint8_t* qs = p + 16;
    const int sb = lane >> 2;
    const int off = (lane & 3) * 8;
    const uint32_t hi = uint32_t(sb >= 4);
    const uint32_t mhi = uint32_t(-int32_t(hi));
    const uint32_t ba = sc[sb & 3];
    const uint32_t bb = sc[sb + 4];
    const uint32_t bc = sc[sb];
    const uint32_t d_lo = ba & 63u;
    const uint32_t d_hi = (bb & 0xFu) | ((ba >> 6) << 4);
    const uint32_t m_lo = bb & 63u;
    const uint32_t m_hi = (bb >> 4) | ((bc >> 6) << 4);
    const uint32_t d_scale = (d_lo & ~mhi) | (d_hi & mhi);
    const uint32_t m_ = (m_lo & ~mhi) | (m_hi & mhi);
    const float d1 = d * float(d_scale);
    const float m1 = dmin * float(m_);
    uint64_t q8;
    memcpy(&q8, qs + (sb >> 1) * 32 + off, 8);
    const uint32_t w0 = uint32_t(q8), w1 = uint32_t(q8 >> 32);
    const uint32_t shiftb = 4u * uint32_t(sb & 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t v0 = (w0 >> (8 * j + shiftb)) & 0xFu;
        const uint32_t v1 = (w1 >> (8 * j + shiftb)) & 0xFu;
        out[j] = d1 * float(v0) - m1;
        out[j + 4] = d1 * float(v1) - m1;
    }
}

template <>
__device__ __forceinline__ void pf_decode_lane<T_IQ2_XXS>(const uint8_t* p, int lane, float* out) {
    const float d = pf_fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* aux8 = p + 2 + 8 * ib32;
    const uint8_t idx = aux8[l];
    uint16_t a0, a1;
    memcpy(&a0, aux8 + 4, 2);
    memcpy(&a1, aux8 + 6, 2);
    const uint32_t aux1 = uint32_t(a0) | (uint32_t(a1) << 16);
    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
    const uint32_t signs = __ldg(&m5pf_ksigns_iq2xs[(aux1 >> (7 * l)) & 127]);
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&m5pf_iq2xxs_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g0 >> (8 * j)) & 0xff) * pf_sgn_bit(signs, j);
        out[j + 4] = db * float((g1 >> (8 * j)) & 0xff) * pf_sgn_bit(signs, j + 4);
    }
}

template <>
__device__ __forceinline__ void pf_decode_lane<T_IQ2_XS>(const uint8_t* p, int lane, float* out) {
    const float d = pf_fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t qs16;
    memcpy(&qs16, p + 2 + 2 * lane, 2);
    const int idx = int(qs16 & 511u);
    const uint32_t sidx = uint32_t(qs16) >> 9;
    const uint8_t sc = p[66 + ib32];
    const float dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = sidx | ((__popc(sidx) & 1u) << 7);
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&m5pf_iq2xs_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = dl * float((g0 >> (8 * j)) & 0xff) * pf_sgn_bit(sgn, j);
        out[j + 4] = dl * float((g1 >> (8 * j)) & 0xff) * pf_sgn_bit(sgn, j + 4);
    }
}

template <>
__device__ __forceinline__ void pf_decode_lane<T_IQ2_S>(const uint8_t* p, int lane, float* out) {
    const float d = pf_fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* scales = p + 74;
    const uint8_t* signs = qs + 32;
    const int idx = int(qs[4 * ib32 + l]) | ((int(qh[ib32]) << (8 - 2 * l)) & 0x300);
    const uint8_t sc = scales[ib32];
    const float dl = d * (0.5f + float((l < 2) ? (sc & 0xf) : (sc >> 4))) * 0.25f;
    const uint32_t sgn = signs[4 * ib32 + l];
    const uint32_t* gp = reinterpret_cast<const uint32_t*>(&m5pf_iq2s_grid[idx]);
    const uint32_t g0 = __ldg(gp);
    const uint32_t g1 = __ldg(gp + 1);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = dl * float((g0 >> (8 * j)) & 0xff) * pf_sgn_bit(sgn, j);
        out[j + 4] = dl * float((g1 >> (8 * j)) & 0xff) * pf_sgn_bit(sgn, j + 4);
    }
}

template <>
__device__ __forceinline__ void pf_decode_lane<T_IQ3_XXS>(const uint8_t* p, int lane, float* out) {
    const float d = pf_fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    uint16_t a0, a1;
    memcpy(&a0, p + 66 + 4 * ib32, 2);
    memcpy(&a1, p + 68 + 4 * ib32, 2);
    const uint32_t aux = uint32_t(a0) | (uint32_t(a1) << 16);
    const float db = d * (0.5f + float(aux >> 28)) * 0.5f;
    const uint32_t signs = __ldg(&m5pf_ksigns_iq2xs[(aux >> (7 * l)) & 127]);
    const uint8_t* qs = p + 2 + 8 * ib32;
    const uint32_t g1 = __ldg(&m5pf_iq3xxs_grid[qs[2 * l]]);
    const uint32_t g2 = __ldg(&m5pf_iq3xxs_grid[qs[2 * l + 1]]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g1 >> (8 * j)) & 0xff) * pf_sgn_bit(signs, j);
        out[j + 4] = db * float((g2 >> (8 * j)) & 0xff) * pf_sgn_bit(signs, j + 4);
    }
}

template <>
__device__ __forceinline__ void pf_decode_lane<T_IQ3_S>(const uint8_t* p, int lane, float* out) {
    const float d = pf_fp16_ld(p);
    const int ib32 = lane >> 2;
    const int l = lane & 3;
    const uint8_t* qs = p + 2;
    const uint8_t* qh = p + 66;
    const uint8_t* signs = p + 74;
    const uint8_t* scales = p + 106;
    uint16_t q01;
    memcpy(&q01, qs + 2 * lane, 2);
    const uint8_t q0 = uint8_t(q01 & 0xFF), q1 = uint8_t(q01 >> 8);
    const int qhval = qh[ib32];
    const uint8_t sgn = signs[lane];
    const uint8_t sc = scales[ib32 >> 1];
    const int sel = (ib32 & 1) ? (sc >> 4) : (sc & 0xf);
    const float db = d * float(1 + 2 * sel);
    const uint32_t g1 = __ldg(&m5pf_iq3s_grid[int(q0) | ((qhval << (8 - 2 * l)) & 256)]);
    const uint32_t g2 = __ldg(&m5pf_iq3s_grid[int(q1) | ((qhval << (7 - 2 * l)) & 256)]);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out[j] = db * float((g1 >> (8 * j)) & 0xff) * pf_sgn_bit(sgn, j);
        out[j + 4] = db * float((g2 >> (8 * j)) & 0xff) * pf_sgn_bit(sgn, j + 4);
    }
}

template <>
__device__ __forceinline__ void pf_decode_lane<T_IQ4_XS>(const uint8_t* p, int lane, float* out) {
    const float d = pf_fp16_ld(p);
    const uint16_t sh = uint16_t(p[2]) | (uint16_t(p[3]) << 8);
    const uint8_t* sl = p + 4;
    const int ib = lane >> 2;
    const int off = (lane & 3) * 8;
    const int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const float dl = d * float(ls - 32);
    const uint8_t* qs = p + 8 + ib * 16 + (off & 8);
    const int hi = (off >= 16) ? 1 : 0;
    uint64_t q8;
    memcpy(&q8, qs, 8);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const uint32_t b = uint32_t(q8 >> (8 * k)) & 0xFFu;
        const int nib = hi ? int(b >> 4) : int(b & 0xF);
        out[k] = dl * float(__ldg(&m5pf_kvalues_iq4nl[nib]));
    }
}

void pf_init_tables() {
    static std::once_flag once;
    std::call_once(once, [] {
        M5PF_TRY(cudaMemcpyToSymbol(m5pf_iq2xxs_grid, iq2xxs_grid, sizeof(iq2xxs_grid)));
        M5PF_TRY(cudaMemcpyToSymbol(m5pf_iq2xs_grid, iq2xs_grid, sizeof(iq2xs_grid)));
        M5PF_TRY(cudaMemcpyToSymbol(m5pf_iq2s_grid, iq2s_grid, sizeof(iq2s_grid)));
        M5PF_TRY(cudaMemcpyToSymbol(m5pf_iq3xxs_grid, iq3xxs_grid, sizeof(iq3xxs_grid)));
        M5PF_TRY(cudaMemcpyToSymbol(m5pf_iq3s_grid, iq3s_grid, sizeof(iq3s_grid)));
        M5PF_TRY(cudaMemcpyToSymbol(m5pf_ksigns_iq2xs, ksigns_iq2xs, sizeof(ksigns_iq2xs)));
        M5PF_TRY(cudaMemcpyToSymbol(m5pf_kvalues_iq4nl, kvalues_iq4nl, sizeof(kvalues_iq4nl)));
    });
}

// ---------------------------------------------------------------------------
// Dense dequant -> FP16 scratch kernels
// ---------------------------------------------------------------------------
template <int TYPE>
__global__ void __launch_bounds__(256) dequant_to_f16_256_kernel(
    const uint8_t* __restrict__ src, uint64_t row_bytes, int64_t nb, int64_t N,
    uint16_t* __restrict__ dst, int64_t K) {
    constexpr int BB = PfBlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t task = int64_t(blockIdx.x) * 8 + warp;
    const int64_t total = N * nb;
    if (task >= total) return;
    const int64_t r = task / nb;
    const int64_t b = task - r * nb;
    float v[8];
    pf_decode_lane<TYPE>(src + uint64_t(r) * row_bytes + uint64_t(b) * BB, lane, v);
    uint4 out;
    const __half2 h0 = __floats2half2_rn(v[0], v[1]);
    const __half2 h1 = __floats2half2_rn(v[2], v[3]);
    const __half2 h2 = __floats2half2_rn(v[4], v[5]);
    const __half2 h3 = __floats2half2_rn(v[6], v[7]);
    out.x = *reinterpret_cast<const uint32_t*>(&h0);
    out.y = *reinterpret_cast<const uint32_t*>(&h1);
    out.z = *reinterpret_cast<const uint32_t*>(&h2);
    out.w = *reinterpret_cast<const uint32_t*>(&h3);
    uint16_t* d = dst + r * K + b * 256 + lane * 8;
    *reinterpret_cast<uint4*>(d) = out;
}

template <int TYPE>
__global__ void __launch_bounds__(256) dequant_to_f16_q8_kernel(
    const uint8_t* __restrict__ src, uint64_t row_bytes, int64_t nb, int64_t N,
    uint16_t* __restrict__ dst, int64_t K) {
    constexpr int BB = PfBlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t task = int64_t(blockIdx.x) * 8 + warp;
    const int64_t total = N * nb;
    if (task >= total) return;
    const int64_t r = task / nb;
    const int64_t b = task - r * nb;
    float v[1];
    pf_decode_lane<TYPE>(src + uint64_t(r) * row_bytes + uint64_t(b) * BB, lane, v);
    dst[r * K + b * 32 + lane] = __half_as_ushort(__float2half(v[0]));
}

__global__ void __launch_bounds__(256) convert_dense_to_f16_kernel(
    const void* __restrict__ src, int type, size_t n, uint16_t* __restrict__ dst) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v;
    if (type == T_F32) {
        v = reinterpret_cast<const float*>(src)[i];
    } else if (type == T_F16) {
        dst[i] = reinterpret_cast<const uint16_t*>(src)[i];
        return;
    } else {
        v = __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(src)[i]) << 16);
    }
    dst[i] = __half_as_ushort(__float2half(v));
}

void dequant_mat_to_f16(uint32_t type, const void* src, int64_t K, int64_t N,
                        uint64_t row_bytes, uint16_t* dst, cudaStream_t stream = 0) {
    switch (type) {
        case T_Q8_0: {
            const int64_t nb = K / 32;
            const int64_t total = N * nb;
            dequant_to_f16_q8_kernel<T_Q8_0>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_Q4_K: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_to_f16_256_kernel<T_Q4_K>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_IQ2_XXS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_to_f16_256_kernel<T_IQ2_XXS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_IQ2_XS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_to_f16_256_kernel<T_IQ2_XS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_IQ2_S: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_to_f16_256_kernel<T_IQ2_S>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_IQ3_XXS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_to_f16_256_kernel<T_IQ3_XXS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_IQ3_S: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_to_f16_256_kernel<T_IQ3_S>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_IQ4_XS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_to_f16_256_kernel<T_IQ4_XS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst, K);
            break;
        }
        case T_F32:
        case T_F16:
        case T_BF16: {
            const size_t n = size_t(K) * size_t(N);
            convert_dense_to_f16_kernel<<<int((n + 255) / 256), 256, 0, stream>>>(
                src, int(type), n, dst);
            break;
        }
        default:
            throw std::runtime_error("dequant_mat_to_f16: unsupported type " +
                                     std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// High-precision (split hi+lo f16) dequant and activation conversion helpers.
// f16 GEMM with split operands gives ~22-bit effective precision: split-3
// (Wh*Xh + Wh*Xl + Wl*Xh) for diagnostic / sensitive paths.
// ---------------------------------------------------------------------------
template <int TYPE>
__global__ void __launch_bounds__(256) dequant_split_256_kernel(
    const uint8_t* __restrict__ src, uint64_t row_bytes, int64_t nb, int64_t N,
    uint16_t* __restrict__ dst_hi, uint16_t* __restrict__ dst_lo, int64_t K) {
    constexpr int BB = PfBlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t task = int64_t(blockIdx.x) * 8 + warp;
    const int64_t total = N * nb;
    if (task >= total) return;
    const int64_t r = task / nb;
    const int64_t b = task - r * nb;
    float v[8];
    pf_decode_lane<TYPE>(src + uint64_t(r) * row_bytes + uint64_t(b) * BB, lane, v);
    const size_t off = size_t(r) * size_t(K) + size_t(b) * 256 + size_t(lane) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const __half h = __float2half(v[i]);
        dst_hi[off + i] = __half_as_ushort(h);
        dst_lo[off + i] = __half_as_ushort(__float2half(v[i] - __half2float(h)));
    }
}

template <int TYPE>
__global__ void __launch_bounds__(256) dequant_split_q8_kernel(
    const uint8_t* __restrict__ src, uint64_t row_bytes, int64_t nb, int64_t N,
    uint16_t* __restrict__ dst_hi, uint16_t* __restrict__ dst_lo, int64_t K) {
    constexpr int BB = PfBlockInfo<TYPE>::kBytes;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t task = int64_t(blockIdx.x) * 8 + warp;
    const int64_t total = N * nb;
    if (task >= total) return;
    const int64_t r = task / nb;
    const int64_t b = task - r * nb;
    float v[1];
    pf_decode_lane<TYPE>(src + uint64_t(r) * row_bytes + uint64_t(b) * BB, lane, v);
    const __half h = __float2half(v[0]);
    const size_t off = size_t(r) * size_t(K) + size_t(b) * 32 + size_t(lane);
    dst_hi[off] = __half_as_ushort(h);
    dst_lo[off] = __half_as_ushort(__float2half(v[0] - __half2float(h)));
}

__global__ void __launch_bounds__(256) convert_split_kernel(
    const float* __restrict__ x, uint16_t* __restrict__ hi, uint16_t* __restrict__ lo,
    size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    const __half h = __float2half(v);
    hi[i] = __half_as_ushort(h);
    lo[i] = __half_as_ushort(__float2half(v - __half2float(h)));
}

__global__ void __launch_bounds__(256) clamp_copy_f32_kernel(
    const float* __restrict__ src, float* __restrict__ dst, size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = pf_clamp_relu2(src[i]);
}

template <int MODE>
__global__ void __launch_bounds__(256) convert_split_src_kernel(
    const void* __restrict__ src, uint16_t* __restrict__ hi, uint16_t* __restrict__ lo,
    size_t n) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v;
    if constexpr (MODE == 0) {
        v = reinterpret_cast<const float*>(src)[i];
    } else if constexpr (MODE == 1) {
        v = __half2float(*reinterpret_cast<const __half*>(
            &reinterpret_cast<const uint16_t*>(src)[i]));
    } else {
        v = __uint_as_float(uint32_t(reinterpret_cast<const uint16_t*>(src)[i]) << 16);
    }
    const __half h = __float2half(v);
    hi[i] = __half_as_ushort(h);
    lo[i] = __half_as_ushort(__float2half(v - __half2float(h)));
}

void dequant_mat_split_to_f16(uint32_t type, const void* src, int64_t K, int64_t N,
                              uint64_t row_bytes, uint16_t* dst_hi, uint16_t* dst_lo,
                              cudaStream_t stream = 0) {
    switch (type) {
        case T_Q8_0: {
            const int64_t nb = K / 32;
            const int64_t total = N * nb;
            dequant_split_q8_kernel<T_Q8_0>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_Q4_K: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_split_256_kernel<T_Q4_K>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_IQ2_XXS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_split_256_kernel<T_IQ2_XXS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_IQ2_XS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_split_256_kernel<T_IQ2_XS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_IQ2_S: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_split_256_kernel<T_IQ2_S>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_IQ3_XXS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_split_256_kernel<T_IQ3_XXS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_IQ3_S: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_split_256_kernel<T_IQ3_S>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_IQ4_XS: {
            const int64_t nb = K / 256;
            const int64_t total = N * nb;
            dequant_split_256_kernel<T_IQ4_XS>
                <<<int((total + 7) / 8), 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(src), row_bytes, nb, N, dst_hi,
                    dst_lo, K);
            break;
        }
        case T_F32:
        case T_F16:
        case T_BF16: {
            const size_t n = size_t(K) * size_t(N);
            const int grid = int((n + 255) / 256);
            if (type == T_F32)
                convert_split_src_kernel<0><<<grid, 256, 0, stream>>>(src, dst_hi, dst_lo, n);
            else if (type == T_F16)
                convert_split_src_kernel<1><<<grid, 256, 0, stream>>>(src, dst_hi, dst_lo, n);
            else
                convert_split_src_kernel<2><<<grid, 256, 0, stream>>>(src, dst_hi, dst_lo, n);
            break;
        }
        default:
            throw std::runtime_error("dequant_mat_split_to_f16: unsupported type " +
                                     std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// Expert weight repacking: original row-major [N rows][K cols] quant blocks
// -> chunked layout [N/64 row-tiles][K/256 blocks][64 rows][block bytes]
// so each (row-tile, k-block) chunk is contiguous for coalesced host reads.
// ---------------------------------------------------------------------------
template <int BB>
void repack_expert_tensor_bb(const uint8_t* src, uint8_t* dst, int N, int nb) {
    const int row_bytes = nb * BB;
    const int chunk_bytes = 64 * BB;
    for (int rowt = 0; rowt < N / 64; ++rowt) {
        for (int kb = 0; kb < nb; ++kb) {
            uint8_t* dp = dst + (size_t(rowt) * size_t(nb) + size_t(kb)) * size_t(chunk_bytes);
            const uint8_t* sp = src + size_t(rowt * 64) * size_t(row_bytes) +
                                size_t(kb) * size_t(BB);
            for (int r = 0; r < 64; ++r) {
                std::memcpy(dp + size_t(r) * size_t(BB), sp, BB);
                sp += row_bytes;
            }
        }
    }
}

void repack_expert_tensor(uint32_t type, const uint8_t* src, uint8_t* dst, int N, int nb) {
    switch (type) {
        case T_IQ2_XXS: repack_expert_tensor_bb<66>(src, dst, N, nb); break;
        case T_IQ2_XS: repack_expert_tensor_bb<74>(src, dst, N, nb); break;
        case T_IQ2_S: repack_expert_tensor_bb<82>(src, dst, N, nb); break;
        case T_IQ3_XXS: repack_expert_tensor_bb<98>(src, dst, N, nb); break;
        case T_IQ3_S: repack_expert_tensor_bb<110>(src, dst, N, nb); break;
        default:
            throw std::runtime_error("repack_expert_tensor: unsupported type " +
                                     std::to_string(type));
    }
}

// ---------------------------------------------------------------------------
// FP32 -> FP16 activation conversion
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) f32_to_f16_kernel(const float4* __restrict__ x,
                                                         uint2* __restrict__ y, size_t n4) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = x[i];
    const __half2 a = __floats2half2_rn(v.x, v.y);
    const __half2 b = __floats2half2_rn(v.z, v.w);
    uint2 o;
    o.x = *reinterpret_cast<const uint32_t*>(&a);
    o.y = *reinterpret_cast<const uint32_t*>(&b);
    y[i] = o;
}

void convert_f32_to_f16(const float* x, uint16_t* y, size_t n, cudaStream_t stream = 0) {
    // Callers pass sizes that are multiples of 4 (all model dimensions).
    const size_t n4 = n / 4;
    if (n4 > 0)
        f32_to_f16_kernel<<<int((n4 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(y), n4);
}

// ---------------------------------------------------------------------------
// F16 tensor-core GEMM: Y[M x O] = X_f16[M x K] @ W_f16[O x K]^T
// CTA tile BM(output rows)=64 x BN(tokens)=32, BK=64, 3-stage cp.async ring.
// Requires O % 64 == 0, K % 64 == 0 (all model dense matrices satisfy this).
// EPI: 0 = f32 direct, 1 = f16 direct, 2 = clamp_relu2 -> f16,
//      3 = clamp_relu2 -> f32, 4 = f32 direct + add_src[M x O]
// ---------------------------------------------------------------------------
__device__ __forceinline__ void pf_cp_async_16(void* smem_dst, const void* gmem_src) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}
__device__ __forceinline__ void pf_cp_async_16_zfill(void* smem_dst, const void* gmem_src,
                                                     int src_bytes) {
    const unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s),
                 "l"(gmem_src), "r"(src_bytes));
}
__device__ __forceinline__ void pf_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void pf_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void pf_mma_m16n8k16(float c[4], const uint32_t a[4],
                                                uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void pf_ldmatrix_x4(uint32_t r[4], const void* smem_ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(smem_ptr));
    // Volatile: ldmatrix reads shared memory and must not be hoisted out of
    // loops or reordered across smem stores / barriers by the compiler
    // (non-volatile asm caused stale/garbage reads in TC attention).
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

// Wave M5-2 prefill kernels (included inside the anonymous namespace; headers
// use the cp.async / mma / ldmatrix helpers defined above).
#include "m5/m5_prefill_tc_attn.cuh"
#include "m5/m5_prefill_gdn_chunk.cuh"
#include "m5/m5_prefill_gemm_v5.cuh"
#include "m5/m5_prefill_gemm_v4.cuh"

// Fast-path enable flags (set by M5Prefill::Impl::init_structure).
bool g_pf_gemm_v4 = true;
bool g_pf_gemm_v5 = true;
bool g_pf_tc_attn = true;
bool g_pf_tc_idx = true;
bool g_pf_gdn_chunk = true;
bool g_pf_async_exp = true;
bool g_pf_cpu_exp = true;
bool g_pf_cpu_avx512 = false;

// F16 GEMM v3 (ldmatrix, 2-CTA/SM): BM=128 output rows x BN=128 tokens x
// BK=32, 8 warps. Each warp computes 32 output rows (two m16 tiles) x 64
// tokens (8 n8 tiles) = 64 accumulators/thread. 2-stage cp.async into padded
// smem rows (stride 20 u32; bank-conflict free for ldmatrix). Measured
// 44.4 TFLOPS on 9216x3072x4096 (~68% of mma.sync peak at locked clock).
constexpr int kFgBM = 128;
constexpr int kFgBN = 128;
constexpr int kFgBK = 32;
constexpr int kFgStride = 20;  // uint32 per row (32 halfs + 4 pad, 16B aligned)
constexpr int kFgABytes = kFgBM * kFgStride * 4;
constexpr int kFgBBytes = kFgBN * kFgStride * 4;
constexpr int kFgOutBytes = 8 * 8 * 16 * 4;
constexpr int kFgSmemBytes = 2 * (kFgABytes + kFgBBytes) + kFgOutBytes;

template <int EPI, bool SWAP = false>
__global__ void __launch_bounds__(256, 2) f16_gemm_kernel(
    const uint16_t* __restrict__ W, int O, const uint16_t* __restrict__ X, int M, int K,
    void* __restrict__ Y, const float* __restrict__ add_src) {
    extern __shared__ __align__(16) uint8_t smem_gemm[];
    const int o0 = int(SWAP ? blockIdx.y : blockIdx.x) * kFgBM;
    const int m0 = int(SWAP ? blockIdx.x : blockIdx.y) * kFgBN;
    if (o0 >= O || m0 >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mg = warp >> 1;  // 0..3: 32-row group
    const int ng = warp & 1;   // 0..1: 64-token group
    const int nbk = K / kFgBK;
    auto raw_a = [&](int stage) {
        return reinterpret_cast<uint32_t*>(smem_gemm + stage * kFgABytes);
    };
    auto raw_b = [&](int stage) {
        return reinterpret_cast<uint32_t*>(smem_gemm + 2 * kFgABytes +
                                          stage * kFgBBytes);
    };
    auto issue = [&](int kb, int stage) {
        uint32_t* sa = raw_a(stage);
        uint32_t* sb = raw_b(stage);
        // A: 128 rows x 4 chunks of 16B = 512 chunks (2/thread).
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            const int grow = o0 + row;
            const void* src = W + size_t(grow) * size_t(K) + size_t(kb) * kFgBK + ch * 8;
            if (grow < O)
                pf_cp_async_16(sa + row * kFgStride + ch * 4, src);
            else
                pf_cp_async_16_zfill(sa + row * kFgStride + ch * 4, src, 0);
        }
        // B: 128 tokens x 4 chunks of 16B (2/thread).
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            const int tok = c >> 2;
            const int ch = c & 3;
            const int gtok = m0 + tok;
            const void* src = gtok < M
                ? reinterpret_cast<const void*>(X + size_t(gtok) * size_t(K) +
                                                size_t(kb) * kFgBK + ch * 8)
                : reinterpret_cast<const void*>(X);
            if (gtok < M)
                pf_cp_async_16(sb + tok * kFgStride + ch * 4, src);
            else
                pf_cp_async_16_zfill(sb + tok * kFgStride + ch * 4, src, 0);
        }
    };
    issue(0, 0);
    pf_cp_async_commit();
    float acc[2][8][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][nt][q] = 0.f;
    const int ld_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_col = ((lane >> 4) & 1) * 4;
    const int b_tok_off = (lane & 7) + (((lane >> 3) >> 1) & 1) * 8;
    const int b_koff = ((lane >> 3) & 1) * 4;
    for (int kb = 0; kb < nbk; ++kb) {
        const int stage = kb & 1;
        if (kb + 1 < nbk) {
            issue(kb + 1, stage ^ 1);
            pf_cp_async_commit();
            pf_cp_async_wait<1>();
        } else {
            pf_cp_async_wait<0>();
        }
        __syncthreads();
        const uint32_t* sa = raw_a(stage);
        const uint32_t* sb = raw_b(stage);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a0[4], a1[4];
            pf_ldmatrix_x4(a0, sa + (mg * 32 + ld_row) * kFgStride + s * 8 + ld_col);
            pf_ldmatrix_x4(a1, sa + (mg * 32 + 16 + ld_row) * kFgStride + s * 8 + ld_col);
            uint32_t b[4][4];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int nt0 = pair * 2;
                pf_ldmatrix_x4(b[pair], sb + (ng * 64 + nt0 * 8 + b_tok_off) * kFgStride +
                                               s * 8 + b_koff);
            }
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                const int nt0 = pair * 2;
                pf_mma_m16n8k16(acc[0][nt0], a0, b[pair][0], b[pair][1]);
                pf_mma_m16n8k16(acc[0][nt0 + 1], a0, b[pair][2], b[pair][3]);
                pf_mma_m16n8k16(acc[1][nt0], a1, b[pair][0], b[pair][1]);
                pf_mma_m16n8k16(acc[1][nt0 + 1], a1, b[pair][2], b[pair][3]);
            }
        }
        __syncthreads();
    }
    // Epilogue via per-warp transpose buffer [8 tokens][16 rows] f32, twice
    // (one for each 16-row m-tile).
    float* ob = reinterpret_cast<float*>(smem_gemm + 2 * (kFgABytes + kFgBBytes)) +
                size_t(warp) * 128;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int g = lane >> 2;
            const int t4 = lane & 3;
            ob[(2 * t4) * 16 + g] = acc[mt][nt][0];
            ob[(2 * t4 + 1) * 16 + g] = acc[mt][nt][1];
            ob[(2 * t4) * 16 + g + 8] = acc[mt][nt][2];
            ob[(2 * t4 + 1) * 16 + g + 8] = acc[mt][nt][3];
            __syncwarp();
            const int tl = lane >> 2;
            const int roff = (lane & 3) * 4;
            const int tok = m0 + ng * 64 + nt * 8 + tl;
            if (tok < M) {
                const int gr = o0 + mg * 32 + mt * 16 + roff;
                float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                if constexpr (EPI == 2 || EPI == 3) {
                    v.x = pf_clamp_relu2(v.x);
                    v.y = pf_clamp_relu2(v.y);
                    v.z = pf_clamp_relu2(v.z);
                    v.w = pf_clamp_relu2(v.w);
                }
                if constexpr (EPI == 4) {
                    const float4 a = *reinterpret_cast<const float4*>(
                        add_src + size_t(tok) * size_t(O) + size_t(gr));
                    v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
                }
                if constexpr (EPI == 0 || EPI == 3 || EPI == 4) {
                    *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y) +
                                               size_t(tok) * size_t(O) + size_t(gr)) = v;
                } else {
                    const __half2 h0 = __floats2half2_rn(v.x, v.y);
                    const __half2 h1 = __floats2half2_rn(v.z, v.w);
                    uint2 o;
                    o.x = *reinterpret_cast<const uint32_t*>(&h0);
                    o.y = *reinterpret_cast<const uint32_t*>(&h1);
                    *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(Y) +
                                              size_t(tok) * size_t(O) + size_t(gr)) = o;
                }
            }
            __syncwarp();
        }
    }
}

template <int EPI, bool SWAP = false>
void f16_gemm_launch_epi(const uint16_t* W, int O, const uint16_t* X, int M, int K,
                         void* Y, const float* add_src, cudaStream_t stream) {
    if (M <= 0 || O <= 0 || K <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(f16_gemm_kernel<EPI, SWAP>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      kFgSmemBytes));
        attr_set = true;
    }
    const int no = (O + kFgBM - 1) / kFgBM;
    const int nm = (M + kFgBN - 1) / kFgBN;
    dim3 grid = SWAP ? dim3(nm, no) : dim3(no, nm);
    f16_gemm_kernel<EPI, SWAP><<<grid, 256, kFgSmemBytes, stream>>>(
        W, O, X, M, K, Y, add_src);
}

void f16_gemm(const uint16_t* W, int O, const uint16_t* X, int M, int K, void* Y,
              int epi, const float* add_src = nullptr, cudaStream_t stream = 0) {
    // Wave M5-2c: high-occupancy XOR-swizzled 3-stage v5 family (epi 0/2/4).
    if (g_pf_gemm_v5 && (epi == 0 || epi == 2 || epi == 4)) {
        if (O <= 256) {
            if (epi == 0)
                m5pf_w1::f16_gemm_v11_epi<0>(W, O, X, M, K, Y, add_src, stream);
            else if (epi == 2)
                m5pf_w1::f16_gemm_v11_epi<2>(W, O, X, M, K, Y, add_src, stream);
            else
                m5pf_w1::f16_gemm_v11_epi<4>(W, O, X, M, K, Y, add_src, stream);
            return;
        }
        const bool w24 = (O == 4096 || O == 512);
        if (w24) {
            if (epi == 0)
                m5pf_w1::f16_gemm_v5_epi<0, true>(W, O, X, M, K, Y, add_src, stream);
            else if (epi == 2)
                m5pf_w1::f16_gemm_v5_epi<2, true>(W, O, X, M, K, Y, add_src, stream);
            else
                m5pf_w1::f16_gemm_v5_epi<4, true>(W, O, X, M, K, Y, add_src, stream);
        } else {
            if (epi == 0)
                m5pf_w1::f16_gemm_v5_epi<0, false>(W, O, X, M, K, Y, add_src, stream);
            else if (epi == 2)
                m5pf_w1::f16_gemm_v5_epi<2, false>(W, O, X, M, K, Y, add_src, stream);
            else
                m5pf_w1::f16_gemm_v5_epi<4, false>(W, O, X, M, K, Y, add_src, stream);
        }
        return;
    }
    // v3 (128x128, 2 CTA/SM) is faster than v4 (128x256, 1 CTA/SM) at the
    // micro-batch sizes used here (41.4 vs 38.2 TF at M=1024). v4 remains
    // available behind M5PF_USE_GEMM_V4=1 for A/B experiments; split3 router/
    // alpha-beta GEMMs still key off g_pf_gemm_v4.
    static const bool use_v4_optin = []() {
        const char* e = std::getenv("M5PF_USE_GEMM_V4");
        return e && std::atoi(e) != 0;
    }();
    if (use_v4_optin && g_pf_gemm_v4 && m5pf_w1::use_gemm_v4(O, M)) {
        m5pf_w1::f16_gemm_v4(W, O, X, M, K, Y, epi, add_src, stream);
        return;
    }
    switch (epi) {
        case 0: f16_gemm_launch_epi<0>(W, O, X, M, K, Y, add_src, stream); break;
        case 1: f16_gemm_launch_epi<1>(W, O, X, M, K, Y, add_src, stream); break;
        case 2: f16_gemm_launch_epi<2>(W, O, X, M, K, Y, add_src, stream); break;
        case 3: f16_gemm_launch_epi<3>(W, O, X, M, K, Y, add_src, stream); break;
        case 4: f16_gemm_launch_epi<4>(W, O, X, M, K, Y, add_src, stream); break;
        default: throw std::runtime_error("f16_gemm: bad epi");
    }
}

// Expert-heavy GEMM dispatch: select tile kernel and grid order (SWAP puts
// token tiles on blockIdx.x so consecutive CTAs reuse a weight slice in L2).
// Env overrides for A/B tuning: M5PF_EXP_UP_MODE / M5PF_EXP_DN_MODE
//   0 = v3 normal, 1 = v3 swap, 2 = v4 normal, 3 = v4 swap.
inline void f16_gemm_expert(const uint16_t* W, int O, const uint16_t* X, int M, int K,
                            void* Y, int epi, bool is_up, cudaStream_t stream) {
    static const bool legacy = []() {
        const char* e = std::getenv("M5PF_EXP_LEGACY");
        return e && std::atoi(e) != 0;
    }();
    if (g_pf_gemm_v5 && !legacy) {
        // Wave M5-2c expert GEMM tiles: up (O=4096, K=768) uses the w24 warp
        // layout; down (O=768, K=4096) uses the 64x128 3-CTA/SM kernel.
        if (is_up && O == 4096 && K == 768 && (epi == 0 || epi == 2)) {
            // Wave 4B: M<=256 is grid-underfilled on the 128-row v5 tile
            // (64 CTAs); v11's 64-row tile (128 CTAs) measured +18%.
            if (M <= 256) {
                if (epi == 2)
                    m5pf_w1::f16_gemm_v11_epi<2>(W, O, X, M, K, Y, nullptr, stream);
                else
                    m5pf_w1::f16_gemm_v11_epi<0>(W, O, X, M, K, Y, nullptr, stream);
            } else if (epi == 2) {
                m5pf_w1::f16_gemm_v5_epi<2, true>(W, O, X, M, K, Y, nullptr, stream);
            } else {
                m5pf_w1::f16_gemm_v5_epi<0, true>(W, O, X, M, K, Y, nullptr, stream);
            }
            return;
        }
        if (!is_up && O == 768 && K == 4096 && (epi == 0 || epi == 2)) {
            // Wave 4B measured wave balance for down O=768 no=6 (v5, 2 CTA/SM)
            // vs no=12 (v11, 3 CTA/SM):
            //   M <= 512       : v11 +34-37% (v5 underfills 48 SMs)
            //   512 < M <=1024 : v5 (exact 48/96-CTA waves)
            //   1024 < M <=1664: v11 +20% (v5 60-72 CTAs = uneven 2/SM sharing)
            //   M > 1664       : v5 (96+ CTAs, +8-13%)
            const bool use_v11 = (M <= 512) || (M > 1024 && M <= 1664);
            if (use_v11) {
                if (epi == 0)
                    m5pf_w1::f16_gemm_v11_epi<0>(W, O, X, M, K, Y, nullptr, stream);
                else
                    m5pf_w1::f16_gemm_v11_epi<2>(W, O, X, M, K, Y, nullptr, stream);
            } else {
                if (epi == 0)
                    m5pf_w1::f16_gemm_v5_epi<0, false>(W, O, X, M, K, Y, nullptr, stream);
                else
                    m5pf_w1::f16_gemm_v5_epi<2, false>(W, O, X, M, K, Y, nullptr, stream);
            }
            return;
        }
    }
    static int up_mode = []() {
        const char* e = std::getenv("M5PF_EXP_UP_MODE");
        return e ? std::atoi(e) : 1;
    }();
    static int dn_mode = []() {
        const char* e = std::getenv("M5PF_EXP_DN_MODE");
        return e ? std::atoi(e) : 0;
    }();
    const int mode = is_up ? up_mode : dn_mode;
    auto v3 = [&](bool sw) {
        if (epi == 0) {
            if (sw) f16_gemm_launch_epi<0, true>(W, O, X, M, K, Y, nullptr, stream);
            else f16_gemm_launch_epi<0, false>(W, O, X, M, K, Y, nullptr, stream);
        } else if (epi == 2) {
            if (sw) f16_gemm_launch_epi<2, true>(W, O, X, M, K, Y, nullptr, stream);
            else f16_gemm_launch_epi<2, false>(W, O, X, M, K, Y, nullptr, stream);
        } else {
            throw std::runtime_error("f16_gemm_expert: bad epi");
        }
    };
    auto v4 = [&](bool sw) {
        if (epi == 0) {
            if (sw) m5pf_w1::f16_gemm_v4_epi<0, true>(W, O, X, M, K, Y, nullptr, stream);
            else m5pf_w1::f16_gemm_v4_epi<0, false>(W, O, X, M, K, Y, nullptr, stream);
        } else if (epi == 2) {
            if (sw) m5pf_w1::f16_gemm_v4_epi<2, true>(W, O, X, M, K, Y, nullptr, stream);
            else m5pf_w1::f16_gemm_v4_epi<2, false>(W, O, X, M, K, Y, nullptr, stream);
        } else {
            throw std::runtime_error("f16_gemm_expert: bad epi");
        }
    };
    switch (mode) {
        case 0: v3(false); break;
        case 1: v3(true); break;
        case 2: v4(false); break;
        case 3: v4(true); break;
        default: v3(false); break;
    }
}

// ---------------------------------------------------------------------------
// High-accuracy f16 GEMM with Kahan-compensated chunk accumulation.
// Tile BM=128 x BN=64, 8 warps, 2-stage cp.async; chunk reset every CK BK=32
// tiles (CK=2 => K=64) with Kahan compensation on every output element. Used
// only by the accurate prefill mode (split hi+lo GEMMs). Accuracy on
// 3072x256: rel_rms ~1.6e-7 (vs ~1.5e-6 for standard f16_gemm).
// ---------------------------------------------------------------------------
constexpr int kKhBM = 128;
constexpr int kKhBN = 64;
constexpr int kKhStride = 20;
constexpr int kKhABytes = kKhBM * kKhStride * 4;
constexpr int kKhBBytes = kKhBN * kKhStride * 4;
constexpr int kKhOutBytes = 8 * 8 * 16 * 4;
constexpr int kKhSmemBytes = 2 * (kKhABytes + kKhBBytes) + kKhOutBytes;

template <int CK>
__global__ void __launch_bounds__(256, 1) f16_gemm_kahan_kernel(
    const uint16_t* __restrict__ W, int O, const uint16_t* __restrict__ X, int M, int K,
    float* __restrict__ Y, const float* __restrict__ add_src) {
    extern __shared__ __align__(16) uint8_t smem_kh[];
    const int o0 = int(blockIdx.x) * kKhBM;
    const int m0 = int(blockIdx.y) * kKhBN;
    if (o0 >= O || m0 >= M) return;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int mg = warp >> 1;
    const int ng = warp & 1;
    const int nbk = K / 32;
    auto raw_a = [&](int stage) {
        return reinterpret_cast<uint32_t*>(smem_kh + stage * kKhABytes);
    };
    auto raw_b = [&](int stage) {
        return reinterpret_cast<uint32_t*>(smem_kh + 2 * kKhABytes +
                                          stage * kKhBBytes);
    };
    auto issue = [&](int kb, int stage) {
        uint32_t* sa = raw_a(stage);
        uint32_t* sb = raw_b(stage);
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * 256;
            const int row = c >> 2;
            const int ch = c & 3;
            const int grow = o0 + row;
            const void* src = W + size_t(grow) * size_t(K) + size_t(kb) * 32 + ch * 8;
            if (grow < O)
                pf_cp_async_16(sa + row * kKhStride + ch * 4, src);
            else
                pf_cp_async_16_zfill(sa + row * kKhStride + ch * 4, src, 0);
        }
        {
            const int c = tid;
            const int tok = c >> 2;
            const int ch = c & 3;
            const int gtok = m0 + tok;
            const void* src = gtok < M
                ? reinterpret_cast<const void*>(X + size_t(gtok) * size_t(K) +
                                                size_t(kb) * 32 + ch * 8)
                : reinterpret_cast<const void*>(X);
            if (gtok < M)
                pf_cp_async_16(sb + tok * kKhStride + ch * 4, src);
            else
                pf_cp_async_16_zfill(sb + tok * kKhStride + ch * 4, src, 0);
        }
    };
    issue(0, 0);
    pf_cp_async_commit();
    float acc[2][4][4] = {};
    float sum[2][4][4] = {};
    float comp[2][4][4] = {};
    const int ld_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ld_col = ((lane >> 4) & 1) * 4;
    const int b_tok_off = (lane & 7) + (((lane >> 3) >> 1) & 1) * 8;
    const int b_koff = ((lane >> 3) & 1) * 4;
    for (int kb = 0; kb < nbk; ++kb) {
        const int stage = kb & 1;
        if (kb + 1 < nbk) {
            issue(kb + 1, stage ^ 1);
            pf_cp_async_commit();
            pf_cp_async_wait<1>();
        } else {
            pf_cp_async_wait<0>();
        }
        __syncthreads();
        const uint32_t* sa = raw_a(stage);
        const uint32_t* sb = raw_b(stage);
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            uint32_t a0[4], a1[4];
            pf_ldmatrix_x4(a0, sa + (mg * 32 + ld_row) * kKhStride + s * 8 + ld_col);
            pf_ldmatrix_x4(a1, sa + (mg * 32 + 16 + ld_row) * kKhStride + s * 8 + ld_col);
            uint32_t b[2][4];
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int nt0 = pair * 2;
                pf_ldmatrix_x4(b[pair], sb + (ng * 32 + nt0 * 8 + b_tok_off) * kKhStride +
                                                s * 8 + b_koff);
            }
#pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int nt0 = pair * 2;
                pf_mma_m16n8k16(acc[0][nt0], a0, b[pair][0], b[pair][1]);
                pf_mma_m16n8k16(acc[0][nt0 + 1], a0, b[pair][2], b[pair][3]);
                pf_mma_m16n8k16(acc[1][nt0], a1, b[pair][0], b[pair][1]);
                pf_mma_m16n8k16(acc[1][nt0 + 1], a1, b[pair][2], b[pair][3]);
            }
        }
        __syncthreads();
        if (((kb + 1) % CK) == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float y = acc[mt][nt][q] - comp[mt][nt][q];
                        const float t = sum[mt][nt][q] + y;
                        comp[mt][nt][q] = (t - sum[mt][nt][q]) - y;
                        sum[mt][nt][q] = t;
                        acc[mt][nt][q] = 0.f;
                    }
        }
    }
    float* ob = reinterpret_cast<float*>(smem_kh + 2 * (kKhABytes + kKhBBytes)) +
                size_t(warp) * 128;
    const int g = lane >> 2;
    const int t4 = lane & 3;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            ob[(2 * t4) * 16 + g] = sum[mt][nt][0];
            ob[(2 * t4 + 1) * 16 + g] = sum[mt][nt][1];
            ob[(2 * t4) * 16 + g + 8] = sum[mt][nt][2];
            ob[(2 * t4 + 1) * 16 + g + 8] = sum[mt][nt][3];
            __syncwarp();
            const int tl = lane >> 2;
            const int roff = (lane & 3) * 4;
            const int tok = m0 + ng * 32 + nt * 8 + tl;
            if (tok < M) {
                const int gr = o0 + mg * 32 + mt * 16 + roff;
                float4 v = *reinterpret_cast<const float4*>(ob + tl * 16 + roff);
                if (add_src) {
                    const float4 a = *reinterpret_cast<const float4*>(
                        add_src + size_t(tok) * size_t(O) + size_t(gr));
                    v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
                }
                *reinterpret_cast<float4*>(Y + size_t(tok) * size_t(O) + size_t(gr)) = v;
            }
            __syncwarp();
        }
    }
}

void f16_gemm_kahan(const uint16_t* W, int O, const uint16_t* X, int M, int K,
                    float* Y, const float* add_src, cudaStream_t stream = 0) {
    if (M <= 0 || O <= 0 || K <= 0) return;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(f16_gemm_kahan_kernel<2>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      kKhSmemBytes));
        attr_set = true;
    }
    dim3 grid((O + kKhBM - 1) / kKhBM, (M + kKhBN - 1) / kKhBN);
    f16_gemm_kahan_kernel<2><<<grid, 256, kKhSmemBytes, stream>>>(
        W, O, X, M, K, Y, add_src);
}

// ---------------------------------------------------------------------------
// FP32 GEMM: Y[M x N] = X[M x K] @ W_f32[N x K]^T (tiled CUDA cores).
// Tile: 64 tokens x 64 outputs, BK=16; 16x16 threads each 4x4 outputs.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) fp32_gemm_kernel(
    const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y,
    int M, int N, int K) {
    __shared__ float sx[16][68];
    __shared__ float sw[16][68];
    const int m0 = int(blockIdx.y) * 64;
    const int n0 = int(blockIdx.x) * 64;
    const int tid = int(threadIdx.x);
    const int tx = tid & 15;
    const int ty = tid >> 4;
    const int lrow = tid >> 2;
    const int c4 = (tid & 3) * 4;
    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
    for (int kb = 0; kb < K; kb += 16) {
        const int gm = m0 + lrow;
        const int gn = n0 + lrow;
        float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 wv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gm < M && kb + c4 + 3 < K)
            xv = *reinterpret_cast<const float4*>(X + size_t(gm) * size_t(K) + kb + c4);
        if (gn < N && kb + c4 + 3 < K)
            wv = *reinterpret_cast<const float4*>(W + size_t(gn) * size_t(K) + kb + c4);
        sx[c4 + 0][lrow] = xv.x;
        sx[c4 + 1][lrow] = xv.y;
        sx[c4 + 2][lrow] = xv.z;
        sx[c4 + 3][lrow] = xv.w;
        sw[c4 + 0][lrow] = wv.x;
        sw[c4 + 1][lrow] = wv.y;
        sw[c4 + 2][lrow] = wv.z;
        sw[c4 + 3][lrow] = wv.w;
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const float4 xr = *reinterpret_cast<const float4*>(&sx[k][ty * 4]);
            const float4 wr = *reinterpret_cast<const float4*>(&sw[k][tx * 4]);
            acc[0][0] = fmaf(xr.x, wr.x, acc[0][0]);
            acc[0][1] = fmaf(xr.x, wr.y, acc[0][1]);
            acc[0][2] = fmaf(xr.x, wr.z, acc[0][2]);
            acc[0][3] = fmaf(xr.x, wr.w, acc[0][3]);
            acc[1][0] = fmaf(xr.y, wr.x, acc[1][0]);
            acc[1][1] = fmaf(xr.y, wr.y, acc[1][1]);
            acc[1][2] = fmaf(xr.y, wr.z, acc[1][2]);
            acc[1][3] = fmaf(xr.y, wr.w, acc[1][3]);
            acc[2][0] = fmaf(xr.z, wr.x, acc[2][0]);
            acc[2][1] = fmaf(xr.z, wr.y, acc[2][1]);
            acc[2][2] = fmaf(xr.z, wr.z, acc[2][2]);
            acc[2][3] = fmaf(xr.z, wr.w, acc[2][3]);
            acc[3][0] = fmaf(xr.w, wr.x, acc[3][0]);
            acc[3][1] = fmaf(xr.w, wr.y, acc[3][1]);
            acc[3][2] = fmaf(xr.w, wr.z, acc[3][2]);
            acc[3][3] = fmaf(xr.w, wr.w, acc[3][3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= M) continue;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx * 4 + j;
            if (gn < N) Y[size_t(gm) * size_t(N) + size_t(gn)] = acc[i][j];
        }
    }
}

void fp32_gemm(const float* X, const float* W, float* Y, int M, int N, int K,
               cudaStream_t stream = 0) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid((N + 63) / 64, (M + 63) / 64);
    fp32_gemm_kernel<<<grid, 256, 0, stream>>>(X, W, Y, M, N, K);
}

// Reference-order F32 GEMV for accurate mode: matches M5Gpu dense_gemv_batch
// accumulation order (lane*4 float4 over K, then warp xor reduction) so
// router gate / GDN alpha-beta / indexer projection values are bitwise
// consistent with the decode oracle. Processes TT tokens per weight pass.
template <int TT>
__global__ void __launch_bounds__(256) f32_gemv_ref_kernel(
    const float* __restrict__ W, int64_t K, int64_t N, const float* __restrict__ X,
    float* __restrict__ Y, int M) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const float* wr = W + uint64_t(row) * uint64_t(K);
    for (int t0 = 0; t0 < M; t0 += TT) {
        const int nt = min(TT, M - t0);
        float acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.f;
        for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
            const float4 w = *reinterpret_cast<const float4*>(wr + i);
#pragma unroll
            for (int t = 0; t < TT; ++t) {
                if (t < nt) {
                    const float4 xv = *reinterpret_cast<const float4*>(
                        X + size_t(t0 + t) * size_t(K) + i);
                    acc[t] = fmaf(w.x, xv.x, acc[t]);
                    acc[t] = fmaf(w.y, xv.y, acc[t]);
                    acc[t] = fmaf(w.z, xv.z, acc[t]);
                    acc[t] = fmaf(w.w, xv.w, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < nt) {
                float a = acc[t];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    a += __shfl_xor_sync(0xffffffffu, a, off);
                if (lane == 0) Y[size_t(t0 + t) * size_t(N) + size_t(row)] = a;
            }
        }
    }
}

void f32_gemv_ref(const float* W, int64_t K, int64_t N, const float* X, float* Y, int M,
                  cudaStream_t stream = 0) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 grid(int((N + 7) / 8));
    f32_gemv_ref_kernel<16><<<grid, 256, 0, stream>>>(W, K, N, X, Y, M);
}

// ---------------------------------------------------------------------------
// Simple batched utility kernels (norms / wide residual / clamp)
// ---------------------------------------------------------------------------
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
__device__ __forceinline__ double block_sum_d(double v, double* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t += sh[w];
        sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

__global__ void __launch_bounds__(256) bcast_emb_batch_kernel(
    const float* __restrict__ emb_b, float* __restrict__ streams_b, int M) {
    const int i = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= M * 3 * kH) return;
    const int t = i / (3 * kH);
    const int j = i - t * (3 * kH);
    streams_b[i] = emb_b[size_t(t) * kH + (j % kH)];
}

__global__ void __launch_bounds__(256) wide_read_rms_batch_kernel(
    const float* __restrict__ streams_b, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int M, int H, float eps,
    float* __restrict__ out_b) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* streams = streams_b + size_t(t) * 3 * H;
    float* out = out_b + size_t(t) * H;
    const float r0 = read3[0], r1 = read3[1], r2 = read3[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        const float v = r0 * streams[i] + r1 * streams[H + i] + r2 * streams[2 * H + i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256) out[i] = sx[i] * inv * norm_w[i];
}

__global__ void __launch_bounds__(256) wide_read_rms_to_f16_batch_kernel(
    const float* __restrict__ streams_b, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int M, int H, float eps,
    uint16_t* __restrict__ out_b) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* streams = streams_b + size_t(t) * 3 * H;
    uint16_t* out = out_b + size_t(t) * H;
    const float r0 = read3[0], r1 = read3[1], r2 = read3[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        const float v = r0 * streams[i] + r1 * streams[H + i] + r2 * streams[2 * H + i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256)
        out[i] = __half_as_ushort(__float2half(sx[i] * inv * norm_w[i]));
}

__global__ void __launch_bounds__(256) wide_read_rms_f32_batch_kernel(
    const float* __restrict__ streams_b, const float* __restrict__ read3,
    const float* __restrict__ norm_w, int M, int H, float eps,
    float* __restrict__ out_b) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = int(threadIdx.x);
    const float* streams = streams_b + size_t(t) * 3 * H;
    float* out = out_b + size_t(t) * H;
    const float r0 = read3[0], r1 = read3[1], r2 = read3[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        const float v = r0 * streams[i] + r1 * streams[H + i] + r2 * streams[2 * H + i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256) out[i] = sx[i] * inv * norm_w[i];
}

__global__ void __launch_bounds__(256) layernorm_to_f16_batch_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w,
    const float* __restrict__ b, int M, int N, float eps,
    uint16_t* __restrict__ y_b) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    uint16_t* y = y_b + size_t(t) * N;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256)
        y[i] = __half_as_ushort(__float2half((sx[i] - meanf) * inv * w[i] + b[i]));
}

__global__ void __launch_bounds__(256) wide_write_batch_kernel(
    float* __restrict__ streams_b, const float* __restrict__ mix9,
    const float* __restrict__ write3, const float* __restrict__ update_b, int M, int H) {
    const int gid = int(blockIdx.x) * blockDim.x + threadIdx.x;
    if (gid >= M * H) return;
    const int t = gid / H;
    const int i = gid - t * H;
    float* streams = streams_b + size_t(t) * 3 * H;
    const float* update = update_b + size_t(t) * H;
    const float s0 = streams[i], s1 = streams[H + i], s2 = streams[2 * H + i];
    streams[i] = mix9[0] * s0 + mix9[1] * s1 + mix9[2] * s2 + write3[0] * update[i];
    streams[H + i] = mix9[3] * s0 + mix9[4] * s1 + mix9[5] * s2 + write3[1] * update[i];
    streams[2 * H + i] = mix9[6] * s0 + mix9[7] * s1 + mix9[8] * s2 + write3[2] * update[i];
}

__global__ void __launch_bounds__(256) rmsnorm_batch_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w, int M, int N, float eps,
    float* __restrict__ y_b) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    float* y = y_b + size_t(t) * N;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) layernorm_batch_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w, const float* __restrict__ b,
    int M, int N, float eps, float* __restrict__ y_b) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    float* y = y_b + size_t(t) * N;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256) y[i] = (sx[i] - meanf) * inv * w[i] + b[i];
}

// ---------------------------------------------------------------------------
// GDP (gated delta product) fused conv+SiLU+history + L2norm + recurrence +
// gated RMSNorm over a whole token chunk. One CTA per head (24 CTAs, 512 thr).
// State lives in registers for the entire chunk (load/store once).
// ---------------------------------------------------------------------------
__device__ __forceinline__ float half_warp_sum(float v) {
#pragma unroll
    for (int off = 8; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// GDP fused kernel v2: two CTAs per head (32 v-rows each, 256 threads, 8 warps),
// local history in smem, bank-conflict-free strided dim mapping (lane l owns
// dims l+16*i), and a separate tiny norm epilogue kernel over 64 outputs.
__device__ __forceinline__ int gdn_chan_gch(int h, int idx) {
    if (idx < kKD) return h * kKD + idx;
    if (idx < kKD + kR * kKD) {
        const int r = idx - kKD;
        const int u = r / kKD;
        const int d = r - u * kKD;
        return kQDim + (u * kNG + h) * kKD + d;
    }
    const int r = idx - kKD - kR * kKD;
    const int u = r / kVD;
    const int d = r - u * kVD;
    return kQDim + kKDim + (u * kNG + h) * kVD + d;
}

__global__ void __launch_bounds__(512) gdn_fused_kernel(
    int M, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate,
    const float* __restrict__ conv_w, float* __restrict__ hist,
    const float* __restrict__ alpha, const float* __restrict__ beta,
    const float* __restrict__ ssm_a, const float* __restrict__ ssm_dt,
    float* __restrict__ Sbase, float* __restrict__ raw_out) {
    const int h = int(blockIdx.x) >> 1;
    const int sub = int(blockIdx.x) & 1;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = sub * 32 + warp * 2;
    const int row1 = row0 + 1;
    __shared__ __align__(16) float smix[2][704];
    __shared__ float sgate[2][64];
    __shared__ float sdec[2];
    __shared__ float sbt[2][3];
    __shared__ float ssm_a_h, ssm_dt_h;

    // Conv state for up to 2 channels per thread: idx = tid, tid + 512.
    float ch0[2], ch1[2], ch2[2];
    float cw0[2], cw1[2], cw2[2], cw3[2];
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 512;
        if (idx < 704) {
            const int gch = gdn_chan_gch(h, idx);
            ch0[it] = hist[gch];
            ch1[it] = hist[kConvCh + gch];
            ch2[it] = hist[2 * kConvCh + gch];
            const float4 cw = *reinterpret_cast<const float4*>(conv_w + size_t(gch) * 4);
            cw0[it] = cw.x;
            cw1[it] = cw.y;
            cw2[it] = cw.z;
            cw3[it] = cw.w;
        } else {
            ch0[it] = ch1[it] = ch2[it] = 0.f;
            cw0[it] = cw1[it] = cw2[it] = cw3[it] = 0.f;
        }
    }
    if (tid == 0) {
        ssm_a_h = ssm_a[h];
        ssm_dt_h = ssm_dt[h];
    }
    float* Sg = Sbase + size_t(h) * (kVD * kKD);
    // State layout per thread: 4 contiguous dims lane*4..lane*4+3 for two rows
    // (matches reference warp reduction order).
    float S0[4], S1[4];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        S0[c] = Sg[size_t(row0) * kKD + lane * 4 + c];
        S1[c] = Sg[size_t(row1) * kKD + lane * 4 + c];
    }
    __syncthreads();
    const float out_scale = 1.0f / sqrtf(float(kKD));
    for (int t = 0; t < M; ++t) {
        const int pp = t & 1;
        float* mix = smix[pp];
        if (tid < 64) {
            const float g = gate[size_t(t) * kGDim + h * kVD + tid];
            sgate[pp][tid] = g / (1.0f + expf(-g));
        } else if (tid == 240) {
            const float x = alpha[size_t(t) * kNG + h] + ssm_dt_h;
            sdec[pp] = expf(ssm_a_h * pf_softplus(x));
        } else if (tid >= 241 && tid < 244) {
            const int u = tid - 241;
            sbt[pp][u] = pf_sigmoid(beta[size_t(t) * kNG * kR + u * kNG + h]);
        }
        // Conv + SiLU + history update.
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 512;
            if (idx < 704) {
                float cur;
                if (idx < kKD) {
                    cur = q[size_t(t) * kQDim + h * kKD + idx];
                } else if (idx < kKD + kR * kKD) {
                    const int r = idx - kKD;
                    const int u = r >> 7;
                    const int d = r & 127;
                    cur = k[size_t(t) * kKDim + (u * kNG + h) * kKD + d];
                } else {
                    const int r = idx - kKD - kR * kKD;
                    const int u = r >> 6;
                    const int d = r & 63;
                    cur = v[size_t(t) * kVDim + (u * kNG + h) * kVD + d];
                }
                const float acc = cw0[it] * ch0[it] + cw1[it] * ch1[it] +
                                  cw2[it] * ch2[it] + cw3[it] * cur;
                mix[idx] = acc / (1.0f + expf(-acc));
                ch0[it] = ch1[it];
                ch1[it] = ch2[it];
                ch2[it] = cur;
            }
        }
        __syncthreads();
        // L2 normalize q and 3 k updates (double accumulation, matches ref).
        if (tid < 128) {
            const int wl = tid >> 5;
            float* base = (wl == 0) ? mix : (mix + kKD + (wl - 1) * kKD);
            double ss = 0.0;
            const int d0 = lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x = base[d0 + i];
                ss += double(x) * double(x);
            }
            for (int off = 16; off > 0; off >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            const float inv = 1.0f / sqrtf(float(ss) + 1e-6f);
#pragma unroll
            for (int i = 0; i < 4; ++i) base[d0 + i] *= inv;
        }
        __syncthreads();
        const float dec = sdec[pp];
        float qv[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) qv[c] = mix[lane * 4 + c];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            S0[c] *= dec;
            S1[c] *= dec;
        }
#pragma unroll
        for (int u = 0; u < kR; ++u) {
            const float bt = sbt[pp][u];
            float kv[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) kv[c] = mix[kKD + u * kKD + lane * 4 + c];
            float d0 = S0[0] * kv[0] + S0[1] * kv[1] + S0[2] * kv[2] + S0[3] * kv[3];
            float d1 = S1[0] * kv[0] + S1[1] * kv[1] + S1[2] * kv[2] + S1[3] * kv[3];
            d0 = warp_sum_f(d0);
            d1 = warp_sum_f(d1);
            const float del0 =
                (mix[kKD + kR * kKD + u * kVD + row0] - d0) * bt;
            const float del1 =
                (mix[kKD + kR * kKD + u * kVD + row1] - d1) * bt;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                S0[c] = S0[c] + del0 * kv[c];
                S1[c] = S1[c] + del1 * kv[c];
            }
        }
        float o0 = S0[0] * qv[0] + S0[1] * qv[1] + S0[2] * qv[2] + S0[3] * qv[3];
        float o1 = S1[0] * qv[0] + S1[1] * qv[1] + S1[2] * qv[2] + S1[3] * qv[3];
        o0 = warp_sum_f(o0);
        o1 = warp_sum_f(o1);
        if (lane == 0) {
            const size_t base = size_t(t) * kGDim + h * kVD;
            raw_out[base + row0] = o0 * out_scale * sgate[pp][row0];
            raw_out[base + row1] = o1 * out_scale * sgate[pp][row1];
        }
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        Sg[size_t(row0) * kKD + lane * 4 + c] = S0[c];
        Sg[size_t(row1) * kKD + lane * 4 + c] = S1[c];
    }
    if (sub == 0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 512;
            if (idx < 704) {
                const int gch = gdn_chan_gch(h, idx);
                hist[gch] = ch0[it];
                hist[kConvCh + gch] = ch1[it];
                hist[2 * kConvCh + gch] = ch2[it];
            }
        }
    }
}

__global__ void __launch_bounds__(256) gdn_norm_kernel(
    const float* __restrict__ raw, const float* __restrict__ norm_w, int M,
    uint16_t* __restrict__ orecur_f16, float eps) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int t = int(blockIdx.x) * 8 + warp;
    if (t >= M) return;
    const int h = int(blockIdx.y);
    const float* rp = raw + size_t(t) * kGDim + h * kVD;
    const float v0 = rp[lane];
    const float v1 = rp[lane + 32];
    float ss = v0 * v0 + v1 * v1;
    ss = warp_sum_f(ss);
    const float inv = 1.0f / sqrtf(ss / 64.0f + eps);
    const float* nw = norm_w + h * kVD;
    uint16_t* op = orecur_f16 + size_t(t) * kGDim + h * kVD;
    op[lane] = __half_as_ushort(__float2half(v0 * inv * nw[lane]));
    op[lane + 32] = __half_as_ushort(__float2half(v1 * inv * nw[lane + 32]));
}

__global__ void __launch_bounds__(256) gdn_norm_f32_kernel(
    const float* __restrict__ raw, const float* __restrict__ norm_w, int M,
    float* __restrict__ orecur_f32, float eps) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int t = int(blockIdx.x) * 8 + warp;
    if (t >= M) return;
    const int h = int(blockIdx.y);
    const float* rp = raw + size_t(t) * kGDim + h * kVD;
    const float v0 = rp[lane];
    const float v1 = rp[lane + 32];
    double s0 = double(v0) * double(v0);
    double s1 = double(v1) * double(v1);
    for (int off = 16; off > 0; off >>= 1) {
        s0 += __shfl_xor_sync(0xffffffffu, s0, off);
        s1 += __shfl_xor_sync(0xffffffffu, s1, off);
    }
    const double total = s0 + s1;
    const float inv = 1.0f / sqrtf(float(total / double(kVD)) + eps);
    const float* nw = norm_w + h * kVD;
    float* op = orecur_f32 + size_t(t) * kGDim + h * kVD;
    op[lane] = v0 * inv * nw[lane];
    op[lane + 32] = v1 * inv * nw[lane + 32];
}

void gdn_fused_launch(int M, const float* q, const float* k, const float* v,
                      const float* gate, const float* conv_w, float* hist,
                      const float* alpha, const float* beta, const float* ssm_a,
                      const float* ssm_dt, const float* norm_w, float* Sbase,
                      float* raw_out, uint16_t* orecur_f16, float eps,
                      cudaStream_t stream = 0) {
    if (M <= 0) return;
    gdn_fused_kernel<<<kNG * 2, 512, 0, stream>>>(M, q, k, v, gate, conv_w, hist, alpha,
                                                  beta, ssm_a, ssm_dt, Sbase, raw_out);
    dim3 grid((M + 7) / 8, kNG);
    gdn_norm_kernel<<<grid, 256, 0, stream>>>(raw_out, norm_w, M, orecur_f16, eps);
}

// ---------------------------------------------------------------------------
// Cross-layer host-expert prefetch copy kernel: streams packed expert bytes
// from mapped pinned host memory into a VRAM ring slot using GPU loads/stores
// (zero-copy read path ~10 GB/s vs 6 GB/s cudaMemcpyAsync on this link).
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) prefetch_copy2_kernel(
    const uint8_t* __restrict__ su, uint8_t* __restrict__ du, size_t nu,
    const uint8_t* __restrict__ sd, uint8_t* __restrict__ dd, size_t nd) {
    const size_t n16u = nu >> 4;
    const size_t n16d = nd >> 4;
    const size_t total = n16u + n16d;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += stride) {
        const uint8_t* sp;
        uint8_t* dp;
        size_t k;
        if (i < n16u) {
            sp = su; dp = du; k = i;
        } else {
            sp = sd; dp = dd; k = i - n16u;
        }
        reinterpret_cast<uint4*>(dp)[k] = __ldg(reinterpret_cast<const uint4*>(sp) + k);
    }
    if (blockIdx.x == 0) {
        const size_t bu = nu & ~size_t(15);
        const size_t bd = nd & ~size_t(15);
        for (size_t i = size_t(threadIdx.x); i < nu - bu; i += blockDim.x) du[bu + i] = su[bu + i];
        for (size_t i = size_t(threadIdx.x); i < nd - bd; i += blockDim.x) dd[bd + i] = sd[bd + i];
    }
}

// ---------------------------------------------------------------------------
// Wave 6B: 4-stage cp.async bulk copy of one contiguous packed expert pair
// from mapped pinned host memory into VRAM staging (measured ~10.2 GB/s on
// PCIe4 x8 vs ~5.2 GB/s for the memcpy+memcpyAsync path). Used by the heavy
// expert phase; byte-exact copy (tails handled by block 0).
// ---------------------------------------------------------------------------
constexpr int kHcUPT = 4;
constexpr int kHcStages = 4;
constexpr int kHcChunk = 256 * kHcUPT;  // uint4 per stage (16 KiB)
constexpr int kHcSmem = kHcStages * kHcChunk * 16;
__global__ void __launch_bounds__(256) heavy_copy2_kernel(
    const uint8_t* __restrict__ su, uint8_t* __restrict__ du, size_t nu,
    const uint8_t* __restrict__ sd, uint8_t* __restrict__ dd, size_t nd) {
    extern __shared__ __align__(16) uint4 sm_hc[];
    const size_t n16u = nu >> 4;
    const size_t n16d = nd >> 4;
    const size_t total = n16u + n16d;
    if (total > 0) {
        const int tid = int(threadIdx.x);
        const size_t stride = size_t(gridDim.x) * kHcChunk;
        const size_t base = size_t(blockIdx.x) * kHcChunk;
        const uint4* s4u = reinterpret_cast<const uint4*>(su);
        const uint4* s4d = reinterpret_cast<const uint4*>(sd);
        uint4* d4u = reinterpret_cast<uint4*>(du);
        uint4* d4d = reinterpret_cast<uint4*>(dd);
        auto issue = [&](size_t b, int st) {
            uint4* smst = sm_hc + size_t(st) * kHcChunk;
#pragma unroll
            for (int k = 0; k < kHcUPT; ++k) {
                const size_t idx = b + size_t(tid) + size_t(k) * 256;
                if (idx < total) {
                    const uint4* sp = idx < n16u ? s4u + idx : s4d + (idx - n16u);
                    const unsigned s = static_cast<unsigned>(
                        __cvta_generic_to_shared(smst + tid + k * 256));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s),
                                 "l"(sp));
                }
            }
            asm volatile("cp.async.commit_group;\n");
        };
        if (base < total) {
#pragma unroll
            for (int st = 0; st < kHcStages - 1; ++st) {
                const size_t b = base + size_t(st) * stride;
                if (b < total) issue(b, st);
                else asm volatile("cp.async.commit_group;\n");
            }
            int st = 0;
            for (size_t b = base; b < total; b += stride, st = (st + 1) % kHcStages) {
                const size_t bn = b + size_t(kHcStages - 1) * stride;
                if (bn < total)
                    issue(bn, (st + kHcStages - 1) % kHcStages);
                else
                    asm volatile("cp.async.commit_group;\n");
                asm volatile("cp.async.wait_group %0;\n" ::"n"(kHcStages - 2));
                __syncthreads();
                const uint4* smst = sm_hc + size_t(st) * kHcChunk;
#pragma unroll
                for (int k = 0; k < kHcUPT; ++k) {
                    const size_t idx = b + size_t(tid) + size_t(k) * 256;
                    if (idx < total) {
                        if (idx < n16u) d4u[idx] = smst[tid + k * 256];
                        else d4d[idx - n16u] = smst[tid + k * 256];
                    }
                }
                __syncthreads();
            }
            asm volatile("cp.async.wait_group 0;\n");
        }
    }
    if (blockIdx.x == 0) {
        const size_t bu = nu & ~size_t(15);
        const size_t bd = nd & ~size_t(15);
        for (size_t i = size_t(threadIdx.x); i < nu - bu; i += blockDim.x) du[bu + i] = su[bu + i];
        for (size_t i = size_t(threadIdx.x); i < nd - bd; i += blockDim.x) dd[bd + i] = sd[bd + i];
    }
}

// ---------------------------------------------------------------------------
// Wave 6B: host-expert pre-staging copy used during a layer's non-expert
// compute. Default uses the copy engine (cudaMemcpyAsync, no SM contention);
// env M5PF_PREF_COPY=cp|cpasync|ldg selects a kernel-based copy instead.
// ---------------------------------------------------------------------------
static inline void pf_pref_copy_pair(const uint8_t* su_host, const uint8_t* su_dev,
                                     uint8_t* du, size_t nu,
                                     const uint8_t* sd_host, const uint8_t* sd_dev,
                                     uint8_t* dd, size_t nd, cudaStream_t stream) {
    static const int mode = []() {
        const char* e = std::getenv("M5PF_PREF_COPY");
        if (e && (std::strcmp(e, "cp") == 0 || std::strcmp(e, "cpasync") == 0)) return 0;
        if (e && std::strcmp(e, "ldg") == 0) return 2;
        return 1;
    }();
    static const int blocks = []() {
        const char* e = std::getenv("M5PF_PREF_BLOCKS");
        const int v = e ? std::atoi(e) : 12;
        return (v >= 1 && v <= 96) ? v : 12;
    }();
    if (mode == 1) {
        M5PF_TRY(cudaMemcpyAsync(du, su_host, nu, cudaMemcpyHostToDevice, stream));
        M5PF_TRY(cudaMemcpyAsync(dd, sd_host, nd, cudaMemcpyHostToDevice, stream));
        return;
    }
    if (mode == 2) {
        prefetch_copy2_kernel<<<blocks, 256, 0, stream>>>(su_dev, du, nu, sd_dev, dd, nd);
        return;
    }
    static const bool hc_attr = []() {
        (void)cudaFuncSetAttribute(heavy_copy2_kernel,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, kHcSmem);
        cudaGetLastError();
        return true;
    }();
    (void)hc_attr;
    heavy_copy2_kernel<<<blocks, 256, kHcSmem, stream>>>(su_dev, du, nu, sd_dev, dd, nd);
}

// ---------------------------------------------------------------------------
// Attention + DSA indexer kernels
// ---------------------------------------------------------------------------
template <bool KV16>
using KvT = typename std::conditional<KV16, uint16_t, float>::type;

template <bool KV16>
__global__ void __launch_bounds__(256) kv_append_batch_kernel(
    KvT<KV16>* __restrict__ kv, int base_pos, int M, const float* __restrict__ k,
    const float* __restrict__ v) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    const int d = int(threadIdx.x);
    if (d >= kHeadDim) return;
    KvT<KV16>* dst = kv + size_t(base_pos + t) * kKVDim;
    if constexpr (KV16) {
        dst[d] = __half_as_ushort(__float2half(k[size_t(t) * kHeadDim + d]));
        dst[kHeadDim + d] = __half_as_ushort(__float2half(v[size_t(t) * kHeadDim + d]));
    } else {
        dst[d] = k[size_t(t) * kHeadDim + d];
        dst[kHeadDim + d] = v[size_t(t) * kHeadDim + d];
    }
}

__global__ void __launch_bounds__(128) idx_k_ln_kernel(
    const float* __restrict__ kraw, const float* __restrict__ w,
    const float* __restrict__ b, int M, int base_pos, float eps,
    float* __restrict__ idx_cache) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    const int d = int(threadIdx.x);  // 0..127
    __shared__ double shd[4];
    const float v = kraw[size_t(t) * kIdxDim + d];
    const int lane = d & 31;
    const int warp = d >> 5;
    double sum = double(v);
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, off);
    if (lane == 0) shd[warp] = sum;
    __syncthreads();
    double total = 0.0;
    for (int i = 0; i < 4; ++i) total += shd[i];
    const double mean = total / double(kIdxDim);
    const double dv = double(v) - mean;
    double var = dv * dv;
    for (int off = 16; off > 0; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    if (lane == 0) shd[warp] = var;
    __syncthreads();
    double vt = 0.0;
    for (int i = 0; i < 4; ++i) vt += shd[i];
    const float inv = 1.0f / sqrtf(float(vt / double(kIdxDim)) + eps);
    const float outv = (v - float(mean)) * inv * w[d] + b[d];
    idx_cache[size_t(base_pos + t) * kIdxDim + d] = outv;
}

__global__ void __launch_bounds__(256) scale_kernel(float* __restrict__ x, size_t n,
                                                    float s) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// Tiled indexer score GEMM: for 16 queries, score[q][j] =
//   sum_h iw[q][h] * relu(qi[q][h] . kidx[j]).
// Grid: (ceil(qcount/16), ceil(nkey/64)); 256 threads; dynamic smem ~66KB.
constexpr int kIdxScoreQT = 16;
constexpr int kIdxScoreBK = 64;
constexpr int kIdxScoreSmem = (kIdxScoreQT * 512 + 128 * 65 + kIdxScoreQT * 4) * 4;

__global__ void __launch_bounds__(256) idx_score_tiled_kernel(
    const float* __restrict__ qi, const float* __restrict__ iw,
    const float* __restrict__ idx_cache, int q0, int qcount, int M, int base_pos,
    int max_ctx, int nkey, int score_stride, float* __restrict__ scores) {
    extern __shared__ __align__(16) float smem_score[];
    float* sqi = smem_score;                 // [16][512]
    float* skT = sqi + kIdxScoreQT * 512;    // [128][65]
    float* siw = skT + 128 * 65;             // [16][4]
    const int tid = int(threadIdx.x);
    const int qb = int(blockIdx.x) * kIdxScoreQT;
    const int j0 = int(blockIdx.y) * kIdxScoreBK;
    if (qb >= qcount) return;
    // Load 16 query vectors (4 heads x 128).
    {
        const int nf4 = kIdxScoreQT * 128;  // 512 floats per query = 128 float4
        for (int i = tid; i < nf4; i += 256) {
            const int qr = i >> 7;
            const int c4 = i & 127;
            const int gt = q0 + qb + qr;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (qr < qcount && gt < M)
                v = reinterpret_cast<const float4*>(qi + size_t(gt) * 512)[c4];
            reinterpret_cast<float4*>(sqi + size_t(qr) * 512)[c4] = v;
        }
        if (tid < 64) {
            const int qr = tid >> 2;
            const int h = tid & 3;
            const int gt = q0 + qb + qr;
            siw[tid] = (qr < qcount && gt < M) ? iw[size_t(gt) * 4 + h] : 0.f;
        }
    }
    // Load key tile transposed: skT[d][kk].
    {
        const int nf4 = kIdxScoreBK * 32;  // 64 keys * 128/4
        for (int i = tid; i < nf4; i += 256) {
            const int kk = i >> 5;
            const int c4 = i & 31;
            const int j = j0 + kk;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (j < max_ctx && j < nkey)
                v = reinterpret_cast<const float4*>(idx_cache + size_t(j) * 128)[c4];
            const int d = c4 * 4;
            skT[size_t(d + 0) * 65 + kk] = v.x;
            skT[size_t(d + 1) * 65 + kk] = v.y;
            skT[size_t(d + 2) * 65 + kk] = v.z;
            skT[size_t(d + 3) * 65 + kk] = v.w;
        }
    }
    __syncthreads();
    const int qr = tid >> 4;
    const int cg = tid & 15;
    const int kbase = cg * 4;
    float acc[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) acc[h][kk] = 0.f;
#pragma unroll 4
    for (int d = 0; d < 128; ++d) {
        const float q0v = sqi[size_t(qr) * 512 + 0 * 128 + d];
        const float q1v = sqi[size_t(qr) * 512 + 1 * 128 + d];
        const float q2v = sqi[size_t(qr) * 512 + 2 * 128 + d];
        const float q3v = sqi[size_t(qr) * 512 + 3 * 128 + d];
        const float* krow = skT + size_t(d) * 65 + kbase;
        const float k0 = krow[0], k1 = krow[1], k2 = krow[2], k3 = krow[3];
        acc[0][0] = fmaf(q0v, k0, acc[0][0]); acc[0][1] = fmaf(q0v, k1, acc[0][1]);
        acc[0][2] = fmaf(q0v, k2, acc[0][2]); acc[0][3] = fmaf(q0v, k3, acc[0][3]);
        acc[1][0] = fmaf(q1v, k0, acc[1][0]); acc[1][1] = fmaf(q1v, k1, acc[1][1]);
        acc[1][2] = fmaf(q1v, k2, acc[1][2]); acc[1][3] = fmaf(q1v, k3, acc[1][3]);
        acc[2][0] = fmaf(q2v, k0, acc[2][0]); acc[2][1] = fmaf(q2v, k1, acc[2][1]);
        acc[2][2] = fmaf(q2v, k2, acc[2][2]); acc[2][3] = fmaf(q2v, k3, acc[2][3]);
        acc[3][0] = fmaf(q3v, k0, acc[3][0]); acc[3][1] = fmaf(q3v, k1, acc[3][1]);
        acc[3][2] = fmaf(q3v, k2, acc[3][2]); acc[3][3] = fmaf(q3v, k3, acc[3][3]);
    }
    const int gt = q0 + qb + qr;
    if (qr >= qcount || gt >= M) return;
    const int pos = base_pos + gt;
    const float w0 = siw[qr * 4 + 0], w1 = siw[qr * 4 + 1];
    const float w2 = siw[qr * 4 + 2], w3 = siw[qr * 4 + 3];
    float* srow = scores + size_t(qb + qr) * score_stride;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        const int j = j0 + kbase + kk;
        if (j <= pos && j < score_stride && j < max_ctx) {
            float s = 0.f;
            const float d0 = acc[0][kk] > 0.f ? acc[0][kk] : 0.f;
            const float d1 = acc[1][kk] > 0.f ? acc[1][kk] : 0.f;
            const float d2 = acc[2][kk] > 0.f ? acc[2][kk] : 0.f;
            const float d3 = acc[3][kk] > 0.f ? acc[3][kk] : 0.f;
            s = w0 * d0 + w1 * d1 + w2 * d2 + w3 * d3;
            srow[j] = s;
        }
    }
}

__device__ __forceinline__ uint32_t float_order_key(float f) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7fffffffu) == 0u) b = 0u;  // match reference (+0 == -0)
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Reference-order indexer score kernel for accurate mode: per (query,key,head)
// dot uses the exact same 32-lane x 4-contiguous-dim partial sums and xor
// reduction tree as M5Gpu idx_score_kernel, so top-k selections match.
__global__ void __launch_bounds__(256, 1) idx_score_ref_kernel(
    const float* __restrict__ qi, const float* __restrict__ iw,
    const float* __restrict__ idx_cache, int q0, int qcount, int M, int base_pos,
    int score_stride, float* __restrict__ scores) {
    const int qb = int(blockIdx.x);
    if (qb >= qcount) return;
    const int gt = q0 + qb;
    if (gt >= M) return;
    const int pos = base_pos + gt;
    const int tid = int(threadIdx.x);
    __shared__ float sqi[512];
    __shared__ float siw[4];
    for (int i = tid; i < 512; i += 256) sqi[i] = qi[size_t(gt) * 512 + i];
    if (tid < 4) siw[tid] = iw[size_t(gt) * 4 + tid];
    __syncthreads();
    float* srow = scores + size_t(qb) * size_t(score_stride);
    for (int j = tid; j <= pos; j += 256) {
        const float* kj = idx_cache + size_t(j) * kIdxDim;
        float sh[4];
#pragma unroll 1
        for (int h = 0; h < 4; ++h) {
            const float* qh = sqi + h * kIdxDim;
            float p[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) {
                const int d0 = l * 4;
                float a = 0.f;
                a = fmaf(qh[d0 + 0], kj[d0 + 0], a);
                a = fmaf(qh[d0 + 1], kj[d0 + 1], a);
                a = fmaf(qh[d0 + 2], kj[d0 + 2], a);
                a = fmaf(qh[d0 + 3], kj[d0 + 3], a);
                p[l] = a;
            }
#pragma unroll
            for (int l = 0; l < 16; ++l) p[l] = p[l] + p[l + 16];
#pragma unroll
            for (int l = 0; l < 8; ++l) p[l] = p[l] + p[l + 8];
#pragma unroll
            for (int l = 0; l < 4; ++l) p[l] = p[l] + p[l + 4];
#pragma unroll
            for (int l = 0; l < 2; ++l) p[l] = p[l] + p[l + 2];
            sh[h] = p[0] + p[1];
        }
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h)
            if (sh[h] > 0.f) s += siw[h] * sh[h];
        srow[j] = s;
    }
}

__device__ __forceinline__ void idx_bitonic_sort_u32(uint32_t* v, int n, int tid) {
    for (int k = 2; k <= n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < n; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = v[i];
                    const uint32_t b = v[ixj];
                    const bool asc = ((i & k) == 0);
                    if (asc ? (a > b) : (a < b)) {
                        v[i] = b;
                        v[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Top-k (k=2048, tie lower index) selection from scores[0..nctx), output sorted
// ascending indices. One CTA (256 threads) per query.
//
// Wave 4B Q6: two-pass selection. Pass 0 builds the top-11-bit histogram and
// locates the threshold bin. Pass 1 scans scores once, collecting the indices
// strictly above the threshold bin (<=2047) and the threshold-bin indices
// (<=2048; overflow falls back to the legacy global radix path). The exact
// 32-bit threshold is resolved with three shared radix passes (8/8/5 bits,
// 256-bin histogram) over the bin candidates, survivors are compacted in
// index order after a small shared bitonic sort (needed only for exact tie
// ordering), and the final 2048 selected indices are bitonic-sorted ascending
// into out_sel.
//
// Wave 5B C1: pass 1 replaces the two scalar shared atomicAdd counters
// (65,550 serialized atomics/CTA) with warp-ballot compaction + one
// warp-aggregated atomicAdd pair per warp per 1024 elements; the threshold
// resolution caches <=2048 candidate keys in registers and selects bins via a
// parallel descending prefix scan. Candidate list order is irrelevant to the
// result (ties are index-sorted before partial selection, final output is
// bitonic-sorted), so top-2048 sel[] is bit-identical to the legacy path.
// (Pass-0 plain shared atomicAdd measured 2.4x faster than __match_any_sync
// aggregation on sm_86; see test notes.)
__global__ void __launch_bounds__(256) idx_select_kernel(
    const float* __restrict__ scores, int score_stride, int nctx0,
    int32_t* __restrict__ out_sel, int sel_stride) {
    const int tid = int(threadIdx.x);
    const float* srow0 = scores + size_t(blockIdx.x) * size_t(score_stride);
    const int nctx = nctx0 + int(blockIdx.x);
    int32_t* out_sel0 = out_sel + size_t(blockIdx.x) * size_t(sel_stride);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ uint32_t bufA[kIdxTopK];  // pass-0 histogram / above-bin list
    __shared__ uint32_t bufB[kIdxTopK];  // threshold-bin list / output
    __shared__ uint32_t rad[256];        // threshold-bin radix histogram
    __shared__ int blk[256];
    __shared__ int sh_bin;
    __shared__ int sh_above;
    __shared__ int sh_eqn;
    __shared__ int sh_hi_n;
    __shared__ int sh_bn;
    __shared__ int sh_wcnt[8];
    __shared__ int sh_kcnt[8];
    __shared__ int sh_outn;
    __shared__ int sh_weq[8];
    __shared__ int sh_wsum[8];
    // ---- Pass 0: top-11-bit histogram ----
    // Measured on sm_86: plain shared atomicAdd is at HBM roofline here
    // (~0.31 ms / 512 CTAs); __match_any_sync warp aggregation was 2.4x
    // slower (instruction/matching overhead with ~21 distinct bins per warp).
    for (int i = tid; i < 2048; i += 256) bufA[i] = 0u;
    __syncthreads();
    for (int j0 = 0; j0 < nctx; j0 += 1024) {
        uint32_t key[4];
        bool ina[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int j = j0 + s * 256 + tid;
            ina[s] = (j < nctx);
            const uint32_t u = ina[s] ? float_order_key(srow0[j]) : 0u;
            key[s] = ina[s] ? (u >> 21) : 0xFFFFFFFFu;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s)
            if (ina[s]) atomicAdd(&bufA[key[s]], 1u);
    }
    __syncthreads();
    {
        int s = 0;
        const int b0 = tid * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += int(bufA[b0 + k]);
        blk[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        int above = 0;
        int bblk = 0;
        for (int b = 255; b >= 0; --b) {
            const int c = blk[b];
            if (above + c >= kIdxTopK) { bblk = b; break; }
            above += c;
        }
        int bin = bblk * 8;
        for (int b = bblk * 8 + 7; b >= bblk * 8; --b) {
            const int c = int(bufA[b]);
            if (above + c >= kIdxTopK) { bin = b; break; }
            above += c;
        }
        sh_bin = bin;
        sh_above = above;
    }
    __syncthreads();
    const uint32_t b0v = uint32_t(sh_bin);
    const int above_n = sh_above;
    const int krem = kIdxTopK - above_n;
    uint32_t T = 0u;
    int ties_need = 0;
    bool have_t = false;
    // ---- Pass 1: single scan -> above-bin list (bufA) + bin list (bufB) ----
    // Wave 5B C1: warp-ballot compaction with one warp-aggregated atomicAdd
    // per warp per 1024 elements (replaces 65,550 serialized scalar atomics).
    // No mid-loop barriers (deterministic: positions assigned atomically per
    // warp; list order is irrelevant to the later index-sorted output).
    if (nctx >= kIdxTopK && krem >= 1 && krem <= kIdxTopK) {
        if (tid == 0) {
            sh_hi_n = 0;
            sh_bn = 0;
        }
        __syncthreads();
        // Wave 6B C8: lean pass-1 scan. Only the ~0.2% of elements in/above
        // the threshold bin (<=4096 total) touch shared atomics; the per-
        // element fast path is load + order-key + two compares, avoiding the
        // 8 __ballot_sync/__popc warp ops per 1024 elements that made the
        // previous warp-ballot compaction instruction-bound (~114 GB/s).
        // List order is irrelevant (the fast path index-sorts before tie
        // selection and bitonic-sorts the final output), so the result is
        // bit-identical to the previous implementation.
        const uint32_t bin_top = b0v;
        for (int j0 = 0; j0 < nctx; j0 += 1024) {
            uint32_t top[4];
            bool in[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = j0 + s * 256 + tid;
                in[s] = (j < nctx);
                const uint32_t u = in[s] ? float_order_key(srow0[j]) : 0u;
                top[s] = u >> 21;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (!in[s]) continue;
                const int j = j0 + s * 256 + tid;
                if (top[s] > bin_top) {
                    const int pos = atomicAdd(&sh_hi_n, 1);
                    if (pos < kIdxTopK) bufA[size_t(pos)] = uint32_t(j);
                } else if (top[s] == bin_top) {
                    const int pos = atomicAdd(&sh_bn, 1);
                    if (pos < kIdxTopK) bufB[size_t(pos)] = uint32_t(j);
                }
            }
        }
        __syncthreads();
        const int hi_n = sh_hi_n;
        const int bin_n = sh_bn;
        if (hi_n == above_n && bin_n >= krem && bin_n <= kIdxTopK) {
            // ---- Resolve exact 32-bit threshold T within <=2048 candidates ----
            // Cache the <=2048 candidate keys in registers once (avoiding 3x
            // random global gathers + key recomputation) and locate each pass's
            // threshold bin with a parallel descending prefix scan.
            int pref = int(b0v) << 21;
            int kcur = krem;
            uint32_t bkey[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ii = tid + j * 256;
                bkey[j] = (ii < bin_n)
                              ? float_order_key(srow0[bufB[size_t(ii)]])
                              : 0u;
            }
            for (int pass = 0; pass < 3; ++pass) {
                const int nbins = (pass == 2) ? 32 : 256;
                const int shift = (pass == 0) ? 13 : ((pass == 1) ? 5 : 0);
                const uint32_t fmask = (pass == 0)
                                           ? 0xFFE00000u
                                           : ((pass == 1) ? 0xFFFFE000u : 0xFFFFFFE0u);
                const uint32_t fval = uint32_t(pref);
                for (int i = tid; i < nbins; i += 256) rad[i] = 0u;
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int i = tid + j * 256;
                    if (i < bin_n) {
                        const uint32_t u = bkey[j];
                        if ((u & fmask) == fval)
                            atomicAdd(&rad[(u >> shift) & uint32_t(nbins - 1)], 1u);
                    }
                }
                __syncthreads();
                int my_c = 0;
                if (tid < nbins) my_c = int(rad[nbins - 1 - tid]);
                int wsum = my_c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, wsum, off);
                    if (lane >= off) wsum += v;
                }
                if (lane == 31) sh_wcnt[warp] = wsum;
                __syncthreads();
                int woff = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int c = sh_wcnt[w];
                    if (w < warp) woff += c;
                }
                const int incl = woff + wsum;
                const int exc = incl - my_c;
                if (tid < nbins && exc < kcur && incl >= kcur) {
                    sh_bin = nbins - 1 - tid;
                    sh_above = exc;
                    if (pass == 2) sh_eqn = my_c;
                }
                __syncthreads();
                pref |= sh_bin << shift;
                kcur -= sh_above;
            }
            T = uint32_t(pref);
            ties_need = kcur;
            // ---- Sort bin candidates by index only when the exact threshold
            //      has partially-selected ties (rare for continuous scores). ----
            if (ties_need < sh_eqn) {
                int n2 = 1;
                while (n2 < bin_n) n2 <<= 1;
                for (int i = tid; i < n2; i += 256)
                    if (i >= bin_n) bufB[size_t(i)] = 0xFFFFFFFFu;
                __syncthreads();
                idx_bitonic_sort_u32(bufB, n2, tid);
            }
            // ---- Compact selected bin survivors in index order (in place) ----
            int outn = 0;
            int eqseen = 0;
            for (int i0 = 0; i0 < bin_n; i0 += 256) {
                const int i = i0 + tid;
                const bool in = (i < bin_n);
                const uint32_t idx = in ? bufB[size_t(i)] : 0u;
                const uint32_t u = in ? float_order_key(srow0[idx]) : 0u;
                const bool gt = in && (u > T);
                const bool eq = in && (u == T);
                const unsigned gmask = __ballot_sync(0xffffffffu, gt);
                const unsigned emask = __ballot_sync(0xffffffffu, eq);
                if (lane == 0)
                    sh_wcnt[warp] = __popc(gmask) | (__popc(emask) << 16);
                __syncthreads();
                int pg = 0, pe = 0, tg = 0, te = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int c = sh_wcnt[w];
                    const int cg = c & 0xffff;
                    const int ce = c >> 16;
                    if (w < warp) { pg += cg; pe += ce; }
                    tg += cg;
                    te += ce;
                }
                const unsigned lmask = (1u << lane) - 1u;
                const int eq_before = eqseen + pe + __popc(emask & lmask);
                const bool keep = gt || (eq && eq_before < ties_need);
                const unsigned kmask = __ballot_sync(0xffffffffu, keep);
                if (lane == 0) sh_kcnt[warp] = __popc(kmask);
                __syncthreads();
                int pk = 0, tk = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int ck = sh_kcnt[w];
                    if (w < warp) pk += ck;
                    tk += ck;
                }
                if (keep) {
                    const int pos = outn + pk + __popc(kmask & lmask);
                    bufB[size_t(pos)] = idx;
                }
                outn += tk;
                eqseen += te;
                __syncthreads();
            }
            if (outn == krem) {
                // Append above-bin indices and sort the final 2048 ascending.
                for (int i = tid; i < above_n; i += 256)
                    bufB[size_t(krem + i)] = bufA[size_t(i)];
                __syncthreads();
                idx_bitonic_sort_u32(bufB, kIdxTopK, tid);
                for (int i = tid; i < kIdxTopK; i += 256)
                    out_sel0[i] = int32_t(bufB[size_t(i)]);
                have_t = true;
            }
        }
    }
    if (!have_t) {
        // Fallback: exact legacy global radix passes 1..2 + monotone gather.
        uint32_t prefix = uint32_t(sh_bin) << 21;
        int fb_krem = krem;
        if (fb_krem < 1) fb_krem = 1;
        for (int pass = 1; pass < 3; ++pass) {
            const int shift = (pass == 1) ? 10 : 0;
            const int box = (pass == 1) ? 2048 : 1024;
            const uint32_t high_mask = (pass == 1) ? 0xFFE00000u : 0xFFFFFC00u;
            for (int i = tid; i < box; i += 256) bufA[i] = 0u;
            __syncthreads();
            for (int j0 = 0; j0 < nctx; j0 += 256) {
                const int j = j0 + tid;
                const bool in = (j < nctx);
                const uint32_t u = in ? float_order_key(srow0[j]) : 0u;
                const uint32_t key =
                    (in && ((u & high_mask) == prefix)) ? ((u >> shift) & uint32_t(box - 1))
                                                        : 0xFFFFFFFFu;
                const unsigned peers = __match_any_sync(0xffffffffu, key);
                const int lidx = __ffs(peers) - 1;
                const bool leader = (key != 0xFFFFFFFFu) && (lane == lidx);
                if (leader) atomicAdd(&bufA[key], uint32_t(__popc(peers)));
            }
            __syncthreads();
            const int nb = box / 8;
            {
                int s = 0;
                if (tid < nb) {
                    const int b0 = tid * 8;
#pragma unroll
                    for (int k = 0; k < 8; ++k) s += int(bufA[b0 + k]);
                }
                blk[tid] = s;
            }
            __syncthreads();
            if (tid == 0) {
                int above = 0;
                int bb = 0;
                for (int b = nb - 1; b >= 0; --b) {
                    const int c = blk[b];
                    if (above + c >= fb_krem) { bb = b; break; }
                    above += c;
                }
                int bin = bb * 8;
                for (int b = bb * 8 + 7; b >= bb * 8; --b) {
                    const int c = int(bufA[b]);
                    if (above + c >= fb_krem) { bin = b; break; }
                    above += c;
                }
                sh_bin = bin;
                sh_above = above;
            }
            __syncthreads();
            prefix |= uint32_t(sh_bin) << shift;
            fb_krem -= sh_above;
        }
        T = prefix;
        ties_need = fb_krem;
        if (ties_need < 1) ties_need = 1;
        // ---- Monotone gather scan: outputs selected indices already ascending ----
        if (tid == 0) sh_outn = 0;
        __syncthreads();
        int eq_seen = 0;
        for (int j0 = 0; j0 < nctx; j0 += 256) {
            const int j = j0 + tid;
            const uint32_t u = (j < nctx) ? float_order_key(srow0[j]) : 0u;
            const bool in = (j < nctx);
            const bool is_eq = in && (u == T);
            const bool gt = in && (u > T);
            const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) sh_weq[warp] = __popc(eq_mask);
            __syncthreads();
            int prev_eq = 0, chunk_eq = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) prev_eq += sh_weq[w];
                chunk_eq += sh_weq[w];
            }
            const int eq_before =
                eq_seen + prev_eq + __popc(eq_mask & ((1u << lane) - 1u));
            const bool keep = gt || (is_eq && eq_before < ties_need);
            const unsigned mask = __ballot_sync(0xffffffffu, keep);
            if (lane == 0) sh_wsum[warp] = __popc(mask);
            __syncthreads();
            int cnt = 0, prev = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) prev += sh_wsum[w];
                cnt += sh_wsum[w];
            }
            if (keep) {
                const int pos = sh_outn + prev + __popc(mask & ((1u << lane) - 1u));
                out_sel0[pos] = j;
            }
            __syncthreads();
            if (tid == 0) sh_outn += cnt;
            eq_seen += chunk_eq;
            __syncthreads();
        }
    }
}
constexpr int kIdxSelKCand = 4096;

// Wave 6B: fast exact indexer top-k selection. A 1024-sample two-level
// (22-bit) threshold preselects <=4096 candidates in one atomic-light
// streaming pass (warp-ballot aggregated appends); exact top-2048 is then
// resolved by 4-pass radix select over the candidate indices with the same
// (key desc, index asc) tie rules and bitonic output sort as the reference
// kernel. Any overflow/underflow/giant-tie case falls back bit-exactly to the
// original two-pass body (kept verbatim below).
__global__ void __launch_bounds__(256) idx_select_fast_kernel(
    const float* __restrict__ scores, int score_stride, int nctx0,
    int32_t* __restrict__ out_sel, int sel_stride) {
    const int tid = int(threadIdx.x);
    const float* srow0 = scores + size_t(blockIdx.x) * size_t(score_stride);
    const int nctx = nctx0 + int(blockIdx.x);
    int32_t* out_sel0 = out_sel + size_t(blockIdx.x) * size_t(sel_stride);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ uint32_t bufA[kIdxTopK];
    __shared__ uint32_t bufB[kIdxTopK];
    __shared__ uint32_t rad[256];
    __shared__ int blk[256];
    __shared__ int sh_bin;
    __shared__ int sh_above;
    __shared__ int sh_eqn;
    __shared__ int sh_hi_n;
    __shared__ int sh_bn;
    __shared__ int sh_wcnt[8];
    __shared__ int sh_kcnt[8];
    __shared__ int sh_outn;
    __shared__ int sh_weq[8];
    __shared__ int sh_wsum[8];
    __shared__ uint32_t sh_cand[kIdxSelKCand];
    __shared__ uint32_t sh_T0;
    __shared__ int sh_cnt;
    __shared__ int sh_ovf;
    bool fast_done = false;
    if (nctx <= kIdxSelKCand) {
        // Small row: all elements are candidates.
        for (int i = tid; i < nctx; i += 256) sh_cand[size_t(i)] = uint32_t(i);
        if (tid == 0) { sh_cnt = nctx; sh_ovf = 0; }
        __syncthreads();
    } else {
        constexpr int kSamp = 1024;
        for (int i = tid; i < kIdxTopK; i += 256) bufA[i] = 0u;
        if (tid == 0) { sh_cnt = 0; sh_ovf = 0; }
        __syncthreads();
        // Sample keys into sh_cand[0..1023] (reused later for candidates).
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint32_t ii = uint32_t(tid + s * 256);
            const uint32_t h = ii * 2654435761u + 0x9e3779b9u;
            const int j = int((uint64_t(h) * uint64_t(nctx)) >> 32);
            const uint32_t u = float_order_key(srow0[j]);
            sh_cand[size_t(ii)] = u;
            atomicAdd(&bufA[u >> 21], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int target = 3000;
            if (target > nctx) target = nctx;
            int rs = (kSamp * target + nctx - 1) / nctx;
            if (rs < 1) rs = 1;
            if (rs > kSamp) rs = kSamp;
            int acc = 0, b = 0;
            for (int x = 2047; x >= 0; --x) {
                const int c = int(bufA[x]);
                if (acc + c >= rs) { b = x; break; }
                acc += c;
            }
            sh_bin = b;
            sh_above = rs - acc;  // sample rank within bin b
        }
        __syncthreads();
        const uint32_t b1 = uint32_t(sh_bin);
        const int rank_b = sh_above;
        for (int i = tid; i < kIdxTopK; i += 256) bufA[i] = 0u;
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int i = tid + s * 256;
            const uint32_t u = sh_cand[size_t(i)];
            if ((u >> 21) == b1) atomicAdd(&bufA[(u >> 10) & 2047u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, b = 0;
            for (int x = 2047; x >= 0; --x) {
                const int c = int(bufA[x]);
                if (acc + c >= rank_b) { b = x; break; }
                acc += c;
            }
            sh_T0 = (b1 << 21) | (uint32_t(b) << 10);
        }
        __syncthreads();
        const uint32_t T0 = sh_T0;
        // One streaming pass collecting candidate indices with key >= T0.
        for (int j0 = 0; j0 < nctx; j0 += 1024) {
            uint32_t k[4];
            int jj[4];
            bool in[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = j0 + s * 256 + tid;
                in[s] = (j < nctx);
                jj[s] = j;
                k[s] = in[s] ? float_order_key(srow0[j]) : 0u;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const bool pass = in[s] && (k[s] >= T0);
                const unsigned m = __ballot_sync(0xffffffffu, pass);
                if (m) {
                    int base = 0;
                    if (lane == 0) base = atomicAdd(&sh_cnt, __popc(m));
                    base = __shfl_sync(0xffffffffu, base, 0);
                    if (pass) {
                        const int pos = base + __popc(m & ((1u << lane) - 1u));
                        if (pos < kIdxSelKCand)
                            sh_cand[size_t(pos)] = uint32_t(jj[s]);
                        else
                            sh_ovf = 1;
                    }
                }
            }
        }
        __syncthreads();
    }
    const int nc = sh_cnt;
    if (!sh_ovf && nc >= kIdxTopK && nc <= kIdxSelKCand) {
        uint32_t pref = 0u, pmask = 0u;
        int need = kIdxTopK;
        int count_eq = 0;
        bool ok = true;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - 8 * pass;
            for (int i = tid; i < 256; i += 256) rad[i] = 0u;
            __syncthreads();
            for (int ci = tid; ci < nc; ci += 256) {
                const uint32_t u = float_order_key(srow0[sh_cand[size_t(ci)]]);
                if (pass == 0 || ((u & pmask) == pref))
                    atomicAdd(&rad[(u >> shift) & 255u], 1u);
            }
            __syncthreads();
            if (tid == 0) {
                int acc = 0, b = 255;
                for (int x = 255; x >= 0; --x) {
                    const int c = int(rad[x]);
                    if (acc + c >= need) { b = x; break; }
                    acc += c;
                }
                sh_bin = b;
                sh_above = acc;
            }
            __syncthreads();
            pref |= uint32_t(sh_bin) << shift;
            pmask |= 0xFFu << shift;
            need -= sh_above;
            if (pass == 3) count_eq = int(rad[sh_bin]);
        }
        const uint32_t T = pref;
        if (count_eq <= 0) ok = false;
        if (ok && need < count_eq && count_eq > kIdxTopK) ok = false;
        if (ok) {
            if (need < count_eq) {
                if (tid == 0) sh_bn = 0;
                __syncthreads();
                for (int ci = tid; ci < nc; ci += 256) {
                    const uint32_t idx = sh_cand[size_t(ci)];
                    if (float_order_key(srow0[idx]) == T) {
                        const int pos = atomicAdd(&sh_bn, 1);
                        bufA[size_t(pos)] = idx;
                    }
                }
                __syncthreads();
                int n2 = 1;
                while (n2 < count_eq) n2 <<= 1;
                for (int i = tid; i < n2; i += 256)
                    if (i >= count_eq) bufA[size_t(i)] = 0xFFFFFFFFu;
                __syncthreads();
                idx_bitonic_sort_u32(bufA, n2, tid);
                if (tid == 0) sh_outn = 0;
                __syncthreads();
                for (int ci = tid; ci < nc; ci += 256) {
                    const uint32_t idx = sh_cand[size_t(ci)];
                    if (float_order_key(srow0[idx]) > T) {
                        const int pos = atomicAdd(&sh_outn, 1);
                        bufB[size_t(pos)] = idx;
                    }
                }
                __syncthreads();
                for (int i = tid; i < need; i += 256)
                    bufB[size_t(sh_outn + i)] = bufA[size_t(i)];
                __syncthreads();
                if (sh_outn + need != kIdxTopK) ok = false;
            } else {
                if (tid == 0) sh_outn = 0;
                __syncthreads();
                for (int ci = tid; ci < nc; ci += 256) {
                    const uint32_t idx = sh_cand[size_t(ci)];
                    if (float_order_key(srow0[idx]) >= T) {
                        const int pos = atomicAdd(&sh_outn, 1);
                        if (pos < kIdxTopK) bufB[size_t(pos)] = idx;
                    }
                }
                __syncthreads();
                if (sh_outn != kIdxTopK) ok = false;
            }
            if (ok) {
                idx_bitonic_sort_u32(bufB, kIdxTopK, tid);
                for (int i = tid; i < kIdxTopK; i += 256)
                    out_sel0[i] = int32_t(bufB[size_t(i)]);
                fast_done = true;
            }
        }
    }
    if (fast_done) return;
    // ---- Pass 0: top-11-bit histogram ----
    // Measured on sm_86: plain shared atomicAdd is at HBM roofline here
    // (~0.31 ms / 512 CTAs); __match_any_sync warp aggregation was 2.4x
    // slower (instruction/matching overhead with ~21 distinct bins per warp).
    for (int i = tid; i < 2048; i += 256) bufA[i] = 0u;
    __syncthreads();
    for (int j0 = 0; j0 < nctx; j0 += 1024) {
        uint32_t key[4];
        bool ina[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int j = j0 + s * 256 + tid;
            ina[s] = (j < nctx);
            const uint32_t u = ina[s] ? float_order_key(srow0[j]) : 0u;
            key[s] = ina[s] ? (u >> 21) : 0xFFFFFFFFu;
        }
#pragma unroll
        for (int s = 0; s < 4; ++s)
            if (ina[s]) atomicAdd(&bufA[key[s]], 1u);
    }
    __syncthreads();
    {
        int s = 0;
        const int b0 = tid * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) s += int(bufA[b0 + k]);
        blk[tid] = s;
    }
    __syncthreads();
    if (tid == 0) {
        int above = 0;
        int bblk = 0;
        for (int b = 255; b >= 0; --b) {
            const int c = blk[b];
            if (above + c >= kIdxTopK) { bblk = b; break; }
            above += c;
        }
        int bin = bblk * 8;
        for (int b = bblk * 8 + 7; b >= bblk * 8; --b) {
            const int c = int(bufA[b]);
            if (above + c >= kIdxTopK) { bin = b; break; }
            above += c;
        }
        sh_bin = bin;
        sh_above = above;
    }
    __syncthreads();
    const uint32_t b0v = uint32_t(sh_bin);
    const int above_n = sh_above;
    const int krem = kIdxTopK - above_n;
    uint32_t T = 0u;
    int ties_need = 0;
    bool have_t = false;
    // ---- Pass 1: single scan -> above-bin list (bufA) + bin list (bufB) ----
    // Wave 5B C1: warp-ballot compaction with one warp-aggregated atomicAdd
    // per warp per 1024 elements (replaces 65,550 serialized scalar atomics).
    // No mid-loop barriers (deterministic: positions assigned atomically per
    // warp; list order is irrelevant to the later index-sorted output).
    if (nctx >= kIdxTopK && krem >= 1 && krem <= kIdxTopK) {
        if (tid == 0) {
            sh_hi_n = 0;
            sh_bn = 0;
        }
        __syncthreads();
        // Wave 6B C8: lean pass-1 scan. Only the ~0.2% of elements in/above
        // the threshold bin (<=4096 total) touch shared atomics; the per-
        // element fast path is load + order-key + two compares, avoiding the
        // 8 __ballot_sync/__popc warp ops per 1024 elements that made the
        // previous warp-ballot compaction instruction-bound (~114 GB/s).
        // List order is irrelevant (the fast path index-sorts before tie
        // selection and bitonic-sorts the final output), so the result is
        // bit-identical to the previous implementation.
        const uint32_t bin_top = b0v;
        for (int j0 = 0; j0 < nctx; j0 += 1024) {
            uint32_t top[4];
            bool in[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int j = j0 + s * 256 + tid;
                in[s] = (j < nctx);
                const uint32_t u = in[s] ? float_order_key(srow0[j]) : 0u;
                top[s] = u >> 21;
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                if (!in[s]) continue;
                const int j = j0 + s * 256 + tid;
                if (top[s] > bin_top) {
                    const int pos = atomicAdd(&sh_hi_n, 1);
                    if (pos < kIdxTopK) bufA[size_t(pos)] = uint32_t(j);
                } else if (top[s] == bin_top) {
                    const int pos = atomicAdd(&sh_bn, 1);
                    if (pos < kIdxTopK) bufB[size_t(pos)] = uint32_t(j);
                }
            }
        }
        __syncthreads();
        const int hi_n = sh_hi_n;
        const int bin_n = sh_bn;
        if (hi_n == above_n && bin_n >= krem && bin_n <= kIdxTopK) {
            // ---- Resolve exact 32-bit threshold T within <=2048 candidates ----
            // Cache the <=2048 candidate keys in registers once (avoiding 3x
            // random global gathers + key recomputation) and locate each pass's
            // threshold bin with a parallel descending prefix scan.
            int pref = int(b0v) << 21;
            int kcur = krem;
            uint32_t bkey[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int ii = tid + j * 256;
                bkey[j] = (ii < bin_n)
                              ? float_order_key(srow0[bufB[size_t(ii)]])
                              : 0u;
            }
            for (int pass = 0; pass < 3; ++pass) {
                const int nbins = (pass == 2) ? 32 : 256;
                const int shift = (pass == 0) ? 13 : ((pass == 1) ? 5 : 0);
                const uint32_t fmask = (pass == 0)
                                           ? 0xFFE00000u
                                           : ((pass == 1) ? 0xFFFFE000u : 0xFFFFFFE0u);
                const uint32_t fval = uint32_t(pref);
                for (int i = tid; i < nbins; i += 256) rad[i] = 0u;
                __syncthreads();
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int i = tid + j * 256;
                    if (i < bin_n) {
                        const uint32_t u = bkey[j];
                        if ((u & fmask) == fval)
                            atomicAdd(&rad[(u >> shift) & uint32_t(nbins - 1)], 1u);
                    }
                }
                __syncthreads();
                int my_c = 0;
                if (tid < nbins) my_c = int(rad[nbins - 1 - tid]);
                int wsum = my_c;
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const int v = __shfl_up_sync(0xffffffffu, wsum, off);
                    if (lane >= off) wsum += v;
                }
                if (lane == 31) sh_wcnt[warp] = wsum;
                __syncthreads();
                int woff = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int c = sh_wcnt[w];
                    if (w < warp) woff += c;
                }
                const int incl = woff + wsum;
                const int exc = incl - my_c;
                if (tid < nbins && exc < kcur && incl >= kcur) {
                    sh_bin = nbins - 1 - tid;
                    sh_above = exc;
                    if (pass == 2) sh_eqn = my_c;
                }
                __syncthreads();
                pref |= sh_bin << shift;
                kcur -= sh_above;
            }
            T = uint32_t(pref);
            ties_need = kcur;
            // ---- Sort bin candidates by index only when the exact threshold
            //      has partially-selected ties (rare for continuous scores). ----
            if (ties_need < sh_eqn) {
                int n2 = 1;
                while (n2 < bin_n) n2 <<= 1;
                for (int i = tid; i < n2; i += 256)
                    if (i >= bin_n) bufB[size_t(i)] = 0xFFFFFFFFu;
                __syncthreads();
                idx_bitonic_sort_u32(bufB, n2, tid);
            }
            // ---- Compact selected bin survivors in index order (in place) ----
            int outn = 0;
            int eqseen = 0;
            for (int i0 = 0; i0 < bin_n; i0 += 256) {
                const int i = i0 + tid;
                const bool in = (i < bin_n);
                const uint32_t idx = in ? bufB[size_t(i)] : 0u;
                const uint32_t u = in ? float_order_key(srow0[idx]) : 0u;
                const bool gt = in && (u > T);
                const bool eq = in && (u == T);
                const unsigned gmask = __ballot_sync(0xffffffffu, gt);
                const unsigned emask = __ballot_sync(0xffffffffu, eq);
                if (lane == 0)
                    sh_wcnt[warp] = __popc(gmask) | (__popc(emask) << 16);
                __syncthreads();
                int pg = 0, pe = 0, tg = 0, te = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int c = sh_wcnt[w];
                    const int cg = c & 0xffff;
                    const int ce = c >> 16;
                    if (w < warp) { pg += cg; pe += ce; }
                    tg += cg;
                    te += ce;
                }
                const unsigned lmask = (1u << lane) - 1u;
                const int eq_before = eqseen + pe + __popc(emask & lmask);
                const bool keep = gt || (eq && eq_before < ties_need);
                const unsigned kmask = __ballot_sync(0xffffffffu, keep);
                if (lane == 0) sh_kcnt[warp] = __popc(kmask);
                __syncthreads();
                int pk = 0, tk = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    const int ck = sh_kcnt[w];
                    if (w < warp) pk += ck;
                    tk += ck;
                }
                if (keep) {
                    const int pos = outn + pk + __popc(kmask & lmask);
                    bufB[size_t(pos)] = idx;
                }
                outn += tk;
                eqseen += te;
                __syncthreads();
            }
            if (outn == krem) {
                // Append above-bin indices and sort the final 2048 ascending.
                for (int i = tid; i < above_n; i += 256)
                    bufB[size_t(krem + i)] = bufA[size_t(i)];
                __syncthreads();
                idx_bitonic_sort_u32(bufB, kIdxTopK, tid);
                for (int i = tid; i < kIdxTopK; i += 256)
                    out_sel0[i] = int32_t(bufB[size_t(i)]);
                have_t = true;
            }
        }
    }
    if (!have_t) {
        // Fallback: exact legacy global radix passes 1..2 + monotone gather.
        uint32_t prefix = uint32_t(sh_bin) << 21;
        int fb_krem = krem;
        if (fb_krem < 1) fb_krem = 1;
        for (int pass = 1; pass < 3; ++pass) {
            const int shift = (pass == 1) ? 10 : 0;
            const int box = (pass == 1) ? 2048 : 1024;
            const uint32_t high_mask = (pass == 1) ? 0xFFE00000u : 0xFFFFFC00u;
            for (int i = tid; i < box; i += 256) bufA[i] = 0u;
            __syncthreads();
            for (int j0 = 0; j0 < nctx; j0 += 256) {
                const int j = j0 + tid;
                const bool in = (j < nctx);
                const uint32_t u = in ? float_order_key(srow0[j]) : 0u;
                const uint32_t key =
                    (in && ((u & high_mask) == prefix)) ? ((u >> shift) & uint32_t(box - 1))
                                                        : 0xFFFFFFFFu;
                const unsigned peers = __match_any_sync(0xffffffffu, key);
                const int lidx = __ffs(peers) - 1;
                const bool leader = (key != 0xFFFFFFFFu) && (lane == lidx);
                if (leader) atomicAdd(&bufA[key], uint32_t(__popc(peers)));
            }
            __syncthreads();
            const int nb = box / 8;
            {
                int s = 0;
                if (tid < nb) {
                    const int b0 = tid * 8;
#pragma unroll
                    for (int k = 0; k < 8; ++k) s += int(bufA[b0 + k]);
                }
                blk[tid] = s;
            }
            __syncthreads();
            if (tid == 0) {
                int above = 0;
                int bb = 0;
                for (int b = nb - 1; b >= 0; --b) {
                    const int c = blk[b];
                    if (above + c >= fb_krem) { bb = b; break; }
                    above += c;
                }
                int bin = bb * 8;
                for (int b = bb * 8 + 7; b >= bb * 8; --b) {
                    const int c = int(bufA[b]);
                    if (above + c >= fb_krem) { bin = b; break; }
                    above += c;
                }
                sh_bin = bin;
                sh_above = above;
            }
            __syncthreads();
            prefix |= uint32_t(sh_bin) << shift;
            fb_krem -= sh_above;
        }
        T = prefix;
        ties_need = fb_krem;
        if (ties_need < 1) ties_need = 1;
        // ---- Monotone gather scan: outputs selected indices already ascending ----
        if (tid == 0) sh_outn = 0;
        __syncthreads();
        int eq_seen = 0;
        for (int j0 = 0; j0 < nctx; j0 += 256) {
            const int j = j0 + tid;
            const uint32_t u = (j < nctx) ? float_order_key(srow0[j]) : 0u;
            const bool in = (j < nctx);
            const bool is_eq = in && (u == T);
            const bool gt = in && (u > T);
            const unsigned eq_mask = __ballot_sync(0xffffffffu, is_eq);
            if (lane == 0) sh_weq[warp] = __popc(eq_mask);
            __syncthreads();
            int prev_eq = 0, chunk_eq = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) prev_eq += sh_weq[w];
                chunk_eq += sh_weq[w];
            }
            const int eq_before =
                eq_seen + prev_eq + __popc(eq_mask & ((1u << lane) - 1u));
            const bool keep = gt || (is_eq && eq_before < ties_need);
            const unsigned mask = __ballot_sync(0xffffffffu, keep);
            if (lane == 0) sh_wsum[warp] = __popc(mask);
            __syncthreads();
            int cnt = 0, prev = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < warp) prev += sh_wsum[w];
                cnt += sh_wsum[w];
            }
            if (keep) {
                const int pos = sh_outn + prev + __popc(mask & ((1u << lane) - 1u));
                out_sel0[pos] = j;
            }
            __syncthreads();
            if (tid == 0) sh_outn += cnt;
            eq_seen += chunk_eq;
            __syncthreads();
        }
    }

}

inline void idx_select_dispatch(const float* scores, int score_stride, int nctx0, int Q,
                                int32_t* out_sel, int sel_stride, cudaStream_t stream = 0) {
    if (Q <= 0) return;
    static const bool fast_ok = []() {
        const char* e = std::getenv("M5PF_IDX_FAST");
        // Measured on sm_86: this candidate kernel is ~2x slower than
        // idx_select_kernel at 8K/16K (0.103/0.295 s vs 0.052/0.155 s);
        // keep it opt-in only (selftest still bit-compares it exactly).
        return e && *e && std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0;
    }();
    if (fast_ok)
        idx_select_fast_kernel<<<Q, 256, 0, stream>>>(scores, score_stride, nctx0, out_sel,
                                                      sel_stride);
    else
        idx_select_kernel<<<Q, 256, 0, stream>>>(scores, score_stride, nctx0, out_sel,
                                                 sel_stride);
}

template <bool KV16>
__global__ void __launch_bounds__(128) attn_query_kernel(
    const float* __restrict__ q, float* __restrict__ attn_out,
    const KvT<KV16>* __restrict__ kv, int t0, int qcount, int base_pos,
    const int32_t* __restrict__ sel_tile, int sel_stride) {
    const int qb = int(blockIdx.x);
    if (qb >= qcount) return;
    const int t = t0 + qb;
    const int pos = base_pos + t;
    const int tid = int(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* qrow = q + size_t(t) * (kQHeads * kHeadDim);
    const int32_t* sel = (pos >= kIdxTopK) ? (sel_tile + size_t(t) * sel_stride) : nullptr;
    const int nsel = sel ? kIdxTopK : (pos + 1);
    float qv[4][8];
    float acc[4][8];
    float m[4], lsum[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int hh = warp * 4 + h;
        const float* qp = qrow + hh * kHeadDim + lane * 8;
        const float4 a = *reinterpret_cast<const float4*>(qp);
        const float4 c = *reinterpret_cast<const float4*>(qp + 4);
        qv[h][0] = a.x; qv[h][1] = a.y; qv[h][2] = a.z; qv[h][3] = a.w;
        qv[h][4] = c.x; qv[h][5] = c.y; qv[h][6] = c.z; qv[h][7] = c.w;
#pragma unroll
        for (int i = 0; i < 8; ++i) acc[h][i] = 0.f;
        m[h] = -1e30f;
        lsum[h] = 0.f;
    }
    constexpr float scale = 1.0f / 16.0f;
    for (int jj = 0; jj < nsel; ++jj) {
        const int key = sel ? sel[jj] : jj;
        const KvT<KV16>* kp = kv + size_t(key) * kKVDim + lane * 8;
        const KvT<KV16>* vp = kp + kHeadDim;
        float k8[8], v8[8];
        if constexpr (KV16) {
            const uint4 ku = *reinterpret_cast<const uint4*>(kp);
            const uint4 vu = *reinterpret_cast<const uint4*>(vp);
            const uint32_t kw[4] = {ku.x, ku.y, ku.z, ku.w};
            const uint32_t vw[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 hk = *reinterpret_cast<const __half2*>(&kw[i]);
                const __half2 hv = *reinterpret_cast<const __half2*>(&vw[i]);
                const float2 fk = __half22float2(hk);
                const float2 fv = __half22float2(hv);
                k8[2 * i] = fk.x; k8[2 * i + 1] = fk.y;
                v8[2 * i] = fv.x; v8[2 * i + 1] = fv.y;
            }
        } else {
            const float4 k0 = *reinterpret_cast<const float4*>(kp);
            const float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
            const float4 v0 = *reinterpret_cast<const float4*>(vp);
            const float4 v1 = *reinterpret_cast<const float4*>(vp + 4);
            k8[0] = k0.x; k8[1] = k0.y; k8[2] = k0.z; k8[3] = k0.w;
            k8[4] = k1.x; k8[5] = k1.y; k8[6] = k1.z; k8[7] = k1.w;
            v8[0] = v0.x; v8[1] = v0.y; v8[2] = v0.z; v8[3] = v0.w;
            v8[4] = v1.x; v8[5] = v1.y; v8[6] = v1.z; v8[7] = v1.w;
        }
        float dots[4];
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[h][i], k8[i], dot);
            dots[h] = dot;
        }
#pragma unroll
        for (int h = 0; h < 4; ++h) dots[h] = warp_sum_f(dots[h]) * scale;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float oldm = m[h];
            const float d = dots[h];
            float newm, corr, wgt;
            if (d > oldm) {
                newm = d;
                corr = expf(oldm - d);
                wgt = 1.0f;
            } else {
                newm = oldm;
                corr = 1.0f;
                wgt = expf(d - oldm);
            }
            lsum[h] = lsum[h] * corr + wgt;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc[h][i] = fmaf(acc[h][i], corr, wgt * v8[i]);
            m[h] = newm;
        }
    }
    float* orow = attn_out + size_t(t) * (kQHeads * kHeadDim);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const int hh = warp * 4 + h;
        const float inv = 1.0f / lsum[h];
        float* op = orow + hh * kHeadDim + lane * 8;
        float4 a, c;
        a.x = acc[h][0] * inv; a.y = acc[h][1] * inv;
        a.z = acc[h][2] * inv; a.w = acc[h][3] * inv;
        c.x = acc[h][4] * inv; c.y = acc[h][5] * inv;
        c.z = acc[h][6] * inv; c.w = acc[h][7] * inv;
        *reinterpret_cast<float4*>(op) = a;
        *reinterpret_cast<float4*>(op + 4) = c;
    }
}

// ---------------------------------------------------------------------------
// MoE kernels
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256) router_topk_kernel(
    const float* __restrict__ glog, const float* __restrict__ bias, int M,
    float routed_scale, int32_t* __restrict__ ids, float* __restrict__ wts,
    int32_t* __restrict__ counts) {
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int t = int(blockIdx.x) * 8 + warp;
    if (t >= M) return;
    const float* gl = glog + size_t(t) * kExperts;
    float key[16], sig[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        const float g = gl[e];
        const float s = 1.0f / (1.0f + expf(-g));
        sig[i] = s;
        key[i] = s + bias[e];
    }
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bv = -1e30f;
        int be = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int e = lane + 32 * i;
            const float v = key[i];
            if (v > bv || (v == bv && e < be)) { bv = v; be = e; }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oe = __shfl_xor_sync(0xffffffffu, be, off);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (lane + 32 * i == be) key[i] = -CUDART_INF_F;
        }
        if (lane == 0) {
            ids[size_t(t) * kTopK + k] = be;
            atomicAdd(&counts[be], 1);
        }
    }
    if (lane == 0) {
        float wsum = 0.f;
        float wv[kTopK];
#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            const int e = ids[size_t(t) * kTopK + k];
            const float g = gl[e];
            const float s = 1.0f / (1.0f + expf(-g));
            wv[k] = s;
            wsum += s;
        }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
            wts[size_t(t) * kTopK + k] = wv[k] / wsum * routed_scale;
    }
}

__global__ void __launch_bounds__(512) moe_prefix_kernel(
    const int32_t* __restrict__ counts, int32_t* __restrict__ offsets,
    int32_t* __restrict__ cursor) {
    __shared__ int sc[512];
    const int tid = int(threadIdx.x);
    const int x = counts[tid];
    sc[tid] = x;
    __syncthreads();
    for (int off = 1; off < 512; off <<= 1) {
        const int y = (tid >= off) ? sc[tid - off] : 0;
        __syncthreads();
        sc[tid] += y;
        __syncthreads();
    }
    const int incl = sc[tid];
    offsets[tid] = incl - x;
    cursor[tid] = incl - x;
    if (tid == 511) offsets[512] = incl;
}

struct MoeRoute {
    int32_t tok;
    int32_t rid;
    float w;
    int32_t pad;
};

__global__ void __launch_bounds__(256) moe_scatter_kernel(
    const int32_t* __restrict__ ids, const float* __restrict__ wts, int total,
    int32_t* __restrict__ cursor, MoeRoute* __restrict__ routes) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx >= total) return;
    const int e = ids[idx];
    const int pos = atomicAdd(&cursor[e], 1);
    MoeRoute r;
    r.tok = idx / kTopK;
    r.rid = idx;
    r.w = wts[idx];
    r.pad = 0;
    routes[pos] = r;
}

constexpr int kMoeCap = 256;
constexpr int kHeavySlice = 4096;
constexpr int kMoeSlots = 4;  // token tiles per warp: 8 warps * 4 * 8 = 256
constexpr int kExpertBn = 64;  // output rows per row tile (4 m-tiles)
constexpr int kExpertWsmBytes = 64 * 132 * 4;
constexpr int kExpertOutBufBytes = 8 * 8 * 16 * 4;

template <int TUP, int TDN>
__global__ void __launch_bounds__(256, 1) moe_expert_kernel(
    const uint8_t* const* __restrict__ up_ptrs,
    const uint8_t* const* __restrict__ down_ptrs, uint64_t up_row_bytes,
    uint64_t down_row_bytes, const float* __restrict__ latent_in,
    const MoeRoute* __restrict__ routes, const int32_t* __restrict__ counts,
    const int32_t* __restrict__ offsets, int32_t* __restrict__ expert_counter,
    const int32_t* __restrict__ expert_sched, int n_sched, int M,
    uint16_t* __restrict__ xslots, uint16_t* __restrict__ hslots,
    float* __restrict__ edown) {
    (void)M;
    (void)up_row_bytes;
    (void)down_row_bytes;
    constexpr int UP_BB = PfBlockInfo<TUP>::kBytes;
    constexpr int DN_BB = PfBlockInfo<TDN>::kBytes;
    constexpr int UP_CHUNK = 64 * UP_BB;
    constexpr int DN_CHUNK = 64 * DN_BB;
    constexpr int UP_N16 = UP_CHUNK / 16;
    constexpr int DN_N16 = DN_CHUNK / 16;
    constexpr int UP_STAGE = 2 * 3 * UP_CHUNK;  // double-buffered 3-chunk rowtiles
    constexpr int DN_STAGE = 2 * 2 * DN_CHUNK;  // double-buffered 2-chunk groups
    constexpr int STAGE_BYTES = UP_STAGE > DN_STAGE ? UP_STAGE : DN_STAGE;
    extern __shared__ __align__(16) uint8_t smem_moe[];
    uint8_t* stage_base = smem_moe;
    uint32_t* wsm = reinterpret_cast<uint32_t*>(smem_moe + STAGE_BYTES);
    float* outbuf = reinterpret_cast<float*>(smem_moe + STAGE_BYTES + kExpertWsmBytes);
    int32_t* s_tok = reinterpret_cast<int32_t*>(smem_moe + STAGE_BYTES +
                                                kExpertWsmBytes + kExpertOutBufBytes);
    int32_t* s_rid = s_tok + kMoeCap;
    float* s_w = reinterpret_cast<float*>(s_rid + kMoeCap);
    __shared__ int s_expert;
    const int tid = int(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t4 = lane & 3;
    const int slot = int(blockIdx.x);
    uint16_t* Xslot = xslots + size_t(slot) * kMoeCap * kLatent;
    uint16_t* Hslot = hslots + size_t(slot) * kMoeCap * kExpertHidden;
    (void)expert_counter;
    (void)s_expert;
    for (int pos = int(blockIdx.x); pos < n_sched; pos += int(gridDim.x)) {
        const int e = expert_sched ? expert_sched[pos] : pos;
        const int n_e = counts[e];
        const int off = offsets[e];
        for (int p0 = 0; p0 < n_e; p0 += kMoeCap) {
            const int n_cur = min(kMoeCap, n_e - p0);
            for (int i = tid; i < n_cur; i += 256) {
                const MoeRoute rt = routes[off + p0 + i];
                s_tok[i] = rt.tok;
                s_rid[i] = rt.rid;
                s_w[i] = rt.w;
            }
            __syncthreads();
            {
                const int totalx = n_cur * kLatent;
                for (int idx = tid; idx < totalx; idx += 256) {
                    const int i = idx / kLatent;
                    const int d = idx - i * kLatent;
                    const float vv = latent_in[size_t(s_tok[i]) * kLatent + d];
                    Xslot[size_t(i) * kLatent + d] = __half_as_ushort(__float2half(vv));
                }
            }
            __syncthreads();
            const int T = (n_cur + 7) >> 3;
            const uint8_t* upW = up_ptrs[e];
            const uint8_t* downW = down_ptrs[e];

            // ---------------- UP: [4096 x 768], 64-row tiles ----------------
            auto issue_up_rowt = [&](int rowt_i, int stage_idx) {
                uint8_t* dst = stage_base + size_t(stage_idx) * 3 * UP_CHUNK;
                const uint8_t* src = upW + size_t(rowt_i) * 3 * UP_CHUNK;
                const int n16 = 3 * UP_N16;
                for (int i = tid; i < n16; i += 256)
                    pf_cp_async_16(dst + i * 16, src + i * 16);
            };
            issue_up_rowt(0, 0);
            pf_cp_async_commit();
            for (int rowt = 0; rowt < 64; ++rowt) {
                const int row0 = rowt * 64;
                const int cur = rowt & 1;
                if (rowt + 1 < 64) {
                    issue_up_rowt(rowt + 1, cur ^ 1);
                    pf_cp_async_commit();
                    pf_cp_async_wait<1>();
                } else {
                    pf_cp_async_wait<0>();
                }
                __syncthreads();
                const uint8_t* stg = stage_base + size_t(cur) * 3 * UP_CHUNK;
                float acc[kMoeSlots][4][4];
#pragma unroll
                for (int si = 0; si < kMoeSlots; ++si)
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                        for (int q = 0; q < 4; ++q) acc[si][mt][q] = 0.f;
                for (int kb = 0; kb < 3; ++kb) {
#pragma unroll 2
                    for (int j = 0; j < 8; ++j) {
                        const int rr = warp + j * 8;
                        const uint8_t* p = stg + size_t(kb) * UP_CHUNK + size_t(rr) * UP_BB;
                        float v[8];
                        pf_decode_lane<TUP>(p, lane, v);
                        uint4 out;
                        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
                        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
                        const __half2 h2 = __floats2half2_rn(v[4], v[5]);
                        const __half2 h3 = __floats2half2_rn(v[6], v[7]);
                        out.x = *reinterpret_cast<const uint32_t*>(&h0);
                        out.y = *reinterpret_cast<const uint32_t*>(&h1);
                        out.z = *reinterpret_cast<const uint32_t*>(&h2);
                        out.w = *reinterpret_cast<const uint32_t*>(&h3);
                        *reinterpret_cast<uint4*>(wsm + rr * 132 + lane * 4) = out;
                    }
                    __syncthreads();
                    if (warp < T) {
#pragma unroll
                    for (int step = 0; step < 16; ++step) {
                        uint32_t a[4][4];
#pragma unroll
                        for (int mt = 0; mt < 4; ++mt)
                            m5pf_w1::ldm_a_x4(a[mt], wsm, mt * 16, step * 16, 264);
#pragma unroll
                        for (int si = 0; si < kMoeSlots; ++si) {
                            const int tile = warp + 8 * si;
                            if (tile < T) {
                                const int tok_b = tile * 8 + g;
                                uint32_t b0 = 0u, b1 = 0u;
                                if (tok_b < n_cur) {
                                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                                        Xslot + size_t(tok_b) * kLatent + kb * 256 +
                                        step * 16 + 2 * t4);
                                    b0 = xp[0];
                                    b1 = xp[4];
                                }
#pragma unroll
                                for (int mt = 0; mt < 4; ++mt)
                                    pf_mma_m16n8k16(acc[si][mt], a[mt], b0, b1);
                            }
                        }
                    }
                    }
                    __syncthreads();
                }
                // Up epilogue: clamp_relu2 -> Hslot f16 (clamped transpose per mt).
                float* ob = outbuf + size_t(warp) * (8 * 16);
#pragma unroll
                for (int si = 0; si < kMoeSlots; ++si) {
                    const int tile = warp + 8 * si;
                    if (tile >= T) continue;
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        ob[(2 * t4) * 16 + g] = pf_clamp_relu2(acc[si][mt][0]);
                        ob[(2 * t4 + 1) * 16 + g] = pf_clamp_relu2(acc[si][mt][1]);
                        ob[(2 * t4) * 16 + g + 8] = pf_clamp_relu2(acc[si][mt][2]);
                        ob[(2 * t4 + 1) * 16 + g + 8] = pf_clamp_relu2(acc[si][mt][3]);
                        __syncwarp();
                        const int tloc = lane >> 2;
                        const int roff = (lane & 3) * 4;
                        const int tok_loc = tile * 8 + tloc;
                        if (tok_loc < n_cur) {
                            const float4 v = *reinterpret_cast<const float4*>(ob + tloc * 16 + roff);
                            const __half2 h0 = __floats2half2_rn(v.x, v.y);
                            const __half2 h1 = __floats2half2_rn(v.z, v.w);
                            uint2 o;
                            o.x = *reinterpret_cast<const uint32_t*>(&h0);
                            o.y = *reinterpret_cast<const uint32_t*>(&h1);
                            *reinterpret_cast<uint2*>(Hslot + size_t(tok_loc) * kExpertHidden +
                                                      row0 + mt * 16 + roff) = o;
                        }
                        __syncwarp();
                    }
                }
            }

            // ---------------- DOWN: [768 x 4096], 64-row tiles ----------------
            auto issue_dn_pair = [&](int rowt_i, int g, int stage_idx) {
                uint8_t* dst = stage_base + size_t(stage_idx) * 2 * DN_CHUNK;
                const uint8_t* src = downW + (size_t(rowt_i) * 16 + size_t(g) * 2) * DN_CHUNK;
                const int n16 = 2 * DN_N16;
                for (int i = tid; i < n16; i += 256)
                    pf_cp_async_16(dst + i * 16, src + i * 16);
            };
            for (int rowt = 0; rowt < 12; ++rowt) {
                const int row0 = rowt * 64;
                issue_dn_pair(rowt, 0, 0);
                pf_cp_async_commit();
                float acc[kMoeSlots][4][4];
#pragma unroll
                for (int si = 0; si < kMoeSlots; ++si)
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt)
#pragma unroll
                        for (int q = 0; q < 4; ++q) acc[si][mt][q] = 0.f;
                for (int gg = 0; gg < 8; ++gg) {
                    const int cur = gg & 1;
                    if (gg + 1 < 8) {
                        issue_dn_pair(rowt, gg + 1, cur ^ 1);
                        pf_cp_async_commit();
                        pf_cp_async_wait<1>();
                    } else {
                        pf_cp_async_wait<0>();
                    }
                    __syncthreads();
                    const uint8_t* stg = stage_base + size_t(cur) * 2 * DN_CHUNK;
                    for (int b = 0; b < 2; ++b) {
                        const int kb = gg * 2 + b;
#pragma unroll 2
                        for (int j = 0; j < 8; ++j) {
                            const int rr = warp + j * 8;
                            const uint8_t* p = stg + size_t(b) * DN_CHUNK + size_t(rr) * DN_BB;
                            float v[8];
                            pf_decode_lane<TDN>(p, lane, v);
                            uint4 out;
                            const __half2 h0 = __floats2half2_rn(v[0], v[1]);
                            const __half2 h1 = __floats2half2_rn(v[2], v[3]);
                            const __half2 h2 = __floats2half2_rn(v[4], v[5]);
                            const __half2 h3 = __floats2half2_rn(v[6], v[7]);
                            out.x = *reinterpret_cast<const uint32_t*>(&h0);
                            out.y = *reinterpret_cast<const uint32_t*>(&h1);
                            out.z = *reinterpret_cast<const uint32_t*>(&h2);
                            out.w = *reinterpret_cast<const uint32_t*>(&h3);
                            *reinterpret_cast<uint4*>(wsm + rr * 132 + lane * 4) = out;
                        }
                        __syncthreads();
                        if (warp < T) {
#pragma unroll
                        for (int step = 0; step < 16; ++step) {
                        uint32_t a[4][4];
#pragma unroll
                        for (int mt = 0; mt < 4; ++mt)
                            m5pf_w1::ldm_a_x4(a[mt], wsm, mt * 16, step * 16, 264);
#pragma unroll
                            for (int si = 0; si < kMoeSlots; ++si) {
                                const int tile = warp + 8 * si;
                                if (tile < T) {
                                    const int tok_b = tile * 8 + g;
                                    uint32_t b0 = 0u, b1 = 0u;
                                    if (tok_b < n_cur) {
                                        const uint32_t* hp = reinterpret_cast<const uint32_t*>(
                                            Hslot + size_t(tok_b) * kExpertHidden + kb * 256 +
                                            step * 16 + 2 * t4);
                                        b0 = hp[0];
                                        b1 = hp[4];
                                    }
#pragma unroll
                                    for (int mt = 0; mt < 4; ++mt)
                                        pf_mma_m16n8k16(acc[si][mt], a[mt], b0, b1);
                                }
                            }
                        }
                        }
                        __syncthreads();
                    }
                }
                // Down epilogue: route weight * down -> edown[rid][row].
                float* ob = outbuf + size_t(warp) * (8 * 16);
#pragma unroll
                for (int si = 0; si < kMoeSlots; ++si) {
                    const int tile = warp + 8 * si;
                    if (tile >= T) continue;
                    const int t0 = tile * 8 + 2 * t4;
                    const int t1 = t0 + 1;
                    const float w0 = (t0 < n_cur) ? s_w[t0] : 0.f;
                    const float w1 = (t1 < n_cur) ? s_w[t1] : 0.f;
#pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        ob[(2 * t4) * 16 + g] = acc[si][mt][0] * w0;
                        ob[(2 * t4 + 1) * 16 + g] = acc[si][mt][1] * w1;
                        ob[(2 * t4) * 16 + g + 8] = acc[si][mt][2] * w0;
                        ob[(2 * t4 + 1) * 16 + g + 8] = acc[si][mt][3] * w1;
                        __syncwarp();
                        const int tloc = lane >> 2;
                        const int roff = (lane & 3) * 4;
                        const int tok_loc = tile * 8 + tloc;
                        if (tok_loc < n_cur) {
                            const int rid = s_rid[tok_loc];
                            const float4 val =
                                *reinterpret_cast<const float4*>(ob + tloc * 16 + roff);
                            *reinterpret_cast<float4*>(edown + size_t(rid) * kLatent + row0 +
                                                       mt * 16 + roff) = val;
                        }
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
        }
    }
}

template <int TUP, int TDN>
void launch_moe_expert_kernel(const uint8_t* const* up_ptrs,
                              const uint8_t* const* down_ptrs, uint64_t up_rb,
                              uint64_t dn_rb, const float* latent_in,
                              const MoeRoute* routes, const int32_t* counts,
                              const int32_t* offsets, int32_t* counter,
                              const int32_t* expert_sched, int n_sched, int M,
                              uint16_t* xslots, uint16_t* hslots, float* edown,
                              int nblocks, cudaStream_t stream) {
    constexpr int UP_BB = PfBlockInfo<TUP>::kBytes;
    constexpr int DN_BB = PfBlockInfo<TDN>::kBytes;
    constexpr int UP_STAGE = 2 * 3 * 64 * UP_BB;
    constexpr int DN_STAGE = 2 * 2 * 64 * DN_BB;
    constexpr int STAGE_BYTES = UP_STAGE > DN_STAGE ? UP_STAGE : DN_STAGE;
    constexpr int SMEM_BYTES =
        STAGE_BYTES + kExpertWsmBytes + kExpertOutBufBytes + 3 * kMoeCap * 4 + 64;
    static bool attr_set = false;
    if (!attr_set) {
        M5PF_TRY(cudaFuncSetAttribute(moe_expert_kernel<TUP, TDN>,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      SMEM_BYTES));
        attr_set = true;
    }
    if (n_sched <= 0) return;
    moe_expert_kernel<TUP, TDN><<<nblocks, 256, SMEM_BYTES, stream>>>(
        up_ptrs, down_ptrs, up_rb, dn_rb, latent_in, routes, counts, offsets, counter,
        expert_sched, n_sched, M, xslots, hslots, edown);
}

// Dequantize a packed expert tensor (chunked [rowt64][kb][64][BB] layout) from
// host/VRAM into row-major F16 [N][K] in VRAM.
template <int TYPE>
__global__ void __launch_bounds__(256) dequant_expert_packed_kernel(
    const uint8_t* __restrict__ packed, int N, int nb, int64_t K,
    uint16_t* __restrict__ dst) {
    constexpr int BB = PfBlockInfo<TYPE>::kBytes;
    __shared__ __align__(16) uint8_t stage[64 * 110];
    const int tid = int(threadIdx.x);
    const int chunk = int(blockIdx.x);
    const int rowt = chunk / nb;
    const int kb = chunk - rowt * nb;
    const uint8_t* src = packed + size_t(chunk) * 64 * BB;
    constexpr int n16 = 4 * BB;
    for (int i = tid; i < n16; i += 256)
        *reinterpret_cast<uint4*>(stage + i * 16) =
            *reinterpret_cast<const uint4*>(src + i * 16);
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll 2
    for (int j = 0; j < 8; ++j) {
        const int rr = warp + j * 8;
        float v[8];
        pf_decode_lane<TYPE>(stage + size_t(rr) * BB, lane, v);
        uint4 out;
        const __half2 h0 = __floats2half2_rn(v[0], v[1]);
        const __half2 h1 = __floats2half2_rn(v[2], v[3]);
        const __half2 h2 = __floats2half2_rn(v[4], v[5]);
        const __half2 h3 = __floats2half2_rn(v[6], v[7]);
        out.x = *reinterpret_cast<const uint32_t*>(&h0);
        out.y = *reinterpret_cast<const uint32_t*>(&h1);
        out.z = *reinterpret_cast<const uint32_t*>(&h2);
        out.w = *reinterpret_cast<const uint32_t*>(&h3);
        const int64_t row = int64_t(rowt) * 64 + rr;
        *reinterpret_cast<uint4*>(dst + size_t(row) * size_t(K) + kb * 256 + lane * 8) =
            out;
    }
}

void dequant_expert_packed_launch(uint32_t type, const uint8_t* packed, int N, int nb,
                                  int64_t K, uint16_t* dst, cudaStream_t stream = 0) {
    const int blocks = (N / 64) * nb;
    switch (type) {
        case T_IQ2_XXS:
            dequant_expert_packed_kernel<T_IQ2_XXS><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst);
            break;
        case T_IQ2_XS:
            dequant_expert_packed_kernel<T_IQ2_XS><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst);
            break;
        case T_IQ2_S:
            dequant_expert_packed_kernel<T_IQ2_S><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst);
            break;
        case T_IQ3_XXS:
            dequant_expert_packed_kernel<T_IQ3_XXS><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst);
            break;
        case T_IQ3_S:
            dequant_expert_packed_kernel<T_IQ3_S><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst);
            break;
        default:
            throw std::runtime_error("dequant_expert_packed: unsupported type");
    }
}

__global__ void __launch_bounds__(256) moe_gather_act_kernel(
    const MoeRoute* __restrict__ routes, int off, int n, const float* __restrict__ latent_in,
    uint16_t* __restrict__ out) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx >= n * kLatent) return;
    const int i = idx / kLatent;
    const int d = idx - i * kLatent;
    const int tok = routes[off + i].tok;
    out[idx] = __half_as_ushort(__float2half(latent_in[size_t(tok) * kLatent + d]));
}

__global__ void __launch_bounds__(256) moe_scatter_y_kernel(
    const MoeRoute* __restrict__ routes, int off, int n, const float* __restrict__ y,
    float* __restrict__ edown) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx >= n * kLatent) return;
    const int i = idx / kLatent;
    const int d = idx - i * kLatent;
    const MoeRoute r = routes[off + i];
    edown[size_t(r.rid) * kLatent + d] = r.w * y[idx];
}

// Wave M5-2c sparse CPU expert offload: compact route/latent gather and
// edown finalize. Caps keep host/device scratch small independent of chunk M.
constexpr int kCpuRCap = 4096;
constexpr int kCpuUCap = 4096;
constexpr size_t kCpuOffParams = 0;
constexpr size_t kCpuOffRoutes = 8192;
constexpr size_t kCpuOffLat = kCpuOffRoutes + size_t(kCpuRCap) * sizeof(MoeRoute);
constexpr size_t kCpuOffAcc = kCpuOffLat + size_t(kCpuRCap) * kLatent * 4;
constexpr size_t kCpuOffRids = kCpuOffAcc + size_t(kCpuUCap) * kLatent * 4;
constexpr size_t kCpuDevBytes = kCpuOffRids + size_t(kCpuUCap) * 4;

// Gather compact routes + latent rows for the selected CPU experts.
// params layout: [0..511]=route offsets (h_offs[e]), [512..1023]=compact
// offsets, [1024..1535]=route counts.
__global__ void __launch_bounds__(256) moe_cpu_gather_kernel(
    const int32_t* __restrict__ params, int ncpu, const MoeRoute* __restrict__ routes,
    const float* __restrict__ latent_in, MoeRoute* __restrict__ out_routes,
    float* __restrict__ out_lat) {
    const int i = int(blockIdx.x);
    if (i >= ncpu) return;
    const int roff = params[i];
    const int coff = params[512 + i];
    const int cnt = params[1024 + i];
    const int tid = int(threadIdx.x);
    for (int r = 0; r < cnt; ++r) {
        const MoeRoute rt = routes[roff + r];
        if (tid == 0) out_routes[coff + r] = rt;
        if (tid < kLatent / 4) {
            const float4* src =
                reinterpret_cast<const float4*>(latent_in + size_t(rt.tok) * kLatent);
            float4* dst = reinterpret_cast<float4*>(out_lat + size_t(coff + r) * kLatent);
            dst[tid] = src[tid];
        }
    }
}

// Zero every CPU-served route row in edown (GPU experts never write them).
__global__ void __launch_bounds__(256) moe_cpu_zero_routes_kernel(
    const MoeRoute* __restrict__ c_routes, int R, float* __restrict__ edown) {
    const int i = int(blockIdx.x);
    if (i >= R) return;
    const int rid = c_routes[i].rid;
    float* row = edown + size_t(rid) * kLatent;
    for (int d = int(threadIdx.x); d < kLatent; d += 256) row[d] = 0.f;
}

// Write each unique token's accumulated CPU expert output into one canonical
// (zeroed) CPU route row; standard moe_reduce_kernel then sums all 10 routes.
__global__ void __launch_bounds__(256) moe_cpu_write_acc_kernel(
    const float* __restrict__ acc, const int32_t* __restrict__ rids, int U,
    float* __restrict__ edown) {
    const int u = int(blockIdx.x);
    if (u >= U) return;
    const int rid = rids[u];
    float* dst = edown + size_t(rid) * kLatent;
    const float* src = acc + size_t(u) * kLatent;
    for (int d = int(threadIdx.x); d < kLatent; d += 256) dst[d] = src[d];
}

#include "m5/m5_prefill_hybrid_moe.cuh"

__global__ void __launch_bounds__(256) moe_reduce_add_kernel(
    const float* __restrict__ edown, const float* __restrict__ acc_host,
    float* __restrict__ latent_acc, int M, int tok_off) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    const float* ed = edown + size_t(t) * kTopK * kLatent;
    const float* ac = acc_host + size_t(tok_off + t) * kLatent;
    for (int d = int(threadIdx.x); d < kLatent; d += 256) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) acc += ed[k * kLatent + d];
        latent_acc[size_t(t) * kLatent + d] = acc + ac[d];
    }
}

template <int TYPE>
__global__ void __launch_bounds__(256) dequant_expert_packed_split_kernel(
    const uint8_t* __restrict__ packed, int N, int nb, int64_t K,
    uint16_t* __restrict__ dst_hi, uint16_t* __restrict__ dst_lo) {
    constexpr int BB = PfBlockInfo<TYPE>::kBytes;
    __shared__ __align__(16) uint8_t stage[64 * 110];
    const int tid = int(threadIdx.x);
    const int chunk = int(blockIdx.x);
    const int rowt = chunk / nb;
    const int kb = chunk - rowt * nb;
    const uint8_t* src = packed + size_t(chunk) * 64 * BB;
    constexpr int n16 = 4 * BB;
    for (int i = tid; i < n16; i += 256)
        *reinterpret_cast<uint4*>(stage + i * 16) =
            *reinterpret_cast<const uint4*>(src + i * 16);
    __syncthreads();
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll 2
    for (int j = 0; j < 8; ++j) {
        const int rr = warp + j * 8;
        float v[8];
        pf_decode_lane<TYPE>(stage + size_t(rr) * BB, lane, v);
        const int64_t row = int64_t(rowt) * 64 + rr;
        const size_t off = size_t(row) * size_t(K) + kb * 256 + lane * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half h = __float2half(v[i]);
            dst_hi[off + i] = __half_as_ushort(h);
            dst_lo[off + i] = __half_as_ushort(__float2half(v[i] - __half2float(h)));
        }
    }
}

void dequant_expert_packed_split_launch(uint32_t type, const uint8_t* packed, int N,
                                        int nb, int64_t K, uint16_t* dst_hi,
                                        uint16_t* dst_lo, cudaStream_t stream = 0) {
    const int blocks = (N / 64) * nb;
    switch (type) {
        case T_IQ2_XXS:
            dequant_expert_packed_split_kernel<T_IQ2_XXS><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst_hi, dst_lo);
            break;
        case T_IQ2_XS:
            dequant_expert_packed_split_kernel<T_IQ2_XS><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst_hi, dst_lo);
            break;
        case T_IQ2_S:
            dequant_expert_packed_split_kernel<T_IQ2_S><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst_hi, dst_lo);
            break;
        case T_IQ3_XXS:
            dequant_expert_packed_split_kernel<T_IQ3_XXS><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst_hi, dst_lo);
            break;
        case T_IQ3_S:
            dequant_expert_packed_split_kernel<T_IQ3_S><<<blocks, 256, 0, stream>>>(
                packed, N, nb, K, dst_hi, dst_lo);
            break;
        default:
            throw std::runtime_error("dequant_expert_packed_split: unsupported type");
    }
}

__global__ void __launch_bounds__(256) moe_gather_act_f32_kernel(
    const MoeRoute* __restrict__ routes, int off, int n, const float* __restrict__ latent_in,
    float* __restrict__ out) {
    const int idx = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (idx >= n * kLatent) return;
    const int i = idx / kLatent;
    const int d = idx - i * kLatent;
    const int tok = routes[off + i].tok;
    out[idx] = latent_in[size_t(tok) * kLatent + d];
}

void moe_expert_launch(int up_type, int down_type, const uint8_t* const* up_ptrs,
                       const uint8_t* const* down_ptrs, uint64_t up_rb, uint64_t dn_rb,
                       const float* latent_in, const MoeRoute* routes,
                       const int32_t* counts, const int32_t* offsets,
                       int32_t* counter, const int32_t* expert_sched, int n_sched, int M,
                       uint16_t* xslots, uint16_t* hslots, float* edown, int nblocks,
                       cudaStream_t stream) {
#define M5PF_MOE_CASE(TU, TD)                                                            \
    if (up_type == TU && down_type == TD) {                                              \
        launch_moe_expert_kernel<TU, TD>(up_ptrs, down_ptrs, up_rb, dn_rb, latent_in,    \
                                         routes, counts, offsets, counter, expert_sched, \
                                         n_sched, M, xslots, hslots, edown, nblocks,     \
                                         stream);                                        \
        return;                                                                          \
    }
    // IQ2_S is not used for up_exps in this checkpoint, but keep dispatch general.
    M5PF_MOE_CASE(T_IQ3_S, T_IQ3_XXS)
    M5PF_MOE_CASE(T_IQ3_S, T_IQ2_S)
    M5PF_MOE_CASE(T_IQ3_S, T_IQ3_S)
    M5PF_MOE_CASE(T_IQ3_S, T_IQ2_XXS)
    M5PF_MOE_CASE(T_IQ2_XXS, T_IQ2_S)
    M5PF_MOE_CASE(T_IQ2_XXS, T_IQ3_XXS)
    M5PF_MOE_CASE(T_IQ2_XXS, T_IQ3_S)
    M5PF_MOE_CASE(T_IQ2_XXS, T_IQ2_XXS)
    M5PF_MOE_CASE(T_IQ3_XXS, T_IQ3_XXS)
    M5PF_MOE_CASE(T_IQ3_XXS, T_IQ2_S)
    M5PF_MOE_CASE(T_IQ3_XXS, T_IQ2_XS)
    M5PF_MOE_CASE(T_IQ3_XXS, T_IQ3_S)
    M5PF_MOE_CASE(T_IQ3_XXS, T_IQ2_XXS)
    M5PF_MOE_CASE(T_IQ2_S, T_IQ2_XS)
    M5PF_MOE_CASE(T_IQ2_S, T_IQ2_S)
    M5PF_MOE_CASE(T_IQ2_S, T_IQ3_XXS)
    M5PF_MOE_CASE(T_IQ2_XS, T_IQ2_XXS)
    M5PF_MOE_CASE(T_IQ3_S, T_IQ2_XS)
#undef M5PF_MOE_CASE
    throw std::runtime_error("moe_expert_launch: unsupported expert quant combo up=" +
                             std::to_string(up_type) + " down=" + std::to_string(down_type));
}

__global__ void __launch_bounds__(256) moe_reduce_kernel(
    const float* __restrict__ edown, float* __restrict__ latent_acc, int M) {
    const int t = int(blockIdx.x);
    if (t >= M) return;
    for (int d = int(threadIdx.x); d < kLatent; d += 256) {
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k)
            acc += edown[(size_t(t) * kTopK + k) * kLatent + d];
        latent_acc[size_t(t) * kLatent + d] = acc;
    }
}

// ---------------------------------------------------------------------------
// Self-test (dense stage; extended below with MoE/GDN/attention checks)
// ---------------------------------------------------------------------------
struct TestStats {
    int checks = 0;
    int fails = 0;
    double max_err = 0;
    char line[512];
};

M5Tensor find_tensor_of_type(const M5Model& model, uint32_t type, bool need_256,
                             int64_t min_rows) {
    auto ok = [&](const M5Tensor& t) {
        if (t.type != type || t.ne0 <= 0 || t.ne1 < min_rows) return false;
        if (need_256 && (t.ne0 % 64) != 0) return false;
        return t.data != nullptr;
    };
    for (const auto& L : model.layers) {
        if (L.is_gdn) {
            if (ok(L.gdn.q)) return L.gdn.q;
            if (ok(L.gdn.k)) return L.gdn.k;
            if (ok(L.gdn.v)) return L.gdn.v;
            if (ok(L.gdn.gate)) return L.gdn.gate;
            if (ok(L.gdn.out)) return L.gdn.out;
        } else {
            if (ok(L.attn.q)) return L.attn.q;
            if (ok(L.attn.k)) return L.attn.k;
            if (ok(L.attn.v)) return L.attn.v;
            if (ok(L.attn.out)) return L.attn.out;
            if (ok(L.attn.idx_q_b)) return L.attn.idx_q_b;
            if (ok(L.attn.idx_k)) return L.attn.idx_k;
        }
        if (L.has_ffn && !L.is_moe) {
            if (ok(L.dense.up)) return L.dense.up;
            if (ok(L.dense.down)) return L.dense.down;
        }
        if (L.is_moe) {
            if (ok(L.moe.up_shexp)) return L.moe.up_shexp;
            if (ok(L.moe.down_shexp)) return L.moe.down_shexp;
            if (ok(L.moe.latent_up)) return L.moe.latent_up;
            if (ok(L.moe.latent_down)) return L.moe.latent_down;
            if (ok(L.moe.gate_inp)) return L.moe.gate_inp;
            if (ok(L.moe.up_exps)) return L.moe.up_exps;
            if (ok(L.moe.down_exps)) return L.moe.down_exps;
        }
    }
    if (ok(model.output)) return model.output;
    if (ok(model.embed)) return model.embed;
    return M5Tensor{};
}

int selftest_dense(const M5Model& model, std::string& report) {
    TestStats st;
    char buf[512];
    std::string out;
    pf_init_tables();

    // --- 1. dequant -> f16 vs m5::dequant_row on real tensors of all types ---
    const uint32_t types[] = {T_Q8_0, T_Q4_K, T_IQ2_XXS, T_IQ2_XS, T_IQ2_S,
                              T_IQ3_XXS, T_IQ3_S, T_IQ4_XS, T_BF16, T_F32};
    for (uint32_t ty : types) {
        M5Tensor t = find_tensor_of_type(model, ty, false, 1);
        if (!t.valid()) {
            if (ty == T_IQ2_XS || ty == T_IQ2_XXS) {
                std::snprintf(buf, sizeof(buf),
                              "dequant type IQ2_XS: SKIP (not present in model)\n");
                out += buf;
                continue;
            }
            std::snprintf(buf, sizeof(buf), "dequant type %u: tensor not found\n", ty);
            out += buf;
            ++st.fails;
            continue;
        }
        const int64_t nrows = std::min<int64_t>(t.ne1, 4);
        const int64_t K = t.ne0;
        std::vector<float> ref(size_t(nrows * K));
        for (int64_t r = 0; r < nrows; ++r)
            dequant_row(ty, t.data + uint64_t(r) * t.row_bytes, K, ref.data() + r * K);
        uint16_t* d_dst = nullptr;
        M5PF_TRY(cudaMalloc(&d_dst, size_t(nrows * K) * 2));
        dequant_mat_to_f16(ty, t.data, K, nrows, t.row_bytes, d_dst);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<uint16_t> got(size_t(nrows * K));
        M5PF_TRY(cudaMemcpy(got.data(), d_dst, size_t(nrows * K) * 2,
                            cudaMemcpyDeviceToHost));
        cudaFree(d_dst);
        int mism = 0;
        double mx = 0.0;
        for (size_t i = 0; i < got.size(); ++i) {
            const __half h = *reinterpret_cast<const __half*>(&got[i]);
            const float f = __half2float(h);
            if (got[i] != __half_as_ushort(__float2half(ref[i]))) ++mism;
            mx = std::max(mx, double(std::fabs(double(f) - double(ref[i]))));
        }
        const bool ok = mism == 0;
        if (!ok) ++st.fails;
        ++st.checks;
        std::snprintf(buf, sizeof(buf),
                      "dequant type %-8s K=%lld N=%lld: bit-mismatch=%d max_abs=%.3e %s\n",
                      ty == T_Q8_0 ? "Q8_0" : ty == T_Q4_K ? "Q4_K" :
                      ty == T_IQ2_XXS ? "IQ2_XXS" : ty == T_IQ2_XS ? "IQ2_XS" :
                      ty == T_IQ2_S ? "IQ2_S" :
                      ty == T_IQ3_XXS ? "IQ3_XXS" : ty == T_IQ3_S ? "IQ3_S" :
                      ty == T_IQ4_XS ? "IQ4_XS" : ty == T_BF16 ? "BF16" :
                      ty == T_F32 ? "F32" : "?",
                      (long long)K, (long long)t.ne1, mism, mx, ok ? "OK" : "FAIL");
        out += buf;
    }

    // --- 2. F16 GEMM vs CPU (dequantized f16 reference and original f32) ---
    {
        // choose a real dense matrix with K multiple 64 and iq type
        M5Tensor Wt{};
        for (int il = 0; il < int(model.layers.size()) && !Wt.valid(); ++il) {
            const auto& L = model.layers[size_t(il)];
            const M5Tensor* cands[] = {L.is_gdn ? &L.gdn.k : &L.attn.q,
                                       L.is_gdn ? &L.gdn.out : &L.attn.out};
            for (const M5Tensor* c : cands) {
                if (c->type != T_F32 && c->type != T_BF16 && c->type != T_F16 &&
                    c->ne0 >= 64 && (c->ne0 % 64) == 0 && c->ne1 >= 256) {
                    Wt = *c;
                    break;
                }
            }
        }
        const int O_test = 128;
        const int K = int(Wt.ne0);
        const int M = 37;  // exercise token tail
        std::vector<uint16_t> wf16(size_t(O_test) * K);
        uint16_t* d_w = nullptr;
        M5PF_TRY(cudaMalloc(&d_w, wf16.size() * 2));
        dequant_mat_to_f16(Wt.type, Wt.data, K, O_test, Wt.row_bytes, d_w);
        M5PF_TRY(cudaMemcpy(wf16.data(), d_w, wf16.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> xf(size_t(M) * K);
        std::vector<uint16_t> xh(size_t(M) * K);
        uint32_t rng = 123456789u;
        auto rnd = [&]() {
            rng = rng * 1664525u + 1013904223u;
            return (float(int32_t(rng >> 8)) / float(1 << 23)) - 0.5f;
        };
        for (auto& v : xf) v = rnd() * 2.0f;
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = __half_as_ushort(__float2half(xf[i]));
        uint16_t *d_x = nullptr, *d_yf16 = nullptr;
        float* d_y = nullptr;
        M5PF_TRY(cudaMalloc(&d_x, xh.size() * 2));
        M5PF_TRY(cudaMalloc(&d_y, size_t(M) * O_test * 4));
        M5PF_TRY(cudaMalloc(&d_yf16, size_t(M) * O_test * 2));
        M5PF_TRY(cudaMemcpy(d_x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice));
        f16_gemm(d_w, O_test, d_x, M, K, d_y, 0);
        f16_gemm(d_w, O_test, d_x, M, K, d_yf16, 1);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> y(size_t(M) * O_test);
        std::vector<uint16_t> yh(size_t(M) * O_test);
        M5PF_TRY(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(yh.data(), d_yf16, yh.size() * 2, cudaMemcpyDeviceToHost));
        double max_abs = 0, max_abs_h = 0, max_ref = 0, sumsq = 0;
        for (int t = 0; t < M; ++t) {
            for (int o = 0; o < O_test; ++o) {
                double acc = 0.0;
                const __half* wr = reinterpret_cast<const __half*>(&wf16[size_t(o) * K]);
                for (int k = 0; k < K; ++k) {
                    const float wv = __half2float(wr[k]);
                    const float xv = __half2float(*reinterpret_cast<const __half*>(&xh[size_t(t) * K + k]));
                    acc += double(wv) * double(xv);
                }
                const double d = std::fabs(acc - double(y[size_t(t) * O_test + o]));
                max_abs = std::max(max_abs, d);
                max_ref = std::max(max_ref, std::fabs(acc));
                sumsq += d * d;
                const float yhf = __half2float(*reinterpret_cast<const __half*>(&yh[size_t(t) * O_test + o]));
                max_abs_h = std::max(max_abs_h, std::fabs(double(yhf) - acc));
            }
        }
        const double rms = std::sqrt(sumsq / double(M * O_test));
        const bool ok = max_abs < 5e-3 * std::max(1.0, max_ref) && max_abs < 2e-2;
        if (!ok) ++st.fails;
        ++st.checks;
        std::snprintf(buf, sizeof(buf),
                      "f16_gemm %dx%d (O=%d M=%d): max_abs=%.3e rms=%.3e max_ref=%.3e "
                      "f16out_max=%.3e %s\n",
                      K, O_test, O_test, M, max_abs, rms, max_ref, max_abs_h,
                      ok ? "OK" : "FAIL");
        out += buf;
        // clamp_relu2 epilogue check (EPI 2) on a subset
        f16_gemm(d_w, O_test, d_x, M, K, d_yf16, 2);
        M5PF_TRY(cudaDeviceSynchronize());
        M5PF_TRY(cudaMemcpy(yh.data(), d_yf16, yh.size() * 2, cudaMemcpyDeviceToHost));
        double max_clamp = 0;
        auto host_clamp_relu2 = [](float x) {
            float c = 16.0f * std::tanh(x / 16.0f);
            if (c < 0.0f) c = 0.0f;
            return c * c;
        };
        for (int t = 0; t < M; ++t)
            for (int o = 0; o < O_test; ++o) {
                const float expect = host_clamp_relu2(y[size_t(t) * O_test + o]);
                const float exp_h = __half2float(__float2half(expect));
                const float gotf = __half2float(*reinterpret_cast<const __half*>(&yh[size_t(t) * O_test + o]));
                max_clamp = std::max(max_clamp, double(std::fabs(gotf - exp_h)));
            }
        const bool okc = max_clamp <= 2e-3;
        if (!okc) ++st.fails;
        ++st.checks;
        std::snprintf(buf, sizeof(buf), "f16_gemm clamp_relu2->f16 epilogue: max_abs=%.3e %s\n",
                      max_clamp, okc ? "OK" : "FAIL");
        out += buf;
        // Split hi+lo dequant + 3-term split GEMM vs f32 CPU reference.
        {
            std::vector<float> wf32(size_t(O_test) * K);
            for (int o = 0; o < O_test; ++o)
                dequant_row(Wt.type, Wt.data + uint64_t(o) * Wt.row_bytes, K,
                            wf32.data() + size_t(o) * K);
            uint16_t *d_whi = nullptr, *d_wlo = nullptr, *d_xh = nullptr, *d_xl = nullptr;
            float *d_t1 = nullptr, *d_t2 = nullptr, *d_yhp = nullptr;
            M5PF_TRY(cudaMalloc(&d_whi, size_t(O_test) * K * 2));
            M5PF_TRY(cudaMalloc(&d_wlo, size_t(O_test) * K * 2));
            M5PF_TRY(cudaMalloc(&d_xh, size_t(M) * K * 2));
            M5PF_TRY(cudaMalloc(&d_xl, size_t(M) * K * 2));
            M5PF_TRY(cudaMalloc(&d_t1, size_t(M) * O_test * 4));
            M5PF_TRY(cudaMalloc(&d_t2, size_t(M) * O_test * 4));
            M5PF_TRY(cudaMalloc(&d_yhp, size_t(M) * O_test * 4));
            dequant_mat_split_to_f16(Wt.type, Wt.data, K, O_test, Wt.row_bytes, d_whi,
                                     d_wlo);
            std::vector<uint16_t> whh(size_t(O_test) * K), wll(size_t(O_test) * K);
            M5PF_TRY(cudaMemcpy(whh.data(), d_whi, whh.size() * 2, cudaMemcpyDeviceToHost));
            M5PF_TRY(cudaMemcpy(wll.data(), d_wlo, wll.size() * 2, cudaMemcpyDeviceToHost));
            double wmax = 0, wref = 0;
            for (size_t i = 0; i < whh.size(); ++i) {
                const float a = __half2float(*reinterpret_cast<const __half*>(&whh[i]));
                const float b = __half2float(*reinterpret_cast<const __half*>(&wll[i]));
                const double d = std::fabs(double(a) + double(b) - double(wf32[i]));
                wmax = std::max(wmax, d);
                wref = std::max(wref, std::fabs(double(wf32[i])));
            }
            const size_t xn = size_t(M) * K;
            convert_split_kernel<<<int((xn + 255) / 256), 256>>>(xf.data(), d_xh, d_xl, xn);
            f16_gemm(d_wlo, O_test, d_xh, M, K, d_t2, 0);
            f16_gemm(d_whi, O_test, d_xl, M, K, d_t1, 4, d_t2);
            f16_gemm_kahan(d_whi, O_test, d_xh, M, K, d_yhp, d_t1);
            M5PF_TRY(cudaDeviceSynchronize());
            std::vector<float> yhp(size_t(M) * O_test);
            M5PF_TRY(cudaMemcpy(yhp.data(), d_yhp, yhp.size() * 4, cudaMemcpyDeviceToHost));
            double hmax = 0, href = 0;
            for (int t = 0; t < M; ++t) {
                for (int o = 0; o < O_test; ++o) {
                    double acc = 0;
                    for (int k = 0; k < K; ++k)
                        acc += double(wf32[size_t(o) * K + k]) * double(xf[size_t(t) * K + k]);
                    const double d = std::fabs(acc - double(yhp[size_t(t) * O_test + o]));
                    hmax = std::max(hmax, d);
                    href = std::max(href, std::fabs(acc));
                }
            }
            const bool okh = wmax < 1e-4 * std::max(1.0, wref) &&
                             hmax < 1e-4 * std::max(1.0, href);
            if (!okh) ++st.fails;
            ++st.checks;
            std::snprintf(buf, sizeof(buf),
                          "split f16 dequant+GEMM: w_recon_max=%.3e (ref %.3e) "
                          "y_max=%.3e (ref %.3e) %s\n",
                          wmax, wref, hmax, href, okh ? "OK" : "FAIL");
            out += buf;
            cudaFree(d_whi); cudaFree(d_wlo); cudaFree(d_xh); cudaFree(d_xl);
            cudaFree(d_t1); cudaFree(d_t2); cudaFree(d_yhp);
        }
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y); cudaFree(d_yf16);
    }

    // --- 3. FP32 SGEMM vs matvec_ref on gate_inp (F32) ---
    {
        M5Tensor Wt{};
        for (const auto& L : model.layers) {
            if (L.is_moe && L.moe.gate_inp.type == T_F32) { Wt = L.moe.gate_inp; break; }
        }
        if (Wt.valid()) {
            const int M = 37, K = int(Wt.ne0), N = int(Wt.ne1);
            std::vector<float> x(size_t(M) * K), w(size_t(N) * K), y(size_t(M) * N);
            uint32_t rng = 777u;
            for (auto& v : x) {
                rng = rng * 1664525u + 1013904223u;
                v = (float(int32_t(rng >> 8)) / float(1 << 23)) - 0.5f;
            }
            std::memcpy(w.data(), Wt.data, size_t(N) * K * 4);
            float *d_w = nullptr, *d_x = nullptr, *d_y = nullptr;
            M5PF_TRY(cudaMalloc(&d_w, w.size() * 4));
            M5PF_TRY(cudaMalloc(&d_x, x.size() * 4));
            M5PF_TRY(cudaMalloc(&d_y, y.size() * 4));
            M5PF_TRY(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
            fp32_gemm(d_x, d_w, d_y, M, N, K);
            M5PF_TRY(cudaDeviceSynchronize());
            M5PF_TRY(cudaMemcpy(y.data(), d_y, y.size() * 4, cudaMemcpyDeviceToHost));
            double max_abs = 0, max_ref = 0;
            for (int t = 0; t < M; ++t) {
                std::vector<float> refv(static_cast<size_t>(N));
                matvec_ref(T_F32, Wt.data, K, N, x.data() + size_t(t) * K, refv.data());
                for (int n = 0; n < N; ++n) {
                    max_abs = std::max(max_abs, double(std::fabs(double(y[size_t(t) * N + n]) - double(refv[size_t(n)]))));
                    max_ref = std::max(max_ref, double(std::fabs(double(refv[size_t(n)]))));
                }
            }
            const bool ok = max_abs < 1e-3 * std::max(1.0, max_ref);
            if (!ok) ++st.fails;
            ++st.checks;
            std::snprintf(buf, sizeof(buf),
                          "fp32_gemm gate_inp K=%d N=%d M=%d: max_abs=%.3e max_ref=%.3e %s\n",
                          K, N, M, max_abs, max_ref, ok ? "OK" : "FAIL");
            out += buf;
            cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
        }
    }

    std::snprintf(buf, sizeof(buf), "selftest_dense: %d checks, %d failures\n",
                  st.checks, st.fails);
    out += buf;
    report += out;
    return st.fails;
}

// ---------------------------------------------------------------------------
// Output head quantized GEMV (single token, dispatched by GGUF type) + final
// head RMSNorm
// ---------------------------------------------------------------------------
template <int TYPE>
__global__ void __launch_bounds__(256) pf_quant_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y) {
    constexpr int BB = PfBlockInfo<TYPE>::kBytes;
    constexpr int BE = PfBlockInfo<TYPE>::kElems;
    const int lane = int(threadIdx.x) & 31;
    const int warp = int(threadIdx.x) >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    const int64_t nb = K / BE;
    float acc = 0.f;
    for (int64_t b = 0; b < nb; ++b) {
        float v[8];
        if constexpr (BE == 256) {
            pf_decode_lane<TYPE>(wr + b * BB, lane, v);
            const float* xp = x + b * 256 + lane * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) acc = fmaf(v[i], xp[i], acc);
        } else {
            float v1[1];
            pf_decode_lane<TYPE>(wr + b * BB, lane, v1);
            acc = fmaf(v1[0], x[b * BE + lane], acc);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[row] = acc;
}

inline bool pf_quant_gemv_type_supported(uint32_t type) {
    switch (type) {
        case T_Q8_0:
        case T_Q4_K:
        case T_IQ2_XXS:
        case T_IQ2_XS:
        case T_IQ2_S:
        case T_IQ3_XXS:
        case T_IQ3_S:
        case T_IQ4_XS:
            return true;
        default:
            return false;
    }
}

// Dispatch the output-head GEMV on the weight tensor's GGUF type. Every
// quantized block layout in PfBlockInfo is covered; any other type throws
// instead of decoding the rows with the wrong block geometry.
void pf_quant_gemv_launch(uint32_t type, const uint8_t* W, int64_t K, int64_t N,
                          uint64_t row_bytes, const float* x, float* y) {
    if (N <= 0) return;
    const int grid = int((N + 7) / 8);
    switch (type) {
        case T_Q8_0:
            pf_quant_gemv_kernel<T_Q8_0><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        case T_Q4_K:
            pf_quant_gemv_kernel<T_Q4_K><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        case T_IQ2_XXS:
            pf_quant_gemv_kernel<T_IQ2_XXS><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        case T_IQ2_XS:
            pf_quant_gemv_kernel<T_IQ2_XS><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        case T_IQ2_S:
            pf_quant_gemv_kernel<T_IQ2_S><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        case T_IQ3_XXS:
            pf_quant_gemv_kernel<T_IQ3_XXS><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        case T_IQ3_S:
            pf_quant_gemv_kernel<T_IQ3_S><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        case T_IQ4_XS:
            pf_quant_gemv_kernel<T_IQ4_XS><<<grid, 256>>>(W, K, N, row_bytes, x, y);
            return;
        default:
            throw std::runtime_error(
                "M5Prefill: unsupported output.weight quant type " + std::to_string(type));
    }
}

// Fail fast on output-head geometry/type mismatch before any GPU allocation or
// kernel launch (row_bytes must match the declared GGUF block layout for K).
void pf_validate_output_head(uint32_t type, uint64_t row_bytes, int64_t K, int64_t N) {
    if (K <= 0 || N <= 0)
        throw std::runtime_error("M5Prefill: output.weight empty geometry K=" +
                                 std::to_string(K) + " N=" + std::to_string(N));
    if (!pf_quant_gemv_type_supported(type))
        throw std::runtime_error("M5Prefill: unsupported output.weight quant type " +
                                 std::to_string(type));
    const uint64_t expected = m5::row_bytes(type, K);
    if (expected == 0 || row_bytes == 0 || row_bytes != expected)
        throw std::runtime_error("M5Prefill: output.weight row_bytes mismatch: got " +
                                 std::to_string(row_bytes) + " expected " +
                                 std::to_string(expected) + " (type " +
                                 std::to_string(type) + ", K=" + std::to_string(K) +
                                 ")");
}

int selftest_output_head(const M5Model& model, std::string& report) {
    TestStats st;
    char buf[640];
    std::string out;
    pf_init_tables();
    const M5Tensor& T = model.output;
    const int64_t K = T.ne0, N = T.ne1;
    const uint64_t expected_rb =
        pf_quant_gemv_type_supported(T.type) ? m5::row_bytes(T.type, T.ne0) : 0;
    const bool geometry_ok = T.valid() && K > 0 && N > 0 && expected_rb != 0 &&
                             T.row_bytes == expected_rb &&
                             T.nbytes >= T.row_bytes * uint64_t(N);
    if (!geometry_ok) {
        std::snprintf(buf, sizeof(buf),
                      "output_head: FAIL missing/unsupported output.weight type=%u K=%lld "
                      "N=%lld rb=%llu expected_rb=%llu nbytes=%llu\n",
                      T.type, (long long)K, (long long)N,
                      (unsigned long long)T.row_bytes,
                      (unsigned long long)expected_rb,
                      (unsigned long long)T.nbytes);
        out += buf;
        report += out;
        return 1;
    }
    // Deterministic synthetic hidden vector.
    std::vector<float> x(static_cast<size_t>(K));
    uint32_t rng = 20261229u;
    for (auto& v : x) {
        rng = rng * 1664525u + 1013904223u;
        v = (float(int32_t(rng >> 8)) / float(1 << 23)) - 0.5f;
    }
    uint8_t* d_w = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    M5PF_TRY(cudaMalloc(&d_w, size_t(T.nbytes)));
    M5PF_TRY(cudaMemcpy(d_w, T.data, size_t(T.nbytes), cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMalloc(&d_x, size_t(K) * 4));
    M5PF_TRY(cudaMemcpy(d_x, x.data(), size_t(K) * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMalloc(&d_y, size_t(N) * 4));
    M5PF_TRY(cudaMemset(d_y, 0, size_t(N) * 4));
    std::string launch_err;
    try {
        pf_quant_gemv_launch(T.type, d_w, K, N, T.row_bytes, d_x, d_y);
    } catch (const std::exception& e) {
        launch_err = e.what();
    }
    if (!launch_err.empty()) {
        std::snprintf(buf, sizeof(buf),
                      "output_head type=%u K=%lld N=%lld: launch error: %s FAIL\n",
                      T.type, (long long)K, (long long)N, launch_err.c_str());
        out += buf;
        cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);
        report += out;
        return 1;
    }
    M5PF_TRY(cudaDeviceSynchronize());
    std::vector<float> got(static_cast<size_t>(N));
    M5PF_TRY(cudaMemcpy(got.data(), d_y, got.size() * 4, cudaMemcpyDeviceToHost));
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_y);

    std::vector<float> ref(static_cast<size_t>(N));
    matvec_ref(T.type, T.data, K, N, x.data(), ref.data());
    double max_abs = 0, max_ref = 0, sumsq = 0;
    size_t nonfinite = 0;
    int64_t arg_got = 0, arg_ref = 0;
    for (int64_t n = 0; n < N; ++n) {
        const float g = got[size_t(n)];
        const float r = ref[size_t(n)];
        if (!std::isfinite(g) || !std::isfinite(r)) ++nonfinite;
        const double d = std::fabs(double(g) - double(r));
        max_abs = std::max(max_abs, d);
        max_ref = std::max(max_ref, std::fabs(double(r)));
        sumsq += d * d;
        if (g > got[size_t(arg_got)]) arg_got = n;
        if (r > ref[size_t(arg_ref)]) arg_ref = n;
    }
    const double tol = 1e-4 * std::max(1.0, max_ref);
    const bool ok = nonfinite == 0 && max_abs <= tol;
    if (!ok) ++st.fails;
    ++st.checks;
    std::snprintf(buf, sizeof(buf),
                  "output_head type=%u K=%lld N=%lld rb=%llu: max_abs=%.3e rms=%.3e "
                  "max_ref=%.3e nonfinite=%zu argmax=%lld/%lld %s\n",
                  T.type, (long long)K, (long long)N,
                  (unsigned long long)T.row_bytes, max_abs,
                  std::sqrt(sumsq / double(N)), max_ref, nonfinite, (long long)arg_got,
                  (long long)arg_ref, ok ? "OK" : "FAIL");
    out += buf;
    std::snprintf(buf, sizeof(buf), "selftest_output_head: %d checks, %d failures\n",
                  st.checks, st.fails);
    out += buf;
    report += out;
    return st.fails;
}

__global__ void __launch_bounds__(256) final_hnorm_kernel(
    const float* __restrict__ streams_last, const float* __restrict__ hr,
    const float* __restrict__ on, int H, float eps, float* __restrict__ out) {
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = int(threadIdx.x);
    const float r0 = hr[0], r1 = hr[1], r2 = hr[2];
    double ss = 0.0;
    for (int i = tid; i < H; i += 256) {
        const float v = r0 * streams_last[i] + r1 * streams_last[H + i] +
                        r2 * streams_last[2 * H + i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(H)) + eps);
    for (int i = tid; i < H; i += 256) out[i] = sx[i] * inv * on[i];
}

// MoE expert streaming kernel check against CPU matvec_ref on real expert
// weights (up -> clamp_relu2 -> down -> route weight).
int selftest_moe(const M5Model& model, std::string& report) {
    std::string out;
    char buf[512];
    int fails = 0;
    int checks = 0;
    for (int il : {3, 4}) {
        if (il >= int(model.layers.size())) continue;
        const M5Layer& ML = model.layers[size_t(il)];
        if (!ML.is_moe) continue;
        const M5Moe& M = ML.moe;
        const int M_tok = 3;
        const int n_exp = 3;
        const int e_ids[3] = {0, 7, 15};
        const uint64_t up_b = M.up_exps.expert_stride();
        const uint64_t dn_b = M.down_exps.expert_stride();
        // Copy selected experts to mapped pinned host memory.
        std::vector<uint8_t*> up_h(n_exp), dn_h(n_exp);
        std::vector<const uint8_t*> up_d(n_exp), dn_d(n_exp);
        for (int i = 0; i < n_exp; ++i) {
            void *pu = nullptr, *pd = nullptr, *du = nullptr, *dd = nullptr;
            M5PF_TRY(cudaHostAlloc(&pu, up_b, cudaHostAllocMapped));
            M5PF_TRY(cudaHostAlloc(&pd, dn_b, cudaHostAllocMapped));
            repack_expert_tensor(M.up_exps.type,
                                 M.up_exps.data + uint64_t(e_ids[i]) * up_b,
                                 reinterpret_cast<uint8_t*>(pu), int(M.up_exps.ne1),
                                 int(M.up_exps.ne0 / kQK));
            repack_expert_tensor(M.down_exps.type,
                                 M.down_exps.data + uint64_t(e_ids[i]) * dn_b,
                                 reinterpret_cast<uint8_t*>(pd), int(M.down_exps.ne1),
                                 int(M.down_exps.ne0 / kQK));
            M5PF_TRY(cudaHostGetDevicePointer(&du, pu, 0));
            M5PF_TRY(cudaHostGetDevicePointer(&dd, pd, 0));
            up_h[i] = reinterpret_cast<uint8_t*>(pu);
            dn_h[i] = reinterpret_cast<uint8_t*>(pd);
            up_d[i] = reinterpret_cast<const uint8_t*>(du);
            dn_d[i] = reinterpret_cast<const uint8_t*>(dd);
        }
        // Device pointer tables (512 entries).
        std::vector<const uint8_t*> up_tbl(512, nullptr), dn_tbl(512, nullptr);
        for (int i = 0; i < n_exp; ++i) {
            up_tbl[size_t(e_ids[i])] = up_d[i];
            dn_tbl[size_t(e_ids[i])] = dn_d[i];
        }
        const uint8_t** d_up_tbl = nullptr;
        const uint8_t** d_dn_tbl = nullptr;
        M5PF_TRY(cudaMalloc(&d_up_tbl, 512 * sizeof(void*)));
        M5PF_TRY(cudaMalloc(&d_dn_tbl, 512 * sizeof(void*)));
        M5PF_TRY(cudaMemcpy(d_up_tbl, up_tbl.data(), 512 * sizeof(void*),
                            cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(d_dn_tbl, dn_tbl.data(), 512 * sizeof(void*),
                            cudaMemcpyHostToDevice));
        // Input activations.
        std::vector<float> x(size_t(M_tok) * kLatent);
        uint32_t rng = 42u + uint32_t(il);
        for (auto& v : x) {
            rng = rng * 1664525u + 1013904223u;
            v = (float(int32_t(rng >> 8)) / float(1 << 23) - 0.5f) * 0.5f;
        }
        // Routes: distribute 7 routes across the 3 experts, incl multi-token.
        std::vector<MoeRoute> routes;
        int rids[7] = {0, 1, 3, 4, 7, 8, 11};
        int toks[7] = {0, 1, 2, 0, 1, 2, 0};
        float ws[7] = {0.5f, 0.25f, 0.125f, 0.75f, 0.3f, 0.6f, 0.9f};
        int exp_of[7] = {0, 7, 15, 0, 7, 15, 0};
        int counts_h[512] = {0};
        for (int i = 0; i < 7; ++i) ++counts_h[exp_of[i]];
        int off_h[513];
        int acc = 0;
        for (int e = 0; e < 512; ++e) { off_h[e] = acc; acc += counts_h[e]; }
        off_h[512] = acc;
        routes.resize(7);
        int cur[512];
        std::memcpy(cur, off_h, 512 * 4);
        for (int i = 0; i < 7; ++i) {
            MoeRoute r;
            r.tok = toks[i];
            r.rid = rids[i];
            r.w = ws[i];
            r.pad = 0;
            int e = exp_of[i];
            routes[size_t(cur[e]++)] = r;
        }
        // Allocate device buffers.
        const int nblocks = 48;
        float *d_x = nullptr, *d_edown = nullptr;
        uint16_t *d_xs = nullptr, *d_hs = nullptr;
        int32_t *d_counts = nullptr, *d_offsets = nullptr, *d_cursor = nullptr,
                *d_counter = nullptr;
        MoeRoute* d_routes = nullptr;
        M5PF_TRY(cudaMalloc(&d_x, x.size() * 4));
        M5PF_TRY(cudaMalloc(&d_edown, size_t(12) * kLatent * 4));
        M5PF_TRY(cudaMalloc(&d_xs, size_t(nblocks) * kMoeCap * kLatent * 2));
        M5PF_TRY(cudaMalloc(&d_hs, size_t(nblocks) * kMoeCap * kExpertHidden * 2));
        M5PF_TRY(cudaMalloc(&d_counts, 512 * 4));
        M5PF_TRY(cudaMalloc(&d_offsets, 513 * 4));
        M5PF_TRY(cudaMalloc(&d_cursor, 512 * 4));
        M5PF_TRY(cudaMalloc(&d_counter, 4));
        M5PF_TRY(cudaMalloc(&d_routes, 7 * sizeof(MoeRoute)));
        M5PF_TRY(cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(d_routes, routes.data(), 7 * sizeof(MoeRoute),
                            cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(d_counts, counts_h, 512 * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(d_offsets, off_h, 513 * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(d_cursor, off_h, 512 * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemset(d_edown, 0, size_t(12) * kLatent * 4));
        M5PF_TRY(cudaMemset(d_counter, 0, 4));
        moe_expert_launch(int(M.up_exps.type), int(M.down_exps.type), d_up_tbl, d_dn_tbl,
                          M.up_exps.row_bytes, M.down_exps.row_bytes, d_x, d_routes,
                          d_counts, d_offsets, d_counter, nullptr, kExperts,
                          M_tok, d_xs, d_hs, d_edown,
                          nblocks, 0);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> got(size_t(12) * kLatent);
        M5PF_TRY(cudaMemcpy(got.data(), d_edown, got.size() * 4, cudaMemcpyDeviceToHost));
        // CPU reference per route.
        double max_abs = 0, max_ref = 0, sumsq = 0;
        std::vector<float> hup(kLatent), hmid(kExpertHidden), hout(kLatent);
        for (int i = 0; i < 7; ++i) {
            const int e = exp_of[i];
            const uint8_t* upw = M.up_exps.data + uint64_t(e) * up_b;
            const uint8_t* dnw = M.down_exps.data + uint64_t(e) * dn_b;
            matvec_ref(M.up_exps.type, upw, kLatent, kExpertHidden,
                       x.data() + size_t(toks[i]) * kLatent, hmid.data());
            for (float& v : hmid) {
                float c = 16.0f * std::tanh(v / 16.0f);
                if (c < 0.f) c = 0.f;
                v = c * c;
            }
            matvec_ref(M.down_exps.type, dnw, kExpertHidden, kLatent, hmid.data(),
                       hout.data());
            for (int d = 0; d < kLatent; ++d) {
                const double ref = double(hout[size_t(d)]) * double(ws[i]);
                const double dlt = std::fabs(ref - double(got[size_t(rids[i]) * kLatent + d]));
                max_abs = std::max(max_abs, dlt);
                max_ref = std::max(max_ref, std::fabs(ref));
                sumsq += dlt * dlt;
            }
        }
        const double rms = std::sqrt(sumsq / double(7 * kLatent));
        const bool ok = max_abs < 2e-2 * std::max(1.0, max_ref);
        ++checks;
        if (!ok) ++fails;
        std::snprintf(buf, sizeof(buf),
                      "moe_expert layer=%d up_type=%u dn_type=%u routes=7: max_abs=%.3e "
                      "rms=%.3e max_ref=%.3e %s\n",
                      il, M.up_exps.type, M.down_exps.type, max_abs, rms, max_ref,
                      ok ? "OK" : "FAIL");
        out += buf;
        // Determinism / repeated run check.
        M5PF_TRY(cudaMemset(d_edown, 0, size_t(12) * kLatent * 4));
        M5PF_TRY(cudaMemset(d_counter, 0, 4));
        M5PF_TRY(cudaMemcpy(d_cursor, off_h, 512 * 4, cudaMemcpyHostToDevice));
        moe_expert_launch(int(M.up_exps.type), int(M.down_exps.type), d_up_tbl, d_dn_tbl,
                          M.up_exps.row_bytes, M.down_exps.row_bytes, d_x, d_routes,
                          d_counts, d_offsets, d_counter, nullptr, kExperts,
                          M_tok, d_xs, d_hs, d_edown,
                          nblocks, 0);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> got2(size_t(12) * kLatent);
        M5PF_TRY(cudaMemcpy(got2.data(), d_edown, got2.size() * 4, cudaMemcpyDeviceToHost));
        double det_max = 0;
        for (size_t i = 0; i < got.size(); ++i)
            det_max = std::max(det_max, double(std::fabs(got[i] - got2[i])));
        ++checks;
        if (det_max != 0.0) ++fails;
        std::snprintf(buf, sizeof(buf), "moe_expert layer=%d determinism: max_diff=%.3e %s\n",
                      il, det_max, det_max == 0.0 ? "OK" : "FAIL");
        out += buf;
        // cleanup
        for (int i = 0; i < n_exp; ++i) {
            cudaFreeHost(up_h[size_t(i)]);
            cudaFreeHost(dn_h[size_t(i)]);
        }
        cudaFree(d_up_tbl); cudaFree(d_dn_tbl);
        cudaFree(d_x); cudaFree(d_edown); cudaFree(d_xs); cudaFree(d_hs);
        cudaFree(d_counts); cudaFree(d_offsets); cudaFree(d_cursor); cudaFree(d_counter);
        cudaFree(d_routes);
    }
    std::snprintf(buf, sizeof(buf), "selftest_moe: %d checks, %d failures\n", checks, fails);
    out += buf;
    report += out;
    return fails;
}

// ---------------------------------------------------------------------------
// GDN fused kernel self-test vs CPU reference (full 24 heads, M tokens)
// ---------------------------------------------------------------------------
static int selftest_gdn(std::string& report) {
    TestStats st;
    char buf[512];
    const int M = 6;
    const int kQDim_ = kNG * kKD, kKDim_ = kNG * kR * kKD, kVDim_ = kNG * kR * kVD;
    std::vector<float> q(size_t(M) * kQDim_), k(size_t(M) * kKDim_),
        v(size_t(M) * kVDim_), gate(size_t(M) * kGDim),
        alpha(size_t(M) * kNG), beta(size_t(M) * kNG * kR),
        conv_w(size_t(kConvCh) * 4), ssm_a(kNG), ssm_dt(kNG), norm_w(kGDim),
        hist(size_t(3) * kConvCh, 0.f), state(size_t(kNG) * kVD * kKD, 0.f);
    uint32_t rng = 987654321u;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8)) / float(1 << 23) - 0.5f) * 0.8f;
    };
    for (auto& x : q) x = rnd() * 3.0f;
    for (auto& x : k) x = rnd() * 3.0f;
    for (auto& x : v) x = rnd() * 3.0f;
    for (auto& x : gate) x = rnd() * 3.0f;
    for (auto& x : alpha) x = rnd();
    for (auto& x : beta) x = rnd();
    for (auto& x : conv_w) x = rnd() * 1.5f;
    for (auto& x : ssm_a) x = -std::exp(rnd());
    for (auto& x : ssm_dt) x = rnd();
    for (auto& x : norm_w) x = 1.0f + rnd() * 0.1f;
    auto sigmoid_host = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
    auto silu_host = [](double x) { return x / (1.0 + std::exp(-x)); };
    // CPU reference
    std::vector<float> raw_ref(size_t(M) * kGDim, 0.f);
    std::vector<uint16_t> rec_ref(size_t(M) * kGDim, 0);
    std::vector<float> hist_ref = hist;
    const std::vector<float> state_init = state;
    for (int h = 0; h < kNG; ++h) {
        double S[kVD][kKD];
        for (int r = 0; r < kVD; ++r)
            for (int d = 0; d < kKD; ++d)
                S[r][d] = double(state[(size_t(h) * kVD + r) * kKD + d]);
        for (int t = 0; t < M; ++t) {
            auto conv_ch = [&](int idx) -> double {
                int gch;
                if (idx < kKD) gch = h * kKD + idx;
                else if (idx < kKD + kR * kKD) {
                    const int r = idx - kKD, u = r / kKD, d = r - u * kKD;
                    gch = kQDim_ + (u * kNG + h) * kKD + d;
                } else {
                    const int r = idx - kKD - kR * kKD, u = r / kVD, d = r - u * kVD;
                    gch = kQDim_ + kKDim_ + (u * kNG + h) * kVD + d;
                }
                double cur;
                if (idx < kKD) cur = q[size_t(t) * kQDim_ + h * kKD + idx];
                else if (idx < kKD + kR * kKD) {
                    const int r = idx - kKD, u = r / kKD, d = r - u * kKD;
                    cur = k[size_t(t) * kKDim_ + (u * kNG + h) * kKD + d];
                } else {
                    const int r = idx - kKD - kR * kKD, u = r / kVD, d = r - u * kVD;
                    cur = v[size_t(t) * kVDim_ + (u * kNG + h) * kVD + d];
                }
                double acc = 0.0;
                for (int j = 0; j < 3; ++j)
                    acc += double(conv_w[size_t(gch) * 4 + j]) *
                           double(hist_ref[size_t(j) * kConvCh + gch]);
                acc += double(conv_w[size_t(gch) * 4 + 3]) * cur;
                for (int j = 0; j < 2; ++j)
                    hist_ref[size_t(j) * kConvCh + gch] = hist_ref[size_t(j + 1) * kConvCh + gch];
                hist_ref[size_t(2) * kConvCh + gch] = float(cur);
                return silu_host(acc);
            };
            double qn[kKD], kn[kR][kKD], vn[kR][kVD];
            for (int d = 0; d < kKD; ++d) qn[d] = conv_ch(d);
            double ss = 0; for (int d = 0; d < kKD; ++d) ss += qn[d] * qn[d];
            const double invq = 1.0 / std::sqrt(ss + 1e-6);
            for (int d = 0; d < kKD; ++d) qn[d] *= invq;
            for (int u = 0; u < kR; ++u) {
                for (int d = 0; d < kKD; ++d) kn[u][d] = conv_ch(kKD + u * kKD + d);
                ss = 0; for (int d = 0; d < kKD; ++d) ss += kn[u][d] * kn[u][d];
                const double invk = 1.0 / std::sqrt(ss + 1e-6);
                for (int d = 0; d < kKD; ++d) kn[u][d] *= invk;
            }
            for (int u = 0; u < kR; ++u)
                for (int r = 0; r < kVD; ++r)
                    vn[u][r] = conv_ch(kKD + kR * kKD + u * kVD + r);
            const double x = double(alpha[size_t(t) * kNG + h]) + double(ssm_dt[h]);
            const double sp = x > 20.0 ? x : std::log1p(std::exp(x));
            const double dec = std::exp(double(ssm_a[h]) * sp);
            double bt[kR];
            for (int u = 0; u < kR; ++u)
                bt[u] = sigmoid_host(beta[size_t(t) * kNG * kR + u * kNG + h]);
            for (int r = 0; r < kVD; ++r)
                for (int d = 0; d < kKD; ++d) S[r][d] *= dec;
            for (int u = 0; u < kR; ++u) {
                for (int r = 0; r < kVD; ++r) {
                    double dot = 0;
                    for (int d = 0; d < kKD; ++d) dot += S[r][d] * kn[u][d];
                    const double del = (vn[u][r] - dot) * bt[u];
                    for (int d = 0; d < kKD; ++d) S[r][d] += del * kn[u][d];
                }
            }
            const double out_scale = 0.08838834764831845;
            for (int r = 0; r < kVD; ++r) {
                double o = 0;
                for (int d = 0; d < kKD; ++d) o += S[r][d] * qn[d];
                const double g = gate[size_t(t) * kGDim + h * kVD + r];
                const double gs = silu_host(g);
                raw_ref[size_t(t) * kGDim + h * kVD + r] = float(o * out_scale * gs);
            }
        }
        for (int r = 0; r < kVD; ++r)
            for (int d = 0; d < kKD; ++d)
                state[size_t(h) * kVD * kKD + r * kKD + d] = float(S[r][d]);
    }
    const float eps = 1e-5f;
    for (int t = 0; t < M; ++t) {
        for (int h = 0; h < kNG; ++h) {
            double ss = 0;
            const float* rp = &raw_ref[size_t(t) * kGDim + h * kVD];
            for (int d = 0; d < kVD; ++d) ss += double(rp[d]) * double(rp[d]);
            const double inv = 1.0 / std::sqrt(ss / kVD + eps);
            for (int d = 0; d < kVD; ++d) {
                const float vv = float(double(rp[d]) * inv * double(norm_w[h * kVD + d]));
                rec_ref[size_t(t) * kGDim + h * kVD + d] =
                    __half_as_ushort(__float2half(vv));
            }
        }
    }
    // Upload and run GPU kernel.
    float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr;
    float *d_cw = nullptr, *d_hist = nullptr, *d_al = nullptr, *d_be = nullptr;
    float *d_sa = nullptr, *d_sdt = nullptr, *d_nw = nullptr, *d_state = nullptr;
    float* d_raw = nullptr;
    uint16_t* d_rec = nullptr;
    M5PF_TRY(cudaMalloc(&d_q, q.size() * 4));
    M5PF_TRY(cudaMalloc(&d_k, k.size() * 4));
    M5PF_TRY(cudaMalloc(&d_v, v.size() * 4));
    M5PF_TRY(cudaMalloc(&d_gate, gate.size() * 4));
    M5PF_TRY(cudaMalloc(&d_cw, conv_w.size() * 4));
    M5PF_TRY(cudaMalloc(&d_hist, hist.size() * 4));
    M5PF_TRY(cudaMalloc(&d_al, alpha.size() * 4));
    M5PF_TRY(cudaMalloc(&d_be, beta.size() * 4));
    M5PF_TRY(cudaMalloc(&d_sa, ssm_a.size() * 4));
    M5PF_TRY(cudaMalloc(&d_sdt, ssm_dt.size() * 4));
    M5PF_TRY(cudaMalloc(&d_nw, norm_w.size() * 4));
    M5PF_TRY(cudaMalloc(&d_state, state.size() * 4));
    M5PF_TRY(cudaMalloc(&d_raw, size_t(M) * kGDim * 4));
    M5PF_TRY(cudaMalloc(&d_rec, size_t(M) * kGDim * 2));
    std::vector<float> hist_in = hist;
    M5PF_TRY(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_k, k.data(), k.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_v, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_gate, gate.data(), gate.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_cw, conv_w.data(), conv_w.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_hist, hist_in.data(), hist_in.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_al, alpha.data(), alpha.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_be, beta.data(), beta.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_sa, ssm_a.data(), ssm_a.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_sdt, ssm_dt.data(), ssm_dt.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_nw, norm_w.data(), norm_w.size() * 4, cudaMemcpyHostToDevice));
    M5PF_TRY(cudaMemcpy(d_state, state_init.data(), state_init.size() * 4,
                        cudaMemcpyHostToDevice));
    gdn_fused_launch(M, d_q, d_k, d_v, d_gate, d_cw, d_hist, d_al, d_be, d_sa, d_sdt,
                     d_nw, d_state, d_raw, d_rec, eps);
    M5PF_TRY(cudaDeviceSynchronize());
    std::vector<float> raw_got(size_t(M) * kGDim), state_got(state.size());
    std::vector<uint16_t> rec_got(size_t(M) * kGDim);
    M5PF_TRY(cudaMemcpy(raw_got.data(), d_raw, raw_got.size() * 4, cudaMemcpyDeviceToHost));
    M5PF_TRY(cudaMemcpy(rec_got.data(), d_rec, rec_got.size() * 2, cudaMemcpyDeviceToHost));
    M5PF_TRY(cudaMemcpy(state_got.data(), d_state, state_got.size() * 4,
                        cudaMemcpyDeviceToHost));
    double max_raw = 0, max_ref = 0, sq = 0;
    for (size_t i = 0; i < raw_got.size(); ++i) {
        const double d = std::fabs(double(raw_got[i]) - double(raw_ref[i]));
        max_raw = std::max(max_raw, d);
        max_ref = std::max(max_ref, std::fabs(double(raw_ref[i])));
        sq += d * d;
    }
    double max_rec = 0;
    for (size_t i = 0; i < rec_got.size(); ++i) {
        const float a = __half2float(*reinterpret_cast<const __half*>(&rec_got[i]));
        const float b = __half2float(*reinterpret_cast<const __half*>(&rec_ref[i]));
        max_rec = std::max(max_rec, double(std::fabs(double(a) - double(b))));
    }
    double max_state = 0, max_sref = 0;
    for (size_t i = 0; i < state_got.size(); ++i) {
        max_state = std::max(max_state, double(std::fabs(double(state_got[i]) - double(state[i]))));
        max_sref = std::max(max_sref, std::fabs(double(state[i])));
    }
    const bool ok = max_raw < 2e-3 * std::max(1e-3, max_ref) + 1e-4 &&
                    max_rec < 3e-3 &&
                    max_state < 2e-3 * std::max(1e-3, max_sref) + 1e-4;
    ++st.checks;
    if (!ok) ++st.fails;
    std::snprintf(buf, sizeof(buf),
                  "gdn_fused M=%d heads=%d: raw max_abs=%.3e (rms=%.3e max_ref=%.3e) "
                  "norm max_abs=%.3e state max_abs=%.3e %s\n",
                  M, kNG, max_raw, std::sqrt(sq / double(raw_got.size())), max_ref,
                  max_rec, max_state, ok ? "OK" : "FAIL");
    report += buf;
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_gate); cudaFree(d_cw);
    cudaFree(d_hist); cudaFree(d_al); cudaFree(d_be); cudaFree(d_sa); cudaFree(d_sdt);
    cudaFree(d_nw); cudaFree(d_state); cudaFree(d_raw); cudaFree(d_rec);
    return st.fails;
}

// ---------------------------------------------------------------------------
// Attention/indexer kernel self-test vs CPU reference
// ---------------------------------------------------------------------------
static int selftest_attn(std::string& report) {
    TestStats st;
    char buf[512];
    uint32_t rng = 246813579u;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8)) / float(1 << 23) - 0.5f) * 2.0f;
    };
    // ---- Indexer score + top-k selection ----
    {
        const int Q = 16, BK = 2050;  // base_pos
        const int stride = BK + Q;
        std::vector<float> qi(size_t(Q) * 512), iw(size_t(Q) * 4),
            ic(size_t(stride) * kIdxDim);
        for (auto& x : qi) x = rnd() * 0.25f;
        for (auto& x : iw) x = rnd() * 0.5f;
        for (auto& x : ic) x = rnd() * 0.5f;
        float *d_qi = nullptr, *d_iw = nullptr, *d_ic = nullptr, *d_sc = nullptr;
        M5PF_TRY(cudaMalloc(&d_qi, qi.size() * 4));
        M5PF_TRY(cudaMalloc(&d_iw, iw.size() * 4));
        M5PF_TRY(cudaMalloc(&d_ic, ic.size() * 4));
        M5PF_TRY(cudaMalloc(&d_sc, size_t(Q) * stride * 4));
        M5PF_TRY(cudaMemcpy(d_qi, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(d_iw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(d_ic, ic.data(), ic.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaFuncSetAttribute(idx_score_tiled_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      kIdxScoreSmem));
        const int nkey = BK + Q;
        dim3 grid((Q + kIdxScoreQT - 1) / kIdxScoreQT,
                  (nkey + kIdxScoreBK - 1) / kIdxScoreBK);
        idx_score_tiled_kernel<<<grid, 256, kIdxScoreSmem>>>(
            d_qi, d_iw, d_ic, 0, Q, Q, BK, stride, nkey, stride, d_sc);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> sc(size_t(Q) * stride);
        M5PF_TRY(cudaMemcpy(sc.data(), d_sc, sc.size() * 4, cudaMemcpyDeviceToHost));
        double max_sc = 0, max_sref = 0;
        for (int t = 0; t < Q; ++t) {
            const int pos = BK + t;
            for (int j = 0; j <= pos; ++j) {
                double s = 0;
                for (int h = 0; h < 4; ++h) {
                    double dot = 0;
                    for (int d = 0; d < kIdxDim; ++d)
                        dot += double(qi[size_t(t) * 512 + h * kIdxDim + d]) *
                               double(ic[size_t(j) * kIdxDim + d]);
                    if (dot > 0) s += double(iw[size_t(t) * 4 + h]) * dot;
                }
                const double d = std::fabs(double(sc[size_t(t) * stride + j]) - s);
                max_sc = std::max(max_sc, d);
                max_sref = std::max(max_sref, std::fabs(s));
            }
        }
        int32_t* d_sel = nullptr;
        int32_t* d_sel2 = nullptr;
        M5PF_TRY(cudaMalloc(&d_sel, size_t(Q) * kIdxTopK * 4));
        M5PF_TRY(cudaMalloc(&d_sel2, size_t(Q) * kIdxTopK * 4));
        idx_select_kernel<<<Q, 256>>>(d_sc, stride, BK + 1, d_sel, kIdxTopK);
        idx_select_fast_kernel<<<Q, 256>>>(d_sc, stride, BK + 1, d_sel2, kIdxTopK);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<int32_t> sel(size_t(Q) * kIdxTopK);
        std::vector<int32_t> sel2(size_t(Q) * kIdxTopK);
        M5PF_TRY(cudaMemcpy(sel.data(), d_sel, sel.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(sel2.data(), d_sel2, sel2.size() * 4, cudaMemcpyDeviceToHost));
        int mism = 0;
        for (int t = 0; t < Q; ++t) {
            const int nctx = BK + 1 + t;
            std::vector<int> idx(nctx);
            for (int j = 0; j < nctx; ++j) idx[j] = j;
            std::vector<float> srow(sc.begin() + size_t(t) * stride,
                                    sc.begin() + size_t(t) * stride + nctx);
            std::sort(idx.begin(), idx.end(), [&](int a, int b) {
                if (srow[a] != srow[b]) return srow[a] > srow[b];
                return a < b;
            });
            std::vector<int> ref(idx.begin(), idx.begin() + kIdxTopK);
            std::sort(ref.begin(), ref.end());
            for (int j = 0; j < kIdxTopK; ++j) {
                if (sel[size_t(t) * kIdxTopK + j] != ref[size_t(j)]) ++mism;
                if (sel2[size_t(t) * kIdxTopK + j] != ref[size_t(j)]) ++mism;
            }
        }
        cudaFree(d_sel2);
        const bool ok = max_sc < 2e-4 * std::max(1.0, max_sref) && mism == 0;
        ++st.checks;
        if (!ok) ++st.fails;
        std::snprintf(buf, sizeof(buf),
                      "idx_score+select Q=%d ctx=%d: score max_abs=%.3e (max_ref=%.3e) "
                      "select mismatches=%d %s\n",
                      Q, BK, max_sc, max_sref, mism, ok ? "OK" : "FAIL");
        report += buf;
        // Also validate reference-order idx_score_ref_kernel bitwise vs CPU
        // fmaf tree simulation.
        {
            float* d_sr = nullptr;
            M5PF_TRY(cudaMalloc(&d_sr, size_t(Q) * stride * 4));
            idx_score_ref_kernel<<<Q, 256>>>(d_qi, d_iw, d_ic, 0, Q, Q, BK, stride, d_sr);
            M5PF_TRY(cudaDeviceSynchronize());
            std::vector<float> sr(size_t(Q) * stride);
            M5PF_TRY(cudaMemcpy(sr.data(), d_sr, sr.size() * 4, cudaMemcpyDeviceToHost));
            int bitmism = 0;
            double maxd2 = 0;
            for (int t = 0; t < Q; ++t) {
                const int pos = BK + t;
                for (int j = 0; j <= pos; ++j) {
                    float sh[4];
                    for (int h = 0; h < 4; ++h) {
                        float pp[32];
                        for (int l = 0; l < 32; ++l) {
                            const int d0 = l * 4;
                            float a = 0.f;
                            a = std::fmaf(qi[size_t(t) * 512 + h * 128 + d0 + 0],
                                          ic[size_t(j) * 128 + d0 + 0], a);
                            a = std::fmaf(qi[size_t(t) * 512 + h * 128 + d0 + 1],
                                          ic[size_t(j) * 128 + d0 + 1], a);
                            a = std::fmaf(qi[size_t(t) * 512 + h * 128 + d0 + 2],
                                          ic[size_t(j) * 128 + d0 + 2], a);
                            a = std::fmaf(qi[size_t(t) * 512 + h * 128 + d0 + 3],
                                          ic[size_t(j) * 128 + d0 + 3], a);
                            pp[l] = a;
                        }
                        for (int l = 0; l < 16; ++l) pp[l] = pp[l] + pp[l + 16];
                        for (int l = 0; l < 8; ++l) pp[l] = pp[l] + pp[l + 8];
                        for (int l = 0; l < 4; ++l) pp[l] = pp[l] + pp[l + 4];
                        for (int l = 0; l < 2; ++l) pp[l] = pp[l] + pp[l + 2];
                        sh[h] = pp[0] + pp[1];
                    }
                    float s = 0.f;
                    for (int h = 0; h < 4; ++h)
                        if (sh[h] > 0.f) s += iw[size_t(t) * 4 + h] * sh[h];
                    const float got = sr[size_t(t) * stride + j];
                    if (std::memcmp(&got, &s, 4) != 0) ++bitmism;
                    maxd2 = std::max(maxd2, double(std::fabs(double(got) - double(s))));
                }
            }
            const bool okr = bitmism == 0;
            if (!okr) ++st.fails;
            ++st.checks;
            std::snprintf(buf, sizeof(buf),
                          "idx_score_ref order Q=%d ctx=%d: bit_mismatch=%d max_abs=%.3e %s\n",
                          Q, BK, bitmism, maxd2, okr ? "OK" : "FAIL");
            report += buf;
            cudaFree(d_sr);
        }
        cudaFree(d_qi); cudaFree(d_iw); cudaFree(d_ic); cudaFree(d_sc); cudaFree(d_sel);
    }
    // ---- Indexer top-k selection stress (long rows, ties, bin overflow) ----
    {
        struct SelCase {
            int nctx;
            int kind;  // 0 continuous, 1 tie-heavy (fallback), 2 sparse ties
        };
        const SelCase cases[4] = {{2049, 0}, {70001, 0}, {100000, 1}, {57003, 2}};
        int bad = 0;
        for (const SelCase& scase : cases) {
            const int nctx = scase.nctx;
            const int stride = (nctx + 15) & ~15;
            std::vector<float> hrow(size_t(stride), 0.f);
            uint32_t r = 0x9e3779b9u + uint32_t(nctx) * 2654435761u + uint32_t(scase.kind);
            auto nxt = [&]() {
                r = r * 1664525u + 1013904223u;
                return float(int32_t(r >> 8)) / float(1 << 23);
            };
            for (int j = 0; j < nctx; ++j) {
                if (scase.kind == 0) hrow[size_t(j)] = nxt() * 40.f - 20.f;
                else if (scase.kind == 1) {
                    const int qv = int(nxt() * 4.0f);  // huge tie buckets
                    hrow[size_t(j)] = float(qv);
                } else {
                    const int qv = int(nxt() * 3000.0f);
                    hrow[size_t(j)] = float(qv) * 0.001f - 1.5f;
                }
            }
            float* drow = nullptr;
            int32_t* dsel = nullptr;
            int32_t* dsel2 = nullptr;
            M5PF_TRY(cudaMalloc(&drow, size_t(stride) * 4));
            M5PF_TRY(cudaMalloc(&dsel, size_t(kIdxTopK) * 4));
            M5PF_TRY(cudaMalloc(&dsel2, size_t(kIdxTopK) * 4));
            M5PF_TRY(cudaMemcpy(drow, hrow.data(), size_t(stride) * 4,
                                cudaMemcpyHostToDevice));
            idx_select_kernel<<<1, 256>>>(drow, stride, nctx, dsel, kIdxTopK);
            idx_select_fast_kernel<<<1, 256>>>(drow, stride, nctx, dsel2, kIdxTopK);
            M5PF_TRY(cudaDeviceSynchronize());
            std::vector<int32_t> gotv(size_t(kIdxTopK) * 1);
            std::vector<int32_t> gotv2(size_t(kIdxTopK) * 1);
            M5PF_TRY(cudaMemcpy(gotv.data(), dsel, size_t(kIdxTopK) * 4,
                                cudaMemcpyDeviceToHost));
            M5PF_TRY(cudaMemcpy(gotv2.data(), dsel2, size_t(kIdxTopK) * 4,
                                cudaMemcpyDeviceToHost));
            std::vector<int> idx(nctx);
            for (int j = 0; j < nctx; ++j) idx[size_t(j)] = j;
            std::partial_sort(idx.begin(), idx.begin() + kIdxTopK, idx.end(),
                              [&](int a, int b) {
                                  if (hrow[size_t(a)] != hrow[size_t(b)])
                                      return hrow[size_t(a)] > hrow[size_t(b)];
                                  return a < b;
                              });
            std::vector<int> ref(idx.begin(), idx.begin() + kIdxTopK);
            std::sort(ref.begin(), ref.end());
            int m = 0;
            for (int j = 0; j < kIdxTopK; ++j) {
                if (gotv[size_t(j)] != ref[size_t(j)]) ++m;
                if (gotv2[size_t(j)] != ref[size_t(j)]) ++m;
            }
            bad += m;
            if (m > 0) {
                std::snprintf(buf, sizeof(buf),
                              "idx_select stress nctx=%d kind=%d mismatches=%d FAIL\n",
                              nctx, scase.kind, m);
                report += buf;
            }
            cudaFree(drow);
            cudaFree(dsel);
            cudaFree(dsel2);
        }
        const bool oks = (bad == 0);
        ++st.checks;
        if (!oks) ++st.fails;
        std::snprintf(buf, sizeof(buf),
                      "idx_select stress (4 cases, long/ties/overflow): mismatches=%d %s\n",
                      bad, oks ? "OK" : "FAIL");
        report += buf;
    }
    // ---- Attention query kernel (f32 and f16 KV) ----
    for (int kv16 = 0; kv16 < 2; ++kv16) {
        const int QN = 4, CTX = 4096, T0 = 2, TOT = T0 + QN;
        std::vector<float> q(size_t(TOT) * 4096), kvf(size_t(CTX) * 512);
        for (size_t i = 0; i < q.size(); ++i) q[i] = rnd() * 0.5f;
        for (size_t i = 0; i < kvf.size(); ++i) kvf[i] = rnd();
        std::vector<uint16_t> kvh(kvf.size());
        for (size_t i = 0; i < kvf.size(); ++i)
            kvh[i] = __half_as_ushort(__float2half(kvf[i]));
        std::vector<int32_t> sel(size_t(TOT) * kIdxTopK);
        for (int t = 0; t < TOT; ++t) {
            std::vector<int> idx(CTX);
            for (int j = 0; j < CTX; ++j) idx[j] = j;
            for (int j = 0; j < kIdxTopK; ++j) {
                rng = rng * 1664525u + 1013904223u;
                const int pos = j + int(rng % (CTX - kIdxTopK - 0)); // may collide; ok
                (void)pos;
            }
            // deterministic sorted non-colliding selection per query
            for (int j = 0; j < kIdxTopK; ++j)
                sel[size_t(t) * kIdxTopK + j] = (t * 37 + j * 2) % CTX;
        }
        // Sort each selection (kernel does not require sorted, but keep unique-ish)
        for (int t = 0; t < TOT; ++t) {
            std::vector<int> s(sel.begin() + size_t(t) * kIdxTopK,
                               sel.begin() + size_t(t + 1) * kIdxTopK);
            std::sort(s.begin(), s.end());
            std::copy(s.begin(), s.end(), sel.begin() + size_t(t) * kIdxTopK);
        }
        float* d_q = nullptr;
        float* d_out = nullptr;
        void* d_kv = nullptr;
        M5PF_TRY(cudaMalloc(&d_q, q.size() * 4));
        M5PF_TRY(cudaMalloc(&d_out, size_t(TOT) * 4096 * 4));
        M5PF_TRY(cudaMalloc(&d_kv, size_t(CTX) * 512 * (kv16 ? 2 : 4)));
        M5PF_TRY(cudaMemcpy(d_q, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
        if (kv16)
            M5PF_TRY(cudaMemcpy(d_kv, kvh.data(), kvh.size() * 2, cudaMemcpyHostToDevice));
        else
            M5PF_TRY(cudaMemcpy(d_kv, kvf.data(), kvf.size() * 4, cudaMemcpyHostToDevice));
        int32_t* d_sel = nullptr;
        M5PF_TRY(cudaMalloc(&d_sel, sel.size() * 4));
        M5PF_TRY(cudaMemcpy(d_sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        const int base_pos = 4096;
        if (kv16)
            attn_query_kernel<true><<<QN, 128>>>(
                d_q, d_out, reinterpret_cast<const uint16_t*>(d_kv), T0, QN, base_pos,
                d_sel, kIdxTopK);
        else
            attn_query_kernel<false><<<QN, 128>>>(
                d_q, d_out, reinterpret_cast<const float*>(d_kv), T0, QN, base_pos,
                d_sel, kIdxTopK);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> outgot(size_t(TOT) * 4096);
        M5PF_TRY(cudaMemcpy(outgot.data(), d_out, outgot.size() * 4,
                            cudaMemcpyDeviceToHost));
        double max_d = 0, max_ref = 0, sq = 0;
        const float scale = 1.0f / 16.0f;
        for (int tt = 0; tt < QN; ++tt) {
            const int t = T0 + tt;
            for (int h = 0; h < 16; ++h) {
                const float* qp = &q[size_t(t) * 4096 + h * 256];
                double m = -1e300;
                std::vector<double> sc(kIdxTopK);
                for (int j = 0; j < kIdxTopK; ++j) {
                    const int key = sel[size_t(t) * kIdxTopK + j];
                    double dot = 0;
                    for (int d = 0; d < 256; ++d) {
                        double kv = kv16 ? double(__half2float(
                                             __ushort_as_half(kvh[size_t(key) * 512 + d])))
                                         : double(kvf[size_t(key) * 512 + d]);
                        dot += double(qp[d]) * kv;
                    }
                    sc[j] = dot * double(scale);
                    m = std::max(m, sc[j]);
                }
                double lsum = 0;
                double acc[256] = {0};
                for (int j = 0; j < kIdxTopK; ++j) {
                    const int key = sel[size_t(t) * kIdxTopK + j];
                    const double wgt = std::exp(sc[j] - m);
                    lsum += wgt;
                    for (int d = 0; d < 256; ++d) {
                        double vv = kv16
                                        ? double(__half2float(__ushort_as_half(
                                              kvh[size_t(key) * 512 + 256 + d])))
                                        : double(kvf[size_t(key) * 512 + 256 + d]);
                        acc[d] += wgt * vv;
                    }
                }
                for (int d = 0; d < 256; ++d) {
                    const double ref = acc[d] / lsum;
                    const double got = double(outgot[size_t(t) * 4096 + h * 256 + d]);
                    const double dd = std::fabs(got - ref);
                    max_d = std::max(max_d, dd);
                    max_ref = std::max(max_ref, std::fabs(ref));
                    sq += dd * dd;
                }
            }
        }
        const bool ok = max_d < 2e-3 * std::max(1e-3, max_ref) + 1e-4;
        ++st.checks;
        if (!ok) ++st.fails;
        std::snprintf(buf, sizeof(buf),
                      "attn_query kv=%s Q=%d sel=%d: max_abs=%.3e rms=%.3e max_ref=%.3e %s\n",
                      kv16 ? "f16" : "f32", QN, kIdxTopK, max_d,
                      std::sqrt(sq / double(QN * 4096)), max_ref, ok ? "OK" : "FAIL");
        report += buf;
        cudaFree(d_q); cudaFree(d_out); cudaFree(d_kv); cudaFree(d_sel);
    }
    // silence unused warning for T0 etc if needed
    return st.fails;
}

// ---------------------------------------------------------------------------
// Wave M5-2 parity self-tests: TC attention, TC indexer scoring, chunk WY GDN,
// GEMM v4, split3 router/alpha-beta GEMM, packed expert tile kernels, CPU
// host expert offload.
// ---------------------------------------------------------------------------
static int selftest_wave1(const M5Model& model, std::string& report) {
    int checks = 0, fails = 0;
    char buf[640];
    uint32_t rng = 135791357u;
    auto rnd = [&]() {
        rng = rng * 1664525u + 1013904223u;
        return (float(int32_t(rng >> 8)) / float(1 << 23) - 0.5f) * 2.0f;
    };
    auto f2h = [](float x) -> uint16_t {
        const __half h = __float2half_rn(x);
        return __half_as_ushort(h);
    };
    // ---- 1. GEMM v4 vs v3 (f32 + f16 clamp_relu2 epilogues) ----
    {
        const int M = 300, O = 256, K = 128;
        std::vector<uint16_t> W(size_t(O) * K), X(size_t(M) * K);
        for (auto& v : W) v = f2h(rnd() * 0.25f);
        for (auto& v : X) v = f2h(rnd() * 0.5f);
        uint16_t *dW = nullptr, *dX = nullptr;
        float *dY0 = nullptr, *dY1 = nullptr;
        uint16_t *dH0 = nullptr, *dH1 = nullptr;
        M5PF_TRY(cudaMalloc(&dW, W.size() * 2));
        M5PF_TRY(cudaMalloc(&dX, X.size() * 2));
        M5PF_TRY(cudaMalloc(&dY0, size_t(M) * O * 4));
        M5PF_TRY(cudaMalloc(&dY1, size_t(M) * O * 4));
        M5PF_TRY(cudaMalloc(&dH0, size_t(M) * O * 2));
        M5PF_TRY(cudaMalloc(&dH1, size_t(M) * O * 2));
        M5PF_TRY(cudaMemcpy(dW, W.data(), W.size() * 2, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(dX, X.data(), X.size() * 2, cudaMemcpyHostToDevice));
        f16_gemm_launch_epi<0>(dW, O, dX, M, K, dY0, nullptr, 0);
        m5pf_w1::f16_gemm_v4(dW, O, dX, M, K, dY1, 0, nullptr, 0);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> y0(size_t(M) * O), y1(size_t(M) * O);
        M5PF_TRY(cudaMemcpy(y0.data(), dY0, y0.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(y1.data(), dY1, y1.size() * 4, cudaMemcpyDeviceToHost));
        double max_d = 0, max_ref = 0;
        for (size_t i = 0; i < y0.size(); ++i) {
            max_d = std::max(max_d, double(std::fabs(y0[i] - y1[i])));
            max_ref = std::max(max_ref, double(std::fabs(y0[i])));
        }
        bool ok = max_d <= 1e-6 * std::max(1.0, max_ref) + 1e-7;
        ++checks;
        if (!ok) ++fails;
        std::snprintf(buf, sizeof(buf),
                      "wave1 gemm_v4 vs v3 (M=%d O=%d K=%d epi0): max_abs=%.3e max_ref=%.3e %s\n",
                      M, O, K, max_d, max_ref, ok ? "OK" : "FAIL");
        report += buf;
        f16_gemm_launch_epi<2>(dW, O, dX, M, K, dH0, nullptr, 0);
        m5pf_w1::f16_gemm_v4(dW, O, dX, M, K, dH1, 2, nullptr, 0);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<uint16_t> h0(size_t(M) * O), h1(size_t(M) * O);
        M5PF_TRY(cudaMemcpy(h0.data(), dH0, h0.size() * 2, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(h1.data(), dH1, h1.size() * 2, cudaMemcpyDeviceToHost));
        double hd = 0;
        for (size_t i = 0; i < h0.size(); ++i)
            hd = std::max(hd, double(std::fabs(__half2float(__ushort_as_half(h0[i])) -
                                               __half2float(__ushort_as_half(h1[i])))));
        ok = hd == 0.0;
        ++checks;
        if (!ok) ++fails;
        std::snprintf(buf, sizeof(buf),
                      "wave1 gemm_v4 vs v3 (epi2 clamp_relu2->f16): max_abs=%.3e %s\n", hd,
                      ok ? "OK" : "FAIL");
        report += buf;
        // ---- Wave M5-2c GEMM kernels (v5, v5w, v11) parity vs v3 ----
        auto check_v5_family = [&](const char* name, auto&& launch_epi0, auto&& launch_epi2) {
            M5PF_TRY(cudaMemset(dY1, 0, size_t(M) * O * 4));
            launch_epi0();
            M5PF_TRY(cudaDeviceSynchronize());
            M5PF_TRY(cudaMemcpy(y1.data(), dY1, y1.size() * 4, cudaMemcpyDeviceToHost));
            double md = 0, mr = 0;
            for (size_t i = 0; i < y0.size(); ++i) {
                md = std::max(md, double(std::fabs(y0[i] - y1[i])));
                mr = std::max(mr, double(std::fabs(y0[i])));
            }
            M5PF_TRY(cudaMemset(dH1, 0, size_t(M) * O * 2));
            launch_epi2();
            M5PF_TRY(cudaDeviceSynchronize());
            M5PF_TRY(cudaMemcpy(h1.data(), dH1, h1.size() * 2, cudaMemcpyDeviceToHost));
            double hb = 0;
            for (size_t i = 0; i < h0.size(); ++i)
                hb = std::max(hb, double(std::fabs(__half2float(__ushort_as_half(h0[i])) -
                                                   __half2float(__ushort_as_half(h1[i])))));
            bool vok = md <= 1e-6 * std::max(1.0, mr) + 1e-7 && hb == 0.0;
            ++checks;
            if (!vok) ++fails;
            std::snprintf(buf, sizeof(buf),
                          "wave1 %s vs v3 (M=%d O=%d K=%d): epi0 max_abs=%.3e epi2 bitdiff=%.3e "
                          "%s\n",
                          name, M, O, K, md, hb, vok ? "OK" : "FAIL");
            report += buf;
        };
        check_v5_family(
            "gemm_v5", [&] { m5pf_w1::f16_gemm_v5_epi<0, false>(dW, O, dX, M, K, dY1, nullptr, 0); },
            [&] { m5pf_w1::f16_gemm_v5_epi<2, false>(dW, O, dX, M, K, dH1, nullptr, 0); });
        check_v5_family(
            "gemm_v5w", [&] { m5pf_w1::f16_gemm_v5_epi<0, true>(dW, O, dX, M, K, dY1, nullptr, 0); },
            [&] { m5pf_w1::f16_gemm_v5_epi<2, true>(dW, O, dX, M, K, dH1, nullptr, 0); });
        check_v5_family(
            "gemm_v11", [&] { m5pf_w1::f16_gemm_v11_epi<0>(dW, O, dX, M, K, dY1, nullptr, 0); },
            [&] { m5pf_w1::f16_gemm_v11_epi<2>(dW, O, dX, M, K, dH1, nullptr, 0); });
        cudaFree(dW); cudaFree(dX); cudaFree(dY0); cudaFree(dY1); cudaFree(dH0); cudaFree(dH1);
    }
    // ---- 2. split3 GEMM (router shape 16 x 512 x 3072) vs double ref ----
    {
        const int M = 16, N = 512, K = 3072;
        std::vector<float> W(size_t(N) * K), X(size_t(M) * K);
        for (auto& v : W) v = rnd() * 0.05f;
        for (auto& v : X) v = rnd() * 0.5f;
        std::vector<uint16_t> Wh(size_t(N) * K), Wl(size_t(N) * K);
        std::vector<uint16_t> Xh(size_t(M) * K), Xl(size_t(M) * K);
        for (size_t i = 0; i < W.size(); ++i) {
            const __half h = __float2half_rn(W[i]);
            Wh[i] = __half_as_ushort(h);
            Wl[i] = f2h(W[i] - __half2float(h));
        }
        for (size_t i = 0; i < X.size(); ++i) {
            const __half h = __float2half_rn(X[i]);
            Xh[i] = __half_as_ushort(h);
            Xl[i] = f2h(X[i] - __half2float(h));
        }
        uint16_t *dWh = nullptr, *dWl = nullptr, *dXh = nullptr, *dXl = nullptr;
        float* dY = nullptr;
        M5PF_TRY(cudaMalloc(&dWh, Wh.size() * 2));
        M5PF_TRY(cudaMalloc(&dWl, Wl.size() * 2));
        M5PF_TRY(cudaMalloc(&dXh, Xh.size() * 2));
        M5PF_TRY(cudaMalloc(&dXl, Xl.size() * 2));
        M5PF_TRY(cudaMalloc(&dY, size_t(M) * N * 4));
        M5PF_TRY(cudaMemcpy(dWh, Wh.data(), Wh.size() * 2, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(dWl, Wl.data(), Wl.size() * 2, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(dXh, Xh.data(), Xh.size() * 2, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(dXl, Xl.data(), Xl.size() * 2, cudaMemcpyHostToDevice));
        m5pf_w1::split3_gemm_epi<0>(dWh, dWl, dXh, dXl, M, N, K, dY, nullptr, 0);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> Y(size_t(M) * N);
        M5PF_TRY(cudaMemcpy(Y.data(), dY, Y.size() * 4, cudaMemcpyDeviceToHost));
        double max_d = 0, max_ref = 0;
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; n += 7) {  // sample every 7th output
                double ref = 0.0;
                for (int k = 0; k < K; ++k)
                    ref += double(W[size_t(n) * K + k]) * double(X[size_t(m) * K + k]);
                const double got = Y[size_t(m) * N + n];
                max_d = std::max(max_d, std::fabs(got - ref));
                max_ref = std::max(max_ref, std::fabs(ref));
            }
        }
        bool ok = max_d <= 2e-4 * std::max(1.0, max_ref) + 1e-5;
        ++checks;
        if (!ok) ++fails;
        std::snprintf(buf, sizeof(buf),
                      "wave1 split3 router gemm (M=%d N=%d K=%d): max_abs=%.3e max_ref=%.3e %s\n",
                      M, N, K, max_d, max_ref, ok ? "OK" : "FAIL");
        report += buf;
        cudaFree(dWh); cudaFree(dWl); cudaFree(dXh); cudaFree(dXl); cudaFree(dY);
    }
    // ---- 3. TC attention vs scalar reference (f16/f32 KV, sparse + dense) ----
    {
        auto run_attn_case = [&](bool kv16, bool sparse, int base_pos) {
            const int QN = 3, CTX = 4096;
            std::vector<float> q(size_t(QN) * 4096), kvf(size_t(CTX) * 512);
            for (auto& v : q) v = rnd() * 0.25f;
            for (auto& v : kvf) v = rnd() * 0.25f;
            std::vector<uint16_t> kvh(kvf.size());
            for (size_t i = 0; i < kvf.size(); ++i) kvh[i] = f2h(kvf[i]);
            std::vector<int32_t> sel(size_t(QN) * kIdxTopK);
            for (int t = 0; t < QN; ++t) {
                std::vector<int> idx(CTX);
                for (int j = 0; j < CTX; ++j) idx[j] = j;
                uint32_t s = 1234567u + uint32_t(t) * 7919u;
                for (int j = 0; j < CTX; ++j) {
                    s = s * 1664525u + 1013904223u;
                    std::swap(idx[j], idx[(s >> 8) % CTX]);
                }
                idx.resize(kIdxTopK);
                std::sort(idx.begin(), idx.end());
                for (int j = 0; j < kIdxTopK; ++j)
                    sel[size_t(t) * kIdxTopK + j] = idx[size_t(j)];
            }
            float *dq = nullptr, *do1 = nullptr, *do2 = nullptr;
            void* dkv = nullptr;
            M5PF_TRY(cudaMalloc(&dq, q.size() * 4));
            M5PF_TRY(cudaMalloc(&do1, size_t(QN) * 4096 * 4));
            M5PF_TRY(cudaMalloc(&do2, size_t(QN) * 4096 * 4));
            M5PF_TRY(cudaMalloc(&dkv, size_t(CTX) * 512 * (kv16 ? 2 : 4)));
            int32_t* dsel = nullptr;
            M5PF_TRY(cudaMalloc(&dsel, sel.size() * 4));
            M5PF_TRY(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            if (kv16)
                M5PF_TRY(cudaMemcpy(dkv, kvh.data(), kvh.size() * 2, cudaMemcpyHostToDevice));
            else
                M5PF_TRY(cudaMemcpy(dkv, kvf.data(), kvf.size() * 4, cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(dsel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
            const int32_t* sp = sparse ? dsel : nullptr;
            if (kv16) {
                attn_query_kernel<true><<<QN, 128>>>(
                    dq, do1, reinterpret_cast<const uint16_t*>(dkv), 0, QN, base_pos,
                    sp, kIdxTopK);
                m5pf_w1::attn_tc_launch<true>(dq, do2, dkv, 0, QN, base_pos, sp, kIdxTopK, 0);
            } else {
                attn_query_kernel<false><<<QN, 128>>>(
                    dq, do1, reinterpret_cast<const float*>(dkv), 0, QN, base_pos,
                    sp, kIdxTopK);
                m5pf_w1::attn_tc_launch<false>(dq, do2, dkv, 0, QN, base_pos, sp, kIdxTopK, 0);
            }
            M5PF_TRY(cudaDeviceSynchronize());
            std::vector<float> o1(size_t(QN) * 4096), o2(size_t(QN) * 4096);
            M5PF_TRY(cudaMemcpy(o1.data(), do1, o1.size() * 4, cudaMemcpyDeviceToHost));
            M5PF_TRY(cudaMemcpy(o2.data(), do2, o2.size() * 4, cudaMemcpyDeviceToHost));
            double max_d = 0, max_ref = 0, dot = 0, n1 = 0, n2 = 0;
            for (size_t i = 0; i < o1.size(); ++i) {
                const double d = std::fabs(double(o1[i]) - double(o2[i]));
                max_d = std::max(max_d, d);
                max_ref = std::max(max_ref, std::fabs(double(o1[i])));
                dot += double(o1[i]) * double(o2[i]);
                n1 += double(o1[i]) * double(o1[i]);
                n2 += double(o2[i]) * double(o2[i]);
            }
            const double cos = (n1 > 0 && n2 > 0) ? dot / std::sqrt(n1 * n2) : 1.0;
            const bool ok = max_d <= 1e-3 * std::max(1.0, max_ref) + 1e-5 && cos > 0.999999;
            ++checks;
            if (!ok) ++fails;
            std::snprintf(buf, sizeof(buf),
                          "wave1 tc_attn vs scalar kv=%s %s base=%d: max_abs=%.3e max_ref=%.3e "
                          "cos=%.8f %s\n",
                          kv16 ? "f16" : "f32", sparse ? "sparse" : "dense", base_pos, max_d,
                          max_ref, cos, ok ? "OK" : "FAIL");
            report += buf;
            cudaFree(dq); cudaFree(do1); cudaFree(do2); cudaFree(dkv); cudaFree(dsel);
        };
        run_attn_case(true, true, 2048);
        run_attn_case(false, true, 2048);
        run_attn_case(true, false, 64);
        run_attn_case(false, false, 64);
    }
    // ---- 4. TC indexer score vs tiled reference ----
    {
        const int Q = 24, BK = 2100, stride = BK + Q;
        const int rng_start = 0; (void)rng_start;
        std::vector<float> qi(size_t(Q) * 512), iw(size_t(Q) * 4),
            ic(size_t(stride) * kIdxDim);
        for (auto& v : qi) v = rnd() * 0.25f;
        for (auto& v : iw) v = rnd() * 0.5f;
        for (auto& v : ic) v = rnd() * 0.25f;
        float *dqi = nullptr, *diw = nullptr, *dic = nullptr, *ds1 = nullptr, *ds2 = nullptr;
        M5PF_TRY(cudaMalloc(&dqi, qi.size() * 4));
        M5PF_TRY(cudaMalloc(&diw, iw.size() * 4));
        M5PF_TRY(cudaMalloc(&dic, ic.size() * 4));
        M5PF_TRY(cudaMalloc(&ds1, size_t(Q) * stride * 4));
        M5PF_TRY(cudaMalloc(&ds2, size_t(Q) * stride * 4));
        M5PF_TRY(cudaMemcpy(dqi, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(diw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(dic, ic.data(), ic.size() * 4, cudaMemcpyHostToDevice));
        dim3 grid((Q + kIdxScoreQT - 1) / kIdxScoreQT, (stride + kIdxScoreBK - 1) / kIdxScoreBK);
        idx_score_tiled_kernel<<<grid, 256, kIdxScoreSmem>>>(
            dqi, diw, dic, 0, Q, Q, BK, stride, stride, stride, ds1);
        m5pf_w1::idx_score_tc_launch(dqi, diw, dic, 0, Q, Q, BK, stride, stride, stride, ds2, 0);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> sc1(size_t(Q) * stride), sc2(size_t(Q) * stride);
        M5PF_TRY(cudaMemcpy(sc1.data(), ds1, sc1.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(sc2.data(), ds2, sc2.size() * 4, cudaMemcpyDeviceToHost));
        double max_d = 0, max_ref = 0;
        for (int t = 0; t < Q; ++t) {
            const int pos = BK + t;
            for (int j = 0; j <= pos; ++j) {
                const double a = sc1[size_t(t) * stride + j];
                const double b = sc2[size_t(t) * stride + j];
                max_d = std::max(max_d, std::fabs(a - b));
                max_ref = std::max(max_ref, std::fabs(a));
            }
        }
        const bool ok = max_d <= 5e-4 * std::max(1.0, max_ref) + 1e-5;
        ++checks;
        if (!ok) ++fails;
        std::snprintf(buf, sizeof(buf),
                      "wave1 tc_idx_score vs tiled (Q=%d ctx=%d): max_abs=%.3e max_ref=%.3e %s\n",
                      Q, stride, max_d, max_ref, ok ? "OK" : "FAIL");
        report += buf;
        cudaFree(dqi); cudaFree(diw); cudaFree(dic); cudaFree(ds1); cudaFree(ds2);
    }
    // ---- 4b. TC indexer score vs tiled: multi-tile/multi-run shape (16K ctx) ----
    {
        const uint32_t rng_save_4b = rng;  // keep later tests' RNG stream unchanged
        const int Q = 64, BK = 16384, stride = BK + Q;
        std::vector<float> qi(size_t(Q) * 512), iw(size_t(Q) * 4),
            ic(size_t(stride) * kIdxDim);
        for (auto& v : qi) v = rnd() * 0.25f;
        for (auto& v : iw) v = rnd() * 0.5f;
        for (auto& v : ic) v = rnd() * 0.25f;
        float *dqi = nullptr, *diw = nullptr, *dic = nullptr, *ds1 = nullptr, *ds2 = nullptr;
        M5PF_TRY(cudaMalloc(&dqi, qi.size() * 4));
        M5PF_TRY(cudaMalloc(&diw, iw.size() * 4));
        M5PF_TRY(cudaMalloc(&dic, ic.size() * 4));
        M5PF_TRY(cudaMalloc(&ds1, size_t(Q) * stride * 4));
        M5PF_TRY(cudaMalloc(&ds2, size_t(Q) * stride * 4));
        M5PF_TRY(cudaMemcpy(dqi, qi.data(), qi.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(diw, iw.data(), iw.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMemcpy(dic, ic.data(), ic.size() * 4, cudaMemcpyHostToDevice));
        dim3 grid((Q + kIdxScoreQT - 1) / kIdxScoreQT,
                  (stride + kIdxScoreBK - 1) / kIdxScoreBK);
        idx_score_tiled_kernel<<<grid, 256, kIdxScoreSmem>>>(
            dqi, diw, dic, 0, Q, Q, BK, stride, stride, stride, ds1);
        m5pf_w1::idx_score_tc_launch(dqi, diw, dic, 0, Q, Q, BK, stride, stride, stride,
                                     ds2, 0);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> sc1(size_t(Q) * stride), sc2(size_t(Q) * stride);
        M5PF_TRY(cudaMemcpy(sc1.data(), ds1, sc1.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(sc2.data(), ds2, sc2.size() * 4, cudaMemcpyDeviceToHost));
        double max_d = 0, max_ref = 0;
        size_t bad = 0;
        for (int t = 0; t < Q; ++t) {
            const int pos = BK + t;
            for (int j = 0; j <= pos; ++j) {
                const double a = sc1[size_t(t) * stride + j];
                const double b = sc2[size_t(t) * stride + j];
                const double d = std::fabs(a - b);
                max_d = std::max(max_d, d);
                max_ref = std::max(max_ref, std::fabs(a));
                if (!(d <= 5e-4 * std::max(1.0, std::fabs(a)) + 1e-5)) ++bad;
            }
        }
        const bool ok = bad == 0;
        ++checks;
        if (!ok) ++fails;
        std::snprintf(buf, sizeof(buf),
                      "wave1 tc_idx_score long vs tiled (Q=%d ctx=%d): max_abs=%.3e "
                      "max_ref=%.3e bad=%zu %s\n",
                      Q, stride, max_d, max_ref, bad, ok ? "OK" : "FAIL");
        report += buf;
        cudaFree(dqi); cudaFree(diw); cudaFree(dic); cudaFree(ds1); cudaFree(ds2);
        rng = rng_save_4b;
    }
    // ---- 5. chunk-parallel GDN vs sequential fused kernel (M=40, 3 chunks) ----
    {
        const int M = 40;
        const int kQDim_ = kNG * kKD, kKDim_ = kNG * kR * kKD, kVDim_ = kNG * kR * kVD;
        std::vector<float> q(size_t(M) * kQDim_), k(size_t(M) * kKDim_),
            v(size_t(M) * kVDim_), gate(size_t(M) * kGDim), alpha(size_t(M) * kNG),
            beta(size_t(M) * kNG * kR), conv_w(size_t(kConvCh) * 4), ssm_a(kNG), ssm_dt(kNG),
            norm_w(kGDim), hist(size_t(3) * kConvCh), state(size_t(kNG) * kVD * kKD);
        for (auto& x : q) x = rnd() * 1.5f;
        for (auto& x : k) x = rnd() * 1.5f;
        for (auto& x : v) x = rnd() * 1.5f;
        for (auto& x : gate) x = rnd() * 1.5f;
        for (auto& x : alpha) x = rnd() * 0.5f;
        for (auto& x : beta) x = rnd() * 0.5f;
        for (auto& x : conv_w) x = rnd() * 0.5f;
        for (auto& x : ssm_a) x = -std::exp(rnd() * 0.5f);
        for (int hh = 0; hh < kNG; ++hh) {
            if ((hh % 4) == 0) ssm_a[size_t(hh)] = -200.0f;  // decay underflow
            else if ((hh % 4) == 1) ssm_a[size_t(hh)] = -6.0f;
        }
        for (auto& x : ssm_dt) x = rnd() * 0.5f;
        for (auto& x : norm_w) x = 1.0f + rnd() * 0.05f;
        for (auto& x : hist) x = rnd() * 0.5f;
        for (auto& x : state) x = rnd() * 0.25f;
        float *dq, *dk, *dv, *dg, *dcw, *dha, *dhb, *dal, *dbe, *dsa, *dsdt, *dnw;
        float *dst_a, *dst_b, *draw_a, *draw_b;
        uint16_t *drec_a, *drec_b;
        auto alloc_cp = [&](const std::vector<float>& src, float** dst) -> size_t {
            M5PF_TRY(cudaMalloc(dst, src.size() * 4));
            M5PF_TRY(cudaMemcpy(*dst, src.data(), src.size() * 4, cudaMemcpyHostToDevice));
            return src.size();
        };
        alloc_cp(q, &dq); alloc_cp(k, &dk); alloc_cp(v, &dv); alloc_cp(gate, &dg);
        alloc_cp(conv_w, &dcw); alloc_cp(hist, &dha); alloc_cp(hist, &dhb);
        alloc_cp(alpha, &dal); alloc_cp(beta, &dbe); alloc_cp(ssm_a, &dsa);
        alloc_cp(ssm_dt, &dsdt); alloc_cp(norm_w, &dnw); alloc_cp(state, &dst_a);
        M5PF_TRY(cudaMalloc(&dst_b, state.size() * 4));
        M5PF_TRY(cudaMemcpy(dst_b, state.data(), state.size() * 4, cudaMemcpyHostToDevice));
        M5PF_TRY(cudaMalloc(&draw_a, size_t(M) * kGDim * 4));
        M5PF_TRY(cudaMalloc(&draw_b, size_t(M) * kGDim * 4));
        M5PF_TRY(cudaMalloc(&drec_a, size_t(M) * kGDim * 2));
        M5PF_TRY(cudaMalloc(&drec_b, size_t(M) * kGDim * 2));
        gdn_fused_launch(M, dq, dk, dv, dg, dcw, dha, dal, dbe, dsa, dsdt, dnw, dst_a, draw_a,
                         drec_a, 1e-5f);
        m5pf_w1::gdn_chunk_launch(M, dq, dk, dv, dg, dcw, dhb, dal, dbe, dsa, dsdt, dst_b,
                                  draw_b, 0);
        dim3 ngrid((M + 7) / 8, kNG);
        gdn_norm_kernel<<<ngrid, 256>>>(draw_b, dnw, M, drec_b, 1e-5f);
        M5PF_TRY(cudaDeviceSynchronize());
        std::vector<float> ra(size_t(M) * kGDim), rb(size_t(M) * kGDim),
            sa(state.size()), sb(state.size()), hA(hist.size()), hB(hist.size());
        std::vector<uint16_t> recA(size_t(M) * kGDim), recB(size_t(M) * kGDim);
        M5PF_TRY(cudaMemcpy(ra.data(), draw_a, ra.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(rb.data(), draw_b, rb.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(sa.data(), dst_a, sa.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(sb.data(), dst_b, sb.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(hA.data(), dha, hA.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(hB.data(), dhb, hB.size() * 4, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(recA.data(), drec_a, recA.size() * 2, cudaMemcpyDeviceToHost));
        M5PF_TRY(cudaMemcpy(recB.data(), drec_b, recB.size() * 2, cudaMemcpyDeviceToHost));
        auto diff = [](const std::vector<float>& a, const std::vector<float>& b, double& mr) {
            double md = 0;
            mr = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                md = std::max(md, double(std::fabs(a[i] - b[i])));
                mr = std::max(mr, double(std::fabs(a[i])));
            }
            return md;
        };
        double mr_raw, mr_state, mr_hist;
        const double d_raw = diff(ra, rb, mr_raw);
        const double d_state = diff(sa, sb, mr_state);
        const double d_hist = diff(hA, hB, mr_hist);
        double d_rec = 0, mr_rec = 0;
        for (size_t i = 0; i < recA.size(); ++i) {
            const double a = __half2float(__ushort_as_half(recA[i]));
            const double b = __half2float(__ushort_as_half(recB[i]));
            d_rec = std::max(d_rec, std::fabs(a - b));
            mr_rec = std::max(mr_rec, std::fabs(a));
        }
        const bool ok = d_raw <= 3e-4 * std::max(1.0, mr_raw) &&
                        d_state <= 3e-4 * std::max(1.0, mr_state) &&
                        d_hist <= 3e-4 * std::max(1.0, mr_hist) &&
                        d_rec <= 3e-4 * std::max(1.0, mr_rec);
        ++checks;
        if (!ok) ++fails;
        std::snprintf(buf, sizeof(buf),
                      "wave1 gdn_chunk vs sequential M=%d: raw=%.3e/%.3e state=%.3e/%.3e "
                      "hist=%.3e/%.3e norm=%.3e/%.3e %s\n",
                      M, d_raw, mr_raw, d_state, mr_state, d_hist, mr_hist, d_rec, mr_rec,
                      ok ? "OK" : "FAIL");
        report += buf;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dcw);
        cudaFree(dha); cudaFree(dhb); cudaFree(dal); cudaFree(dbe); cudaFree(dsa);
        cudaFree(dsdt); cudaFree(dnw); cudaFree(dst_a); cudaFree(dst_b);
        cudaFree(draw_a); cudaFree(draw_b); cudaFree(drec_a); cudaFree(drec_b);
    }
    // ---- 6. packed expert tile kernels vs CPU matvec_ref ----
    {
        int il = -1;
        for (int i = 3; i < int(model.layers.size()); ++i)
            if (model.layers[size_t(i)].is_moe) { il = i; break; }
        if (il >= 0) {
            const M5Moe& Mo = model.layers[size_t(il)].moe;
            const uint64_t up_b = Mo.up_exps.expert_stride();
            const uint64_t dn_b = Mo.down_exps.expert_stride();
            const int ne = 5;
            const int exp_id = 0;
            std::vector<uint8_t> pu(up_b), pd(dn_b);
            repack_expert_tensor(Mo.up_exps.type, Mo.up_exps.data + size_t(exp_id) * up_b,
                                 pu.data(), int(Mo.up_exps.ne1), int(Mo.up_exps.ne0 / kQK));
            repack_expert_tensor(Mo.down_exps.type, Mo.down_exps.data + size_t(exp_id) * dn_b,
                                 pd.data(), int(Mo.down_exps.ne1),
                                 int(Mo.down_exps.ne0 / kQK));
            const int ntok = 6;
            std::vector<float> lat(size_t(ntok) * kLatent);
            for (auto& x : lat) x = rnd() * 0.5f;
            std::vector<MoeRoute> rts(ne);
            for (int i = 0; i < ne; ++i) {
                rts[size_t(i)].tok = i % ntok;
                rts[size_t(i)].rid = i;
                rts[size_t(i)].w = 0.5f + 0.1f * float(i);
            }
            uint8_t *dpu, *dpd;
            uint16_t *dXact, *dH;
            float *dLat, *dEd;
            MoeRoute* dRts;
            M5PF_TRY(cudaMalloc(&dpu, up_b));
            M5PF_TRY(cudaMalloc(&dpd, dn_b));
            M5PF_TRY(cudaMalloc(&dXact, size_t(kMoeCap) * kLatent * 2));
            M5PF_TRY(cudaMalloc(&dH, size_t(kMoeCap) * kExpertHidden * 2));
            M5PF_TRY(cudaMalloc(&dLat, lat.size() * 4));
            M5PF_TRY(cudaMalloc(&dEd, size_t(ne) * kLatent * 4));
            M5PF_TRY(cudaMalloc(&dRts, ne * sizeof(MoeRoute)));
            M5PF_TRY(cudaMemcpy(dpu, pu.data(), up_b, cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(dpd, pd.data(), dn_b, cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(dLat, lat.data(), lat.size() * 4, cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(dRts, rts.data(), ne * sizeof(MoeRoute),
                                cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemset(dEd, 0, size_t(ne) * kLatent * 4));
            moe_gather_act_kernel<<<(ne * kLatent + 255) / 256, 256>>>(dRts, 0, ne, dLat,
                                                                       dXact);
            m5pf_w1::moe_up_tile_launch(Mo.up_exps.type, dpu, dXact, ne, int(Mo.up_exps.ne1),
                                        dH, 0);
            m5pf_w1::moe_down_tile_launch(Mo.down_exps.type, dpd, dH, ne, int(Mo.down_exps.ne1),
                                          int(Mo.down_exps.ne0 / kQK), dRts, 0, dEd, 0);
            M5PF_TRY(cudaDeviceSynchronize());
            std::vector<float> ed(size_t(ne) * kLatent);
            M5PF_TRY(cudaMemcpy(ed.data(), dEd, ed.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<float> hup(kExpertHidden), hdn(kLatent);
            double max_d = 0, max_ref = 0;
            for (int i = 0; i < ne; ++i) {
                const float* x = lat.data() + size_t(rts[size_t(i)].tok) * kLatent;
                const uint8_t* upw = Mo.up_exps.data + size_t(exp_id) * up_b;
                const uint8_t* dnw = Mo.down_exps.data + size_t(exp_id) * dn_b;
                matvec_ref(Mo.up_exps.type, upw, kLatent, kExpertHidden, x, hup.data());
                for (auto& vv : hup) {
                    float c = 16.0f * std::tanh(vv / 16.0f);
                    if (c < 0.f) c = 0.f;
                    vv = c * c;
                }
                matvec_ref(Mo.down_exps.type, dnw, kExpertHidden, kLatent, hup.data(),
                           hdn.data());
                for (int d = 0; d < kLatent; ++d) {
                    const double ref = double(hdn[size_t(d)]) * double(rts[size_t(i)].w);
                    const double got = ed[size_t(i) * kLatent + d];
                    max_d = std::max(max_d, std::fabs(got - ref));
                    max_ref = std::max(max_ref, std::fabs(ref));
                }
            }
            const bool ok = max_d <= 2e-2 * std::max(1.0, max_ref);
            ++checks;
            if (!ok) ++fails;
            std::snprintf(buf, sizeof(buf),
                          "wave1 moe packed tile (layer=%d up=%u dn=%u ne=%d): max_abs=%.3e "
                          "max_ref=%.3e %s\n",
                          il, Mo.up_exps.type, Mo.down_exps.type, ne, max_d, max_ref,
                          ok ? "OK" : "FAIL");
            report += buf;
            // CPU AVX-512 host expert parity (same routes/inputs).
            if (host_avx512_available()) {
                std::vector<const uint8_t*> up_p(ne), dn_p(ne);
                std::vector<const float*> xs(ne);
                std::vector<float> ws(ne), acc(size_t(ntok) * kLatent, 0.f),
                    eup(size_t(ne) * kExpertHidden), edn(size_t(ne) * kLatent);
                std::vector<int> jt(ne);
                for (int i = 0; i < ne; ++i) {
                    up_p[size_t(i)] = Mo.up_exps.data + size_t(exp_id) * up_b;
                    dn_p[size_t(i)] = Mo.down_exps.data + size_t(exp_id) * dn_b;
                    xs[size_t(i)] = lat.data() + size_t(rts[size_t(i)].tok) * kLatent;
                    ws[size_t(i)] = rts[size_t(i)].w;
                    jt[size_t(i)] = rts[size_t(i)].tok;
                }
                host_experts_layer(Mo.up_exps.type, Mo.up_exps.row_bytes, Mo.down_exps.type,
                                   Mo.down_exps.row_bytes, kLatent, kExpertHidden, ntok, ne,
                                   up_p.data(), dn_p.data(), xs.data(), ws.data(), jt.data(),
                                   acc.data(), eup.data(), edn.data(), 0);
                double cd = 0, cmr = 0;
                for (int i = 0; i < ne; ++i) {
                    const int tok = rts[size_t(i)].tok;
                    for (int d = 0; d < kLatent; ++d) {
                        // CPU accumulates per token; GPU per route. Compare summed
                        // contributions only when each token has one route here.
                        if (i < ntok) {
                            const double ref = acc[size_t(tok) * kLatent + d];
                            const double got = ed[size_t(i) * kLatent + d];
                            cd = std::max(cd, std::fabs(ref - got));
                            cmr = std::max(cmr, std::fabs(ref));
                        }
                    }
                }
                const bool cok = cd <= 5e-2 * std::max(1.0, cmr);
                ++checks;
                if (!cok) ++fails;
                std::snprintf(buf, sizeof(buf),
                              "wave1 cpu_avx512 expert vs gpu tile (layer=%d ne=%d, first %d "
                              "tokens): max_abs=%.3e max_ref=%.3e %s\n",
                              il, ne, ntok, cd, cmr, cok ? "OK" : "FAIL");
                report += buf;
            }
            cudaFree(dpu); cudaFree(dpd); cudaFree(dXact); cudaFree(dH); cudaFree(dLat);
            cudaFree(dEd); cudaFree(dRts);
        }
    }
    std::snprintf(buf, sizeof(buf), "selftest_wave1: %d checks, %d failures\n", checks, fails);
    report += buf;
    return fails;
}

}  // namespace

int m5_prefill_selftest(const M5Model& model, std::string& report) {
    try {
        int fails = 0;
        fails += selftest_dense(model, report);
        fails += selftest_output_head(model, report);
        fails += selftest_moe(model, report);
        fails += selftest_gdn(report);
        fails += selftest_attn(report);
        fails += selftest_wave1(model, report);
        return fails;
    } catch (const std::exception& e) {
        report += std::string("selftest exception: ") + e.what() + "\n";
        return 1;
    }
}

int m5_prefill_microbench(const M5Model& model, std::string& report) {
    try {
        pf_init_tables();
        char buf[512];
        // ---- Dense F16 GEMM + dequant ----
        const M5Layer& L0 = model.layers[0];
        const M5Tensor& Wk = L0.gdn.k;  // IQ3_S [3072, 9216]
        const int K = int(Wk.ne0), O = int(Wk.ne1);
        uint16_t* d_w = nullptr;
        M5PF_TRY(cudaMalloc(&d_w, size_t(K) * O * 2));
        auto bench_ms = [&](auto&& fn, int reps) {
            cudaEvent_t a, b;
            cudaEventCreate(&a); cudaEventCreate(&b);
            fn();
            cudaDeviceSynchronize();
            cudaEventRecord(a);
            for (int i = 0; i < reps; ++i) fn();
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, a, b);
            cudaEventDestroy(a); cudaEventDestroy(b);
            return double(ms) / reps;
        };
        {
            // dequant timing from VRAM source (as in engine)
            uint8_t* d_wsrc = nullptr;
            M5PF_TRY(cudaMalloc(&d_wsrc, Wk.nbytes));
            M5PF_TRY(cudaMemcpy(d_wsrc, Wk.data, Wk.nbytes, cudaMemcpyHostToDevice));
            double ms = bench_ms([&] {
                dequant_mat_to_f16(Wk.type, d_wsrc, K, O, Wk.row_bytes, d_w);
            }, 20);
            std::snprintf(buf, sizeof(buf),
                          "micro dequant k(9216x3072 IQ3_S): %.3f ms (%.1f GB/s quant read, "
                          "%.1f GB/s f16 write)\n",
                          ms, double(Wk.nbytes) / 1e6 / ms, double(K) * O * 2 / 1e6 / ms);
            report += buf;
            cudaFree(d_wsrc);
        }
        for (int M : {512, 1024, 4096}) {
            uint16_t* d_x = nullptr;
            float* d_y = nullptr;
            M5PF_TRY(cudaMalloc(&d_x, size_t(M) * K * 2));
            M5PF_TRY(cudaMalloc(&d_y, size_t(M) * O * 4));
            cudaMemset(d_x, 0, size_t(M) * K * 2);
            double ms = bench_ms([&] { f16_gemm(d_w, O, d_x, M, K, d_y, 0); }, 10);
            double flops = 2.0 * double(M) * O * K;
            std::snprintf(buf, sizeof(buf),
                          "micro f16_gemm k(3072x9216) M=%d: %.3f ms -> %.2f TFLOPS "
                          "(w_f16 %.1f GB/s)\n",
                          M, ms, flops / 1e9 / ms, double(O) * K * 2 / 1e6 / ms);
            report += buf;
            cudaFree(d_x); cudaFree(d_y);
        }
        {
            const M5Tensor& Wu = L0.dense.up;  // Q8_0 [3072, 12288]
            const int K2 = int(Wu.ne0), O2 = int(Wu.ne1);
            uint16_t* d_w2 = nullptr;
            uint8_t* d_w2src = nullptr;
            M5PF_TRY(cudaMalloc(&d_w2, size_t(K2) * O2 * 2));
            M5PF_TRY(cudaMalloc(&d_w2src, Wu.nbytes));
            M5PF_TRY(cudaMemcpy(d_w2src, Wu.data, Wu.nbytes, cudaMemcpyHostToDevice));
            double msd = bench_ms([&] {
                dequant_mat_to_f16(Wu.type, d_w2src, K2, O2, Wu.row_bytes, d_w2);
            }, 20);
            std::snprintf(buf, sizeof(buf),
                          "micro dequant dense_up(12288x3072 Q8_0): %.3f ms\n", msd);
            report += buf;
            cudaFree(d_w2src);
            for (int M : {512, 4096}) {
                uint16_t* d_x = nullptr; float* d_y = nullptr;
                M5PF_TRY(cudaMalloc(&d_x, size_t(M) * K2 * 2));
                M5PF_TRY(cudaMalloc(&d_y, size_t(M) * O2 * 4));
                cudaMemset(d_x, 0, size_t(M) * K2 * 2);
                double ms = bench_ms([&] { f16_gemm(d_w2, O2, d_x, M, K2, d_y, 0); }, 5);
                double flops = 2.0 * double(M) * O2 * K2;
                std::snprintf(buf, sizeof(buf),
                              "micro f16_gemm dense_up(3072x12288) M=%d: %.3f ms -> %.2f "
                              "TFLOPS\n", M, ms, flops / 1e9 / ms);
                report += buf;
                cudaFree(d_x); cudaFree(d_y);
            }
            cudaFree(d_w2);
        }
        cudaFree(d_w);

        // ---- MoE expert streaming kernel ----
        const M5Layer& L3 = model.layers[3];
        if (L3.is_moe) {
            const M5Moe& Mo = L3.moe;
            const uint64_t up_b = Mo.up_exps.expert_stride();
            const uint64_t dn_b = Mo.down_exps.expert_stride();
            const size_t total_b = 512 * (up_b + dn_b);
            void* h_pin = nullptr;
            void* h_pin_dev = nullptr;
            M5PF_TRY(cudaHostAlloc(&h_pin, total_b, cudaHostAllocMapped));
            M5PF_TRY(cudaHostGetDevicePointer(&h_pin_dev, h_pin, 0));
            uint8_t* hp = reinterpret_cast<uint8_t*>(h_pin);
            {
                const int nthreads = 12;
                std::atomic<int> next{0};
                auto worker = [&]() {
                    for (;;) {
                        const int idx = next.fetch_add(1);
                        if (idx >= 1024) break;
                        const int e = idx & 511;
                        if (idx < 512) {
                            repack_expert_tensor(Mo.up_exps.type,
                                                 Mo.up_exps.data + size_t(e) * up_b,
                                                 hp + size_t(e) * up_b,
                                                 int(Mo.up_exps.ne1),
                                                 int(Mo.up_exps.ne0 / kQK));
                        } else {
                            repack_expert_tensor(Mo.down_exps.type,
                                                 Mo.down_exps.data + size_t(e) * dn_b,
                                                 hp + 512 * up_b + size_t(e) * dn_b,
                                                 int(Mo.down_exps.ne1),
                                                 int(Mo.down_exps.ne0 / kQK));
                        }
                    }
                };
                std::vector<std::thread> ths;
                for (int i = 0; i < nthreads; ++i) ths.emplace_back(worker);
                for (auto& th : ths) th.join();
            }
            const uint8_t* hd = reinterpret_cast<const uint8_t*>(h_pin_dev);
            std::vector<const uint8_t*> up_tbl(512), dn_tbl(512);
            for (int e = 0; e < 512; ++e) {
                up_tbl[size_t(e)] = hd + size_t(e) * up_b;
                dn_tbl[size_t(e)] = hd + 512 * up_b + size_t(e) * dn_b;
            }
            const uint8_t **d_up = nullptr, **d_dn = nullptr;
            M5PF_TRY(cudaMalloc(&d_up, 512 * sizeof(void*)));
            M5PF_TRY(cudaMalloc(&d_dn, 512 * sizeof(void*)));
            M5PF_TRY(cudaMemcpy(d_up, up_tbl.data(), 512 * sizeof(void*),
                                cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(d_dn, dn_tbl.data(), 512 * sizeof(void*),
                                cudaMemcpyHostToDevice));
            const int nblocks = 48;
            uint16_t *d_xs = nullptr, *d_hs = nullptr;
            float *d_xin = nullptr, *d_ed = nullptr;
            int32_t *d_cnt = nullptr, *d_off = nullptr, *d_ctr = nullptr;
            MoeRoute* d_rt = nullptr;
            M5PF_TRY(cudaMalloc(&d_xs, size_t(nblocks) * kMoeCap * kLatent * 2));
            M5PF_TRY(cudaMalloc(&d_hs, size_t(nblocks) * kMoeCap * kExpertHidden * 2));
            M5PF_TRY(cudaMalloc(&d_xin, size_t(4096) * kLatent * 4));
            M5PF_TRY(cudaMalloc(&d_ed, size_t(4096) * kTopK * kLatent * 4));
            M5PF_TRY(cudaMalloc(&d_cnt, 512 * 4));
            M5PF_TRY(cudaMalloc(&d_off, 513 * 4));
            M5PF_TRY(cudaMalloc(&d_ctr, 4));
            M5PF_TRY(cudaMemset(d_xin, 0, size_t(4096) * kLatent * 4));
            cudaMalloc(&d_rt, size_t(4096) * kTopK * sizeof(MoeRoute));
            for (int M : {512, 1024, 2048, 4096}) {
                const int R = M * kTopK;
                std::vector<int32_t> cnt(512, 0);
                for (int r = 0; r < R; ++r) cnt[size_t(r % 512)]++;
                std::vector<int32_t> off(513);
                int acc = 0;
                for (int e = 0; e < 512; ++e) { off[size_t(e)] = acc; acc += cnt[size_t(e)]; }
                off[512] = acc;
                std::vector<int> cur(off.begin(), off.begin() + 512);
                std::vector<MoeRoute> rt(static_cast<size_t>(R));
                for (int r = 0; r < R; ++r) {
                    const int e = r % 512;
                    MoeRoute rr;
                    rr.tok = r / kTopK;
                    rr.rid = r;
                    rr.w = 0.1f;
                    rr.pad = 0;
                    rt[size_t(cur[size_t(e)]++)] = rr;
                }
                M5PF_TRY(cudaMemcpy(d_cnt, cnt.data(), 512 * 4, cudaMemcpyHostToDevice));
                M5PF_TRY(cudaMemcpy(d_off, off.data(), 513 * 4, cudaMemcpyHostToDevice));
                M5PF_TRY(cudaMemcpy(d_rt, rt.data(), size_t(R) * sizeof(MoeRoute),
                                    cudaMemcpyHostToDevice));
                double ms = bench_ms([&] {
                    M5PF_TRY(cudaMemsetAsync(d_ctr, 0, 4, 0));
                    moe_expert_launch(int(Mo.up_exps.type), int(Mo.down_exps.type), d_up,
                                      d_dn, Mo.up_exps.row_bytes, Mo.down_exps.row_bytes,
                                      d_xin, d_rt, d_cnt, d_off, d_ctr, nullptr, kExperts, M, d_xs, d_hs,
                                      d_ed, nblocks, 0);
                }, 3);
                const double gb = double(total_b) / 1e9;
                std::snprintf(buf, sizeof(buf),
                              "micro moe_expert layer3 M=%d (all host): %.3f ms -> %.2f GB/s "
                              "(%.2f GB streamed)\n",
                              M, ms, gb / (ms * 1e-3), gb);
                report += buf;
            }
            // VRAM-resident expert copy to isolate decode/compute overhead.
            {
                uint8_t *dv_up = nullptr, *dv_dn = nullptr;
                M5PF_TRY(cudaMalloc(&dv_up, 512 * up_b));
                M5PF_TRY(cudaMalloc(&dv_dn, 512 * dn_b));
                M5PF_TRY(cudaMemcpy(dv_up, hp, 512 * up_b, cudaMemcpyHostToDevice));
                M5PF_TRY(cudaMemcpy(dv_dn, hp + 512 * up_b, 512 * dn_b,
                                    cudaMemcpyHostToDevice));
                std::vector<const uint8_t*> ut(512), dt(512);
                for (int e = 0; e < 512; ++e) {
                    ut[size_t(e)] = dv_up + size_t(e) * up_b;
                    dt[size_t(e)] = dv_dn + size_t(e) * dn_b;
                }
                const uint8_t **dut = nullptr, **ddt = nullptr;
                M5PF_TRY(cudaMalloc(&dut, 512 * sizeof(void*)));
                M5PF_TRY(cudaMalloc(&ddt, 512 * sizeof(void*)));
                M5PF_TRY(cudaMemcpy(dut, ut.data(), 512 * sizeof(void*),
                                    cudaMemcpyHostToDevice));
                M5PF_TRY(cudaMemcpy(ddt, dt.data(), 512 * sizeof(void*),
                                    cudaMemcpyHostToDevice));
                for (int M : {512, 4096}) {
                    const int R = M * kTopK;
                    std::vector<int32_t> cnt(512, 0);
                    for (int r = 0; r < R; ++r) cnt[size_t(r % 512)]++;
                    std::vector<int32_t> off(513);
                    int acc = 0;
                    for (int e = 0; e < 512; ++e) { off[size_t(e)] = acc; acc += cnt[size_t(e)]; }
                    off[512] = acc;
                    std::vector<int> cur(off.begin(), off.begin() + 512);
                    std::vector<MoeRoute> rt(static_cast<size_t>(R));
                    for (int r = 0; r < R; ++r) {
                        const int e = r % 512;
                        MoeRoute rr;
                        rr.tok = r / kTopK; rr.rid = r; rr.w = 0.1f; rr.pad = 0;
                        rt[size_t(cur[size_t(e)]++)] = rr;
                    }
                    M5PF_TRY(cudaMemcpy(d_cnt, cnt.data(), 512 * 4, cudaMemcpyHostToDevice));
                    M5PF_TRY(cudaMemcpy(d_off, off.data(), 513 * 4, cudaMemcpyHostToDevice));
                    M5PF_TRY(cudaMemcpy(d_rt, rt.data(), size_t(R) * sizeof(MoeRoute),
                                        cudaMemcpyHostToDevice));
                    double ms = bench_ms([&] {
                        M5PF_TRY(cudaMemsetAsync(d_ctr, 0, 4, 0));
                        moe_expert_launch(int(Mo.up_exps.type), int(Mo.down_exps.type), dut,
                                          ddt, Mo.up_exps.row_bytes, Mo.down_exps.row_bytes,
                                          d_xin, d_rt, d_cnt, d_off, d_ctr, nullptr, kExperts, M, d_xs, d_hs,
                                          d_ed, nblocks, 0);
                    }, 3);
                    std::snprintf(buf, sizeof(buf),
                                  "micro moe_expert layer3 M=%d (all VRAM): %.3f ms\n", M, ms);
                    report += buf;
                }
                cudaFree(dv_up); cudaFree(dv_dn); cudaFree(dut); cudaFree(ddt);
            }
            cudaFree(d_xs); cudaFree(d_hs); cudaFree(d_xin); cudaFree(d_ed);
            cudaFree(d_cnt); cudaFree(d_off); cudaFree(d_ctr); cudaFree(d_rt);
            cudaFree(d_up); cudaFree(d_dn);
            cudaFreeHost(h_pin);
        }
        // ---- GDN fused kernel ----
        {
            const M5Layer& L = model.layers[0];
            const int Mmax = 4096;
            float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_gate = nullptr,
                  *d_alpha = nullptr, *d_beta = nullptr, *d_hist = nullptr,
                  *d_state = nullptr;
            uint16_t* d_orec = nullptr;
            float* d_raw = nullptr;
            M5PF_TRY(cudaMalloc(&d_raw, size_t(Mmax) * kGDim * 4));
            M5PF_TRY(cudaMalloc(&d_q, size_t(Mmax) * kQDim * 4));
            M5PF_TRY(cudaMalloc(&d_k, size_t(Mmax) * kKDim * 4));
            M5PF_TRY(cudaMalloc(&d_v, size_t(Mmax) * kVDim * 4));
            M5PF_TRY(cudaMalloc(&d_gate, size_t(Mmax) * kGDim * 4));
            M5PF_TRY(cudaMalloc(&d_alpha, size_t(Mmax) * kNG * 4));
            M5PF_TRY(cudaMalloc(&d_beta, size_t(Mmax) * kNG * kR * 4));
            M5PF_TRY(cudaMalloc(&d_hist, size_t(3) * kConvCh * 4));
            M5PF_TRY(cudaMalloc(&d_state, size_t(kNG) * kVD * kKD * 4));
            M5PF_TRY(cudaMalloc(&d_orec, size_t(Mmax) * kGDim * 2));
            M5PF_TRY(cudaMemset(d_q, 0, size_t(Mmax) * kQDim * 4));
            M5PF_TRY(cudaMemset(d_k, 0, size_t(Mmax) * kKDim * 4));
            M5PF_TRY(cudaMemset(d_v, 0, size_t(Mmax) * kVDim * 4));
            M5PF_TRY(cudaMemset(d_gate, 0, size_t(Mmax) * kGDim * 4));
            M5PF_TRY(cudaMemset(d_alpha, 0, size_t(Mmax) * kNG * 4));
            M5PF_TRY(cudaMemset(d_beta, 0, size_t(Mmax) * kNG * kR * 4));
            M5PF_TRY(cudaMemset(d_hist, 0, size_t(3) * kConvCh * 4));
            M5PF_TRY(cudaMemset(d_state, 0, size_t(kNG) * kVD * kKD * 4));
            float *d_conv = nullptr, *d_ssm_a = nullptr, *d_ssm_dt = nullptr,
                  *d_norm = nullptr;
            auto upload_f32 = [](const M5Tensor& t) {
                float* d = nullptr;
                M5PF_TRY(cudaMalloc(&d, size_t(t.nbytes)));
                M5PF_TRY(cudaMemcpy(d, t.data, t.nbytes, cudaMemcpyHostToDevice));
                return d;
            };
            d_conv = upload_f32(L.gdn.conv);
            d_ssm_a = upload_f32(L.gdn.ssm_a);
            d_ssm_dt = upload_f32(L.gdn.ssm_dt);
            d_norm = upload_f32(L.gdn.norm);
            for (int M : {512, 4096}) {
                double ms = bench_ms([&] {
                    gdn_fused_launch(M, d_q, d_k, d_v, d_gate, d_conv, d_hist, d_alpha,
                                     d_beta, d_ssm_a, d_ssm_dt, d_norm, d_state, d_raw,
                                     d_orec, 1e-5f);
                }, 5);
                double msf = bench_ms([&] {
                    gdn_fused_kernel<<<kNG * 2, 512, 0, 0>>>(
                        M, d_q, d_k, d_v, d_gate, d_conv, d_hist, d_alpha, d_beta,
                        d_ssm_a, d_ssm_dt, d_state, d_raw);
                }, 5);
                std::snprintf(buf, sizeof(buf),
                              "micro gdn_fused M=%d: %.3f ms (%.2f us/token/layer) "
                              "[recurrence only %.3f ms]\n",
                              M, ms, ms * 1000.0 / M, msf);
                report += buf;
            }
            cudaFree(d_conv); cudaFree(d_ssm_a); cudaFree(d_ssm_dt); cudaFree(d_norm);
            cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_gate);
            cudaFree(d_alpha); cudaFree(d_beta); cudaFree(d_hist); cudaFree(d_state);
            cudaFree(d_orec); cudaFree(d_raw);
        }
        // ---- Router FP32 GEMM microbench ----
        {
            const int M = 1024, N = 512, K = 3072;
            float *dx = nullptr, *dw = nullptr, *dy = nullptr;
            M5PF_TRY(cudaMalloc(&dx, size_t(M) * K * 4));
            M5PF_TRY(cudaMalloc(&dw, size_t(N) * K * 4));
            M5PF_TRY(cudaMalloc(&dy, size_t(M) * N * 4));
            cudaMemset(dx, 0, size_t(M) * K * 4);
            cudaMemset(dw, 0, size_t(N) * K * 4);
            double ms = bench_ms([&] { fp32_gemm(dx, dw, dy, M, N, K); }, 20);
            double fl = 2.0 * double(M) * N * K;
            std::snprintf(buf, sizeof(buf),
                          "micro fp32_gemm router(M=1024,N=512,K=3072): %.3f ms -> %.2f TFLOPS\n",
                          ms, fl / 1e9 / ms);
            report += buf;
            double msb = bench_ms([&] { fp32_gemm(dx, dw, dy, M, 96, K); }, 20);
            std::snprintf(buf, sizeof(buf),
                          "micro fp32_gemm ab(M=1024,N=96,K=3072): %.3f ms -> %.2f TFLOPS\n",
                          msb, 2.0 * double(M) * 96 * K / 1e9 / msb);
            report += buf;
            cudaFree(dx); cudaFree(dw); cudaFree(dy);
        }
        // ---- Heavy-expert GEMM shapes: tile kernel x grid-order sweep ----
        {
            const int shapes[2][3] = {{4096, 768, 1280}, {768, 4096, 1280}};
            for (int sh = 0; sh < 2; ++sh) {
                const int O = shapes[sh][0], K = shapes[sh][1], M = shapes[sh][2];
                uint16_t *dw = nullptr, *dx = nullptr;
                float* dy = nullptr;
                M5PF_TRY(cudaMalloc(&dw, size_t(O) * K * 2));
                M5PF_TRY(cudaMalloc(&dx, size_t(M) * K * 2));
                M5PF_TRY(cudaMalloc(&dy, size_t(M) * O * 4));
                cudaMemset(dw, 0, size_t(O) * K * 2);
                cudaMemset(dx, 0, size_t(M) * K * 2);
                const double fl = 2.0 * double(M) * O * K / 1e9;
                double ms0 = bench_ms([&] {
                    f16_gemm_launch_epi<0, false>(dw, O, dx, M, K, dy, nullptr, 0);
                }, 10);
                double ms1 = bench_ms([&] {
                    f16_gemm_launch_epi<0, true>(dw, O, dx, M, K, dy, nullptr, 0);
                }, 10);
                double ms2 = bench_ms([&] {
                    m5pf_w1::f16_gemm_v4_epi<0, false>(dw, O, dx, M, K, dy, nullptr, 0);
                }, 10);
                double ms3 = bench_ms([&] {
                    m5pf_w1::f16_gemm_v4_epi<0, true>(dw, O, dx, M, K, dy, nullptr, 0);
                }, 10);
                std::snprintf(buf, sizeof(buf),
                              "micro expert_gemm O=%d K=%d M=%d: v3 %.3fms %.1fTF | v3swap "
                              "%.3fms %.1fTF | v4 %.3fms %.1fTF | v4swap %.3fms %.1fTF\n",
                              O, K, M, ms0, fl / ms0, ms1, fl / ms1, ms2, fl / ms2, ms3,
                              fl / ms3);
                report += buf;
                cudaFree(dw); cudaFree(dx); cudaFree(dy);
            }
        }
        // ---- Attention / indexer microbench ----
        {
            const int Q = 1024, CTX = 8192;
            float *qi = nullptr, *iw = nullptr, *ic = nullptr, *sc = nullptr;
            M5PF_TRY(cudaMalloc(&qi, size_t(Q) * 512 * 4));
            M5PF_TRY(cudaMalloc(&iw, size_t(Q) * 4 * 4));
            M5PF_TRY(cudaMalloc(&ic, size_t(CTX) * 128 * 4));
            M5PF_TRY(cudaMalloc(&sc, size_t(Q) * CTX * 4));
            cudaMemset(qi, 0, size_t(Q) * 512 * 4);
            cudaMemset(iw, 0, size_t(Q) * 16);
            cudaMemset(ic, 0, size_t(CTX) * 128 * 4);
            M5PF_TRY(cudaFuncSetAttribute(idx_score_tiled_kernel,
                                          cudaFuncAttributeMaxDynamicSharedMemorySize,
                                          kIdxScoreSmem));
            double ms = bench_ms([&] {
                dim3 grid((Q + kIdxScoreQT - 1) / kIdxScoreQT,
                          (CTX + kIdxScoreBK - 1) / kIdxScoreBK);
                idx_score_tiled_kernel<<<grid, 256, kIdxScoreSmem>>>(
                    qi, iw, ic, 0, Q, Q, 0, CTX, CTX, CTX, sc);
            }, 5);
            double fl = double(Q) * CTX * 4 * 128 * 2;
            std::snprintf(buf, sizeof(buf),
                          "micro idx_score Q=%d ctx=%d: %.3f ms -> %.2f TFLOPS\n", Q, CTX,
                          ms, fl / 1e9 / ms);
            report += buf;
            int32_t* sel = nullptr;
            M5PF_TRY(cudaMalloc(&sel, size_t(Q) * kIdxTopK * 4));
            double ms2 = bench_ms([&] {
                idx_select_kernel<<<Q, 256>>>(sc, CTX, CTX - Q + 1, sel, kIdxTopK);
            }, 5);
            double gbsel = double(Q) * CTX * 4 * 4 / 1e9;
            std::snprintf(buf, sizeof(buf),
                          "micro idx_select Q=%d ctx=%d: %.3f ms (est %.2f GB/s reads)\n",
                          Q, CTX, ms2, gbsel / (ms2 * 1e-3));
            report += buf;
            float *q = nullptr, *kv = nullptr, *ao = nullptr;
            M5PF_TRY(cudaMalloc(&q, size_t(Q) * 4096 * 4));
            M5PF_TRY(cudaMalloc(&kv, size_t(CTX) * 512 * 4));
            M5PF_TRY(cudaMalloc(&ao, size_t(Q) * 4096 * 4));
            cudaMemset(q, 0, size_t(Q) * 4096 * 4);
            cudaMemset(kv, 0, size_t(CTX) * 512 * 4);
            // sorted pseudo-selected keys
            std::vector<int32_t> hsel(size_t(Q) * kIdxTopK);
            uint32_t rng = 123u;
            for (int t = 0; t < Q; ++t) {
                rng = rng * 1664525u + 1013904223u;
                int base = int(rng % (CTX - kIdxTopK));
                for (int j = 0; j < kIdxTopK; ++j) hsel[size_t(t) * kIdxTopK + j] = base + j;
            }
            M5PF_TRY(cudaMemcpy(sel, hsel.data(), hsel.size() * 4, cudaMemcpyHostToDevice));
            double ms3 = bench_ms([&] {
                attn_query_kernel<false><<<Q, 128>>>(q, ao, kv, 0, Q, kIdxTopK, sel,
                                                      kIdxTopK);
            }, 3);
            double fla = double(Q) * kIdxTopK * 16 * 256 * 4;
            std::snprintf(buf, sizeof(buf),
                          "micro attn_query Q=%d sel=2048 f32: %.3f ms -> %.2f TFLOPS, KV %.2f "
                          "GB/s\n",
                          Q, ms3, fla / 1e9 / ms3,
                          double(Q) * kIdxTopK * 2048 / 1e9 / (ms3 * 1e-3));
            report += buf;
            double ms4 = bench_ms([&] {
                attn_query_kernel<true><<<Q, 128>>>(
                    q, ao, reinterpret_cast<const uint16_t*>(kv), 0, Q, kIdxTopK, sel,
                    kIdxTopK);
            }, 3);
            std::snprintf(buf, sizeof(buf),
                          "micro attn_query Q=%d sel=2048 f16: %.3f ms -> %.2f TFLOPS, KV %.2f "
                          "GB/s\n",
                          Q, ms4, fla / 1e9 / ms4,
                          double(Q) * kIdxTopK * 1024 / 1e9 / (ms4 * 1e-3));
            report += buf;
            cudaFree(qi); cudaFree(iw); cudaFree(ic); cudaFree(sc); cudaFree(sel);
            cudaFree(q); cudaFree(kv); cudaFree(ao);
        }

        // ---- Wave M5-2 microbenchmarks ----
        {
            // GEMM v4 vs v3 at 3072x9216 M=1024
            const int O = 9216, K = 3072, Mm = 1024;
            uint16_t *dw2 = nullptr, *dx2 = nullptr;
            float* dy2 = nullptr;
            M5PF_TRY(cudaMalloc(&dw2, size_t(O) * K * 2));
            M5PF_TRY(cudaMalloc(&dx2, size_t(Mm) * K * 2));
            M5PF_TRY(cudaMalloc(&dy2, size_t(Mm) * O * 4));
            cudaMemset(dw2, 0, size_t(O) * K * 2);
            cudaMemset(dx2, 0, size_t(Mm) * K * 2);
            double ms_v3 = bench_ms([&] {
                f16_gemm_launch_epi<0>(dw2, O, dx2, Mm, K, dy2, nullptr, 0);
            }, 5);
            double ms_v4 = bench_ms([&] {
                m5pf_w1::f16_gemm_v4_epi<0>(dw2, O, dx2, Mm, K, dy2, nullptr, 0);
            }, 5);
            const double flops = 2.0 * double(Mm) * O * K;
            std::snprintf(buf, sizeof(buf),
                          "micro f16_gemm v3 vs v4 (9216x3072 M=%d): v3 %.3f ms %.2f TF | v4 "
                          "%.3f ms %.2f TF\n",
                          Mm, ms_v3, flops / 1e9 / ms_v3, ms_v4, flops / 1e9 / ms_v4);
            report += buf;
            cudaFree(dw2); cudaFree(dx2); cudaFree(dy2);
        }
        {
            // Split3 router GEMM (M=1024, N=512, K=3072)
            const int Mm = 1024, N = 512, K = 3072;
            uint16_t *dWh, *dWl, *dXh, *dXl;
            float* dY;
            M5PF_TRY(cudaMalloc(&dWh, size_t(N) * K * 2));
            M5PF_TRY(cudaMalloc(&dWl, size_t(N) * K * 2));
            M5PF_TRY(cudaMalloc(&dXh, size_t(Mm) * K * 2));
            M5PF_TRY(cudaMalloc(&dXl, size_t(Mm) * K * 2));
            M5PF_TRY(cudaMalloc(&dY, size_t(Mm) * N * 4));
            cudaMemset(dWh, 0, size_t(N) * K * 2);
            cudaMemset(dWl, 0, size_t(N) * K * 2);
            cudaMemset(dXh, 0, size_t(Mm) * K * 2);
            cudaMemset(dXl, 0, size_t(Mm) * K * 2);
            double ms = bench_ms([&] {
                m5pf_w1::split3_gemm_epi<0>(dWh, dWl, dXh, dXl, Mm, N, K, dY, nullptr, 0);
            }, 5);
            const double fl = 3.0 * 2.0 * double(Mm) * N * K;
            std::snprintf(buf, sizeof(buf),
                          "micro split3 router gemm (M=%d N=%d K=%d): %.3f ms -> %.2f TF "
                          "effective (3 terms)\n",
                          Mm, N, K, ms, fl / 1e9 / ms);
            report += buf;
            cudaFree(dWh); cudaFree(dWl); cudaFree(dXh); cudaFree(dXl); cudaFree(dY);
        }
        {
            // TC attention vs scalar (Q=256, sel=2048, f16 KV)
            const int Q = 256, CTX = 4096;
            std::vector<float> q(size_t(Q) * 4096);
            std::vector<uint16_t> kvh(size_t(CTX) * 512);
            for (auto& x : q) x = 0.01f;
            for (auto& x : kvh) x = __half_as_ushort(__float2half_rn(0.01f));
            std::vector<int32_t> sel(size_t(Q) * kIdxTopK);
            for (int t = 0; t < Q; ++t)
                for (int j = 0; j < kIdxTopK; ++j)
                    sel[size_t(t) * kIdxTopK + j] = (j * 2 + (t % 2)) % CTX;
            for (int t = 0; t < Q; ++t) {
                std::vector<int> row(sel.begin() + size_t(t) * kIdxTopK,
                                     sel.begin() + size_t(t + 1) * kIdxTopK);
                std::sort(row.begin(), row.end());
                std::copy(row.begin(), row.end(), sel.begin() + size_t(t) * kIdxTopK);
            }
            float *dq, *dout;
            uint16_t* dkv;
            int32_t* dsel;
            M5PF_TRY(cudaMalloc(&dq, q.size() * 4));
            M5PF_TRY(cudaMalloc(&dout, size_t(Q) * 4096 * 4));
            M5PF_TRY(cudaMalloc(&dkv, kvh.size() * 2));
            M5PF_TRY(cudaMalloc(&dsel, sel.size() * 4));
            M5PF_TRY(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(dkv, kvh.data(), kvh.size() * 2, cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(dsel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
            double ms_sc = bench_ms([&] {
                attn_query_kernel<true><<<Q, 128>>>(dq, dout, dkv, 0, Q, 2048, dsel,
                                                    kIdxTopK);
            }, 3);
            double ms_tc = bench_ms([&] {
                m5pf_w1::attn_tc_launch<true>(dq, dout, dkv, 0, Q, 2048, dsel, kIdxTopK, 0);
            }, 3);
            const double fla = double(Q) * kIdxTopK * 16 * 256 * 4;
            const double kvb = double(Q) * kIdxTopK * 1024;
            std::snprintf(buf, sizeof(buf),
                          "micro attn Q=%d sel=2048 f16: scalar %.3f ms (%.2f TF, %.0f GB/s) | "
                          "tc %.3f ms (%.2f TF, %.0f GB/s)\n",
                          Q, ms_sc, fla / 1e9 / ms_sc, kvb / 1e6 / ms_sc, ms_tc,
                          fla / 1e9 / ms_tc, kvb / 1e6 / ms_tc);
            report += buf;
            cudaFree(dq); cudaFree(dout); cudaFree(dkv); cudaFree(dsel);
        }
        {
            // TC indexer score (Q=512, ctx=8192)
            const int Q = 512, CTX = 8192;
            float *dqi, *diw, *dic, *dsc;
            M5PF_TRY(cudaMalloc(&dqi, size_t(Q) * 512 * 4));
            M5PF_TRY(cudaMalloc(&diw, size_t(Q) * 4 * 4));
            M5PF_TRY(cudaMalloc(&dic, size_t(CTX) * 128 * 4));
            M5PF_TRY(cudaMalloc(&dsc, size_t(Q) * CTX * 4));
            cudaMemset(dqi, 0, size_t(Q) * 512 * 4);
            cudaMemset(diw, 0, size_t(Q) * 4 * 4);
            cudaMemset(dic, 0, size_t(CTX) * 128 * 4);
            double ms_tiled = bench_ms([&] {
                dim3 grid((Q + kIdxScoreQT - 1) / kIdxScoreQT,
                          (CTX + kIdxScoreBK - 1) / kIdxScoreBK);
                idx_score_tiled_kernel<<<grid, 256, kIdxScoreSmem>>>(
                    dqi, diw, dic, 0, Q, Q, 0, CTX, CTX, CTX, dsc);
            }, 3);
            double ms_tc = bench_ms([&] {
                m5pf_w1::idx_score_tc_launch(dqi, diw, dic, 0, Q, Q, CTX - Q, CTX, CTX, CTX,
                                             dsc, 0);
            }, 3);
            const double fl = double(Q) * CTX * 4 * 128 * 2;
            std::snprintf(buf, sizeof(buf),
                          "micro idx_score Q=%d ctx=%d: tiled %.3f ms (%.2f TF) | tc-split3 "
                          "%.3f ms (%.2f TF raw)\n",
                          Q, CTX, ms_tiled, fl / 1e9 / ms_tiled, ms_tc, fl / 1e9 / ms_tc);
            report += buf;
            cudaFree(dqi); cudaFree(diw); cudaFree(dic); cudaFree(dsc);
        }
        // ---- Long-context indexer score + select microbench ----
        {
            const int Q = 512, CTX = 65536;
            float *qi = nullptr, *iw = nullptr, *ic = nullptr, *sc1 = nullptr, *sc2 = nullptr;
            int32_t* sel = nullptr;
            M5PF_TRY(cudaMalloc(&qi, size_t(Q) * 512 * 4));
            M5PF_TRY(cudaMalloc(&iw, size_t(Q) * 4 * 4));
            M5PF_TRY(cudaMalloc(&ic, size_t(CTX) * 128 * 4));
            M5PF_TRY(cudaMalloc(&sc1, size_t(Q) * CTX * 4));
            M5PF_TRY(cudaMalloc(&sc2, size_t(Q) * CTX * 4));
            M5PF_TRY(cudaMalloc(&sel, size_t(Q) * kIdxTopK * 4));
            cudaMemset(qi, 0, size_t(Q) * 512 * 4);
            cudaMemset(iw, 0, size_t(Q) * 16);
            cudaMemset(ic, 0, size_t(CTX) * 128 * 4);
            double ms_t = bench_ms([&] {
                dim3 grid((Q + kIdxScoreQT - 1) / kIdxScoreQT,
                          (CTX + kIdxScoreBK - 1) / kIdxScoreBK);
                idx_score_tiled_kernel<<<grid, 256, kIdxScoreSmem>>>(
                    qi, iw, ic, 0, Q, Q, 0, CTX, CTX, CTX, sc1);
            }, 2);
            double ms_c = bench_ms([&] {
                m5pf_w1::idx_score_tc_launch(qi, iw, ic, 0, Q, Q, CTX - Q, CTX, CTX, CTX,
                                             sc2, 0);
            }, 2);
            double fl = double(Q) * CTX * 4 * 128 * 2;
            std::snprintf(buf, sizeof(buf),
                          "micro idx_score_long Q=%d ctx=%d: tiled %.3f ms %.2f TF | tc %.3f "
                          "ms %.2f TF raw\n",
                          Q, CTX, ms_t, fl / 1e9 / ms_t, ms_c, fl / 1e9 / ms_c);
            report += buf;
            double ms_s = bench_ms([&] {
                idx_select_kernel<<<Q, 256>>>(sc1, CTX, CTX - Q + 1, sel, kIdxTopK);
            }, 2);
            std::snprintf(buf, sizeof(buf),
                          "micro idx_select_long Q=%d ctx=%d: %.3f ms (est %.2f GB/s over 4 "
                          "reads)\n",
                          Q, CTX, ms_s, double(Q) * CTX * 4 * 4 / 1e9 / (ms_s * 1e-3));
            report += buf;
            cudaFree(qi); cudaFree(iw); cudaFree(ic); cudaFree(sc1); cudaFree(sc2);
            cudaFree(sel);
        }
        {
            // GDN chunk vs sequential (M=512, all 24 heads)
            const int Mm = 512;
            const int kQDim_ = kNG * kKD, kKDim_ = kNG * kR * kKD, kVDim_ = kNG * kR * kVD;
            float *dq, *dk, *dv, *dg, *dcw, *dhist, *dal, *dbe, *dsa, *dsdt, *dnw, *dstate,
                *draw;
            uint16_t* drec;
            M5PF_TRY(cudaMalloc(&dq, size_t(Mm) * kQDim_ * 4));
            M5PF_TRY(cudaMalloc(&dk, size_t(Mm) * kKDim_ * 4));
            M5PF_TRY(cudaMalloc(&dv, size_t(Mm) * kVDim_ * 4));
            M5PF_TRY(cudaMalloc(&dg, size_t(Mm) * kGDim * 4));
            M5PF_TRY(cudaMalloc(&dcw, size_t(kConvCh) * 4 * 4));
            M5PF_TRY(cudaMalloc(&dhist, size_t(3) * kConvCh * 4));
            M5PF_TRY(cudaMalloc(&dal, size_t(Mm) * kNG * 4));
            M5PF_TRY(cudaMalloc(&dbe, size_t(Mm) * kNG * kR * 4));
            M5PF_TRY(cudaMalloc(&dsa, kNG * 4));
            M5PF_TRY(cudaMalloc(&dsdt, kNG * 4));
            M5PF_TRY(cudaMalloc(&dnw, kGDim * 4));
            M5PF_TRY(cudaMalloc(&dstate, size_t(kNG) * kVD * kKD * 4));
            M5PF_TRY(cudaMalloc(&draw, size_t(Mm) * kGDim * 4));
            M5PF_TRY(cudaMalloc(&drec, size_t(Mm) * kGDim * 2));
            cudaMemset(dq, 0, size_t(Mm) * kQDim_ * 4);
            cudaMemset(dk, 0, size_t(Mm) * kKDim_ * 4);
            cudaMemset(dv, 0, size_t(Mm) * kVDim_ * 4);
            cudaMemset(dg, 0, size_t(Mm) * kGDim * 4);
            cudaMemset(dcw, 0, size_t(kConvCh) * 16);
            cudaMemset(dhist, 0, size_t(3) * kConvCh * 4);
            cudaMemset(dal, 0, size_t(Mm) * kNG * 4);
            cudaMemset(dbe, 0, size_t(Mm) * kNG * kR * 4);
            cudaMemset(dsa, 0, kNG * 4);
            cudaMemset(dsdt, 0, kNG * 4);
            cudaMemset(dnw, 0, kGDim * 4);
            cudaMemset(dstate, 0, size_t(kNG) * kVD * kKD * 4);
            double ms_old = bench_ms([&] {
                gdn_fused_launch(Mm, dq, dk, dv, dg, dcw, dhist, dal, dbe, dsa, dsdt, dnw,
                                 dstate, draw, drec, 1e-5f);
            }, 5);
            double ms_new = bench_ms([&] {
                m5pf_w1::gdn_chunk_launch(Mm, dq, dk, dv, dg, dcw, dhist, dal, dbe, dsa, dsdt,
                                          dstate, draw, 0);
                dim3 ng((Mm + 7) / 8, kNG);
                gdn_norm_kernel<<<ng, 256>>>(draw, dnw, Mm, drec, 1e-5f);
            }, 5);
            std::snprintf(buf, sizeof(buf),
                          "micro gdn M=%d: sequential %.3f ms (%.2f us/tok/layer) | chunk-WY "
                          "%.3f ms (%.2f us/tok/layer)\n",
                          Mm, ms_old, ms_old * 1000.0 / Mm, ms_new, ms_new * 1000.0 / Mm);
            report += buf;
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dg); cudaFree(dcw);
            cudaFree(dhist); cudaFree(dal); cudaFree(dbe); cudaFree(dsa); cudaFree(dsdt);
            cudaFree(dnw); cudaFree(dstate); cudaFree(draw); cudaFree(drec);
        }
        {
            // Wave 4B: v5/v11/v5w GEMM throughput on the actual dense/experts
            // shapes at micro-batch M=1024/1280/2048.
            const size_t max_w = size_t(12288) * 3072;
            const size_t max_y = size_t(4096) * 4096;
            uint16_t *dw = nullptr, *dx = nullptr;
            float* dy = nullptr;
            M5PF_TRY(cudaMalloc(&dw, max_w * 2));
            M5PF_TRY(cudaMalloc(&dx, size_t(4096) * 4096 * 2));
            M5PF_TRY(cudaMalloc(&dy, max_y * 4));
            cudaMemset(dw, 0, max_w * 2);
            cudaMemset(dx, 0, size_t(4096) * 4096 * 2);
            const int shapes[][2] = {{4096, 768}, {768, 4096}, {3072, 3072},
                                     {9216, 3072}, {4608, 3072}, {1536, 3072},
                                     {3072, 1536}, {12288, 3072}};
            const int mlist_dense[] = {1024, 1280, 2048};
            const int mlist_exp[] = {256, 384, 512, 640, 768, 1024,
                                     1280, 1536, 2048, 3072, 4096};
            for (const auto& sh : shapes) {
                const int O = sh[0], K = sh[1];
                const bool is_exp_shape =
                    (O == 4096 && K == 768) || (O == 768 && K == 4096);
                const int* ml = is_exp_shape ? mlist_exp : mlist_dense;
                const int nml = is_exp_shape
                                    ? int(sizeof(mlist_exp) / sizeof(int))
                                    : int(sizeof(mlist_dense) / sizeof(int));
                for (int mi = 0; mi < nml; ++mi) {
                    const int M = ml[mi];
                    const double fl = 2.0 * double(M) * O * K;
                    double ms_v5 = bench_ms([&] {
                        m5pf_w1::f16_gemm_v5_epi<0, false>(dw, O, dx, M, K, dy, nullptr, 0);
                    }, 3);
                    double ms_v5w = bench_ms([&] {
                        m5pf_w1::f16_gemm_v5_epi<0, true>(dw, O, dx, M, K, dy, nullptr, 0);
                    }, 3);
                    double ms_v11 = bench_ms([&] {
                        m5pf_w1::f16_gemm_v11_epi<0>(dw, O, dx, M, K, dy, nullptr, 0);
                    }, 3);
                    double ms_cur = bench_ms([&] {
                        f16_gemm(dw, O, dx, M, K, dy, 0, nullptr, 0);
                    }, 3);
                    std::snprintf(buf, sizeof(buf),
                                  "micro w4b gemm O=%d K=%d M=%d: v5 %.2f | v5w %.2f | "
                                  "v11 %.2f | cur %.2f TF (v5 %.3fms)\n",
                                  O, K, M, fl / 1e9 / ms_v5, fl / 1e9 / ms_v5w,
                                  fl / 1e9 / ms_v11, fl / 1e9 / ms_cur, ms_v5);
                    report += buf;
                }
            }
            cudaFree(dw); cudaFree(dx); cudaFree(dy);
        }
        {
            // Wave 4B: realistic heartbeats for TC indexer score + 2-pass select.
            const int Q = 512, CTX = 65536;
            float *qi = nullptr, *iw = nullptr, *ic = nullptr, *sc = nullptr;
            int32_t* sel = nullptr;
            M5PF_TRY(cudaMalloc(&qi, size_t(Q) * 512 * 4));
            M5PF_TRY(cudaMalloc(&iw, size_t(Q) * 16));
            M5PF_TRY(cudaMalloc(&ic, size_t(CTX) * 128 * 4));
            M5PF_TRY(cudaMalloc(&sc, size_t(Q) * CTX * 4));
            M5PF_TRY(cudaMalloc(&sel, size_t(Q) * kIdxTopK * 4));
            cudaMemset(qi, 0, size_t(Q) * 512 * 4);
            cudaMemset(iw, 0, size_t(Q) * 16);
            cudaMemset(ic, 0, size_t(CTX) * 128 * 4);
            // Fill scores with deterministic varied floats (exercise fast path).
            std::vector<float> hsc(size_t(Q) * size_t(CTX));
            uint32_t hs = 0x9E3779B9u;
            for (size_t i = 0; i < hsc.size(); ++i) {
                float s = 0.f;
                for (int k = 0; k < 4; ++k) {
                    hs = hs * 1664525u + 1013904223u;
                    s += float((hs >> 16) & 65535) * (1.f / 65536.f) - 0.5f;
                }
                hsc[i] = s;  // approx normal, realistic exponent spread
            }
            M5PF_TRY(cudaMemcpy(sc, hsc.data(), hsc.size() * 4, cudaMemcpyHostToDevice));
            double ms_sc = bench_ms([&] {
                m5pf_w1::idx_score_tc_launch(qi, iw, ic, 0, Q, Q, CTX - Q, CTX, CTX, CTX,
                                             sc, 0);
            }, 3);
            double ms_sel = bench_ms([&] {
                idx_select_kernel<<<Q, 256>>>(sc, CTX, CTX - Q + 1, sel, kIdxTopK);
            }, 3);
            const double fl = double(Q) * CTX * 4 * 128 * 2 * 3;
            std::snprintf(buf, sizeof(buf),
                          "micro w4b idx Q=%d ctx=%d: tc_score %.3f ms (%.2f TF 3-term) | "
                          "select %.3f ms %.2f GB/s(3 reads)\n",
                          Q, CTX, ms_sc, fl / 1e9 / ms_sc, ms_sel,
                          double(Q) * CTX * 4 * 3 / 1e9 / (ms_sel * 1e-3));
            report += buf;
            cudaFree(qi); cudaFree(iw); cudaFree(ic); cudaFree(sc); cudaFree(sel);
        }
        return 0;
    } catch (const std::exception& e) {
        report += std::string("microbench error: ") + e.what() + "\n";
        return 1;
    }
}

// ===========================================================================
// M5Prefill engine implementation
// ===========================================================================
namespace {

struct PfDevMat {
    uint32_t type = 0;
    const uint8_t* d = nullptr;
    int64_t K = 0;
    int64_t N = 0;
    uint64_t row_bytes = 0;
    uint64_t bytes = 0;
    // B4 arena mode: pinned host source for bulk per-layer H2D staging.
    const uint8_t* host_pin = nullptr;
    bool host_mapped = false;
};

struct PfMix {
    const float* read = nullptr;
    const float* write = nullptr;
    const float* mix = nullptr;
};

struct PfGdn {
    PfDevMat q, k, v, gate, out;
    const float* alpha_f32 = nullptr;
    const float* beta_f32 = nullptr;
    const float* ssm_a = nullptr;
    const float* ssm_dt = nullptr;
    const float* conv = nullptr;
    const float* norm = nullptr;
    const uint16_t* ab_hi = nullptr;  // packed [128][3072] f16 hi/lo alpha+beta
    const uint16_t* ab_lo = nullptr;
};

struct PfAttn {
    PfDevMat q, k, v, out, idx_q_b, idx_k, idx_proj;
    const float* idx_proj_f32 = nullptr;
    const float* idx_q_norm_w = nullptr;
    const float* idx_q_norm_b = nullptr;
    const float* idx_k_norm_w = nullptr;
    const float* idx_k_norm_b = nullptr;
};

struct PfDense {
    PfDevMat up, down;
};

struct PfMoe {
    PfDevMat gate_inp, latent_down, latent_up, up_shexp, down_shexp;
    const float* bias_dev = nullptr;
    const float* pre_exp_norm = nullptr;
    const float* routed_norm = nullptr;
    uint32_t up_type = 0, down_type = 0;
    uint64_t up_rb = 0, dn_rb = 0;
    uint64_t up_bytes = 0, dn_bytes = 0;
    int up_N = 0, dn_N = 0, up_nb = 0, dn_nb = 0;
    const uint8_t* up_mmap = nullptr;
    const uint8_t* dn_mmap = nullptr;
    const uint8_t* up_host_dev = nullptr;
    const uint8_t* dn_host_dev = nullptr;
    int cache_count = 0;
    uint8_t* up_vram = nullptr;
    uint8_t* dn_vram = nullptr;
    const uint8_t** up_ptrs_dev = nullptr;
    const uint8_t** dn_ptrs_dev = nullptr;
    const uint16_t* gate_hi = nullptr;  // router gate_inp f16 hi/lo split
    const uint16_t* gate_lo = nullptr;
    const uint8_t* up_host_pinned = nullptr;  // host virtual ptr of pinned suffix
    const uint8_t* dn_host_pinned = nullptr;
};

struct PfLayer {
    bool is_gdn = false, has_ffn = false, is_moe = false;
    int gdp_idx = -1, attn_idx = -1;
    const float* attn_norm = nullptr;
    const float* ffn_norm = nullptr;
    PfMix hc_attn, hc_ffn;
    const float* hc_moe_read = nullptr;
    PfGdn gdn;
    PfAttn attn;
    PfDense dense;
    PfMoe moe;
    // Hoisted per-layer f16 dense weights (wave M5-2c): dequantized once per
    // layer per chunk instead of once per micro-batch.
    uint16_t *gq16 = nullptr, *gk16 = nullptr, *gv16 = nullptr, *ggate16 = nullptr,
             *gout16 = nullptr;
    uint16_t *aq16 = nullptr, *ak16 = nullptr, *av16 = nullptr, *aout16 = nullptr,
             *aidxk16 = nullptr, *aidxqb16 = nullptr;
    uint16_t *fup16 = nullptr, *fdown16 = nullptr;
    uint16_t *latent_down16 = nullptr;
};

struct ProfCat {
    enum {
        kEmbed = 0,
        kDense = 1,
        kGdn = 2,
        kAttn = 3,
        kMoeRouter = 4,
        kMoeShexp = 5,
        kMoeExperts = 6,
        kHead = 7,
        kOther = 8,
        kIdx = 9
    };
};

// Micro-batch work-buffer layout (floats per token).
constexpr int kWOffXf = kH;                   // x_f16 area: 2048 floats equiv (4096 halfs)
constexpr int kWOffBig = kH + 2048;           // stage-specific scratch
constexpr int kWAttnBig = 4096 + 256 + 256 + 128 + 512 + 4 + 4096;  // 9348
constexpr int kWGdnBig = kQDim + kKDim + kVDim + kGDim + kNG + kNG * kR;  // 18528
constexpr int kWMaxBig = kWAttnBig > kWGdnBig ? kWAttnBig : kWGdnBig;
constexpr int kWPerToken = kWOffBig + kWMaxBig;       // 23648 floats

}  // namespace

struct M5Prefill::Impl {
    const M5Model* model_ = nullptr;
    M5PrefillOptions opts_;
    int max_ctx_ = 0;
    int max_chunk_ = 0;
    int chunk_limit_ = 0;
    int mb_ = 0;
    int ng_ = 0, na_ = 0;
    int nblocks_ = 0;
    int pos_ = 0;
    bool kv16_ = false;
    bool debug_layers_ = false;
    bool debug_moe_ = false;

    std::vector<PfLayer> layers_;
    PfDevMat output_;
    const float* output_norm_ = nullptr;
    const float* hc_head_read_ = nullptr;

    std::vector<void*> dev_allocs_;
    std::vector<void*> host_allocs_;

    // Full-chunk buffers
    float* streams_ = nullptr;
    float* latent_in_ = nullptr;
    float* edown_ = nullptr;
    int32_t* ids_ = nullptr;
    float* wts_ = nullptr;
    MoeRoute* routes_ = nullptr;
    int32_t* counts_ = nullptr;
    int32_t* offsets_ = nullptr;
    int32_t* cursor_ = nullptr;
    int32_t* expert_counter_ = nullptr;
    int32_t* expert_sched_ = nullptr;
    std::vector<int32_t> host_counts_;
    std::vector<int32_t> host_sched_;
    // Wave 5B C3: pinned double-buffered route-count / tail-id D2H copies so
    // the per-layer MoE scheduler does not stall a pageable synchronous
    // cudaMemcpy (and can overlap it with the last micro-batch's attention).
    int32_t* h_counts_pin_[2] = {nullptr, nullptr};
    int32_t* h_tail_ids_pin_ = nullptr;
    cudaEvent_t ev_counts_[2] = {nullptr, nullptr};
    // Layer-major prompt routing histogram [n_layers * kExperts], accumulated
    // on host from counts_ snapshots already taken for expert scheduling.
    std::vector<uint64_t> route_counts_;
    // Recent-tail route ring (tokens): [kM5TailWindow][moe_layers * kTopK]
    // packed (layer << 9) | expert, written per MoE layer from ids_ for the
    // last min(M, kM5TailWindow) tokens of each chunk.
    std::vector<uint16_t> tail_ring_;
    std::vector<int> tail_moe_slot_;
    int tail_moe_layers_ = 0;
    int tail_moe_elems_ = 0;
    std::vector<int32_t> tail_ids_buf_;
    int tail_known_from_ = -1;
    uint16_t* xslots_ = nullptr;
    uint16_t* hslots_ = nullptr;

    // Micro-batch scratch
    float* work_ = nullptr;
    uint16_t* weight_f16_ = nullptr;
    // High-precision diagnostic split buffers
    bool hp_dense_ = false;
    int hp_mask_ = 31;
    // Wave M5-2 fast-path flags (disabled in accurate/hp mode and by env).
    bool w1_tc_attn_ = true, w1_tc_idx_ = true, w1_gdn_chunk_ = true;
    bool w1_gemm_v4_ = true, w1_async_exp_ = true, w1_cpu_exp_ = true;
    bool w1_gemm_v5_ = true;
    bool w1_hoist_ = true;
    bool cpu_avx512_ = false;
    double dbg_moe_d2h_s_ = 0.0;
    bool cpu_expert_active_ = false;
    const float* cpu_acc_ptr_ = nullptr;
    // Wave M5-2c sparse CPU offload scratch (allocated once).
    float* h_clat_ = nullptr;
    MoeRoute* h_croutes_ = nullptr;
    float* h_cacc_ = nullptr;
    int32_t* h_crid_ = nullptr;
    int32_t* h_cparams_ = nullptr;
    uint8_t* cdev_ = nullptr;
    cudaStream_t stream_cpu_ = nullptr;
    uint16_t* layer_w_f16_ = nullptr;  // hoisted per-layer dense f16 weights
    size_t layer_w_f16_elems_ = 0;
    cudaStream_t stream_copy_ = nullptr;
    cudaStream_t stream_exp_ = nullptr;
    cudaStream_t stream_pre_ = nullptr;
    // Wave 4B Q6: light-expert VRAM staging (async DMA on stream_lite_,
    // overlapped with the heavy-expert pipeline; same fused light kernel).
    cudaStream_t stream_lite_ = nullptr;
    cudaEvent_t ev_lite_ = nullptr;
    uint8_t* lite_buf_ = nullptr;
    size_t lite_buf_bytes_ = 0;
    const uint8_t** lite_up_tbl_ = nullptr;
    const uint8_t** lite_dn_tbl_ = nullptr;
    static constexpr int kLiteTblSlots = 4;
    const uint8_t** lite_pin_up_[kLiteTblSlots] = {};
    const uint8_t** lite_pin_dn_[kLiteTblSlots] = {};
    cudaEvent_t lite_tbl_ev_[kLiteTblSlots] = {};
    int lite_tbl_slot_ = 0;
    uint8_t* pf_buf_ = nullptr;
    size_t pf_slot_bytes_ = 0;
    size_t pf_buf_bytes_ = 0;
    int pf_nslots_ = 0;
    int pf_blocks_ = 16;
    uint64_t pf_seq_ = 0;
    bool w1_prefetch_ = false;
    std::vector<cudaEvent_t> pf_done_;
    std::vector<cudaEvent_t> pf_free_;
    cudaEvent_t ev_ready_ = nullptr;
    cudaEvent_t ev_cpu_data_ = nullptr;
    cudaEvent_t ev_exp_done_ = nullptr;
    cudaEvent_t ev_dma_[2] = {nullptr, nullptr};
    cudaEvent_t ev_slot_[2] = {nullptr, nullptr};
    cudaEvent_t ev_pipe_ready_[2] = {nullptr, nullptr};
    cudaEvent_t ev_pipe_free_[2] = {nullptr, nullptr};
    cudaEvent_t ev_moe_prof_[4] = {nullptr, nullptr, nullptr, nullptr};
    uint8_t* stage_up_[2] = {nullptr, nullptr};
    uint8_t* stage_dn_[2] = {nullptr, nullptr};
    float* h_lat_ = nullptr;
    size_t h_lat_cap_ = 0;
    float* h_acc_ = nullptr;
    void* h_acc_dev_ = nullptr;
    size_t h_acc_cap_ = 0;
    MoeRoute* h_routes_ = nullptr;
    size_t h_routes_cap_ = 0;
    uint16_t* weight_f16_lo_ = nullptr;
    uint16_t* xhi_ = nullptr;
    uint16_t* xlo_ = nullptr;
    float* tmp1_ = nullptr;
    float* tmp2_ = nullptr;
    float* router_tmp_ = nullptr;
    float* router_tmp2_ = nullptr;
    float* xbuf_ = nullptr;
    float* hidden_hp_ = nullptr;
    // Double-buffered pinned embedding staging: avoids overwriting host_emb_
    // while the previous micro-batch's async H2D copy may still be in flight.
    float* host_emb_[2] = {nullptr, nullptr};
    cudaEvent_t emb_ev_[2] = {nullptr, nullptr};
    bool emb_used_[2] = {false, false};

    // Attention scratch
    float* scores_ = nullptr;
    size_t score_cap_bytes_ = 0;
    int32_t* sel_ = nullptr;

    // Head buffers
    float* hnorm_ = nullptr;
    float* logits_dev_ = nullptr;
    float* hidden_rows_dev_ = nullptr;

    // Persistent state (Phase M5-5: KV/indexer are KV-only VMM arenas; plain
    // legacy slabs when max_ctx <= 16384 or M5_KV_VMM=0).
    float* gdp_state_ = nullptr;
    float* conv_hist_ = nullptr;
    std::unique_ptr<M5KvVmm> kv_vmm_;
    std::unique_ptr<M5KvVmm> idx_vmm_;
    bool kv_vmm_active_ = false;
    bool kv_written_ = false;
    // k8v4rot handoff device staging (freed with dev_allocs_ on release).
    uint8_t* k8v4_src_stage_ = nullptr;
    uint8_t* k8v4_idx_stage_ = nullptr;
    size_t k8v4_stage_rows_ = 0;
    // ---- B4 borrowed-arena mode (server) ----
    bool arena_mode_ = false;
    uint8_t* arena_base_ = nullptr;
    size_t arena_bytes_ = 0;
    size_t arena_cur_ = 0;
    int arena_chunk_ = 0;
    int arena_kv_rows_ = 0;
    // Wave 6B: decode-pool VRAM-resident expert tables (server borrow mode).
    // vram_up_/vram_dn_ hold Q4T slot addresses; per layer wave1 converts up
    // to `surv_scratch_cap` survivors into surv_scratch_ (prepacked layout)
    // and exposes them via cur_surv_up_/cur_surv_dn_.
    std::vector<std::vector<const uint8_t*>> vram_up_, vram_dn_;
    uint64_t vram_gen_ = 0;
    std::vector<uint64_t> vram_built_gen_;
    std::vector<const uint8_t*> surv_tbl_up_, surv_tbl_dn_;
    std::vector<const uint8_t*> cur_surv_up_, cur_surv_dn_;
    std::vector<uint64_t> surv_tbl_hash_l_;
    std::vector<const uint8_t**> surv_pin_up_l_, surv_pin_dn_l_;
    uint8_t* surv_scratch_ = nullptr;
    size_t surv_scratch_bytes_ = 0;
    bool surv_debug_ = false;
    // Wave 6B: per-layer host-expert prefetch buffer carved from the borrowed
    // arena; pre-stages routed host experts during non-expert compute.
    uint8_t* pref_buf_ = nullptr;
    size_t pref_bytes_ = 0;
    std::vector<std::vector<const uint8_t*>> pref_up_, pref_dn_;
    cudaEvent_t ev_pref_done_ = nullptr;
    cudaEvent_t ev_exp_free_ = nullptr;
    bool pref_wait_exp_ = false;
    bool pref_active_layer_ = false;
    // Wave 6B F1: dense staging pipeline events + split layout sizes.
    bool stage_gate_inp_ = false;
    size_t dense_early_max_ = 0;
    size_t dense_late_max_ = 0;
    bool dense_pipe_ok_ = false;
    cudaEvent_t ev_dense_early_free_ = nullptr;
    cudaEvent_t ev_dense_early_ready_ = nullptr;
    cudaEvent_t ev_dense_late_free_ = nullptr;
    cudaEvent_t ev_dense_late_ready_ = nullptr;
    uint8_t* kv_arena_base_ = nullptr;
    size_t kv_arena_layer_stride_ = 0;
    uint8_t* idx_arena_base_ = nullptr;
    size_t idx_arena_layer_stride_ = 0;
    // B4 arena mode: reusable device buffer for one layer's quantized dense
    // matrices, bulk-copied from the pinned host cache per layer/chunk.
    uint8_t* dense_stage_ = nullptr;
    size_t dense_stage_bytes_ = 0;
    std::vector<void*> dense_pin_allocs_;
    std::unordered_map<const void*, void*> dense_pin_map_;
    // B4 arena mode: device-mapped alias for the pinned host copy of each
    // dense quant tensor. GPU kernels read the quant bytes over PCIe/UVA once
    // per layer/chunk, so the 2.7 GiB dense matrices no longer occupy the
    // borrowed expert pool arena (prevents long-context arena exhaustion and
    // preserves surviving hot-expert slots across module prefill).
    std::unordered_map<const void*, void*> dense_pin_dev_map_;

    size_t pinned_bytes_ = 0;
    size_t vram_cache_bytes_ = 0;
    size_t expert_total_bytes_ = 0;

    M5PrefillTimings timings_;
    int prof_n_ = 0;
    std::vector<cudaEvent_t> prof_ev_;
    std::vector<int> prof_cat_;

    ~Impl() {
        for (void* p : dense_pin_allocs_) {
            if (p) cudaFreeHost(p);
        }
        dense_pin_allocs_.clear();
        if (stream_copy_) cudaStreamDestroy(stream_copy_);
        if (stream_exp_) cudaStreamDestroy(stream_exp_);
        if (stream_pre_) cudaStreamDestroy(stream_pre_);
        if (stream_cpu_) cudaStreamDestroy(stream_cpu_);
        if (stream_lite_) cudaStreamDestroy(stream_lite_);
        for (auto e : pf_done_) if (e) cudaEventDestroy(e);
        for (auto e : pf_free_) if (e) cudaEventDestroy(e);
        if (ev_ready_) cudaEventDestroy(ev_ready_);
        if (ev_cpu_data_) cudaEventDestroy(ev_cpu_data_);
        if (ev_exp_done_) cudaEventDestroy(ev_exp_done_);
        if (ev_lite_) cudaEventDestroy(ev_lite_);
        if (ev_dense_early_free_) cudaEventDestroy(ev_dense_early_free_);
        if (ev_dense_early_ready_) cudaEventDestroy(ev_dense_early_ready_);
        if (ev_dense_late_free_) cudaEventDestroy(ev_dense_late_free_);
        if (ev_dense_late_ready_) cudaEventDestroy(ev_dense_late_ready_);
        for (int i = 0; i < kLiteTblSlots; ++i)
            if (lite_tbl_ev_[i]) cudaEventDestroy(lite_tbl_ev_[i]);
        for (int b = 0; b < 2; ++b) {
            if (ev_dma_[b]) cudaEventDestroy(ev_dma_[b]);
            if (ev_slot_[b]) cudaEventDestroy(ev_slot_[b]);
            if (ev_pipe_ready_[b]) cudaEventDestroy(ev_pipe_ready_[b]);
            if (ev_pipe_free_[b]) cudaEventDestroy(ev_pipe_free_[b]);
            if (ev_counts_[b]) cudaEventDestroy(ev_counts_[b]);
        }
        for (int b = 0; b < 4; ++b) {
            if (ev_moe_prof_[b]) {
                cudaEventDestroy(ev_moe_prof_[b]);
                ev_moe_prof_[b] = nullptr;
            }
        }
        if (ev_pref_done_) { cudaEventDestroy(ev_pref_done_); ev_pref_done_ = nullptr; }
        if (ev_exp_free_) { cudaEventDestroy(ev_exp_free_); ev_exp_free_ = nullptr; }
        for (auto e : emb_ev_) {
            if (e) cudaEventDestroy(e);
        }
        for (auto e : prof_ev_) {
            if (e) cudaEventDestroy(e);
        }
        for (void* p : dev_allocs_) {
            if (p) cudaFree(p);
        }
        for (void* p : host_allocs_) {
            if (p) cudaFreeHost(p);
        }
    }

    size_t arena_alloc_bytes(size_t bytes, size_t align = 256) {
        const size_t off = (arena_cur_ + align - 1) & ~(align - 1);
        if (off + bytes > arena_bytes_)
            throw std::runtime_error("M5Prefill arena exhausted");
        arena_cur_ = off + bytes;
        return off;
    }

    template <typename T>
    T* alloc_dev(size_t count) {
        const size_t bytes = count * sizeof(T);
        if (arena_mode_) {
            const size_t off = arena_alloc_bytes(bytes, 256);
            return reinterpret_cast<T*>(arena_base_ + off);
        }
        void* p = nullptr;
        M5PF_TRY(cudaMalloc(&p, bytes));
        dev_allocs_.push_back(p);
        return reinterpret_cast<T*>(p);
    }

    // One-time pinned host cache of dense GGUF tensors (keyed by the stable
    // mmap/data pointer) for fast arena rebuilds + async H2D uploads.
    const void* pin_tensor_src(const void* src, size_t bytes) {
        if (!opts_.cache_dense_pinned || !src || bytes == 0) return nullptr;
        auto it = dense_pin_map_.find(src);
        if (it != dense_pin_map_.end()) return it->second;
        void* p = nullptr;
        if (cudaHostAlloc(&p, bytes, cudaHostAllocMapped) != cudaSuccess) {
            cudaGetLastError();
            if (cudaHostAlloc(&p, bytes, cudaHostAllocDefault) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
        }
        std::memcpy(p, src, bytes);
        dense_pin_allocs_.push_back(p);
        dense_pin_map_.emplace(src, p);
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess) {
            cudaGetLastError();
            dp = nullptr;
        }
        if (dp) dense_pin_dev_map_.emplace(src, dp);
        return p;
    }
    const uint8_t* pin_tensor_dev(const void* src, size_t bytes) {
        if (!opts_.cache_dense_pinned || !src || bytes == 0) return nullptr;
        auto it = dense_pin_dev_map_.find(src);
        if (it != dense_pin_dev_map_.end())
            return reinterpret_cast<const uint8_t*>(it->second);
        if (!pin_tensor_src(src, bytes)) return nullptr;
        it = dense_pin_dev_map_.find(src);
        return it == dense_pin_dev_map_.end()
                   ? nullptr
                   : reinterpret_cast<const uint8_t*>(it->second);
    }
    void upload_tensor_bytes(void* dst, const void* src, size_t bytes) {
        if (bytes == 0) return;
        const void* pinned = pin_tensor_src(src, bytes);
        if (pinned) {
            M5PF_TRY(cudaMemcpyAsync(dst, pinned, bytes, cudaMemcpyHostToDevice, 0));
            return;
        }
        M5PF_TRY(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    }

    const float* upload_floats(const float* src, size_t n) {
        float* d = alloc_dev<float>(n);
        M5PF_TRY(cudaMemcpy(d, src, n * 4, cudaMemcpyHostToDevice));
        return d;
    }
    const float* upload_f32_tensor(const M5Tensor& t) {
        if (t.type != T_F32) throw std::runtime_error("upload_f32_tensor: not F32");
        const size_t n = static_cast<size_t>(t.nbytes / 4);
        float* d = alloc_dev<float>(n);
        upload_tensor_bytes(d, t.data, size_t(t.nbytes));
        return d;
    }
    const uint8_t* upload_f32_raw(const M5Tensor& t) {
        if (t.type != T_F32) throw std::runtime_error("upload_f32_raw: not F32");
        uint8_t* d = alloc_dev<uint8_t>(static_cast<size_t>(t.nbytes));
        upload_tensor_bytes(d, t.data, size_t(t.nbytes));
        return d;
    }
    const float* upload_bf16_as_f32(const M5Tensor& t, int N, int K) {
        std::vector<float> tmp(static_cast<size_t>(N) * static_cast<size_t>(K));
        const uint16_t* src = reinterpret_cast<const uint16_t*>(t.data);
        for (int n = 0; n < N; ++n) {
            const uint64_t row_off = uint64_t(n) * t.row_bytes / 2;
            for (int k = 0; k < K; ++k)
                tmp[static_cast<size_t>(n) * K + k] = bf16_to_f32(src[row_off + k]);
        }
        return upload_floats(tmp.data(), tmp.size());
    }
    PfDevMat upload_mat(const M5Tensor& t) {
        PfDevMat m;
        m.type = t.type;
        m.K = t.ne0;
        m.N = t.ne1;
        m.row_bytes = t.row_bytes;
        m.bytes = t.nbytes;
        if (arena_mode_) {
            // B4: keep large dense quant weights in the pinned host cache
            // (prepared once at server startup). Each layer is bulk-copied
            // into a small device staging buffer at layer start (see
            // stage_layer_dense) instead of occupying 2.7 GiB of the borrowed
            // expert-pool arena or reading PCIe from inside GPU kernels.
            const void* hp = pin_tensor_src(t.data, size_t(t.nbytes));
            const uint8_t* dp = pin_tensor_dev(t.data, size_t(t.nbytes));
            if (hp && dp) {
                m.d = dp;
                m.host_pin = static_cast<const uint8_t*>(hp);
                m.host_mapped = true;
                return m;
            }
        }
        uint8_t* d = alloc_dev<uint8_t>(static_cast<size_t>(t.nbytes));
        upload_tensor_bytes(d, t.data, size_t(t.nbytes));
        m.d = d;
        return m;
    }

    static void dbg_check(const char* tag) {
        if (!std::getenv("M5PF_SYNC")) return;
        cudaError_t e = cudaDeviceSynchronize();
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("sync fail at ") + tag + ": " +
                                     cudaGetErrorString(e));
    }

    void prof_mark(int cat) {
        if (!opts_.profile) return;
        if (prof_n_ >= int(prof_ev_.size())) return;
        M5PF_TRY(cudaEventRecord(prof_ev_[size_t(prof_n_)], 0));
        prof_cat_[size_t(prof_n_)] = cat;
        ++prof_n_;
    }

    void prof_flush() {
        if (!opts_.profile || prof_n_ <= 0) return;
        const int last = prof_n_;
        if (last < int(prof_ev_.size())) {
            M5PF_TRY(cudaEventRecord(prof_ev_[size_t(last)], 0));
            M5PF_TRY(cudaEventSynchronize(prof_ev_[size_t(last)]));
            for (int i = 1; i <= last; ++i) {
                float ms = 0.f;
                M5PF_TRY(cudaEventElapsedTime(&ms, prof_ev_[size_t(i - 1)], prof_ev_[size_t(i)]));
                const double dt = ms * 1e-3;
                switch (prof_cat_[size_t(i - 1)]) {
                    case ProfCat::kEmbed: timings_.embed_s += dt; break;
                    case ProfCat::kDense: timings_.dense_s += dt; break;
                    case ProfCat::kGdn: timings_.gdn_s += dt; break;
                    case ProfCat::kAttn: timings_.attn_s += dt; break;
                    case ProfCat::kMoeRouter: timings_.moe_router_s += dt; break;
                    case ProfCat::kMoeShexp: timings_.moe_shexp_s += dt; break;
                    case ProfCat::kMoeExperts: timings_.moe_expert_s += dt; break;
                    case ProfCat::kHead: timings_.head_s += dt; break;
                    case ProfCat::kIdx: timings_.idx_s += dt; break;
                    default: break;
                }
            }
        }
        prof_n_ = 0;
    }

    float* state_layer(int gi) { return gdp_state_ + size_t(gi) * kNG * kVD * kKD; }
    float* hist_layer(int gi) { return conv_hist_ + size_t(gi) * 3 * kConvCh; }
    size_t kv_row_bytes() const { return size_t(kKVDim) * (kv16_ ? 2 : 4); }
    size_t idx_row_bytes() const { return size_t(kIdxDim) * sizeof(float); }
    void* kv_layer(int ai) const {
        if (kv_arena_base_) return kv_arena_base_ + size_t(ai) * kv_arena_layer_stride_;
        return kv_vmm_ ? kv_vmm_->layer_ptr(ai) : nullptr;
    }
    void* idx_layer_v(int ai) const {
        if (idx_arena_base_) return idx_arena_base_ + size_t(ai) * idx_arena_layer_stride_;
        return idx_vmm_ ? idx_vmm_->layer_ptr(ai) : nullptr;
    }
    float* idx_layer(int ai) const { return reinterpret_cast<float*>(idx_layer_v(ai)); }
    size_t kv_layer_stride_bytes() const {
        if (na_ <= 0) return 0;
        if (kv_arena_base_) return kv_arena_layer_stride_;
        if (na_ > 1 && kv_vmm_) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(kv_vmm_->layer_ptr(0));
            const uintptr_t b = reinterpret_cast<uintptr_t>(kv_vmm_->layer_ptr(1));
            if (b > a) return size_t(b - a);
        }
        return size_t(max_ctx_) * kv_row_bytes();
    }
    size_t idx_layer_stride_bytes() const {
        if (na_ <= 0) return 0;
        if (idx_arena_base_) return idx_arena_layer_stride_;
        if (na_ > 1 && idx_vmm_) {
            const uintptr_t a = reinterpret_cast<uintptr_t>(idx_vmm_->layer_ptr(0));
            const uintptr_t b = reinterpret_cast<uintptr_t>(idx_vmm_->layer_ptr(1));
            if (b > a) return size_t(b - a);
        }
        return size_t(max_ctx_) * idx_row_bytes();
    }
    void ensure_k8v4_stage(size_t rows) {
        if (rows < 4096) rows = 4096;
        if (k8v4_stage_rows_ >= rows && k8v4_src_stage_ && k8v4_idx_stage_) return;
        k8v4_src_stage_ = alloc_dev<uint8_t>(size_t(na_) * rows * kvrot::kKVRow);
        k8v4_idx_stage_ = alloc_dev<uint8_t>(size_t(na_) * rows * kvrot::kIdxRow);
        k8v4_stage_rows_ = rows;
    }

    void init_prof() {
        if (!opts_.profile) return;
        prof_ev_.resize(65536);
        for (auto& e : prof_ev_) M5PF_TRY(cudaEventCreate(&e));
        prof_cat_.assign(65536, 0);
    }

    bool gpu_held_ = false;

    void init_structure(const M5Model* model, const M5PrefillOptions& opts) {
        model_ = model;
        opts_ = opts;
        pf_init_tables();
        if (!model->output.data)
            throw std::runtime_error("M5Prefill: output.weight missing data");
        pf_validate_output_head(model->output.type, model->output.row_bytes,
                                model->output.ne0, model->output.ne1);
        const auto& c = model->cfg;
        if (const char* dbg = std::getenv("M5_DEBUG")) {
            if (std::strstr(dbg, "layers")) debug_layers_ = true;
            if (std::strstr(dbg, "moe")) debug_moe_ = true;
        }
        if (opts.accurate_mode) {
            hp_dense_ = true;
            hp_mask_ = 31;
        }
        if (std::getenv("M5PF_HP_DENSE")) hp_dense_ = true;
        if (const char* hm = std::getenv("M5PF_HP_MASK")) hp_mask_ = std::atoi(hm);
        if (hp_mask_ == 0) hp_dense_ = false;
        w1_tc_attn_ = opts.tc_attn;
        w1_tc_idx_ = opts.tc_indexer;
        w1_gdn_chunk_ = opts.gdn_chunk;
        w1_gemm_v4_ = opts.gemm_v4;
        w1_async_exp_ = opts.async_experts;
        w1_cpu_exp_ = opts.cpu_experts;
        w1_gemm_v5_ = opts.gemm_v4;
        w1_hoist_ = opts.gemm_v4;
        if (std::getenv("M5PF_NO_GEMM_V5")) w1_gemm_v5_ = false;
        if (std::getenv("M5PF_NO_HOIST")) w1_hoist_ = false;
        if (std::getenv("M5PF_NO_WAVE1")) {
            w1_tc_attn_ = w1_tc_idx_ = w1_gdn_chunk_ = w1_gemm_v4_ = false;
            w1_gemm_v5_ = false;
            w1_hoist_ = false;
            w1_async_exp_ = w1_cpu_exp_ = false;
        }
        if (std::getenv("M5PF_NO_TC_ATTN")) w1_tc_attn_ = false;
        if (std::getenv("M5PF_NO_TC_IDX")) w1_tc_idx_ = false;
        if (std::getenv("M5PF_NO_GDN_CHUNK")) w1_gdn_chunk_ = false;
        if (std::getenv("M5PF_NO_GEMM_V4")) w1_gemm_v4_ = false;
        surv_debug_ = std::getenv("M5_PF_VRAM_DEBUG") != nullptr;
        if (std::getenv("M5PF_NO_ASYNC_EXPERTS")) w1_async_exp_ = false;
        if (std::getenv("M5PF_NO_CPU_EXPERTS")) w1_cpu_exp_ = false;
        w1_prefetch_ = std::getenv("M5PF_PREFETCH") != nullptr;
        if (w1_prefetch_ && opts_.expert_cache_gb <= 0.0) w1_prefetch_ = false;
        if (hp_dense_) {
            w1_tc_attn_ = w1_tc_idx_ = w1_gdn_chunk_ = w1_gemm_v4_ = false;
            w1_gemm_v5_ = false;
            w1_hoist_ = false;
            w1_async_exp_ = w1_cpu_exp_ = false;
            w1_prefetch_ = false;
        }
        cpu_avx512_ = host_avx512_available();
        g_pf_gemm_v4 = w1_gemm_v4_;
        g_pf_gemm_v5 = w1_gemm_v5_;
        g_pf_tc_attn = w1_tc_attn_;
        g_pf_tc_idx = w1_tc_idx_;
        g_pf_gdn_chunk = w1_gdn_chunk_;
        g_pf_async_exp = w1_async_exp_;
        g_pf_cpu_exp = w1_cpu_exp_;
        g_pf_cpu_avx512 = cpu_avx512_;
        max_ctx_ = opts.max_ctx;
        max_chunk_ = opts.max_chunk;
        kv16_ = opts.kv_fp16;
        if (max_ctx_ <= 0) throw std::runtime_error("M5Prefill: max_ctx must be > 0");
        if (max_chunk_ <= 0) throw std::runtime_error("M5Prefill: max_chunk must be > 0");
        chunk_limit_ = opts.chunk > 0 ? std::min(opts.chunk, max_chunk_) : max_chunk_;
        mb_ = opts.micro_batch > 0 ? std::min(opts.micro_batch, max_chunk_) : max_chunk_;
        if (mb_ <= 0) mb_ = max_chunk_;
        if (!opts.pin_experts)
            throw std::runtime_error("M5Prefill: pin_experts=false not supported");
        int dev = 0;
        M5PF_TRY(cudaGetDevice(&dev));
        cudaDeviceProp prop{};
        M5PF_TRY(cudaGetDeviceProperties(&prop, dev));
        nblocks_ = prop.multiProcessorCount;
        if (nblocks_ <= 0) nblocks_ = 32;
        if (nblocks_ > 96) nblocks_ = 96;

        layers_.assign(static_cast<size_t>(c.n_layers), PfLayer{});
        route_counts_.assign(static_cast<size_t>(c.n_layers) * kExperts, 0);
        tail_moe_slot_.assign(layers_.size(), -1);
        tail_moe_layers_ = 0;
        for (size_t il = 0; il < layers_.size(); ++il) {
            if (model->layers[il].is_moe) tail_moe_slot_[il] = tail_moe_layers_++;
        }
        tail_moe_elems_ = tail_moe_layers_ * kTopK;
        if (opts.track_tail_routes && tail_moe_elems_ > 0) {
            tail_ring_.assign(size_t(kM5TailWindow) * size_t(tail_moe_elems_), 0);
            tail_ids_buf_.assign(size_t(kM5TailWindow) * kTopK, 0);
        }
        if (!h_counts_pin_[0]) {
            for (int i = 0; i < 2; ++i) {
                void* p = nullptr;
                M5PF_TRY(cudaHostAlloc(&p, size_t(kExperts) * sizeof(int32_t),
                                       cudaHostAllocDefault));
                h_counts_pin_[i] = reinterpret_cast<int32_t*>(p);
                host_allocs_.push_back(p);
                M5PF_TRY(cudaEventCreateWithFlags(&ev_counts_[i],
                                                  cudaEventDisableTiming));
            }
            void* pt = nullptr;
            M5PF_TRY(cudaHostAlloc(&pt,
                                   size_t(kM5TailWindow) * kTopK * sizeof(int32_t),
                                   cudaHostAllocDefault));
            h_tail_ids_pin_ = reinterpret_cast<int32_t*>(pt);
            host_allocs_.push_back(pt);
        }
        tail_known_from_ = -1;
        ng_ = 0;
        na_ = 0;
        for (int il = 0; il < c.n_layers; ++il) {
            const M5Layer& ML = model->layers[size_t(il)];
            PfLayer& L = layers_[size_t(il)];
            L.is_gdn = ML.is_gdn;
            L.has_ffn = ML.has_ffn;
            L.is_moe = ML.is_moe;
            if (ML.is_gdn) L.gdp_idx = ng_++; else L.attn_idx = na_++;
            if (ML.is_moe) {
                const M5Moe& M = ML.moe;
                PfMoe& PM = L.moe;
                PM.up_type = M.up_exps.type;
                PM.down_type = M.down_exps.type;
                PM.up_rb = M.up_exps.row_bytes;
                PM.dn_rb = M.down_exps.row_bytes;
                PM.up_bytes = M.up_exps.expert_stride();
                PM.dn_bytes = M.down_exps.expert_stride();
                PM.up_N = int(M.up_exps.ne1);
                PM.dn_N = int(M.down_exps.ne1);
                PM.up_nb = int(M.up_exps.ne0 / kQK);
                PM.dn_nb = int(M.down_exps.ne0 / kQK);
                PM.up_mmap = M.up_exps.data;
                PM.dn_mmap = M.down_exps.data;
            }
        }
    }

    // Upload/allocate all GPU-resident state. Safe to call after release_gpu_impl():
    // rebuilds GPU pointers from the immutable M5Model while preserving pinned host
    // expert buffers and their metadata in layers_.
    void upload_gpu() {
        const bool dbg_time = std::getenv("M5_TIMING") != nullptr;
        const auto ht_all0 = std::chrono::steady_clock::now();
        const auto& c = model_->cfg;
        for (int il = 0; il < c.n_layers; ++il) {
            const M5Layer& ML = model_->layers[size_t(il)];
            PfLayer& L = layers_[size_t(il)];
            L.attn_norm = upload_f32_tensor(ML.attn_norm);
            L.hc_attn.read = upload_floats(ML.hc_attn.read, 3);
            L.hc_attn.write = upload_floats(ML.hc_attn.write, 3);
            L.hc_attn.mix = upload_floats(ML.hc_attn.mixf, 9);
            if (ML.has_ffn) {
                L.ffn_norm = upload_f32_tensor(ML.ffn_norm);
                L.hc_ffn.read = upload_floats(ML.hc_ffn.read, 3);
                L.hc_ffn.write = upload_floats(ML.hc_ffn.write, 3);
                L.hc_ffn.mix = upload_floats(ML.hc_ffn.mixf, 9);
            }
            if (ML.is_gdn) {
                const M5Gdn& g = ML.gdn;
                L.gdn.q = upload_mat(g.q);
                L.gdn.k = upload_mat(g.k);
                L.gdn.v = upload_mat(g.v);
                L.gdn.gate = upload_mat(g.gate);
                L.gdn.out = upload_mat(g.out);
                L.gdn.alpha_f32 = upload_bf16_as_f32(g.alpha, 24, 3072);
                L.gdn.beta_f32 = upload_bf16_as_f32(g.beta, 72, 3072);
                L.gdn.ssm_a = upload_f32_tensor(g.ssm_a);
                L.gdn.ssm_dt = upload_f32_tensor(g.ssm_dt);
                L.gdn.conv = upload_f32_tensor(g.conv);
                L.gdn.norm = upload_f32_tensor(g.norm);
                if (!hp_dense_ && w1_gemm_v4_) {
                    const int n = 128 * kH;
                    uint16_t* hi = alloc_dev<uint16_t>(size_t(n));
                    uint16_t* lo = alloc_dev<uint16_t>(size_t(n));
                    m5pf_w1::pack_alpha_beta_split_kernel<<<(n + 255) / 256, 256>>>(
                        L.gdn.alpha_f32, L.gdn.beta_f32, kH, hi, lo);
                    L.gdn.ab_hi = hi;
                    L.gdn.ab_lo = lo;
                } else {
                    L.gdn.ab_hi = nullptr;
                    L.gdn.ab_lo = nullptr;
                }
            } else {
                const M5Attn& A = ML.attn;
                L.attn.q = upload_mat(A.q);
                L.attn.k = upload_mat(A.k);
                L.attn.v = upload_mat(A.v);
                L.attn.out = upload_mat(A.out);
                L.attn.idx_q_norm_w = upload_f32_tensor(A.idx_q_norm_w);
                L.attn.idx_q_norm_b = upload_f32_tensor(A.idx_q_norm_b);
                L.attn.idx_k_norm_w = upload_f32_tensor(A.idx_k_norm_w);
                L.attn.idx_k_norm_b = upload_f32_tensor(A.idx_k_norm_b);
                L.attn.idx_q_b = upload_mat(A.idx_q_b);
                L.attn.idx_k = upload_mat(A.idx_k);
                L.attn.idx_proj = upload_mat(A.idx_proj);
                L.attn.idx_proj_f32 =
                    reinterpret_cast<const float*>(upload_f32_raw(A.idx_proj));
            }
            if (ML.is_moe) {
                L.hc_moe_read = upload_f32_tensor(ML.hc_moe_read);
                const M5Moe& M = ML.moe;
                L.moe.gate_inp = upload_mat(M.gate_inp);
                L.moe.latent_down = upload_mat(M.latent_down);
                L.moe.latent_up = upload_mat(M.latent_up);
                L.moe.up_shexp = upload_mat(M.up_shexp);
                L.moe.down_shexp = upload_mat(M.down_shexp);
                L.moe.bias_dev = upload_f32_tensor(M.bias);
                L.moe.pre_exp_norm = upload_f32_tensor(M.pre_exp_norm);
                L.moe.routed_norm = upload_f32_tensor(M.routed_norm);
                if (!hp_dense_ && w1_gemm_v4_) {
                    const size_t gn = size_t(512) * size_t(kH);
                    uint16_t* hi = alloc_dev<uint16_t>(gn);
                    uint16_t* lo = alloc_dev<uint16_t>(gn);
                    m5pf_w1::split_f32_to_f16_kernel<<<int((gn + 255) / 256), 256>>>(
                        reinterpret_cast<const float*>(L.moe.gate_inp.d), gn, hi, lo);
                    L.moe.gate_hi = hi;
                    L.moe.gate_lo = lo;
                } else {
                    L.moe.gate_hi = nullptr;
                    L.moe.gate_lo = nullptr;
                }
            } else if (ML.has_ffn) {
                L.dense.up = upload_mat(ML.dense.up);
                L.dense.down = upload_mat(ML.dense.down);
            }
        }
        output_ = upload_mat(model_->output);
        pf_validate_output_head(output_.type, output_.row_bytes, output_.K, output_.N);
        output_norm_ = upload_f32_tensor(model_->output_norm);
        hc_head_read_ = upload_f32_tensor(model_->hc_head_read);
        if (arena_mode_) {
            // Wave 6B F1: split each layer's staged dense quant matrices into
            // an "early" set (read only by prepare_layer_dense's dequant pass)
            // and a "late" set (read after the routed experts: shared-expert /
            // latent-up dequant). Two reusable regions let layer il+1's copies
            // overlap layer il's compute on the copy stream without extra VRAM
            // beyond max(late) (~16 MiB). gate_inp quant bytes are skipped when
            // the split3 f16 router (gate_hi/lo) handles the gate.
            stage_gate_inp_ = hp_dense_ || !w1_gemm_v4_;
            auto measure = [&](PfLayer& L, bool late) -> size_t {
                size_t off = 0;
                auto acc = [&](PfDevMat& M) {
                    if (M.host_mapped)
                        off += (size_t(M.bytes) + 255) & ~size_t(255);
                };
                if (!late) {
                    if (L.is_gdn) {
                        acc(L.gdn.q); acc(L.gdn.k); acc(L.gdn.v); acc(L.gdn.gate);
                        acc(L.gdn.out);
                    } else {
                        acc(L.attn.q); acc(L.attn.k); acc(L.attn.v); acc(L.attn.out);
                        acc(L.attn.idx_k); acc(L.attn.idx_q_b);
                    }
                    if (L.is_moe) acc(L.moe.latent_down);
                    else if (L.has_ffn) { acc(L.dense.up); acc(L.dense.down); }
                } else if (L.is_moe) {
                    acc(L.moe.up_shexp); acc(L.moe.down_shexp); acc(L.moe.latent_up);
                    if (stage_gate_inp_) acc(L.moe.gate_inp);
                }
                return off;
            };
            size_t max_e = 0, max_l = 0;
            for (PfLayer& L : layers_) {
                const size_t se = measure(L, false);
                const size_t sl = measure(L, true);
                if (se > max_e) max_e = se;
                if (sl > max_l) max_l = sl;
            }
            dense_early_max_ = max_e;
            dense_late_max_ = max_l;
            dense_stage_bytes_ = max_e + max_l;
            dense_stage_ = dense_stage_bytes_ ? alloc_dev<uint8_t>(dense_stage_bytes_)
                                              : nullptr;
            if (!ev_dense_early_free_) {
                M5PF_TRY(cudaEventCreateWithFlags(&ev_dense_early_free_,
                                                  cudaEventDisableTiming));
                M5PF_TRY(cudaEventCreateWithFlags(&ev_dense_early_ready_,
                                                  cudaEventDisableTiming));
                M5PF_TRY(cudaEventCreateWithFlags(&ev_dense_late_free_,
                                                  cudaEventDisableTiming));
                M5PF_TRY(cudaEventCreateWithFlags(&ev_dense_late_ready_,
                                                  cudaEventDisableTiming));
            }
            dense_pipe_ok_ = !hp_dense_ && w1_hoist_ && dense_stage_ != nullptr &&
                             std::getenv("M5PF_NO_DENSE_PIPE") == nullptr;
        }
        const auto ht_t_dense1 = std::chrono::steady_clock::now();

        // ---- Persistent state ----
        gdp_state_ = alloc_dev<float>(size_t(ng_) * kNG * kVD * kKD);
        conv_hist_ = alloc_dev<float>(size_t(ng_) * 3 * kConvCh);
        kv_written_ = false;
        if (arena_mode_) {
            kv_vmm_.reset();
            idx_vmm_.reset();
            kv_vmm_active_ = false;
            const int rows = std::max(1, arena_kv_rows_);
            const size_t kstride =
                ((size_t(rows) * kv_row_bytes() + 255) / 256) * 256;
            const size_t istride =
                ((size_t(rows) * idx_row_bytes() + 255) / 256) * 256;
            kv_arena_base_ = alloc_dev<uint8_t>(size_t(na_) * kstride);
            idx_arena_base_ = alloc_dev<uint8_t>(size_t(na_) * istride);
            kv_arena_layer_stride_ = kstride;
            idx_arena_layer_stride_ = istride;
        } else if (na_ > 0) {
            kv_arena_base_ = nullptr;
            idx_arena_base_ = nullptr;
            kv_arena_layer_stride_ = 0;
            idx_arena_layer_stride_ = 0;
            bool use_vmm = max_ctx_ > 16384;
            if (const char* ev = std::getenv("M5_KV_VMM")) {
                if (std::strcmp(ev, "0") == 0 || std::strcmp(ev, "off") == 0)
                    use_vmm = false;
                else if (std::strcmp(ev, "1") == 0 || std::strcmp(ev, "on") == 0)
                    use_vmm = true;
            }
            std::string verr;
            kv_vmm_.reset(new M5KvVmm());
            if (!kv_vmm_->init(max_ctx_, na_, kv_row_bytes(), use_vmm, 0, verr))
                throw std::runtime_error(verr);
            idx_vmm_.reset(new M5KvVmm());
            if (!idx_vmm_->init(max_ctx_, na_, idx_row_bytes(), use_vmm, 0, verr))
                throw std::runtime_error(verr);
            kv_vmm_active_ = use_vmm;
        }
        const auto ht_t_kv1 = std::chrono::steady_clock::now();

        // ---- Scratch ----
        const int chunk_alloc = arena_mode_ ? arena_chunk_ : max_chunk_;
        const size_t CH = static_cast<size_t>(chunk_alloc);
        const size_t MB = static_cast<size_t>(mb_);
        streams_ = alloc_dev<float>(CH * 3 * kH);
        latent_in_ = alloc_dev<float>(CH * kLatent);
        edown_ = alloc_dev<float>(CH * kTopK * kLatent);
        ids_ = alloc_dev<int32_t>(CH * kTopK);
        wts_ = alloc_dev<float>(CH * kTopK);
        routes_ = alloc_dev<MoeRoute>(CH * kTopK);
        counts_ = alloc_dev<int32_t>(kExperts);
        offsets_ = alloc_dev<int32_t>(kExperts + 1);
        cursor_ = alloc_dev<int32_t>(kExperts);
        expert_counter_ = alloc_dev<int32_t>(1);
        expert_sched_ = alloc_dev<int32_t>(kExperts);
        host_counts_.resize(kExperts);
        host_sched_.resize(kExperts);
        xslots_ = alloc_dev<uint16_t>(size_t(nblocks_) * kMoeCap * kLatent);
        hslots_ = alloc_dev<uint16_t>(size_t(nblocks_) * kMoeCap * kExpertHidden);
        {
            const size_t wf1 = MB * size_t(kWPerToken);
            const size_t wf2 = size_t(kHeavySlice) * size_t(3 * kLatent / 2) + 1024;
            work_ = alloc_dev<float>(std::max(wf1, wf2));
        }
        weight_f16_ = alloc_dev<uint16_t>(size_t(kDenseFFN) * kH);
        if (hp_dense_) {
            weight_f16_lo_ = alloc_dev<uint16_t>(size_t(kDenseFFN) * kH);
            const size_t hp_sz = std::max<size_t>(size_t(MB) * kDenseFFN,
                                                  size_t(kHeavySlice) * kExpertHidden);
            xhi_ = alloc_dev<uint16_t>(hp_sz);
            xlo_ = alloc_dev<uint16_t>(hp_sz);
            tmp1_ = alloc_dev<float>(hp_sz);
            tmp2_ = alloc_dev<float>(hp_sz);
            xbuf_ = alloc_dev<float>(size_t(MB) * kH);
            hidden_hp_ = alloc_dev<float>(size_t(kHeavySlice) * kExpertHidden);
        } else if (w1_gemm_v4_) {
            xhi_ = alloc_dev<uint16_t>(size_t(MB) * kH);
            xlo_ = alloc_dev<uint16_t>(size_t(MB) * kH);
            router_tmp_ = alloc_dev<float>(size_t(MB) * kExperts);
            router_tmp2_ = alloc_dev<float>(size_t(MB) * kExperts);
        }
        // Wave M5-2c: hoisted per-layer dense weight f16 buffer.
        {
            size_t max_elems = 0;
            const auto& c2 = model_->cfg;
            for (int il = 0; il < c2.n_layers; ++il) {
                const M5Layer& ML = model_->layers[size_t(il)];
                size_t e = 0;
                if (ML.is_gdn) {
                    const M5Gdn& G = ML.gdn;
                    e += size_t(G.q.ne0) * G.q.ne1 + size_t(G.k.ne0) * G.k.ne1 +
                         size_t(G.v.ne0) * G.v.ne1 + size_t(G.gate.ne0) * G.gate.ne1 +
                         size_t(G.out.ne0) * G.out.ne1;
                } else {
                    const M5Attn& A = ML.attn;
                    e += size_t(A.q.ne0) * A.q.ne1 + size_t(A.k.ne0) * A.k.ne1 +
                         size_t(A.v.ne0) * A.v.ne1 + size_t(A.out.ne0) * A.out.ne1 +
                         size_t(A.idx_k.ne0) * A.idx_k.ne1 +
                         size_t(A.idx_q_b.ne0) * A.idx_q_b.ne1;
                }
                if (ML.is_moe) e += size_t(ML.moe.latent_down.ne0) * ML.moe.latent_down.ne1;
                if (ML.has_ffn && !ML.is_moe) {
                    e += size_t(ML.dense.up.ne0) * ML.dense.up.ne1 +
                         size_t(ML.dense.down.ne0) * ML.dense.down.ne1;
                }
                if (e > max_elems) max_elems = e;
            }
            if (max_elems == 0) max_elems = 1;
            layer_w_f16_elems_ = max_elems;
            // Only allocate the hoisted buffer when chunks can exceed one
            // micro-batch (otherwise dequantization happens once anyway and
            // VRAM is better spent on the expert cache).
            if (w1_hoist_ && max_chunk_ > mb_) {
                layer_w_f16_ = alloc_dev<uint16_t>(max_elems);
            } else {
                layer_w_f16_ = nullptr;
            }
        }
        // Wave 4B Q6 light-expert VRAM staging buffer (1 GiB; only when the
        // expert path is async and no dense-hp path / explicit opt-out).
        lite_buf_ = nullptr;
        lite_buf_bytes_ = 0;
        lite_up_tbl_ = nullptr;
        lite_dn_tbl_ = nullptr;
        if (w1_async_exp_ && !hp_dense_ &&
            (arena_mode_ || opts_.expert_cache_gb <= 0.0) &&
            std::getenv("M5PF_LIGHT_STAGE") != nullptr) {
            lite_buf_bytes_ = size_t(1024) << 20;
            lite_buf_ = alloc_dev<uint8_t>(lite_buf_bytes_);
            lite_up_tbl_ = alloc_dev<const uint8_t*>(512);
            lite_dn_tbl_ = alloc_dev<const uint8_t*>(512);
            if (!lite_pin_up_[0]) {
                for (int i = 0; i < kLiteTblSlots; ++i) {
                    void* p = nullptr;
                    M5PF_TRY(cudaHostAlloc(&p, 512 * sizeof(void*),
                                           cudaHostAllocMapped));
                    lite_pin_up_[i] = reinterpret_cast<const uint8_t**>(p);
                    host_allocs_.push_back(p);
                    M5PF_TRY(cudaHostAlloc(&p, 512 * sizeof(void*),
                                           cudaHostAllocMapped));
                    lite_pin_dn_[i] = reinterpret_cast<const uint8_t**>(p);
                    host_allocs_.push_back(p);
                    M5PF_TRY(cudaEventCreateWithFlags(&lite_tbl_ev_[i],
                                                      cudaEventDisableTiming));
                }
                lite_tbl_slot_ = 0;
            }
        }
        // Wave M5-2 async expert streams/events + staging buffers.
        if (!stream_copy_)
            M5PF_TRY(cudaStreamCreateWithFlags(&stream_copy_, cudaStreamNonBlocking));
        if (!stream_exp_)
            M5PF_TRY(cudaStreamCreateWithFlags(&stream_exp_, cudaStreamNonBlocking));
        if (!stream_pre_)
            M5PF_TRY(cudaStreamCreateWithFlags(&stream_pre_, cudaStreamNonBlocking));
        if (!stream_cpu_)
            M5PF_TRY(cudaStreamCreateWithFlags(&stream_cpu_, cudaStreamNonBlocking));
        if (!stream_lite_)
            M5PF_TRY(cudaStreamCreateWithFlags(&stream_lite_, cudaStreamNonBlocking));
        if (!ev_lite_)
            M5PF_TRY(cudaEventCreateWithFlags(&ev_lite_, cudaEventDisableTiming));
        // Wave M5-2c sparse CPU offload pinned host + device scratch (only
        // when the CPU expert path is enabled, preserving baseline VRAM).
        if (w1_cpu_exp_ && cpu_avx512_ && !hp_dense_) {
            if (!h_clat_) {
                void* p = nullptr;
                M5PF_TRY(cudaHostAlloc(&p, size_t(kCpuRCap) * kLatent * sizeof(float), 0));
                h_clat_ = reinterpret_cast<float*>(p);
                host_allocs_.push_back(p);
                pf_advise_huge(p, size_t(kCpuRCap) * kLatent * sizeof(float));
                M5PF_TRY(cudaHostAlloc(&p, size_t(kCpuRCap) * sizeof(MoeRoute), 0));
                h_croutes_ = reinterpret_cast<MoeRoute*>(p);
                host_allocs_.push_back(p);
                M5PF_TRY(cudaHostAlloc(&p, size_t(kCpuUCap) * kLatent * sizeof(float), 0));
                h_cacc_ = reinterpret_cast<float*>(p);
                host_allocs_.push_back(p);
                pf_advise_huge(p, size_t(kCpuUCap) * kLatent * sizeof(float));
                M5PF_TRY(cudaHostAlloc(&p, size_t(kCpuUCap) * sizeof(int32_t), 0));
                h_crid_ = reinterpret_cast<int32_t*>(p);
                host_allocs_.push_back(p);
                M5PF_TRY(cudaHostAlloc(&p, 3 * 512 * sizeof(int32_t), 0));
                h_cparams_ = reinterpret_cast<int32_t*>(p);
                host_allocs_.push_back(p);
            }
            cdev_ = alloc_dev<uint8_t>(kCpuDevBytes);
        } else {
            cdev_ = nullptr;
        }
        if (!ev_ready_)
            M5PF_TRY(cudaEventCreateWithFlags(&ev_ready_, cudaEventDisableTiming));
        if (!ev_cpu_data_)
            M5PF_TRY(cudaEventCreateWithFlags(&ev_cpu_data_, cudaEventDisableTiming));
        if (!ev_exp_done_)
            M5PF_TRY(cudaEventCreateWithFlags(&ev_exp_done_, cudaEventDisableTiming));
        for (int b = 0; b < 2; ++b) {
            if (!ev_dma_[b])
                M5PF_TRY(cudaEventCreateWithFlags(&ev_dma_[b], cudaEventDisableTiming));
            if (!ev_slot_[b])
                M5PF_TRY(cudaEventCreateWithFlags(&ev_slot_[b], cudaEventDisableTiming));
            if (!ev_pipe_ready_[b])
                M5PF_TRY(cudaEventCreateWithFlags(&ev_pipe_ready_[b],
                                                  cudaEventDisableTiming));
            if (!ev_pipe_free_[b])
                M5PF_TRY(cudaEventCreateWithFlags(&ev_pipe_free_[b],
                                                  cudaEventDisableTiming));
        }
        if (!ev_pref_done_)
            M5PF_TRY(cudaEventCreateWithFlags(&ev_pref_done_, cudaEventDisableTiming));
        if (!ev_exp_free_)
            M5PF_TRY(cudaEventCreateWithFlags(&ev_exp_free_, cudaEventDisableTiming));
        if (std::getenv("M5PF_MOE_PROF")) {
            for (int b = 0; b < 4; ++b)
                if (!ev_moe_prof_[b]) M5PF_TRY(cudaEventCreate(&ev_moe_prof_[b]));
        }
        stage_up_[0] = stage_up_[1] = stage_dn_[0] = stage_dn_[1] = nullptr;
        if (w1_async_exp_ && !hp_dense_) {
            size_t max_up = 0, max_dn = 0;
            for (const auto& PL : layers_) {
                if (!PL.is_moe) continue;
                max_up = std::max(max_up, size_t(PL.moe.up_bytes));
                max_dn = std::max(max_dn, size_t(PL.moe.dn_bytes));
            }
            if (max_up > 0 && max_dn > 0) {
                for (int b = 0; b < 2; ++b) {
                    stage_up_[b] = alloc_dev<uint8_t>(max_up);
                    stage_dn_[b] = alloc_dev<uint8_t>(max_dn);
                }
            }
        }
        {
            const size_t want = size_t(max_ctx_) * 256ull * 4ull;
            const size_t cap = arena_mode_ ? (96ull << 20) : (160ull << 20);
            score_cap_bytes_ = std::max<size_t>(32ull << 20,
                                                std::min<size_t>(cap, want));
        }
        scores_ = alloc_dev<float>(score_cap_bytes_ / 4);
        sel_ = alloc_dev<int32_t>(MB * kIdxTopK);
        hnorm_ = alloc_dev<float>(kH);
        logits_dev_ = alloc_dev<float>(size_t(c.vocab));
        if (arena_mode_)
            hidden_rows_dev_ = alloc_dev<float>(size_t(mb_) * kH);
        else
            hidden_rows_dev_ = nullptr;
        if (!host_emb_[0]) {
            for (int b = 0; b < 2; ++b) {
                void* p = nullptr;
                M5PF_TRY(cudaMallocHost(&p, MB * kH * sizeof(float)));
                host_allocs_.push_back(p);
                host_emb_[b] = reinterpret_cast<float*>(p);
                M5PF_TRY(cudaEventCreate(&emb_ev_[b]));
            }
        }
        emb_used_[0] = false;
        emb_used_[1] = false;
        M5PF_TRY(cudaFuncSetAttribute(idx_score_tiled_kernel,
                                      cudaFuncAttributeMaxDynamicSharedMemorySize,
                                      kIdxScoreSmem));
        if (prof_ev_.empty()) init_prof();
        M5PF_TRY(cudaStreamSynchronize(0));
        if (dbg_time) {
            const auto ht_end = std::chrono::steady_clock::now();
            auto sec = [](auto a, auto b) {
                return std::chrono::duration<double>(b - a).count();
            };
            std::fprintf(stderr,
                         "[m5-prefill] upload_gpu timing dense=%.3f kv=%.3f "
                         "scratch=%.3f total=%.3f max_chunk=%d mb=%d\n",
                         sec(ht_all0, ht_t_dense1), sec(ht_t_dense1, ht_t_kv1),
                         sec(ht_t_kv1, ht_end), sec(ht_all0, ht_end), max_chunk_, mb_);
            std::fflush(stderr);
        }
    }

    void init(const M5Model* model, const M5PrefillOptions& opts) {
        init_structure(model, opts);
        upload_gpu();
        init_pinned_and_cache();
        gpu_held_ = true;
    }

    void release_gpu_impl() {
        if (!gpu_held_ && !arena_mode_) return;
        for (const auto& PL : layers_) {
            if (PL.is_moe && PL.moe.cache_count != 0)
                throw std::runtime_error(
                    "M5Prefill release_gpu requires expert_cache_gb=0 (cache_count must be 0)");
        }
        cudaError_t ce = cudaDeviceSynchronize();
        if (ce != cudaSuccess) {
            // Still release; caller sees error via exception below if free fails.
        }
        if (!arena_mode_) {
            for (void* p : dev_allocs_) {
                if (p) cudaFree(p);
            }
        }
        dev_allocs_.clear();
        for (auto e : prof_ev_) {
            if (e) cudaEventDestroy(e);
        }
        prof_ev_.clear();
        prof_cat_.clear();
        prof_n_ = 0;
        for (auto e : pf_done_) if (e) cudaEventDestroy(e);
        for (auto e : pf_free_) if (e) cudaEventDestroy(e);
        pf_done_.clear();
        pf_free_.clear();
        pf_buf_ = nullptr;
        pf_nslots_ = 0;
        pf_buf_bytes_ = 0;
        lite_buf_ = nullptr;
        lite_buf_bytes_ = 0;
        lite_up_tbl_ = nullptr;
        lite_dn_tbl_ = nullptr;

        auto clr = [](PfDevMat& m) {
            m.d = nullptr;
            m.host_pin = nullptr;
            m.host_mapped = false;
        };
        auto clrmix = [](PfMix& m) { m.read = nullptr; m.write = nullptr; m.mix = nullptr; };
        for (auto& L : layers_) {
            L.attn_norm = nullptr;
            clrmix(L.hc_attn);
            L.ffn_norm = nullptr;
            clrmix(L.hc_ffn);
            L.hc_moe_read = nullptr;
            clr(L.gdn.q); clr(L.gdn.k); clr(L.gdn.v); clr(L.gdn.gate); clr(L.gdn.out);
            L.gdn.alpha_f32 = nullptr; L.gdn.beta_f32 = nullptr;
            L.gdn.ssm_a = nullptr; L.gdn.ssm_dt = nullptr; L.gdn.conv = nullptr;
            L.gdn.norm = nullptr;
            clr(L.attn.q); clr(L.attn.k); clr(L.attn.v); clr(L.attn.out);
            clr(L.attn.idx_q_b); clr(L.attn.idx_k); clr(L.attn.idx_proj);
            L.attn.idx_proj_f32 = nullptr;
            L.attn.idx_q_norm_w = nullptr; L.attn.idx_q_norm_b = nullptr;
            L.attn.idx_k_norm_w = nullptr; L.attn.idx_k_norm_b = nullptr;
            clr(L.dense.up); clr(L.dense.down);
            L.gq16 = L.gk16 = L.gv16 = L.ggate16 = L.gout16 = nullptr;
            L.aq16 = L.ak16 = L.av16 = L.aout16 = L.aidxk16 = L.aidxqb16 = nullptr;
            L.fup16 = L.fdown16 = nullptr;
            L.latent_down16 = nullptr;
            clr(L.moe.gate_inp); clr(L.moe.latent_down); clr(L.moe.latent_up);
            clr(L.moe.up_shexp); clr(L.moe.down_shexp);
            L.moe.bias_dev = nullptr; L.moe.pre_exp_norm = nullptr; L.moe.routed_norm = nullptr;
            L.moe.up_ptrs_dev = nullptr; L.moe.dn_ptrs_dev = nullptr;
            L.moe.up_vram = nullptr; L.moe.dn_vram = nullptr;
            L.moe.gate_hi = nullptr; L.moe.gate_lo = nullptr;
            L.gdn.ab_hi = nullptr; L.gdn.ab_lo = nullptr;
        }
        stage_up_[0] = stage_up_[1] = stage_dn_[0] = stage_dn_[1] = nullptr;
        pref_buf_ = nullptr;
        pref_bytes_ = 0;
        pref_up_.clear();
        pref_dn_.clear();
        pref_wait_exp_ = false;
        pref_active_layer_ = false;
        surv_scratch_ = nullptr;
        surv_scratch_bytes_ = 0;
        k8v4_src_stage_ = nullptr;
        k8v4_idx_stage_ = nullptr;
        k8v4_stage_rows_ = 0;
        output_ = PfDevMat{};
        output_norm_ = nullptr;
        hc_head_read_ = nullptr;
        streams_ = nullptr; latent_in_ = nullptr; edown_ = nullptr;
        ids_ = nullptr; wts_ = nullptr; routes_ = nullptr;
        counts_ = nullptr; offsets_ = nullptr; cursor_ = nullptr;
        expert_counter_ = nullptr; expert_sched_ = nullptr;
        xslots_ = nullptr; hslots_ = nullptr;
        work_ = nullptr; weight_f16_ = nullptr;
        layer_w_f16_ = nullptr; layer_w_f16_elems_ = 0;
        cdev_ = nullptr;
        weight_f16_lo_ = nullptr; xhi_ = nullptr; xlo_ = nullptr;
        tmp1_ = nullptr; tmp2_ = nullptr; router_tmp_ = nullptr; router_tmp2_ = nullptr;
        xbuf_ = nullptr; hidden_hp_ = nullptr;
        scores_ = nullptr; sel_ = nullptr; hnorm_ = nullptr; logits_dev_ = nullptr;
        hidden_rows_dev_ = nullptr;
        score_cap_bytes_ = 0;
        gdp_state_ = nullptr; conv_hist_ = nullptr;
        kv_vmm_.reset();
        idx_vmm_.reset();
        kv_vmm_active_ = false;
        kv_written_ = false;
        emb_used_[0] = false;
        emb_used_[1] = false;
        kv_arena_base_ = nullptr;
        idx_arena_base_ = nullptr;
        kv_arena_layer_stride_ = 0;
        idx_arena_layer_stride_ = 0;
        dense_stage_ = nullptr;
        dense_stage_bytes_ = 0;
        dense_early_max_ = 0;
        dense_late_max_ = 0;
        dense_pipe_ok_ = false;
        if (ev_dense_early_free_) {
            cudaEventDestroy(ev_dense_early_free_);
            ev_dense_early_free_ = nullptr;
        }
        if (ev_dense_early_ready_) {
            cudaEventDestroy(ev_dense_early_ready_);
            ev_dense_early_ready_ = nullptr;
        }
        if (ev_dense_late_free_) {
            cudaEventDestroy(ev_dense_late_free_);
            ev_dense_late_free_ = nullptr;
        }
        if (ev_dense_late_ready_) {
            cudaEventDestroy(ev_dense_late_ready_);
            ev_dense_late_ready_ = nullptr;
        }
        vram_up_.clear();
        vram_dn_.clear();
        ++vram_gen_;
        cur_surv_up_.clear();
        cur_surv_dn_.clear();
        surv_tbl_hash_l_.clear();
        surv_scratch_ = nullptr;
        surv_scratch_bytes_ = 0;
        arena_mode_ = false;
        arena_base_ = nullptr;
        arena_bytes_ = 0;
        arena_cur_ = 0;
        arena_chunk_ = 0;
        arena_kv_rows_ = 0;
        gpu_held_ = false;
    }

    void reacquire_gpu_impl() {
        if (gpu_held_) return;
        for (const auto& PL : layers_) {
            if (PL.is_moe && PL.moe.cache_count != 0)
                throw std::runtime_error("M5Prefill reacquire_gpu requires expert_cache_gb=0");
        }
        upload_gpu();
        build_moe_ptrs();
        gpu_held_ = true;
    }

    void init_pinned_and_cache() {
        size_t total_expert = 0;
        for (const auto& PL : layers_) {
            if (!PL.is_moe) continue;
            total_expert += 512ull * (PL.moe.up_bytes + PL.moe.dn_bytes);
        }
        expert_total_bytes_ = total_expert;
        size_t free_b = 0, total_b = 0;
        M5PF_TRY(cudaDeviceSynchronize());
        M5PF_TRY(cudaMemGetInfo(&free_b, &total_b));
        // Lazy VMM KV has not yet mapped the full max_ctx at init; reserve its
        // still-unmapped physical bytes when sizing the VRAM expert cache so
        // the cache cannot consume memory needed by later KV growth (matches
        // the legacy full-allocation budget exactly).
        size_t effective_free = free_b;
        if (kv_vmm_active_ && kv_vmm_ && idx_vmm_) {
            const size_t linear = size_t(na_) * size_t(max_ctx_) *
                                  (kv_row_bytes() + idx_row_bytes());
            const size_t mapped = kv_vmm_->mapped_bytes() + idx_vmm_->mapped_bytes();
            const size_t unmapped = linear > mapped ? linear - mapped : 0;
            effective_free = free_b > unmapped ? free_b - unmapped : 0;
        }
        for (const auto& PL : layers_) {
            if (!PL.is_moe) continue;
            pf_advise_huge(PL.moe.up_mmap, 512ull * PL.moe.up_bytes);
            pf_advise_huge(PL.moe.dn_mmap, 512ull * PL.moe.dn_bytes);
        }
        // Prefetch ring sizing (VRAM budget taken out of the expert cache).
        pf_nslots_ = 0;
        pf_buf_ = nullptr;
        pf_buf_bytes_ = 0;
        pf_slot_bytes_ = 0;
        pf_seq_ = 0;
        if (w1_prefetch_ && max_chunk_ >= 2048) {
            size_t max_slot = 0;
            for (const auto& PL : layers_)
                if (PL.is_moe)
                    max_slot = std::max(max_slot,
                                        size_t(PL.moe.up_bytes + PL.moe.dn_bytes));
            if (max_slot > 0) {
                size_t target = 512ull << 20;
                if (const char* e = std::getenv("M5PF_PF_RING_MB")) {
                    const int mb = std::atoi(e);
                    if (mb > 0) target = size_t(mb) << 20;
                }
                pf_slot_bytes_ = (max_slot + 255) & ~size_t(255);
                int ns = int(target / pf_slot_bytes_);
                if (ns < 1) ns = 1;
                if (ns > 4096) ns = 4096;
                pf_nslots_ = ns;
                pf_buf_bytes_ = size_t(pf_nslots_) * pf_slot_bytes_;
                if (const char* e = std::getenv("M5PF_PF_BLOCKS")) {
                    const int b = std::atoi(e);
                    if (b > 0) pf_blocks_ = b;
                }
            }
        }
        const size_t reserve = 256ull << 20;
        if (pf_nslots_ > 0 && effective_free <= reserve + pf_buf_bytes_) {
            pf_nslots_ = 0;
            pf_buf_bytes_ = 0;
            pf_slot_bytes_ = 0;
        }
        size_t cache_cap = 0;
        if (opts_.expert_cache_gb > 0.0 &&
            effective_free > reserve + pf_buf_bytes_) {
            const double want = opts_.expert_cache_gb * 1e9;
            const double allow = double(effective_free - reserve - pf_buf_bytes_);
            cache_cap = static_cast<size_t>(std::min(want, allow));
        }
        if (cache_cap > total_expert) cache_cap = total_expert;
        for (auto& PL : layers_) {
            if (!PL.is_moe) continue;
            const size_t slot = static_cast<size_t>(PL.moe.up_bytes + PL.moe.dn_bytes);
            const size_t layer_total = 512ull * slot;
            size_t share = total_expert ? size_t(double(cache_cap) * double(layer_total) /
                                                  double(total_expert))
                                        : 0;
            int k = int(std::min<size_t>(512, share / slot));
            PL.moe.cache_count = k;
        }
        size_t used = 0;
        for (const auto& PL : layers_) {
            if (PL.is_moe)
                used += static_cast<size_t>(PL.moe.cache_count) *
                        size_t(PL.moe.up_bytes + PL.moe.dn_bytes);
        }
        bool progress = true;
        while (progress) {
            progress = false;
            for (auto& PL : layers_) {
                if (!PL.is_moe) continue;
                if (PL.moe.cache_count >= 512) continue;
                const size_t slot = static_cast<size_t>(PL.moe.up_bytes + PL.moe.dn_bytes);
                if (used + slot <= cache_cap) {
                    ++PL.moe.cache_count;
                    used += slot;
                    progress = true;
                }
            }
        }
        // Allocate VRAM cache buffers.
        vram_cache_bytes_ = 0;
        for (auto& PL : layers_) {
            if (!PL.is_moe) continue;
            PfMoe& M = PL.moe;
            if (M.cache_count > 0) {
                const size_t up_sz = size_t(M.cache_count) * size_t(M.up_bytes);
                const size_t dn_sz = size_t(M.cache_count) * size_t(M.dn_bytes);
                M5PF_TRY(cudaMalloc(&M.up_vram, up_sz));
                dev_allocs_.push_back(M.up_vram);
                M5PF_TRY(cudaMalloc(&M.dn_vram, dn_sz));
                dev_allocs_.push_back(M.dn_vram);
                vram_cache_bytes_ += up_sz + dn_sz;
            }
        }
        // Allocate prefetch ring buffer + per-slot events.
        for (auto e : pf_done_) if (e) cudaEventDestroy(e);
        for (auto e : pf_free_) if (e) cudaEventDestroy(e);
        pf_done_.clear();
        pf_free_.clear();
        if (pf_nslots_ > 0) {
            M5PF_TRY(cudaMalloc(&pf_buf_, pf_buf_bytes_));
            dev_allocs_.push_back(pf_buf_);
            pf_done_.resize(size_t(pf_nslots_));
            pf_free_.resize(size_t(pf_nslots_));
            for (int i = 0; i < pf_nslots_; ++i) {
                M5PF_TRY(cudaEventCreateWithFlags(&pf_done_[size_t(i)], cudaEventDisableTiming));
                M5PF_TRY(cudaEventCreateWithFlags(&pf_free_[size_t(i)], cudaEventDisableTiming));
            }
            if (!stream_pre_)
                M5PF_TRY(cudaStreamCreateWithFlags(&stream_pre_, cudaStreamNonBlocking));
        }
        // Repack cached prefixes into VRAM via small pinned ring.
        {
            size_t max_slot = 0;
            for (const auto& PL : layers_) {
                if (PL.is_moe)
                    max_slot = std::max(max_slot,
                                        size_t(PL.moe.up_bytes + PL.moe.dn_bytes));
            }
            if (max_slot > 0 && vram_cache_bytes_ > 0) {
                const int NRING = 4;
                uint8_t* ring[NRING];
                cudaEvent_t ring_ev[NRING];
                for (int i = 0; i < NRING; ++i) {
                    M5PF_TRY(cudaHostAlloc(&ring[i], max_slot, 0));
                    M5PF_TRY(cudaEventCreate(&ring_ev[i]));
                }
                bool ring_used[NRING] = {false, false, false, false};
                int ring_next = 0;
                for (auto& PL : layers_) {
                    if (!PL.is_moe) continue;
                    PfMoe& M = PL.moe;
                    for (int e = 0; e < M.cache_count; ++e) {
                        const int st = ring_next % NRING;
                        ++ring_next;
                        if (ring_used[st]) {
                            M5PF_TRY(cudaEventSynchronize(ring_ev[st]));
                            ring_used[st] = false;
                        }
                        uint8_t* rup = ring[st];
                        uint8_t* rdn = rup + size_t(M.up_bytes);
                        repack_expert_tensor(M.up_type,
                                             M.up_mmap + size_t(e) * M.up_bytes, rup,
                                             M.up_N, M.up_nb);
                        M5PF_TRY(cudaMemcpyAsync(M.up_vram + size_t(e) * M.up_bytes, rup,
                                                 size_t(M.up_bytes), cudaMemcpyHostToDevice,
                                                 0));
                        repack_expert_tensor(M.down_type,
                                             M.dn_mmap + size_t(e) * M.dn_bytes, rdn,
                                             M.dn_N, M.dn_nb);
                        M5PF_TRY(cudaMemcpyAsync(M.dn_vram + size_t(e) * M.dn_bytes, rdn,
                                                 size_t(M.dn_bytes), cudaMemcpyHostToDevice,
                                                 0));
                        M5PF_TRY(cudaEventRecord(ring_ev[st], 0));
                        ring_used[st] = true;
                    }
                }
                M5PF_TRY(cudaDeviceSynchronize());
                for (int i = 0; i < NRING; ++i) {
                    M5PF_TRY(cudaEventDestroy(ring_ev[i]));
                    M5PF_TRY(cudaFreeHost(ring[i]));
                }
            }
        }
        // Allocate pinned host buffers for non-cached suffix experts and repack.
        struct RepackTask {
            uint32_t type;
            const uint8_t* src;
            uint8_t* dst;
            int N, nb;
        };
        std::vector<RepackTask> tasks;
        pinned_bytes_ = 0;
        for (auto& PL : layers_) {
            if (!PL.is_moe) continue;
            PfMoe& M = PL.moe;
            const int n_host = 512 - M.cache_count;
            if (n_host > 0) {
                const size_t up_sz = size_t(n_host) * size_t(M.up_bytes);
                const size_t dn_sz = size_t(n_host) * size_t(M.dn_bytes);
                void *hu = nullptr, *hd = nullptr, *du = nullptr, *dd = nullptr;
                M5PF_TRY(cudaHostAlloc(&hu, up_sz, cudaHostAllocMapped));
                host_allocs_.push_back(hu);
                M5PF_TRY(cudaHostAlloc(&hd, dn_sz, cudaHostAllocMapped));
                host_allocs_.push_back(hd);
                M5PF_TRY(cudaHostGetDevicePointer(&du, hu, 0));
                M5PF_TRY(cudaHostGetDevicePointer(&dd, hd, 0));
                pf_advise_huge(hu, up_sz);
                pf_advise_huge(hd, dn_sz);
                M.up_host_dev = reinterpret_cast<const uint8_t*>(du);
                M.dn_host_dev = reinterpret_cast<const uint8_t*>(dd);
                M.up_host_pinned = reinterpret_cast<const uint8_t*>(hu);
                M.dn_host_pinned = reinterpret_cast<const uint8_t*>(hd);
                for (int e = M.cache_count; e < 512; ++e) {
                    const size_t di = size_t(e - M.cache_count);
                    tasks.push_back({M.up_type, M.up_mmap + size_t(e) * M.up_bytes,
                                     reinterpret_cast<uint8_t*>(hu) + di * M.up_bytes,
                                     M.up_N, M.up_nb});
                    tasks.push_back({M.down_type, M.dn_mmap + size_t(e) * M.dn_bytes,
                                     reinterpret_cast<uint8_t*>(hd) + di * M.dn_bytes,
                                     M.dn_N, M.dn_nb});
                }
                pinned_bytes_ += up_sz + dn_sz;
            } else {
                M.up_host_dev = nullptr;
                M.dn_host_dev = nullptr;
                M.up_host_pinned = nullptr;
                M.dn_host_pinned = nullptr;
            }
        }
        {
            const int nthreads = 12;
            std::atomic<int> next{0};
            auto worker = [&]() {
                for (;;) {
                    const int i = next.fetch_add(1);
                    if (i >= int(tasks.size())) break;
                    const RepackTask& t = tasks[size_t(i)];
                    repack_expert_tensor(t.type, t.src, t.dst, t.N, t.nb);
                }
            };
            std::vector<std::thread> ths;
            for (int i = 0; i < nthreads; ++i) ths.emplace_back(worker);
            for (auto& th : ths) th.join();
        }
        build_moe_ptrs();
    }

    void build_moe_ptrs() {
        for (auto& PL : layers_) {
            if (!PL.is_moe) continue;
            PfMoe& M = PL.moe;
            std::vector<const uint8_t*> up_tbl(512), dn_tbl(512);
            for (int e = 0; e < 512; ++e) {
                if (e < M.cache_count) {
                    up_tbl[size_t(e)] = M.up_vram + size_t(e) * M.up_bytes;
                    dn_tbl[size_t(e)] = M.dn_vram + size_t(e) * M.dn_bytes;
                } else {
                    up_tbl[size_t(e)] = M.up_host_dev + size_t(e - M.cache_count) * M.up_bytes;
                    dn_tbl[size_t(e)] = M.dn_host_dev + size_t(e - M.cache_count) * M.dn_bytes;
                }
            }
            const uint8_t** dup = alloc_dev<const uint8_t*>(512);
            const uint8_t** ddn = alloc_dev<const uint8_t*>(512);
            M5PF_TRY(cudaMemcpy(dup, up_tbl.data(), 512 * sizeof(const uint8_t*),
                                cudaMemcpyHostToDevice));
            M5PF_TRY(cudaMemcpy(ddn, dn_tbl.data(), 512 * sizeof(const uint8_t*),
                                cudaMemcpyHostToDevice));
            M.up_ptrs_dev = dup;
            M.dn_ptrs_dev = ddn;
        }
        // Base host tables just built: mark the survivor generation current.
        vram_built_gen_.assign(layers_.size(), vram_gen_);
        surv_tbl_hash_l_.assign(layers_.size(), 0);
    }

    // ---------------- compute helpers ----------------
    // Wave M5-2c: dequantize a layer's dense weights once per chunk into
    // layer_w_f16_ so all micro-batches reuse the same f16 weights.
    // B4 arena mode: bulk-copy one layer's mapped-host dense quant matrices
    // into the device staging buffer (stream 0, ordered before its dequant).
    // Wave 6B F1: copy one layer's early (part=0) or late (part=1) host-mapped
    // dense quant matrices into the reusable device staging regions on
    // `stream` and point M.d at the staged copies.
    void stage_layer_dense_part(int il, bool late, cudaStream_t stream) {
        if (!arena_mode_ || !dense_stage_) return;
        size_t off = late ? dense_early_max_ : 0;
        auto st = [&](PfDevMat& M) {
            if (!M.host_mapped) return;
            const size_t sz = size_t(M.bytes);
            M5PF_TRY(cudaMemcpyAsync(dense_stage_ + off, M.host_pin, sz,
                                     cudaMemcpyHostToDevice, stream));
            M.d = dense_stage_ + off;
            off += (sz + 255) & ~size_t(255);
        };
        PfLayer& L = layers_[size_t(il)];
        if (!late) {
            if (L.is_gdn) {
                st(L.gdn.q); st(L.gdn.k); st(L.gdn.v); st(L.gdn.gate); st(L.gdn.out);
            } else {
                st(L.attn.q); st(L.attn.k); st(L.attn.v); st(L.attn.out);
                st(L.attn.idx_k); st(L.attn.idx_q_b);
            }
            if (L.is_moe) st(L.moe.latent_down);
            else if (L.has_ffn) { st(L.dense.up); st(L.dense.down); }
        } else if (L.is_moe) {
            st(L.moe.up_shexp); st(L.moe.down_shexp); st(L.moe.latent_up);
            if (stage_gate_inp_) st(L.moe.gate_inp);
        }
    }
    void stage_layer_dense(int il) {
        // Synchronous (caller-stream) staging of both parts; used when the
        // dense pipeline is inactive (single micro-batch chunks / hp mode).
        stage_layer_dense_part(il, false, 0);
        stage_layer_dense_part(il, true, 0);
    }

    void prepare_layer_dense(int il, bool need_idx, bool use_hoist) {
        PfLayer& L = layers_[size_t(il)];
        if (hp_dense_ || !w1_hoist_ || !layer_w_f16_ || !use_hoist) {
            L.gq16 = L.gk16 = L.gv16 = L.ggate16 = L.gout16 = nullptr;
            L.aq16 = L.ak16 = L.av16 = L.aout16 = L.aidxk16 = L.aidxqb16 = nullptr;
            L.fup16 = L.fdown16 = nullptr;
            L.latent_down16 = nullptr;
            return;
        }
        uint16_t* p = layer_w_f16_;
        auto dq = [&](const PfDevMat& M, uint16_t*& dst) {
            dst = p;
            dequant_mat_to_f16(M.type, M.d, M.K, M.N, M.row_bytes, p);
            p += size_t(M.K) * size_t(M.N);
        };
        if (L.is_gdn) {
            const PfGdn& G = L.gdn;
            dq(G.q, L.gq16);
            dq(G.k, L.gk16);
            dq(G.v, L.gv16);
            dq(G.gate, L.ggate16);
            dq(G.out, L.gout16);
        } else {
            const PfAttn& A = L.attn;
            dq(A.q, L.aq16);
            dq(A.k, L.ak16);
            dq(A.v, L.av16);
            dq(A.out, L.aout16);
            dq(A.idx_k, L.aidxk16);
            if (need_idx) dq(A.idx_q_b, L.aidxqb16);
            else L.aidxqb16 = nullptr;
        }
        if (L.is_moe) dq(L.moe.latent_down, L.latent_down16);
        if (L.has_ffn && !L.is_moe) {
            dq(L.dense.up, L.fup16);
            dq(L.dense.down, L.fdown16);
        }
    }
    void gemm_hoisted(const PfDevMat& W, const uint16_t* wh, const uint16_t* x_f16, int M,
                      void* y, int epi, const float* add_src = nullptr) {
        if (wh && !hp_dense_ && w1_hoist_) {
            f16_gemm(wh, int(W.N), x_f16, M, int(W.K), y, epi, add_src);
        } else {
            dense_linear(W, x_f16, M, y, epi, add_src);
        }
    }
    void wide_write(float* streams, const PfMix& mix, const float* update, int M) {
        const int n = M * kH;
        wide_write_batch_kernel<<<(n + 255) / 256, 256>>>(streams, mix.mix, mix.write, update,
                                                          M, kH);
    }
    void dense_linear_to(const PfDevMat& W, const uint16_t* x_f16, int M, void* y,
                         int epi, const float* add_src = nullptr,
                         uint16_t* weight_dst = nullptr) {
        const int O = int(W.N);
        const int K = int(W.K);
        uint16_t* wd = weight_dst ? weight_dst : weight_f16_;
        dequant_mat_to_f16(W.type, W.d, W.K, W.N, W.row_bytes, wd);
        f16_gemm(wd, O, x_f16, M, K, y, epi, add_src);
    }
    void dense_linear(const PfDevMat& W, const uint16_t* x_f16, int M, void* y,
                      int epi, const float* add_src = nullptr) {
        dense_linear_to(W, x_f16, M, y, epi, add_src, nullptr);
    }
    // Split hi+lo f16 high-precision linear (diagnostic): 3-term product with
    // f32 accumulation. Epilogues: 0 f32, 3 clamp_relu2->f32, 4 f32+add_src.
    void dense_linear_hp(const PfDevMat& W, const float* x_f32, int M, void* y,
                         int epi, const float* add_src = nullptr) {
        const int O = int(W.N);
        const int K = int(W.K);
        dequant_mat_split_to_f16(W.type, W.d, W.K, W.N, W.row_bytes, weight_f16_,
                                 weight_f16_lo_);
        const size_t nx = size_t(M) * size_t(K);
        convert_split_kernel<<<int((nx + 255) / 256), 256, 0, 0>>>(x_f32, xhi_, xlo_, nx);
        if (epi == 0 || epi == 4) {
            if (epi == 4)
                f16_gemm(weight_f16_lo_, O, xhi_, M, K, tmp2_, 4, add_src);
            else
                f16_gemm(weight_f16_lo_, O, xhi_, M, K, tmp2_, 0);
            f16_gemm(weight_f16_, O, xlo_, M, K, tmp1_, 4, tmp2_);
            f16_gemm_kahan(weight_f16_, O, xhi_, M, K, reinterpret_cast<float*>(y),
                           tmp1_);
        } else if (epi == 3) {
            f16_gemm(weight_f16_lo_, O, xhi_, M, K, tmp2_, 0);
            f16_gemm(weight_f16_, O, xlo_, M, K, tmp1_, 4, tmp2_);
            f16_gemm_kahan(weight_f16_, O, xhi_, M, K, tmp2_, tmp1_);
            const size_t n = size_t(M) * size_t(O);
            clamp_copy_f32_kernel<<<int((n + 255) / 256), 256, 0, 0>>>(
                tmp2_, reinterpret_cast<float*>(y), n);
        } else {
            throw std::runtime_error("dense_linear_hp: unsupported epi");
        }
    }

    // Generic 3-term split f16 GEMM with f32 inputs and pre-dequantized split
    // weights (same math as dense_linear_hp). epi 0 f32, 3 clamp_relu2->f32.
    void f16_gemm_split3_raw(const uint16_t* w_hi, const uint16_t* w_lo,
                             const float* x_f32, int M, int K, int O, void* y, int epi,
                             const float* add_src = nullptr) {
        const size_t nx = size_t(M) * size_t(K);
        convert_split_kernel<<<int((nx + 255) / 256), 256, 0, 0>>>(x_f32, xhi_, xlo_, nx);
        if (epi == 0 || epi == 4) {
            if (epi == 4)
                f16_gemm(w_lo, O, xhi_, M, K, tmp2_, 4, add_src);
            else
                f16_gemm(w_lo, O, xhi_, M, K, tmp2_, 0);
            f16_gemm(w_hi, O, xlo_, M, K, tmp1_, 4, tmp2_);
            f16_gemm_kahan(w_hi, O, xhi_, M, K, reinterpret_cast<float*>(y), tmp1_);
        } else if (epi == 3) {
            f16_gemm(w_lo, O, xhi_, M, K, tmp2_, 0);
            f16_gemm(w_hi, O, xlo_, M, K, tmp1_, 4, tmp2_);
            f16_gemm_kahan(w_hi, O, xhi_, M, K, tmp2_, tmp1_);
            const size_t n = size_t(M) * size_t(O);
            clamp_copy_f32_kernel<<<int((n + 255) / 256), 256, 0, 0>>>(
                tmp2_, reinterpret_cast<float*>(y), n);
        } else {
            throw std::runtime_error("f16_gemm_split3_raw: unsupported epi");
        }
    }

    void gdn_chunk_mb(int il, int m, int tok_off, float* streams_mb) {
        PfLayer& L = layers_[size_t(il)];
        const PfGdn& G = L.gdn;
        const int mb = mb_;
        float* xa = work_;
        uint16_t* xf = reinterpret_cast<uint16_t*>(work_ + size_t(mb) * kH);
        float* big = work_ + size_t(mb) * kWOffBig;
        float* wq = big;
        float* wk = wq + size_t(mb) * kQDim;
        float* wv = wk + size_t(mb) * kKDim;
        float* wgate = wv + size_t(mb) * kVDim;
        float* alpha = big + size_t(mb) * (kQDim + kKDim + kVDim + kGDim);
        float* beta = alpha + size_t(mb) * kNG;
        const bool hp_gdn = hp_dense_ && (hp_mask_ & 1);
        if (!hp_gdn) convert_f32_to_f16(xa, xf, size_t(m) * kH);
        prof_mark(ProfCat::kDense);
        if (hp_gdn) {
            dense_linear_hp(G.q, xa, m, wq, 0);
            dense_linear_hp(G.k, xa, m, wk, 0);
            dense_linear_hp(G.v, xa, m, wv, 0);
            dense_linear_hp(G.gate, xa, m, wgate, 0);
        } else {
            gemm_hoisted(G.q, L.gq16, xf, m, wq, 0);
            gemm_hoisted(G.k, L.gk16, xf, m, wk, 0);
            gemm_hoisted(G.v, L.gv16, xf, m, wv, 0);
            gemm_hoisted(G.gate, L.ggate16, xf, m, wgate, 0);
        }
        if (hp_gdn) {
            f32_gemv_ref(G.alpha_f32, kH, kNG, xa, alpha, m);
            f32_gemv_ref(G.beta_f32, kH, kNG * kR, xa, beta, m);
        } else if (g_pf_gemm_v4 && G.ab_hi) {
            const size_t nx = size_t(m) * kH;
            convert_split_kernel<<<int((nx + 255) / 256), 256>>>(xa, xhi_, xlo_, nx);
            m5pf_w1::split3_gemm_epi<1>(G.ab_hi, G.ab_lo, xhi_, xlo_, m, 128, kH,
                                        alpha, beta, 0);
        } else {
            fp32_gemm(xa, G.alpha_f32, alpha, m, kNG, kH);
            fp32_gemm(xa, G.beta_f32, beta, m, kNG * kR, kH);
        }
        prof_mark(ProfCat::kGdn);
        if (hp_gdn) {
            gdn_fused_kernel<<<kNG * 2, 512, 0, 0>>>(
                m, wq, wk, wv, wgate, G.conv, hist_layer(L.gdp_idx), alpha, beta,
                G.ssm_a, G.ssm_dt, state_layer(L.gdp_idx),
                edown_ + size_t(tok_off) * kGDim);
            dim3 ngrid((m + 7) / 8, kNG);
            gdn_norm_f32_kernel<<<ngrid, 256, 0, 0>>>(
                edown_ + size_t(tok_off) * kGDim, G.norm, m, xbuf_,
                model_->cfg.rms_eps);
        } else if (g_pf_gdn_chunk) {
            m5pf_w1::gdn_chunk_launch(m, wq, wk, wv, wgate, G.conv, hist_layer(L.gdp_idx),
                                      alpha, beta, G.ssm_a, G.ssm_dt,
                                      state_layer(L.gdp_idx),
                                      edown_ + size_t(tok_off) * kGDim, 0);
            dim3 ngrid((m + 7) / 8, kNG);
            gdn_norm_kernel<<<ngrid, 256>>>(edown_ + size_t(tok_off) * kGDim, G.norm, m, xf,
                                            model_->cfg.rms_eps);
        } else {
            gdn_fused_launch(m, wq, wk, wv, wgate, G.conv, hist_layer(L.gdp_idx), alpha,
                             beta, G.ssm_a, G.ssm_dt, G.norm, state_layer(L.gdp_idx),
                             edown_ + size_t(tok_off) * kGDim, xf, model_->cfg.rms_eps);
        }
        prof_mark(ProfCat::kDense);
        if (hp_gdn)
            dense_linear_hp(G.out, xbuf_, m, xa, 0);
        else
            gemm_hoisted(G.out, L.gout16, xf, m, xa, 0);
        wide_write(streams_mb, L.hc_attn, xa, m);
        dbg_check("gdn_chunk");
    }

    void attention_chunk_mb(int il, int m, int base_pos_mb, float* streams_mb) {
        PfLayer& L = layers_[size_t(il)];
        const PfAttn& A = L.attn;
        const int mb = mb_;
        const float neps = model_->cfg.norm_eps;
        float* xa = work_;
        uint16_t* xf = reinterpret_cast<uint16_t*>(work_ + size_t(mb) * kH);
        float* big = work_ + size_t(mb) * kWOffBig;
        float* aq = big;
        float* ak = aq + size_t(mb) * 4096;
        float* av = ak + size_t(mb) * 256;
        float* aidx_raw = av + size_t(mb) * 256;
        float* aiq = aidx_raw + size_t(mb) * 128;
        float* aiw = aiq + size_t(mb) * 512;
        float* aout = aiw + size_t(mb) * 4;
        const bool hp_attn = hp_dense_ && (hp_mask_ & 2);
        if (!hp_attn) convert_f32_to_f16(xa, xf, size_t(m) * kH);
        prof_mark(ProfCat::kDense);
        if (hp_attn) {
            dense_linear_hp(A.q, xa, m, aq, 0);
            dense_linear_hp(A.k, xa, m, ak, 0);
            dense_linear_hp(A.v, xa, m, av, 0);
            dense_linear_hp(A.idx_k, xa, m, aidx_raw, 0);
        } else {
            gemm_hoisted(A.q, L.aq16, xf, m, aq, 0);
            gemm_hoisted(A.k, L.ak16, xf, m, ak, 0);
            gemm_hoisted(A.v, L.av16, xf, m, av, 0);
            gemm_hoisted(A.idx_k, L.aidxk16, xf, m, aidx_raw, 0);
        }
        void* kv_l = kv_layer(L.attn_idx);
        if (kv16_) {
            kv_append_batch_kernel<true><<<m, 256>>>(reinterpret_cast<uint16_t*>(kv_l),
                                                     base_pos_mb, m, ak, av);
        } else {
            kv_append_batch_kernel<false><<<m, 256>>>(reinterpret_cast<float*>(kv_l),
                                                      base_pos_mb, m, ak, av);
        }
        idx_k_ln_kernel<<<m, 128>>>(aidx_raw, A.idx_k_norm_w, A.idx_k_norm_b, m,
                                    base_pos_mb, neps, idx_layer(L.attn_idx));
        prof_mark(ProfCat::kAttn);
        const bool need_idx = (base_pos_mb + m > kIdxTopK);
        if (need_idx) {
            prof_mark(ProfCat::kDense);
            if (hp_attn) {
                layernorm_batch_kernel<<<m, 256>>>(xa, A.idx_q_norm_w, A.idx_q_norm_b, m,
                                                   kH, neps, xbuf_);
                dense_linear_hp(A.idx_q_b, xbuf_, m, aiq, 0);
            } else {
                layernorm_to_f16_batch_kernel<<<m, 256>>>(xa, A.idx_q_norm_w, A.idx_q_norm_b,
                                                          m, kH, neps, xf);
                gemm_hoisted(A.idx_q_b, L.aidxqb16, xf, m, aiq, 0);
            }
            if (hp_attn)
                f32_gemv_ref(A.idx_proj_f32, kH, 4, xa, aiw, m);
            else
                fp32_gemm(xa, A.idx_proj_f32, aiw, m, 4, kH);
            const float wscale = 1.0f / std::sqrt(float(kIdxDim * kIdxHeads));
            const int n4 = m * 4;
            scale_kernel<<<(n4 + 255) / 256, 256>>>(aiw, size_t(n4), wscale);
            const int stride = base_pos_mb + m;
            const int max_rows = int((score_cap_bytes_ / 4) / size_t(stride));
            if (max_rows < 1)
                throw std::runtime_error("attention_chunk: score buffer too small for ctx");
            int qg = std::min(m, max_rows);
            if (qg >= 16) qg = (qg / 16) * 16;
            if (qg < 1) qg = 1;
            for (int q0 = 0; q0 < m; q0 += qg) {
                const int qcount = std::min(qg, m - q0);
                const bool tile_idx = (base_pos_mb + q0 + qcount > kIdxTopK);
                if (tile_idx) {
                    prof_mark(ProfCat::kIdx);
                    const int nkey = std::min(base_pos_mb + q0 + qcount, max_ctx_);
                    dim3 grid((qcount + kIdxScoreQT - 1) / kIdxScoreQT,
                              (nkey + kIdxScoreBK - 1) / kIdxScoreBK);
                    if (hp_attn) {
                        idx_score_ref_kernel<<<qcount, 256>>>(
                            aiq, aiw, idx_layer(L.attn_idx), q0, qcount, m, base_pos_mb,
                            stride, scores_);
                    } else if (g_pf_tc_idx) {
                        m5pf_w1::idx_score_tc_launch(aiq, aiw, idx_layer(L.attn_idx), q0,
                                                     qcount, m, base_pos_mb, max_ctx_, nkey,
                                                     stride, scores_, 0);
                    } else {
                        idx_score_tiled_kernel<<<grid, 256, kIdxScoreSmem>>>(
                            aiq, aiw, idx_layer(L.attn_idx), q0, qcount, m, base_pos_mb,
                            max_ctx_, nkey, stride, scores_);
                    }
                    const int first_abs = std::max(0, kIdxTopK - base_pos_mb);
                    const int t_start = std::max(q0, first_abs);
                    if (t_start < q0 + qcount) {
                        const int nq = q0 + qcount - t_start;
                        const int nctx0 = base_pos_mb + t_start + 1;
                        const float* sp = scores_ + size_t(t_start - q0) * size_t(stride);
                        int32_t* selp = sel_ + size_t(t_start) * kIdxTopK;
                        idx_select_dispatch(sp, stride, nctx0, nq, selp,
                                            kIdxTopK, 0);
                    }
                    prof_mark(ProfCat::kAttn);
                    if (g_pf_tc_attn) {
                        if (kv16_)
                            m5pf_w1::attn_tc_launch<true>(aq, aout, kv_l, q0, qcount,
                                                          base_pos_mb, sel_, kIdxTopK, 0);
                        else
                            m5pf_w1::attn_tc_launch<false>(aq, aout, kv_l, q0, qcount,
                                                           base_pos_mb, sel_, kIdxTopK, 0);
                    } else if (kv16_)
                        attn_query_kernel<true><<<qcount, 128>>>(
                            aq, aout, reinterpret_cast<const uint16_t*>(kv_l), q0, qcount,
                            base_pos_mb, sel_, kIdxTopK);
                    else
                        attn_query_kernel<false><<<qcount, 128>>>(
                            aq, aout, reinterpret_cast<const float*>(kv_l), q0, qcount,
                            base_pos_mb, sel_, kIdxTopK);
                } else {
                    prof_mark(ProfCat::kAttn);
                    if (g_pf_tc_attn) {
                        if (kv16_)
                            m5pf_w1::attn_tc_launch<true>(aq, aout, kv_l, q0, qcount,
                                                          base_pos_mb, nullptr, kIdxTopK, 0);
                        else
                            m5pf_w1::attn_tc_launch<false>(aq, aout, kv_l, q0, qcount,
                                                           base_pos_mb, nullptr, kIdxTopK, 0);
                    } else if (kv16_)
                        attn_query_kernel<true><<<qcount, 128>>>(
                            aq, aout, reinterpret_cast<const uint16_t*>(kv_l), q0, qcount,
                            base_pos_mb, nullptr, kIdxTopK);
                    else
                        attn_query_kernel<false><<<qcount, 128>>>(
                            aq, aout, reinterpret_cast<const float*>(kv_l), q0, qcount,
                            base_pos_mb, nullptr, kIdxTopK);
                }
            }
        } else {
            if (g_pf_tc_attn) {
                if (kv16_)
                    m5pf_w1::attn_tc_launch<true>(aq, aout, kv_l, 0, m, base_pos_mb, nullptr,
                                                  kIdxTopK, 0);
                else
                    m5pf_w1::attn_tc_launch<false>(aq, aout, kv_l, 0, m, base_pos_mb, nullptr,
                                                   kIdxTopK, 0);
            } else if (kv16_)
                attn_query_kernel<true><<<m, 128>>>(
                    aq, aout, reinterpret_cast<const uint16_t*>(kv_l), 0, m, base_pos_mb,
                    nullptr, kIdxTopK);
            else
                attn_query_kernel<false><<<m, 128>>>(
                    aq, aout, reinterpret_cast<const float*>(kv_l), 0, m, base_pos_mb,
                    nullptr, kIdxTopK);
        }
        prof_mark(ProfCat::kDense);
        if (hp_attn) {
            dense_linear_hp(A.out, aout, m, xa, 0);
        } else {
            convert_f32_to_f16(aout, xf, size_t(m) * 4096);
            gemm_hoisted(A.out, L.aout16, xf, m, xa, 0);
        }
        wide_write(streams_mb, L.hc_attn, xa, m);
        dbg_check("attention_chunk");
    }

    void ffn_dense_mb(int il, int m, float* streams_mb) {
        PfLayer& L = layers_[size_t(il)];
        const int mb = mb_;
        float* xa = work_;
        uint16_t* xf = reinterpret_cast<uint16_t*>(work_ + size_t(mb) * kH);
        float* big = work_ + size_t(mb) * kWOffBig;
        uint16_t* hidden = reinterpret_cast<uint16_t*>(big);
        const float eps = model_->cfg.rms_eps;
        const bool hp_ffn = hp_dense_ && (hp_mask_ & 4);
        prof_mark(ProfCat::kDense);
        if (hp_ffn) {
            wide_read_rms_f32_batch_kernel<<<m, 256>>>(streams_mb, L.hc_ffn.read,
                                                       L.ffn_norm, m, kH, eps, xbuf_);
            float* hidden32 = big;
            dense_linear_hp(L.dense.up, xbuf_, m, hidden32, 3);
            dense_linear_hp(L.dense.down, hidden32, m, xa, 0);
        } else {
            wide_read_rms_to_f16_batch_kernel<<<m, 256>>>(streams_mb, L.hc_ffn.read,
                                                          L.ffn_norm, m, kH, eps, xf);
            gemm_hoisted(L.dense.up, L.fup16, xf, m, hidden, 2);
            gemm_hoisted(L.dense.down, L.fdown16, hidden, m, xa, 0);
        }
        prof_mark(ProfCat::kDense);
        wide_write(streams_mb, L.hc_ffn, xa, m);
        dbg_check("ffn_dense");
    }

    struct CpuSelResult {
        std::vector<int> list, coff;
        int R = 0;
        double est_s = 0.0;
        size_t host_active = 0, cached_routes = 0, host_heavy = 0, host_light = 0,
               light_cached = 0;
        double heavy_routes = 0.0;
    };
    CpuSelResult pre_sel_;
    bool pre_sel_valid_ = false;
    static int pf_cpu_grp() {
        static const int v = []() {
            const char* e = std::getenv("M5PF_CPU_GRP");
            int x = e ? std::atoi(e) : 8;
            if (x < 1) x = 1;
            if (x > 64) x = 64;
            return x;
        }();
        return v;
    }
    // CPU-offload selection given a fixed in-VRAM mask (pool survivors
    // only, excluding host experts staged into the prefetch buffer).
    void cpu_select_layer(int il, const PfMoe& Mo, int M,
                          const std::vector<uint8_t>& vram_mask, CpuSelResult& out) {
        const double bytes_expert = double(Mo.up_bytes + Mo.dn_bytes);
        static const int kHeavyThresh = []() {
            const char* e = std::getenv("M5PF_HEAVY_THRESH");
            return e ? std::atoi(e) : 256;
        }();
        static const int kHeavyVramThresh = []() {
            const char* e = std::getenv("M5PF_HEAVY_VRAM_THRESH");
            const int v = e ? std::atoi(e) : 256;
            return v < 1 ? 1 : v;
        }();
        // ---- CPU offload selection: host experts with 1..8 routes. The host
        // AVX-512 kernel groups identical expert pointers up to 8 tokens
        // (weights decoded once per group); for n_e > 8 it falls back to
        // per-token weight decode, which is far slower than the GPU path.
        // Selection is budgeted against the GPU streaming time left after the
        // selected experts are removed (cpu time calibrated on the 8-core
        // Xeon W-11955M pool: ~0.075 ms + 0.017 ms * n_e at 2.6 GHz).
        out.list.clear(); out.coff.clear(); out.R = 0; out.est_s = 0.0;
        out.host_active = 0; out.cached_routes = 0; out.host_heavy = 0;
        out.host_light = 0; out.light_cached = 0; out.heavy_routes = 0.0;
        size_t& host_active_experts = out.host_active;
        size_t& cached_routes = out.cached_routes;
        size_t& host_heavy_experts = out.host_heavy;
        size_t& host_light_experts = out.host_light;
        size_t& light_cached_experts = out.light_cached;
        double& heavy_routes = out.heavy_routes;
        for (int e = 0; e < kExperts; ++e) {
            const int nc = host_counts_[size_t(e)];
            const bool cached = vram_mask[size_t(e)];
            const bool heavy = (nc > kMoeCap || nc >= kHeavyThresh) ||
                               (cached && nc >= kHeavyVramThresh);
            if (cached) {
                cached_routes += size_t(nc);
                if (nc > 0 && !heavy) ++light_cached_experts;
            } else if (nc > 0) {
                ++host_active_experts;
                if (heavy) { ++host_heavy_experts; heavy_routes += double(nc); }
                else ++host_light_experts;
            }
            if (heavy) heavy_routes += cached ? double(nc) : 0.0;
        }
        // Long chunks (server 64K-200K slices) offload tail experts to GPU
        // light kernels instead of holding all 8 AVX-512 cores hot: measured
        // at 64K +1.0 s prefill but CPU peak 89->84 C (prevents 128K/200K
        // thermal aborts under the 45 W CPU / 115 W GPU longevity profile).
        static const int cpu_long_chunk_max = []() {
            const char* e = std::getenv("M5PF_CPU_CHUNK_MAX");
            return e ? std::atoi(e) : 32768;
        }();
        const bool cpu_offload_chunk =
            g_pf_cpu_exp && cpu_avx512_ && !hp_dense_ &&
            (cpu_long_chunk_max <= 0 || M <= cpu_long_chunk_max);
        if (cpu_offload_chunk) {
            static const int cpu_max_ne = []() {
                const char* e = std::getenv("M5PF_CPU_MAXNE");
                const int v = e ? std::atoi(e) : 160;
                return v < 1 ? 1 : (v > 255 ? 255 : v);
            }();
            std::vector<int> cand;
            for (int e = 0; e < kExperts; ++e) {
                if (vram_mask[size_t(e)]) continue;
                const int nc = host_counts_[size_t(e)];
                if (nc > 0 && nc <= cpu_max_ne && nc < kHeavyThresh) cand.push_back(e);
            }
            std::sort(cand.begin(), cand.end(), [&](int a, int b) {
                if (host_counts_[size_t(a)] != host_counts_[size_t(b)])
                    return host_counts_[size_t(a)] < host_counts_[size_t(b)];
                return a < b;
            });
            const double gpu_bw = 8.8e9;  // effective host streaming BW
            const double scale = bytes_expert / 2.56e6;
            static const double cpu_scale_opt = []() {
                const char* e = std::getenv("M5PF_CPU_SCALE");
                return e ? std::atof(e) : 1.0;
            }();
            static const double cpu_safety = []() {
                const char* e = std::getenv("M5PF_CPU_SAFETY");
                return e ? std::atof(e) : 0.75;
            }();
            // Fixed GPU work not removed by CPU offload: heavy expert compute
            // (40 TF conservative), host heavy DMA, and cached light experts.
            const double heavy_compute_t = heavy_routes * 12.582912e6 / 40e12;
            const double heavy_dma_t = double(host_heavy_experts) * bytes_expert / 6.2e9;
            const double fixed_g = (heavy_compute_t > heavy_dma_t ? heavy_compute_t
                                                                  : heavy_dma_t) +
                                   double(light_cached_experts) * 0.06e-3;
            double cpu_s = 0.0;
            size_t rem_light = host_light_experts;
            const double t_gpu = bytes_expert / gpu_bw;
            for (int e : cand) {
                const int ne = host_counts_[size_t(e)];
                // Calibrated per-expert host time: host_experts_layer decodes
                // weights once per <=cpu_grp-token group, so >cpu_grp routes
                // are split into ceil(ne/cpu_grp) calls (each paying weight
                // decode + token compute).
                const double calls = double((ne + pf_cpu_grp() - 1) / pf_cpu_grp());
                const double t_cpu =
                    (calls * 0.075e-3 + double(ne) * 0.017e-3) * scale * 1.15 *
                    cpu_scale_opt;
                if (t_cpu > 16.0 * t_gpu) break;
                if (out.R + ne > kCpuRCap) break;
                if (rem_light == 0) break;
                const double rem_after = fixed_g + double(rem_light - 1) * t_gpu;
                if (cpu_s + t_cpu <= cpu_safety * rem_after) {
                    out.list.push_back(e);
                    out.coff.push_back(out.R);
                    out.R += ne;
                    cpu_s += t_cpu;
                    --rem_light;
                } else {
                    break;
                }
            }
            out.est_s = cpu_s;
            if (std::getenv("M5PF_CPU_DEBUG"))
                std::printf("CPU_SEL layer=%d ncpu=%zu R=%d host_exp=%zu host_light=%zu "
                            "rem_light=%zu heavy_rts=%.0f fixed_ms=%.2f est_ms=%.2f\n",
                            il, out.list.size(), out.R, host_active_experts,
                            host_light_experts, rem_light, heavy_routes, fixed_g * 1e3,
                            out.est_s * 1e3);
        }
    }

    // Wave 6B: pre-stage routed host experts of layer `il` into the borrowed
    // prefetch buffer on stream_copy_ during this layer's non-expert compute.
    // host_counts_ must already hold the layer's final route counts. The
    // prefetched experts are merged into cur_surv_up_/dn_ by wave1, so they
    // are served from VRAM without PCIe streaming during the expert phase.
    void moe_prefetch_layer(int il, const PfMoe& Mo, int M) {
        pref_active_layer_ = false;
        pre_sel_valid_ = false;
        if (il < 0 || il >= int(layers_.size())) return;
        if (il < int(pref_up_.size())) {
            std::fill(pref_up_[size_t(il)].begin(), pref_up_[size_t(il)].end(), nullptr);
            std::fill(pref_dn_[size_t(il)].begin(), pref_dn_[size_t(il)].end(), nullptr);
        }
        if (!pref_buf_ || pref_bytes_ == 0 || !stream_copy_) return;
        if (pref_up_.size() < layers_.size()) {
            pref_up_.resize(layers_.size());
            pref_dn_.resize(layers_.size());
        }
        if (pref_up_[size_t(il)].empty()) {
            pref_up_[size_t(il)].assign(kExperts, nullptr);
            pref_dn_[size_t(il)].assign(kExperts, nullptr);
        }
        const size_t up_b = size_t(Mo.up_bytes);
        const size_t dn_b = size_t(Mo.dn_bytes);
        const size_t stride = (up_b + dn_b + 255) & ~size_t(255);
        int cap = int(pref_bytes_ / stride);
        if (cap > kExperts) cap = kExperts;
        if (cap <= 0) return;
        // Reproduce the pool-survivor set that wave1 will rematerialize
        // (expert ascending up to the scratch capacity) so the CPU-offload
        // selection matches the un-prefetched baseline, then keep staged
        // experts out of the CPU set.
        std::vector<uint8_t> pool_mask(kExperts, 0);
        for (int e = 0; e < Mo.cache_count && e < kExperts; ++e) pool_mask[size_t(e)] = 1;
        {
            const bool have_vram_tbl =
                il < int(vram_up_.size()) && !vram_up_[size_t(il)].empty();
            if (have_vram_tbl && surv_scratch_ && surv_scratch_bytes_ > 0 && !hp_dense_) {
                const size_t up_b0 = size_t(Mo.up_bytes), dn_b0 = size_t(Mo.dn_bytes);
                const size_t stride0 = (up_b0 + dn_b0 + 255) & ~size_t(255);
                const int cap0 = int(surv_scratch_bytes_ / stride0);
                int ns0 = 0;
                for (int e = 0; e < kExperts && ns0 < cap0; ++e) {
                    if (host_counts_[size_t(e)] <= 0) continue;
                    if (e >= int(vram_up_[size_t(il)].size()) ||
                        e >= int(vram_dn_[size_t(il)].size()))
                        continue;
                    if (!vram_up_[size_t(il)][size_t(e)] ||
                        !vram_dn_[size_t(il)][size_t(e)])
                        continue;
                    pool_mask[size_t(e)] = 1;
                    ++ns0;
                }
            }
        }
        cpu_select_layer(il, Mo, M, pool_mask, pre_sel_);
        pre_sel_valid_ = true;
        std::vector<uint8_t> cpu_mask(kExperts, 0);
        for (int e : pre_sel_.list) cpu_mask[size_t(e)] = 1;
        std::vector<int> cand;
        cand.reserve(kExperts);
        for (int e = Mo.cache_count; e < kExperts; ++e) {
            if (host_counts_[size_t(e)] <= 0) continue;
            if (pool_mask[size_t(e)] || cpu_mask[size_t(e)]) continue;
            cand.push_back(e);
        }
        if (cand.empty()) return;
        std::sort(cand.begin(), cand.end(), [&](int a, int b) {
            if (host_counts_[size_t(a)] != host_counts_[size_t(b)])
                return host_counts_[size_t(a)] > host_counts_[size_t(b)];
            return a < b;
        });
        int np = std::min(cap, int(cand.size()));
        {
            static const int pref_max_env = []() {
                const char* e = std::getenv("M5PF_PREF_MAX");
                return e ? std::atoi(e) : 0;
            }();
            // Size the per-layer prefetch count to the layer's non-expert
            // compute window: at 8K the copy engine shares bandwidth with the
            // F1 dense staging + guest host streams, so capping at ~M/105
            // experts/layer avoids stalling the expert phase; at 16K+ the
            // window is large enough to pre-stage every routed host expert.
            int lim = pref_max_env;
            if (lim <= 0 && M > 0) {
                lim = M / 105;
                if (lim < 8) lim = 8;
            }
            if (lim > 0 && np > lim) np = lim;
        }
        if (np <= 0) return;
        if (pref_wait_exp_ && ev_exp_free_)
            M5PF_TRY(cudaStreamWaitEvent(stream_copy_, ev_exp_free_, 0));
        pref_wait_exp_ = true;
        for (int j = 0; j < np; ++j) {
            const int e = cand[size_t(j)];
            const size_t hi = size_t(e - Mo.cache_count);
            uint8_t* dst = pref_buf_ + size_t(j) * stride;
            pf_pref_copy_pair(Mo.up_host_pinned + hi * up_b, Mo.up_host_dev + hi * up_b,
                              dst, up_b,
                              Mo.dn_host_pinned + hi * dn_b, Mo.dn_host_dev + hi * dn_b,
                              dst + up_b, dn_b, stream_copy_);
            pref_up_[size_t(il)][size_t(e)] = dst;
            pref_dn_[size_t(il)][size_t(e)] = dst + up_b;
        }
        M5PF_TRY(cudaEventRecord(ev_pref_done_, stream_copy_));
        pref_active_layer_ = true;
        timings_.moe_pref_experts += double(np);
    }

    // Wave M5-2 fast-mode MoE expert phase: DMA-pipelined VRAM-staged packed
    // experts (async copy stream, double-buffered staging slots) plus optional
    // AVX-512 host offload of small-token host experts running concurrently.
    // Wave M5-2 fast-mode MoE expert phase.
    //  - Light host experts (n_e < kHeavyThresh) run through the fused
    //    zero-copy moe_expert_kernel, which streams packed weights directly
    //    from pinned host memory at ~9-10 GB/s (vs the 6.1 GB/s ceiling of
    //    cudaMemcpyAsync H2D on this PCIe 4 x8 link).
    //  - A calibrated subset of tiny host experts (n_e <= 8, where the AVX-512
    //    host grouping decodes weights once for up to 8 tokens) executes on
    //    the CPU concurrently with the GPU stream.
    //  - Heavy host experts (n_e >= kHeavyThresh) use async-DMA double
    //    buffering into VRAM staging slots so host transfer overlaps the
    //    dequant + f16 GEMM compute, which dominates at long prompts.
    void moe_experts_wave1(int il, int M, const PfMoe& Mo, int& n_light_out,
                           int& n_heavy_out) {
        const auto mt0 = std::chrono::steady_clock::now();
        cpu_expert_active_ = false;
        std::vector<int> h_offs(kExperts + 1, 0);
        for (int e = 0; e < kExperts; ++e)
            h_offs[size_t(e) + 1] = h_offs[size_t(e)] + host_counts_[size_t(e)];
        static const int kHeavyThresh = []() {
            const char* e = std::getenv("M5PF_HEAVY_THRESH");
            return e ? std::atoi(e) : 256;
        }();
        const int cpu_grp = pf_cpu_grp();
        const double bytes_expert = double(Mo.up_bytes + Mo.dn_bytes);
        const bool moe_prof = ev_moe_prof_[0] != nullptr;
        if (moe_prof) M5PF_TRY(cudaEventRecord(ev_moe_prof_[0], 0));
        // Wave 6B: rematerialize this layer's surviving decode-pool experts
        // (Q4T field-major pool slots) into the borrowed arena scratch in the
        // prefill packed layout on stream 0 (ordered before ev_ready_ below),
        // then expose them as VRAM-resident experts (no PCIe stream / DMA).
        cur_surv_up_.assign(kExperts, nullptr);
        cur_surv_dn_.assign(kExperts, nullptr);
        int n_surv = 0;
        if (il >= 0 && il < int(vram_up_.size()) && !vram_up_[size_t(il)].empty() &&
            surv_scratch_ && surv_scratch_bytes_ > 0 && !hp_dense_) {
            const size_t up_b = size_t(Mo.up_bytes), dn_b = size_t(Mo.dn_bytes);
            const size_t stride = (up_b + dn_b + 255) & ~size_t(255);
            const int cap = int(surv_scratch_bytes_ / stride);
            const int64_t K_up = int64_t(Mo.up_nb) * 256;
            const int64_t K_dn = int64_t(Mo.dn_nb) * 256;
            for (int e = 0; e < kExperts && n_surv < cap; ++e) {
                if (host_counts_[size_t(e)] <= 0) continue;
                const uint8_t* su = vram_up_[size_t(il)][size_t(e)];
                const uint8_t* sd = vram_dn_[size_t(il)][size_t(e)];
                if (!su || !sd) continue;
                uint8_t* dst = surv_scratch_ + size_t(n_surv) * stride;
                if (!fast::q81::q4t_unrepack_to_prepacked(Mo.up_type, su, dst, K_up,
                                                          Mo.up_N, 0) ||
                    !fast::q81::q4t_unrepack_to_prepacked(Mo.down_type, sd, dst + up_b,
                                                          K_dn, Mo.dn_N, 0))
                    break;
                cur_surv_up_[size_t(e)] = dst;
                cur_surv_dn_[size_t(e)] = dst + up_b;
                ++n_surv;
            }
            timings_.moe_remat_experts += double(n_surv);
            if (surv_debug_ && n_surv > 0) {
                // One-off byte-exact check of the rematerialized expert against
                // the pinned host prepacked copy (env M5_PF_VRAM_DEBUG=1).
                M5PF_TRY(cudaStreamSynchronize(0));
                int checked = 0, mism = 0;
                for (int e = 0; e < kExperts && checked < 8; ++e) {
                    if (!cur_surv_up_[size_t(e)]) continue;
                    std::vector<uint8_t> tmp(up_b + dn_b);
                    M5PF_TRY(cudaMemcpy(tmp.data(), cur_surv_up_[size_t(e)], up_b + dn_b,
                                        cudaMemcpyDeviceToHost));
                    const size_t hi = size_t(e - Mo.cache_count);
                    if (std::memcmp(tmp.data(), Mo.up_host_pinned + hi * up_b, up_b) != 0)
                        ++mism;
                    if (std::memcmp(tmp.data() + up_b, Mo.dn_host_pinned + hi * dn_b, dn_b) != 0)
                        ++mism;
                    ++checked;
                }
                std::fprintf(stderr,
                             "[m5-pf] vram experts check layer=%d ns=%d checked=%d mism=%d\n",
                             il, n_surv, checked, mism);
                std::fflush(stderr);
            }
        }
        // Wave 6B: record pool-survivor mask (pre-prefetch) for the CPU
        // offload selection, then merge pre-staged host experts.
        std::vector<uint8_t> pool_mask(kExperts, 0);
        for (int e = 0; e < kExperts; ++e) {
            if (e < Mo.cache_count || cur_surv_up_[size_t(e)]) pool_mask[size_t(e)] = 1;
        }
        // Wave 6B: merge host experts pre-staged into the prefetch buffer by
        // moe_prefetch_layer() during this layer's compute (selection above
        // used pool survivors only, matching the un-prefetched baseline).
        int n_pref = 0;
        if (il >= 0 && il < int(pref_up_.size())) {
            const auto& pu = pref_up_[size_t(il)];
            const auto& pd = pref_dn_[size_t(il)];
            for (int e = 0; e < kExperts && e < int(pu.size()); ++e) {
                if (!pu[size_t(e)] || cur_surv_up_[size_t(e)]) continue;
                cur_surv_up_[size_t(e)] = pu[size_t(e)];
                cur_surv_dn_[size_t(e)] = pd[size_t(e)];
                ++n_pref;
            }
        }
        auto surv_up = [&](int e) -> const uint8_t* {
            if (e < 0 || e >= kExperts) return nullptr;
            return cur_surv_up_[size_t(e)];
        };
        auto surv_dn = [&](int e) -> const uint8_t* {
            if (e < 0 || e >= kExperts) return nullptr;
            return cur_surv_dn_[size_t(e)];
        };
        auto in_vram = [&](int e) -> bool {
            return e < Mo.cache_count || surv_up(e) != nullptr;
        };
        uint64_t surv_hash = 0;
        if (n_surv > 0 || n_pref > 0) {
            surv_hash = 0x9E3779B97F4A7C15ull;
            for (int e = 0; e < kExperts; ++e) {
                const uint64_t v = uint64_t(reinterpret_cast<uintptr_t>(
                    cur_surv_up_[size_t(e)]));
                surv_hash = (surv_hash ^ (v + 0x9E3779B97F4A7C15ull +
                                          (surv_hash << 6) + (surv_hash >> 2)));
            }
            if (surv_hash == 0) surv_hash = 1;
        }
        const bool tbl_stale =
            !hp_dense_ &&
            ((vram_gen_ != 0 &&
              (vram_built_gen_.size() != layers_.size() ||
               vram_built_gen_[size_t(il)] != vram_gen_)) ||
             (surv_tbl_hash_l_.size() != layers_.size() ||
              surv_tbl_hash_l_[size_t(il)] != surv_hash));
        CpuSelResult sel_local;
        CpuSelResult& sel = pre_sel_valid_ ? pre_sel_ : sel_local;
        if (!pre_sel_valid_) cpu_select_layer(il, Mo, M, pool_mask, sel);
        pre_sel_valid_ = false;
        std::vector<int>& cpu_list = sel.list;
        std::vector<int>& cpu_coff = sel.coff;
        int cpu_R = sel.R;
        double cpu_est_s = sel.est_s;
        const size_t host_active_experts = sel.host_active;
        timings_.moe_vram_hits += double(sel.cached_routes);
        std::vector<uint8_t> is_cpu(kExperts, 0);
        for (int e : cpu_list) is_cpu[size_t(e)] = 1;
        std::vector<int> g_heavy, g_mid;
        static const int kHeavyVramThreshW = []() {
            const char* e = std::getenv("M5PF_HEAVY_VRAM_THRESH");
            const int v = e ? std::atoi(e) : 256;
            return v < 1 ? 1 : v;
        }();
        for (int e = 0; e < kExperts; ++e) {
            const int nc = host_counts_[size_t(e)];
            if (nc <= 0 || is_cpu[size_t(e)]) continue;
            const bool heavy = (nc > kMoeCap || nc >= kHeavyThresh) ||
                               (in_vram(e) && nc >= kHeavyVramThreshW);
            if (heavy) g_heavy.push_back(e);
            else g_mid.push_back(e);
        }
        auto by_ne_desc = [&](int a, int b) {
            if (host_counts_[size_t(a)] != host_counts_[size_t(b)])
                return host_counts_[size_t(a)] > host_counts_[size_t(b)];
            return a < b;
        };
        std::sort(g_heavy.begin(), g_heavy.end(), by_ne_desc);
        n_heavy_out = int(g_heavy.size());
        n_light_out = int(g_mid.size());
        {
            size_t gh = 0, ghh = 0;
            for (int e = 0; e < kExperts; ++e) {
                const int nc = host_counts_[size_t(e)];
                if (nc <= 0 || is_cpu[size_t(e)] || in_vram(e)) continue;
                ++gh;
                if (nc > kMoeCap || nc >= kHeavyThresh) ++ghh;
            }
            timings_.moe_host_bytes += double(gh) * bytes_expert;
            timings_.moe_host_experts += double(gh);
            timings_.moe_heavy_host += double(ghh);
            timings_.moe_cpu_experts += double(cpu_list.size());
        }

        if (tbl_stale) {
            surv_tbl_up_.assign(512, nullptr);
            surv_tbl_dn_.assign(512, nullptr);
            for (int e = 0; e < kExperts; ++e) {
                if (e < Mo.cache_count) {
                    surv_tbl_up_[size_t(e)] = Mo.up_vram + size_t(e) * size_t(Mo.up_bytes);
                    surv_tbl_dn_[size_t(e)] = Mo.dn_vram + size_t(e) * size_t(Mo.dn_bytes);
                } else if (const uint8_t* p = surv_up(e)) {
                    surv_tbl_up_[size_t(e)] = p;
                    surv_tbl_dn_[size_t(e)] = surv_dn(e);
                } else {
                    const size_t hi = size_t(e - Mo.cache_count);
                    surv_tbl_up_[size_t(e)] = Mo.up_host_dev + hi * size_t(Mo.up_bytes);
                    surv_tbl_dn_[size_t(e)] = Mo.dn_host_dev + hi * size_t(Mo.dn_bytes);
                }
            }
            // Upload via per-layer pinned staging so the copy is asynchronous
            // on stream 0 (ordered after the rematerialization kernels above).
            if (surv_pin_up_l_.size() != layers_.size()) {
                surv_pin_up_l_.assign(layers_.size(), nullptr);
                surv_pin_dn_l_.assign(layers_.size(), nullptr);
                for (size_t l = 0; l < layers_.size(); ++l) {
                    void* pu = nullptr;
                    void* pd = nullptr;
                    if (cudaHostAlloc(&pu, 512 * sizeof(const uint8_t*),
                                      cudaHostAllocDefault) != cudaSuccess) {
                        cudaGetLastError();
                        pu = nullptr;
                    }
                    if (cudaHostAlloc(&pd, 512 * sizeof(const uint8_t*),
                                      cudaHostAllocDefault) != cudaSuccess) {
                        cudaGetLastError();
                        pd = nullptr;
                    }
                    if (pu) host_allocs_.push_back(pu);
                    if (pd) host_allocs_.push_back(pd);
                    surv_pin_up_l_[l] = reinterpret_cast<const uint8_t**>(pu);
                    surv_pin_dn_l_[l] = reinterpret_cast<const uint8_t**>(pd);
                }
            }
            if (Mo.up_ptrs_dev && Mo.dn_ptrs_dev && surv_pin_up_l_[size_t(il)] &&
                surv_pin_dn_l_[size_t(il)]) {
                std::memcpy(surv_pin_up_l_[size_t(il)], surv_tbl_up_.data(),
                            512 * sizeof(const uint8_t*));
                std::memcpy(surv_pin_dn_l_[size_t(il)], surv_tbl_dn_.data(),
                            512 * sizeof(const uint8_t*));
                M5PF_TRY(cudaMemcpyAsync(Mo.up_ptrs_dev, surv_pin_up_l_[size_t(il)],
                                         512 * sizeof(const uint8_t*),
                                         cudaMemcpyHostToDevice, 0));
                M5PF_TRY(cudaMemcpyAsync(Mo.dn_ptrs_dev, surv_pin_dn_l_[size_t(il)],
                                         512 * sizeof(const uint8_t*),
                                         cudaMemcpyHostToDevice, 0));
            }
            if (vram_built_gen_.size() != layers_.size())
                vram_built_gen_.assign(layers_.size(), 0);
            vram_built_gen_[size_t(il)] = vram_gen_;
            if (surv_tbl_hash_l_.size() != layers_.size())
                surv_tbl_hash_l_.assign(layers_.size(), 0);
            surv_tbl_hash_l_[size_t(il)] = surv_hash;
        }

        M5PF_TRY(cudaEventRecord(ev_ready_, 0));
        if (moe_prof) M5PF_TRY(cudaEventRecord(ev_moe_prof_[1], 0));

        // ---- Start CPU host-expert worker (overlaps with GPU stream) ----
        const int n_cpu = int(cpu_list.size());
        std::thread cpu_th;
        bool cpu_started = false;
        std::atomic<int> cpu_err{0};
        int cpu_U = 0;
        double cpu_wall_s = 0.0;
        const int32_t* dev_params = reinterpret_cast<const int32_t*>(cdev_ + kCpuOffParams);
        MoeRoute* dev_croutes = reinterpret_cast<MoeRoute*>(cdev_ + kCpuOffRoutes);
        float* dev_lat = reinterpret_cast<float*>(cdev_ + kCpuOffLat);
        float* dev_acc = reinterpret_cast<float*>(cdev_ + kCpuOffAcc);
        int32_t* dev_rids = reinterpret_cast<int32_t*>(cdev_ + kCpuOffRids);
        if (n_cpu > 0) {
            std::memset(h_cparams_, 0, 3 * 512 * sizeof(int32_t));
            for (int i = 0; i < n_cpu; ++i) {
                const int e = cpu_list[size_t(i)];
                h_cparams_[i] = h_offs[size_t(e)];
                h_cparams_[512 + i] = cpu_coff[size_t(i)];
                h_cparams_[1024 + i] = host_counts_[size_t(e)];
            }
            // Compact gather on the dedicated CPU stream: routes + latent rows
            // for only the CPU-served experts, then one D2H per buffer.
            M5PF_TRY(cudaStreamWaitEvent(stream_cpu_, ev_ready_, 0));
            M5PF_TRY(cudaMemcpyAsync(cdev_ + kCpuOffParams, h_cparams_,
                                     3 * 512 * sizeof(int32_t), cudaMemcpyHostToDevice,
                                     stream_cpu_));
            moe_cpu_gather_kernel<<<n_cpu, 256, 0, stream_cpu_>>>(
                dev_params, n_cpu, routes_, latent_in_, dev_croutes, dev_lat);
            M5PF_TRY(cudaMemcpyAsync(h_croutes_, dev_croutes,
                                     size_t(cpu_R) * sizeof(MoeRoute), cudaMemcpyDeviceToHost,
                                     stream_cpu_));
            M5PF_TRY(cudaMemcpyAsync(h_clat_, dev_lat, size_t(cpu_R) * kLatent * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_cpu_));
            M5PF_TRY(cudaEventRecord(ev_cpu_data_, stream_cpu_));
            cpu_th = std::thread([&, this]() {
                const auto tc0 = std::chrono::steady_clock::now();
                cudaError_t ce = cudaEventSynchronize(ev_cpu_data_);
                if (ce != cudaSuccess) {
                    cpu_err.store(1);
                    return;
                }
                std::vector<int32_t> tok2u(size_t(M), -1);
                std::vector<int32_t> rids;
                rids.reserve(size_t(cpu_R));
                int U = 0;
                const int kGrp = cpu_grp;
                std::vector<const uint8_t*> up_p(static_cast<size_t>(kGrp)),
                    dn_p(static_cast<size_t>(kGrp));
                std::vector<const float*> xs(kGrp);
                std::vector<float> ws(kGrp);
                std::vector<int> jt(kGrp);
                std::vector<float> eup(size_t(kGrp) * kExpertHidden);
                std::vector<float> edn(size_t(kGrp) * kLatent);
                std::vector<float> tmp(size_t(kGrp) * kLatent);
                for (size_t ci = 0; ci < cpu_list.size(); ++ci) {
                    const int e = cpu_list[ci];
                    const int ne = host_counts_[size_t(e)];
                    const int coff = cpu_coff[ci];
                    const uint8_t* up_h = Mo.up_mmap + size_t(e) * Mo.up_bytes;
                    const uint8_t* dn_h = Mo.dn_mmap + size_t(e) * Mo.dn_bytes;
                    for (int p0 = 0; p0 < ne; p0 += kGrp) {
                        const int c = std::min(kGrp, ne - p0);
                        for (int j = 0; j < c; ++j) {
                            const int ri = coff + p0 + j;
                            const MoeRoute rt = h_croutes_[size_t(ri)];
                            up_p[size_t(j)] = up_h;
                            dn_p[size_t(j)] = dn_h;
                            xs[size_t(j)] = h_clat_ + size_t(ri) * kLatent;
                            ws[size_t(j)] = rt.w;
                            jt[size_t(j)] = j;
                        }
                        std::fill(tmp.begin(), tmp.begin() + size_t(c) * kLatent, 0.f);
                        host_experts_layer(Mo.up_type, Mo.up_rb, Mo.down_type, Mo.dn_rb,
                                           kLatent, kExpertHidden, c, c, up_p.data(),
                                           dn_p.data(), xs.data(), ws.data(), jt.data(),
                                           tmp.data(), eup.data(), edn.data(), 0);
                        for (int j = 0; j < c; ++j) {
                            const MoeRoute rt = h_croutes_[size_t(coff + p0 + j)];
                            int u = tok2u[size_t(rt.tok)];
                            if (u < 0) {
                                u = U++;
                                tok2u[size_t(rt.tok)] = u;
                                rids.push_back(rt.rid);
                                std::memset(h_cacc_ + size_t(u) * kLatent, 0,
                                            kLatent * sizeof(float));
                            }
                            float* dst = h_cacc_ + size_t(u) * kLatent;
                            const float* src = tmp.data() + size_t(j) * kLatent;
                            for (int d = 0; d < kLatent; ++d) dst[d] += src[d];
                        }
                    }
                }
                cpu_U = U;
                for (int u = 0; u < U; ++u) h_crid_[u] = rids[size_t(u)];
                cpu_wall_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - tc0)
                        .count();
            });
            cpu_started = true;
        }

        // ---- GPU pipeline on dedicated expert stream ----
        M5PF_TRY(cudaStreamWaitEvent(stream_exp_, ev_ready_, 0));
        if (n_pref > 0 && ev_pref_done_)
            M5PF_TRY(cudaStreamWaitEvent(stream_exp_, ev_pref_done_, 0));
        if (moe_prof) M5PF_TRY(cudaEventRecord(ev_moe_prof_[2], stream_exp_));

        // ---- Light experts: fused zero-copy kernel (cached + host) ----
        bool lite_staged = false;
        int lite_tbl_pslot = -1;
        std::vector<std::pair<int, uint8_t*>> lite_jobs;
        if (!g_mid.empty()) {
            std::vector<int> order = g_mid;
            auto cost_of = [&](int e) -> double {
                const double ne = double(host_counts_[size_t(e)]);
                const bool cached = in_vram(e);
                return cached ? (0.27 + 0.51 * ne / 80.0)
                              : std::max(1.0, 0.68 * ne / 80.0);
            };
            std::sort(order.begin(), order.end(), [&](int a, int b) {
                const double ca = cost_of(a), cb = cost_of(b);
                if (ca != cb) return ca > cb;
                return a < b;
            });
            const size_t nbz = static_cast<size_t>(nblocks_);
            std::vector<std::vector<int32_t>> lists(nbz);
            std::vector<double> load(nbz, 0.0);
            std::vector<int> cap(nbz);
            for (int b = 0; b < nblocks_; ++b)
                cap[size_t(b)] =
                    b < n_light_out ? (n_light_out - 1 - b) / nblocks_ + 1 : 0;
            for (int e : order) {
                int best = -1;
                for (int b = 0; b < nblocks_; ++b) {
                    if (int(lists[size_t(b)].size()) >= cap[size_t(b)]) continue;
                    if (best < 0 || load[size_t(b)] < load[size_t(best)]) best = b;
                }
                if (best < 0) throw std::runtime_error("expert schedule: no slot");
                lists[size_t(best)].push_back(e);
                load[size_t(best)] += cost_of(e);
            }
            for (int b = 0; b < nblocks_; ++b) {
                int it = 0;
                for (int32_t e : lists[size_t(b)]) {
                    host_sched_[size_t(b + it * nblocks_)] = e;
                    ++it;
                }
            }
            M5PF_TRY(cudaMemcpy(expert_sched_, host_sched_.data(),
                                size_t(n_light_out) * 4, cudaMemcpyHostToDevice));
            lite_staged = false;
            if (lite_buf_ && lite_buf_bytes_ > 0 && lite_up_tbl_ && lite_dn_tbl_ &&
                Mo.up_host_pinned && Mo.dn_host_pinned && !hp_dense_) {
                const size_t up_b = size_t(Mo.up_bytes);
                const size_t dn_b = size_t(Mo.dn_bytes);
                const size_t slot_b = up_b + dn_b;
                size_t n_host_lite = 0;
                for (int e : g_mid)
                    if (!in_vram(e)) ++n_host_lite;
                if (n_host_lite > 0 && n_host_lite * slot_b <= lite_buf_bytes_ &&
                    lite_pin_up_[0]) {
                    const int pslot = lite_tbl_slot_++ & (kLiteTblSlots - 1);
                    if (lite_tbl_ev_[pslot]) {
                        const cudaError_t q = cudaEventQuery(lite_tbl_ev_[pslot]);
                        if (q == cudaErrorNotReady)
                            M5PF_TRY(cudaEventSynchronize(lite_tbl_ev_[pslot]));
                        else
                            (void)cudaGetLastError();
                    }
                    const uint8_t** up_tbl = lite_pin_up_[pslot];
                    const uint8_t** dn_tbl = lite_pin_dn_[pslot];
                    for (int e = 0; e < 512; ++e) {
                        if (e < Mo.cache_count) {
                            up_tbl[size_t(e)] = Mo.up_vram + size_t(e) * up_b;
                            dn_tbl[size_t(e)] = Mo.dn_vram + size_t(e) * dn_b;
                        } else if (const uint8_t* p = surv_up(e)) {
                            up_tbl[size_t(e)] = p;
                            dn_tbl[size_t(e)] = surv_dn(e);
                        } else {
                            const size_t hi = size_t(e - Mo.cache_count);
                            up_tbl[size_t(e)] = Mo.up_host_dev + hi * up_b;
                            dn_tbl[size_t(e)] = Mo.dn_host_dev + hi * dn_b;
                        }
                    }
                    {
                        size_t slot = 0;
                        for (int e : g_mid) {
                            if (in_vram(e)) continue;
                            uint8_t* dst = lite_buf_ + slot * slot_b;
                            up_tbl[size_t(e)] = dst;
                            dn_tbl[size_t(e)] = dst + up_b;
                            lite_jobs.emplace_back(e, dst);
                            ++slot;
                        }
                    }
                    lite_tbl_pslot = pslot;
                    lite_staged = true;
                }
            }
            if (!lite_staged)
                moe_expert_launch(int(Mo.up_type), int(Mo.down_type), Mo.up_ptrs_dev,
                                  Mo.dn_ptrs_dev, Mo.up_rb, Mo.dn_rb, latent_in_, routes_,
                                  counts_, offsets_, expert_counter_, expert_sched_,
                                  n_light_out, M, xslots_, hslots_, edown_, nblocks_,
                                  stream_exp_);
        }

        // ---- Heavy experts: async-DMA staged packed dequant + f16 GEMM ----
        auto enqueue_light_one = [&](size_t idx) {
            const int le = lite_jobs[idx].first;
            const size_t hi = size_t(le - Mo.cache_count);
            uint8_t* dst = lite_jobs[idx].second;
            const size_t up_b = size_t(Mo.up_bytes);
            const size_t dn_b = size_t(Mo.dn_bytes);
            M5PF_TRY(cudaMemcpyAsync(dst, Mo.up_host_pinned + hi * up_b, up_b,
                                     cudaMemcpyHostToDevice, stream_copy_));
            M5PF_TRY(cudaMemcpyAsync(dst + up_b, Mo.dn_host_pinned + hi * dn_b, dn_b,
                                     cudaMemcpyHostToDevice, stream_copy_));
            timings_.moe_dma_bytes += double(up_b + dn_b);
        };
        if (lite_staged && !lite_jobs.empty()) {
            M5PF_TRY(cudaStreamWaitEvent(stream_copy_, ev_ready_, 0));
        }
        size_t lite_enq = 0;
        struct W1Task { int e; };
        std::vector<W1Task> tasks;
        tasks.reserve(g_heavy.size());
        for (int e : g_heavy) tasks.push_back({e});
        auto task_is_host = [&](int e) { return !in_vram(e); };
        auto find_next_host = [&](int from) -> int {
            for (int j = from; j < int(tasks.size()); ++j)
                if (task_is_host(tasks[size_t(j)].e)) return j;
            return -1;
        };
        // Wave 6B: heavy host staging copy mode. 0 = 4-stage cp.async bulk
        // copy kernel (~10 GB/s measured vs ~5.2 GB/s memcpy+memcpyAsync),
        // 1 = legacy cudaMemcpyAsync, 2 = ldg grid-stride kernel.
        static const int heavy_copy_mode = []() {
            const char* e = std::getenv("M5PF_HEAVY_COPY");
            if (!e || !*e) return 1;  // default copy-engine memcpy (measured best)
            if (std::strcmp(e, "memcpy") == 0) return 1;
            if (std::strcmp(e, "ldg") == 0) return 2;
            if (std::strcmp(e, "cpasync") == 0 || std::strcmp(e, "cp") == 0) return 0;
            return 1;
        }();
        auto launch_host_bulk = [&](size_t hi, int slot) {
            const size_t up_b = size_t(Mo.up_bytes);
            const size_t dn_b = size_t(Mo.dn_bytes);
            if (heavy_copy_mode == 1) {
                M5PF_TRY(cudaMemcpyAsync(stage_up_[slot],
                                         Mo.up_host_pinned + hi * up_b, up_b,
                                         cudaMemcpyHostToDevice, stream_copy_));
                M5PF_TRY(cudaMemcpyAsync(stage_dn_[slot],
                                         Mo.dn_host_pinned + hi * dn_b, dn_b,
                                         cudaMemcpyHostToDevice, stream_copy_));
            } else if (heavy_copy_mode == 2) {
                prefetch_copy2_kernel<<<48, 256, 0, stream_copy_>>>(
                    Mo.up_host_dev + hi * up_b, stage_up_[slot], up_b,
                    Mo.dn_host_dev + hi * dn_b, stage_dn_[slot], dn_b);
            } else {
                static const bool hc_attr_done = []() {
                    (void)cudaFuncSetAttribute(heavy_copy2_kernel,
                                               cudaFuncAttributeMaxDynamicSharedMemorySize,
                                               kHcSmem);
                    cudaGetLastError();
                    return true;
                }();
                (void)hc_attr_done;
                heavy_copy2_kernel<<<24, 256, kHcSmem, stream_copy_>>>(
                    Mo.up_host_dev + hi * up_b, stage_up_[slot], up_b,
                    Mo.dn_host_dev + hi * dn_b, stage_dn_[slot], dn_b);
            }
            timings_.moe_dma_bytes += bytes_expert;
        };
        auto issue_dma = [&](int idx, int slot) {
            const int e = tasks[size_t(idx)].e;
            const size_t hi = size_t(e - Mo.cache_count);
            M5PF_TRY(cudaStreamWaitEvent(stream_copy_, ev_slot_[slot], 0));
            launch_host_bulk(hi, slot);
            M5PF_TRY(cudaEventRecord(ev_dma_[slot], stream_copy_));
        };
        static const bool heavy_pipe_off = []() {
            const char* e = std::getenv("M5PF_HEAVY_PIPE");
            return e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0);
        }();
        const bool heavy_pipe = !heavy_pipe_off && !lite_staged;
        if (heavy_pipe && !tasks.empty()) {
            // Wave 6B: double-buffered heavy expert pipeline. Producer on
            // stream_copy_ bulk-copies each host expert and dequantizes it
            // into one of two f16 weight sets; consumer on stream_exp_ runs
            // gather/GEMM/scatter from the other set, so host copy, dequant
            // and tensor-core GEMM fully overlap.  weight_f16_ holds both
            // sets (2*(up+down) = 25 MiB <= kDenseFFN*kH*2 bytes).
            const size_t kExpWSet = size_t(kExpertHidden) * kLatent;
            uint16_t* wset[2] = {weight_f16_, weight_f16_ + 2 * kExpWSet};
            float* wf = work_;
            uint16_t* act = reinterpret_cast<uint16_t*>(wf);
            float* ybuf = wf + size_t(kHeavySlice) * (kLatent / 2);
            uint16_t* hid = hslots_;
            const int ntask = int(tasks.size());
            M5PF_TRY(cudaStreamWaitEvent(stream_copy_, ev_ready_, 0));
            int host_slot_next = 0;
            // Enqueue producer (stream_copy_) and consumer (stream_exp_) per
            // task so every wait below snapshots an event recorded earlier in
            // host order (CUDA StreamWaitEvent snapshots the event state at
            // call time; enqueueing all producers first would make the
            // ev_pipe_free_ waits refer to stale recordings).
            for (int ti = 0; ti < ntask; ++ti) {
                const int e = tasks[size_t(ti)].e;
                const bool host = task_is_host(e);
                const int ne = host_counts_[size_t(e)];
                const int off = h_offs[size_t(e)];
                const int b = ti & 1;
                if (ti >= 2)
                    M5PF_TRY(cudaStreamWaitEvent(stream_copy_, ev_pipe_free_[b], 0));
                const uint8_t* upP;
                const uint8_t* dnP;
                if (host) {
                    const int slot = host_slot_next & 1;
                    ++host_slot_next;
                    launch_host_bulk(size_t(e - Mo.cache_count), slot);
                    upP = stage_up_[slot];
                    dnP = stage_dn_[slot];
                } else if (e < Mo.cache_count) {
                    upP = Mo.up_vram + size_t(e) * Mo.up_bytes;
                    dnP = Mo.dn_vram + size_t(e) * Mo.dn_bytes;
                } else {
                    upP = surv_up(e);
                    dnP = surv_dn(e);
                }
                dequant_expert_packed_launch(Mo.up_type, upP, Mo.up_N, Mo.up_nb,
                                             Mo.up_nb * 256, wset[b], stream_copy_);
                dequant_expert_packed_launch(Mo.down_type, dnP, Mo.dn_N, Mo.dn_nb,
                                             Mo.dn_nb * 256, wset[b] + kExpWSet,
                                             stream_copy_);
                M5PF_TRY(cudaEventRecord(ev_pipe_ready_[b], stream_copy_));
                M5PF_TRY(cudaStreamWaitEvent(stream_exp_, ev_pipe_ready_[b], 0));
                const uint16_t* w_up = wset[b];
                const uint16_t* w_dn = wset[b] + kExpWSet;
                for (int p0 = 0; p0 < ne; p0 += kHeavySlice) {
                    const int ns = std::min(kHeavySlice, ne - p0);
                    moe_gather_act_kernel<<<(ns * kLatent + 255) / 256, 256, 0,
                                            stream_exp_>>>(routes_, off + p0, ns,
                                                           latent_in_, act);
                    f16_gemm_expert(w_up, kExpertHidden, act, ns, kLatent, hid, 2,
                                    true, stream_exp_);
                    f16_gemm_expert(w_dn, kLatent, hid, ns, kExpertHidden, ybuf, 0,
                                    false, stream_exp_);
                    moe_scatter_y_kernel<<<(ns * kLatent + 255) / 256, 256, 0,
                                           stream_exp_>>>(routes_, off + p0, ns, ybuf,
                                                          edown_);
                }
                M5PF_TRY(cudaEventRecord(ev_pipe_free_[b], stream_exp_));
            }
        }
        if (!heavy_pipe && !tasks.empty()) {
            M5PF_TRY(cudaEventRecord(ev_slot_[0], stream_exp_));
            M5PF_TRY(cudaEventRecord(ev_slot_[1], stream_exp_));
            int host_slot_next = 0;
            int prefetched_task = -1;
            int prefetched_slot = -1;
            {
                const int fh = find_next_host(0);
                if (fh >= 0) {
                    issue_dma(fh, host_slot_next & 1);
                    prefetched_task = fh;
                    prefetched_slot = host_slot_next & 1;
                    ++host_slot_next;
                }
            }
            uint16_t* w_up = weight_f16_;
            uint16_t* w_dn = w_up + size_t(kExpertHidden) * kLatent;
            float* wf = work_;
            uint16_t* act = reinterpret_cast<uint16_t*>(wf);
            float* ybuf = wf + size_t(kHeavySlice) * (kLatent / 2);
            uint16_t* hid = hslots_;
            for (int ti = 0; ti < int(tasks.size()); ++ti) {
                const int e = tasks[size_t(ti)].e;
                const int ne = host_counts_[size_t(e)];
                const int off = h_offs[size_t(e)];
                const bool host = task_is_host(e);
                int slot = -1;
                const uint8_t* upP;
                const uint8_t* dnP;
                if (host) {
                    if (prefetched_task != ti) {
                        slot = host_slot_next & 1;
                        ++host_slot_next;
                        issue_dma(ti, slot);
                    } else {
                        slot = prefetched_slot;
                        prefetched_task = -1;
                    }
                    M5PF_TRY(cudaStreamWaitEvent(stream_exp_, ev_dma_[slot], 0));
                    upP = stage_up_[slot];
                    dnP = stage_dn_[slot];
                } else if (e < Mo.cache_count) {
                    upP = Mo.up_vram + size_t(e) * Mo.up_bytes;
                    dnP = Mo.dn_vram + size_t(e) * Mo.dn_bytes;
                } else {
                    upP = surv_up(e);
                    dnP = surv_dn(e);
                }
                {
                    const int nh = find_next_host(ti + 1);
                    if (nh >= 0 && prefetched_task < 0) {
                        const int nslot = host_slot_next & 1;
                        ++host_slot_next;
                        issue_dma(nh, nslot);
                        prefetched_task = nh;
                        prefetched_slot = nslot;
                    }
                }
                if (lite_staged && !lite_jobs.empty()) {
                    const size_t target =
                        (size_t(ti + 1) * lite_jobs.size()) / size_t(tasks.size());
                    while (lite_enq < target) enqueue_light_one(lite_enq++);
                }
                dequant_expert_packed_launch(Mo.up_type, upP, Mo.up_N, Mo.up_nb,
                                             Mo.up_nb * 256, w_up, stream_exp_);
                dequant_expert_packed_launch(Mo.down_type, dnP, Mo.dn_N, Mo.dn_nb,
                                             Mo.dn_nb * 256, w_dn, stream_exp_);
                if (host) M5PF_TRY(cudaEventRecord(ev_slot_[slot], stream_exp_));
                for (int p0 = 0; p0 < ne; p0 += kHeavySlice) {
                    const int ns = std::min(kHeavySlice, ne - p0);
                    moe_gather_act_kernel<<<(ns * kLatent + 255) / 256, 256, 0,
                                            stream_exp_>>>(routes_, off + p0, ns,
                                                           latent_in_, act);
                    f16_gemm_expert(w_up, kExpertHidden, act, ns, kLatent, hid, 2,
                                    true, stream_exp_);
                    f16_gemm_expert(w_dn, kLatent, hid, ns, kExpertHidden, ybuf, 0,
                                    false, stream_exp_);
                    moe_scatter_y_kernel<<<(ns * kLatent + 255) / 256, 256, 0,
                                           stream_exp_>>>(routes_, off + p0, ns, ybuf,
                                                          edown_);
                }
            }
        }
        if (lite_staged) {
            while (lite_enq < lite_jobs.size()) enqueue_light_one(lite_enq++);
            M5PF_TRY(cudaEventRecord(ev_lite_, stream_copy_));
            M5PF_TRY(cudaMemcpyAsync(lite_up_tbl_, lite_pin_up_[lite_tbl_pslot],
                                     512 * sizeof(void*), cudaMemcpyHostToDevice,
                                     stream_exp_));
            M5PF_TRY(cudaMemcpyAsync(lite_dn_tbl_, lite_pin_dn_[lite_tbl_pslot],
                                     512 * sizeof(void*), cudaMemcpyHostToDevice,
                                     stream_exp_));
            M5PF_TRY(cudaEventRecord(lite_tbl_ev_[lite_tbl_pslot], stream_exp_));
            M5PF_TRY(cudaStreamWaitEvent(stream_exp_, ev_lite_, 0));
            moe_expert_launch(int(Mo.up_type), int(Mo.down_type), lite_up_tbl_,
                              lite_dn_tbl_, Mo.up_rb, Mo.dn_rb, latent_in_, routes_,
                              counts_, offsets_, expert_counter_, expert_sched_,
                              n_light_out, M, xslots_, hslots_, edown_, nblocks_,
                              stream_exp_);
        }
        if (moe_prof) M5PF_TRY(cudaEventRecord(ev_moe_prof_[3], stream_exp_));
        if (pref_buf_ && ev_exp_free_)
            M5PF_TRY(cudaEventRecord(ev_exp_free_, stream_exp_));
        M5PF_TRY(cudaEventRecord(ev_exp_done_, stream_exp_));
        M5PF_TRY(cudaStreamWaitEvent(0, ev_exp_done_, 0));
        if (cpu_started) {
            cpu_th.join();
            if (cpu_err.load()) throw std::runtime_error("CPU expert offload failed");
            cpu_expert_active_ = cpu_U > 0;
            timings_.moe_cpu_s += cpu_wall_s;
            if (std::getenv("M5PF_CPU_DEBUG"))
                std::printf("CPU_RUN layer=%d ncpu=%zu R=%d U=%d wall_ms=%.2f est_ms=%.2f\n",
                            il, cpu_list.size(), cpu_R, cpu_U, cpu_wall_s * 1e3,
                            cpu_est_s * 1e3);
            if (cpu_R > 0) {
                // Zero all CPU route rows (GPU never wrote them), then place
                // each unique token's accumulated CPU output into one row and
                // let the standard reduce sum all 10 routes.
                moe_cpu_zero_routes_kernel<<<cpu_R, 256, 0, 0>>>(dev_croutes, cpu_R, edown_);
                if (cpu_U > 0) {
                    M5PF_TRY(cudaMemcpyAsync(dev_acc, h_cacc_,
                                             size_t(cpu_U) * kLatent * sizeof(float),
                                             cudaMemcpyHostToDevice, 0));
                    M5PF_TRY(cudaMemcpyAsync(dev_rids, h_crid_,
                                             size_t(cpu_U) * sizeof(int32_t),
                                             cudaMemcpyHostToDevice, 0));
                    moe_cpu_write_acc_kernel<<<cpu_U, 256, 0, 0>>>(dev_acc, dev_rids, cpu_U,
                                                                   edown_);
                }
            }
        }
        if (moe_prof) {
            M5PF_TRY(cudaEventSynchronize(ev_moe_prof_[3]));
            float t_remat = 0, t_gap = 0, t_gpu = 0;
            (void)cudaEventElapsedTime(&t_remat, ev_moe_prof_[0], ev_moe_prof_[1]);
            (void)cudaEventElapsedTime(&t_gap, ev_moe_prof_[1], ev_moe_prof_[2]);
            (void)cudaEventElapsedTime(&t_gpu, ev_moe_prof_[2], ev_moe_prof_[3]);
            const double t_wall =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0)
                    .count() *
                1e3;
            std::fprintf(stderr,
                         "MOEPROF il=%d wall=%.2fms remat=%.2fms gap=%.2fms gpu=%.2fms "
                         "cpu=%.2fms ns=%d l=%d h=%d ncpu=%zu R=%d hexp=%zu\n",
                         il, t_wall, t_remat, t_gap, t_gpu, cpu_wall_s * 1e3, n_surv,
                         n_light_out, n_heavy_out, cpu_list.size(), cpu_R,
                         host_active_experts);
            std::fflush(stderr);
        }
        if (std::getenv("M5PF_MOE_TIME")) {
            M5PF_TRY(cudaDeviceSynchronize());
            const double mt =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
            const double hb = double(Mo.up_bytes + Mo.dn_bytes) *
                              double(host_active_experts) * 1e-9;
            int maxc = 0;
            double sumc = 0;
            double r_h1 = 0, r_h2 = 0, r_h3 = 0;
            int n_h1 = 0, n_h2 = 0, n_h3 = 0;
            for (int e = 0; e < kExperts; ++e) {
                const int nc = host_counts_[size_t(e)];
                maxc = std::max(maxc, nc);
                sumc += nc;
                if (nc >= kHeavyThresh) {
                    if (nc < 1024) { r_h1 += nc; ++n_h1; }
                    else if (nc < 2048) { r_h2 += nc; ++n_h2; }
                    else { r_h3 += nc; ++n_h3; }
                }
            }
            std::printf("MOE_TIME layer=%d up=%u dn=%u cache=%d host_GB=%.3f time=%.4f s "
                        "eff=%.2f GB/s avg_ne=%.1f max_ne=%d light=%d heavy=%d cpu=%d "
                        "h<1k=%.0f(%d) h1-2k=%.0f(%d) h>=2k=%.0f(%d) d2h=%.1fms\n",
                        il, Mo.up_type, Mo.down_type, Mo.cache_count, hb, mt, hb / mt,
                        sumc / kExperts, maxc, n_light_out, n_heavy_out, n_cpu, r_h1, n_h1,
                        r_h2, n_h2, r_h3, n_h3, dbg_moe_d2h_s_ * 1e3);
            std::fflush(stdout);
        }
        dbg_check("moe_experts");
    }

    // Cross-layer prefetch MoE expert phase (host experts staged in a VRAM
    // ring by stream_pre_ while the mixer runs and while other experts are
    // consumed). Host experts are consumed in ascending expert order to match
    // the ring producer; cached experts run after the host stream so the
    // producer can start filling the next layer during cached-expert compute.
    void moe_experts_prefetch(int il, int M, const PfMoe& Mo, uint64_t pf_base, int H,
                              int& n_light_out, int& n_heavy_out) {
        (void)il;
        (void)M;
        const auto mt0 = std::chrono::steady_clock::now();
        cpu_expert_active_ = false;
        std::vector<int> h_offs(kExperts + 1, 0);
        for (int e = 0; e < kExperts; ++e)
            h_offs[size_t(e) + 1] = h_offs[size_t(e)] + host_counts_[size_t(e)];
        static const int kHeavyThresh = []() {
            const char* e = std::getenv("M5PF_HEAVY_THRESH");
            return e ? std::atoi(e) : 256;
        }();
        double bytes_expert = double(Mo.up_bytes + Mo.dn_bytes);
        size_t cached_routes = 0;
        int nl = 0, nh = 0;
        for (int e = 0; e < kExperts; ++e) {
            const int nc = host_counts_[size_t(e)];
            if (nc <= 0) continue;
            if (e < Mo.cache_count) cached_routes += size_t(nc);
            if (nc > kMoeCap || nc >= kHeavyThresh) ++nh; else ++nl;
        }
        n_light_out = nl;
        n_heavy_out = nh;
        timings_.moe_vram_hits += double(cached_routes);
        timings_.moe_host_bytes += double(H) * bytes_expert;

        M5PF_TRY(cudaEventRecord(ev_ready_, 0));
        M5PF_TRY(cudaStreamWaitEvent(stream_exp_, ev_ready_, 0));

        uint16_t* w_up = weight_f16_;
        uint16_t* w_dn = w_up + size_t(kExpertHidden) * kLatent;
        float* wf = work_;
        uint16_t* act = reinterpret_cast<uint16_t*>(wf);
        float* ybuf = wf + size_t(kHeavySlice) * (kLatent / 2);
        uint16_t* xact = xslots_;
        uint16_t* Hbuf = hslots_;

        auto free_slot = [&](int slot) {
            M5PF_TRY(cudaEventRecord(pf_free_[size_t(slot)], stream_exp_));
        };
        auto run_light = [&](int e, const uint8_t* upP, const uint8_t* dnP) {
            const int ne = host_counts_[size_t(e)];
            const int off = h_offs[size_t(e)];
            moe_gather_act_kernel<<<(ne * kLatent + 255) / 256, 256, 0, stream_exp_>>>(
                routes_, off, ne, latent_in_, xact);
            m5pf_w1::moe_up_tile_launch(Mo.up_type, upP, xact, ne, Mo.up_N, Hbuf,
                                        stream_exp_);
            m5pf_w1::moe_down_tile_launch(Mo.down_type, dnP, Hbuf, ne, Mo.dn_N, Mo.dn_nb,
                                          routes_, off, edown_, stream_exp_);
        };
        auto run_heavy_dequant = [&](const uint8_t* upP, const uint8_t* dnP) {
            dequant_expert_packed_launch(Mo.up_type, upP, Mo.up_N, Mo.up_nb,
                                         Mo.up_nb * 256, w_up, stream_exp_);
            dequant_expert_packed_launch(Mo.down_type, dnP, Mo.dn_N, Mo.dn_nb,
                                         Mo.dn_nb * 256, w_dn, stream_exp_);
        };
        auto run_heavy_gemm = [&](int e) {
            const int ne = host_counts_[size_t(e)];
            const int off = h_offs[size_t(e)];
            for (int p0 = 0; p0 < ne; p0 += kHeavySlice) {
                const int ns = std::min(kHeavySlice, ne - p0);
                moe_gather_act_kernel<<<(ns * kLatent + 255) / 256, 256, 0, stream_exp_>>>(
                    routes_, off + p0, ns, latent_in_, act);
                f16_gemm_expert(w_up, kExpertHidden, act, ns, kLatent, Hbuf, 2, true,
                                stream_exp_);
                f16_gemm_expert(w_dn, kLatent, Hbuf, ns, kExpertHidden, ybuf, 0, false,
                                stream_exp_);
                moe_scatter_y_kernel<<<(ns * kLatent + 255) / 256, 256, 0, stream_exp_>>>(
                    routes_, off + p0, ns, ybuf, edown_);
            }
        };

        // Host suffix experts in ascending order (matches prefetch order).
        for (int i = 0; i < H; ++i) {
            const int e = Mo.cache_count + i;
            const uint64_t seq = pf_base + uint64_t(i);
            const int slot = int(seq % uint64_t(pf_nslots_));
            M5PF_TRY(cudaStreamWaitEvent(stream_exp_, pf_done_[size_t(slot)], 0));
            const int nc = host_counts_[size_t(e)];
            uint8_t* slotp = pf_buf_ + size_t(slot) * pf_slot_bytes_;
            const uint8_t* upP = slotp;
            const uint8_t* dnP = slotp + size_t(Mo.up_bytes);
            if (nc > 0) {
                const bool heavy = (nc > kMoeCap || nc >= kHeavyThresh);
                if (heavy) {
                    run_heavy_dequant(upP, dnP);
                    free_slot(slot);
                    run_heavy_gemm(e);
                } else {
                    run_light(e, upP, dnP);
                    free_slot(slot);
                }
            } else {
                free_slot(slot);
            }
            const int j = i + pf_nslots_;
            if (j < H) {
                const uint64_t nseq = pf_base + uint64_t(j);
                const int nslot = int(nseq % uint64_t(pf_nslots_));
                M5PF_TRY(cudaStreamWaitEvent(stream_pre_, pf_free_[size_t(nslot)], 0));
                uint8_t* dstp = pf_buf_ + size_t(nslot) * pf_slot_bytes_;
                prefetch_copy2_kernel<<<pf_blocks_, 256, 0, stream_pre_>>>(
                    Mo.up_host_dev + size_t(j) * size_t(Mo.up_bytes), dstp,
                    size_t(Mo.up_bytes), Mo.dn_host_dev + size_t(j) * size_t(Mo.dn_bytes),
                    dstp + size_t(Mo.up_bytes), size_t(Mo.dn_bytes));
                M5PF_TRY(cudaEventRecord(pf_done_[size_t(nslot)], stream_pre_));
            }
        }

        // Cached experts (already in VRAM) after the host stream.
        for (int e = 0; e < Mo.cache_count; ++e) {
            const int nc = host_counts_[size_t(e)];
            if (nc <= 0) continue;
            const uint8_t* upP = Mo.up_vram + size_t(e) * Mo.up_bytes;
            const uint8_t* dnP = Mo.dn_vram + size_t(e) * Mo.dn_bytes;
            const bool heavy = (nc > kMoeCap || nc >= kHeavyThresh);
            if (heavy) {
                run_heavy_dequant(upP, dnP);
                run_heavy_gemm(e);
            } else {
                run_light(e, upP, dnP);
            }
        }
        M5PF_TRY(cudaEventRecord(ev_exp_done_, stream_exp_));
        M5PF_TRY(cudaStreamWaitEvent(0, ev_exp_done_, 0));
        if (std::getenv("M5PF_MOE_TIME")) {
            M5PF_TRY(cudaDeviceSynchronize());
            const double mt =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - mt0).count();
            const double hb = bytes_expert * double(H) * 1e-9;
            std::printf("MOE_TIME(prefetch) layer=%d up=%u dn=%u cache=%d host_GB=%.3f "
                        "time=%.4f s eff=%.2f GB/s light=%d heavy=%d\n",
                        il, Mo.up_type, Mo.down_type, Mo.cache_count, hb, mt, hb / mt,
                        nl, nh);
            std::fflush(stdout);
        }
        dbg_check("moe_experts");
    }

    void forward_chunk_full(const uint32_t* tokens, int M, float* d_logits_last,
                            const M5MmSpan* mm_spans = nullptr, int n_mm_spans = 0,
                            int mm_call_offset = 0,
                            const std::function<bool()>* cancel = nullptr) {
        if (M <= 0) return;
        if (cancel && *cancel && (*cancel)()) throw M5PrefillCancelled();
        if (M > max_chunk_) throw std::runtime_error("M5Prefill: chunk > max_chunk");
        if (pos_ + M > max_ctx_) throw std::runtime_error("M5Prefill: context overflow");
        if (opts_.track_tail_routes && tail_known_from_ < 0) tail_known_from_ = pos_;
        if (na_ > 0 && kv_vmm_ && idx_vmm_) {
            std::string kerr;
            if (!kv_vmm_->ensure_tokens(pos_ + M, kerr) ||
                !idx_vmm_->ensure_tokens(pos_ + M, kerr))
                throw std::runtime_error(kerr);
            kv_written_ = true;
        }
        if (!opts_.profile) prof_n_ = 0;
        const int base_pos = pos_;
        const float eps = model_->cfg.rms_eps;
        const int mb = mb_;
        const bool use_prefetch = w1_prefetch_ && M >= 2048 && !hp_dense_ &&
                                  g_pf_async_exp && pf_nslots_ > 0 && pf_buf_ != nullptr;

        // Embed (micro-batched)
        prof_mark(ProfCat::kEmbed);
        for (int off = 0, bi = 0; off < M; off += mb, bi ^= 1) {
            const int m = std::min(mb, M - off);
            if (emb_used_[bi]) M5PF_TRY(cudaEventSynchronize(emb_ev_[bi]));
            float* hbuf = host_emb_[bi];
            const bool embed_bf16 = (model_->embed.type == T_BF16);
            if (n_mm_spans <= 0) {
                for (int t = 0; t < m; ++t) {
                    const uint8_t* erow =
                        model_->embed.data + uint64_t(tokens[off + t]) * model_->embed.row_bytes;
                    float* dst = hbuf + size_t(t) * kH;
                    if (embed_bf16) {
                        pf_bf16_row_to_f32(erow, dst, kH);
                    } else {
                        for (int i = 0; i < kH; ++i) dst[i] = bf16_to_f32(ld_u16(erow + 2 * i));
                    }
                }
            } else {
                for (int t = 0; t < m; ++t) {
                    float* dst = hbuf + size_t(t) * kH;
                    const int gpos = mm_call_offset + off + t;
                    const float* mrow = nullptr;
                    for (int si = 0; si < n_mm_spans; ++si) {
                        const M5MmSpan& sp = mm_spans[si];
                        if (gpos >= sp.start && gpos < sp.start + sp.count) {
                            mrow = sp.rows + size_t(gpos - sp.start) * kH;
                            break;
                        }
                    }
                    if (mrow) {
                        std::memcpy(dst, mrow, size_t(kH) * sizeof(float));
                    } else {
                        const uint8_t* erow = model_->embed.data +
                            uint64_t(tokens[off + t]) * model_->embed.row_bytes;
                        if (embed_bf16) {
                            pf_bf16_row_to_f32(erow, dst, kH);
                        } else {
                            for (int i = 0; i < kH; ++i)
                                dst[i] = bf16_to_f32(ld_u16(erow + 2 * i));
                        }
                    }
                }
            }
            M5PF_TRY(cudaMemcpyAsync(work_, hbuf, size_t(m) * kH * 4,
                                     cudaMemcpyHostToDevice, 0));
            M5PF_TRY(cudaEventRecord(emb_ev_[bi], 0));
            emb_used_[bi] = true;
            float* streams_mb = streams_ + size_t(off) * 3 * kH;
            const int n = m * 3 * kH;
            bcast_emb_batch_kernel<<<(n + 255) / 256, 256>>>(work_, streams_mb, m);
        }
        prof_mark(ProfCat::kOther);

        for (int il = 0; il < int(layers_.size()); ++il) {
            if (cancel && *cancel && (*cancel)()) throw M5PrefillCancelled();
            PfLayer& L = layers_[size_t(il)];
            uint64_t pf_base = 0;
            int pf_h = 0;
            if (use_prefetch && L.is_moe && L.moe.cache_count < kExperts) {
                const PfMoe& PM = L.moe;
                pf_base = pf_seq_;
                pf_h = kExperts - PM.cache_count;
                const int pre = std::min(pf_h, pf_nslots_);
                for (int i = 0; i < pre; ++i) {
                    const uint64_t seq = pf_base + uint64_t(i);
                    const int slot = int(seq % uint64_t(pf_nslots_));
                    if (seq >= uint64_t(pf_nslots_))
                        M5PF_TRY(cudaStreamWaitEvent(stream_pre_, pf_free_[size_t(slot)], 0));
                    uint8_t* dstp = pf_buf_ + size_t(slot) * pf_slot_bytes_;
                    prefetch_copy2_kernel<<<pf_blocks_, 256, 0, stream_pre_>>>(
                        PM.up_host_dev + size_t(i) * size_t(PM.up_bytes), dstp,
                        size_t(PM.up_bytes),
                        PM.dn_host_dev + size_t(i) * size_t(PM.dn_bytes),
                        dstp + size_t(PM.up_bytes), size_t(PM.dn_bytes));
                    M5PF_TRY(cudaEventRecord(pf_done_[size_t(slot)], stream_pre_));
                }
                pf_seq_ = pf_base + uint64_t(pf_h);
            }
            if (L.is_moe) cudaMemsetAsync(counts_, 0, kExperts * sizeof(int32_t), 0);
            // Wave 6B F1: pipeline layer il+1's dense H2D copies on stream_pre_
            // behind layer il's compute. Only safe when the layer's dense
            // weights are hoisted to f16 at layer start (use_hoist) so the
            // staged quant bytes are dead after prepare_layer_dense; the late
            // (shared-expert) region is overwritten only after its dequant.
            const bool dense_pipe = dense_pipe_ok_ && M > mb_;
            if (dense_pipe) {
                if (il == 0) {
                    stage_layer_dense_part(0, false, 0);
                    stage_layer_dense_part(0, true, 0);
                } else {
                    M5PF_TRY(cudaStreamWaitEvent(0, ev_dense_early_ready_, 0));
                }
            } else {
                stage_layer_dense(il);
            }
            prepare_layer_dense(il, base_pos + M > kIdxTopK, M > mb_);
            if (dense_pipe && il + 1 < int(layers_.size())) {
                M5PF_TRY(cudaEventRecord(ev_dense_early_free_, 0));
                M5PF_TRY(cudaStreamWaitEvent(stream_pre_, ev_dense_early_free_, 0));
                stage_layer_dense_part(il + 1, false, stream_pre_);
                M5PF_TRY(cudaEventRecord(ev_dense_early_ready_, stream_pre_));
            }
            bool counts_async_issued = false;
            bool tail_async_issued = false;
            int counts_async_slot = il & 1;
            // Wave 6B: hoist the router + latent_down pass for MoE layers
            // ahead of the attention/GDN pass so route counts are known
            // early and host experts can be pre-staged during this layer's
            // compute.  Router/latent_down only read streams_ (input); the
            // attention pass then rewrites it per micro-batch as before.
            if (L.is_moe) {
                const PfMoe& Mo = L.moe;
                for (int off = 0; off < M; off += mb) {
                    if (cancel && *cancel && (*cancel)()) throw M5PrefillCancelled();
                    const int m = std::min(mb, M - off);
                    float* streams_mb = streams_ + size_t(off) * 3 * kH;
                    float* xa = work_;
                    uint16_t* xf = reinterpret_cast<uint16_t*>(work_ + size_t(mb) * kH);
                    float* big = work_ + size_t(mb) * kWOffBig;
                    prof_mark(ProfCat::kMoeRouter);
                    wide_read_rms_batch_kernel<<<m, 256>>>(streams_mb, L.hc_moe_read,
                                                           Mo.pre_exp_norm, m, kH, eps, xa);
                    float* glog = big;
                    if (hp_dense_)
                        f32_gemv_ref(reinterpret_cast<const float*>(Mo.gate_inp.d), kH,
                                     kExperts, xa, glog, m);
                    else if (g_pf_gemm_v4 && Mo.gate_hi) {
                        const size_t nx = size_t(m) * kH;
                        convert_split_kernel<<<int((nx + 255) / 256), 256>>>(xa, xhi_, xlo_,
                                                                            nx);
                        static const bool router_sep = []() {
                            const char* e = std::getenv("M5PF_ROUTER_SEP");
                            return e && std::atoi(e) != 0;
                        }();
                        if (router_sep && router_tmp_) {
                            // Three v3 GEMMs (hi*hi + hi*lo + lo*hi) vs the fused
                            // 64x64 split3 tile kernel; ~2x faster at 41 TF.
                            f16_gemm(Mo.gate_lo, kExperts, xhi_, m, kH, router_tmp_, 0);
                            f16_gemm(Mo.gate_hi, kExperts, xlo_, m, kH, router_tmp2_, 4,
                                     router_tmp_);
                            f16_gemm(Mo.gate_hi, kExperts, xhi_, m, kH, glog, 4,
                                     router_tmp2_);
                        } else {
                            m5pf_w1::split3_gemm_epi<0>(Mo.gate_hi, Mo.gate_lo, xhi_, xlo_,
                                                        m, kExperts, kH, glog, nullptr, 0);
                        }
                    } else {
                        fp32_gemm(xa, reinterpret_cast<const float*>(Mo.gate_inp.d), glog, m,
                                  kExperts, kH);
                    }
                    router_topk_kernel<<<(m + 7) / 8, 256>>>(
                        glog, Mo.bias_dev, m, model_->cfg.routed_scale,
                        ids_ + size_t(off) * kTopK, wts_ + size_t(off) * kTopK, counts_);
                    if (debug_moe_) {
                        cudaDeviceSynchronize();
                        std::vector<int32_t> hi(size_t(m) * kTopK);
                        std::vector<float> hw(size_t(m) * kTopK);
                        cudaMemcpy(hi.data(), ids_ + size_t(off) * kTopK,
                                   hi.size() * 4, cudaMemcpyDeviceToHost);
                        cudaMemcpy(hw.data(), wts_ + size_t(off) * kTopK,
                                   hw.size() * 4, cudaMemcpyDeviceToHost);
                        for (int t = 0; t < m; ++t) {
                            std::printf("PF_MOE layer=%d t=%d ids=", il, off + t);
                            for (int k = 0; k < kTopK; ++k)
                                std::printf("%s%d", k ? "," : "", hi[size_t(t) * kTopK + k]);
                            std::printf(" w=");
                            for (int k = 0; k < kTopK; ++k)
                                std::printf("%s%.5f", k ? "," : "", hw[size_t(t) * kTopK + k]);
                            std::printf("\n");
                        }
                        std::fflush(stdout);
                    }
                    // Wave 5B C3: route counts are final after the last
                    // micro-batch's router_topk. Queue pinned async D2H now so
                    // the copy overlaps the rest of this micro-batch's
                    // attention/GDN and the host schedule overlaps the tail.
                    if (off + m >= M) {
                        counts_async_slot = il & 1;
                        M5PF_TRY(cudaMemcpyAsync(
                            h_counts_pin_[counts_async_slot], counts_,
                            size_t(kExperts) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, 0));
                        const bool want_tail =
                            opts_.track_tail_routes && !tail_ring_.empty() &&
                            !tail_moe_slot_.empty() &&
                            il < int(tail_moe_slot_.size()) &&
                            tail_moe_slot_[size_t(il)] >= 0;
                        if (want_tail) {
                            const int copytail = std::min(M, kM5TailWindow);
                            M5PF_TRY(cudaMemcpyAsync(
                                h_tail_ids_pin_,
                                ids_ + size_t(M - copytail) * size_t(kTopK),
                                size_t(copytail) * size_t(kTopK) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, 0));
                            tail_async_issued = true;
                        }
                        M5PF_TRY(cudaEventRecord(ev_counts_[counts_async_slot], 0));
                        counts_async_issued = true;
                    }
                    if (hp_dense_ && (hp_mask_ & 8)) {
                        dense_linear_hp(Mo.latent_down, xa, m,
                                        latent_in_ + size_t(off) * kLatent, 0);
                    } else {
                        convert_f32_to_f16(xa, xf, size_t(m) * kH);
                        gemm_hoisted(Mo.latent_down, L.latent_down16, xf, m,
                                     latent_in_ + size_t(off) * kLatent, 0);
                    }
                }
            }
            for (int off = 0; off < M; off += mb) {
                if (cancel && *cancel && (*cancel)()) throw M5PrefillCancelled();
                const int m = std::min(mb, M - off);
                float* streams_mb = streams_ + size_t(off) * 3 * kH;
                float* xa = work_;
                prof_mark(ProfCat::kOther);
                wide_read_rms_batch_kernel<<<m, 256>>>(streams_mb, L.hc_attn.read,
                                                       L.attn_norm, m, kH, eps, xa);
                if (L.is_gdn) {
                    gdn_chunk_mb(il, m, off, streams_mb);
                } else {
                    attention_chunk_mb(il, m, base_pos + off, streams_mb);
                }
                if (L.has_ffn && !L.is_moe) {
                    ffn_dense_mb(il, m, streams_mb);
                }
            }
            if (L.is_moe) {
                const PfMoe& Mo = L.moe;
                prof_mark(ProfCat::kMoeRouter);
                moe_prefix_kernel<<<1, 512>>>(counts_, offsets_, cursor_);
                moe_scatter_kernel<<<(M * kTopK + 255) / 256, 256>>>(
                    ids_, wts_, M * kTopK, cursor_, routes_);
                dbg_check("moe_scatter");
                prof_mark(ProfCat::kMoeExperts);
                const bool moe_time = std::getenv("M5PF_MOE_TIME") != nullptr;
                const auto moe_th0 = std::chrono::steady_clock::now();
                if (counts_async_issued) {
                    M5PF_TRY(cudaEventSynchronize(ev_counts_[counts_async_slot]));
                    std::memcpy(host_counts_.data(), h_counts_pin_[counts_async_slot],
                                size_t(kExperts) * sizeof(int32_t));
                } else {
                    M5PF_TRY(cudaMemcpy(host_counts_.data(), counts_, kExperts * 4,
                                        cudaMemcpyDeviceToHost));
                }
                dbg_moe_d2h_s_ =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - moe_th0)
                        .count();
                if (route_counts_.size() == layers_.size() * size_t(kExperts)) {
                    uint64_t* hist = route_counts_.data() + size_t(il) * kExperts;
                    for (int e = 0; e < kExperts; ++e)
                        hist[e] += static_cast<uint64_t>(host_counts_[size_t(e)]);
                }
                if (opts_.track_tail_routes && !tail_ring_.empty() &&
                    !tail_moe_slot_.empty() && il < int(tail_moe_slot_.size()) &&
                    tail_moe_slot_[size_t(il)] >= 0) {
                    const int mi = tail_moe_slot_[size_t(il)];
                    const int copytail = std::min(M, kM5TailWindow);
                    const int tok0 = base_pos + (M - copytail);
                    if (tail_async_issued) {
                        std::memcpy(tail_ids_buf_.data(), h_tail_ids_pin_,
                                    size_t(copytail) * size_t(kTopK) * sizeof(int32_t));
                    } else {
                        M5PF_TRY(cudaMemcpy(
                            tail_ids_buf_.data(),
                            ids_ + size_t(M - copytail) * size_t(kTopK),
                            size_t(copytail) * size_t(kTopK) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost));
                    }
                    for (int t = 0; t < copytail; ++t) {
                        const int pos = tok0 + t;
                        int slot = pos % kM5TailWindow;
                        if (slot < 0) slot += kM5TailWindow;
                        uint16_t* dst = tail_ring_.data() +
                                        size_t(slot) * size_t(tail_moe_elems_) +
                                        size_t(mi) * kTopK;
                        const int32_t* src =
                            tail_ids_buf_.data() + size_t(t) * size_t(kTopK);
                        for (int k = 0; k < kTopK; ++k) {
                            int e = int(src[k]);
                            if (e < 0 || e >= kExperts) e = 0;
                            dst[k] = uint16_t((il << 9) | e);
                        }
                    }
                }
                // Wave 6B: pre-stage routed host experts into the borrowed
                // prefetch buffer during this layer's attention/GDN compute
                // (already queued on stream 0 ahead of moe_prefix/scatter).
                if (pref_buf_ && pref_bytes_ > 0) moe_prefetch_layer(il, Mo, M);
                const auto mt0 = std::chrono::steady_clock::now();
                int n_light = 0, n_heavy = 0;
                const bool use_w1_exp = g_pf_async_exp && !hp_dense_;
                if (use_prefetch && pf_h > 0) {
                    moe_experts_prefetch(il, M, Mo, pf_base, pf_h, n_light, n_heavy);
                } else if (use_w1_exp) {
                    moe_experts_wave1(il, M, Mo, n_light, n_heavy);
                } else {
                auto expert_ptr = [&](int e, bool up) -> const uint8_t* {
                    const uint64_t eb = up ? Mo.up_bytes : Mo.dn_bytes;
                    if (e < Mo.cache_count)
                        return (up ? Mo.up_vram : Mo.dn_vram) + size_t(e) * eb;
                    if (il < int(vram_up_.size()) && !vram_up_[size_t(il)].empty()) {
                        const auto& tbl = up ? vram_up_[size_t(il)] : vram_dn_[size_t(il)];
                        if (e >= 0 && e < kExperts && tbl[size_t(e)])
                            return tbl[size_t(e)];
                    }
                    return (up ? Mo.up_host_dev : Mo.dn_host_dev) +
                           size_t(e - Mo.cache_count) * eb;
                };
                auto cost_of = [&](int e) -> double {
                    const double ne = double(host_counts_[size_t(e)]);
                    const bool cached = e < Mo.cache_count;
                    return cached ? (0.27 + 0.51 * ne / 80.0)
                                  : std::max(1.0, 0.68 * ne / 80.0);
                };
                static const int kHeavyThresh = []() {
                    const char* e = std::getenv("M5PF_HEAVY_THRESH");
                    return e ? std::atoi(e) : 256;
                }();
                std::vector<int> light, heavy;
                for (int e = 0; e < kExperts; ++e) {
                    const int nc = host_counts_[size_t(e)];
                    if (nc <= 0) continue;
                    if (nc >= kHeavyThresh || hp_dense_) heavy.push_back(e);
                    else light.push_back(e);
                }
                std::sort(heavy.begin(), heavy.end(), [&](int a, int b) {
                    if (host_counts_[size_t(a)] != host_counts_[size_t(b)])
                        return host_counts_[size_t(a)] > host_counts_[size_t(b)];
                    return a < b;
                });
                n_light = int(light.size());
                n_heavy = int(heavy.size());
                if (n_light > 0) {
                    std::vector<int> order = light;
                    std::sort(order.begin(), order.end(), [&](int a, int b) {
                        const double ca = cost_of(a), cb = cost_of(b);
                        if (ca != cb) return ca > cb;
                        return a < b;
                    });
                    const size_t nbz = static_cast<size_t>(nblocks_);
                    std::vector<std::vector<int32_t>> lists(nbz);
                    std::vector<double> load(nbz, 0.0);
                    std::vector<int> cap(nbz);
                    for (int b = 0; b < nblocks_; ++b)
                        cap[size_t(b)] =
                            b < n_light ? (n_light - 1 - b) / nblocks_ + 1 : 0;
                    for (int e : order) {
                        int best = -1;
                        for (int b = 0; b < nblocks_; ++b) {
                            if (int(lists[size_t(b)].size()) >= cap[size_t(b)]) continue;
                            if (best < 0 || load[size_t(b)] < load[size_t(best)]) best = b;
                        }
                        if (best < 0) throw std::runtime_error("expert schedule: no slot");
                        lists[size_t(best)].push_back(e);
                        load[size_t(best)] += cost_of(e);
                    }
                    for (int b = 0; b < nblocks_; ++b) {
                        int it = 0;
                        for (int32_t e : lists[size_t(b)]) {
                            host_sched_[size_t(b + it * nblocks_)] = e;
                            ++it;
                        }
                    }
                    M5PF_TRY(cudaMemcpy(expert_sched_, host_sched_.data(),
                                        size_t(n_light) * 4, cudaMemcpyHostToDevice));
                    moe_expert_launch(int(Mo.up_type), int(Mo.down_type), Mo.up_ptrs_dev,
                                      Mo.dn_ptrs_dev, Mo.up_rb, Mo.dn_rb, latent_in_,
                                      routes_, counts_, offsets_, expert_counter_,
                                      expert_sched_, n_light, M, xslots_, hslots_,
                                      edown_, nblocks_, 0);
                }
                if (!heavy.empty()) {
                    float* wf = work_;
                    uint16_t* act = reinterpret_cast<uint16_t*>(wf);
                    float* ybuf = wf + size_t(kHeavySlice) * (kLatent / 2);
                    uint16_t* hid = hslots_;
                    uint16_t* w_up = weight_f16_;
                    uint16_t* w_dn = w_up + size_t(kExpertHidden) * kLatent;
                    std::vector<int> offs(kExperts + 1, 0);
                    for (int e = 0; e < kExperts; ++e)
                        offs[size_t(e) + 1] = offs[size_t(e)] + host_counts_[size_t(e)];
                    for (int e : heavy) {
                        const int n_e = host_counts_[size_t(e)];
                        const int off = offs[size_t(e)];
                        const uint8_t* upP = expert_ptr(e, true);
                        const uint8_t* dnP = expert_ptr(e, false);
                        if (hp_dense_) {
                            uint16_t* w_up_lo = weight_f16_lo_;
                            uint16_t* w_dn_lo = w_up_lo + size_t(kExpertHidden) * kLatent;
                            dequant_expert_packed_split_launch(Mo.up_type, upP, Mo.up_N,
                                                               Mo.up_nb, Mo.up_nb * 256,
                                                               w_up, w_up_lo);
                            dequant_expert_packed_split_launch(Mo.down_type, dnP, Mo.dn_N,
                                                               Mo.dn_nb, Mo.dn_nb * 256,
                                                               w_dn, w_dn_lo);
                            float* act32 = wf;
                            float* ybuf32 = wf + size_t(kHeavySlice) * kLatent;
                            for (int p0 = 0; p0 < n_e; p0 += kHeavySlice) {
                                const int ns = std::min(kHeavySlice, n_e - p0);
                                moe_gather_act_f32_kernel<<<(ns * kLatent + 255) / 256, 256>>>(
                                    routes_, off + p0, ns, latent_in_, act32);
                                f16_gemm_split3_raw(w_up, w_up_lo, act32, ns, kLatent,
                                                    kExpertHidden, hidden_hp_, 3);
                                f16_gemm_split3_raw(w_dn, w_dn_lo, hidden_hp_, ns,
                                                    kExpertHidden, kLatent, ybuf32, 0);
                                moe_scatter_y_kernel<<<(ns * kLatent + 255) / 256, 256>>>(
                                    routes_, off + p0, ns, ybuf32, edown_);
                            }
                        } else {
                            dequant_expert_packed_launch(Mo.up_type, upP, Mo.up_N, Mo.up_nb,
                                                         Mo.up_nb * 256, w_up);
                            dequant_expert_packed_launch(Mo.down_type, dnP, Mo.dn_N, Mo.dn_nb,
                                                         Mo.dn_nb * 256, w_dn);
                            for (int p0 = 0; p0 < n_e; p0 += kHeavySlice) {
                                const int ns = std::min(kHeavySlice, n_e - p0);
                                moe_gather_act_kernel<<<(ns * kLatent + 255) / 256, 256>>>(
                                    routes_, off + p0, ns, latent_in_, act);
                                f16_gemm(w_up, kExpertHidden, act, ns, kLatent, hid, 2);
                                f16_gemm(w_dn, kLatent, hid, ns, kExpertHidden, ybuf, 0);
                                moe_scatter_y_kernel<<<(ns * kLatent + 255) / 256, 256>>>(
                                    routes_, off + p0, ns, ybuf, edown_);
                            }
                        }
                    }
                }
                }  // end !use_w1_exp fallback
                if (moe_time && !use_w1_exp) {
                    cudaDeviceSynchronize();
                    const double mt = std::chrono::duration<double>(
                                          std::chrono::steady_clock::now() - mt0)
                                          .count();
                    const double hb = double(512 - Mo.cache_count) *
                                      double(Mo.up_bytes + Mo.dn_bytes) * 1e-9;
                    int maxc = 0, n64 = 0, n128 = 0;
                    double sumc = 0;
                    for (int e = 0; e < kExperts; ++e) {
                        const int nc = host_counts_[size_t(e)];
                        maxc = std::max(maxc, nc);
                        sumc += nc;
                        if (nc >= 64) ++n64;
                        if (nc >= 128) ++n128;
                    }
                    std::printf("MOE_TIME layer=%d up=%u dn=%u cache=%d host_GB=%.3f "
                                "time=%.4f s eff=%.2f GB/s avg_ne=%.1f max_ne=%d "
                                "light=%d heavy=%d n64=%d n128=%d\n",
                                il, Mo.up_type, Mo.down_type, Mo.cache_count, hb, mt,
                                hb / mt, sumc / kExperts, maxc, n_light, n_heavy, n64,
                                n128);
                    std::fflush(stdout);
                }
                dbg_check("moe_experts");
                // Dequantize shared up/down + latent_up into weight scratch.
                uint16_t* w_sh_up = weight_f16_;
                uint16_t* w_sh_dn = w_sh_up + size_t(4096) * kH;
                uint16_t* w_lat_up = w_sh_dn + size_t(kH) * 4096;
                const bool hp_shexp = hp_dense_ && (hp_mask_ & 16);
                if (dense_pipe && il > 0)
                    M5PF_TRY(cudaStreamWaitEvent(0, ev_dense_late_ready_, 0));
                if (!hp_shexp) {
                    dequant_mat_to_f16(Mo.up_shexp.type, Mo.up_shexp.d, Mo.up_shexp.K,
                                       Mo.up_shexp.N, Mo.up_shexp.row_bytes, w_sh_up);
                    dequant_mat_to_f16(Mo.down_shexp.type, Mo.down_shexp.d, Mo.down_shexp.K,
                                       Mo.down_shexp.N, Mo.down_shexp.row_bytes, w_sh_dn);
                    dequant_mat_to_f16(Mo.latent_up.type, Mo.latent_up.d, Mo.latent_up.K,
                                       Mo.latent_up.N, Mo.latent_up.row_bytes, w_lat_up);
                }
                if (dense_pipe && il + 1 < int(layers_.size())) {
                    // Late region of layer il is dead once its dequant kernels
                    // are enqueued on stream 0; start layer il+1's late copies
                    // on stream_pre_ behind them.
                    M5PF_TRY(cudaEventRecord(ev_dense_late_free_, 0));
                    M5PF_TRY(cudaStreamWaitEvent(stream_pre_, ev_dense_late_free_, 0));
                    stage_layer_dense_part(il + 1, true, stream_pre_);
                    M5PF_TRY(cudaEventRecord(ev_dense_late_ready_, stream_pre_));
                }
                prof_mark(ProfCat::kDense);
                for (int off = 0; off < M; off += mb) {
                    const int m = std::min(mb, M - off);
                    float* streams_mb = streams_ + size_t(off) * 3 * kH;
                    float* xa = work_;
                    uint16_t* xf = reinterpret_cast<uint16_t*>(work_ + size_t(mb) * kH);
                    float* big = work_ + size_t(mb) * kWOffBig;
                    uint16_t* hidden = reinterpret_cast<uint16_t*>(big);
                    float* shared = big + size_t(mb) * (kExpertHidden / 2);
                    float* latent_acc = shared + size_t(mb) * kH;
                    prof_mark(ProfCat::kMoeShexp);
                    if (hp_shexp) {
                        float* hidden32 = big;
                        float* shared32 = hidden32 + size_t(m) * kExpertHidden;
                        float* latent32 = shared32 + size_t(m) * kH;
                        wide_read_rms_f32_batch_kernel<<<m, 256>>>(
                            streams_mb, L.hc_ffn.read, L.ffn_norm, m, kH, eps, xbuf_);
                        dense_linear_hp(Mo.up_shexp, xbuf_, m, hidden32, 3);
                        dense_linear_hp(Mo.down_shexp, hidden32, m, shared32, 0);
                        prof_mark(ProfCat::kDense);
                        moe_reduce_kernel<<<m, 256>>>(
                            edown_ + size_t(off) * kTopK * kLatent, latent32, m);
                        rmsnorm_batch_kernel<<<m, 256>>>(latent32, Mo.routed_norm, m, kLatent,
                                                         eps, latent32);
                        dense_linear_hp(Mo.latent_up, latent32, m, xa, 4, shared32);
                    } else {
                        wide_read_rms_to_f16_batch_kernel<<<m, 256>>>(
                            streams_mb, L.hc_ffn.read, L.ffn_norm, m, kH, eps, xf);
                        f16_gemm(w_sh_up, 4096, xf, m, kH, hidden, 2);
                        f16_gemm(w_sh_dn, 3072, hidden, m, kExpertHidden, shared, 0);
                        prof_mark(ProfCat::kDense);
                        moe_reduce_kernel<<<m, 256>>>(
                            edown_ + size_t(off) * kTopK * kLatent, latent_acc, m);
                        rmsnorm_batch_kernel<<<m, 256>>>(latent_acc, Mo.routed_norm, m,
                                                         kLatent, eps, latent_acc);
                        convert_f32_to_f16(latent_acc, xf, size_t(m) * kLatent);
                        f16_gemm(w_lat_up, 3072, xf, m, kLatent, xa, 4, shared);
                    }
                    wide_write(streams_mb, L.hc_ffn, xa, m);
                }
                dbg_check("ffn_moe");
            }
            if (debug_layers_) {
                if (std::getenv("M5PF_DBG_ALLTOK")) {
                    std::vector<float> hbuf(size_t(M) * 3 * kH);
                    cudaMemcpy(hbuf.data(), streams_, hbuf.size() * 4, cudaMemcpyDeviceToHost);
                    for (int tt = 0; tt < M; ++tt) {
                        double ss = 0.0;
                        const float* p = hbuf.data() + size_t(tt) * 3 * kH;
                        for (int i = 0; i < 3 * kH; ++i) ss += double(p[i]);
                        std::printf("PFA layer=%d t=%d sum=%.6f\n", il, tt, ss);
                    }
                    std::fflush(stdout);
                } else {
                    std::vector<float> hbuf(size_t(3) * kH);
                    cudaMemcpy(hbuf.data(), streams_ + size_t(M - 1) * 3 * kH,
                               size_t(3) * kH * 4, cudaMemcpyDeviceToHost);
                    double ss = 0.0;
                    for (float v : hbuf) ss += double(v);
                    std::printf("PF_LAYER layer=%d kind=%s ffn=%s streams_sum=%.6f\n", il,
                                L.is_gdn ? "gdn" : "attn",
                                L.has_ffn ? (L.is_moe ? "moe" : "dense") : "none", ss);
                }
                std::fflush(stdout);
            }
        }

        if (d_logits_last != nullptr) {
            prof_mark(ProfCat::kHead);
            final_hnorm_kernel<<<1, 256>>>(streams_ + size_t(M - 1) * 3 * kH, hc_head_read_,
                                           output_norm_, kH, eps, hnorm_);
            pf_quant_gemv_launch(output_.type, output_.d, output_.K, output_.N,
                                 output_.row_bytes, hnorm_, d_logits_last);
        }
        pos_ += M;
        prof_flush();
        prof_n_ = 0;
    }

    void forward_chunk(const uint32_t* tokens, int M, float* d_logits_last) {
        forward_chunk_full(tokens, M, d_logits_last);
    }
    void export_chunk_hidden_range(int M, int lo, int hi, float* host_out,
                                   const std::function<bool()>* cancel = nullptr) {
        if (lo < 0) lo = 0;
        if (hi > M) hi = M;
        if (hi <= lo) return;
        if (!hidden_rows_dev_)
            hidden_rows_dev_ = alloc_dev<float>(size_t(mb_) * kH);
        const float eps = model_->cfg.rms_eps;
        for (int off = lo; off < hi; off += mb_) {
            if (cancel && *cancel && (*cancel)()) throw M5PrefillCancelled();
            const int m = std::min(mb_, hi - off);
            wide_read_rms_batch_kernel<<<m, 256>>>(
                streams_ + size_t(off) * 3 * kH, hc_head_read_, output_norm_, m, kH, eps,
                hidden_rows_dev_);
            M5PF_TRY(cudaMemcpy(host_out + size_t(off - lo) * kH, hidden_rows_dev_,
                                size_t(m) * kH * 4, cudaMemcpyDeviceToHost));
        }
    }
    void export_chunk_hidden(int M, float* host_out,
                             const std::function<bool()>* cancel = nullptr) {
        export_chunk_hidden_range(M, 0, M, host_out, cancel);
    }
    void get_tail_route_counts_impl(std::vector<uint64_t>& out,
                                    int* tail_tokens) const {
        const size_t rd = layers_.size() * size_t(kExperts);
        out.assign(rd, 0);
        int tokens = 0;
        if (tail_ring_.empty() || tail_moe_elems_ <= 0 || tail_known_from_ < 0 ||
            pos_ <= tail_known_from_) {
            if (tail_tokens) *tail_tokens = 0;
            return;
        }
        int lo = std::max(tail_known_from_, pos_ - kM5TailWindow);
        if (lo < 0) lo = 0;
        int hi = std::min(pos_, max_ctx_);
        if (hi > lo) {
            tokens = hi - lo;
            for (int p = lo; p < hi; ++p) {
                const int slot = p % kM5TailWindow;
                const uint16_t* row =
                    tail_ring_.data() + size_t(slot) * size_t(tail_moe_elems_);
                for (int mi = 0; mi < tail_moe_layers_; ++mi) {
                    const uint16_t* e = row + size_t(mi) * kTopK;
                    for (int k = 0; k < kTopK; ++k) {
                        const uint32_t packed = e[k];
                        const uint32_t layer = packed >> 9;
                        if (layer >= layers_.size()) continue;
                        out[size_t(layer) * kExperts + (packed & 511u)] += 1;
                    }
                }
            }
        }
        if (tail_tokens) *tail_tokens = tokens;
    }
    void get_recent_route_counts_impl(int last_n, std::vector<uint64_t>& out,
                                      int* tail_tokens) const {
        const size_t rd = layers_.size() * size_t(kExperts);
        out.assign(rd, 0);
        int tokens = 0;
        if (last_n <= 0 || tail_ring_.empty() || tail_moe_elems_ <= 0 ||
            tail_known_from_ < 0 || pos_ <= tail_known_from_) {
            if (tail_tokens) *tail_tokens = 0;
            return;
        }
        const int hi = std::min(pos_, max_ctx_);
        int lo = std::max(tail_known_from_, pos_ - kM5TailWindow);
        lo = std::max(lo, hi - std::min(last_n, kM5TailWindow));
        if (lo < 0) lo = 0;
        if (hi > lo) {
            tokens = hi - lo;
            for (int p = lo; p < hi; ++p) {
                const int slot = p % kM5TailWindow;
                const uint16_t* row =
                    tail_ring_.data() + size_t(slot) * size_t(tail_moe_elems_);
                for (int mi = 0; mi < tail_moe_layers_; ++mi) {
                    const uint16_t* e = row + size_t(mi) * kTopK;
                    for (int k = 0; k < kTopK; ++k) {
                        const uint32_t packed = e[k];
                        const uint32_t layer = packed >> 9;
                        if (layer >= layers_.size()) continue;
                        out[size_t(layer) * kExperts + (packed & 511u)] += 1;
                    }
                }
            }
        }
        if (tail_tokens) *tail_tokens = tokens;
    }
    // hidden_tail_rows < 0: export all n hidden rows (prefill_with_hidden).
    // hidden_tail_rows >= 0: export only the last min(n, hidden_tail_rows)
    // rows (prefill_with_hidden_tail); the compute/logits/KV path is unchanged.
    void run_prefill(const uint32_t* tokens, int n, std::vector<float>* last_logits,
                     std::vector<float>* hidden_rows, const M5MmSpan* mm_spans = nullptr,
                     int n_mm_spans = 0, const std::function<bool()>* cancel = nullptr,
                     int hidden_tail_rows = -1) {
        if (n <= 0) return;
        if (pos_ + n > max_ctx_)
            throw std::runtime_error("M5Prefill::prefill: context overflow");
        if (cancel && *cancel && (*cancel)()) throw M5PrefillCancelled();
        const int want_hidden =
            hidden_rows ? (hidden_tail_rows < 0 ? n : std::min(n, hidden_tail_rows)) : 0;
        if (hidden_rows) hidden_rows->assign(size_t(want_hidden) * kH, 0.f);
        const int hidden_window_start = n - want_hidden;
        const int limit = chunk_limit_;
        const auto t0 = std::chrono::steady_clock::now();
        int done = 0;
        while (done < n) {
            if (cancel && *cancel && (*cancel)()) throw M5PrefillCancelled();
            const int rem = n - done;
            const int k = (rem + limit - 1) / limit;
            const int m = (rem + k - 1) / k;
            const bool last = (done + m == n);
            if (last && last_logits) {
                forward_chunk_full(tokens + done, m, logits_dev_, mm_spans, n_mm_spans,
                                   done, cancel);
                last_logits->resize(static_cast<size_t>(model_->cfg.vocab));
                M5PF_TRY(cudaMemcpy(last_logits->data(), logits_dev_,
                                    size_t(model_->cfg.vocab) * 4, cudaMemcpyDeviceToHost));
            } else {
                forward_chunk_full(tokens + done, m, nullptr, mm_spans, n_mm_spans, done,
                                   cancel);
            }
            if (want_hidden > 0) {
                const int g0 = done;
                const int g1 = done + m;
                const int lo_g = std::max(g0, hidden_window_start);
                const int hi_g = std::min(g1, n);
                if (lo_g < hi_g) {
                    const int lo = lo_g - g0;
                    const int hi = hi_g - g0;
                    const int dst_off = lo_g - hidden_window_start;
                    export_chunk_hidden_range(m, lo, hi,
                                              hidden_rows->data() + size_t(dst_off) * kH,
                                              cancel);
                }
            }
            done += m;
        }
        timings_.total_s +=
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        M5PF_TRY(cudaGetLastError());
    }

    // ---- k8v4rot host/device handoff (server --kv-mode k8v4rot) ----
    void export_kv_state_k8v4_impl(void* h_kv, void* h_idx, int nctx) {
        if (na_ <= 0) return;
        const int len = nctx < 0 ? max_ctx_ : std::min(nctx, max_ctx_);
        if (len <= 0) return;
        if (!kv16_)
            throw std::runtime_error(
                "M5Prefill::export_kv_state_k8v4 requires fp16 prefill KV");
        const int CH = 4096;
        ensure_k8v4_stage(size_t(CH));
        const size_t src_kv_stride = kv_layer_stride_bytes();
        const size_t src_idx_stride = idx_layer_stride_bytes();
        if (!kv_layer(0) || !idx_layer_v(0))
            throw std::runtime_error("M5Prefill::export_kv_state_k8v4: no KV state");
        const uint8_t* src_kv0 = static_cast<const uint8_t*>(kv_layer(0));
        const uint8_t* src_idx0 = static_cast<const uint8_t*>(idx_layer_v(0));
        const size_t host_kv_stride = size_t(max_ctx_) * size_t(kvrot::kKVRow);
        const size_t host_idx_stride = size_t(max_ctx_) * size_t(kvrot::kIdxRow);
        const size_t stage_kv_stride = size_t(CH) * size_t(kvrot::kKVRow);
        const size_t stage_idx_stride = size_t(CH) * size_t(kvrot::kIdxRow);
        int done = 0;
        while (done < len) {
            const int n = std::min(CH, len - done);
            const __half* skv = reinterpret_cast<const __half*>(
                src_kv0 + size_t(done) * 512 * sizeof(__half));
            const float* sidx = reinterpret_cast<const float*>(
                src_idx0 + size_t(done) * 128 * sizeof(float));
            dim3 grid{unsigned(n), unsigned(na_)};
            kvrot::state_convert_k8v4_kernel<<<grid, 64>>>(
                skv, sidx, k8v4_src_stage_, k8v4_idx_stage_, n,
                src_kv_stride / sizeof(__half), stage_kv_stride,
                src_idx_stride / sizeof(float), stage_idx_stride);
            M5PF_TRY(cudaGetLastError());
            for (int ai = 0; ai < na_; ++ai) {
                if (h_kv) {
                    M5PF_TRY(cudaMemcpyAsync(
                        static_cast<uint8_t*>(h_kv) + size_t(ai) * host_kv_stride +
                            size_t(done) * size_t(kvrot::kKVRow),
                        k8v4_src_stage_ + size_t(ai) * stage_kv_stride,
                        size_t(n) * size_t(kvrot::kKVRow), cudaMemcpyDeviceToHost, 0));
                }
                if (h_idx) {
                    M5PF_TRY(cudaMemcpyAsync(
                        static_cast<uint8_t*>(h_idx) + size_t(ai) * host_idx_stride +
                            size_t(done) * size_t(kvrot::kIdxRow),
                        k8v4_idx_stage_ + size_t(ai) * stage_idx_stride,
                        size_t(n) * size_t(kvrot::kIdxRow), cudaMemcpyDeviceToHost, 0));
                }
            }
            M5PF_TRY(cudaStreamSynchronize(0));
            done += n;
        }
    }

    void import_k8v4_impl(const void* h_kv, const void* h_idx, int nctx,
                          size_t host_kv_stride, size_t host_idx_stride) {
        if (na_ <= 0) return;
        const int len = nctx < 0 ? max_ctx_ : std::min(nctx, max_ctx_);
        if (len <= 0) return;
        if (!kv16_)
            throw std::runtime_error(
                "M5Prefill::import_kv_state_k8v4 requires fp16 prefill KV");
        if (arena_mode_) {
            if (len > arena_kv_rows_)
                throw std::runtime_error("M5Prefill arena KV capacity exceeded");
        } else {
            std::string kerr;
            if (!kv_vmm_->ensure_tokens(len, kerr)) throw std::runtime_error(kerr);
            if (!idx_vmm_->ensure_tokens(len, kerr)) throw std::runtime_error(kerr);
        }
        const int CH = 4096;
        ensure_k8v4_stage(size_t(CH));
        const size_t dst_kv_stride = kv_layer_stride_bytes();
        const size_t dst_idx_stride = idx_layer_stride_bytes();
        if (!kv_layer(0) || !idx_layer_v(0))
            throw std::runtime_error("M5Prefill::import_kv_state_k8v4: no KV state");
        uint8_t* dst_kv0 = static_cast<uint8_t*>(kv_layer(0));
        uint8_t* dst_idx0 = static_cast<uint8_t*>(idx_layer_v(0));
        const size_t stage_kv_stride = size_t(CH) * size_t(kvrot::kKVRow);
        const size_t stage_idx_stride = size_t(CH) * size_t(kvrot::kIdxRow);
        int done = 0;
        while (done < len) {
            const int n = std::min(CH, len - done);
            for (int ai = 0; ai < na_; ++ai) {
                if (h_kv) {
                    M5PF_TRY(cudaMemcpyAsync(
                        k8v4_src_stage_ + size_t(ai) * stage_kv_stride,
                        static_cast<const uint8_t*>(h_kv) + size_t(ai) * host_kv_stride +
                            size_t(done) * size_t(kvrot::kKVRow),
                        size_t(n) * size_t(kvrot::kKVRow), cudaMemcpyHostToDevice, 0));
                }
                if (h_idx) {
                    M5PF_TRY(cudaMemcpyAsync(
                        k8v4_idx_stage_ + size_t(ai) * stage_idx_stride,
                        static_cast<const uint8_t*>(h_idx) + size_t(ai) * host_idx_stride +
                            size_t(done) * size_t(kvrot::kIdxRow),
                        size_t(n) * size_t(kvrot::kIdxRow), cudaMemcpyHostToDevice, 0));
                }
            }
            __half* dkv = reinterpret_cast<__half*>(
                dst_kv0 + size_t(done) * 512 * sizeof(__half));
            float* didx = reinterpret_cast<float*>(
                dst_idx0 + size_t(done) * 128 * sizeof(float));
            dim3 grid{unsigned(n), unsigned(na_)};
            kvrot::state_expand_k8v4_kernel<<<grid, 64>>>(
                k8v4_src_stage_, k8v4_idx_stage_, dkv, didx, n,
                stage_kv_stride, stage_idx_stride,
                dst_kv_stride / sizeof(__half), dst_idx_stride / sizeof(float));
            M5PF_TRY(cudaGetLastError());
            M5PF_TRY(cudaStreamSynchronize(0));
            done += n;
        }
        kv_written_ = true;
    }
};

// ---------------------------------------------------------------------------
// Public M5Prefill methods
// ---------------------------------------------------------------------------
M5Prefill::M5Prefill() : impl_(new Impl) {}
M5Prefill::~M5Prefill() = default;

bool M5Prefill::init(const M5Model* model, const M5PrefillOptions& opts, std::string& err) {
    try {
        impl_->init(model, opts);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool M5Prefill::release_gpu(std::string& err) {
    try {
        impl_->release_gpu_impl();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool M5Prefill::reacquire_gpu(std::string& err) {
    try {
        impl_->reacquire_gpu_impl();
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool M5Prefill::gpu_acquired() const { return impl_->gpu_held_; }
bool M5Prefill::acquire_arena(void* base, size_t bytes, int max_chunk_tokens, int kv_rows,
                              std::string& err) {
    try {
        Impl& I = *impl_;
        if (I.gpu_held_ || I.arena_mode_) I.release_gpu_impl();
        if (!base || bytes == 0) {
            err = "M5Prefill::acquire_arena: null arena";
            return false;
        }
        if (!I.opts_.cache_dense_pinned) {
            err = "M5Prefill::acquire_arena requires cache_dense_pinned=true";
            return false;
        }
        I.arena_base_ = static_cast<uint8_t*>(base);
        I.arena_bytes_ = bytes;
        I.arena_cur_ = 0;
        I.arena_chunk_ = std::max(1, std::min(max_chunk_tokens, I.max_chunk_));
        I.arena_kv_rows_ = std::max(1, std::min(kv_rows, I.max_ctx_));
        I.arena_mode_ = true;
        I.upload_gpu();
        I.build_moe_ptrs();
        M5PF_TRY(cudaStreamSynchronize(0));
        I.gpu_held_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        Impl& I = *impl_;
        try {
            I.release_gpu_impl();
        } catch (...) {
        }
        I.arena_mode_ = false;
        I.arena_base_ = nullptr;
        I.arena_bytes_ = 0;
        I.arena_cur_ = 0;
        I.gpu_held_ = false;
        return false;
    }
}
void M5Prefill::release_arena() { impl_->release_gpu_impl(); }
bool M5Prefill::arena_active() const { return impl_->arena_mode_; }
size_t M5Prefill::arena_used_bytes() const { return impl_->arena_cur_; }
void M5Prefill::get_host_expert_sources(std::vector<M5HostExpertLayer>& out) const {
    Impl& I = *impl_;
    out.assign(I.layers_.size(), M5HostExpertLayer{});
    for (size_t il = 0; il < I.layers_.size(); ++il) {
        const PfLayer& L = I.layers_[il];
        if (!L.is_moe || !L.moe.up_host_dev || !L.moe.dn_host_dev) continue;
        out[il].up_dev = L.moe.up_host_dev;
        out[il].dn_dev = L.moe.dn_host_dev;
        out[il].up_bytes = L.moe.up_bytes;
        out[il].dn_bytes = L.moe.dn_bytes;
    }
}
void M5Prefill::set_expert_vram_tables(std::vector<std::vector<const uint8_t*>> up,
                                       std::vector<std::vector<const uint8_t*>> dn) {
    Impl& I = *impl_;
    I.vram_up_ = std::move(up);
    I.vram_dn_ = std::move(dn);
    ++I.vram_gen_;
}
void* M5Prefill::arena_reserve(size_t bytes) {
    Impl& I = *impl_;
    if (!I.arena_mode_ || bytes == 0) return nullptr;
    try {
        const size_t off = I.arena_alloc_bytes(bytes, 256);
        I.surv_scratch_ = I.arena_base_ + off;
        I.surv_scratch_bytes_ = bytes;
        return I.surv_scratch_;
    } catch (const std::exception&) {
        I.surv_scratch_ = nullptr;
        I.surv_scratch_bytes_ = 0;
        return nullptr;
    }
}
void* M5Prefill::arena_reserve_prefetch(size_t bytes) {
    Impl& I = *impl_;
    if (!I.arena_mode_ || bytes == 0) return nullptr;
    try {
        const size_t off = I.arena_alloc_bytes(bytes, 256);
        I.pref_buf_ = I.arena_base_ + off;
        I.pref_bytes_ = bytes;
        return I.pref_buf_;
    } catch (const std::exception&) {
        I.pref_buf_ = nullptr;
        I.pref_bytes_ = 0;
        return nullptr;
    }
}
size_t M5Prefill::recommend_survivor_scratch(
    const std::vector<std::vector<const uint8_t*>>& up,
    const std::vector<std::vector<const uint8_t*>>& dn) const {
    const Impl& I = *impl_;
    size_t best = 0;
    const size_t nl = std::min(I.layers_.size(), up.size());
    for (size_t l = 0; l < nl; ++l) {
        const PfLayer& L = I.layers_[l];
        if (!L.is_moe) continue;
        size_t cnt = 0;
        const size_t ne = std::min<size_t>(up[l].size(), kExperts);
        for (size_t e = 0; e < ne; ++e)
            if (up[l][e] && l < dn.size() && e < dn[l].size() && dn[l][e]) ++cnt;
        if (cnt == 0) continue;
        const size_t stride = (size_t(L.moe.up_bytes) + size_t(L.moe.dn_bytes) + 255) &
                              ~size_t(255);
        const size_t need = cnt * stride;
        if (need > best) best = need;
    }
    return best;
}
void M5Prefill::clear_expert_vram_tables() {
    Impl& I = *impl_;
    // No-op when no survivor tables were published, so the per-layer pointer
    // tables are not pointlessly rebuilt (and synchronously re-uploaded).
    if (I.vram_up_.empty() && I.vram_dn_.empty()) return;
    I.vram_up_.clear();
    I.vram_dn_.clear();
    ++I.vram_gen_;
}

void M5Prefill::reset() {
    Impl& I = *impl_;
    if (I.gdp_state_) {
        M5PF_TRY(cudaMemsetAsync(I.gdp_state_, 0,
                                 size_t(I.ng_) * kNG * kVD * kKD * sizeof(float), 0));
        M5PF_TRY(cudaMemsetAsync(I.conv_hist_, 0,
                                 size_t(I.ng_) * 3 * kConvCh * sizeof(float), 0));
        if (I.na_ > 0 && I.kv_written_ && I.kv_vmm_ && I.idx_vmm_) {
            std::string kerr;
            if (!I.kv_vmm_->zero_mapped(kerr) || !I.idx_vmm_->zero_mapped(kerr))
                throw std::runtime_error(kerr);
        }
        I.kv_written_ = false;
    }
    std::fill(I.route_counts_.begin(), I.route_counts_.end(), uint64_t(0));
    I.tail_known_from_ = -1;
    I.pos_ = 0;
}

void M5Prefill::get_route_counts(std::vector<uint64_t>& out) const {
    out = impl_->route_counts_;
}
const std::vector<uint64_t>& M5Prefill::route_counts() const {
    return impl_->route_counts_;
}
void M5Prefill::get_tail_route_counts(std::vector<uint64_t>& out,
                                      int* tail_tokens) const {
    impl_->get_tail_route_counts_impl(out, tail_tokens);
}

void M5Prefill::get_recent_route_counts(int last_n, std::vector<uint64_t>& out,
                                        int* tail_tokens) const {
    impl_->get_recent_route_counts_impl(last_n, out, tail_tokens);
}

void M5Prefill::forward_chunk(const uint32_t* tokens, int n, float* d_logits_last) {
    impl_->forward_chunk(tokens, n, d_logits_last);
}

void M5Prefill::prefill(const uint32_t* tokens, int n, std::vector<float>* last_logits,
                        const std::vector<M5MmSpan>& mm_spans,
                        const std::function<bool()>* cancel) {
    impl_->run_prefill(tokens, n, last_logits, nullptr, mm_spans.data(),
                       int(mm_spans.size()), cancel);
}

void M5Prefill::prefill_with_hidden(const uint32_t* tokens, int n,
                                    std::vector<float>* last_logits,
                                    std::vector<float>* hidden_rows,
                                    const std::vector<M5MmSpan>& mm_spans,
                                    const std::function<bool()>* cancel) {
    impl_->run_prefill(tokens, n, last_logits, hidden_rows, mm_spans.data(),
                       int(mm_spans.size()), cancel, -1);
}

void M5Prefill::prefill_with_hidden_tail(const uint32_t* tokens, int n,
                                         std::vector<float>* last_logits,
                                         std::vector<float>* hidden_rows, int tail_rows,
                                         const std::vector<M5MmSpan>& mm_spans,
                                         const std::function<bool()>* cancel) {
    impl_->run_prefill(tokens, n, last_logits, hidden_rows, mm_spans.data(),
                       int(mm_spans.size()), cancel, tail_rows);
}

int M5Prefill::position() const { return impl_->pos_; }
void M5Prefill::set_position(int p) {
    impl_->pos_ = p;
    impl_->tail_known_from_ = -1;
}
int M5Prefill::n_gdp_layers() const { return impl_->ng_; }
int M5Prefill::n_attn_layers() const { return impl_->na_; }
int M5Prefill::max_ctx() const { return impl_->max_ctx_; }
float* M5Prefill::gdp_state() { return impl_->gdp_state_; }
float* M5Prefill::conv_hist() { return impl_->conv_hist_; }
void M5Prefill::export_kv_state(void* h_kv, void* h_idx, int nctx) {
    Impl& I = *impl_;
    if (I.na_ <= 0 || (!I.kv_vmm_ && !I.kv_arena_base_)) return;
    if (!I.idx_vmm_ && !I.idx_arena_base_) return;
    const int len = nctx < 0 ? I.max_ctx_ : std::min(nctx, I.max_ctx_);
    if (len <= 0) return;
    const size_t kv_stride = size_t(I.max_ctx_) * I.kv_row_bytes();
    const size_t idx_stride = size_t(I.max_ctx_) * I.idx_row_bytes();
    if (I.kv_arena_base_) {
        const size_t row = I.kv_row_bytes();
        const size_t lstride = I.kv_arena_layer_stride_;
        for (int ai = 0; ai < I.na_; ++ai) {
            if (h_kv)
                M5PF_TRY(cudaMemcpyAsync(
                    static_cast<uint8_t*>(h_kv) + size_t(ai) * kv_stride,
                    I.kv_arena_base_ + size_t(ai) * lstride, size_t(len) * row,
                    cudaMemcpyDeviceToHost, 0));
            if (h_idx)
                M5PF_TRY(cudaMemcpyAsync(
                    static_cast<uint8_t*>(h_idx) + size_t(ai) * idx_stride,
                    I.idx_arena_base_ + size_t(ai) * I.idx_arena_layer_stride_,
                    size_t(len) * I.idx_row_bytes(), cudaMemcpyDeviceToHost, 0));
        }
        M5PF_TRY(cudaStreamSynchronize(0));
        return;
    }
    std::string kerr;
    if (h_kv && !I.kv_vmm_->copy_out_layers(h_kv, kv_stride, len, kerr))
        throw std::runtime_error(kerr);
    if (h_idx && !I.idx_vmm_->copy_out_layers(h_idx, idx_stride, len, kerr))
        throw std::runtime_error(kerr);
}
void M5Prefill::import_kv_state(const void* h_kv, const void* h_idx, int nctx) {
    Impl& I = *impl_;
    if (I.na_ <= 0 || (!I.kv_vmm_ && !I.kv_arena_base_)) return;
    const int len = nctx < 0 ? I.max_ctx_ : std::min(nctx, I.max_ctx_);
    if (len <= 0) return;
    const size_t kv_stride = size_t(I.max_ctx_) * I.kv_row_bytes();
    const size_t idx_stride = size_t(I.max_ctx_) * I.idx_row_bytes();
    if (I.kv_arena_base_) {
        if (len > I.arena_kv_rows_)
            throw std::runtime_error("M5Prefill arena KV capacity exceeded");
        for (int ai = 0; ai < I.na_; ++ai) {
            if (h_kv)
                M5PF_TRY(cudaMemcpyAsync(
                    I.kv_arena_base_ + size_t(ai) * I.kv_arena_layer_stride_,
                    static_cast<const uint8_t*>(h_kv) + size_t(ai) * kv_stride,
                    size_t(len) * I.kv_row_bytes(), cudaMemcpyHostToDevice, 0));
            if (h_idx)
                M5PF_TRY(cudaMemcpyAsync(
                    I.idx_arena_base_ + size_t(ai) * I.idx_arena_layer_stride_,
                    static_cast<const uint8_t*>(h_idx) + size_t(ai) * idx_stride,
                    size_t(len) * I.idx_row_bytes(), cudaMemcpyHostToDevice, 0));
        }
        M5PF_TRY(cudaStreamSynchronize(0));
        I.kv_written_ = true;
        return;
    }
    std::string kerr;
    if (h_kv && !I.kv_vmm_->copy_in_layers(h_kv, kv_stride, len, kerr))
        throw std::runtime_error(kerr);
    if (h_idx && !I.idx_vmm_->copy_in_layers(h_idx, idx_stride, len, kerr))
        throw std::runtime_error(kerr);
    I.kv_written_ = true;
}
void M5Prefill::import_kv_compact(const void* h_kv, const void* h_idx, int nctx,
                                  size_t kv_src_layer_stride_bytes,
                                  size_t idx_src_layer_stride_bytes) {
    Impl& I = *impl_;
    if (I.na_ <= 0 || (!I.kv_vmm_ && !I.kv_arena_base_)) return;
    const int len = nctx < 0 ? I.max_ctx_ : std::min(nctx, I.max_ctx_);
    if (len <= 0) return;
    if (I.kv_arena_base_) {
        if (len > I.arena_kv_rows_)
            throw std::runtime_error("M5Prefill arena KV capacity exceeded");
        for (int ai = 0; ai < I.na_; ++ai) {
            if (h_kv)
                M5PF_TRY(cudaMemcpyAsync(
                    I.kv_arena_base_ + size_t(ai) * I.kv_arena_layer_stride_,
                    static_cast<const uint8_t*>(h_kv) +
                        size_t(ai) * kv_src_layer_stride_bytes,
                    size_t(len) * I.kv_row_bytes(), cudaMemcpyHostToDevice, 0));
            if (h_idx)
                M5PF_TRY(cudaMemcpyAsync(
                    I.idx_arena_base_ + size_t(ai) * I.idx_arena_layer_stride_,
                    static_cast<const uint8_t*>(h_idx) +
                        size_t(ai) * idx_src_layer_stride_bytes,
                    size_t(len) * I.idx_row_bytes(), cudaMemcpyHostToDevice, 0));
        }
        M5PF_TRY(cudaStreamSynchronize(0));
        I.kv_written_ = true;
        return;
    }
    std::string kerr;
    if (h_kv && !I.kv_vmm_->copy_in_layers(h_kv, kv_src_layer_stride_bytes, len, kerr))
        throw std::runtime_error(kerr);
    if (h_idx && !I.idx_vmm_->copy_in_layers(h_idx, idx_src_layer_stride_bytes, len,
                                             kerr))
        throw std::runtime_error(kerr);
    I.kv_written_ = true;
}
void M5Prefill::export_kv_state_k8v4(void* h_kv, void* h_idx, int nctx) {
    impl_->export_kv_state_k8v4_impl(h_kv, h_idx, nctx);
}
void M5Prefill::import_kv_state_k8v4(const void* h_kv, const void* h_idx, int nctx) {
    Impl& I = *impl_;
    if (I.na_ <= 0 || (!I.kv_vmm_ && !I.kv_arena_base_)) return;
    if (!I.idx_vmm_ && !I.idx_arena_base_) return;
    if (nctx < 0) nctx = I.max_ctx_;
    I.import_k8v4_impl(h_kv, h_idx, nctx,
                       size_t(I.max_ctx_) * size_t(kvrot::kKVRow),
                       size_t(I.max_ctx_) * size_t(kvrot::kIdxRow));
}
void M5Prefill::import_kv_compact_k8v4(const void* h_kv, const void* h_idx, int nctx,
                                       size_t kv_src_layer_stride_bytes,
                                       size_t idx_src_layer_stride_bytes) {
    Impl& I = *impl_;
    if (I.na_ <= 0 || (!I.kv_vmm_ && !I.kv_arena_base_)) return;
    if (!I.idx_vmm_ && !I.idx_arena_base_) return;
    if (nctx < 0) nctx = I.max_ctx_;
    I.import_k8v4_impl(h_kv, h_idx, nctx, kv_src_layer_stride_bytes,
                       idx_src_layer_stride_bytes);
}
const void* M5Prefill::kv_device_layer(int ai) const {
    const Impl& I = *impl_;
    return I.kv_layer(ai);
}
const void* M5Prefill::idx_device_layer(int ai) const {
    const Impl& I = *impl_;
    return I.idx_layer_v(ai);
}
size_t M5Prefill::kv_device_layer_stride_bytes() const {
    return impl_->kv_layer_stride_bytes();
}
size_t M5Prefill::idx_device_layer_stride_bytes() const {
    return impl_->idx_layer_stride_bytes();
}
int M5Prefill::idx_row_bytes() const { return int(impl_->idx_row_bytes()); }
bool M5Prefill::kv_is_fp16() const { return impl_->kv16_; }
const M5PrefillTimings& M5Prefill::timings() const { return impl_->timings_; }
void M5Prefill::reset_timings() { impl_->timings_ = M5PrefillTimings{}; }

std::string M5Prefill::stats() const {
    const Impl& I = *impl_;
    char buf[1024];
    std::snprintf(buf, sizeof(buf),
                  "m5prefill: max_ctx=%d max_chunk=%d chunk_lim=%d mb=%d kv=%s "
                  "cache_GB=%.2f pinned_host_GB=%.2f expert_total_GB=%.2f sms=%d",
                  I.max_ctx_, I.max_chunk_, I.chunk_limit_, I.mb_, I.kv16_ ? "f16" : "f32",
                  double(I.vram_cache_bytes_) / 1e9, double(I.pinned_bytes_) / 1e9,
                  double(I.expert_total_bytes_) / 1e9, I.nblocks_);
    std::string s = buf;
    for (int il = 0; il < int(I.layers_.size()); ++il) {
        if (!I.layers_[size_t(il)].is_moe) continue;
        std::snprintf(buf, sizeof(buf), " L%d:%d", il, I.layers_[size_t(il)].moe.cache_count);
        s += buf;
    }
    return s;
}

}  // namespace m5
