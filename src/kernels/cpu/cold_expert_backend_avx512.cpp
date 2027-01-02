// Phase 8F: AVX-512 F/BW/VL/DQ/VNNI cold-expert backend.
// This translation unit is compiled baseline (AVX2+FMA+F16C); the
// #pragma GCC target region below enables AVX-512 only for the kernels in
// this file, which are reachable solely through cold::backend_select() after
// runtime CPUID detection (Q4_CPU_ISA=auto|avx512|avx2|scalar).

#include "kernels/cpu/cold_expert_kernels.h"

#include "common/half.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")

namespace q4 {
namespace cold {
// Distinct namespace so every AVX-512-tagged symbol is identifiable in objdump.
namespace avx512_impl {

constexpr float kHadScale = 0.08838834764831845f;
constexpr size_t kMatElems = 2048ull * 512ull;            // 1,048,576
constexpr size_t kInt8WeightBytes = 3ull * kMatElems;     // 3,145,728 B per expert
constexpr size_t kInt8MetaPerMatrix = kMatElems / 128;    // 8192
constexpr size_t kInt8MetaPerExpert = 3 * kInt8MetaPerMatrix;  // 24576

// ---------------------------------------------------------------------------
// Exact EXL3 mul1 decode + normalized FWHT128 in AVX-512.
// ---------------------------------------------------------------------------
static inline __m512 load_half16_as_float(const uint16_t* h) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h));
    return _mm512_cvtph_ps(raw);
}

// Decode 16 16-bit trellis states to 16 exact FP16-rounded mul1 floats.
// num = b*887 - 452608 == (1024+b)*887 - 1360896; |num| < 2^20 exact in f32;
// * 2^-17 exact; cvtps_ph/cvtph_ps reproduces the hardware half FMA rounding.
static inline __m512 decode16_mul1(__m512i st) {
    const __m512i mul = _mm512_set1_epi32(0x83DCD12D);
    const __m512i p = _mm512_mullo_epi32(st, mul);
    const __m512i ones = _mm512_set1_epi32(0x01010101);
    const __m512i zero = _mm512_setzero_si512();
    const __m512i b = _mm512_dpbusd_epi32(zero, p, ones);
    const __m512i num = _mm512_sub_epi32(_mm512_mullo_epi32(b, _mm512_set1_epi32(887)),
                                         _mm512_set1_epi32(452608));
    __m512 f = _mm512_cvtepi32_ps(num);
    f = _mm512_mul_ps(f, _mm512_set1_ps(1.0f / 131072.0f));
    const __m256i h = _mm512_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm512_cvtph_ps(h);
}

alignas(64) static const int32_t kIdxXor1[16] = {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14};
alignas(64) static const int32_t kIdxXor2[16] = {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13};
alignas(64) static const int32_t kIdxXor4[16] = {4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11};
alignas(64) static const int32_t kIdxXor8[16] = {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7};

// In-place normalized 128-point Sylvester FWHT on 8 zmm registers.
static inline void fwht128_avx512(float* v) {
    __m512 z[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) z[k] = _mm512_loadu_ps(v + 16 * k);
    const __m512i idx[4] = {_mm512_load_si512(kIdxXor1), _mm512_load_si512(kIdxXor2),
                            _mm512_load_si512(kIdxXor4), _mm512_load_si512(kIdxXor8)};
    const __mmask16 masks[4] = {__mmask16(0xAAAA), __mmask16(0xCCCC),
                                __mmask16(0xF0F0), __mmask16(0xFF00)};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const __m512 p = _mm512_permutexvar_ps(idx[s], z[k]);
            const __m512 sum = _mm512_add_ps(z[k], p);
            const __m512 dif = _mm512_sub_ps(p, z[k]);
            z[k] = _mm512_mask_blend_ps(masks[s], sum, dif);
        }
    }
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        const int step = 1 << b;
#pragma unroll
        for (int base = 0; base < 8; base += 2 * step) {
#pragma unroll
            for (int i = 0; i < step; ++i) {
                const __m512 a = z[base + i];
                const __m512 c = z[base + i + step];
                z[base + i] = _mm512_add_ps(a, c);
                z[base + i + step] = _mm512_sub_ps(a, c);
            }
        }
    }
    const __m512 scale = _mm512_set1_ps(kHadScale);
#pragma unroll
    for (int k = 0; k < 8; ++k) _mm512_storeu_ps(v + 16 * k, _mm512_mul_ps(z[k], scale));
}

// out = H128(x * suh) per 128-block.
static void rotate_suh_fwht128(const float* x, const uint16_t* suh, int I, float* out) {
    for (int b = 0; b < I; b += 128) {
        for (int k = 0; k < 128; k += 16) {
            const __m512 xv = _mm512_loadu_ps(x + b + k);
            const __m512 sv = load_half16_as_float(suh + b + k);
            _mm512_storeu_ps(out + b + k, _mm512_mul_ps(xv, sv));
        }
        fwht128_avx512(out + b);
    }
}

// W7B: same rotation from IEEE binary16 x (FP16 x_host transfer).
static void rotate_suh_fwht128_f16(const uint16_t* x, const uint16_t* suh, int I,
                                   float* out) {
    for (int b = 0; b < I; b += 128) {
        for (int k = 0; k < 128; k += 16) {
            const __m512 xv = load_half16_as_float(x + b + k);
            const __m512 sv = load_half16_as_float(suh + b + k);
            _mm512_storeu_ps(out + b + k, _mm512_mul_ps(xv, sv));
        }
        fwht128_avx512(out + b);
    }
}

// y = svh * H128(y) per 128-block, in place.
static void scale_svh_fwht128(float* y, int O, const uint16_t* svh) {
    for (int b = 0; b < O; b += 128) {
        fwht128_avx512(y + b);
        for (int k = 0; k < 128; k += 16) {
            const __m512 yv = _mm512_loadu_ps(y + b + k);
            const __m512 sv = load_half16_as_float(svh + b + k);
            _mm512_storeu_ps(y + b + k, _mm512_mul_ps(yv, sv));
        }
    }
}

// Quantize one token's I-float input into the INT8-VNNI offset-binary layout:
// per-128-block u8 = clamp(round(x / s), -127, 127) + 128 with s = max|x|/127.
// Writes I bytes to act and I/128 fp32 block scales to sx. Bit-identical to
// the inline quantization previously performed inside int8_linear_range_m.
static void quantize_act_to_buf(const float* x, int I, uint8_t* act, float* sx) {
    const __m512i vlo = _mm512_set1_epi32(-127);
    const __m512i vhi = _mm512_set1_epi32(127);
    const __m512i voff = _mm512_set1_epi32(128);
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    const int NB = I / 128;
    for (int b = 0; b < NB; ++b) {
        const float* xb = x + b * 128;
        __m512 vmax = _mm512_setzero_ps();
        for (int k = 0; k < 128; k += 16) {
            const __m512 v = _mm512_loadu_ps(xb + k);
            vmax = _mm512_max_ps(vmax,
                _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), absmask)));
        }
        float mx = _mm512_reduce_max_ps(vmax);
        if (mx < 1e-30f) mx = 1e-30f;
        sx[b] = mx / 127.0f;
        const __m512 vinv = _mm512_set1_ps(127.0f / mx);
        uint8_t* dst = act + size_t(b) * 128;
        for (int k = 0; k < 128; k += 16) {
            __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(xb + k), vinv));
            q = _mm512_min_epi32(_mm512_max_epi32(q, vlo), vhi);
            q = _mm512_add_epi32(q, voff);
            const __m128i bytes = _mm512_cvtepi32_epi8(q);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + k), bytes);
        }
    }
}
// Constant permutations / shifts for the 16x16 tile decode.
// Word L = 4*q + s; lanes 0..7 select column q, lanes 8..15 column q+8.
alignas(64) static const int32_t kPermCur[4][16] = {
    {0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28},
    {1, 5, 9, 13, 17, 21, 25, 29, 1, 5, 9, 13, 17, 21, 25, 29},
    {2, 6, 10, 14, 18, 22, 26, 30, 2, 6, 10, 14, 18, 22, 26, 30},
    {3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27, 31},
};
alignas(64) static const int32_t kPermPrev[4][16] = {
    {31, 3, 7, 11, 15, 19, 23, 27, 31, 3, 7, 11, 15, 19, 23, 27},
    {0, 4, 8, 12, 16, 20, 24, 28, 0, 4, 8, 12, 16, 20, 24, 28},
    {1, 5, 9, 13, 17, 21, 25, 29, 1, 5, 9, 13, 17, 21, 25, 29},
    {2, 6, 10, 14, 18, 22, 26, 30, 2, 6, 10, 14, 18, 22, 26, 30},
};
// For row group j=0..3: low 8 lanes use shift (28-4j), high 8 use (12-4j).
alignas(64) static const int32_t kSh[4][16] = {
    {28, 28, 28, 28, 28, 28, 28, 28, 12, 12, 12, 12, 12, 12, 12, 12},
    {24, 24, 24, 24, 24, 24, 24, 24, 8, 8, 8, 8, 8, 8, 8, 8},
    {20, 20, 20, 20, 20, 20, 20, 20, 4, 4, 4, 4, 4, 4, 4, 4},
    {16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0},
};
alignas(64) static const int32_t kShl[4][16] = {
    {4, 4, 4, 4, 4, 4, 4, 4, 20, 20, 20, 20, 20, 20, 20, 20},
    {8, 8, 8, 8, 8, 8, 8, 8, 24, 24, 24, 24, 24, 24, 24, 24},
    {12, 12, 12, 12, 12, 12, 12, 12, 28, 28, 28, 28, 28, 28, 28, 28},
    {16, 16, 16, 16, 16, 16, 16, 16, 32, 32, 32, 32, 32, 32, 32, 32},
};

// ---------------------------------------------------------------------------
// Direct vectorized EXL3 linear: y[M][O] += W[O][I] * x[M][I] for M tokens,
// decoding each 128 B tile once and reusing it across all M tokens.
// ---------------------------------------------------------------------------
template <int M>
static void direct_linear_m(const uint32_t* __restrict__ trellis, int I, int O,
                            const float* const* __restrict__ xr,
                            float* const* __restrict__ yr) {
    const int TI = I / 16, TO = O / 16;
#pragma unroll
    for (int m = 0; m < M; ++m) std::memset(yr[m], 0, size_t(O) * sizeof(float));
    const __m512i mask16 = _mm512_set1_epi32(0xFFFF);
    for (int ta = 0; ta < TI; ++ta) {
        for (int tb = 0; tb < TO; ++tb) {
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            const __m512i t0 = _mm512_loadu_si512(tp);
            const __m512i t1 = _mm512_loadu_si512(tp + 16);
            __m512 acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const __m512i cur = _mm512_permutex2var_epi32(
                    t0, _mm512_load_si512(kPermCur[s]), t1);
                const __m512i prev = _mm512_permutex2var_epi32(
                    t0, _mm512_load_si512(kPermPrev[s]), t1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __m512i st = _mm512_and_si512(
                        _mm512_or_si512(_mm512_srlv_epi32(cur, _mm512_load_si512(kSh[j])),
                                        _mm512_sllv_epi32(prev, _mm512_load_si512(kShl[j]))),
                        mask16);
                    const __m512 w = decode16_mul1(st);
                    const int row = 16 * ta + 2 * s + (j & 1) + ((j >> 1) ? 8 : 0);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        acc[m] = _mm512_fmadd_ps(w, _mm512_set1_ps(xr[m][row]), acc[m]);
                    }
                }
            }
            const int col = 16 * tb;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const __m512 yv = _mm512_loadu_ps(yr[m] + col);
                _mm512_storeu_ps(yr[m] + col, _mm512_add_ps(yv, acc[m]));
            }
        }
    }
}

static void direct_linear_dispatch(const uint32_t* tr, int I, int O, int M,
                                   const float* const* xr, float* const* yr) {
    switch (M) {
        case 1: direct_linear_m<1>(tr, I, O, xr, yr); break;
        case 2: direct_linear_m<2>(tr, I, O, xr, yr); break;
        case 3: direct_linear_m<3>(tr, I, O, xr, yr); break;
        case 4: direct_linear_m<4>(tr, I, O, xr, yr); break;
        case 5: direct_linear_m<5>(tr, I, O, xr, yr); break;
        case 6: direct_linear_m<6>(tr, I, O, xr, yr); break;
        case 7: direct_linear_m<7>(tr, I, O, xr, yr); break;
        case 8: direct_linear_m<8>(tr, I, O, xr, yr); break;
        default: break;
    }
}
// ---------------------------------------------------------------------------
// Pre-decoded INT8-VNNI (vpdpbusd) with per-128-element blocks.
// Weights are quantized per (output row, 128-input block) using a symmetric
// fp16 scale s_w = max|w|/127 and packed as
//   [O/16][I/128][32 chunks][16 lanes (output row in group)][4 k bytes]
// so one vpdpbusd accumulates 16 output rows with no horizontal reduction.
// Activations are quantized per (token, 128-block) with fp32 offset-binary
// u8 = clamp(round(x / s_x), -127, 127) + 128, s_x = max|x|/127. The +128
// zero point is removed with per-(row, block) int16 row sums:
//   dot_block = sum(q * u8) - 128 * sum_block(q).
// Block dot products are scaled by s_w[o,b] * s_x[m,b] and summed in fp32.
// ---------------------------------------------------------------------------
// P5L-1: hoisted-quantization linear used by split prefill/decode: act and sx
// were computed once per unique cold (job, projection) instead of per subtask.
// act holds M rows of I offset-binary uint8 bytes; sx has stride 16 per token.
// P5L-1: tied-destination VNNI dot product. GCC's _mm512_dpbusd_epi32
// intrinsic models an out-of-place result, so with M accumulators live it
// rotates/copies/spills zmm registers every c step. The "+v" tying operand
// keeps the accumulator in place (identical vpdpbusd operation, bit-exact).
static inline __m512i dpbusd_u8s8(__m512i acc, __m512i wv, __m512i ab) {
    asm("vpdpbusd %1, %2, %0" : "+v"(acc) : "v"(wv), "v"(ab));
    return acc;
}

template <int M>
static void int8_linear_range_q_m(const int8_t* __restrict__ W,
                                  const int16_t* __restrict__ rowsum,
                                  const uint16_t* __restrict__ wscale, int I,
                                  int og_begin, int og_count,
                                  const uint8_t* __restrict__ act,
                                  const float* __restrict__ sx,
                                  float* const* __restrict__ yr) {
    const int NB = I / 128;
    for (int og = 0; og < og_count; ++og) {
        const int ogg = og_begin + og;
        const int8_t* wbase = W + size_t(ogg) * NB * 32 * 64;
        const uint16_t* sbase = wscale + size_t(ogg) * NB * 16;
        const int16_t* rbase = rowsum + size_t(ogg) * NB * 16;
        __m512 outv[M];
#pragma unroll
        for (int m = 0; m < M; ++m) outv[m] = _mm512_setzero_ps();
        for (int b = 0; b < NB; ++b) {
            const int8_t* wb = wbase + size_t(b) * 32 * 64;
            __m512i acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_si512();
#pragma unroll 8
            for (int c = 0; c < 32; ++c) {
                const __m512i wv = _mm512_loadu_si512(wb + size_t(c) * 64);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    int32_t ab;
                    std::memcpy(&ab, act + size_t(m) * I + size_t(b) * 128 + c * 4, 4);
                    acc[m] = dpbusd_u8s8(acc[m], wv, _mm512_set1_epi32(ab));
                }
            }
            const __m512 sw = _mm512_cvtph_ps(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sbase + size_t(b) * 16)));
            const __m512i rs = _mm512_cvtepi16_epi32(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(rbase + size_t(b) * 16)));
            const __m512i rs128 = _mm512_slli_epi32(rs, 7);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const __m512i comp = _mm512_sub_epi32(acc[m], rs128);
                const __m512 f = _mm512_cvtepi32_ps(comp);
                const __m512 sc = _mm512_mul_ps(sw, _mm512_set1_ps(sx[size_t(m) * 16 + b]));
                outv[m] = _mm512_fmadd_ps(f, sc, outv[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            _mm512_storeu_ps(yr[m] + size_t(og) * 16, outv[m]);
        }
    }
}

template <int M>
static void int8_linear_range_m(const int8_t* __restrict__ W,
                                const int16_t* __restrict__ rowsum,
                                const uint16_t* __restrict__ wscale, int I,
                                int og_begin, int og_count,
                                const float* const* __restrict__ xr,
                                float* const* __restrict__ yr,
                                uint8_t* __restrict__ act, float sx[M][16]) {
    for (int m = 0; m < M; ++m) {
        quantize_act_to_buf(xr[m], I, act + size_t(m) * I, sx[m]);
    }
    int8_linear_range_q_m<M>(W, rowsum, wscale, I, og_begin, og_count, act, &sx[0][0], yr);
}

// P5L-1: wide batch (M=9..16). Keeps all M int32 block accumulators in zmm
// and carries the fp32 block-scaled outputs in the caller's yr buffer (L1
// resident: 16 tokens x 16 floats per output group), so 2*M accumulators do
// not exceed the 32-zmm AVX-512 budget (0 spills) while each weight matrix is
// read once per up-to-16 tokens. Per-token accumulation order is identical to
// int8_linear_range_m (same b order, same fma) => bit-exact.
template <int M, int I>
static void int8_linear_range_wide_m(const int8_t* __restrict__ W,
                                     const int16_t* __restrict__ rowsum,
                                     const uint16_t* __restrict__ wscale,
                                     int og_begin, int og_count,
                                     const float* const* __restrict__ xr,
                                     float* const* __restrict__ yr,
                                     uint8_t* __restrict__ act, float sx[M][16]) {
    constexpr int NB = I / 128;
    for (int m = 0; m < M; ++m) {
        quantize_act_to_buf(xr[m], I, act + size_t(m) * I, sx[m]);
    }
    const __m512 z = _mm512_setzero_ps();
    for (int og = 0; og < og_count; ++og) {
        const int ogg = og_begin + og;
        const int8_t* wbase = W + size_t(ogg) * NB * 32 * 64;
        const uint16_t* sbase = wscale + size_t(ogg) * NB * 16;
        const int16_t* rbase = rowsum + size_t(ogg) * NB * 16;
#pragma unroll
        for (int m = 0; m < M; ++m) _mm512_storeu_ps(yr[m] + size_t(og) * 16, z);
        for (int b = 0; b < NB; ++b) {
            const int8_t* wb = wbase + size_t(b) * 32 * 64;
            __m512i acc[M];
#pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_si512();
#pragma unroll 4
            for (int c = 0; c < 32; ++c) {
                const __m512i wv = _mm512_loadu_si512(wb + size_t(c) * 64);
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    int32_t ab;
                    std::memcpy(&ab, act + size_t(m) * I + size_t(b) * 128 + c * 4, 4);
                    acc[m] = dpbusd_u8s8(acc[m], wv, _mm512_set1_epi32(ab));
                }
            }
            const __m512 sw = _mm512_cvtph_ps(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sbase + size_t(b) * 16)));
            const __m512i rs = _mm512_cvtepi16_epi32(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(rbase + size_t(b) * 16)));
            const __m512i rs128 = _mm512_slli_epi32(rs, 7);
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const __m512i comp = _mm512_sub_epi32(acc[m], rs128);
                const __m512 f = _mm512_cvtepi32_ps(comp);
                const __m512 sc = _mm512_mul_ps(sw, _mm512_set1_ps(sx[m][b]));
                float* yp = yr[m] + size_t(og) * 16;
                const __m512 yv = _mm512_loadu_ps(yp);
                _mm512_storeu_ps(yp, _mm512_fmadd_ps(f, sc, yv));
            }
            // Keep yr in L1 instead of letting GCC forward all M fp32 output
            // vectors into registers across the b loop (which would force
            // M int32 accumulators + M fp32 outputs > 32 zmm -> spills).
            asm volatile("" ::: "memory");
        }
    }
}

// W7B: wide batch (M=17..32). Splits the token batch into two <=16-row
// halves INSIDE the 128-block (b) loop: each 2 KiB weight block wb is streamed
// from DRAM once for the first half and re-read from L1 for the second half,
// while keeping at most 16 int32 accumulators live (0 spills). Per-token math
// and accumulation order are identical to int8_linear_range_wide_m
// (same b order, same c-loop vpdpbusd order, same fp32 fma epilogue) =>
// bit-exact.
template <int M, int I>
static void int8_linear_range_b32_m(const int8_t* __restrict__ W,
                                    const int16_t* __restrict__ rowsum,
                                    const uint16_t* __restrict__ wscale,
                                    int og_begin, int og_count,
                                    const float* const* __restrict__ xr,
                                    float* const* __restrict__ yr,
                                    uint8_t* __restrict__ act, float sx[M][16]) {
    constexpr int NB = I / 128;
    constexpr int N0 = (M < 16) ? M : 16;
    constexpr int N1 = (M > 16) ? (M - 16) : 0;
    for (int m = 0; m < M; ++m) {
        quantize_act_to_buf(xr[m], I, act + size_t(m) * I, sx[m]);
    }
    const __m512 z = _mm512_setzero_ps();
    for (int og = 0; og < og_count; ++og) {
        const int ogg = og_begin + og;
        const int8_t* wbase = W + size_t(ogg) * NB * 32 * 64;
        const uint16_t* sbase = wscale + size_t(ogg) * NB * 16;
        const int16_t* rbase = rowsum + size_t(ogg) * NB * 16;
#pragma unroll
        for (int m = 0; m < M; ++m) _mm512_storeu_ps(yr[m] + size_t(og) * 16, z);
        for (int b = 0; b < NB; ++b) {
            const int8_t* wb = wbase + size_t(b) * 32 * 64;
            const __m512 sw = _mm512_cvtph_ps(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(sbase + size_t(b) * 16)));
            const __m512i rs = _mm512_cvtepi16_epi32(_mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(rbase + size_t(b) * 16)));
            const __m512i rs128 = _mm512_slli_epi32(rs, 7);
            // First half: tokens [0, N0).
            {
                __m512i acc[N0];
#pragma unroll
                for (int m = 0; m < N0; ++m) acc[m] = _mm512_setzero_si512();
#pragma unroll 4
                for (int c = 0; c < 32; ++c) {
                    const __m512i wv = _mm512_loadu_si512(wb + size_t(c) * 64);
#pragma unroll
                    for (int m = 0; m < N0; ++m) {
                        int32_t ab;
                        std::memcpy(&ab, act + size_t(m) * I + size_t(b) * 128 + c * 4, 4);
                        acc[m] = dpbusd_u8s8(acc[m], wv, _mm512_set1_epi32(ab));
                    }
                }
#pragma unroll
                for (int m = 0; m < N0; ++m) {
                    const __m512i comp = _mm512_sub_epi32(acc[m], rs128);
                    const __m512 f = _mm512_cvtepi32_ps(comp);
                    const __m512 sc = _mm512_mul_ps(sw, _mm512_set1_ps(sx[m][b]));
                    float* yp = yr[m] + size_t(og) * 16;
                    _mm512_storeu_ps(yp, _mm512_fmadd_ps(f, sc, _mm512_loadu_ps(yp)));
                }
            }
            // Second half: tokens [16, 16+N1); wb is L1-resident from above.
            if constexpr (N1 > 0) {
                __m512i acc[N1];
#pragma unroll
                for (int m = 0; m < N1; ++m) acc[m] = _mm512_setzero_si512();
#pragma unroll 4
                for (int c = 0; c < 32; ++c) {
                    const __m512i wv = _mm512_loadu_si512(wb + size_t(c) * 64);
#pragma unroll
                    for (int m = 0; m < N1; ++m) {
                        int32_t ab;
                        std::memcpy(&ab, act + size_t(16 + m) * I + size_t(b) * 128 + c * 4, 4);
                        acc[m] = dpbusd_u8s8(acc[m], wv, _mm512_set1_epi32(ab));
                    }
                }
#pragma unroll
                for (int m = 0; m < N1; ++m) {
                    const __m512i comp = _mm512_sub_epi32(acc[m], rs128);
                    const __m512 f = _mm512_cvtepi32_ps(comp);
                    const __m512 sc = _mm512_mul_ps(sw, _mm512_set1_ps(sx[16 + m][b]));
                    float* yp = yr[16 + m] + size_t(og) * 16;
                    _mm512_storeu_ps(yp, _mm512_fmadd_ps(f, sc, _mm512_loadu_ps(yp)));
                }
            }
            // Keep yr in L1 instead of forwarding all M fp32 outputs through
            // zmm registers across the b loop.
            asm volatile("" ::: "memory");
        }
    }
}

template <int M>
static void int8_linear_m(const int8_t* __restrict__ W, const int16_t* __restrict__ rowsum,
                          const uint16_t* __restrict__ wscale, int I, int O,
                          const float* const* __restrict__ xr, float* const* __restrict__ yr,
                          uint8_t* __restrict__ act, float sx[M][16]) {
    if constexpr (M <= 8) {
        int8_linear_range_m<M>(W, rowsum, wscale, I, 0, O / 16, xr, yr, act, sx);
    } else if constexpr (M <= 16) {
        if (I == 2048)
            int8_linear_range_wide_m<M, 2048>(W, rowsum, wscale, 0, O / 16, xr, yr, act, sx);
        else
            int8_linear_range_wide_m<M, 512>(W, rowsum, wscale, 0, O / 16, xr, yr, act, sx);
    } else {
        if (I == 2048)
            int8_linear_range_b32_m<M, 2048>(W, rowsum, wscale, 0, O / 16, xr, yr, act, sx);
        else
            int8_linear_range_b32_m<M, 512>(W, rowsum, wscale, 0, O / 16, xr, yr, act, sx);
    }
}

// P5L-1: direct-expert linear decode for split-quantized input (unused by the
// int8 VNNI path; kept as a thin wrapper for API symmetry).
template <int M>
static void int8_linear_q_m(const int8_t* __restrict__ W, const int16_t* __restrict__ rowsum,
                            const uint16_t* __restrict__ wscale, int I, int O,
                            const uint8_t* __restrict__ act, const float* __restrict__ sx,
                            float* const* __restrict__ yr) {
    int8_linear_range_q_m<M>(W, rowsum, wscale, I, 0, O / 16, act, sx, yr);
}
// Decode an output-tile range [tb_lo, tb_hi) of an EXL3 matrix into packed
// per-128-block signed int8 [O][I], with per-(16-row group, block) fp16 weight
// scales and int16 block row sums. bmax/winv_s/rsum32 must have at least
// (tb_hi-tb_lo)*NB*16 entries. Each tb slice is independent, so splitting over
// tb is bit-identical to decoding the full matrix.
static void decode_matrix_to_int8_packed_range(const Exl3MatrixHost& m, int8_t* out,
                                               uint16_t* scales, int16_t* rowsums,
                                               int tb_lo, int tb_hi, float* bmax,
                                               float* winv_s, int32_t* rsum32) {
    const int I = m.I, O = m.O;
    const int TI = I / 16, TO = O / 16, NB = I / 128;
    if (tb_lo < 0) tb_lo = 0;
    if (tb_hi > TO) tb_hi = TO;
    if (tb_lo >= tb_hi) return;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(m.trellis);
    const __m512i mask16 = _mm512_set1_epi32(0xFFFF);
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    const int tcount = tb_hi - tb_lo;
    const size_t entries = size_t(tcount) * NB * 16;
    std::memset(bmax, 0, entries * sizeof(float));
    std::memset(winv_s, 0, entries * sizeof(float));
    std::memset(rsum32, 0, entries * sizeof(int32_t));
    // Pass 1: per-(output row, 128-block) max abs weight.
    for (int ta = 0; ta < TI; ++ta) {
        const int b = ta / 8;
        for (int tb = tb_lo; tb < tb_hi; ++tb) {
            const int tl = tb - tb_lo;
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            const __m512i t0 = _mm512_loadu_si512(tp);
            const __m512i t1 = _mm512_loadu_si512(tp + 16);
            __m512 vmax = _mm512_setzero_ps();
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const __m512i cur = _mm512_permutex2var_epi32(
                    t0, _mm512_load_si512(kPermCur[s]), t1);
                const __m512i prev = _mm512_permutex2var_epi32(
                    t0, _mm512_load_si512(kPermPrev[s]), t1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __m512i st = _mm512_and_si512(
                        _mm512_or_si512(_mm512_srlv_epi32(cur, _mm512_load_si512(kSh[j])),
                                        _mm512_sllv_epi32(prev, _mm512_load_si512(kShl[j]))),
                        mask16);
                    const __m512 w = decode16_mul1(st);
                    vmax = _mm512_max_ps(vmax,
                        _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(w), absmask)));
                }
            }
            float* mp = &bmax[(size_t(tl) * NB + b) * 16];
            _mm512_storeu_ps(mp, _mm512_max_ps(_mm512_loadu_ps(mp), vmax));
        }
    }
    // fp16 weight scales and exact reciprocal of the fp16-rounded scale.
    const size_t gbase = size_t(tb_lo) * NB * 16;
    for (size_t i = 0; i < entries; i += 16) {
        __m512 mx = _mm512_loadu_ps(&bmax[i]);
        mx = _mm512_max_ps(mx, _mm512_set1_ps(1e-12f));
        const __m512 sc = _mm512_mul_ps(mx, _mm512_set1_ps(1.0f / 127.0f));
        const __m256i sh = _mm512_cvtps_ph(sc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(scales + gbase + i), sh);
        const __m512 s_back = _mm512_cvtph_ps(sh);
        _mm512_storeu_ps(&winv_s[i], _mm512_div_ps(_mm512_set1_ps(1.0f), s_back));
    }
    // Pass 2: quantize weights, pack VNNI layout, accumulate block row sums.
    const __m512i vlo = _mm512_set1_epi32(-127);
    const __m512i vhi = _mm512_set1_epi32(127);
    alignas(64) int8_t qbuf[16][16];
    for (int ta = 0; ta < TI; ++ta) {
        const int b = ta / 8;
        const int tloc = ta & 7;
        for (int tb = tb_lo; tb < tb_hi; ++tb) {
            const int tl = tb - tb_lo;
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            const __m512i t0 = _mm512_loadu_si512(tp);
            const __m512i t1 = _mm512_loadu_si512(tp + 16);
            const size_t mb = (size_t(tl) * NB + b) * 16;
            const __m512 vinv = _mm512_loadu_ps(&winv_s[mb]);
            __m512i vsum = _mm512_setzero_si512();
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const __m512i cur = _mm512_permutex2var_epi32(
                    t0, _mm512_load_si512(kPermCur[s]), t1);
                const __m512i prev = _mm512_permutex2var_epi32(
                    t0, _mm512_load_si512(kPermPrev[s]), t1);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __m512i st = _mm512_and_si512(
                        _mm512_or_si512(_mm512_srlv_epi32(cur, _mm512_load_si512(kSh[j])),
                                        _mm512_sllv_epi32(prev, _mm512_load_si512(kShl[j]))),
                        mask16);
                    const __m512 w = decode16_mul1(st);
                    __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(w, vinv));
                    q = _mm512_min_epi32(_mm512_max_epi32(q, vlo), vhi);
                    vsum = _mm512_add_epi32(vsum, q);
                    const int rl = 2 * s + (j & 1) + ((j >> 1) ? 8 : 0);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(qbuf[rl]),
                                     _mm512_cvtepi32_epi8(q));
                }
            }
            int32_t* rp = &rsum32[mb];
            _mm512_storeu_si512(rp, _mm512_add_epi32(_mm512_loadu_si512(rp), vsum));
            int8_t* dst = out + ((size_t(tb) * NB + b) * 32 + 4 * tloc) * 64;
#pragma unroll
            for (int cl = 0; cl < 4; ++cl) {
                const __m128i r0 = _mm_load_si128(reinterpret_cast<const __m128i*>(qbuf[4 * cl + 0]));
                const __m128i r1 = _mm_load_si128(reinterpret_cast<const __m128i*>(qbuf[4 * cl + 1]));
                const __m128i r2 = _mm_load_si128(reinterpret_cast<const __m128i*>(qbuf[4 * cl + 2]));
                const __m128i r3 = _mm_load_si128(reinterpret_cast<const __m128i*>(qbuf[4 * cl + 3]));
                const __m128i a0 = _mm_unpacklo_epi8(r0, r1);
                const __m128i a1 = _mm_unpackhi_epi8(r0, r1);
                const __m128i b0 = _mm_unpacklo_epi8(r2, r3);
                const __m128i b1 = _mm_unpackhi_epi8(r2, r3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + cl * 64 + 0),
                                 _mm_unpacklo_epi16(a0, b0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + cl * 64 + 16),
                                 _mm_unpackhi_epi16(a0, b0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + cl * 64 + 32),
                                 _mm_unpacklo_epi16(a1, b1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + cl * 64 + 48),
                                 _mm_unpackhi_epi16(a1, b1));
            }
        }
    }
    for (size_t i = 0; i < entries; i += 16) {
        const __m512i v = _mm512_loadu_si512(&rsum32[i]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(rowsums + gbase + i),
                            _mm512_cvtepi32_epi16(v));
    }
}
// ---------------------------------------------------------------------------
// Phase 7B: GGUF row-block expert -> H*W*H -> INT8-VNNI packing.
// ---------------------------------------------------------------------------
// Quantize a row-major [O][I] float matrix into the exact per-128-block
// INT8-VNNI layout consumed by int8_linear_range_q_m / int8_linear_range_wide_m
// (same fp16 scale rounding, reciprocal, clamp and chunk order as
// decode_matrix_to_int8_packed_range).
static void quantize_f32_matrix_to_int8_packed(const float* __restrict__ W, int O, int I,
                                               int8_t* __restrict__ out_weights,
                                               uint16_t* __restrict__ out_scales,
                                               int16_t* __restrict__ out_rowsums) {
    const int TO = O / 16, NB = I / 128;
    const __m512i vlo = _mm512_set1_epi32(-127);
    const __m512i vhi = _mm512_set1_epi32(127);
    const __m512i absmask = _mm512_set1_epi32(0x7FFFFFFF);
    alignas(64) int8_t qt[16][16];
    for (int tb = 0; tb < TO; ++tb) {
        for (int b = 0; b < NB; ++b) {
            alignas(64) float winv[16];
            const size_t meta = (size_t(tb) * NB + b) * 16;
            for (int r = 0; r < 16; ++r) {
                const float* w = W + size_t(tb * 16 + r) * I + size_t(b) * 128;
                __m512 vmax = _mm512_setzero_ps();
                for (int k = 0; k < 128; k += 16) {
                    const __m512 v = _mm512_loadu_ps(w + k);
                    vmax = _mm512_max_ps(
                        vmax, _mm512_castsi512_ps(
                                  _mm512_and_epi32(_mm512_castps_si512(v), absmask)));
                }
                float mx = _mm512_reduce_max_ps(vmax);
                if (mx < 1e-12f) mx = 1e-12f;
                const __m512 sc =
                    _mm512_mul_ps(_mm512_set1_ps(mx), _mm512_set1_ps(1.0f / 127.0f));
                const __m256i sh =
                    _mm512_cvtps_ph(sc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                alignas(32) uint16_t shbits[16];
                _mm256_store_si256(reinterpret_cast<__m256i*>(shbits), sh);
                out_scales[meta + r] = shbits[0];
                const __m512 s_back = _mm512_cvtph_ps(sh);
                winv[r] = 1.0f / _mm512_cvtss_f32(s_back);
            }
            alignas(64) int32_t rsum[16];
            for (int r = 0; r < 16; ++r) rsum[r] = 0;
            for (int tloc = 0; tloc < 8; ++tloc) {
                for (int r = 0; r < 16; ++r) {
                    const float* w = W + size_t(tb * 16 + r) * I + size_t(b) * 128 +
                                     size_t(tloc) * 16;
                    const __m512 vinv = _mm512_set1_ps(winv[r]);
                    __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(w), vinv));
                    q = _mm512_min_epi32(_mm512_max_epi32(q, vlo), vhi);
                    rsum[r] += _mm512_reduce_add_epi32(q);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(qt[r]),
                                     _mm512_cvtepi32_epi8(q));
                }
                for (int cl = 0; cl < 4; ++cl) {
                    const int c = 4 * tloc + cl;
                    int8_t* dst = out_weights + ((size_t(tb) * NB + b) * 32 + c) * 64;
                    for (int r = 0; r < 16; ++r) {
                        int32_t v;
                        std::memcpy(&v, &qt[r][4 * cl], 4);
                        std::memcpy(dst + r * 4, &v, 4);
                    }
                }
            }
            for (int r = 0; r < 16; ++r) out_rowsums[meta + r] = int16_t(rsum[r]);
        }
    }
}
template <int M>
static void expert_forward_direct_m(const ExpertHost& ex, Scratch& sc,
                                    const float* const* xin, float* const* out,
                                    const float* wgt) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
    // gate: rotate suh_gate, H128, inner linear
#pragma unroll
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128(xin[m], ex.gate.suh, 2048, sc.xrot + m * 2048);
        xr[m] = sc.xrot + m * 2048;
        yr[m] = sc.yg + m * 512;
    }
    direct_linear_m<M>(reinterpret_cast<const uint32_t*>(ex.gate.trellis), 2048, 512, xr, yr);
    // up
#pragma unroll
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128(xin[m], ex.up.suh, 2048, sc.xrot + m * 2048);
        yr[m] = sc.yu + m * 512;
    }
    direct_linear_m<M>(reinterpret_cast<const uint32_t*>(ex.up.trellis), 2048, 512, xr, yr);
    // output H128 + svh + SwiGLU
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float* g = sc.yg + m * 512;
        float* u = sc.yu + m * 512;
        float* h = sc.h + m * 512;
        scale_svh_fwht128(g, 512, ex.gate.svh);
        scale_svh_fwht128(u, 512, ex.up.svh);
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    }
    // down
#pragma unroll
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128(sc.h + m * 512, ex.down.suh, 512, sc.xd + m * 512);
        xr[m] = sc.xd + m * 512;
        yr[m] = sc.yd + m * 2048;
    }
    direct_linear_m<M>(reinterpret_cast<const uint32_t*>(ex.down.trellis), 512, 2048, xr, yr);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float* yd = sc.yd + m * 2048;
        scale_svh_fwht128(yd, 2048, ex.down.svh);
        const __m512 vw = _mm512_set1_ps(wgt[m]);
        float* o = out[m];
        for (int i = 0; i < 2048; i += 16) {
            _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(yd + i), vw));
        }
    }
}

template <int M>
static void expert_forward_int8_m(const ExpertHost& ex, const int8_t* wgate, const int8_t* wup,
                                  const int8_t* wdown, const uint16_t* sgate,
                                  const uint16_t* sup, const uint16_t* sdown,
                                  const int16_t* gsum, const int16_t* usum,
                                  const int16_t* dsum, Scratch& sc,
                                  const float* const* xin, float* const* out,
                                  const float* wgt, bool xf16, bool of16) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
    alignas(64) float sx[kMaxBatch][16];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        if (xf16)
            rotate_suh_fwht128_f16(reinterpret_cast<const uint16_t*>(xin[m]), ex.gate.suh,
                                   2048, sc.xrot + m * 2048);
        else
            rotate_suh_fwht128(xin[m], ex.gate.suh, 2048, sc.xrot + m * 2048);
        xr[m] = sc.xrot + m * 2048;
        yr[m] = sc.yg + m * 512;
    }
    int8_linear_m<M>(wgate, gsum, sgate, 2048, 512, xr, yr, sc.act, sx);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        if (xf16)
            rotate_suh_fwht128_f16(reinterpret_cast<const uint16_t*>(xin[m]), ex.up.suh,
                                   2048, sc.xrot + m * 2048);
        else
            rotate_suh_fwht128(xin[m], ex.up.suh, 2048, sc.xrot + m * 2048);
        yr[m] = sc.yu + m * 512;
    }
    int8_linear_m<M>(wup, usum, sup, 2048, 512, xr, yr, sc.act, sx);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float* g = sc.yg + m * 512;
        float* u = sc.yu + m * 512;
        float* h = sc.h + m * 512;
        scale_svh_fwht128(g, 512, ex.gate.svh);
        scale_svh_fwht128(u, 512, ex.up.svh);
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128(sc.h + m * 512, ex.down.suh, 512, sc.xd + m * 512);
        xr[m] = sc.xd + m * 512;
        yr[m] = sc.yd + m * 2048;
    }
    int8_linear_m<M>(wdown, dsum, sdown, 512, 2048, xr, yr, sc.act, sx);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float* yd = sc.yd + m * 2048;
        scale_svh_fwht128(yd, 2048, ex.down.svh);
        const __m512 vw = _mm512_set1_ps(wgt[m]);
        if (of16) {
            // W7B: write the weighted expert partial directly as IEEE binary16
            // (first 4 KiB of the route's 8 KiB partial_host row).
            uint16_t* o16 = reinterpret_cast<uint16_t*>(out[m]);
            for (int i = 0; i < 2048; i += 16) {
                const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(yd + i), vw);
                const __m256i h =
                    _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(o16 + i), h);
            }
        } else {
            float* o = out[m];
            for (int i = 0; i < 2048; i += 16) {
                _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(yd + i), vw));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 7B-2d2: AVX-512 FP16->FP32 expert forward (kColdModeFp16).
// W is row-major IEEE binary16 [O][I]; each output row accumulates
// W[o][i] * x[m][i] in fp32 with one _mm512_cvtph_ps load per 16 weights and
// _mm512_fmadd_ps across the M <= 16 routes sharing the expert task.
// ---------------------------------------------------------------------------
template <int M>
static void fp16_linear_m(const uint16_t* __restrict__ W, int I, int O,
                          const float* const* __restrict__ xr,
                          float* const* __restrict__ yr) {
    for (int o = 0; o < O; ++o) {
        const uint16_t* __restrict__ row = W + size_t(o) * size_t(I);
        __m512 acc[M];
#pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = _mm512_setzero_ps();
        for (int i = 0; i < I; i += 16) {
            const __m512 w = _mm512_cvtph_ps(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i)));
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = _mm512_fmadd_ps(w, _mm512_loadu_ps(xr[m] + i), acc[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < M; ++m) yr[m][o] = _mm512_reduce_add_ps(acc[m]);
    }
}

template <int MB>
static void fp16_linear_row_range_m_avx512(const uint16_t* __restrict__ W, int I, int o0,
                                           int nrows, const float* const* __restrict__ xr,
                                           float* const* __restrict__ yr) {
    for (int o = o0; o < o0 + nrows; ++o) {
        const uint16_t* __restrict__ row = W + size_t(o) * size_t(I);
        __m512 acc[MB];
#pragma unroll
        for (int m = 0; m < MB; ++m) acc[m] = _mm512_setzero_ps();
        for (int i = 0; i < I; i += 16) {
            const __m512 w = _mm512_cvtph_ps(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + i)));
#pragma unroll
            for (int m = 0; m < MB; ++m)
                acc[m] = _mm512_fmadd_ps(w, _mm512_loadu_ps(xr[m] + i), acc[m]);
        }
#pragma unroll
        for (int m = 0; m < MB; ++m) yr[m][o - o0] = _mm512_reduce_add_ps(acc[m]);
    }
}

static void fp16_linear_row_range_avx512(const uint16_t* __restrict__ W, int I, int o0,
                                         int nrows, int M, const float* const* __restrict__ xr,
                                         float* const* __restrict__ yr) {
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 8) {
            fp16_linear_row_range_m_avx512<8>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 8;
        } else {
            switch (rem) {
                case 7: fp16_linear_row_range_m_avx512<7>(W, I, o0, nrows, xr + m0, yr + m0); break;
                case 6: fp16_linear_row_range_m_avx512<6>(W, I, o0, nrows, xr + m0, yr + m0); break;
                case 5: fp16_linear_row_range_m_avx512<5>(W, I, o0, nrows, xr + m0, yr + m0); break;
                case 4: fp16_linear_row_range_m_avx512<4>(W, I, o0, nrows, xr + m0, yr + m0); break;
                case 3: fp16_linear_row_range_m_avx512<3>(W, I, o0, nrows, xr + m0, yr + m0); break;
                case 2: fp16_linear_row_range_m_avx512<2>(W, I, o0, nrows, xr + m0, yr + m0); break;
                default: fp16_linear_row_range_m_avx512<1>(W, I, o0, nrows, xr + m0, yr + m0); break;
            }
            m0 += rem;
        }
    }
}

template <int M>
static void expert_forward_fp16_m(const uint16_t* __restrict__ wg,
                                  const uint16_t* __restrict__ wu,
                                  const uint16_t* __restrict__ wd, Scratch& sc,
                                  const float* const* xin, float* const* out,
                                  const float* wgt) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        xr[m] = xin[m];
        yr[m] = sc.yg + m * 512;
    }
    fp16_linear_m<M>(wg, 2048, 512, xr, yr);
#pragma unroll
    for (int m = 0; m < M; ++m) yr[m] = sc.yu + m * 512;
    fp16_linear_m<M>(wu, 2048, 512, xr, yr);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float* g = sc.yg + m * 512;
        float* u = sc.yu + m * 512;
        float* h = sc.h + m * 512;
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
        xr[m] = h;
        yr[m] = sc.yd + m * 2048;
    }
    fp16_linear_m<M>(wd, 512, 2048, xr, yr);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        const __m512 vw = _mm512_set1_ps(wgt[m]);
        const float* yd = sc.yd + m * 2048;
        float* o = out[m];
        for (int i = 0; i < 2048; i += 16) {
            _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(yd + i), vw));
        }
    }
}

template <int M>
static void dispatch_fp16_m(const uint16_t* wg, const uint16_t* wu, const uint16_t* wd,
                            Scratch& sc, const float* const* xin, float* const* out,
                            const float* wgt) {
    expert_forward_fp16_m<M>(wg, wu, wd, sc, xin, out, wgt);
}
template <int M>
static void dispatch_int8_m(const ExpertHost& ex, const int8_t* wg, const int8_t* wu,
                            const int8_t* wd, const uint16_t* sg, const uint16_t* su,
                            const uint16_t* sd, const int16_t* gs, const int16_t* us,
                            const int16_t* ds, Scratch& sc, const float* const* xin,
                            float* const* out, const float* wgt) {
    expert_forward_int8_m<M>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt);
}

int validate_mul1_impl(const float* lut) {
    alignas(64) int32_t st[16];
    alignas(64) float fv[16];
    int mism = 0;
    for (int base = 0; base < 65536; base += 16) {
        for (int i = 0; i < 16; ++i) st[i] = base + i;
        const __m512 f = decode16_mul1(_mm512_load_si512(st));
        _mm512_store_ps(fv, f);
        for (int i = 0; i < 16; ++i) {
            uint32_t a, b;
            std::memcpy(&a, &fv[i], 4);
            std::memcpy(&b, &lut[base + i], 4);
            if (a != b) ++mism;
        }
    }
    return mism;
}

// ---- Backend table glue ----
void be_fwht128(float* v) { fwht128_avx512(v); }
void be_f32_to_f16(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m512 v = _mm512_loadu_ps(src + i);
        const __m256i h =
            _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = float_to_half_bits(src[i]);
}

void be_rotate(const float* x, const uint16_t* suh, int I, float* out) {
    rotate_suh_fwht128(x, suh, I, out);
}
void be_rotate_f16(const uint16_t* x, const uint16_t* suh, int I, float* out) {
    rotate_suh_fwht128_f16(x, suh, I, out);
}
void be_scale(float* y, int O, const uint16_t* svh) { scale_svh_fwht128(y, O, svh); }
void be_quant_act(const float* x, int I, uint8_t* act, float* sx) {
    quantize_act_to_buf(x, I, act, sx);
}
void be_int8_q_m1(const int8_t* W, const int16_t* rowsum, const uint16_t* wscale, int I,
                  int og_begin, int og_count, const uint8_t* act, const float* sx,
                  float* yr) {
    float* yrp[1] = {yr};
    int8_linear_range_q_m<1>(W, rowsum, wscale, I, og_begin, og_count, act, sx, yrp);
}
void be_quant_f32_mat(const float* W, int O, int I, int8_t* ow, uint16_t* osc, int16_t* ors) {
    quantize_f32_matrix_to_int8_packed(W, O, I, ow, osc, ors);
}
void be_decode_range(const Exl3MatrixHost& m, int8_t* out, uint16_t* scales, int16_t* rowsums,
                     int tb_lo, int tb_hi, float* bmax, float* winv_s, int32_t* rsum32) {
    decode_matrix_to_int8_packed_range(m, out, scales, rowsums, tb_lo, tb_hi, bmax, winv_s,
                                       rsum32);
}
void be_forward_direct(int M, const ExpertHost& ex, Scratch& sc, const float* const* xin,
                       float* const* out, const float* wgt) {
    switch (M) {
        case 1: expert_forward_direct_m<1>(ex, sc, xin, out, wgt); break;
        case 2: expert_forward_direct_m<2>(ex, sc, xin, out, wgt); break;
        case 3: expert_forward_direct_m<3>(ex, sc, xin, out, wgt); break;
        case 4: expert_forward_direct_m<4>(ex, sc, xin, out, wgt); break;
        case 5: expert_forward_direct_m<5>(ex, sc, xin, out, wgt); break;
        case 6: expert_forward_direct_m<6>(ex, sc, xin, out, wgt); break;
        case 7: expert_forward_direct_m<7>(ex, sc, xin, out, wgt); break;
        case 8: expert_forward_direct_m<8>(ex, sc, xin, out, wgt); break;
        default: break;
    }
}
void be_forward_int8(int M, bool xf16, bool of16, const ExpertHost& ex, const int8_t* wg,
                     const int8_t* wu, const int8_t* wd, const uint16_t* sg,
                     const uint16_t* su, const uint16_t* sd, const int16_t* gs,
                     const int16_t* us, const int16_t* ds, Scratch& sc,
                     const float* const* xin, float* const* out, const float* wgt) {
    switch (M) {
        case 1: expert_forward_int8_m<1>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 2: expert_forward_int8_m<2>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 3: expert_forward_int8_m<3>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 4: expert_forward_int8_m<4>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 5: expert_forward_int8_m<5>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 6: expert_forward_int8_m<6>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 7: expert_forward_int8_m<7>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 8: expert_forward_int8_m<8>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 9: expert_forward_int8_m<9>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 10: expert_forward_int8_m<10>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 11: expert_forward_int8_m<11>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 12: expert_forward_int8_m<12>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 13: expert_forward_int8_m<13>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 14: expert_forward_int8_m<14>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 15: expert_forward_int8_m<15>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 16: expert_forward_int8_m<16>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 17: expert_forward_int8_m<17>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 18: expert_forward_int8_m<18>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 19: expert_forward_int8_m<19>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 20: expert_forward_int8_m<20>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 21: expert_forward_int8_m<21>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 22: expert_forward_int8_m<22>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 23: expert_forward_int8_m<23>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 24: expert_forward_int8_m<24>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 25: expert_forward_int8_m<25>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 26: expert_forward_int8_m<26>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 27: expert_forward_int8_m<27>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 28: expert_forward_int8_m<28>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 29: expert_forward_int8_m<29>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 30: expert_forward_int8_m<30>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 31: expert_forward_int8_m<31>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 32: expert_forward_int8_m<32>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        default: break;
    }
}
void be_forward_fp16(int M, const uint16_t* wg, const uint16_t* wu, const uint16_t* wd,
                     Scratch& sc, const float* const* xin, float* const* out,
                     const float* wgt) {
    switch (M) {
        case 1: dispatch_fp16_m<1>(wg, wu, wd, sc, xin, out, wgt); break;
        case 2: dispatch_fp16_m<2>(wg, wu, wd, sc, xin, out, wgt); break;
        case 3: dispatch_fp16_m<3>(wg, wu, wd, sc, xin, out, wgt); break;
        case 4: dispatch_fp16_m<4>(wg, wu, wd, sc, xin, out, wgt); break;
        case 5: dispatch_fp16_m<5>(wg, wu, wd, sc, xin, out, wgt); break;
        case 6: dispatch_fp16_m<6>(wg, wu, wd, sc, xin, out, wgt); break;
        case 7: dispatch_fp16_m<7>(wg, wu, wd, sc, xin, out, wgt); break;
        case 8: dispatch_fp16_m<8>(wg, wu, wd, sc, xin, out, wgt); break;
        case 9: dispatch_fp16_m<9>(wg, wu, wd, sc, xin, out, wgt); break;
        case 10: dispatch_fp16_m<10>(wg, wu, wd, sc, xin, out, wgt); break;
        case 11: dispatch_fp16_m<11>(wg, wu, wd, sc, xin, out, wgt); break;
        case 12: dispatch_fp16_m<12>(wg, wu, wd, sc, xin, out, wgt); break;
        case 13: dispatch_fp16_m<13>(wg, wu, wd, sc, xin, out, wgt); break;
        case 14: dispatch_fp16_m<14>(wg, wu, wd, sc, xin, out, wgt); break;
        case 15: dispatch_fp16_m<15>(wg, wu, wd, sc, xin, out, wgt); break;
        case 16: dispatch_fp16_m<16>(wg, wu, wd, sc, xin, out, wgt); break;
        default: break;
    }
}

const Backend kBackend = {
    "avx512vnni", be_fwht128, be_rotate, be_scale, be_quant_act, be_int8_q_m1,
    be_quant_f32_mat, be_decode_range, be_forward_direct, be_forward_int8,
    be_rotate_f16, be_forward_fp16, validate_mul1_impl, be_f32_to_f16,
    fp16_linear_row_range_avx512,
};

}  // namespace

const Backend& backend_avx512() { return avx512_impl::kBackend; }

}  // namespace cold
}  // namespace q4

#pragma GCC pop_options

