// Phase 8F: AVX2 + FMA + F16C cold-expert backend.
// Bit-identical to the AVX-512 VNNI backend (integer VNNI emulation via
// vpmaddwd on signed (u8-128) activations; identical per-lane FP reduction
// trees). Selected at runtime via cold::backend_select() when the host has no
// AVX-512 (Intel 12-14th gen, AMD Zen 3, ...).

#include "kernels/cpu/cold_expert_kernels.h"

#include "common/half.h"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace q4 {
namespace cold {
namespace {

constexpr float kHadScale = 0.08838834764831845f;
constexpr size_t kMatElems = 2048ull * 512ull;
constexpr size_t kInt8WeightBytes = 3ull * kMatElems;
constexpr size_t kInt8MetaPerMatrix = kMatElems / 128;
constexpr size_t kInt8MetaPerExpert = 3 * kInt8MetaPerMatrix;

// ---------------------------------------------------------------------------
// Exact mul1 decode (matches AVX-512 decode16_mul1 bit-for-bit).
// ---------------------------------------------------------------------------
static inline __m256 decode16_mul1_avx2(__m256i st) {
    const __m256i mul = _mm256_set1_epi32(0x83DCD12D);
    const __m256i p = _mm256_mullo_epi32(st, mul);
    const __m256i mask = _mm256_set1_epi32(0x00FF00FF);
    const __m256i t = _mm256_add_epi32(_mm256_and_si256(p, mask),
                                       _mm256_and_si256(_mm256_srli_epi32(p, 8), mask));
    const __m256i b = _mm256_add_epi32(_mm256_and_si256(t, _mm256_set1_epi32(0xFFFF)),
                                       _mm256_srli_epi32(t, 16));
    const __m256i num = _mm256_sub_epi32(_mm256_mullo_epi32(b, _mm256_set1_epi32(887)),
                                         _mm256_set1_epi32(452608));
    __m256 f = _mm256_mul_ps(_mm256_cvtepi32_ps(num), _mm256_set1_ps(1.0f / 131072.0f));
    const __m128i h = _mm256_cvtps_ph(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    return _mm256_cvtph_ps(h);
}

// In-place normalized 128-point Sylvester FWHT (stage order 0..6 identical to
// scalar fwht128_f32 / AVX-512 fwht128_avx512 => bit-identical result).
static void fwht128_avx2(float* v) {
    alignas(32) static const int32_t kX1[8] = {1, 0, 3, 2, 5, 4, 7, 6};
    alignas(32) static const int32_t kX2[8] = {2, 3, 0, 1, 6, 7, 4, 5};
    alignas(32) static const int32_t kX4[8] = {4, 5, 6, 7, 0, 1, 2, 3};
    const __m256i i1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kX1));
    const __m256i i2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kX2));
    const __m256i i4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kX4));
    const __m256 m1 = _mm256_castsi256_ps(
        _mm256_setr_epi32(0, INT32_MIN, 0, INT32_MIN, 0, INT32_MIN, 0, INT32_MIN));
    const __m256 m2 = _mm256_castsi256_ps(
        _mm256_setr_epi32(0, 0, INT32_MIN, INT32_MIN, 0, 0, INT32_MIN, INT32_MIN));
    const __m256 m4 = _mm256_castsi256_ps(
        _mm256_setr_epi32(0, 0, 0, 0, INT32_MIN, INT32_MIN, INT32_MIN, INT32_MIN));
    for (int k = 0; k < 128; k += 8) {
        __m256 z = _mm256_loadu_ps(v + k);
        __m256 p = _mm256_permutevar8x32_ps(z, i1);
        z = _mm256_blendv_ps(_mm256_add_ps(z, p), _mm256_sub_ps(p, z), m1);
        p = _mm256_permutevar8x32_ps(z, i2);
        z = _mm256_blendv_ps(_mm256_add_ps(z, p), _mm256_sub_ps(p, z), m2);
        p = _mm256_permutevar8x32_ps(z, i4);
        z = _mm256_blendv_ps(_mm256_add_ps(z, p), _mm256_sub_ps(p, z), m4);
        _mm256_storeu_ps(v + k, z);
    }
    for (int len = 8; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; j += 8) {
                const __m256 a = _mm256_loadu_ps(v + i + j);
                const __m256 b = _mm256_loadu_ps(v + i + j + len);
                _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + i + j + len, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 scale = _mm256_set1_ps(kHadScale);
    for (int k = 0; k < 128; k += 8)
        _mm256_storeu_ps(v + k, _mm256_mul_ps(_mm256_loadu_ps(v + k), scale));
}

static void rotate_suh_fwht128_avx2(const float* x, const uint16_t* suh, int I, float* out) {
    for (int b = 0; b < I; b += 128) {
        for (int k = 0; k < 128; k += 8) {
            const __m256 xv = _mm256_loadu_ps(x + b + k);
            const __m256 sv = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(suh + b + k)));
            _mm256_storeu_ps(out + b + k, _mm256_mul_ps(xv, sv));
        }
        fwht128_avx2(out + b);
    }
}

// W7B: same rotation from IEEE binary16 x (FP16 x_host transfer).
static void rotate_suh_fwht128_f16_avx2(const uint16_t* x, const uint16_t* suh, int I,
                                        float* out) {
    for (int b = 0; b < I; b += 128) {
        for (int k = 0; k < 128; k += 8) {
            const __m256 xv = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(x + b + k)));
            const __m256 sv = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(suh + b + k)));
            _mm256_storeu_ps(out + b + k, _mm256_mul_ps(xv, sv));
        }
        fwht128_avx2(out + b);
    }
}

static void scale_svh_fwht128_avx2(float* y, int O, const uint16_t* svh) {
    for (int b = 0; b < O; b += 128) {
        fwht128_avx2(y + b);
        for (int k = 0; k < 128; k += 8) {
            const __m256 yv = _mm256_loadu_ps(y + b + k);
            const __m256 sv = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(svh + b + k)));
            _mm256_storeu_ps(y + b + k, _mm256_mul_ps(yv, sv));
        }
    }
}

static inline float hmax8_ps(__m256 v) {
    __m128 h = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    h = _mm_max_ps(h, _mm_movehl_ps(h, h));
    h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
    return _mm_cvtss_f32(h);
}
static inline int32_t hsum8_epi32(__m256i v) {
    __m128i h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0x4E));
    h = _mm_add_epi32(h, _mm_shuffle_epi32(h, 0xB1));
    return _mm_cvtsi128_si32(h);
}

// Exact match for _mm512_reduce_add_ps over 16 lanes (ascending tree).
static inline float reduce16_lanes(const float* v) {
    const float t0 = v[0] + v[8];
    const float t1 = v[1] + v[9];
    const float t2 = v[2] + v[10];
    const float t3 = v[3] + v[11];
    const float t4 = v[4] + v[12];
    const float t5 = v[5] + v[13];
    const float t6 = v[6] + v[14];
    const float t7 = v[7] + v[15];
    const float u0 = t0 + t4, u1 = t1 + t5, u2 = t2 + t6, u3 = t3 + t7;
    const float w0 = u0 + u2, w1 = u1 + u3;
    return w0 + w1;
}

static void quantize_act_to_buf_avx2(const float* x, int I, uint8_t* act, float* sx) {
    const __m256i vlo = _mm256_set1_epi32(-127);
    const __m256i vhi = _mm256_set1_epi32(127);
    const __m256i voff = _mm256_set1_epi32(128);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const int NB = I / 128;
    for (int b = 0; b < NB; ++b) {
        const float* xb = x + b * 128;
        __m256 vmax = _mm256_setzero_ps();
        for (int k = 0; k < 128; k += 8) {
            const __m256 v = _mm256_loadu_ps(xb + k);
            vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, absmask));
        }
        float mx = hmax8_ps(vmax);
        if (mx < 1e-30f) mx = 1e-30f;
        sx[b] = mx / 127.0f;
        const __m256 vinv = _mm256_set1_ps(127.0f / mx);
        uint8_t* dst = act + size_t(b) * 128;
        for (int k = 0; k < 128; k += 8) {
            __m256i q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + k), vinv));
            q = _mm256_min_epi32(_mm256_max_epi32(q, vlo), vhi);
            q = _mm256_add_epi32(q, voff);
            const __m128i lo = _mm256_castsi256_si128(q);
            const __m128i hi = _mm256_extracti128_si256(q, 1);
            const __m128i p16 = _mm_packs_epi32(lo, hi);          // 8 x int16
            const __m128i p8 = _mm_packus_epi16(p16, p16);        // low 8 bytes
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + k), p8);
        }
    }
}

// ---------------------------------------------------------------------------
// INT8 weights: [O/16][I/128][32 chunks][16 lanes (output row)][4 k bytes].
// VNNI emulation: per 4-byte dword compute sum_{j=0..3} w_j * (u8_j - 128)
// using signed 16-bit madd (exact int32, equals vpdpbusd - 128*rowsum).
// ---------------------------------------------------------------------------
static inline __m256i ab_rep16(uint32_t ab_offset_binary) {
    // u8 ^ 0x80 reinterpreted as signed byte == (u8 - 128); replicate 4x and
    // sign-extend to 16 int16 lanes.
    const __m128i v = _mm_set1_epi32(int(ab_offset_binary ^ 0x80808080u));
    return _mm256_cvtepi8_epi16(v);
}

static inline __m256i dot8_s8_debiased(__m256i w8, __m256i arep) {
    const __m256i wl = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w8));
    const __m256i wh = _mm256_cvtepi8_epi16(_mm256_extracti128_si256(w8, 1));
    const __m256i ml = _mm256_madd_epi16(wl, arep);
    const __m256i mh = _mm256_madd_epi16(wh, arep);
    const __m128i sl = _mm_hadd_epi32(_mm256_castsi256_si128(ml),
                                      _mm256_extracti128_si256(ml, 1));
    const __m128i sh = _mm_hadd_epi32(_mm256_castsi256_si128(mh),
                                      _mm256_extracti128_si256(mh, 1));
    return _mm256_set_m128i(sh, sl);
}

// M=1 linear over output row groups [og_begin, og_begin+og_count).
static void int8_linear_q_m1_avx2(const int8_t* __restrict__ W,
                                  const int16_t* __restrict__ rowsum,
                                  const uint16_t* __restrict__ wscale, int I, int og_begin,
                                  int og_count, const uint8_t* __restrict__ act,
                                  const float* __restrict__ sx, float* __restrict__ yr) {
    (void)rowsum;  // offset removed via signed (u8-128) activation emulation
    const int NB = I / 128;
    for (int og = 0; og < og_count; ++og) {
        const int ogg = og_begin + og;
        const int8_t* wbase = W + size_t(ogg) * NB * 32 * 64;
        const uint16_t* sbase = wscale + size_t(ogg) * NB * 16;
        __m256 out_lo = _mm256_setzero_ps();
        __m256 out_hi = _mm256_setzero_ps();
        for (int b = 0; b < NB; ++b) {
            const int8_t* wb = wbase + size_t(b) * 32 * 64;
            const uint8_t* ab = act + size_t(b) * 128;
            __m256i acc_lo = _mm256_setzero_si256();
            __m256i acc_hi = _mm256_setzero_si256();
            for (int c = 0; c < 32; ++c) {
                uint32_t a4;
                std::memcpy(&a4, ab + c * 4, 4);
                const __m256i arep = ab_rep16(a4);
                const __m256i wl =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wb + size_t(c) * 64));
                const __m256i wh = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(wb + size_t(c) * 64 + 32));
                acc_lo = _mm256_add_epi32(acc_lo, dot8_s8_debiased(wl, arep));
                acc_hi = _mm256_add_epi32(acc_hi, dot8_s8_debiased(wh, arep));
            }
            const __m256 sw_lo = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(sbase + size_t(b) * 16)));
            const __m256 sw_hi = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(sbase + size_t(b) * 16 + 8)));
            const __m256 sxv = _mm256_set1_ps(sx[b]);
            const __m256 f_lo = _mm256_cvtepi32_ps(acc_lo);
            const __m256 f_hi = _mm256_cvtepi32_ps(acc_hi);
            out_lo = _mm256_fmadd_ps(f_lo, _mm256_mul_ps(sw_lo, sxv), out_lo);
            out_hi = _mm256_fmadd_ps(f_hi, _mm256_mul_ps(sw_hi, sxv), out_hi);
        }
        _mm256_storeu_ps(yr + size_t(og) * 16, out_lo);
        _mm256_storeu_ps(yr + size_t(og) * 16 + 8, out_hi);
    }
}

// Batched MB-token linear (weights read once per MB tokens). Per-lane math and
// block order are identical to M=1 => bit-exact.
template <int MB>
static void int8_linear_q_mb_avx2(const int8_t* __restrict__ W,
                                  const uint16_t* __restrict__ wscale, int I, int og_begin,
                                  int og_count, const uint8_t* const* act,
                                  const float* const* sx, float* const* yr) {
    const int NB = I / 128;
    for (int og = 0; og < og_count; ++og) {
        const int ogg = og_begin + og;
        const int8_t* wbase = W + size_t(ogg) * NB * 32 * 64;
        const uint16_t* sbase = wscale + size_t(ogg) * NB * 16;
        // Two output halves (rows 0..7 / 8..15) processed separately so the
        // accumulator/out register count fits for MB <= 4 (weight chunk stays
        // hot in L1/L2 for the second half; DRAM traffic unchanged).
        for (int half = 0; half < 2; ++half) {
            __m256 out[MB];
#pragma unroll
            for (int m = 0; m < MB; ++m) out[m] = _mm256_setzero_ps();
            for (int b = 0; b < NB; ++b) {
                const int8_t* wb = wbase + size_t(b) * 32 * 64 + size_t(half) * 32;
                __m256i acc[MB];
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[m] = _mm256_setzero_si256();
                for (int c = 0; c < 32; ++c) {
                    const __m256i w8 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(wb + size_t(c) * 64));
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        uint32_t a4;
                        std::memcpy(&a4, act[m] + size_t(b) * 128 + c * 4, 4);
                        acc[m] = _mm256_add_epi32(acc[m], dot8_s8_debiased(w8, ab_rep16(a4)));
                    }
                }
                const __m256 sw = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    sbase + size_t(b) * 16 + half * 8)));
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const __m256 f = _mm256_cvtepi32_ps(acc[m]);
                    const __m256 sc = _mm256_mul_ps(sw, _mm256_set1_ps(sx[m][b]));
                    out[m] = _mm256_fmadd_ps(f, sc, out[m]);
                }
            }
#pragma unroll
            for (int m = 0; m < MB; ++m)
                _mm256_storeu_ps(yr[m] + size_t(og) * 16 + half * 8, out[m]);
        }
    }
}

// ---------------------------------------------------------------------------
// FP16 linear (row-major [O][I] f16 -> fp32 fma per 16-element lane group,
// identical reduction tree to _mm512_reduce_add_ps).
// ---------------------------------------------------------------------------
template <int MB>
static void fp16_linear_mb_avx2(const uint16_t* __restrict__ W, int I, int O,
                                const float* const* __restrict__ xr,
                                float* const* __restrict__ yr) {
    for (int o = 0; o < O; ++o) {
        const uint16_t* __restrict__ row = W + size_t(o) * size_t(I);
        __m256 acc_lo[MB], acc_hi[MB];
#pragma unroll
        for (int m = 0; m < MB; ++m) {
            acc_lo[m] = _mm256_setzero_ps();
            acc_hi[m] = _mm256_setzero_ps();
        }
        for (int i = 0; i < I; i += 16) {
            const __m256 wl = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i)));
            const __m256 wh = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i + 8)));
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                acc_lo[m] = _mm256_fmadd_ps(wl, _mm256_loadu_ps(xr[m] + i), acc_lo[m]);
                acc_hi[m] = _mm256_fmadd_ps(wh, _mm256_loadu_ps(xr[m] + i + 8), acc_hi[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MB; ++m) {
            alignas(32) float t[16];
            _mm256_store_ps(t, acc_lo[m]);
            _mm256_store_ps(t + 8, acc_hi[m]);
            yr[m][o] = reduce16_lanes(t);
        }
    }
}

template <int MB>
static void fp16_linear_row_range_m_avx2(const uint16_t* __restrict__ W, int I, int o0,
                                         int nrows, const float* const* __restrict__ xr,
                                         float* const* __restrict__ yr) {
    for (int o = o0; o < o0 + nrows; ++o) {
        const uint16_t* __restrict__ row = W + size_t(o) * size_t(I);
        __m256 acc_lo[MB], acc_hi[MB];
#pragma unroll
        for (int m = 0; m < MB; ++m) {
            acc_lo[m] = _mm256_setzero_ps();
            acc_hi[m] = _mm256_setzero_ps();
        }
        for (int i = 0; i < I; i += 16) {
            const __m256 wl = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i)));
            const __m256 wh = _mm256_cvtph_ps(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + i + 8)));
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                acc_lo[m] = _mm256_fmadd_ps(wl, _mm256_loadu_ps(xr[m] + i), acc_lo[m]);
                acc_hi[m] = _mm256_fmadd_ps(wh, _mm256_loadu_ps(xr[m] + i + 8), acc_hi[m]);
            }
        }
#pragma unroll
        for (int m = 0; m < MB; ++m) {
            alignas(32) float t[16];
            _mm256_store_ps(t, acc_lo[m]);
            _mm256_store_ps(t + 8, acc_hi[m]);
            yr[m][o - o0] = reduce16_lanes(t);
        }
    }
}

static void fp16_linear_row_range_avx2(const uint16_t* __restrict__ W, int I, int o0,
                                       int nrows, int M, const float* const* __restrict__ xr,
                                       float* const* __restrict__ yr) {
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 4) {
            fp16_linear_row_range_m_avx2<4>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 4;
        } else if (rem == 3) {
            fp16_linear_row_range_m_avx2<3>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 3;
        } else if (rem == 2) {
            fp16_linear_row_range_m_avx2<2>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 2;
        } else {
            fp16_linear_row_range_m_avx2<1>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Direct EXL3 linear (16x16 trellis tiles), AVX2 8-lane halves.
// ---------------------------------------------------------------------------
static inline void load_perm_arrays(const uint32_t* tp, uint32_t cur[4][8],
                                    uint32_t prev[4][8]) {
    for (int s = 0; s < 4; ++s) {
        for (int l = 0; l < 8; ++l) {
            cur[s][l] = tp[s + 4 * l];
            prev[s][l] = tp[(s + 4 * l + 31) & 31];
        }
    }
}

template <int M>
static void direct_linear_m_avx2(const uint32_t* __restrict__ trellis, int I, int O,
                                 const float* const* __restrict__ xr,
                                 float* const* __restrict__ yr) {
    const int TI = I / 16, TO = O / 16;
#pragma unroll
    for (int m = 0; m < M; ++m) std::memset(yr[m], 0, size_t(O) * sizeof(float));
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
    for (int ta = 0; ta < TI; ++ta) {
        for (int tb = 0; tb < TO; ++tb) {
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            uint32_t cur_arr[4][8], prev_arr[4][8];
            load_perm_arrays(tp, cur_arr, prev_arr);
            __m256 acc_lo[M], acc_hi[M];
#pragma unroll
            for (int m = 0; m < M; ++m) {
                acc_lo[m] = _mm256_setzero_ps();
                acc_hi[m] = _mm256_setzero_ps();
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const __m256i curv =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur_arr[s]));
                const __m256i prevv =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev_arr[s]));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int sh_lo = 28 - 4 * j, shl_lo = 4 + 4 * j;
                    const int sh_hi = 12 - 4 * j, shl_hi = 20 + 4 * j;
                    const __m256i st_lo = _mm256_and_si256(
                        _mm256_or_si256(
                            _mm256_srlv_epi32(curv, _mm256_set1_epi32(sh_lo)),
                            _mm256_sllv_epi32(prevv, _mm256_set1_epi32(shl_lo))),
                        mask16);
                    const __m256i st_hi = _mm256_and_si256(
                        _mm256_or_si256(
                            _mm256_srlv_epi32(curv, _mm256_set1_epi32(sh_hi)),
                            _mm256_sllv_epi32(prevv, _mm256_set1_epi32(shl_hi))),
                        mask16);
                    const __m256 w_lo = decode16_mul1_avx2(st_lo);
                    const __m256 w_hi = decode16_mul1_avx2(st_hi);
                    const int row = 16 * ta + 2 * s + (j & 1) + ((j >> 1) ? 8 : 0);
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const __m256 xv = _mm256_set1_ps(xr[m][row]);
                        acc_lo[m] = _mm256_fmadd_ps(w_lo, xv, acc_lo[m]);
                        acc_hi[m] = _mm256_fmadd_ps(w_hi, xv, acc_hi[m]);
                    }
                }
            }
            const int col = 16 * tb;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                _mm256_storeu_ps(yr[m] + col,
                                 _mm256_add_ps(_mm256_loadu_ps(yr[m] + col), acc_lo[m]));
                _mm256_storeu_ps(yr[m] + col + 8,
                                 _mm256_add_ps(_mm256_loadu_ps(yr[m] + col + 8), acc_hi[m]));
            }
        }
    }
}

// Advance one 16-lane tile step (s, j) with AVX2 -> w_lo/w_hi (8 output rows
// each). Shared by packing routines.
static inline void decode_tile_step_avx2(const __m256i curv, const __m256i prevv, int j,
                                         __m256& w_lo, __m256& w_hi) {
    const __m256i mask16 = _mm256_set1_epi32(0xFFFF);
    const int sh_lo = 28 - 4 * j, shl_lo = 4 + 4 * j;
    const int sh_hi = 12 - 4 * j, shl_hi = 20 + 4 * j;
    const __m256i st_lo = _mm256_and_si256(
        _mm256_or_si256(_mm256_srlv_epi32(curv, _mm256_set1_epi32(sh_lo)),
                        _mm256_sllv_epi32(prevv, _mm256_set1_epi32(shl_lo))),
        mask16);
    const __m256i st_hi = _mm256_and_si256(
        _mm256_or_si256(_mm256_srlv_epi32(curv, _mm256_set1_epi32(sh_hi)),
                        _mm256_sllv_epi32(prevv, _mm256_set1_epi32(shl_hi))),
        mask16);
    w_lo = decode16_mul1_avx2(st_lo);
    w_hi = decode16_mul1_avx2(st_hi);
}

// Decode an EXL3 output-tile range [tb_lo, tb_hi) into the packed INT8-VNNI
// layout with per-128-block scales / row sums (identical to AVX-512 path).
static void decode_matrix_to_int8_packed_range_avx2(const Exl3MatrixHost& m, int8_t* out,
                                                    uint16_t* scales, int16_t* rowsums,
                                                    int tb_lo, int tb_hi, float* bmax,
                                                    float* winv_s, int32_t* rsum32) {
    const int I = m.I, O = m.O;
    const int TI = I / 16, TO = O / 16, NB = I / 128;
    if (tb_lo < 0) tb_lo = 0;
    if (tb_hi > TO) tb_hi = TO;
    if (tb_lo >= tb_hi) return;
    const uint32_t* trellis = reinterpret_cast<const uint32_t*>(m.trellis);
    const int tcount = tb_hi - tb_lo;
    const size_t entries = size_t(tcount) * NB * 16;
    std::memset(bmax, 0, entries * sizeof(float));
    std::memset(winv_s, 0, entries * sizeof(float));
    std::memset(rsum32, 0, entries * sizeof(int32_t));
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    // Pass 1: per-(output row, 128-block) max abs weight.
    for (int ta = 0; ta < TI; ++ta) {
        const int b = ta / 8;
        for (int tb = tb_lo; tb < tb_hi; ++tb) {
            const int tl = tb - tb_lo;
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            uint32_t cur_arr[4][8], prev_arr[4][8];
            load_perm_arrays(tp, cur_arr, prev_arr);
            __m256 vmax_lo = _mm256_setzero_ps();
            __m256 vmax_hi = _mm256_setzero_ps();
            for (int s = 0; s < 4; ++s) {
                const __m256i curv =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur_arr[s]));
                const __m256i prevv =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev_arr[s]));
                for (int j = 0; j < 4; ++j) {
                    __m256 wl, wh;
                    decode_tile_step_avx2(curv, prevv, j, wl, wh);
                    vmax_lo = _mm256_max_ps(vmax_lo, _mm256_and_ps(wl, absmask));
                    vmax_hi = _mm256_max_ps(vmax_hi, _mm256_and_ps(wh, absmask));
                }
            }
            float* mp = &bmax[(size_t(tl) * NB + b) * 16];
            _mm256_storeu_ps(mp, _mm256_max_ps(_mm256_loadu_ps(mp), vmax_lo));
            _mm256_storeu_ps(mp + 8, _mm256_max_ps(_mm256_loadu_ps(mp + 8), vmax_hi));
        }
    }
    // fp16 weight scales and exact reciprocal of the fp16-rounded scale.
    const size_t gbase = size_t(tb_lo) * NB * 16;
    for (size_t i = 0; i < entries; i += 8) {
        __m256 mx = _mm256_loadu_ps(&bmax[i]);
        mx = _mm256_max_ps(mx, _mm256_set1_ps(1e-12f));
        const __m256 sc = _mm256_mul_ps(mx, _mm256_set1_ps(1.0f / 127.0f));
        const __m128i sh = _mm256_cvtps_ph(sc, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(scales + gbase + i), sh);
        const __m256 s_back = _mm256_cvtph_ps(sh);
        _mm256_storeu_ps(&winv_s[i], _mm256_div_ps(_mm256_set1_ps(1.0f), s_back));
    }
    // Pass 2: quantize weights, pack VNNI layout, accumulate block row sums.
    const __m256i vlo = _mm256_set1_epi32(-127);
    const __m256i vhi = _mm256_set1_epi32(127);
    for (int ta = 0; ta < TI; ++ta) {
        const int b = ta / 8;
        const int tloc = ta & 7;
        for (int tb = tb_lo; tb < tb_hi; ++tb) {
            const int tl = tb - tb_lo;
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            uint32_t cur_arr[4][8], prev_arr[4][8];
            load_perm_arrays(tp, cur_arr, prev_arr);
            const size_t mb = (size_t(tl) * NB + b) * 16;
            const __m256 vinv_lo = _mm256_loadu_ps(&winv_s[mb]);
            const __m256 vinv_hi = _mm256_loadu_ps(&winv_s[mb + 8]);
            __m256i vsum_lo = _mm256_setzero_si256();
            __m256i vsum_hi = _mm256_setzero_si256();
            alignas(32) int8_t qbuf[16][16];
            for (int s = 0; s < 4; ++s) {
                const __m256i curv =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cur_arr[s]));
                const __m256i prevv =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(prev_arr[s]));
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    __m256 wl, wh;
                    decode_tile_step_avx2(curv, prevv, j, wl, wh);
                    __m256i ql = _mm256_cvtps_epi32(_mm256_mul_ps(wl, vinv_lo));
                    __m256i qh = _mm256_cvtps_epi32(_mm256_mul_ps(wh, vinv_hi));
                    ql = _mm256_min_epi32(_mm256_max_epi32(ql, vlo), vhi);
                    qh = _mm256_min_epi32(_mm256_max_epi32(qh, vlo), vhi);
                    vsum_lo = _mm256_add_epi32(vsum_lo, ql);
                    vsum_hi = _mm256_add_epi32(vsum_hi, qh);
                    const int rl = 2 * s + (j & 1) + ((j >> 1) ? 8 : 0);
                    const __m128i pl =
                        _mm_packs_epi32(_mm256_castsi256_si128(ql),
                                        _mm256_extracti128_si256(ql, 1));
                    const __m128i ph =
                        _mm_packs_epi32(_mm256_castsi256_si128(qh),
                                        _mm256_extracti128_si256(qh, 1));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(qbuf[rl]),
                                     _mm_packs_epi16(pl, pl));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(qbuf[rl] + 8),
                                     _mm_packs_epi16(ph, ph));
                }
            }
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(&rsum32[mb]),
                _mm256_add_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rsum32[mb])),
                                 vsum_lo));
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(&rsum32[mb + 8]),
                _mm256_add_epi32(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(&rsum32[mb + 8])),
                    vsum_hi));
            int8_t* dst = out + ((size_t(tb) * NB + b) * 32 + 4 * tloc) * 64;
            for (int cl = 0; cl < 4; ++cl) {
                for (int r = 0; r < 16; ++r) {
                    for (int i = 0; i < 4; ++i)
                        dst[size_t(cl) * 64 + size_t(r) * 4 + size_t(i)] =
                            qbuf[4 * cl + i][r];
                }
            }
        }
    }
    for (size_t i = 0; i < entries; ++i)
        rowsums[gbase + i] = static_cast<int16_t>(uint16_t(uint32_t(rsum32[i])));
}

// Quantize a row-major [O][I] float matrix into the packed INT8-VNNI layout.
static void quantize_f32_matrix_to_int8_packed_avx2(const float* __restrict__ W, int O, int I,
                                                    int8_t* __restrict__ out_weights,
                                                    uint16_t* __restrict__ out_scales,
                                                    int16_t* __restrict__ out_rowsums) {
    const int TO = O / 16, NB = I / 128;
    const __m256i vlo = _mm256_set1_epi32(-127);
    const __m256i vhi = _mm256_set1_epi32(127);
    const __m256 absmask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    alignas(32) int8_t qt[16][16];
    for (int tb = 0; tb < TO; ++tb) {
        for (int b = 0; b < NB; ++b) {
            alignas(32) float winv[16];
            const size_t meta = (size_t(tb) * NB + b) * 16;
            for (int r = 0; r < 16; ++r) {
                const float* w = W + size_t(tb * 16 + r) * I + size_t(b) * 128;
                __m256 vmax = _mm256_setzero_ps();
                for (int k = 0; k < 128; k += 8) {
                    const __m256 v = _mm256_loadu_ps(w + k);
                    vmax = _mm256_max_ps(vmax, _mm256_and_ps(v, absmask));
                }
                float mx = hmax8_ps(vmax);
                if (mx < 1e-12f) mx = 1e-12f;
                const float sc = mx * (1.0f / 127.0f);
                const uint16_t shb = float_to_half_bits(sc);
                out_scales[meta + r] = shb;
                winv[r] = 1.0f / half_to_float(shb);
            }
            alignas(32) int32_t rsum[16];
            for (int r = 0; r < 16; ++r) rsum[r] = 0;
            for (int tloc = 0; tloc < 8; ++tloc) {
                for (int r = 0; r < 16; ++r) {
                    const float* w = W + size_t(tb * 16 + r) * I + size_t(b) * 128 +
                                     size_t(tloc) * 16;
                    const __m256 vinv = _mm256_set1_ps(winv[r]);
                    __m256i ql = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(w), vinv));
                    __m256i qh = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(w + 8), vinv));
                    ql = _mm256_min_epi32(_mm256_max_epi32(ql, vlo), vhi);
                    qh = _mm256_min_epi32(_mm256_max_epi32(qh, vlo), vhi);
                    rsum[r] += hsum8_epi32(ql) + hsum8_epi32(qh);
                    const __m128i pl =
                        _mm_packs_epi32(_mm256_castsi256_si128(ql),
                                        _mm256_extracti128_si256(ql, 1));
                    const __m128i ph =
                        _mm_packs_epi32(_mm256_castsi256_si128(qh),
                                        _mm256_extracti128_si256(qh, 1));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(qt[r]),
                                     _mm_packs_epi16(pl, pl));
                    _mm_storel_epi64(reinterpret_cast<__m128i*>(qt[r] + 8),
                                     _mm_packs_epi16(ph, ph));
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

// ---------------------------------------------------------------------------
// Full expert forwards.
// ---------------------------------------------------------------------------
template <int M>
static void expert_forward_direct_m_avx2(const ExpertHost& ex, Scratch& sc,
                                         const float* const* xin, float* const* out,
                                         const float* wgt) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_avx2(xin[m], ex.gate.suh, 2048, sc.xrot + m * 2048);
        xr[m] = sc.xrot + m * 2048;
        yr[m] = sc.yg + m * 512;
    }
    direct_linear_m_avx2<M>(reinterpret_cast<const uint32_t*>(ex.gate.trellis), 2048, 512, xr,
                            yr);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_avx2(xin[m], ex.up.suh, 2048, sc.xrot + m * 2048);
        yr[m] = sc.yu + m * 512;
    }
    direct_linear_m_avx2<M>(reinterpret_cast<const uint32_t*>(ex.up.trellis), 2048, 512, xr, yr);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float* g = sc.yg + m * 512;
        float* u = sc.yu + m * 512;
        float* h = sc.h + m * 512;
        scale_svh_fwht128_avx2(g, 512, ex.gate.svh);
        scale_svh_fwht128_avx2(u, 512, ex.up.svh);
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    }
#pragma unroll
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_avx2(sc.h + m * 512, ex.down.suh, 512, sc.xd + m * 512);
        xr[m] = sc.xd + m * 512;
        yr[m] = sc.yd + m * 2048;
    }
    direct_linear_m_avx2<M>(reinterpret_cast<const uint32_t*>(ex.down.trellis), 512, 2048, xr,
                            yr);
#pragma unroll
    for (int m = 0; m < M; ++m) {
        float* yd = sc.yd + m * 2048;
        scale_svh_fwht128_avx2(yd, 2048, ex.down.svh);
        const float vw = wgt[m];
        float* o = out[m];
        for (int i = 0; i < 2048; ++i) o[i] = yd[i] * vw;
    }
}

// Quantized activations for M tokens into contiguous rows (stride I bytes) and
// per-token block scales sx[m][16].
static inline void quantize_tokens(const float* const* xr, int M, int I, uint8_t* act,
                                   float sx[kMaxBatch][16]) {
    for (int m = 0; m < M; ++m)
        quantize_act_to_buf_avx2(xr[m], I, act + size_t(m) * size_t(I), sx[m]);
}

static inline void int8_linear_tokens_avx2(const int8_t* W, const int16_t* rowsum,
                                           const uint16_t* wscale, int I, int O, int M,
                                           const uint8_t* act, const float sx[kMaxBatch][16],
                                           float* const* yrb) {
    const int og_count = O / 16;
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        const uint8_t* aptr[kMaxBatch];
        const float* sptr[kMaxBatch];
        float* yptr[kMaxBatch];
        for (int m = 0; m < rem; ++m) {
            aptr[m] = act + size_t(m0 + m) * size_t(I);
            sptr[m] = sx[m0 + m];
            yptr[m] = yrb[m0 + m];
        }
        if (rem >= 4) {
            int8_linear_q_mb_avx2<4>(W, wscale, I, 0, og_count, aptr, sptr, yptr);
            m0 += 4;
        } else if (rem == 3) {
            int8_linear_q_mb_avx2<3>(W, wscale, I, 0, og_count, aptr, sptr, yptr);
            m0 += 3;
        } else if (rem == 2) {
            int8_linear_q_mb_avx2<2>(W, wscale, I, 0, og_count, aptr, sptr, yptr);
            m0 += 2;
        } else {
            float* yr1[1] = {yptr[0]};
            int8_linear_q_m1_avx2(W, rowsum, wscale, I, 0, og_count, aptr[0], sptr[0], yr1[0]);
            m0 += 1;
        }
    }
}

static inline void fp16_linear_tokens_avx2(const uint16_t* W, int I, int O, int M,
                                           const float* const* xr, float* const* yrb) {
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 4) {
            fp16_linear_mb_avx2<4>(W, I, O, xr + m0, yrb + m0);
            m0 += 4;
        } else if (rem == 3) {
            fp16_linear_mb_avx2<3>(W, I, O, xr + m0, yrb + m0);
            m0 += 3;
        } else if (rem == 2) {
            fp16_linear_mb_avx2<2>(W, I, O, xr + m0, yrb + m0);
            m0 += 2;
        } else {
            fp16_linear_mb_avx2<1>(W, I, O, xr + m0, yrb + m0);
            m0 += 1;
        }
    }
}

template <int M>
static void expert_forward_int8_m_avx2(const ExpertHost& ex, const int8_t* wgate,
                                       const int8_t* wup, const int8_t* wdown,
                                       const uint16_t* sgate, const uint16_t* sup,
                                       const uint16_t* sdown, const int16_t* gsum,
                                       const int16_t* usum, const int16_t* dsum, Scratch& sc,
                                       const float* const* xin, float* const* out,
                                       const float* wgt, bool xf16, bool of16) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
    alignas(64) float sx[kMaxBatch][16];
    for (int m = 0; m < M; ++m) {
        if (xf16)
            rotate_suh_fwht128_f16_avx2(reinterpret_cast<const uint16_t*>(xin[m]),
                                        ex.gate.suh, 2048, sc.xrot + m * 2048);
        else
            rotate_suh_fwht128_avx2(xin[m], ex.gate.suh, 2048, sc.xrot + m * 2048);
        xr[m] = sc.xrot + m * 2048;
        yr[m] = sc.yg + m * 512;
    }
    quantize_tokens(xr, M, 2048, sc.act, sx);
    int8_linear_tokens_avx2(wgate, gsum, sgate, 2048, 512, M, sc.act, sx, yr);
    for (int m = 0; m < M; ++m) {
        if (xf16)
            rotate_suh_fwht128_f16_avx2(reinterpret_cast<const uint16_t*>(xin[m]),
                                        ex.up.suh, 2048, sc.xrot + m * 2048);
        else
            rotate_suh_fwht128_avx2(xin[m], ex.up.suh, 2048, sc.xrot + m * 2048);
        xr[m] = sc.xrot + m * 2048;
        yr[m] = sc.yu + m * 512;
    }
    quantize_tokens(xr, M, 2048, sc.act, sx);
    int8_linear_tokens_avx2(wup, usum, sup, 2048, 512, M, sc.act, sx, yr);
    for (int m = 0; m < M; ++m) {
        float* g = sc.yg + m * 512;
        float* u = sc.yu + m * 512;
        float* h = sc.h + m * 512;
        scale_svh_fwht128_avx2(g, 512, ex.gate.svh);
        scale_svh_fwht128_avx2(u, 512, ex.up.svh);
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    }
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_avx2(sc.h + m * 512, ex.down.suh, 512, sc.xd + m * 512);
        xr[m] = sc.xd + m * 512;
        yr[m] = sc.yd + m * 2048;
    }
    quantize_tokens(xr, M, 512, sc.act, sx);
    int8_linear_tokens_avx2(wdown, dsum, sdown, 512, 2048, M, sc.act, sx, yr);
    for (int m = 0; m < M; ++m) {
        float* yd = sc.yd + m * 2048;
        scale_svh_fwht128_avx2(yd, 2048, ex.down.svh);
        const float vw = wgt[m];
        if (of16) {
            uint16_t* o16 = reinterpret_cast<uint16_t*>(out[m]);
            const __m256 vw8 = _mm256_set1_ps(vw);
            for (int i = 0; i < 2048; i += 8) {
                const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(yd + i), vw8);
                const __m128i h =
                    _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(o16 + i), h);
            }
        } else {
            float* o = out[m];
            for (int i = 0; i < 2048; ++i) o[i] = yd[i] * vw;
        }
    }
}

template <int M>
static void expert_forward_fp16_m_avx2(const uint16_t* __restrict__ wg,
                                       const uint16_t* __restrict__ wu,
                                       const uint16_t* __restrict__ wd, Scratch& sc,
                                       const float* const* xin, float* const* out,
                                       const float* wgt) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
    for (int m = 0; m < M; ++m) {
        xr[m] = xin[m];
        yr[m] = sc.yg + m * 512;
    }
    fp16_linear_tokens_avx2(wg, 2048, 512, M, xr, yr);
    for (int m = 0; m < M; ++m) yr[m] = sc.yu + m * 512;
    fp16_linear_tokens_avx2(wu, 2048, 512, M, xr, yr);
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
    fp16_linear_tokens_avx2(wd, 512, 2048, M, xr, yr);
    for (int m = 0; m < M; ++m) {
        const float vw = wgt[m];
        const float* yd = sc.yd + m * 2048;
        float* o = out[m];
        for (int i = 0; i < 2048; ++i) o[i] = yd[i] * vw;
    }
}

int validate_mul1_impl_avx2(const float* lut) {
    int mism = 0;
    for (int base = 0; base < 65536; base += 16) {
        alignas(32) uint32_t st[16];
        alignas(32) float fv[16];
        for (int i = 0; i < 16; ++i) st[i] = uint32_t(base + i);
        for (int h = 0; h < 2; ++h) {
            const __m256i sv =
                _mm256_load_si256(reinterpret_cast<const __m256i*>(st + 8 * h));
            _mm256_store_ps(fv + 8 * h, decode16_mul1_avx2(sv));
        }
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
void be_fwht128(float* v) { fwht128_avx2(v); }
void be_f32_to_f16(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(src + i);
        const __m128i h =
            _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = float_to_half_bits(src[i]);
}
void be_rotate(const float* x, const uint16_t* suh, int I, float* out) {
    rotate_suh_fwht128_avx2(x, suh, I, out);
}
void be_rotate_f16(const uint16_t* x, const uint16_t* suh, int I, float* out) {
    rotate_suh_fwht128_f16_avx2(x, suh, I, out);
}
void be_scale(float* y, int O, const uint16_t* svh) { scale_svh_fwht128_avx2(y, O, svh); }
void be_quant_act(const float* x, int I, uint8_t* act, float* sx) {
    quantize_act_to_buf_avx2(x, I, act, sx);
}
void be_int8_q_m1(const int8_t* W, const int16_t* rowsum, const uint16_t* wscale, int I,
                  int og_begin, int og_count, const uint8_t* act, const float* sx,
                  float* yr) {
    int8_linear_q_m1_avx2(W, rowsum, wscale, I, og_begin, og_count, act, sx, yr);
}
void be_quant_f32_mat(const float* W, int O, int I, int8_t* ow, uint16_t* osc, int16_t* ors) {
    quantize_f32_matrix_to_int8_packed_avx2(W, O, I, ow, osc, ors);
}
void be_decode_range(const Exl3MatrixHost& m, int8_t* out, uint16_t* scales, int16_t* rowsums,
                     int tb_lo, int tb_hi, float* bmax, float* winv_s, int32_t* rsum32) {
    decode_matrix_to_int8_packed_range_avx2(m, out, scales, rowsums, tb_lo, tb_hi, bmax,
                                            winv_s, rsum32);
}
void be_forward_direct(int M, const ExpertHost& ex, Scratch& sc, const float* const* xin,
                       float* const* out, const float* wgt) {
    switch (M) {
        case 1: expert_forward_direct_m_avx2<1>(ex, sc, xin, out, wgt); break;
        case 2: expert_forward_direct_m_avx2<2>(ex, sc, xin, out, wgt); break;
        case 3: expert_forward_direct_m_avx2<3>(ex, sc, xin, out, wgt); break;
        case 4: expert_forward_direct_m_avx2<4>(ex, sc, xin, out, wgt); break;
        case 5: expert_forward_direct_m_avx2<5>(ex, sc, xin, out, wgt); break;
        case 6: expert_forward_direct_m_avx2<6>(ex, sc, xin, out, wgt); break;
        case 7: expert_forward_direct_m_avx2<7>(ex, sc, xin, out, wgt); break;
        case 8: expert_forward_direct_m_avx2<8>(ex, sc, xin, out, wgt); break;
        default: break;
    }
}
void be_forward_int8(int M, bool xf16, bool of16, const ExpertHost& ex, const int8_t* wg,
                     const int8_t* wu, const int8_t* wd, const uint16_t* sg,
                     const uint16_t* su, const uint16_t* sd, const int16_t* gs,
                     const int16_t* us, const int16_t* ds, Scratch& sc,
                     const float* const* xin, float* const* out, const float* wgt) {
    // W7B: kMaxBatch is 32; AVX2 keeps the 16-row kernel and runs two chained
    // batches (bit-identical per-row math).
    if (M > 16) {
        const float* xin0[kMaxBatch];
        float* out0[kMaxBatch];
        float wgt0[kMaxBatch];
        for (int i = 0; i < 16; ++i) {
            xin0[i] = xin[i];
            out0[i] = out[i];
            wgt0[i] = wgt[i];
        }
        be_forward_int8(16, xf16, of16, ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin0, out0,
                        wgt0);
        const int m1 = M - 16;
        for (int i = 0; i < m1; ++i) {
            xin0[i] = xin[16 + i];
            out0[i] = out[16 + i];
            wgt0[i] = wgt[16 + i];
        }
        be_forward_int8(m1, xf16, of16, ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin0, out0,
                        wgt0);
        return;
    }
    switch (M) {
        case 1: expert_forward_int8_m_avx2<1>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 2: expert_forward_int8_m_avx2<2>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 3: expert_forward_int8_m_avx2<3>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 4: expert_forward_int8_m_avx2<4>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 5: expert_forward_int8_m_avx2<5>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 6: expert_forward_int8_m_avx2<6>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 7: expert_forward_int8_m_avx2<7>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 8: expert_forward_int8_m_avx2<8>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 9: expert_forward_int8_m_avx2<9>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 10: expert_forward_int8_m_avx2<10>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 11: expert_forward_int8_m_avx2<11>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 12: expert_forward_int8_m_avx2<12>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 13: expert_forward_int8_m_avx2<13>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 14: expert_forward_int8_m_avx2<14>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 15: expert_forward_int8_m_avx2<15>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        case 16: expert_forward_int8_m_avx2<16>(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, xin, out, wgt, xf16, of16); break;
        default: break;
    }
}
void be_forward_fp16(int M, const uint16_t* wg, const uint16_t* wu, const uint16_t* wd,
                     Scratch& sc, const float* const* xin, float* const* out,
                     const float* wgt) {
    switch (M) {
        case 1: expert_forward_fp16_m_avx2<1>(wg, wu, wd, sc, xin, out, wgt); break;
        case 2: expert_forward_fp16_m_avx2<2>(wg, wu, wd, sc, xin, out, wgt); break;
        case 3: expert_forward_fp16_m_avx2<3>(wg, wu, wd, sc, xin, out, wgt); break;
        case 4: expert_forward_fp16_m_avx2<4>(wg, wu, wd, sc, xin, out, wgt); break;
        case 5: expert_forward_fp16_m_avx2<5>(wg, wu, wd, sc, xin, out, wgt); break;
        case 6: expert_forward_fp16_m_avx2<6>(wg, wu, wd, sc, xin, out, wgt); break;
        case 7: expert_forward_fp16_m_avx2<7>(wg, wu, wd, sc, xin, out, wgt); break;
        case 8: expert_forward_fp16_m_avx2<8>(wg, wu, wd, sc, xin, out, wgt); break;
        case 9: expert_forward_fp16_m_avx2<9>(wg, wu, wd, sc, xin, out, wgt); break;
        case 10: expert_forward_fp16_m_avx2<10>(wg, wu, wd, sc, xin, out, wgt); break;
        case 11: expert_forward_fp16_m_avx2<11>(wg, wu, wd, sc, xin, out, wgt); break;
        case 12: expert_forward_fp16_m_avx2<12>(wg, wu, wd, sc, xin, out, wgt); break;
        case 13: expert_forward_fp16_m_avx2<13>(wg, wu, wd, sc, xin, out, wgt); break;
        case 14: expert_forward_fp16_m_avx2<14>(wg, wu, wd, sc, xin, out, wgt); break;
        case 15: expert_forward_fp16_m_avx2<15>(wg, wu, wd, sc, xin, out, wgt); break;
        case 16: expert_forward_fp16_m_avx2<16>(wg, wu, wd, sc, xin, out, wgt); break;
        default: break;
    }
}

const Backend kBackend = {
    "avx2",
    be_fwht128,
    be_rotate,
    be_scale,
    be_quant_act,
    be_int8_q_m1,
    be_quant_f32_mat,
    be_decode_range,
    be_forward_direct,
    be_forward_int8,
    be_rotate_f16,
    be_forward_fp16,
    validate_mul1_impl_avx2,
    be_f32_to_f16,
    fp16_linear_row_range_avx2,
};

}  // namespace

const Backend& backend_avx2() { return kBackend; }

}  // namespace cold
}  // namespace q4
