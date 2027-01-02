// Phase 8F: scalar cold-expert backend (Q4_CPU_ISA=scalar fallback).
// No SIMD intrinsics; bit-identical to the AVX-512 VNNI and AVX2 backends
// (explicit std::fmaf and the exact 16-lane reduction tree).

#include "kernels/cpu/cold_expert_kernels.h"

#include "common/half.h"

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

// Exact match for _mm512_reduce_add_ps over 16 lanes.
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

static inline float decode16_mul1_scalar(uint32_t st) {
    const uint32_t p = st * 0x83DCD12Du;
    const uint32_t b =
        (p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + ((p >> 24) & 255u);
    const int32_t num = int32_t(b * 887u) - 452608;
    const float f = float(num) * (1.0f / 131072.0f);
    return half_to_float(float_to_half_bits(f));
}

static void fwht128_scalar(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 128; ++i) v[i] *= kHadScale;
}

static void rotate_suh_fwht128_scalar(const float* x, const uint16_t* suh, int I, float* out) {
    for (int b = 0; b < I; b += 128) {
        for (int k = 0; k < 128; ++k) out[b + k] = x[b + k] * half_to_float(suh[b + k]);
        fwht128_scalar(out + b);
    }
}

static void rotate_suh_fwht128_f16_scalar(const uint16_t* x, const uint16_t* suh, int I,
                                          float* out) {
    for (int b = 0; b < I; b += 128) {
        for (int k = 0; k < 128; ++k)
            out[b + k] = half_to_float(x[b + k]) * half_to_float(suh[b + k]);
        fwht128_scalar(out + b);
    }
}

static void scale_svh_fwht128_scalar(float* y, int O, const uint16_t* svh) {
    for (int b = 0; b < O; b += 128) {
        fwht128_scalar(y + b);
        for (int k = 0; k < 128; ++k) y[b + k] *= half_to_float(svh[b + k]);
    }
}

static void quantize_act_to_buf_scalar(const float* x, int I, uint8_t* act, float* sx) {
    const int NB = I / 128;
    for (int b = 0; b < NB; ++b) {
        const float* xb = x + b * 128;
        float mx = 0.0f;
        for (int k = 0; k < 128; ++k) {
            const float a = std::fabs(xb[k]);
            if (a > mx) mx = a;
        }
        if (mx < 1e-30f) mx = 1e-30f;
        sx[b] = mx / 127.0f;
        const float inv = 127.0f / mx;
        uint8_t* dst = act + size_t(b) * 128;
        for (int k = 0; k < 128; ++k) {
            long qi = std::lrintf(xb[k] * inv);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst[k] = uint8_t(int(qi) + 128);
        }
    }
}

static void int8_linear_q_m1_scalar(const int8_t* __restrict__ W,
                                    const int16_t* __restrict__ rowsum,
                                    const uint16_t* __restrict__ wscale, int I, int og_begin,
                                    int og_count, const uint8_t* __restrict__ act,
                                    const float* __restrict__ sx, float* __restrict__ yr) {
    (void)rowsum;
    const int NB = I / 128;
    for (int og = 0; og < og_count; ++og) {
        const int ogg = og_begin + og;
        const int8_t* wbase = W + size_t(ogg) * NB * 32 * 64;
        const uint16_t* sbase = wscale + size_t(ogg) * NB * 16;
        for (int r = 0; r < 16; ++r) {
            float outv = 0.0f;
            for (int b = 0; b < NB; ++b) {
                const int8_t* wb = wbase + size_t(b) * 32 * 64;
                const uint8_t* ab = act + size_t(b) * 128;
                int32_t acc = 0;
                for (int c = 0; c < 32; ++c) {
                    const int8_t* wr = wb + size_t(c) * 64 + size_t(r) * 4;
                    const uint8_t* ar = ab + c * 4;
                    for (int j = 0; j < 4; ++j)
                        acc += int32_t(wr[j]) * (int32_t(ar[j]) - 128);
                }
                const float sw = half_to_float(sbase[size_t(b) * 16 + r]);
                const float sc = sw * sx[b];
                outv = std::fmaf(float(acc), sc, outv);
            }
            yr[size_t(og) * 16 + r] = outv;
        }
    }
}

static void direct_linear_m_scalar(const uint32_t* __restrict__ trellis, int I, int O, int M,
                                   const float* const* __restrict__ xr,
                                   float* const* __restrict__ yr) {
    const int TI = I / 16, TO = O / 16;
    for (int m = 0; m < M; ++m) std::memset(yr[m], 0, size_t(O) * sizeof(float));
    alignas(64) float wbuf[16];
    for (int ta = 0; ta < TI; ++ta) {
        for (int tb = 0; tb < TO; ++tb) {
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            alignas(64) float acc[kMaxBatch][16];
            for (int m = 0; m < M; ++m)
                for (int l = 0; l < 16; ++l) acc[m][l] = 0.0f;
            for (int s = 0; s < 4; ++s) {
                uint32_t cur[8], prev[8];
                for (int l = 0; l < 8; ++l) {
                    cur[l] = tp[(s + 4 * l) & 31];
                    prev[l] = tp[(s + 4 * l + 31) & 31];
                }
                for (int j = 0; j < 4; ++j) {
                    const int sh_lo = 28 - 4 * j, shl_lo = 4 + 4 * j;
                    const int sh_hi = 12 - 4 * j, shl_hi = 20 + 4 * j;
                    for (int l = 0; l < 8; ++l) {
                        const uint32_t plo = shl_lo >= 32 ? 0u : (prev[l] << shl_lo);
                        const uint32_t phi = shl_hi >= 32 ? 0u : (prev[l] << shl_hi);
                        const uint32_t st_lo = ((cur[l] >> sh_lo) | plo) & 0xFFFFu;
                        const uint32_t st_hi = ((cur[l] >> sh_hi) | phi) & 0xFFFFu;
                        wbuf[l] = decode16_mul1_scalar(st_lo);
                        wbuf[8 + l] = decode16_mul1_scalar(st_hi);
                    }
                    const int row = 16 * ta + 2 * s + (j & 1) + ((j >> 1) ? 8 : 0);
                    for (int m = 0; m < M; ++m) {
                        const float xv = xr[m][row];
                        for (int l = 0; l < 16; ++l)
                            acc[m][l] = std::fmaf(wbuf[l], xv, acc[m][l]);
                    }
                }
            }
            const int col = 16 * tb;
            for (int m = 0; m < M; ++m)
                for (int l = 0; l < 16; ++l)
                    yr[m][col + l] = yr[m][col + l] + acc[m][l];
        }
    }
}

// Advances one 16-row input step (s,j) into wbuf[16] (16 output rows).
static inline void decode_tile_step_scalar(const uint32_t cur[8], const uint32_t prev[8],
                                           int j, float wbuf[16]) {
    const int sh_lo = 28 - 4 * j, shl_lo = 4 + 4 * j;
    const int sh_hi = 12 - 4 * j, shl_hi = 20 + 4 * j;
    for (int l = 0; l < 8; ++l) {
        const uint32_t plo = shl_lo >= 32 ? 0u : (prev[l] << shl_lo);
        const uint32_t phi = shl_hi >= 32 ? 0u : (prev[l] << shl_hi);
        const uint32_t st_lo = ((cur[l] >> sh_lo) | plo) & 0xFFFFu;
        const uint32_t st_hi = ((cur[l] >> sh_hi) | phi) & 0xFFFFu;
        wbuf[l] = decode16_mul1_scalar(st_lo);
        wbuf[8 + l] = decode16_mul1_scalar(st_hi);
    }
}

static void decode_matrix_to_int8_packed_range_scalar(const Exl3MatrixHost& m, int8_t* out,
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
    // Pass 1: per-(output row, 128-block) max abs weight.
    for (int ta = 0; ta < TI; ++ta) {
        const int b = ta / 8;
        for (int tb = tb_lo; tb < tb_hi; ++tb) {
            const int tl = tb - tb_lo;
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            float* mp = &bmax[(size_t(tl) * NB + b) * 16];
            for (int s = 0; s < 4; ++s) {
                uint32_t cur[8], prev[8];
                for (int l = 0; l < 8; ++l) {
                    cur[l] = tp[(s + 4 * l) & 31];
                    prev[l] = tp[(s + 4 * l + 31) & 31];
                }
                for (int j = 0; j < 4; ++j) {
                    float wbuf[16];
                    decode_tile_step_scalar(cur, prev, j, wbuf);
                    for (int l = 0; l < 16; ++l) {
                        const float a = std::fabs(wbuf[l]);
                        if (a > mp[l]) mp[l] = a;
                    }
                }
            }
        }
    }
    // fp16 weight scales and exact reciprocal of the fp16-rounded scale.
    const size_t gbase = size_t(tb_lo) * NB * 16;
    for (size_t i = 0; i < entries; ++i) {
        float mx = bmax[i];
        if (mx < 1e-12f) mx = 1e-12f;
        const float sc = mx * (1.0f / 127.0f);
        const uint16_t sh = float_to_half_bits(sc);
        scales[gbase + i] = sh;
        winv_s[i] = 1.0f / half_to_float(sh);
    }
    // Pass 2: quantize weights, pack VNNI layout, accumulate block row sums.
    const int8_t* dummy = nullptr;
    (void)dummy;
    for (int ta = 0; ta < TI; ++ta) {
        const int b = ta / 8;
        const int tloc = ta & 7;
        for (int tb = tb_lo; tb < tb_hi; ++tb) {
            const int tl = tb - tb_lo;
            const uint32_t* tp = trellis + (size_t(ta) * TO + tb) * 32;
            const size_t mb = (size_t(tl) * NB + b) * 16;
            alignas(64) int8_t qbuf[16][16];
            for (int s = 0; s < 4; ++s) {
                uint32_t cur[8], prev[8];
                for (int l = 0; l < 8; ++l) {
                    cur[l] = tp[(s + 4 * l) & 31];
                    prev[l] = tp[(s + 4 * l + 31) & 31];
                }
                for (int j = 0; j < 4; ++j) {
                    float wbuf[16];
                    decode_tile_step_scalar(cur, prev, j, wbuf);
                    const int rl = 2 * s + (j & 1) + ((j >> 1) ? 8 : 0);
                    for (int l = 0; l < 16; ++l) {
                        long qi = std::lrintf(wbuf[l] * winv_s[mb + l]);
                        if (qi > 127) qi = 127;
                        if (qi < -127) qi = -127;
                        const int q = int(qi);
                        qbuf[rl][l] = int8_t(q);
                        rsum32[mb + l] += q;
                    }
                }
            }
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

static void quantize_f32_matrix_to_int8_packed_scalar(const float* __restrict__ W, int O, int I,
                                                      int8_t* __restrict__ out_weights,
                                                      uint16_t* __restrict__ out_scales,
                                                      int16_t* __restrict__ out_rowsums) {
    const int TO = O / 16, NB = I / 128;
    alignas(64) int8_t qt[16][16];
    for (int tb = 0; tb < TO; ++tb) {
        for (int b = 0; b < NB; ++b) {
            alignas(64) float winv[16];
            const size_t meta = (size_t(tb) * NB + b) * 16;
            for (int r = 0; r < 16; ++r) {
                const float* w = W + size_t(tb * 16 + r) * I + size_t(b) * 128;
                float mx = 0.0f;
                for (int k = 0; k < 128; ++k) {
                    const float a = std::fabs(w[k]);
                    if (a > mx) mx = a;
                }
                if (mx < 1e-12f) mx = 1e-12f;
                const float sc = mx * (1.0f / 127.0f);
                const uint16_t shb = float_to_half_bits(sc);
                out_scales[meta + r] = shb;
                winv[r] = 1.0f / half_to_float(shb);
            }
            int32_t rsum[16];
            for (int r = 0; r < 16; ++r) rsum[r] = 0;
            for (int tloc = 0; tloc < 8; ++tloc) {
                for (int r = 0; r < 16; ++r) {
                    const float* w = W + size_t(tb * 16 + r) * I + size_t(b) * 128 +
                                     size_t(tloc) * 16;
                    for (int k = 0; k < 16; ++k) {
                        long qi = std::lrintf(w[k] * winv[r]);
                        if (qi > 127) qi = 127;
                        if (qi < -127) qi = -127;
                        const int q = int(qi);
                        rsum[r] += q;
                        qt[r][k] = int8_t(q);
                    }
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

// Quantize a full [O][I] matrix for one token into yr[O].
static void int8_linear_one_scalar(const int8_t* W, const int16_t* rowsum,
                                   const uint16_t* wscale, int I, int O, const uint8_t* act,
                                   const float* sx, float* yr) {
    int8_linear_q_m1_scalar(W, rowsum, wscale, I, 0, O / 16, act, sx, yr);
}

static void expert_forward_direct_m_scalar(const ExpertHost& ex, Scratch& sc, int M,
                                           const float* const* xin, float* const* out,
                                           const float* wgt) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_scalar(xin[m], ex.gate.suh, 2048, sc.xrot + m * 2048);
        xr[m] = sc.xrot + m * 2048;
        yr[m] = sc.yg + m * 512;
    }
    direct_linear_m_scalar(reinterpret_cast<const uint32_t*>(ex.gate.trellis), 2048, 512, M, xr,
                           yr);
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_scalar(xin[m], ex.up.suh, 2048, sc.xrot + m * 2048);
        yr[m] = sc.yu + m * 512;
    }
    direct_linear_m_scalar(reinterpret_cast<const uint32_t*>(ex.up.trellis), 2048, 512, M, xr,
                           yr);
    for (int m = 0; m < M; ++m) {
        float* g = sc.yg + m * 512;
        float* u = sc.yu + m * 512;
        float* h = sc.h + m * 512;
        scale_svh_fwht128_scalar(g, 512, ex.gate.svh);
        scale_svh_fwht128_scalar(u, 512, ex.up.svh);
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    }
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_scalar(sc.h + m * 512, ex.down.suh, 512, sc.xd + m * 512);
        xr[m] = sc.xd + m * 512;
        yr[m] = sc.yd + m * 2048;
    }
    direct_linear_m_scalar(reinterpret_cast<const uint32_t*>(ex.down.trellis), 512, 2048, M, xr,
                           yr);
    for (int m = 0; m < M; ++m) {
        float* yd = sc.yd + m * 2048;
        scale_svh_fwht128_scalar(yd, 2048, ex.down.svh);
        const float vw = wgt[m];
        float* o = out[m];
        for (int i = 0; i < 2048; ++i) o[i] = yd[i] * vw;
    }
}

static void expert_forward_int8_m_scalar(const ExpertHost& ex, const int8_t* wgate,
                                         const int8_t* wup, const int8_t* wdown,
                                         const uint16_t* sgate, const uint16_t* sup,
                                         const uint16_t* sdown, const int16_t* gsum,
                                         const int16_t* usum, const int16_t* dsum, Scratch& sc,
                                         int M, const float* const* xin, float* const* out,
                                         const float* wgt, bool xf16, bool of16) {
    alignas(64) float sx[kMaxBatch][16];
    for (int m = 0; m < M; ++m) {
        if (xf16)
            rotate_suh_fwht128_f16_scalar(reinterpret_cast<const uint16_t*>(xin[m]),
                                          ex.gate.suh, 2048, sc.xrot + m * 2048);
        else
            rotate_suh_fwht128_scalar(xin[m], ex.gate.suh, 2048, sc.xrot + m * 2048);
        quantize_act_to_buf_scalar(sc.xrot + m * 2048, 2048, sc.act + size_t(m) * 2048, sx[m]);
        int8_linear_one_scalar(wgate, gsum, sgate, 2048, 512, sc.act + size_t(m) * 2048, sx[m],
                               sc.yg + m * 512);
    }
    for (int m = 0; m < M; ++m) {
        if (xf16)
            rotate_suh_fwht128_f16_scalar(reinterpret_cast<const uint16_t*>(xin[m]),
                                          ex.up.suh, 2048, sc.xrot + m * 2048);
        else
            rotate_suh_fwht128_scalar(xin[m], ex.up.suh, 2048, sc.xrot + m * 2048);
        quantize_act_to_buf_scalar(sc.xrot + m * 2048, 2048, sc.act + size_t(m) * 2048, sx[m]);
        int8_linear_one_scalar(wup, usum, sup, 2048, 512, sc.act + size_t(m) * 2048, sx[m],
                               sc.yu + m * 512);
    }
    for (int m = 0; m < M; ++m) {
        float* g = sc.yg + m * 512;
        float* u = sc.yu + m * 512;
        float* h = sc.h + m * 512;
        scale_svh_fwht128_scalar(g, 512, ex.gate.svh);
        scale_svh_fwht128_scalar(u, 512, ex.up.svh);
        for (int i = 0; i < 512; ++i) {
            const float gv = g[i];
            h[i] = (gv / (1.0f + std::exp(-gv))) * u[i];
        }
    }
    for (int m = 0; m < M; ++m) {
        rotate_suh_fwht128_scalar(sc.h + m * 512, ex.down.suh, 512, sc.xd + m * 512);
        quantize_act_to_buf_scalar(sc.xd + m * 512, 512, sc.act + size_t(m) * 512, sx[m]);
        int8_linear_one_scalar(wdown, dsum, sdown, 512, 2048, sc.act + size_t(m) * 512, sx[m],
                               sc.yd + m * 2048);
    }
    for (int m = 0; m < M; ++m) {
        float* yd = sc.yd + m * 2048;
        scale_svh_fwht128_scalar(yd, 2048, ex.down.svh);
        const float vw = wgt[m];
        if (of16) {
            uint16_t* o16 = reinterpret_cast<uint16_t*>(out[m]);
            for (int i = 0; i < 2048; ++i) o16[i] = float_to_half_bits(yd[i] * vw);
        } else {
            float* o = out[m];
            for (int i = 0; i < 2048; ++i) o[i] = yd[i] * vw;
        }
    }
}

static void fp16_linear_m_scalar(const uint16_t* __restrict__ W, int I, int O, int M,
                                 const float* const* __restrict__ xr,
                                 float* const* __restrict__ yr) {
    for (int o = 0; o < O; ++o) {
        const uint16_t* __restrict__ row = W + size_t(o) * size_t(I);
        for (int m = 0; m < M; ++m) {
            float acc[16];
            for (int j = 0; j < 16; ++j) acc[j] = 0.0f;
            for (int i = 0; i < I; i += 16) {
                for (int j = 0; j < 16; ++j) {
                    const float w = half_to_float(row[i + j]);
                    acc[j] = std::fmaf(w, xr[m][i + j], acc[j]);
                }
            }
            yr[m][o] = reduce16_lanes(acc);
        }
    }
}

template <int MB>
static void fp16_linear_row_range_m_scalar(const uint16_t* __restrict__ W, int I, int o0,
                                           int nrows, const float* const* __restrict__ xr,
                                           float* const* __restrict__ yr) {
    for (int o = o0; o < o0 + nrows; ++o) {
        const uint16_t* __restrict__ row = W + size_t(o) * size_t(I);
        float acc[MB][16];
        for (int m = 0; m < MB; ++m)
            for (int j = 0; j < 16; ++j) acc[m][j] = 0.0f;
        for (int i = 0; i < I; i += 16) {
            for (int j = 0; j < 16; ++j) {
                const float w = half_to_float(row[i + j]);
                for (int m = 0; m < MB; ++m)
                    acc[m][j] = std::fmaf(w, xr[m][i + j], acc[m][j]);
            }
        }
        for (int m = 0; m < MB; ++m) yr[m][o - o0] = reduce16_lanes(acc[m]);
    }
}

static void fp16_linear_row_range_scalar(const uint16_t* __restrict__ W, int I, int o0,
                                         int nrows, int M, const float* const* __restrict__ xr,
                                         float* const* __restrict__ yr) {
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 4) {
            fp16_linear_row_range_m_scalar<4>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 4;
        } else if (rem == 3) {
            fp16_linear_row_range_m_scalar<3>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 3;
        } else if (rem == 2) {
            fp16_linear_row_range_m_scalar<2>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 2;
        } else {
            fp16_linear_row_range_m_scalar<1>(W, I, o0, nrows, xr + m0, yr + m0);
            m0 += 1;
        }
    }
}

static void expert_forward_fp16_m_scalar(const uint16_t* __restrict__ wg,
                                         const uint16_t* __restrict__ wu,
                                         const uint16_t* __restrict__ wd, Scratch& sc, int M,
                                         const float* const* xin, float* const* out,
                                         const float* wgt) {
    const float* xr[kMaxBatch];
    float* yr[kMaxBatch];
    for (int m = 0; m < M; ++m) {
        xr[m] = xin[m];
        yr[m] = sc.yg + m * 512;
    }
    fp16_linear_m_scalar(wg, 2048, 512, M, xr, yr);
    for (int m = 0; m < M; ++m) yr[m] = sc.yu + m * 512;
    fp16_linear_m_scalar(wu, 2048, 512, M, xr, yr);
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
    fp16_linear_m_scalar(wd, 512, 2048, M, xr, yr);
    for (int m = 0; m < M; ++m) {
        const float vw = wgt[m];
        const float* yd = sc.yd + m * 2048;
        float* o = out[m];
        for (int i = 0; i < 2048; ++i) o[i] = yd[i] * vw;
    }
}

int validate_mul1_impl_scalar(const float* lut) {
    int mism = 0;
    for (uint32_t s = 0; s < 65536; ++s) {
        const float f = decode16_mul1_scalar(s);
        uint32_t a, b;
        std::memcpy(&a, &f, 4);
        std::memcpy(&b, &lut[s], 4);
        if (a != b) ++mism;
    }
    return mism;
}

// ---- Backend table glue ----
void be_fwht128(float* v) { fwht128_scalar(v); }
void be_f32_to_f16(const float* src, uint16_t* dst, int n) {
    for (int i = 0; i < n; ++i) dst[i] = float_to_half_bits(src[i]);
}
void be_rotate(const float* x, const uint16_t* suh, int I, float* out) {
    rotate_suh_fwht128_scalar(x, suh, I, out);
}
void be_rotate_f16(const uint16_t* x, const uint16_t* suh, int I, float* out) {
    rotate_suh_fwht128_f16_scalar(x, suh, I, out);
}
void be_scale(float* y, int O, const uint16_t* svh) { scale_svh_fwht128_scalar(y, O, svh); }
void be_quant_act(const float* x, int I, uint8_t* act, float* sx) {
    quantize_act_to_buf_scalar(x, I, act, sx);
}
void be_int8_q_m1(const int8_t* W, const int16_t* rowsum, const uint16_t* wscale, int I,
                  int og_begin, int og_count, const uint8_t* act, const float* sx,
                  float* yr) {
    int8_linear_q_m1_scalar(W, rowsum, wscale, I, og_begin, og_count, act, sx, yr);
}
void be_quant_f32_mat(const float* W, int O, int I, int8_t* ow, uint16_t* osc, int16_t* ors) {
    quantize_f32_matrix_to_int8_packed_scalar(W, O, I, ow, osc, ors);
}
void be_decode_range(const Exl3MatrixHost& m, int8_t* out, uint16_t* scales, int16_t* rowsums,
                     int tb_lo, int tb_hi, float* bmax, float* winv_s, int32_t* rsum32) {
    decode_matrix_to_int8_packed_range_scalar(m, out, scales, rowsums, tb_lo, tb_hi, bmax,
                                              winv_s, rsum32);
}
void be_forward_direct(int M, const ExpertHost& ex, Scratch& sc, const float* const* xin,
                       float* const* out, const float* wgt) {
    expert_forward_direct_m_scalar(ex, sc, M, xin, out, wgt);
}
void be_forward_int8(int M, bool xf16, bool of16, const ExpertHost& ex, const int8_t* wg,
                     const int8_t* wu, const int8_t* wd, const uint16_t* sg,
                     const uint16_t* su, const uint16_t* sd, const int16_t* gs,
                     const int16_t* us, const int16_t* ds, Scratch& sc,
                     const float* const* xin, float* const* out, const float* wgt) {
    expert_forward_int8_m_scalar(ex, wg, wu, wd, sg, su, sd, gs, us, ds, sc, M, xin, out, wgt,
                                 xf16, of16);
}
void be_forward_fp16(int M, const uint16_t* wg, const uint16_t* wu, const uint16_t* wd,
                     Scratch& sc, const float* const* xin, float* const* out,
                     const float* wgt) {
    expert_forward_fp16_m_scalar(wg, wu, wd, sc, M, xin, out, wgt);
}

const Backend kBackend = {
    "scalar",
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
    validate_mul1_impl_scalar,
    be_f32_to_f16,
    fp16_linear_row_range_scalar,
};

}  // namespace

const Backend& backend_scalar() { return kBackend; }

}  // namespace cold
}  // namespace q4
