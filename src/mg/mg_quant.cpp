#include "mg/mg_quant.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mg {

namespace {

inline uint16_t ld16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline void st16(uint8_t* p, uint16_t v) { std::memcpy(p, &v, 2); }

inline const uint8_t* grid8(const uint64_t* table, int idx) {
    return reinterpret_cast<const uint8_t*>(table + idx);
}
inline const uint8_t* grid4(const uint32_t* table, int idx) {
    return reinterpret_cast<const uint8_t*>(table + idx);
}

inline float sgn(bool neg) { return neg ? -1.f : 1.f; }

// Q4_K packed 6-bit scale/min extraction (matches ggml scale_min_k4).
inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = uint8_t(q[j] & 63u);
        m = uint8_t(q[j + 4] & 63u);
    } else {
        d = uint8_t((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

}  // namespace

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3FFu;
            bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t f32_to_fp16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) {
        // Inf / NaN.
        if (mant == 0) return uint16_t(sign | 0x7C00u);
        uint32_t nan = (mant >> 13) | 0x200u;
        return uint16_t(sign | 0x7C00u | nan);
    }
    int e = int(exp) - 127;
    if (e > 15) return uint16_t(sign | 0x7C00u);  // overflow -> inf
    if (e < -14) {
        // Subnormal or underflow.
        if (e < -24) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = -e - 14 + 13;
        uint32_t m = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) {
            // Round to nearest even.
            if ((mant & ((1u << shift) - 1u)) != 0 || (m & 1u)) ++m;
        }
        return uint16_t(sign | m);
    }
    // Normal: round mantissa from 23 to 10 bits with RNE.
    uint32_t m = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) {
            m = 0;
            ++e;
            if (e > 15) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(e + 15) << 10) | m);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t bits = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

uint16_t f32_to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t lsb = (x >> 16) & 1u;
    x += 0x7FFFu + lsb;
    return uint16_t(x >> 16);
}

const char* type_name(uint32_t type) {
    switch (type) {
        case T_F32: return "F32";
        case T_F16: return "F16";
        case T_Q8_0: return "Q8_0";
        case T_Q2_K: return "Q2_K";
        case T_Q3_K: return "Q3_K";
        case T_Q4_K: return "Q4_K";
        case T_IQ2_XXS: return "IQ2_XXS";
        case T_IQ2_XS: return "IQ2_XS";
        case T_IQ3_XXS: return "IQ3_XXS";
        case T_IQ1_S: return "IQ1_S";
        case T_IQ3_S: return "IQ3_S";
        case T_IQ2_S: return "IQ2_S";
        case T_IQ4_XS: return "IQ4_XS";
        case T_IQ1_M: return "IQ1_M";
        case T_BF16: return "BF16";
        case T_Q2_0: return "Q2_0";
        default: return "UNKNOWN";
    }
}

bool type_supported(uint32_t type) {
    switch (type) {
        case T_F32: case T_F16: case T_Q8_0: case T_Q2_K: case T_Q3_K:
        case T_Q4_K: case T_IQ2_XXS: case T_IQ2_XS: case T_IQ3_XXS:
        case T_IQ1_S: case T_IQ3_S: case T_IQ2_S: case T_IQ4_XS:
        case T_IQ1_M: case T_BF16: case T_Q2_0:
            return true;
        default: return false;
    }
}

float type_bpw(uint32_t type) {
    const uint32_t be = type_block_elems(type);
    const uint32_t bb = type_block_bytes(type);
    if (!be) return 0.f;
    return 8.0f * float(bb) / float(be);
}

uint64_t row_bytes(uint32_t type, uint64_t ne0) {
    const uint32_t be = type_block_elems(type);
    const uint32_t bb = type_block_bytes(type);
    if (!be) throw std::runtime_error(std::string("mg: unsupported GGUF type ") +
                                      std::to_string(type));
    if (ne0 % be != 0) {
        throw std::runtime_error(std::string("mg: row length ") + std::to_string(ne0) +
                                 " not a multiple of block elems " + std::to_string(be) +
                                 " for type " + type_name(type));
    }
    return (ne0 / be) * uint64_t(bb);
}

void dequant_q2_0(const uint8_t* blk, float* out64) {
    const float d = fp16_to_f32(ld16(blk));
    const uint8_t* qs = blk + 2;
    for (int i = 0; i < 64; ++i) {
        const uint32_t code = (uint32_t(qs[i >> 2]) >> (2 * (i & 3))) & 3u;
        out64[i] = float(int(code) - 1) * d;
    }
}

void dequant_q2_k(const uint8_t* blk, float* out256) {
    const uint8_t* scales = blk;
    const uint8_t* q = blk + 16;
    const float d = fp16_to_f32(ld16(blk + 80));
    const float dmin = fp16_to_f32(ld16(blk + 82));
    int is = 0;
    for (int n128 = 0; n128 < 256; n128 += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            uint8_t sc = scales[is++];
            const float dl0 = d * float(sc & 0xFu);
            const float ml0 = dmin * float(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                const int qv = (q[l] >> shift) & 3;
                out256[n128 + j * 32 + l] = dl0 * float(qv) - ml0;
            }
            sc = scales[is++];
            const float dl1 = d * float(sc & 0xFu);
            const float ml1 = dmin * float(sc >> 4);
            for (int l = 0; l < 16; ++l) {
                const int qv = (q[16 + l] >> shift) & 3;
                out256[n128 + j * 32 + 16 + l] = dl1 * float(qv) - ml1;
            }
            shift += 2;
        }
        q += 32;
    }
}

void dequant_q3_k(const uint8_t* blk, float* out256) {
    const uint8_t* hm = blk;
    const uint8_t* q = blk + 32;
    const uint8_t* sraw = blk + 96;
    const float dall = fp16_to_f32(ld16(blk + 108));
    const uint32_t a0 = ld32(sraw + 0);
    const uint32_t a1 = ld32(sraw + 4);
    const uint32_t tmp = ld32(sraw + 8);
    constexpr uint32_t kLo4 = 0x0f0f0f0fu;
    constexpr uint32_t kHi2 = 0x03030303u;
    uint32_t w[4];
    w[0] = (a0 & kLo4) | (((tmp >> 0) & kHi2) << 4);
    w[1] = (a1 & kLo4) | (((tmp >> 2) & kHi2) << 4);
    w[2] = ((a0 >> 4) & kLo4) | (((tmp >> 4) & kHi2) << 4);
    w[3] = ((a1 >> 4) & kLo4) | (((tmp >> 6) & kHi2) << 4);
    int8_t sc8[16];
    std::memcpy(sc8, w, 16);
    int is = 0;
    uint8_t m = 1;
    for (int n128 = 0; n128 < 256; n128 += 128) {
        int shift = 0;
        for (int j = 0; j < 4; ++j) {
            const float dl0 = dall * float(int(sc8[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int lo = (q[l] >> shift) & 3;
                const int hi = (hm[l] & m) ? 0 : -4;
                out256[n128 + j * 32 + l] = dl0 * float(lo + hi);
            }
            const float dl1 = dall * float(int(sc8[is++]) - 32);
            for (int l = 0; l < 16; ++l) {
                const int lo = (q[16 + l] >> shift) & 3;
                const int hi = (hm[16 + l] & m) ? 0 : -4;
                out256[n128 + j * 32 + 16 + l] = dl1 * float(lo + hi);
            }
            shift += 2;
            m = uint8_t(m << 1);
        }
        q += 32;
    }
}

void dequant_q4_k(const uint8_t* blk, float* out256) {
    const float d = fp16_to_f32(ld16(blk + 0));
    const float dmin = fp16_to_f32(ld16(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* q = blk + 16;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        scale_min_k4(is + 0, scales, sc, m);
        const float d1 = d * sc, m1 = dmin * m;
        scale_min_k4(is + 1, scales, sc, m);
        const float d2 = d * sc, m2 = dmin * m;
        for (int l = 0; l < 32; ++l) out256[j + l] = d1 * float(q[l] & 0xFu) - m1;
        for (int l = 0; l < 32; ++l) out256[j + 32 + l] = d2 * float(q[l] >> 4) - m2;
        q += 32;
        is += 2;
    }
}

void dequant_iq1_s(const uint8_t* blk, float* out256) {
    const float d = fp16_to_f32(ld16(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 34;  // 8 x uint16
    int yoff = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t q = ld16(qh + 2 * ib);
        const float dl = d * float(2 * ((q >> 12) & 7) + 1);
        const float delta = (q & 0x8000u) ? -kIQ1SDelta : kIQ1SDelta;
        for (int l = 0; l < 4; ++l) {
            const int idx = int(qs[4 * ib + l]) | (int((q >> (3 * l)) & 7) << 8);
            const int8_t* g = reinterpret_cast<const int8_t*>(iq1s_grid + idx);
            for (int j = 0; j < 8; ++j) {
                out256[yoff + j] = dl * (float(g[j]) + delta);
            }
            yoff += 8;
        }
    }
}

void dequant_iq1_m(const uint8_t* blk, float* out256) {
    const uint8_t* qs = blk;
    const uint8_t* qh = blk + 32;
    const uint8_t* sc = blk + 48;  // 4 x uint16
    uint16_t s0 = ld16(sc + 0), s1 = ld16(sc + 2), s2 = ld16(sc + 4), s3 = ld16(sc + 6);
    const uint16_t scale_u16 =
        uint16_t((s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000));
    const float d = fp16_to_f32(scale_u16);
    int yoff = 0;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t sl = ld16(sc + 2 * (ib >> 1));
        const int shift_base = 6 * (ib & 1);
        const float dl1 = d * float(2 * int((sl >> (shift_base + 0)) & 7) + 1);
        const float dl2 = d * float(2 * int((sl >> (shift_base + 3)) & 7) + 1);
        const uint8_t qh0 = qh[2 * ib + 0];
        const uint8_t qh1 = qh[2 * ib + 1];
        for (int l = 0; l < 4; ++l) {
            const uint8_t hv = (l < 2) ? qh0 : qh1;
            const int hi_shift = (l & 1) ? 4 : 8;
            const int idx = int(qs[4 * ib + l]) | ((int(hv) << hi_shift) & 0x700);
            const float delta = ((l & 1) ? (hv & 0x80) : (hv & 0x08)) ? -kIQ1SDelta
                                                                     : kIQ1SDelta;
            const float dl = (l < 2) ? dl1 : dl2;
            const int8_t* g = reinterpret_cast<const int8_t*>(iq1s_grid + idx);
            for (int j = 0; j < 8; ++j) {
                out256[yoff + j] = dl * (float(g[j]) + delta);
            }
            yoff += 8;
        }
    }
}

void dequant_row(uint32_t type, const uint8_t* src, int64_t n, float* dst) {
    if (type == T_F32) {
        std::memcpy(dst, src, size_t(n) * 4);
        return;
    }
    if (type == T_F16) {
        for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(ld16(src + 2 * i));
        return;
    }
    if (type == T_BF16) {
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(ld16(src + 2 * i));
        return;
    }
    const uint8_t* p = src;
    switch (type) {
        case T_Q8_0: {
            if (n % 32) throw std::runtime_error("mg: Q8_0 row not multiple of 32");
            for (int64_t b = 0; b < n / 32; ++b, p += 34) {
                const float d = fp16_to_f32(ld16(p));
                const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * float(q[i]);
            }
        } break;
        case T_Q2_0: {
            if (n % 64) throw std::runtime_error("mg: Q2_0 row not multiple of 64");
            for (int64_t b = 0; b < n / 64; ++b, p += 18) dequant_q2_0(p, dst + b * 64);
        } break;
        case T_Q2_K: {
            if (n % kQK) throw std::runtime_error("mg: Q2_K row not multiple of 256");
            for (int64_t b = 0; b < n / kQK; ++b, p += 84) dequant_q2_k(p, dst + b * kQK);
        } break;
        case T_Q3_K: {
            if (n % kQK) throw std::runtime_error("mg: Q3_K row not multiple of 256");
            for (int64_t b = 0; b < n / kQK; ++b, p += 110) dequant_q3_k(p, dst + b * kQK);
        } break;
        case T_Q4_K: {
            if (n % kQK) throw std::runtime_error("mg: Q4_K row not multiple of 256");
            for (int64_t b = 0; b < n / kQK; ++b, p += 144) dequant_q4_k(p, dst + b * kQK);
        } break;
        case T_IQ2_XXS: {
            for (int64_t b = 0; b < n / kQK; ++b, p += 66) {
                const float d = fp16_to_f32(ld16(p));
                const uint8_t* qs = p + 2;
                float* y = dst + b * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t* aux8 = qs + 8 * ib32;
                    const uint32_t aux1 = ld32(aux8 + 4);
                    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g = grid8(iq2xxs_grid, aux8[l]);
                        const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = db * float(g[j]) * sgn((signs & kmask_iq2xs[j]) != 0);
                        }
                        y += 8;
                    }
                }
            }
        } break;
        case T_IQ2_XS: {
            for (int64_t b = 0; b < n / kQK; ++b, p += 74) {
                const float d = fp16_to_f32(ld16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* scales = p + 66;
                float* y = dst + b * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db0 = d * (0.5f + float(scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + float(scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? db0 : db1;
                        const uint16_t q16 = ld16(qs + 2 * (4 * ib32 + l));
                        const uint8_t* g = grid8(iq2xs_grid, int(q16 & 511));
                        const uint8_t signs = ksigns_iq2xs[q16 >> 9];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = dl * float(g[j]) * sgn((signs & kmask_iq2xs[j]) != 0);
                        }
                        y += 8;
                    }
                }
            }
        } break;
        case T_IQ2_S: {
            for (int64_t b = 0; b < n / kQK; ++b, p += 82) {
                const float d = fp16_to_f32(ld16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* qh = p + 2 + 64;
                const uint8_t* signs = qs + 32;
                const uint8_t* scales = p + 2 + 64 + 8;
                float* y = dst + b * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db0 = d * (0.5f + float(scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + float(scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? db0 : db1;
                        const int idx = qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                        const uint8_t* g = grid8(iq2s_grid, idx);
                        for (int j = 0; j < 8; ++j) {
                            y[j] = dl * float(g[j]) * sgn((signs[l] & kmask_iq2xs[j]) != 0);
                        }
                        y += 8;
                    }
                    qs += 4;
                    signs += 4;
                }
            }
        } break;
        case T_IQ3_XXS: {
            for (int64_t b = 0; b < n / kQK; ++b, p += 98) {
                const float d = fp16_to_f32(ld16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* auxp = qs + 64;
                float* y = dst + b * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint32_t aux32 = ld32(auxp + 4 * ib32);
                    const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const uint8_t* g1 = grid4(iq3xxs_grid, qs[2 * l + 0]);
                        const uint8_t* g2 = grid4(iq3xxs_grid, qs[2 * l + 1]);
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * float(g1[j]) *
                                       sgn((signs & kmask_iq2xs[j + 0]) != 0);
                            y[j + 4] = db * float(g2[j]) *
                                       sgn((signs & kmask_iq2xs[j + 4]) != 0);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
        } break;
        case T_IQ3_S: {
            for (int64_t b = 0; b < n / kQK; ++b, p += 110) {
                const float d = fp16_to_f32(ld16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* qh = p + 2 + 64;
                const uint8_t* signs = p + 2 + 64 + 8;
                const uint8_t* scales = p + 2 + 64 + 8 + 32;
                float* y = dst + b * kQK;
                int yoff = 0;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db1 = d * float(1 + 2 * int(scales[ib32 / 2] & 0xf));
                    const float db2 = d * float(1 + 2 * int(scales[ib32 / 2] >> 4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = grid4(iq3s_grid,
                            qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256));
                        const uint8_t* g2 = grid4(iq3s_grid,
                            qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256));
                        for (int j = 0; j < 4; ++j) {
                            y[yoff + j + 0] = db1 * float(g1[j]) *
                                sgn((signs[l] & kmask_iq2xs[j + 0]) != 0);
                            y[yoff + j + 4] = db1 * float(g2[j]) *
                                sgn((signs[l] & kmask_iq2xs[j + 4]) != 0);
                        }
                        yoff += 8;
                    }
                    qs += 8;
                    signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = grid4(iq3s_grid,
                            qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256));
                        const uint8_t* g2 = grid4(iq3s_grid,
                            qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256));
                        for (int j = 0; j < 4; ++j) {
                            y[yoff + j + 0] = db2 * float(g1[j]) *
                                sgn((signs[l] & kmask_iq2xs[j + 0]) != 0);
                            y[yoff + j + 4] = db2 * float(g2[j]) *
                                sgn((signs[l] & kmask_iq2xs[j + 4]) != 0);
                        }
                        yoff += 8;
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
        } break;
        case T_IQ4_XS: {
            for (int64_t b = 0; b < n / kQK; ++b, p += 136) {
                const float d = fp16_to_f32(ld16(p));
                const uint16_t sh = ld16(p + 2);
                const uint8_t* sl = p + 4;
                const uint8_t* qs = p + 8;
                float* y = dst + b * kQK;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) |
                                   (((sh >> (2 * ib)) & 3) << 4);
                    const float dl = d * float(ls - 32);
                    for (int j = 0; j < 16; ++j) {
                        y[j + 0] = dl * float(kvalues_iq4nl[qs[j] & 0xf]);
                        y[j + 16] = dl * float(kvalues_iq4nl[qs[j] >> 4]);
                    }
                    y += 32;
                    qs += 16;
                }
            }
        } break;
        case T_IQ1_S: {
            if (n % kQK) throw std::runtime_error("mg: IQ1_S row not multiple of 256");
            for (int64_t b = 0; b < n / kQK; ++b, p += 50) dequant_iq1_s(p, dst + b * kQK);
        } break;
        case T_IQ1_M: {
            if (n % kQK) throw std::runtime_error("mg: IQ1_M row not multiple of 256");
            for (int64_t b = 0; b < n / kQK; ++b, p += 56) dequant_iq1_m(p, dst + b * kQK);
        } break;
        default:
            throw std::runtime_error(std::string("mg::dequant_row: unsupported type ") +
                                     std::to_string(type));
    }
}

void dequant_matrix(uint32_t type, const uint8_t* src, int64_t rows, int64_t cols,
                    float* dst) {
    const uint64_t rb = row_bytes(type, uint64_t(cols));
    for (int64_t r = 0; r < rows; ++r) {
        dequant_row(type, src + uint64_t(r) * rb, cols, dst + uint64_t(r) * uint64_t(cols));
    }
}

}  // namespace mg
