#include "m5_quant.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace m5 {

namespace {

inline void scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = uint8_t((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m = uint8_t((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

inline const uint8_t* grid8(const uint64_t* table, int idx) {
    return reinterpret_cast<const uint8_t*>(table + idx);
}
inline const uint8_t* grid4(const uint32_t* table, int idx) {
    return reinterpret_cast<const uint8_t*>(table + idx);
}

}  // namespace

void dequant_row(uint32_t type, const uint8_t* src, int64_t n, float* dst) {
    if (type == T_F32) {
        std::memcpy(dst, src, size_t(n) * 4);
        return;
    }
    if (type == T_F16) {
        for (int64_t i = 0; i < n; ++i) dst[i] = fp16_to_f32(ld_u16(src + 2 * i));
        return;
    }
    if (type == T_BF16) {
        for (int64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(ld_u16(src + 2 * i));
        return;
    }
    const uint8_t* p = src;
    switch (type) {
        case T_Q8_0: {
            for (int64_t b = 0; b < n / 32; ++b, p += 34) {
                const float d = fp16_to_f32(ld_u16(p));
                const int8_t* q = reinterpret_cast<const int8_t*>(p + 2);
                for (int i = 0; i < 32; ++i) dst[b * 32 + i] = d * float(q[i]);
            }
        } break;
        case T_Q4_K: {
            for (int64_t blk = 0; blk < n / kQK; ++blk, p += 144) {
                const float d = fp16_to_f32(ld_u16(p));
                const float dmin = fp16_to_f32(ld_u16(p + 2));
                const uint8_t* scales = p + 4;
                const uint8_t* q = p + 16;
                float* y = dst + blk * kQK;
                int is = 0;
                for (int j = 0; j < kQK; j += 64) {
                    uint8_t sc, m;
                    scale_min_k4(is + 0, scales, sc, m);
                    const float d1 = d * sc, m1 = dmin * m;
                    scale_min_k4(is + 1, scales, sc, m);
                    const float d2 = d * sc, m2 = dmin * m;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
                    q += 32;
                    is += 2;
                }
            }
        } break;
        case T_IQ2_XXS: {
            for (int64_t blk = 0; blk < n / kQK; ++blk, p += 66) {
                const float d = fp16_to_f32(ld_u16(p));
                const uint8_t* qs = p + 2;
                float* y = dst + blk * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const uint8_t* aux8 = qs + 8 * ib32;
                    uint32_t aux1;
                    std::memcpy(&aux1, aux8 + 4, 4);
                    const float db = d * (0.5f + float(aux1 >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g = grid8(iq2xxs_grid, aux8[l]);
                        const uint8_t signs = ksigns_iq2xs[(aux1 >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = db * float(g[j]) * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                }
            }
        } break;
        case T_IQ2_XS: {
            for (int64_t blk = 0; blk < n / kQK; ++blk, p += 74) {
                const float d = fp16_to_f32(ld_u16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* scales = p + 66;
                float* y = dst + blk * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db0 = d * (0.5f + float(scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + float(scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? db0 : db1;
                        uint16_t q16;
                        std::memcpy(&q16, qs + 2 * (4 * ib32 + l), 2);
                        const uint8_t* g = grid8(iq2xs_grid, int(q16 & 511));
                        const uint8_t signs = ksigns_iq2xs[q16 >> 9];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = dl * float(g[j]) *
                                   ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                }
            }
        } break;
        case T_IQ2_S: {
            for (int64_t blk = 0; blk < n / kQK; ++blk, p += 82) {
                const float d = fp16_to_f32(ld_u16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* qh = p + 2 + 64;
                const uint8_t* signs = qs + 32;
                const uint8_t* scales = p + 2 + 64 + 8;
                float* y = dst + blk * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    const float db0 = d * (0.5f + float(scales[ib32] & 0xf)) * 0.25f;
                    const float db1 = d * (0.5f + float(scales[ib32] >> 4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const float dl = (l < 2) ? db0 : db1;
                        const int idx = qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300);
                        const uint8_t* g = grid8(iq2s_grid, idx);
                        for (int j = 0; j < 8; ++j) {
                            y[j] = dl * float(g[j]) * ((signs[l] & kmask_iq2xs[j]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                    qs += 4;
                    signs += 4;
                }
            }
        } break;
        case T_IQ3_XXS: {
            for (int64_t blk = 0; blk < n / kQK; ++blk, p += 98) {
                const float d = fp16_to_f32(ld_u16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* scales_and_signs = qs + 64;
                float* y = dst + blk * kQK;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32;
                    std::memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
                    const float db = d * (0.5f + float(aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                        const uint8_t* g1 = grid4(iq3xxs_grid, qs[2 * l + 0]);
                        const uint8_t* g2 = grid4(iq3xxs_grid, qs[2 * l + 1]);
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * float(g1[j]) * ((signs & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                            y[j + 4] = db * float(g2[j]) * ((signs & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
        } break;
        case T_IQ3_S: {
            for (int64_t blk = 0; blk < n / kQK; ++blk, p += 110) {
                const float d = fp16_to_f32(ld_u16(p));
                const uint8_t* qs = p + 2;
                const uint8_t* qh = p + 2 + 64;
                const uint8_t* signs = p + 2 + 64 + 8;
                const uint8_t* scales = p + 2 + 64 + 8 + 32;
                float* y = dst + blk * kQK;
                for (int ib32 = 0; ib32 < 8; ib32 += 2) {
                    const float db1 = d * (1 + 2 * int(scales[ib32 / 2] & 0xf));
                    const float db2 = d * (1 + 2 * int(scales[ib32 / 2] >> 4));
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = grid4(iq3s_grid, qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256));
                        const uint8_t* g2 = grid4(iq3s_grid, qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db1 * float(g1[j]) * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                            y[j + 4] = db1 * float(g2[j]) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                    qs += 8;
                    signs += 4;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t* g1 = grid4(iq3s_grid, qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256));
                        const uint8_t* g2 = grid4(iq3s_grid, qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256));
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db2 * float(g1[j]) * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                            y[j + 4] = db2 * float(g2[j]) * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                        }
                        y += 8;
                    }
                    qh += 2;
                    qs += 8;
                    signs += 4;
                }
            }
        } break;
        case T_IQ4_XS: {
            for (int64_t blk = 0; blk < n / kQK; ++blk, p += 136) {
                const float d = fp16_to_f32(ld_u16(p));
                uint16_t sh;
                std::memcpy(&sh, p + 2, 2);
                const uint8_t* sl = p + 4;
                const uint8_t* qs = p + 8;
                float* y = dst + blk * kQK;
                for (int ib = 0; ib < 8; ++ib) {
                    const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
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
        default:
            throw std::runtime_error("m5::dequant_row: unsupported GGUF type " + std::to_string(type));
    }
}

void matvec_ref(uint32_t type, const uint8_t* w, int64_t K, int64_t N,
                const float* x, float* y, float alpha, float beta) {
    const bool quant = !(type == T_F32 || type == T_F16 || type == T_BF16);
    const int be = type_block_elems(type);
    const uint64_t rb = row_bytes(type, K);
    if (!rb && K) throw std::runtime_error("m5::matvec_ref bad row size");
    const int64_t nblocks = quant ? K / be : 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t row = 0; row < N; ++row) {
        const uint8_t* wr = w + uint64_t(row) * rb;
        float acc = 0.f;
        if (!quant) {
            if (type == T_F32) {
                const float* wf = reinterpret_cast<const float*>(wr);
                for (int64_t i = 0; i < K; ++i) acc += wf[i] * x[i];
            } else if (type == T_F16) {
                for (int64_t i = 0; i < K; ++i) acc += fp16_to_f32(ld_u16(wr + 2 * i)) * x[i];
            } else {
                for (int64_t i = 0; i < K; ++i) acc += bf16_to_f32(ld_u16(wr + 2 * i)) * x[i];
            }
        } else {
            float tmp[2 * kQK];
            int64_t done = 0;
            const uint64_t bb = row_bytes(type, be);
            for (int64_t b = 0; b < nblocks; ++b) {
                const int64_t cnt = std::min<int64_t>(be, K - done);
                if (be == 32) {
                    const float d = fp16_to_f32(ld_u16(wr + 34 * b));
                    const int8_t* q = reinterpret_cast<const int8_t*>(wr + 34 * b + 2);
                    for (int i = 0; i < 32; ++i) acc += d * float(q[i]) * x[done + i];
                } else {
                    dequant_row(type, wr + bb * b, be, tmp);
                    for (int64_t i = 0; i < cnt; ++i) acc += tmp[i] * x[done + i];
                }
                done += cnt;
            }
        }
        if (beta != 0.f) y[row] = alpha * acc + beta * y[row];
        else y[row] = alpha * acc;
    }
}

}  // namespace m5
