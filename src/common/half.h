#pragma once
// Minimal IEEE binary16 helpers used by the CPU reference paths.
// The GPU paths use CUDA __half instructions directly.

#include <array>
#include <cstdint>
#include <cstring>

namespace q4 {

inline float half_to_float(uint16_t h) {
    uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            mant &= 0x3FFu;
            out = sign | (uint32_t(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline uint16_t float_to_half_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t exp32 = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp32 == 0xFFu) {
        if (mant == 0) return uint16_t(sign | 0x7C00u);
        uint16_t nan_mant = uint16_t(mant >> 13);
        return uint16_t(sign | 0x7C00u | (nan_mant ? nan_mant : 1u));
    }
    int exp = int(exp32) - 127 + 15;
    if (exp <= 0) {
        // Flush tiny subnormals to zero where they cannot occur in this project's
        // codebook; handle the normal subnormal range for completeness.
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (m & 1u))) ++m;
        return uint16_t(sign | m);
    }
    if (exp >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1u))) {
        ++m;
        if (m == 0x400u) {
            m = 0;
            ++exp;
            if (exp >= 31) return uint16_t(sign | 0x7C00u);
        }
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (m & 0x3FFu));
}

// mul1 value = fp16_fma(bitcast_fp16(0x6400 + b), bitcast_fp16(0x1eee),
//                       bitcast_fp16(0xc931))
// Exact rational form: ((1024 + b) * 887 - 1360896) / 131072.
// The numerator is < 2^20 and the denominator is a power of two, so float32
// represents the pre-rounding value exactly; one F16 conversion therefore
// matches the hardware half FMA bit-for-bit.
inline uint16_t mul1_half_bits_for_bsum(uint32_t b) {
    const int32_t num = int32_t((1024u + b) * 887u) - 1360896;
    const float f = float(num) * (1.0f / 131072.0f);
    return float_to_half_bits(f);
}

inline const std::array<float, 65536>& mul1_codebook_float() {
    static const std::array<float, 65536> table = [] {
        std::array<float, 65536> t{};
        // Build b -> half value once.
        std::array<uint16_t, 1021> lut_b{};
        for (uint32_t b = 0; b <= 1020; ++b) lut_b[b] = mul1_half_bits_for_bsum(b);
        for (uint32_t s = 0; s < 65536; ++s) {
            uint32_t p = s * 0x83DCD12Du;
            uint32_t b = (p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + ((p >> 24) & 255u);
            t[s] = half_to_float(lut_b[b]);
        }
        return t;
    }();
    return table;
}

inline const std::array<float, 1021>& mul1_bsum_float() {
    static const std::array<float, 1021> table = [] {
        std::array<float, 1021> t{};
        for (uint32_t b = 0; b <= 1020; ++b) t[b] = half_to_float(mul1_half_bits_for_bsum(b));
        return t;
    }();
    return table;
}

}  // namespace q4
