#pragma once
// P5B-4: shared packed dense weight fragment helpers (Q8/Q4/Q5/Q6).
// Used by both dense_ops.cu (GDN/QSA/shared) and hc_norm.cu (HC down/up) so
// the packed m16n8k32 tile layout, hi-bit planes, and load/unpack path are
// defined exactly once. Weight layout: wpack[O/16][nb][32] uint4 (Q8) or
// lo4 uint2 in the first half (Q4/Q5/Q6) with per-32-block f16 half2 scales
// [O/16][nb][8] and, for Q5/Q6, a coalesced high-bit plane [O/16][nb][32]
// (uint16 for Q5, uint32 for Q6). See dense_ops.cu / qwen4_model.cpp.

#include "memory/vram_planner.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace q4 {

__device__ __forceinline__ void ld_global_cs_v2_b32(const void* p, uint32_t& a, uint32_t& b) {
    asm volatile("ld.global.cs.v2.b32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "l"(p));
}

__device__ __forceinline__ uint4 ld_global_cs_v4_u32(const void* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_global_cs_v2_u32(const void* p) {
    uint2 r;
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint16_t ld_global_cs_u16(const void* p) {
    uint16_t r;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t ld_global_cs_u32(const void* p) {
    uint32_t r;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// P12B: cached (non-streaming) variants for L2-swizzled prefill weight reuse.
__device__ __forceinline__ void ld_global_v2_b32(const void* p, uint32_t& a, uint32_t& b) {
    asm volatile("ld.global.v2.b32 {%0,%1}, [%2];" : "=r"(a), "=r"(b) : "l"(p));
}

__device__ __forceinline__ uint4 ld_global_v4_u32(const void* p) {
    uint4 r;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint2 ld_global_v2_u32(const void* p) {
    uint2 r;
    asm volatile("ld.global.v2.u32 {%0,%1}, [%2];"
                 : "=r"(r.x), "=r"(r.y)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint16_t ld_global_u16(const void* p) {
    uint16_t r;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(r) : "l"(p));
    return r;
}

__device__ __forceinline__ uint32_t ld_global_u32(const void* p) {
    uint32_t r;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}

// P5B-3A/4: packed Q4/Q5/Q6 weight fragments. Each lane stores lo4 uint2 {p0,p1}:
//   p0 byte j = (nib a0[j] & 0xF) | ((nib a1[j] & 0xF) << 4)
//   p1 byte j = (nib a2[j] & 0xF) | ((nib a3[j] & 0xF) << 4)
// where a0..a3 are the same four 4-element row fragments as the Q8_0 packed
// layout (row g / g+8, k 4t.. / 16+4t..). Sub-8-bit values are sign-extended
// into the mma.sync.m16n8k32.s8 A-fragment registers at load time; the 8-bit
// MMA math and f16 block scales are identical to the Q8 path.
//   Q4: no hi plane (4-bit two's complement clamp [-7,7]).
//   Q5: separate coalesced hi uint16 lane (4 bits per fragment a_k, bit j =
//       sign bit of value j; set -> bits 4..7 = 0xF0 sign-extends 5-bit).
//   Q6: separate coalesced hi uint32 lane (byte k = 4 x 2-bit high parts of
//       a_k, value j at bits 2j..2j+1; bits 4..5 + sign-extend bit5 to 6..7).
__device__ __forceinline__ uint32_t q4_sign_extend(uint32_t v) {
    return v | ((v & 0x08080808u) * 30u);
}

__device__ __forceinline__ void q4_unpack_frags(uint2 p, uint32_t a[4]) {
    const uint32_t lo0 = p.x & 0x0f0f0f0fu;
    const uint32_t hi0 = (p.x >> 4) & 0x0f0f0f0fu;
    const uint32_t lo1 = p.y & 0x0f0f0f0fu;
    const uint32_t hi1 = (p.y >> 4) & 0x0f0f0f0fu;
    a[0] = q4_sign_extend(lo0);
    a[1] = q4_sign_extend(hi0);
    a[2] = q4_sign_extend(lo1);
    a[3] = q4_sign_extend(hi1);
}

__device__ __forceinline__ uint32_t q5_sign_mask(uint32_t m) {
    return ((m * 0x00204081u) & 0x01010101u) * 0xF0u;
}

__device__ __forceinline__ void q5_unpack_frags(uint2 lo, uint32_t hi, uint32_t a[4]) {
    const uint32_t lo0 = lo.x & 0x0f0f0f0fu;
    const uint32_t hi0 = (lo.x >> 4) & 0x0f0f0f0fu;
    const uint32_t lo1 = lo.y & 0x0f0f0f0fu;
    const uint32_t hi1 = (lo.y >> 4) & 0x0f0f0f0fu;
    a[0] = lo0 | q5_sign_mask(hi & 0xFu);
    a[1] = hi0 | q5_sign_mask((hi >> 4) & 0xFu);
    a[2] = lo1 | q5_sign_mask((hi >> 8) & 0xFu);
    a[3] = hi1 | q5_sign_mask((hi >> 12) & 0xFu);
}

__device__ __forceinline__ uint32_t q6_hi_nibbles(uint32_t hb) {
    const uint32_t t0 = ((hb & 0x0Fu) * 0x410u) & 0x00003030u;
    const uint32_t t1 = (((hb >> 4) & 0x0Fu) * 0x410u) & 0x00003030u;
    const uint32_t t = t0 | (t1 << 16);
    return t | ((t & 0x20202020u) * 7u);
}

__device__ __forceinline__ void q6_unpack_frags(uint2 lo, uint32_t hi, uint32_t a[4]) {
    a[0] = (lo.x & 0x0f0f0f0fu) | q6_hi_nibbles(hi & 0xFFu);
    a[1] = ((lo.x >> 4) & 0x0f0f0f0fu) | q6_hi_nibbles((hi >> 8) & 0xFFu);
    a[2] = (lo.y & 0x0f0f0f0fu) | q6_hi_nibbles((hi >> 16) & 0xFFu);
    a[3] = ((lo.y >> 4) & 0x0f0f0f0fu) | q6_hi_nibbles((hi >> 24) & 0xFFu);
}

struct WFragQ5 {
    uint2 lo;
    uint16_t hi;
};
struct WFragQ6 {
    uint2 lo;
    uint32_t hi;
};

template <DenseQuant Q>
struct WFragT;
template <>
struct WFragT<Q8> {
    using type = uint4;
};
template <>
struct WFragT<Q4> {
    using type = uint2;
};
template <>
struct WFragT<Q5> {
    using type = WFragQ5;
};
template <>
struct WFragT<Q6> {
    using type = WFragQ6;
};

template <DenseQuant Q, bool STREAM = true>
__device__ __forceinline__ typename WFragT<Q>::type load_w_raw(
    const uint4* __restrict__ wpack, const uint8_t* __restrict__ whip, size_t idx) {
    if constexpr (Q == Q8) {
        if constexpr (STREAM) return ld_global_cs_v4_u32(wpack + idx);
        return ld_global_v4_u32(wpack + idx);
    } else if constexpr (Q == Q4) {
        if constexpr (STREAM)
            return ld_global_cs_v2_u32(reinterpret_cast<const uint2*>(wpack) + idx);
        return ld_global_v2_u32(reinterpret_cast<const uint2*>(wpack) + idx);
    } else if constexpr (Q == Q5) {
        WFragQ5 r;
        if constexpr (STREAM) {
            r.lo = ld_global_cs_v2_u32(reinterpret_cast<const uint2*>(wpack) + idx);
            r.hi = ld_global_cs_u16(reinterpret_cast<const uint16_t*>(whip) + idx);
        } else {
            r.lo = ld_global_v2_u32(reinterpret_cast<const uint2*>(wpack) + idx);
            r.hi = ld_global_u16(reinterpret_cast<const uint16_t*>(whip) + idx);
        }
        return r;
    } else {
        WFragQ6 r;
        if constexpr (STREAM) {
            r.lo = ld_global_cs_v2_u32(reinterpret_cast<const uint2*>(wpack) + idx);
            r.hi = ld_global_cs_u32(reinterpret_cast<const uint32_t*>(whip) + idx);
        } else {
            r.lo = ld_global_v2_u32(reinterpret_cast<const uint2*>(wpack) + idx);
            r.hi = ld_global_u32(reinterpret_cast<const uint32_t*>(whip) + idx);
        }
        return r;
    }
}

template <DenseQuant Q>
__device__ __forceinline__ void unpack_w_raw(const typename WFragT<Q>::type& raw,
                                             uint32_t a[4]) {
    if constexpr (Q == Q8) {
        a[0] = raw.x;
        a[1] = raw.y;
        a[2] = raw.z;
        a[3] = raw.w;
    } else if constexpr (Q == Q4) {
        q4_unpack_frags(raw, a);
    } else if constexpr (Q == Q5) {
        q5_unpack_frags(raw.lo, raw.hi, a);
    } else {
        q6_unpack_frags(raw.lo, raw.hi, a);
    }
}

}  // namespace q4
