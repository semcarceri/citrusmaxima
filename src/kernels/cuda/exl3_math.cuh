#pragma once
// Independent sm_86 EXL3 mul1 codebook, 4-bit circular trellis decode, and
// normalized 128-point Sylvester Walsh-Hadamard transform primitives.
//
// Format notes (verified against the Qwen4 EXL3 checkpoint schema):
//  - One 16x16 tile = 16*K uint16 words. For K=4 this is 32 uint32 words
//    (128 B), read as a 1024-bit circular stream MSB-first within each word.
//  - Lane L (0..31) owns word L and positions 8L..8L+7; its state window for
//    position j is the 16 bits ending at bit 4*(8L+j+1), wrapping in the tile.
//  - mul1: p = state * 0x83DCD12D (mod 2^32); b = unsigned byte sum of p;
//    value = fp16_fma(bitcast_fp16(0x6400 + b), bitcast_fp16(0x1eee),
//                     bitcast_fp16(0xc931)).
//  - Tile position p=8L+j maps to row 2*(L%4)+(j&1)+8*((j>>1)&1) and column
//    L/4+8*(j>>2), i.e. the two m16n8k16 B fragments for columns 0..7 / 8..15.
//  - Linear: y = svh * H128( W_hat . H128( suh * x ) ), H128 each 128-block.

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace q4cuda {

constexpr uint32_t kMul1 = 0x83DCD12Du;
constexpr float kHadScale = 0.08838834764831845f;  // 1/sqrt(128)

__device__ __forceinline__ uint32_t ld_global_cs_b32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cs.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// Cache-as-volatile 128-bit load for mapped pinned host memory written by the
// CPU cold workers (.cv = refetch from memory, never served stale from GPU
// cache). memory clobber keeps it ordered after the stream-ordered wait.
__device__ __forceinline__ float4 ld_global_cv_v4_f32(const float* p) {
    float4 v;
    asm volatile("ld.global.cv.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

// async copies must not be reordered with shared/global loads or stores by
// the compiler (WAR safety of the ring-buffer tiles relies on the barrier and
// the read-before-overwrite program order).
__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr), "l"(gptr)
                 : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :: : "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ void ld_global_cs_v4_b32(const uint32_t* p, uint32_t& a, uint32_t& b,
                                                    uint32_t& c, uint32_t& d) {
    asm volatile("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d)
                 : "l"(p));
}

__device__ __forceinline__ uint32_t bsum4_u32(uint32_t p) {
    uint32_t out;
    const uint32_t ones = 0x01010101u;
    const uint32_t zero = 0u;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(out) : "r"(p), "r"(ones), "r"(zero));
    return out;
}

__device__ __forceinline__ __half mul1_from_bsum(uint32_t b) {
    const __half h = __ushort_as_half((unsigned short)(0x6400u | b));
    const __half inv = __ushort_as_half(0x1eeeu);
    const __half bias = __ushort_as_half(0xc931u);
    return __hfma(h, inv, bias);
}

__device__ __forceinline__ __half2 mul1_pair_frombsum(uint32_t b0, uint32_t b1) {
    const __half2 h = __halves2half2(__ushort_as_half((unsigned short)(0x6400u | b0)),
                                     __ushort_as_half((unsigned short)(0x6400u | b1)));
    const __half2 inv = __halves2half2(__ushort_as_half(0x1eeeu), __ushort_as_half(0x1eeeu));
    const __half2 bias = __halves2half2(__ushort_as_half(0xc931u), __ushort_as_half(0xc931u));
    return __hfma2(h, inv, bias);
}

__device__ __forceinline__ __half mul1_decode_half(uint32_t state) {
    const uint32_t p = state * kMul1;
    return mul1_from_bsum(bsum4_u32(p));
}

__device__ __forceinline__ float mul1_decode_float(uint32_t state) {
    return __half2float(mul1_decode_half(state));
}

// Decode lane L's 8 codebook values from its current and previous 32-bit tile
// words. Word order in memory is uint16[2q] | uint16[2q+1]<<16.
__device__ __forceinline__ void decode_lane8_half(uint32_t cur, uint32_t prev, __half out[8]) {
    uint32_t st[8];
    st[0] = ((prev & 0xFFFu) << 4) | (cur >> 28);
    st[1] = ((prev & 0xFFu) << 8) | (cur >> 24);
    st[2] = ((prev & 0xFu) << 12) | (cur >> 20);
    st[3] = cur >> 16;
    st[4] = (cur >> 12) & 0xFFFFu;
    st[5] = (cur >> 8) & 0xFFFFu;
    st[6] = (cur >> 4) & 0xFFFFu;
    st[7] = cur & 0xFFFFu;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t p0 = st[2 * j] * kMul1;
        const uint32_t p1 = st[2 * j + 1] * kMul1;
        __half2 v = mul1_pair_frombsum(bsum4_u32(p0), bsum4_u32(p1));
        out[2 * j] = __low2half(v);
        out[2 * j + 1] = __high2half(v);
    }
}

// Pack two __half values into a b32 register as {lo, hi} (lo in low 16 bits).
__device__ __forceinline__ uint32_t pack_half2(__half lo, __half hi) {
    return uint32_t(__half_as_ushort(lo)) | (uint32_t(__half_as_ushort(hi)) << 16);
}

// 3-term f16 split of four f32 values v[k0], v[k0+1], v[k0+8], v[k0+9]:
// hi+mid+lo covers ~33 mantissa bits (~1e-10 relative). Each uint2 is
// {pair(k0,k0+1), pair(k0+8,k0+9)} in low/high half order.
__device__ __forceinline__ void pack_hilo3(float v0, float v1, float v8, float v9,
                                           uint2& hi, uint2& mid, uint2& lo) {
    const __half h0 = __float2half_rn(v0);
    const __half h1 = __float2half_rn(v1);
    const __half h8 = __float2half_rn(v8);
    const __half h9 = __float2half_rn(v9);
    const float r0 = v0 - __half2float(h0);
    const float r1 = v1 - __half2float(h1);
    const float r8 = v8 - __half2float(h8);
    const float r9 = v9 - __half2float(h9);
    const __half m0 = __float2half_rn(r0);
    const __half m1 = __float2half_rn(r1);
    const __half m8 = __float2half_rn(r8);
    const __half m9 = __float2half_rn(r9);
    const __half l0 = __float2half_rn(r0 - __half2float(m0));
    const __half l1 = __float2half_rn(r1 - __half2float(m1));
    const __half l8 = __float2half_rn(r8 - __half2float(m8));
    const __half l9 = __float2half_rn(r9 - __half2float(m9));
    hi.x = pack_half2(h0, h1);
    hi.y = pack_half2(h8, h9);
    mid.x = pack_half2(m0, m1);
    mid.y = pack_half2(m8, m9);
    lo.x = pack_half2(l0, l1);
    lo.y = pack_half2(l8, l9);
}

// 1-term f16 (hi only) pack of v[k0], v[k0+1], v[k0+8], v[k0+9] into uint2
// {pair(k0,k0+1), pair(k0+8,k0+9)} in low/high half order.
__device__ __forceinline__ void pack_hi2(float v0, float v1, float v8, float v9,
                                         uint2& hi) {
    const __half h0 = __float2half_rn(v0);
    const __half h1 = __float2half_rn(v1);
    const __half h8 = __float2half_rn(v8);
    const __half h9 = __float2half_rn(v9);
    hi.x = pack_half2(h0, h1);
    hi.y = pack_half2(h8, h9);
}

// 2-term f16 split (hi + lo) of four f32 values v[k0], v[k0+1], v[k0+8],
// v[k0+9]: covers ~22 mantissa bits (~2.4e-7 relative). Each uint2 is
// {pair(k0,k0+1), pair(k0+8,k0+9)} in low/high half order.
__device__ __forceinline__ void pack_hilo2(float v0, float v1, float v8, float v9,
                                           uint2& hi, uint2& lo) {
    const __half h0 = __float2half_rn(v0);
    const __half h1 = __float2half_rn(v1);
    const __half h8 = __float2half_rn(v8);
    const __half h9 = __float2half_rn(v9);
    const float r0 = v0 - __half2float(h0);
    const float r1 = v1 - __half2float(h1);
    const float r8 = v8 - __half2float(h8);
    const float r9 = v9 - __half2float(h9);
    const __half l0 = __float2half_rn(r0);
    const __half l1 = __float2half_rn(r1);
    const __half l8 = __float2half_rn(r8);
    const __half l9 = __float2half_rn(r9);
    hi.x = pack_half2(h0, h1);
    hi.y = pack_half2(h8, h9);
    lo.x = pack_half2(l0, l1);
    lo.y = pack_half2(l8, l9);
}

// Load four adjacent __half values (8B aligned) and widen to f32.
__device__ __forceinline__ void load_half4_f4(const __half* p, float& f0, float& f1,
                                              float& f2, float& f3) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    f0 = a.x; f1 = a.y; f2 = b.x; f3 = b.y;
}

// P1b: fast packed decode. Emits four half2 words (h0,h1)..(h6,h7) using
// 32-bit funnel shifts for state extraction, dp4a with a 0x6400 accumulator
// bias (0x6400 + bsum == 0x6400 | bsum), byte_perm to pack the pair, and a
// single f16x2 FMA identical to the reference mul1 formula.
__device__ __forceinline__ void decode_lane8_h2(uint32_t cur, uint32_t prev, uint32_t out[4]) {
    const uint32_t s0 = __funnelshift_r(cur, prev, 28) & 0xFFFFu;
    const uint32_t s1 = __funnelshift_r(cur, prev, 24) & 0xFFFFu;
    const uint32_t s2 = __funnelshift_r(cur, prev, 20) & 0xFFFFu;
    const uint32_t s3 = cur >> 16;
    const uint32_t s4 = (cur >> 12) & 0xFFFFu;
    const uint32_t s5 = (cur >> 8) & 0xFFFFu;
    const uint32_t s6 = (cur >> 4) & 0xFFFFu;
    const uint32_t s7 = cur & 0xFFFFu;
    const uint32_t st[8] = {s0, s1, s2, s3, s4, s5, s6, s7};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t h0, h1;
        const uint32_t p0 = st[2 * j] * kMul1;
        const uint32_t p1 = st[2 * j + 1] * kMul1;
        asm("dp4a.u32.u32 %0, %1, %2, %3;"
            : "=r"(h0)
            : "r"(p0), "r"(0x01010101u), "r"(0x6400u));
        asm("dp4a.u32.u32 %0, %1, %2, %3;"
            : "=r"(h1)
            : "r"(p1), "r"(0x01010101u), "r"(0x6400u));
        const uint32_t packed = __byte_perm(h0, h1, 0x5410);
        asm("fma.rn.f16x2 %0, %1, %2, %3;"
            : "=r"(out[j])
            : "r"(packed), "r"(0x1eee1eeeu), "r"(0xc931c931u));
    }
}

__device__ __forceinline__ void h2_to_f2(uint32_t h2, float& f0, float& f1) {
    asm("{\n\t"
        ".reg .b16 lo, hi;\n\t"
        "mov.b32 {lo, hi}, %2;\n\t"
        "cvt.f32.f16 %0, lo;\n\t"
        "cvt.f32.f16 %1, hi;\n\t"
        "}"
        : "=f"(f0), "=f"(f1)
        : "r"(h2));
}

// Accumulate one lane's 8 decoded weights against x01=(row0,row0+1) and
// x89=(row0+8,row0+9): h[0..3] -> col c0 (lo), h[4..7] -> col c8 (hi).
__device__ __forceinline__ void accum_h2(float& acc_lo, float& acc_hi, const uint32_t h2[4],
                                         float2 x01, float2 x89) {
    float a, b;
    h2_to_f2(h2[0], a, b);
    acc_lo = fmaf(a, x01.x, acc_lo);
    acc_lo = fmaf(b, x01.y, acc_lo);
    h2_to_f2(h2[1], a, b);
    acc_lo = fmaf(a, x89.x, acc_lo);
    acc_lo = fmaf(b, x89.y, acc_lo);
    h2_to_f2(h2[2], a, b);
    acc_hi = fmaf(a, x01.x, acc_hi);
    acc_hi = fmaf(b, x01.y, acc_hi);
    h2_to_f2(h2[3], a, b);
    acc_hi = fmaf(a, x89.x, acc_hi);
    acc_hi = fmaf(b, x89.y, acc_hi);
}

// Each lane L loads tile word L with one coalesced ld.global.cs.b32 (128 B
// per warp) and obtains word L-1 with one warp shuffle; no smem needed.
__device__ __forceinline__ void warp_load_tile_cs(const uint32_t* tile_base, int lane,
                                                  uint32_t& cur, uint32_t& prev) {
    cur = ld_global_cs_b32(tile_base + lane);
    prev = __shfl_sync(0xFFFFFFFFu, cur, (lane + 31) & 31);
}

// Warp loads a 128-byte tile with eight ld.global.cs.v4.b32 transactions into
// a 32-word shared staging buffer, then every lane reads word L and word L-1.
// smem must be 16-byte aligned and 128 bytes long for this warp.
__device__ __forceinline__ void warp_stage_tile_cs(const uint32_t* tile_base, int lane,
                                                    uint32_t* smem32, uint32_t& cur, uint32_t& prev) {
    if (lane < 8) {
        uint32_t a, b, c, d;
        const uint32_t* src = tile_base + (lane << 2);
        ld_global_cs_v4_b32(src, a, b, c, d);
        uint4 v{a, b, c, d};
        *reinterpret_cast<uint4*>(smem32 + (lane << 2)) = v;
    }
    __syncwarp();
    cur = smem32[lane];
    prev = smem32[(lane + 31) & 31];
    __syncwarp();
}

__device__ __forceinline__ void mma_m16n8k16_f32(float d[4], const uint32_t a[4],
                                                 uint32_t b0, uint32_t b1, const float c[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ __forceinline__ void mma_m16n8k32_s8(int32_t d[4], const uint32_t a[4],
                                                uint32_t b0, uint32_t b1, const int32_t c[4]) {
    asm(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}

// Normalized 128-point Sylvester FWHT on a warp; lane L owns elements 4L..4L+3.
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
    float a, b;
    a = v[0]; b = v[1]; v[0] = a + b; v[1] = a - b;
    a = v[2]; b = v[3]; v[2] = a + b; v[3] = a - b;
    a = v[0]; b = v[2]; v[0] = a + b; v[2] = a - b;
    a = v[1]; b = v[3]; v[1] = a + b; v[3] = a - b;
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const int mask = 1 << s;
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float p = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (p - v[k]) : (v[k] + p);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= kHadScale;
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

}  // namespace q4cuda
