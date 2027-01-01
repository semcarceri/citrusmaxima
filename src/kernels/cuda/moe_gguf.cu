// Phase 7C-1: SM86-optimized GGUF routed-expert MoE kernels (sm_86).
//
// Decode path (T <= 16):
//   * Each 256-element weight superblock is loaded ONCE per lane into
//     registers (coalesced byte loads + aligned scale words); the per-16-
//     element float scale/bias factors are computed once per block into a
//     tiny per-warp shared table (16 float / 16 float2 entries) so the inner
//     element loop is free of repeated scale decoding.
//   * x rows for the active routes are staged once per CTA into a 256-wide
//     __shared__ tile (float4 coalesced), reused across the CTA's warps.
//   * Inner route loop specialized R=1/2/4/8 (R=1/2 exact, no predicated
//     route slots); grid.x=64 for gate/up and 128 for down so even T=1
//     launches 512/1024 CTAs.
//
// Prefill path (M >= 17, including M=1024 pass/down):
//   * SM86 Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32.
//     A fragments hold EXACT small-integer quant values (q_eff/q/code-1),
//     B fragments hold f16 x values in the per-tile K permutation. Per-
//     16-element f32 scale/bias factors are applied to the MMA result in
//     FP32: acc += alpha * sum(q*x) + beta * sum(x).
//   * Each 16-row x 256-weight block is staged once per warp (coalesced
//     streaming loads, 4B-aligned shared rows) and dequantized ONCE per
//     expert group across up to 32 routes (N=8..32 tensor tiles).
//   * gate/up fused (shared x tile across both matrices) when gate/up share
//     the quant type (same-type model layers), generic sequential otherwise.
//   * All weight loads use ld.global.cs so x stays resident in L2.

#include "kernels/cuda/moe_gguf.h"

#include "format/gguf_loader.h"
#include "kernels/cuda/moe_gguf_layout.h"
#include "kernels/cuda/subprof.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdlib>
#include <stdexcept>
#include <string>

namespace q4 {
namespace {

constexpr int kRtilePf = 32;       // max routes per prefill group (schedule chunk)
constexpr int kPfWarps = 8;        // warps per prefill CTA (256 threads)
constexpr int kPfRowsPerWarp = 16; // output rows per warp (one mma m-tile)
constexpr int kPf5Nrc = 32;        // fused5 max routes per group (4 n-tiles)
constexpr int kRtileDec = 8;       // max routes per decode x-tile chunk
constexpr int kDecWarps = 4;       // warps per decode CTA (128 threads)
constexpr int kDecPairsPerWarp = 1;
constexpr int kDecRowsPerWarp = 2;
constexpr int kGateOut = Qwen4Config::kMoeInter;  // 512
constexpr int kHidden = Qwen4Config::kHidden;     // 2048
constexpr int kDownOut = Qwen4Config::kHidden;    // 2048
// Route-array capacity of GpuMoeWorkspace::route_* (moe_exl3.cu).
constexpr int kRouteCap = 4096;
// Shared x-tile strides (swizzled to keep MMA B-fragment loads bank-free).
constexpr int kSxRouteStride = 132;  // uint32 words per route (128 pairs + pad 4)
constexpr int kPf5SxStride = 128;    // P8D fused5: 128 words, XOR-swizzled banks
constexpr int kXsStride = 17;        // floats per route in sub-block x sums

// Internal quant tags (mapped from GGUF GGML type ids).
enum GgufQT : int {
    GQ_Q2_0 = 0,
    GQ_Q2_K = 1,
    GQ_Q3_K = 2,
    GQ_Q4_K = 3,
    GQ_Q5_K = 4,
};

inline int gguf_qt_of(uint32_t type, const char* what) {
    switch (type) {
        case GGUF_TYPE_Q2_0: return GQ_Q2_0;
        case GGUF_TYPE_Q2_K: return GQ_Q2_K;
        case GGUF_TYPE_Q3_K: return GQ_Q3_K;
        case GGUF_TYPE_Q4_K: return GQ_Q4_K;
        case GGUF_TYPE_Q5_K: return GQ_Q5_K;
        default: break;
    }
    throw std::runtime_error(std::string("moe_gguf: unsupported ") + what +
                             " quant type " + std::to_string(type));
}

// ---------------------------------------------------------------------------
// Phase 8B (O1): L32 repacked layout compile-time traits (see
// moe_gguf_layout.h for the byte-level tile specification).
// ---------------------------------------------------------------------------
template <int GQ> struct L32Q;
template <> struct L32Q<GQ_Q2_0> {
    static constexpr int kBlk = 72, kQs = 64, kHm = 0, kSc = 0, kDd = 0, kD = 8;
};
template <> struct L32Q<GQ_Q2_K> {
    static constexpr int kBlk = 84, kQs = 64, kHm = 0, kSc = 16, kDd = 4, kD = 0;
};
template <> struct L32Q<GQ_Q3_K> {
    static constexpr int kBlk = 110, kQs = 64, kHm = 32, kSc = 12, kDd = 0, kD = 2;
};
template <> struct L32Q<GQ_Q5_K> {
    static constexpr int kBlk = 176, kQs = 128, kHm = 32, kSc = 12, kDd = 4, kD = 0;
};
// Q4_K is never repacked (layer-40 / raw fallback) but the template shape is
// defined so discarded constexpr branches instantiate cleanly.
template <> struct L32Q<GQ_Q4_K> {
    static constexpr int kBlk = 144, kQs = 128, kHm = 0, kSc = 12, kDd = 4, kD = 0;
};

template <int GQ, int K> struct L32T {
    using Q = L32Q<GQ>;
    static constexpr int kBlk = Q::kBlk, kQs = Q::kQs, kHm = Q::kHm, kSc = Q::kSc,
                         kDd = Q::kDd, kD = Q::kD;
    static constexpr int qs_kb = 32 * kQs;
    static constexpr int hm_kb = 32 * kHm;
    static constexpr int sc_kb = 32 * kSc;
    static constexpr int dd_kb = 32 * kDd;
    static constexpr int d_kb = 32 * kD;
    static constexpr int qs_off = 0;
    static constexpr int hm_off = qs_off + K * qs_kb;
    static constexpr int sc_off = hm_off + K * hm_kb;
    static constexpr int dd_off = sc_off + K * sc_kb;
    static constexpr int d_off = dd_off + K * dd_kb;
    static constexpr int tile_bytes = 32 * K * kBlk;
};

// ---------------------------------------------------------------------------
// Low-level helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t ld_cs_u32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_cs_u16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return uint32_t(v);
}
__device__ __forceinline__ uint32_t ld_cs_u8(const void* p) {
    uint16_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return uint32_t(v);
}
__device__ __forceinline__ float half_bits_to_float(uint32_t bits) {
    return __half2float(__ushort_as_half(uint16_t(bits)));
}
// Phase 8D (F2): L2 evict-first streaming weight loads (PTX cache policy).
__device__ __forceinline__ uint64_t make_evf_policy() {
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    return pol;
}
__device__ __forceinline__ uint4 ld_evf_v4(const void* p, uint64_t pol) {
    uint4 v;
    (void)pol;
    asm("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_evf_u32(const void* p, uint64_t pol) {
    uint32_t v;
    (void)pol;
    asm("ld.global.cg.u32 %0, [%1];"
        : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ld_evf_u16(const void* p, uint64_t pol) {
    uint16_t v;
    (void)pol;
    asm("ld.global.cg.u16 %0, [%1];"
        : "=h"(v) : "l"(p));
    return uint32_t(v);
}
__device__ __forceinline__ uint32_t pack_lut2(const uint32_t* lut, uint32_t b0,
                                              uint32_t b1) {
    const uint32_t u0 = lut[b0];
    const uint32_t u1 = lut[b1];
    return __byte_perm(u0, u1, 0x5410u);
}
// Phase 8D (F5): exact fp16 magic-bias integer dequant. Construct half values
// as (0x6400 + bias + int) (exact integers in [1024, 2047]) and subtract the
// magic half2 in one HSUB2. Bit-identical to the shared-LUT values but with
// no shared-memory table loads on the inner dependency chain.
__device__ __forceinline__ uint32_t hsub2_u32(uint32_t a, uint32_t b) {
    const __half2 va = *reinterpret_cast<const __half2*>(&a);
    const __half2 vb = *reinterpret_cast<const __half2*>(&b);
    const __half2 r = __hsub2(va, vb);
    return *reinterpret_cast<const uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t f5_pack2(uint32_t qa, uint32_t base, uint32_t sub) {
    // Spread bytes (b0,b1) into 16-bit lanes [b0,0,b1,0], add the magic base
    // (bytes 0x6400+base_lo) and subtract.
    const uint32_t spread = __byte_perm(qa, 0u, 0x4140u);
    return hsub2_u32(base + spread, sub);
}
__device__ __forceinline__ uint32_t f5_sc_half2(int sc, int bias, uint32_t sub) {
    const uint32_t bits = uint32_t(0x6400 + bias + sc);
    const uint32_t u = bits | (bits << 16);
    return hsub2_u32(u, sub);
}
__device__ __forceinline__ void mma_f16(float d[4], const uint32_t a[4], uint32_t b0,
                                        uint32_t b1, const float z[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "f"(z[0]),
          "f"(z[1]), "f"(z[2]), "f"(z[3]));
}
__device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + expf(-g))) * u;
}

// ---------------------------------------------------------------------------
// Per-quant-type traits for the Tensor Core prefill path
// ---------------------------------------------------------------------------
template <int QT> struct QTraits;

template <> struct QTraits<GQ_Q2_0> {
    static constexpr int kSegBytes = 72;     // 4 x 18B blocks per 256 elems
    static constexpr int kCopyWords = 18;    // raw u32 words per segment
    static constexpr int kStageWords = 20;   // shared row stride (u32): O1 SoA
    // Phase 8B (O1) shared layout: words 0..15 = 4 x 16B qs subblock chunks;
    // words 16..17 = 4 f16 d values (one per 64-element subblock).
    static constexpr int kLutN = 4;
    static constexpr bool kHasBeta = false;
    static constexpr int kTilesPerSB = 4;    // one d per 64-element block (4 t tiles)
    static constexpr int kRowBytes2048 = 576;
    static constexpr int kRowBytes512 = 144;
    struct Ctx {};
    __device__ static __forceinline__ float lut_val(int v) { return float(v - 1); }
    __device__ static __forceinline__ void load_ctx(const uint32_t*, int, Ctx&) {}
    __device__ static __forceinline__ int x_off(int pid) {
        const int t = pid >> 3, hi = (pid >> 2) & 1, q = pid & 3;
        const int qb = t >> 2, c = t & 3;
        return qb * 64 + c * 16 + 4 * q + 2 * hi;
    }
    __device__ static __forceinline__ int xs_base(int t) {
        const int qb = t >> 2, c = t & 3;
        return qb * 64 + c * 16;
    }
    __device__ static __forceinline__ void tile_sc(const Ctx&, const uint32_t*, int, int& sc) {
        sc = 1;
    }
    __device__ static __forceinline__ float tile_m(const Ctx&, const uint32_t*, int) {
        return 0.0f;
    }
    __device__ static __forceinline__ void block_scale(const Ctx&, const uint32_t* rw, int blk,
                                                       float& d, float& dmin) {
        const uint32_t w = rw[16 + (blk >> 1)];
        d = half_bits_to_float((blk & 1) ? (w >> 16) : (w & 0xFFFFu));
        dmin = 0.0f;
    }
    __device__ static __forceinline__ void tile_a(const Ctx&, const uint32_t* rw,
                                                  int t, int q, const uint32_t* lut,
                                                  uint32_t& p0, uint32_t& p1) {
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(rw);
        const int qb = t >> 2, c = t & 3;
        const uint32_t b = rb[qb * 16 + c * 4 + q];
        const uint32_t spr = (b & 3u) | ((b & 0xCu) << 6) | ((b & 0x30u) << 12) |
                             ((b & 0xC0u) << 18);
        p0 = pack_lut2(lut, spr & 0xFFu, (spr >> 8) & 0xFFu);
        p1 = pack_lut2(lut, (spr >> 16) & 0xFFu, spr >> 24);
    }
    static constexpr uint32_t kF5Base = 0x64016401u;
    static constexpr uint32_t kF5Sub = 0x64026402u;
    static constexpr int kF5ScBias = 0;
    static constexpr uint32_t kF5ScSub = 0x64006400u;
    __device__ static __forceinline__ void tile_a_f5(const Ctx&, const uint32_t* rw,
                                                     int t, int q, uint32_t& p0,
                                                     uint32_t& p1) {
        const uint8_t* rb = reinterpret_cast<const uint8_t*>(rw);
        const int qb = t >> 2, c = t & 3;
        const uint32_t b = rb[qb * 16 + c * 4 + q];
        const uint32_t spr = (b & 3u) | ((b & 0xCu) << 6) | ((b & 0x30u) << 12) |
                             ((b & 0xC0u) << 18);
        p0 = f5_pack2(spr, kF5Base, kF5Sub);
        p1 = f5_pack2(spr >> 16, kF5Base, kF5Sub);
    }
};

// Shared x-tile / xs helpers for Q2_K and Q3_K (t = h*8 + c128*4 + j).
template <> struct QTraits<GQ_Q2_K> {
    static constexpr int kSegBytes = 84;
    static constexpr int kCopyWords = 21;
    static constexpr int kStageWords = 24;  // P8D: 21 words used, 16B row align
    static constexpr int kLutN = 4;
    static constexpr bool kHasBeta = true;
    static constexpr int kTilesPerSB = 16;
    static constexpr int kRowBytes2048 = 672;
    static constexpr int kRowBytes512 = 168;
    struct Ctx {};
    __device__ static __forceinline__ float lut_val(int v) { return float(v); }
    __device__ static __forceinline__ int x_off(int pid) {
        const int t = pid >> 3, hi = (pid >> 2) & 1, q = pid & 3;
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        return c128 * 128 + j * 32 + h * 16 + 4 * q + 2 * hi;
    }
    __device__ static __forceinline__ int xs_base(int t) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        return c128 * 128 + j * 32 + h * 16;
    }
    __device__ static __forceinline__ void load_ctx(const uint32_t*, int, Ctx&) {}
    __device__ static __forceinline__ int sb_of_t(int t) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        return c128 * 8 + j * 2 + h;
    }
    __device__ static __forceinline__ void tile_sc(const Ctx&, const uint32_t* rw, int t,
                                                    int& sc) {
        sc = int(reinterpret_cast<const uint8_t*>(rw)[sb_of_t(t)] & 15u);
    }
    __device__ static __forceinline__ float tile_m(const Ctx&, const uint32_t* rw, int t) {
        return float(reinterpret_cast<const uint8_t*>(rw)[sb_of_t(t)] >> 4);
    }
    __device__ static __forceinline__ void block_scale(const Ctx&, const uint32_t* rw, int,
                                                       float& d, float& dmin) {
        const uint32_t dd = rw[20];
        d = half_bits_to_float(dd & 0xFFFFu);
        dmin = half_bits_to_float(dd >> 16);
    }
    __device__ static __forceinline__ void tile_a(const Ctx&, const uint32_t* rw,
                                                  int t, int q, const uint32_t* lut,
                                                  uint32_t& p0, uint32_t& p1) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        const uint32_t qs4 = rw[4 + c128 * 8 + h * 4 + q];
        const uint32_t qa = (qs4 >> (2 * j)) & 0x03030303u;
        p0 = pack_lut2(lut, qa & 0xFFu, (qa >> 8) & 0xFFu);
        p1 = pack_lut2(lut, (qa >> 16) & 0xFFu, qa >> 24);
    }
    static constexpr uint32_t kF5Base = 0x64006400u;
    static constexpr uint32_t kF5Sub = 0x64006400u;
    static constexpr int kF5ScBias = 0;
    static constexpr uint32_t kF5ScSub = 0x64006400u;
    __device__ static __forceinline__ void tile_a_f5(const Ctx&, const uint32_t* rw,
                                                     int t, int q, uint32_t& p0,
                                                     uint32_t& p1) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        const uint32_t qs4 = rw[4 + c128 * 8 + h * 4 + q];
        const uint32_t qa = (qs4 >> (2 * j)) & 0x03030303u;
        p0 = f5_pack2(qa, kF5Base, kF5Sub);
        p1 = f5_pack2(qa >> 16, kF5Base, kF5Sub);
    }
};

template <> struct QTraits<GQ_Q3_K> {
    static constexpr int kSegBytes = 110;
    static constexpr int kCopyWords = 28;  // staged words incl. padding
    static constexpr int kStageWords = 28;
    static constexpr int kLutN = 8;
    static constexpr bool kHasBeta = false;
    static constexpr int kTilesPerSB = 16;
    static constexpr int kRowBytes2048 = 880;
    static constexpr int kRowBytes512 = 220;
    struct Ctx {
        float dall;
        uint32_t sw0, sw1, sw2;
        uint32_t hm0, hm1;
    };
    __device__ static __forceinline__ float lut_val(int v) { return float(v - 4); }
    __device__ static __forceinline__ int x_off(int pid) {
        const int t = pid >> 3, hi = (pid >> 2) & 1, q = pid & 3;
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        return c128 * 128 + j * 32 + h * 16 + 4 * q + 2 * hi;
    }
    __device__ static __forceinline__ int xs_base(int t) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        return c128 * 128 + j * 32 + h * 16;
    }
    __device__ static __forceinline__ void load_ctx(const uint32_t* rw, int q, Ctx& c) {
        c.dall = half_bits_to_float(rw[27] & 0xFFFFu);
        c.sw0 = rw[24];
        c.sw1 = rw[25];
        c.sw2 = rw[26];
        c.hm0 = rw[q];
        c.hm1 = rw[4 + q];
    }
    __device__ static __forceinline__ void tile_sc(const Ctx& c, const uint32_t*, int t,
                                                    int& sc) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        const int sb = c128 * 8 + j * 2 + h;
        const uint32_t w = ((sb >> 2) & 1) ? c.sw1 : c.sw0;
        const int ubyte = int((w >> (8 * (sb & 3))) & 0xFFu);
        const int nib = (sb >= 8) ? (ubyte >> 4) : (ubyte & 15);
        const int hi2 =
            int((((c.sw2 >> (8 * (sb & 3))) & 0xFFu) >> (2 * (sb >> 2))) & 3u);
        sc = (nib | (hi2 << 4)) - 32;
    }
    __device__ static __forceinline__ float tile_m(const Ctx&, const uint32_t*, int) {
        return 0.0f;
    }
    __device__ static __forceinline__ void block_scale(const Ctx& c, const uint32_t*, int,
                                                       float& d, float& dmin) {
        d = c.dall;
        dmin = 0.0f;
    }
    __device__ static __forceinline__ void tile_a(const Ctx& c, const uint32_t* rw,
                                                  int t, int q, const uint32_t* lut,
                                                  uint32_t& p0, uint32_t& p1) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        const uint32_t qs4 = rw[8 + c128 * 8 + h * 4 + q];
        const uint32_t hm = h ? c.hm1 : c.hm0;
        const uint32_t q_spread = (qs4 >> (2 * j)) & 0x03030303u;
        const uint32_t h_spread = (hm >> (c128 * 4 + j)) & 0x01010101u;
        const uint32_t qa = q_spread | (h_spread << 2);
        p0 = pack_lut2(lut, qa & 0xFFu, (qa >> 8) & 0xFFu);
        p1 = pack_lut2(lut, (qa >> 16) & 0xFFu, qa >> 24);
    }
    static constexpr uint32_t kF5Base = 0x64046404u;
    static constexpr uint32_t kF5Sub = 0x64086408u;
    static constexpr int kF5ScBias = 64;
    static constexpr uint32_t kF5ScSub = 0x64406440u;
    __device__ static __forceinline__ void tile_a_f5(const Ctx& c, const uint32_t* rw,
                                                     int t, int q, uint32_t& p0,
                                                     uint32_t& p1) {
        const int h = t >> 3, c128 = (t >> 2) & 1, j = t & 3;
        const uint32_t qs4 = rw[8 + c128 * 8 + h * 4 + q];
        const uint32_t hm = h ? c.hm1 : c.hm0;
        const uint32_t q_spread = (qs4 >> (2 * j)) & 0x03030303u;
        const uint32_t h_spread = (hm >> (c128 * 4 + j)) & 0x01010101u;
        const uint32_t qa = q_spread | (h_spread << 2);
        p0 = f5_pack2(qa, kF5Base, kF5Sub);
        p1 = f5_pack2(qa >> 16, kF5Base, kF5Sub);
    }
};

template <> struct QTraits<GQ_Q4_K> {
    static constexpr int kSegBytes = 144;
    static constexpr int kCopyWords = 36;
    static constexpr int kStageWords = 36;
    static constexpr int kLutN = 16;
    static constexpr bool kHasBeta = true;
    static constexpr int kTilesPerSB = 16;
    static constexpr int kRowBytes2048 = 1152;
    static constexpr int kRowBytes512 = 288;
    struct Ctx {
        uint32_t sw0, sw1, sw2;
    };
    __device__ static __forceinline__ float lut_val(int v) { return float(v); }
    __device__ static __forceinline__ int x_off(int pid) {
        const int t = pid >> 3, hi = (pid >> 2) & 1, q = pid & 3;
        const int s32 = t >> 1, h = t & 1;
        return s32 * 32 + h * 16 + 4 * q + 2 * hi;
    }
    __device__ static __forceinline__ int xs_base(int t) {
        const int s32 = t >> 1, h = t & 1;
        return s32 * 32 + h * 16;
    }
    __device__ static __forceinline__ void load_ctx(const uint32_t* rw, int, Ctx& c) {
        c.sw0 = rw[1];
        c.sw1 = rw[2];
        c.sw2 = rw[3];
    }
    __device__ static __forceinline__ uint32_t sb_byte(const Ctx& c, int idx) {
        const uint32_t w = (idx < 4) ? c.sw0 : ((idx < 8) ? c.sw1 : c.sw2);
        return (w >> (8 * (idx & 3))) & 0xFFu;
    }
    __device__ static __forceinline__ void tile_sc(const Ctx& c, const uint32_t*, int t,
                                                    int& sc) {
        const int s32 = t >> 1;
        uint32_t scv;
        if (s32 < 4) {
            scv = sb_byte(c, s32) & 63u;
        } else {
            scv = (sb_byte(c, s32 + 4) & 15u) | ((sb_byte(c, s32 - 4) >> 6) << 4);
        }
        sc = int(scv);
    }
    __device__ static __forceinline__ float tile_m(const Ctx& c, const uint32_t*, int t) {
        const int s32 = t >> 1;
        uint32_t mv;
        if (s32 < 4) {
            mv = sb_byte(c, s32 + 4) & 63u;
        } else {
            mv = (sb_byte(c, s32 + 4) >> 4) | ((sb_byte(c, s32) >> 6) << 4);
        }
        return float(mv);
    }
    __device__ static __forceinline__ void block_scale(const Ctx&, const uint32_t* rw, int,
                                                       float& d, float& dmin) {
        const uint32_t dd = rw[0];
        d = half_bits_to_float(dd & 0xFFFFu);
        dmin = half_bits_to_float(dd >> 16);
    }
    __device__ static __forceinline__ void tile_a(const Ctx&, const uint32_t* rw,
                                                  int t, int q, const uint32_t* lut,
                                                  uint32_t& p0, uint32_t& p1) {
        const int s32 = t >> 1, h = t & 1;
        const uint32_t qs4 = rw[4 + (s32 >> 1) * 8 + h * 4 + q];
        const uint32_t w4 = (qs4 >> (4 * (s32 & 1))) & 0x0F0F0F0Fu;
        p0 = pack_lut2(lut, w4 & 0xFFu, (w4 >> 8) & 0xFFu);
        p1 = pack_lut2(lut, (w4 >> 16) & 0xFFu, w4 >> 24);
    }
    static constexpr uint32_t kF5Base = 0x64006400u;
    static constexpr uint32_t kF5Sub = 0x64006400u;
    static constexpr int kF5ScBias = 0;
    static constexpr uint32_t kF5ScSub = 0x64006400u;
    __device__ static __forceinline__ void tile_a_f5(const Ctx&, const uint32_t* rw,
                                                     int t, int q, uint32_t& p0,
                                                     uint32_t& p1) {
        const int s32 = t >> 1, h = t & 1;
        const uint32_t qs4 = rw[4 + (s32 >> 1) * 8 + h * 4 + q];
        const uint32_t w4 = (qs4 >> (4 * (s32 & 1))) & 0x0F0F0F0Fu;
        p0 = f5_pack2(w4, kF5Base, kF5Sub);
        p1 = f5_pack2(w4 >> 16, kF5Base, kF5Sub);
    }
};

template <> struct QTraits<GQ_Q5_K> {
    static constexpr int kSegBytes = 176;
    static constexpr int kCopyWords = 44;
    static constexpr int kStageWords = 44;
    static constexpr int kLutN = 32;
    static constexpr bool kHasBeta = true;
    static constexpr int kTilesPerSB = 16;
    static constexpr int kRowBytes2048 = 1408;
    static constexpr int kRowBytes512 = 352;
    struct Ctx {
        uint32_t sw0, sw1, sw2;
    };
    __device__ static __forceinline__ float lut_val(int v) { return float(v); }
    __device__ static __forceinline__ int x_off(int pid) {
        const int t = pid >> 3, hi = (pid >> 2) & 1, q = pid & 3;
        const int s32 = t >> 1, h = t & 1;
        return s32 * 32 + h * 16 + 4 * q + 2 * hi;
    }
    __device__ static __forceinline__ int xs_base(int t) {
        const int s32 = t >> 1, h = t & 1;
        return s32 * 32 + h * 16;
    }
    __device__ static __forceinline__ void load_ctx(const uint32_t* rw, int, Ctx& c) {
        c.sw0 = rw[1];
        c.sw1 = rw[2];
        c.sw2 = rw[3];
    }
    __device__ static __forceinline__ uint32_t sb_byte(const Ctx& c, int idx) {
        const uint32_t w = (idx < 4) ? c.sw0 : ((idx < 8) ? c.sw1 : c.sw2);
        return (w >> (8 * (idx & 3))) & 0xFFu;
    }
    __device__ static __forceinline__ void tile_sc(const Ctx& c, const uint32_t*, int t,
                                                    int& sc) {
        const int s32 = t >> 1;
        uint32_t scv;
        if (s32 < 4) {
            scv = sb_byte(c, s32) & 63u;
        } else {
            scv = (sb_byte(c, s32 + 4) & 15u) | ((sb_byte(c, s32 - 4) >> 6) << 4);
        }
        sc = int(scv);
    }
    __device__ static __forceinline__ float tile_m(const Ctx& c, const uint32_t*, int t) {
        const int s32 = t >> 1;
        uint32_t mv;
        if (s32 < 4) {
            mv = sb_byte(c, s32 + 4) & 63u;
        } else {
            mv = (sb_byte(c, s32 + 4) >> 4) | ((sb_byte(c, s32) >> 6) << 4);
        }
        return float(mv);
    }
    __device__ static __forceinline__ void block_scale(const Ctx&, const uint32_t* rw, int,
                                                       float& d, float& dmin) {
        const uint32_t dd = rw[0];
        d = half_bits_to_float(dd & 0xFFFFu);
        dmin = half_bits_to_float(dd >> 16);
    }
    __device__ static __forceinline__ void tile_a(const Ctx&, const uint32_t* rw,
                                                  int t, int q, const uint32_t* lut,
                                                  uint32_t& p0, uint32_t& p1) {
        const int s32 = t >> 1, h = t & 1;
        const uint32_t ql4 = rw[12 + (s32 >> 1) * 8 + h * 4 + q];
        const uint32_t qh = rw[4 + h * 4 + q];
        const uint32_t nib = (ql4 >> (4 * (s32 & 1))) & 0x0F0F0F0Fu;
        const uint32_t hb = (qh >> s32) & 0x01010101u;
        const uint32_t qa = nib | (hb << 4);
        p0 = pack_lut2(lut, qa & 0xFFu, (qa >> 8) & 0xFFu);
        p1 = pack_lut2(lut, (qa >> 16) & 0xFFu, qa >> 24);
    }
    static constexpr uint32_t kF5Base = 0x64006400u;
    static constexpr uint32_t kF5Sub = 0x64006400u;
    static constexpr int kF5ScBias = 0;
    static constexpr uint32_t kF5ScSub = 0x64006400u;
    __device__ static __forceinline__ void tile_a_f5(const Ctx&, const uint32_t* rw,
                                                     int t, int q, uint32_t& p0,
                                                     uint32_t& p1) {
        const int s32 = t >> 1, h = t & 1;
        const uint32_t ql4 = rw[12 + (s32 >> 1) * 8 + h * 4 + q];
        const uint32_t qh = rw[4 + h * 4 + q];
        const uint32_t nib = (ql4 >> (4 * (s32 & 1))) & 0x0F0F0F0Fu;
        const uint32_t hb = (qh >> s32) & 0x01010101u;
        const uint32_t qa = nib | (hb << 4);
        p0 = f5_pack2(qa, kF5Base, kF5Sub);
        p1 = f5_pack2(qa >> 16, kF5Base, kF5Sub);
    }
};

// ---------------------------------------------------------------------------
// Prefill weight staging (GGML block -> shared rows, streaming)
//
// REP == true: O1 L32 repacked global layout (128B-aligned SoA planes) staged
// with coalesced uint4/uint32 loads into the QTraits shared row layout.
// REP == false: legacy raw row-major GGUF blocks (used for Q4_K / un-repacked
// fallback); Q2_0 raw blocks are unpacked into the same O1 shared layout.
// ---------------------------------------------------------------------------
template <int QT, int K, bool REP>
__device__ __forceinline__ void pf_stage_warp(const uint8_t* __restrict__ mat_base,
                                              int row_bytes, int o0, int kb,
                                              uint32_t* __restrict__ wbuf, int lane,
                                              uint64_t evf_pol) {
    using TR = QTraits<QT>;
    constexpr int SW = TR::kStageWords;
    if constexpr (REP) {
        using LT = L32T<QT, K>;
        const int tile = o0 >> 5;
        const int r0 = o0 & 31;  // multiple of 16
        const uint8_t* base = mat_base + size_t(tile) * LT::tile_bytes;
        const uint8_t* qsP = base + LT::qs_off + size_t(kb) * LT::qs_kb;
        const uint8_t* hmP = base + LT::hm_off + size_t(kb) * LT::hm_kb;
        const uint8_t* scP = base + LT::sc_off + size_t(kb) * LT::sc_kb;
        const uint8_t* ddP = base + LT::dd_off + size_t(kb) * LT::dd_kb;
        const uint8_t* dP = base + LT::d_off + size_t(kb) * LT::d_kb;
        if constexpr (QT == GQ_Q5_K) {
            // 16 rows x 8 chunks = 128 uint4 (4 per lane; contiguous 2 KiB).
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = lane + 32 * it;
                const int row = j >> 3, c = j & 7;
                const uint4 v =
                    ld_evf_v4(qsP + r0 * 128 + j * 16, evf_pol);
                *reinterpret_cast<uint4*>(&wbuf[row * SW + 12 + 4 * c]) = v;
            }
        } else {
            // 16 rows x 4 chunks = 64 uint4 (2 per lane; contiguous 1 KiB).
            constexpr int dst_base =
                (QT == GQ_Q3_K) ? 8 : ((QT == GQ_Q2_K) ? 4 : 0);
            #pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int j = lane + 32 * it;
                const int row = j >> 2, c = j & 3;
                const uint4 v =
                    ld_evf_v4(qsP + r0 * 64 + j * 16, evf_pol);
                *reinterpret_cast<uint4*>(&wbuf[row * SW + dst_base + 4 * c]) = v;
            }
        }
        if constexpr (LT::kHm > 0) {
            const int row = lane >> 1, c = lane & 1;
            const uint4 v =
                ld_evf_v4(hmP + r0 * 32 + lane * 16, evf_pol);
            constexpr int dst_base = (QT == GQ_Q3_K) ? 0 : 4;
            *reinterpret_cast<uint4*>(&wbuf[row * SW + dst_base + 4 * c]) = v;
        }
        if constexpr (QT == GQ_Q2_K) {
            if (lane < 16) {
                const uint4 v =
                    ld_evf_v4(scP + r0 * 16 + lane * 16, evf_pol);
                *reinterpret_cast<uint4*>(&wbuf[lane * SW + 0]) = v;
            }
        } else if constexpr (LT::kSc > 0) {
            // Q3_K / Q5_K: 16 rows x 12B = 48 u32 (2 rounds, 4B aligned).
            constexpr int sc_base = (QT == GQ_Q3_K) ? 24 : 1;
            if (lane < 32) {
                const int row = lane / 3, w = lane - row * 3;
                wbuf[row * SW + sc_base + w] =
                    ld_evf_u32(scP + r0 * 12 + lane * 4, evf_pol);
            }
            if (lane < 16) {
                const int j = 32 + lane;
                const int row = j / 3, w = j - row * 3;
                wbuf[row * SW + sc_base + w] =
                    ld_evf_u32(scP + r0 * 12 + j * 4, evf_pol);
            }
        }
        if constexpr (LT::kDd > 0) {
            if (lane < 16) {
                constexpr int dd_base = (QT == GQ_Q2_K) ? 20 : 0;
                wbuf[lane * SW + dd_base] = ld_evf_u32(ddP + r0 * 4 + lane * 4, evf_pol);
            }
        }
        if constexpr (QT == GQ_Q3_K) {
            if (lane < 16) {
                wbuf[lane * SW + 27] = ld_evf_u16(dP + r0 * 2 + lane * 2, evf_pol);
            }
        } else if constexpr (QT == GQ_Q2_0) {
            // 16 rows x 8B (4 f16 d) = 128B = 32 u32 (1 per lane).
            const int row = lane >> 1, w = lane & 1;
            wbuf[row * SW + 16 + w] = ld_evf_u32(dP + r0 * 8 + lane * 4, evf_pol);
        }
        return;
    }
    // ---- Legacy raw row-major GGUF blocks ----
    if constexpr (QT == GQ_Q2_0) {
        // Raw 4 x 18B blocks -> O1 shared layout (words 0..15 qs, 16..17 d).
        if (lane < 16) {
            const uint8_t* rp =
                mat_base + size_t(o0 + lane) * row_bytes + size_t(kb) * 72;
            uint8_t* db = reinterpret_cast<uint8_t*>(wbuf + lane * SW);
            #pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                const uint8_t* sp = rp + sb * 18;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    *reinterpret_cast<uint16_t*>(db + sb * 16 + 2 * i) =
                        *reinterpret_cast<const uint16_t*>(sp + 2 + 2 * i);
                *reinterpret_cast<uint16_t*>(db + 64 + sb * 2) =
                    *reinterpret_cast<const uint16_t*>(sp);
            }
        }
        return;
    }
    if constexpr (QT == GQ_Q3_K) {
        if ((kb & 1) == 0) {
            const uint8_t* base = mat_base + size_t(o0) * row_bytes + size_t(kb) * 110;
            if (lane < 27) {
                const uint8_t* rp = base + lane * 4;
                #pragma unroll
                for (int r = 0; r < 16; ++r)
                    wbuf[r * SW + lane] = ld_cs_u32(rp + size_t(r) * row_bytes);
            }
            if (lane < 16) {
                const uint8_t* rp = base + size_t(lane) * row_bytes + 108;
                wbuf[lane * SW + 27] = ld_cs_u16(rp);
            }
        } else {
            if (lane < 28) {
                const uint8_t* base =
                    mat_base + size_t(o0) * row_bytes + size_t(kb) * 110 - 2;
                const uint8_t* rp = base + lane * 4;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const uint8_t* p = rp + size_t(r) * row_bytes;
                    const uint32_t a = ld_cs_u32(p);
                    uint32_t b = 0u;
                    if (lane < 27) b = ld_cs_u32(p + 4);
                    wbuf[r * SW + lane] =
                        (lane < 27) ? __byte_perm(a, b, 0x5432u) : (a >> 16);
                }
            }
        }
    } else {
        constexpr int RW = TR::kCopyWords;
        constexpr int TOTAL = 16 * RW;
        const uint8_t* base =
            mat_base + size_t(o0) * row_bytes + size_t(kb) * TR::kSegBytes;
        #pragma unroll
        for (int it = 0; it < (TOTAL + 31) / 32; ++it) {
            const int idx = lane + 32 * it;
            if (idx < TOTAL) {
                const int r = idx / RW;
                const int w = idx - r * RW;
                wbuf[r * SW + w] =
                    ld_cs_u32(base + size_t(r) * row_bytes + size_t(w) * 4);
            }
        }
    }
}

// Stage the 256-wide x tile as hi+lo f16 (fp32-accurate MMA B fragments) plus
// per-16-sub-block exact f32 x sums for the offset (beta) term.
template <int QT, int IN_STRIDE, int MODE = 0, int NTHREADS = 256>
__device__ __forceinline__ void pf_stage_x_tile(const float* __restrict__ x_in, int nrc,
                                                const int* __restrict__ s_in, int kb,
                                                int tid, uint32_t* __restrict__ sx_hi,
                                                uint32_t* __restrict__ sx_lo,
                                                float* __restrict__ sxs) {
    using TR = QTraits<QT>;
    if constexpr (MODE == 1 && NTHREADS == 256) {
        // Prefetch 4 routes per thread to overlap the global-load latency of
        // the 256-wide x tile staging.  Same per-element conversion order.
        const int rt0 = tid >> 7;  // 0 or 1
        const int pid = tid & 127;
        const int xo = TR::x_off(pid);
        const int t = pid >> 3, hsel = (pid >> 2) & 1, q = pid & 3;
        const int tq = t * 4 + q;
        constexpr int kPref = 4;
        constexpr int kPrefStep = 2 * kPref;
        for (int rbase = rt0; rbase < nrc; rbase += kPrefStep) {
            float2 v[kPref];
            #pragma unroll
            for (int j = 0; j < kPref; ++j) {
                const int r = rbase + 2 * j;
                if (r < nrc) {
                    const float* xp =
                        x_in + size_t(s_in[r]) * IN_STRIDE + kb * 256 + xo;
                    v[j] = *reinterpret_cast<const float2*>(xp);
                }
            }
            #pragma unroll
            for (int j = 0; j < kPref; ++j) {
                const int r = rbase + 2 * j;
                if (r < nrc) {
                    const __half2 h2 = __floats2half2_rn(v[j].x, v[j].y);
                    const float2 hf = __half22float2(h2);
                    const __half2 l2 = __floats2half2_rn(v[j].x - hf.x, v[j].y - hf.y);
                    const uint32_t h2b = *reinterpret_cast<const uint32_t*>(&h2);
                    const uint32_t l2b = *reinterpret_cast<const uint32_t*>(&l2);
                    if constexpr (MODE == 1) {
                        const int quad = (tq ^ ((r & 1) << 2)) * 4;
                        const int base = r * 256 + quad;
                        sx_hi[base + hsel] = h2b;
                        sx_hi[base + 2 + hsel] = l2b;
                    } else {
                        const int sw = pid ^ ((r & 7) << 2);
                        sx_hi[r * kPf5SxStride + sw] = h2b;
                        sx_lo[r * kPf5SxStride + sw] = l2b;
                    }
                }
            }
        }
    } else {
        for (int p = tid; p < nrc * 128; p += NTHREADS) {
            const int rt = p >> 7, pid = p & 127;
            const float* xp =
                x_in + size_t(s_in[rt]) * IN_STRIDE + kb * 256 + TR::x_off(pid);
            const float2 v = *reinterpret_cast<const float2*>(xp);
            const __half2 h2 = __floats2half2_rn(v.x, v.y);
            const float2 hf = __half22float2(h2);
            const __half2 l2 = __floats2half2_rn(v.x - hf.x, v.y - hf.y);
            const uint32_t h2b = *reinterpret_cast<const uint32_t*>(&h2);
            const uint32_t l2b = *reinterpret_cast<const uint32_t*>(&l2);
            if constexpr (MODE == 1) {
                const int t = pid >> 3, hsel = (pid >> 2) & 1, q = pid & 3;
                const int quad = ((t * 4 + q) ^ ((rt & 1) << 2)) * 4;
                const int base = rt * 256 + quad;
                sx_hi[base + hsel] = h2b;
                sx_hi[base + 2 + hsel] = l2b;
            } else if constexpr (MODE == 2) {
                const int sw = pid ^ ((rt & 7) << 2);
                sx_hi[rt * kPf5SxStride + sw] = h2b;
                sx_lo[rt * kPf5SxStride + sw] = l2b;
            } else {
                sx_hi[rt * kSxRouteStride + pid] = h2b;
                sx_lo[rt * kSxRouteStride + pid] = l2b;
            }
        }
    }
    if constexpr (TR::kHasBeta) {
        if constexpr (NTHREADS == 256) {
            // tid = rt0 * 16 + t, rt0 in 0..15, t in 0..15; up to 2 routes.
            const int t = tid & 15;
            const int rt0 = tid >> 4;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int rt = rt0 + 16 * j;
                if (rt < nrc) {
                    const float* xp =
                        x_in + size_t(s_in[rt]) * IN_STRIDE + kb * 256 + TR::xs_base(t);
                    const float4 a = *reinterpret_cast<const float4*>(xp);
                    const float4 b = *reinterpret_cast<const float4*>(xp + 4);
                    const float4 c = *reinterpret_cast<const float4*>(xp + 8);
                    const float4 e = *reinterpret_cast<const float4*>(xp + 12);
                    sxs[rt * kXsStride + t] = ((a.x + a.y) + (a.z + a.w)) +
                                              ((b.x + b.y) + (b.z + b.w)) +
                                              ((c.x + c.y) + (c.z + c.w)) +
                                              ((e.x + e.y) + (e.z + e.w));
                }
            }
        } else {
            for (int item = tid; item < nrc * 16; item += NTHREADS) {
                const int rt = item >> 4, t = item & 15;
                const float* xp =
                    x_in + size_t(s_in[rt]) * IN_STRIDE + kb * 256 + TR::xs_base(t);
                const float4 a = *reinterpret_cast<const float4*>(xp);
                const float4 b = *reinterpret_cast<const float4*>(xp + 4);
                const float4 c = *reinterpret_cast<const float4*>(xp + 8);
                const float4 e = *reinterpret_cast<const float4*>(xp + 12);
                sxs[rt * kXsStride + t] = ((a.x + a.y) + (a.z + a.w)) +
                                          ((b.x + b.y) + (b.z + b.w)) +
                                          ((c.x + c.y) + (c.z + c.w)) +
                                          ((e.x + e.y) + (e.z + e.w));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill Tensor Core tile compute helpers
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t hmul2_u32(uint32_t p, __half2 s) {
    const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&p), s);
    return *reinterpret_cast<const uint32_t*>(&v);
}

// One matrix projection for one 16-route chunk (up to 2 N-tiles) of a 256-wide
// K block. A fragments hold the exact integer sc*q (<=2049, exact in f16),
// accumulated over each scale block into c_blk, then scaled by dall once in
// FP32. Q2_K/Q4_K/Q5_K accumulate m_t * sum_x_t in FP32 over the 256-element
// superblock and subtract dmin * b_blk once.
template <int QT, int NT_BASE>
__device__ __forceinline__ void pf_tile_chunk_one(
    const uint32_t* __restrict__ rwa, const uint32_t* __restrict__ rwb,
    const uint32_t* __restrict__ lut, const uint32_t* __restrict__ sx_hi,
    const uint32_t* __restrict__ sx_lo, const float* __restrict__ sxs,
    int n_nt, int nrc, int q, int rowg, float (&acc)[4][4]) {
    using TR = QTraits<QT>;
    typename TR::Ctx ca, cb;
    TR::load_ctx(rwa, q, ca);
    TR::load_ctx(rwb, q, cb);
    constexpr int kTPS = TR::kTilesPerSB;
    constexpr int kBlocks = 16 / kTPS;
    #pragma unroll 1
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int t0 = blk * kTPS;
        float d0, dm0, d8, dm8;
        {
        float cblk[2][4] = {};
        #pragma unroll 1
        for (int tt = 0; tt < kTPS; ++tt) {
            const int t = t0 + tt;
            uint32_t a00, a02, a01, a03;
            TR::tile_a(ca, rwa, t, q, lut, a00, a02);
            TR::tile_a(cb, rwb, t, q, lut, a01, a03);
            if constexpr (QT != GQ_Q2_0) {
                int sc0, sc8;
                TR::tile_sc(ca, rwa, t, sc0);
                TR::tile_sc(cb, rwb, t, sc8);
                const __half2 hs0 = __floats2half2_rn(float(sc0), float(sc0));
                const __half2 hs8 = __floats2half2_rn(float(sc8), float(sc8));
                a00 = hmul2_u32(a00, hs0);
                a02 = hmul2_u32(a02, hs0);
                a01 = hmul2_u32(a01, hs8);
                a03 = hmul2_u32(a03, hs8);
            }
            const uint32_t a[4] = {a00, a01, a02, a03};
            const float z4[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ln = 0; ln < 2; ++ln) {
                if (ln < n_nt) {
                    const int rt = ln * 8 + rowg;
                    uint32_t b0h = 0u, b1h = 0u, b0l = 0u, b1l = 0u;
                    if (rt < nrc) {
                        const int idx = rt * kSxRouteStride + t * 8 + q;
                        b0h = sx_hi[idx];
                        b1h = sx_hi[idx + 4];
                        b0l = sx_lo[idx];
                        b1l = sx_lo[idx + 4];
                    }
                    float tmp[4];
                    mma_f16(tmp, a, b0h, b1h, z4);
                    mma_f16(tmp, a, b0l, b1l, tmp);
                    cblk[ln][0] += tmp[0];
                    cblk[ln][1] += tmp[1];
                    cblk[ln][2] += tmp[2];
                    cblk[ln][3] += tmp[3];
                }
            }
        }
        TR::block_scale(ca, rwa, blk, d0, dm0);
        TR::block_scale(cb, rwb, blk, d8, dm8);
        #pragma unroll
        for (int ln = 0; ln < 2; ++ln) {
            if (ln < n_nt) {
                const int gnt = NT_BASE + ln;
                acc[gnt][0] = fmaf(d0, cblk[ln][0], acc[gnt][0]);
                acc[gnt][1] = fmaf(d0, cblk[ln][1], acc[gnt][1]);
                acc[gnt][2] = fmaf(d8, cblk[ln][2], acc[gnt][2]);
                acc[gnt][3] = fmaf(d8, cblk[ln][3], acc[gnt][3]);
            }
        }
        }
        if constexpr (TR::kHasBeta) {
            if constexpr (QT == GQ_Q5_K) {
                // Keep the per-superblock beta accumulator to 4 floats on the
                // largest quant type (0 spills at 128 regs / 2 CTAs per SM).
                #pragma unroll
                for (int ln = 0; ln < 2; ++ln) {
                    if (ln < n_nt) {
                        float bblk[4] = {};
                        #pragma unroll 1
                        for (int tt = 0; tt < kTPS; ++tt) {
                            const int t = t0 + tt;
                            const float m0f = TR::tile_m(ca, rwa, t);
                            const float m8f = TR::tile_m(cb, rwb, t);
                            const int col0 = ln * 8 + 2 * q;
                            const int col1 = col0 + 1;
                            const float x0 =
                                (col0 < nrc) ? sxs[col0 * kXsStride + t] : 0.0f;
                            const float x1 =
                                (col1 < nrc) ? sxs[col1 * kXsStride + t] : 0.0f;
                            bblk[0] = fmaf(m0f, x0, bblk[0]);
                            bblk[1] = fmaf(m0f, x1, bblk[1]);
                            bblk[2] = fmaf(m8f, x0, bblk[2]);
                            bblk[3] = fmaf(m8f, x1, bblk[3]);
                        }
                        const int gnt = NT_BASE + ln;
                        acc[gnt][0] = fmaf(-dm0, bblk[0], acc[gnt][0]);
                        acc[gnt][1] = fmaf(-dm0, bblk[1], acc[gnt][1]);
                        acc[gnt][2] = fmaf(-dm8, bblk[2], acc[gnt][2]);
                        acc[gnt][3] = fmaf(-dm8, bblk[3], acc[gnt][3]);
                    }
                }
            } else {
                float bblk[2][4] = {};
                #pragma unroll 1
                for (int tt = 0; tt < kTPS; ++tt) {
                    const int t = t0 + tt;
                    const float m0f = TR::tile_m(ca, rwa, t);
                    const float m8f = TR::tile_m(cb, rwb, t);
                    #pragma unroll
                    for (int ln = 0; ln < 2; ++ln) {
                        if (ln < n_nt) {
                            const int col0 = ln * 8 + 2 * q;
                            const int col1 = col0 + 1;
                            const float x0 =
                                (col0 < nrc) ? sxs[col0 * kXsStride + t] : 0.0f;
                            const float x1 =
                                (col1 < nrc) ? sxs[col1 * kXsStride + t] : 0.0f;
                            bblk[ln][0] = fmaf(m0f, x0, bblk[ln][0]);
                            bblk[ln][1] = fmaf(m0f, x1, bblk[ln][1]);
                            bblk[ln][2] = fmaf(m8f, x0, bblk[ln][2]);
                            bblk[ln][3] = fmaf(m8f, x1, bblk[ln][3]);
                        }
                    }
                }
                #pragma unroll
                for (int ln = 0; ln < 2; ++ln) {
                    if (ln < n_nt) {
                        const int gnt = NT_BASE + ln;
                        acc[gnt][0] = fmaf(-dm0, bblk[ln][0], acc[gnt][0]);
                        acc[gnt][1] = fmaf(-dm0, bblk[ln][1], acc[gnt][1]);
                        acc[gnt][2] = fmaf(-dm8, bblk[ln][2], acc[gnt][2]);
                        acc[gnt][3] = fmaf(-dm8, bblk[ln][3], acc[gnt][3]);
                    }
                }
            }
        }
    }
}

template <int QT>
__device__ __forceinline__ void pf_tile_chunk_dispatch(
    const uint32_t* __restrict__ rwa, const uint32_t* __restrict__ rwb,
    const uint32_t* __restrict__ lut, const uint32_t* __restrict__ sx_hi,
    const uint32_t* __restrict__ sx_lo, const float* __restrict__ sxs, int nt_base,
    int n_nt, int nrc, int q, int rowg, float (&acc)[4][4]) {
    if (nt_base == 0)
        pf_tile_chunk_one<QT, 0>(rwa, rwb, lut, sx_hi, sx_lo, sxs, n_nt, nrc, q, rowg,
                                 acc);
    else
        pf_tile_chunk_one<QT, 2>(rwa, rwb, lut, sx_hi, sx_lo, sxs, n_nt, nrc, q, rowg,
                                 acc);
}

// Single-matrix projection over KSEG 256-element blocks (down + mixed gate/up).
// KSEG is the superblock count per row (8 for gate/up, 2 for down) == L32 K.
template <int QT, int IN_STRIDE, int KSEG, bool REP>
__device__ __forceinline__ void pf_run_proj(
    const float* __restrict__ x_in, int nr, const uint8_t* __restrict__ wbase, int o0,
    const int* __restrict__ s_in, uint32_t* __restrict__ swarp,
    uint32_t* __restrict__ sx_hi, uint32_t* __restrict__ sx_lo,
    float* __restrict__ sxs, const uint32_t* __restrict__ lut, int tid, int lane,
    float (&acc)[4][4], uint64_t evf_pol) {
    using TR = QTraits<QT>;
    constexpr int kSW = TR::kStageWords;
    constexpr int kRowBytes = (IN_STRIDE == 2048) ? TR::kRowBytes2048 : TR::kRowBytes512;
    const int q = lane & 3, rowg = lane >> 2;
    const int n_tiles = (nr + 7) >> 3;
    const uint32_t* rwa = swarp + rowg * kSW;
    const uint32_t* rwb = swarp + (rowg + 8) * kSW;
    #pragma unroll 1
    for (int kb = 0; kb < KSEG; ++kb) {
        pf_stage_warp<QT, KSEG, REP>(wbase, kRowBytes, o0, kb, swarp, lane, evf_pol);
        __syncwarp();
        #pragma unroll 1
        for (int nt_base = 0; nt_base < n_tiles; nt_base += 2) {
            const int r0 = nt_base * 8;
            const int nrc = min(16, nr - r0);
            const int n_nt = min(2, n_tiles - nt_base);
            pf_stage_x_tile<QT, IN_STRIDE>(x_in, nrc, s_in + r0, kb, tid, sx_hi, sx_lo,
                                           sxs);
            __syncthreads();
            pf_tile_chunk_dispatch<QT>(rwa, rwb, lut, sx_hi, sx_lo, sxs, nt_base, n_nt, nrc, q,
                                       rowg, acc);
            __syncthreads();
        }
    }
}

// Coalesced gate/up SwiGLU epilogue (reuses sx as a per-warp 8x20 staging buf).
__device__ __forceinline__ void pf_gu_epilogue(const float (&accg)[4][4],
                                               const float (&accu)[4][4],
                                               const int* __restrict__ s_dst,
                                               float* __restrict__ ebuf,
                                               float* __restrict__ y_inter, int o0,
                                               int nr, int n_tiles, int lane, int q,
                                               int rowg) {
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt < n_tiles) {
            const int c0 = 2 * q, c1 = c0 + 1;
            const float h00 = silu_mul(accg[nt][0], accu[nt][0]);
            const float h01 = silu_mul(accg[nt][1], accu[nt][1]);
            const float h10 = silu_mul(accg[nt][2], accu[nt][2]);
            const float h11 = silu_mul(accg[nt][3], accu[nt][3]);
            ebuf[c0 * 20 + rowg] = h00;
            ebuf[c1 * 20 + rowg] = h01;
            ebuf[c0 * 20 + rowg + 8] = h10;
            ebuf[c1 * 20 + rowg + 8] = h11;
            __syncwarp();
            const int rloc = lane & 15, rhalf = lane >> 4;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int cc = it * 2 + rhalf;
                const int col = nt * 8 + cc;
                if (col < nr)
                    y_inter[size_t(s_dst[col]) * kGateOut + o0 + rloc] =
                        ebuf[cc * 20 + rloc];
            }
            __syncwarp();
        }
    }
}

// ---------------------------------------------------------------------------
// Prefill kernels
// ---------------------------------------------------------------------------
template <int QT, bool REP>
__global__ void __launch_bounds__(256, 2) moe_gguf_pf_gu_fused_kernel(
    GgufMoeSnapshot W, const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_token, const int32_t* __restrict__ route_orig) {
    using TR = QTraits<QT>;
    constexpr int kSW = TR::kStageWords;
    constexpr bool kDual = (kSW <= 28);
    constexpr int kSwBufs = kDual ? 2 : 1;
    __shared__ __align__(16) uint32_t sx_hi[16 * kSxRouteStride];
    __shared__ __align__(16) uint32_t sx_lo[16 * kSxRouteStride];
    __shared__ __align__(16) float sxs[16 * kXsStride];
    __shared__ __align__(16) uint32_t sw[kPfWarps * kSwBufs * 16 * kSW];
    __shared__ uint32_t sl[TR::kLutN];
    __shared__ int s_in[kRtilePf], s_dst[kRtilePf];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint64_t evf_pol = make_evf_policy();
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = min(kRtilePf, ge - gb);
    const int slot = group_slot[g];
    for (int v = tid; v < TR::kLutN; v += 256)
        sl[v] = uint32_t(__half_as_ushort(__float2half_rn(TR::lut_val(v))));
    if (tid < kRtilePf) {
        if (tid < nr) {
            const int rk = group_routes[gb + tid];
            s_in[tid] = route_token[rk];
            s_dst[tid] = route_orig[rk];
        } else {
            s_in[tid] = 0;
            s_dst[tid] = 0;
        }
    }
    __syncthreads();
    const uint8_t* gbase = W.gate + size_t(slot) * W.gate_stride;
    const uint8_t* ubase = W.up + size_t(slot) * W.up_stride;
    const int o0 = (int(blockIdx.x) * kPfWarps + warp) * kPfRowsPerWarp;
    const int q = lane & 3, rowg = lane >> 2;
    const int n_tiles = (nr + 7) >> 3;
    constexpr int kRowBytes = TR::kRowBytes2048;
    float accg[4][4] = {}, accu[4][4] = {};

    if constexpr (kDual) {
        uint32_t* gwt = sw + (warp * 2 + 0) * (16 * kSW);
        uint32_t* uwt = sw + (warp * 2 + 1) * (16 * kSW);
        const uint32_t* gwa = gwt + rowg * kSW;
        const uint32_t* gwb = gwt + (rowg + 8) * kSW;
        const uint32_t* uwa = uwt + rowg * kSW;
        const uint32_t* uwb = uwt + (rowg + 8) * kSW;
        for (int kb = 0; kb < 8; ++kb) {
            pf_stage_warp<QT, 8, REP>(gbase, kRowBytes, o0, kb, gwt, lane, evf_pol);
            pf_stage_warp<QT, 8, REP>(ubase, kRowBytes, o0, kb, uwt, lane, evf_pol);
            __syncwarp();
            for (int nt_base = 0; nt_base < n_tiles; nt_base += 2) {
                const int r0 = nt_base * 8;
                const int nrc = min(16, nr - r0);
                const int n_nt = min(2, n_tiles - nt_base);
                pf_stage_x_tile<QT, 2048>(x_dev, nrc, s_in + r0, kb, tid, sx_hi, sx_lo,
                                          sxs);
                __syncthreads();
                pf_tile_chunk_dispatch<QT>(gwa, gwb, sl, sx_hi, sx_lo, sxs, nt_base, n_nt,
                                               nrc, q, rowg, accg);
                pf_tile_chunk_dispatch<QT>(uwa, uwb, sl, sx_hi, sx_lo, sxs, nt_base, n_nt,
                                               nrc, q, rowg, accu);
                __syncthreads();
            }
        }
    } else {
        uint32_t* wt = sw + warp * (16 * kSW);
        const uint32_t* rwa = wt + rowg * kSW;
        const uint32_t* rwb = wt + (rowg + 8) * kSW;
        for (int kb = 0; kb < 8; ++kb) {
            for (int nt_base = 0; nt_base < n_tiles; nt_base += 2) {
                const int r0 = nt_base * 8;
                const int nrc = min(16, nr - r0);
                const int n_nt = min(2, n_tiles - nt_base);
                pf_stage_x_tile<QT, 2048>(x_dev, nrc, s_in + r0, kb, tid, sx_hi, sx_lo,
                                          sxs);
                __syncthreads();
                pf_stage_warp<QT, 8, REP>(gbase, kRowBytes, o0, kb, wt, lane, evf_pol);
                __syncwarp();
                pf_tile_chunk_dispatch<QT>(rwa, rwb, sl, sx_hi, sx_lo, sxs, nt_base, n_nt,
                                               nrc, q, rowg, accg);
                __syncwarp();
                pf_stage_warp<QT, 8, REP>(ubase, kRowBytes, o0, kb, wt, lane, evf_pol);
                __syncwarp();
                pf_tile_chunk_dispatch<QT>(rwa, rwb, sl, sx_hi, sx_lo, sxs, nt_base, n_nt,
                                               nrc, q, rowg, accu);
                __syncthreads();
            }
        }
    }
    float* ebuf = reinterpret_cast<float*>(sx_hi) + warp * (8 * 20);
    pf_gu_epilogue(accg, accu, s_dst, ebuf, y_inter, o0, nr, n_tiles, lane, q, rowg);
}

template <int GQT, int UQT, bool REP>
__global__ void __launch_bounds__(256, 1) moe_gguf_pf_gu_mixed_kernel(
    GgufMoeSnapshot W, const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_token, const int32_t* __restrict__ route_orig) {
    using TG = QTraits<GQT>;
    using TU = QTraits<UQT>;
    const uint64_t evf_pol = make_evf_policy();
    constexpr int kSWm =
        (TG::kStageWords > TU::kStageWords) ? TG::kStageWords : TU::kStageWords;
    __shared__ __align__(16) uint32_t sx_hi[16 * kSxRouteStride];
    __shared__ __align__(16) uint32_t sx_lo[16 * kSxRouteStride];
    __shared__ __align__(16) float sxs[16 * kXsStride];
    __shared__ __align__(16) uint32_t sw[kPfWarps * 16 * kSWm];
    __shared__ uint32_t slg[TG::kLutN];
    __shared__ uint32_t slu[TU::kLutN];
    __shared__ int s_in[kRtilePf], s_dst[kRtilePf];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = min(kRtilePf, ge - gb);
    const int slot = group_slot[g];
    for (int v = tid; v < TG::kLutN; v += 256)
        slg[v] = uint32_t(__half_as_ushort(__float2half_rn(TG::lut_val(v))));
    for (int v = tid; v < TU::kLutN; v += 256)
        slu[v] = uint32_t(__half_as_ushort(__float2half_rn(TU::lut_val(v))));
    if (tid < kRtilePf) {
        if (tid < nr) {
            const int rk = group_routes[gb + tid];
            s_in[tid] = route_token[rk];
            s_dst[tid] = route_orig[rk];
        } else {
            s_in[tid] = 0;
            s_dst[tid] = 0;
        }
    }
    __syncthreads();
    const uint8_t* gbase = W.gate + size_t(slot) * W.gate_stride;
    const uint8_t* ubase = W.up + size_t(slot) * W.up_stride;
    const int o0 = (int(blockIdx.x) * kPfWarps + warp) * kPfRowsPerWarp;
    const int q = lane & 3, rowg = lane >> 2;
    const int n_tiles = (nr + 7) >> 3;
    float accg[4][4] = {}, accu[4][4] = {};
    uint32_t* swarp = sw + warp * (16 * kSWm);
    pf_run_proj<GQT, 2048, 8, REP>(x_dev, nr, gbase, o0, s_in, swarp, sx_hi, sx_lo, sxs,
                                   slg, tid, lane, accg, evf_pol);
    pf_run_proj<UQT, 2048, 8, REP>(x_dev, nr, ubase, o0, s_in, swarp, sx_hi, sx_lo, sxs,
                                   slu, tid, lane, accu, evf_pol);
    float* ebuf = reinterpret_cast<float*>(sx_hi) + warp * (8 * 20);
    pf_gu_epilogue(accg, accu, s_dst, ebuf, y_inter, o0, nr, n_tiles, lane, q, rowg);
}

template <int QDT, bool LARGE, bool REP>
__global__ void __launch_bounds__(256, 2) moe_gguf_pf_down_kernel(
    GgufMoeSnapshot W, const float* __restrict__ y_in, float* __restrict__ partial,
    const int32_t* __restrict__ g_slot, const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_orig, const float* __restrict__ route_weight,
    const float* __restrict__ orig_weight, int col_base) {
    using TR = QTraits<QDT>;
    constexpr int kSW = TR::kStageWords;
    constexpr int kOutStride = LARGE ? kMoeLargeColBlock : 2048;
    __shared__ __align__(16) uint32_t sx_hi[16 * kSxRouteStride];
    __shared__ __align__(16) uint32_t sx_lo[16 * kSxRouteStride];
    __shared__ __align__(16) float sxs[16 * kXsStride];
    __shared__ __align__(16) uint32_t sw[kPfWarps * 16 * kSW];
    __shared__ uint32_t sl[TR::kLutN];
    __shared__ int s_in[kRtilePf], s_dst[kRtilePf];
    __shared__ float s_wgt[kRtilePf];

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint64_t evf_pol = make_evf_policy();
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = g_off[g], ge = g_off[g + 1];
    const int nr = min(kRtilePf, ge - gb);
    const int slot = g_slot[g];
    for (int v = tid; v < TR::kLutN; v += 256)
        sl[v] = uint32_t(__half_as_ushort(__float2half_rn(TR::lut_val(v))));
    if (tid < kRtilePf) {
        if (tid < nr) {
            const int id = g_routes[gb + tid];
            if constexpr (LARGE) {
                s_in[tid] = id;
                s_dst[tid] = id;
                s_wgt[tid] = orig_weight ? orig_weight[id] : 1.0f;
            } else {
                const int orig = route_orig[id];
                s_in[tid] = orig;
                s_dst[tid] = id;
                s_wgt[tid] = route_weight[id];
            }
        } else {
            s_in[tid] = 0;
            s_dst[tid] = 0;
            s_wgt[tid] = 0.0f;
        }
    }
    __syncthreads();
    const uint8_t* wbase = W.down + size_t(slot) * W.down_stride;
    const int o0 = int(blockIdx.x) * (kPfWarps * kPfRowsPerWarp) + warp * kPfRowsPerWarp;
    const int q = lane & 3, rowg = lane >> 2;
    const int n_tiles = (nr + 7) >> 3;
    float acc[4][4] = {};
    uint32_t* swarp = sw + warp * (16 * kSW);
    pf_run_proj<QDT, 512, 2, REP>(y_in, nr, wbase, col_base + o0, s_in, swarp, sx_hi,
                                  sx_lo, sxs, sl, tid, lane, acc, evf_pol);
    float* ebuf = reinterpret_cast<float*>(sx_hi) + warp * (8 * 20);
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt < n_tiles) {
            const int c0 = 2 * q, c1 = c0 + 1;
            const int col0 = nt * 8 + c0, col1 = col0 + 1;
            const float w0 = (col0 < nr) ? s_wgt[col0] : 0.0f;
            const float w1 = (col1 < nr) ? s_wgt[col1] : 0.0f;
            ebuf[c0 * 20 + rowg] = acc[nt][0] * w0;
            ebuf[c1 * 20 + rowg] = acc[nt][1] * w1;
            ebuf[c0 * 20 + rowg + 8] = acc[nt][2] * w0;
            ebuf[c1 * 20 + rowg + 8] = acc[nt][3] * w1;
            __syncwarp();
            const int rloc = lane & 15, rhalf = lane >> 4;
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int cc = it * 2 + rhalf;
                const int col = nt * 8 + cc;
                if (col < nr) {
                    partial[size_t(s_dst[col]) * kOutStride + o0 + rloc] =
                        ebuf[cc * 20 + rloc];
                }
            }
            __syncwarp();
        }
    }
}


// ---------------------------------------------------------------------------
// Phase 8D (O5): large-chunk GGUF prefill kernels (M=1024/2048).
//   * F5 magic-bias dequant (no shared LUT) + non-volatile mma scheduling.
//   * 256 threads, 8 warps, single weight staging buffer per warp (SEQ):
//     fits 2 CTAs/SM for Q2_0/Q2_K/Q3_K with 32-route groups (NNT=4).
//   * Gate/up fused: x tile (hi/lo f16 split) staged once per 256-kb for all
//     32 routes and shared across both matrices.
//   * Down: each warp covers two 16-row tiles (256 rows/CTA, grid.x=2 for the
//     512-wide column block) to halve the y-tile read redundancy.
// ---------------------------------------------------------------------------
// Predecode the per-16-element scales of the warp's staged 16-row weight
// tile into a small per-warp shared int8 table [16 rows][16 k-tiles].  One
// decode per kb replaces the per-tt bit extraction for all 4 route tiles.
template <int QT>
constexpr bool pf5_fast_path() {
    return QT == GQ_Q2_0 || QT == GQ_Q2_K || QT == GQ_Q3_K;
}
// Async weight prefetch is enabled for the two dominant gu/down quant types;
// Q2_0 keeps the register-lean legacy staging to avoid spills in down5.
template <int QT>
constexpr bool pf5_async_stage() {
    return QT == GQ_Q2_K || QT == GQ_Q3_K;
}
// Interleaved 16B-quad x tile layout (Q2_K / Q3_K); Q2_0 keeps the swizzled
// dual-array layout (its 4-tile loop stays spill-free there).
template <int QT>
constexpr bool pf5_ilv() {
    return QT == GQ_Q2_K || QT == GQ_Q3_K;
}
template <int QT>
constexpr int pf5_sx_stride() {
    return pf5_fast_path<QT>() ? kPf5SxStride : kSxRouteStride;
}
template <int QT>
constexpr bool pf5_use_scale_tab() {
    return QT == GQ_Q2_K || QT == GQ_Q3_K;
}
template <int QT>
constexpr int pf5_scale_tab_bytes() {
    return pf5_use_scale_tab<QT>() ? (kPfWarps * 256) : 0;
}

template <int QT>
__device__ __forceinline__ void pf5_prep_scale_tab(const uint32_t* __restrict__ swarp,
                                                   int lane, int8_t* __restrict__ ssc) {
    using TR = QTraits<QT>;
    if constexpr (!pf5_use_scale_tab<QT>()) {
        (void)swarp;
        (void)lane;
        (void)ssc;
    } else {
        constexpr int kSW = TR::kStageWords;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = lane + 32 * it;  // 0..255
            const int row = idx >> 4, t = idx & 15;
            const uint32_t* rw = swarp + row * kSW;
            typename TR::Ctx c;
            TR::load_ctx(rw, 0, c);
            int sc;
            TR::tile_sc(c, rw, t, sc);
            ssc[idx] = int8_t(sc);
        }
    }
}

template <int QT, int NNT>
__device__ __forceinline__ void pf5_tile_tt(
    const uint32_t* __restrict__ rwa, const uint32_t* __restrict__ rwb,
    const uint32_t* __restrict__ sx_hi, const uint32_t* __restrict__ sx_lo,
    const int8_t* __restrict__ ssc, int nrc, int q, int rowg, int t,
    const typename QTraits<QT>::Ctx& ca, const typename QTraits<QT>::Ctx& cb,
    float (&cblk)[NNT][4]) {
    using TR = QTraits<QT>;
    uint32_t a00, a02, a01, a03;
    if constexpr (QT == GQ_Q3_K) {
        // Load the high-bit plane word for this 128-K half in-loop so the 5x
        // double-buffered kernels stay within 128 regs at 512 threads (same
        // value as ctx hm0/hm1 selection h = t>>3).
        const int h = t >> 3;
        typename TR::Ctx c0{}, c1{};
        c0.hm0 = c0.hm1 = rwa[4 * h + q];
        c1.hm0 = c1.hm1 = rwb[4 * h + q];
        TR::tile_a_f5(c0, rwa, t, q, a00, a02);
        TR::tile_a_f5(c1, rwb, t, q, a01, a03);
    } else {
        TR::tile_a_f5(ca, rwa, t, q, a00, a02);
        TR::tile_a_f5(cb, rwb, t, q, a01, a03);
    }
    if constexpr (QT != GQ_Q2_0) {
        uint32_t e0, e8;
        if constexpr (pf5_use_scale_tab<QT>()) {
            // Table holds int8 sc; reconstruct exact half2(sc) (the same bits
            // f5_sc_half2 produced, since |sc| is an exact small int).
            const __half2 h0 = __float2half2_rn(float(int(ssc[rowg * 16 + t])));
            const __half2 h8 =
                __float2half2_rn(float(int(ssc[(rowg + 8) * 16 + t])));
            e0 = *reinterpret_cast<const uint32_t*>(&h0);
            e8 = *reinterpret_cast<const uint32_t*>(&h8);
        } else {
            int sc0, sc8;
            TR::tile_sc(ca, rwa, t, sc0);
            TR::tile_sc(cb, rwb, t, sc8);
            e0 = f5_sc_half2(sc0, TR::kF5ScBias, TR::kF5ScSub);
            e8 = f5_sc_half2(sc8, TR::kF5ScBias, TR::kF5ScSub);
        }
        const __half2 hs0 = *reinterpret_cast<const __half2*>(&e0);
        const __half2 hs8 = *reinterpret_cast<const __half2*>(&e8);
        a00 = hmul2_u32(a00, hs0);
        a02 = hmul2_u32(a02, hs0);
        a01 = hmul2_u32(a01, hs8);
        a03 = hmul2_u32(a03, hs8);
    }
    // Q2_0 has unit scale (sc == 1): the half2 multiply would be an exact
    // identity on the small-integer dequant values, so skip it.
    const uint32_t a[4] = {a00, a01, a02, a03};
    const float z4[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t* sxp = sx_hi;
    if constexpr (pf5_ilv<QT>()) {
        const int qbase = ((t * 4 + q) ^ ((rowg & 1) << 2)) * 4;
        sxp = sx_hi + rowg * 256 + qbase;
    }
    #pragma unroll
    for (int ln = 0; ln < NNT; ++ln) {
        const int rt = ln * 8 + rowg;
        uint32_t b0h, b1h, b0l, b1l;
        if constexpr (pf5_ilv<QT>()) {
            // Absent routes are zero-padded; one 128-bit interleaved load
            // fetches {b0h, b1h, b0l, b1l} (16B-aligned quad).
            const uint4 bb = *reinterpret_cast<const uint4*>(sxp + ln * 2048);
            b0h = bb.x;
            b1h = bb.y;
            b0l = bb.z;
            b1l = bb.w;
        } else if constexpr (pf5_fast_path<QT>()) {
            // Q2_0: swizzled dual-array layout, absent routes zeroed.
            const int idx =
                rt * kPf5SxStride + ((t * 8 + q) ^ ((rowg & 7) << 2));
            b0h = sx_hi[idx];
            b1h = sx_hi[idx ^ 4];
            b0l = sx_lo[idx];
            b1l = sx_lo[idx ^ 4];
        } else {
            b0h = b1h = b0l = b1l = 0u;
            if (rt < nrc) {
                const int idx = rt * pf5_sx_stride<QT>() + t * 8 + q;
                b0h = sx_hi[idx];
                b1h = sx_hi[idx + 4];
                b0l = sx_lo[idx];
                b1l = sx_lo[idx + 4];
            }
        }
        float tmp[4];
        mma_f16(tmp, a, b0h, b1h, z4);
        mma_f16(tmp, a, b0l, b1l, tmp);
        cblk[ln][0] += tmp[0];
        cblk[ln][1] += tmp[1];
        cblk[ln][2] += tmp[2];
        cblk[ln][3] += tmp[3];
    }
}

template <int QT, int NNT>
__device__ __forceinline__ void pf5_tile_chunk_impl(
    const uint32_t* __restrict__ rwa, const uint32_t* __restrict__ rwb,
    const uint32_t* __restrict__ sx_hi, const uint32_t* __restrict__ sx_lo,
    const float* __restrict__ sxs, const int8_t* __restrict__ ssc, int nrc, int q, int rowg,
    float (&acc)[4][4]) {
    using TR = QTraits<QT>;
    typename TR::Ctx ca{}, cb{};
    if constexpr (!pf5_fast_path<QT>()) {
        TR::load_ctx(rwa, q, ca);
        TR::load_ctx(rwb, q, cb);
    }
    constexpr int kTPS = TR::kTilesPerSB;
    constexpr int kBlocks = 16 / kTPS;
    for (int blk = 0; blk < kBlocks; ++blk) {
        const int t0 = blk * kTPS;
        float cblk[NNT][4] = {};
        if constexpr (QT == GQ_Q2_0) {
            // Fully unroll the 4-tile Q2_0 blocks so tile_a_f5 sees constant
            // (qb, c) fields (compile-time shared byte offsets).
            #pragma unroll
            for (int tt = 0; tt < kTPS; ++tt)
                pf5_tile_tt<QT, NNT>(rwa, rwb, sx_hi, sx_lo, ssc, nrc, q, rowg,
                                     t0 + tt, ca, cb, cblk);
        } else {
            for (int tt = 0; tt < kTPS; ++tt)
                pf5_tile_tt<QT, NNT>(rwa, rwb, sx_hi, sx_lo, ssc, nrc, q, rowg,
                                     t0 + tt, ca, cb, cblk);
        }
        float d0, dm0, d8, dm8;
        if constexpr (pf5_fast_path<QT>()) {
            if constexpr (QT == GQ_Q3_K) {
                d0 = half_bits_to_float(rwa[27] & 0xFFFFu);
                d8 = half_bits_to_float(rwb[27] & 0xFFFFu);
                dm0 = dm8 = 0.0f;
            } else if constexpr (QT == GQ_Q2_K) {
                const uint32_t dd0 = rwa[20], dd8 = rwb[20];
                d0 = half_bits_to_float(dd0 & 0xFFFFu);
                dm0 = half_bits_to_float(dd0 >> 16);
                d8 = half_bits_to_float(dd8 & 0xFFFFu);
                dm8 = half_bits_to_float(dd8 >> 16);
            } else {  // Q2_0
                const int b2 = blk >> 1;
                const uint32_t w0 = rwa[16 + b2], w8 = rwb[16 + b2];
                d0 = half_bits_to_float((blk & 1) ? (w0 >> 16) : (w0 & 0xFFFFu));
                d8 = half_bits_to_float((blk & 1) ? (w8 >> 16) : (w8 & 0xFFFFu));
                dm0 = dm8 = 0.0f;
            }
        } else {
            TR::block_scale(ca, rwa, blk, d0, dm0);
            TR::block_scale(cb, rwb, blk, d8, dm8);
        }
        #pragma unroll
        for (int ln = 0; ln < NNT; ++ln) {
            acc[ln][0] = fmaf(d0, cblk[ln][0], acc[ln][0]);
            acc[ln][1] = fmaf(d0, cblk[ln][1], acc[ln][1]);
            acc[ln][2] = fmaf(d8, cblk[ln][2], acc[ln][2]);
            acc[ln][3] = fmaf(d8, cblk[ln][3], acc[ln][3]);
        }
        if constexpr (TR::kHasBeta) {
            float bblk[NNT][4] = {};
            for (int tt = 0; tt < kTPS; ++tt) {
                const int t = t0 + tt;
                const float m0f = TR::tile_m(ca, rwa, t);
                const float m8f = TR::tile_m(cb, rwb, t);
                #pragma unroll
                for (int ln = 0; ln < NNT; ++ln) {
                    const int col0 = ln * 8 + 2 * q;
                    const int col1 = col0 + 1;
                    const float x0 = sxs[col0 * kXsStride + t];
                    const float x1 = sxs[col1 * kXsStride + t];
                    bblk[ln][0] = fmaf(m0f, x0, bblk[ln][0]);
                    bblk[ln][1] = fmaf(m0f, x1, bblk[ln][1]);
                    bblk[ln][2] = fmaf(m8f, x0, bblk[ln][2]);
                    bblk[ln][3] = fmaf(m8f, x1, bblk[ln][3]);
                }
            }
            #pragma unroll
            for (int ln = 0; ln < NNT; ++ln) {
                acc[ln][0] = fmaf(-dm0, bblk[ln][0], acc[ln][0]);
                acc[ln][1] = fmaf(-dm0, bblk[ln][1], acc[ln][1]);
                acc[ln][2] = fmaf(-dm8, bblk[ln][2], acc[ln][2]);
                acc[ln][3] = fmaf(-dm8, bblk[ln][3], acc[ln][3]);
            }
        }
    }
}

template <int QT>
__device__ __forceinline__ void pf5_tile_chunk_dispatch(
    const uint32_t* __restrict__ rwa, const uint32_t* __restrict__ rwb,
    const uint32_t* __restrict__ sx_hi, const uint32_t* __restrict__ sx_lo,
    const float* __restrict__ sxs, const int8_t* __restrict__ ssc, int nrc, int q, int rowg,
    int n_tiles, float (&acc)[4][4]) {
    // Match the exact number of 8-route n-tiles of partially filled groups
    // (E[groups] ~2.45/expert: ~1/3 are tail groups of 1..3 tiles) so the
    // unused n-tile MMA/dequant work is skipped.
    if (n_tiles <= 1)
        pf5_tile_chunk_impl<QT, 1>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nrc, q, rowg, acc);
    else if (n_tiles == 2)
        pf5_tile_chunk_impl<QT, 2>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nrc, q, rowg, acc);
    else if (n_tiles == 3)
        pf5_tile_chunk_impl<QT, 3>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nrc, q, rowg, acc);
    else
        pf5_tile_chunk_impl<QT, 4>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nrc, q, rowg, acc);
}

template <int QT>
constexpr int pf5_smem_bytes() {
    constexpr int kSxsWords = QTraits<QT>::kHasBeta ? kPf5Nrc * kXsStride : 0;
    constexpr int kSscWords = pf5_scale_tab_bytes<QT>() / 4;
    return (2 * kPf5Nrc * pf5_sx_stride<QT>() + kSxsWords +
            kPfWarps * 16 * QTraits<QT>::kStageWords + 2 * kPf5Nrc + kSscWords) *
           4;
}

// Fast-path (Q2_0/Q2_K/Q3_K repacked) async weight staging via cp.async:
// issue the bulk transfers before the x-tile staging so their global latency
// overlaps the x-tile load; only the Q3_K 2-byte d plane returns via register.
__device__ __forceinline__ void pf5_cpa16(void* dst, const void* src, uint64_t pol) {
    const uint32_t d = uint32_t(__cvta_generic_to_shared(dst));
    (void)pol;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(d), "l"(src));
}
__device__ __forceinline__ void pf5_cpa4(void* dst, const void* src, uint64_t pol) {
    const uint32_t d = uint32_t(__cvta_generic_to_shared(dst));
    (void)pol;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(d), "l"(src));
}
template <int QT, int K>
__device__ __forceinline__ uint32_t pf5_stage_async_begin(
    const uint8_t* __restrict__ mat_base, int o0, int kb,
    uint32_t* __restrict__ wbuf, int lane, uint64_t evf_pol) {
    using TR = QTraits<QT>;
    using LT = L32T<QT, K>;
    constexpr int SW = TR::kStageWords;
    const int tile = o0 >> 5;
    const int r0 = o0 & 31;
    const uint8_t* base = mat_base + size_t(tile) * LT::tile_bytes;
    const uint8_t* qsP = base + LT::qs_off + size_t(kb) * LT::qs_kb;
    const uint8_t* hmP = base + LT::hm_off + size_t(kb) * LT::hm_kb;
    const uint8_t* scP = base + LT::sc_off + size_t(kb) * LT::sc_kb;
    const uint8_t* ddP = base + LT::dd_off + size_t(kb) * LT::dd_kb;
    const uint8_t* dP = base + LT::d_off + size_t(kb) * LT::d_kb;
    uint32_t dval = 0u;
    constexpr int dst_base =
        (QT == GQ_Q3_K) ? 8 : ((QT == GQ_Q2_K) ? 4 : 0);
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int j = lane + 32 * it;
        const int row = j >> 2, c = j & 3;
        pf5_cpa16(&wbuf[row * SW + dst_base + 4 * c],
                  qsP + r0 * 64 + j * 16, evf_pol);
    }
    if constexpr (QT == GQ_Q3_K) {
        const int row = lane >> 1, c = lane & 1;
        pf5_cpa16(&wbuf[row * SW + 0 + 4 * c], hmP + r0 * 32 + lane * 16, evf_pol);
        {
            const int row1 = lane / 3, w1 = lane - row1 * 3;
            pf5_cpa4(&wbuf[row1 * SW + 24 + w1], scP + r0 * 12 + lane * 4, evf_pol);
            if (lane < 16) {
                const int j = 32 + lane;
                const int row2 = j / 3, w2 = j - row2 * 3;
                pf5_cpa4(&wbuf[row2 * SW + 24 + w2], scP + r0 * 12 + j * 4, evf_pol);
            }
        }
        if (lane < 16) dval = ld_evf_u16(dP + r0 * 2 + lane * 2, evf_pol);
    } else if constexpr (QT == GQ_Q2_K) {
        if (lane < 16) {
            pf5_cpa16(&wbuf[lane * SW + 0], scP + r0 * 16 + lane * 16, evf_pol);
            pf5_cpa4(&wbuf[lane * SW + 20], ddP + r0 * 4 + lane * 4, evf_pol);
        }
    } else {
        const int row = lane >> 1, w = lane & 1;
        pf5_cpa4(&wbuf[row * SW + 16 + w], dP + r0 * 8 + lane * 4, evf_pol);
    }
    asm volatile("cp.async.commit_group;");
    return dval;
}
template <int QT>
__device__ __forceinline__ void pf5_stage_async_end(uint32_t dval,
                                                    uint32_t* __restrict__ wbuf,
                                                    int lane) {
    asm volatile("cp.async.wait_group 0;");
    if constexpr (QT == GQ_Q3_K) {
        if (lane < 16) wbuf[lane * QTraits<QT>::kStageWords + 27] = dval;
    } else {
        (void)dval;
        (void)wbuf;
        (void)lane;
    }
    __syncwarp();
}

template <int QT>
__global__ void __launch_bounds__(256, 2) moe_gguf_pf_gu_fused5_kernel(
    GgufMoeSnapshot W, const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_token, const int32_t* __restrict__ route_orig) {
    using TR = QTraits<QT>;
    constexpr int kSW = TR::kStageWords;
    constexpr int kSxsWords = TR::kHasBeta ? kPf5Nrc * kXsStride : 0;
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* sx_hi = smem;
    uint32_t* sx_lo = smem + kPf5Nrc * pf5_sx_stride<QT>();
    float* sxs = reinterpret_cast<float*>(smem + 2 * kPf5Nrc * pf5_sx_stride<QT>());
    uint32_t* sw = smem + 2 * kPf5Nrc * pf5_sx_stride<QT>() + kSxsWords;
    int* s_in = reinterpret_cast<int*>(sw + kPfWarps * 16 * kSW);
    int* s_dst = s_in + kPf5Nrc;
    int8_t* ssc_all = reinterpret_cast<int8_t*>(s_dst + kPf5Nrc);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint64_t evf_pol = make_evf_policy();
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = min(kPf5Nrc, ge - gb);
    const int slot = group_slot[g];
    (void)route_token; (void)route_orig;
    if (tid < kPf5Nrc) {
        if (tid < nr) {
            // Phase 8D one-shot schedule: group_routes holds original route
            // ids (token = orig >> 3), matching the global down schedule.
            const int orig = group_routes[gb + tid];
            s_in[tid] = orig >> 3;
            s_dst[tid] = orig;
        } else {
            s_in[tid] = 0;
            s_dst[tid] = 0;
        }
    }
    // Zero-pad absent routes once so the inner route loop is branch-free.
    if constexpr (pf5_fast_path<QT>()) {
        if (nr < kPf5Nrc) {
            if constexpr (pf5_ilv<QT>()) {
                for (int w = nr * 256 + tid; w < kPf5Nrc * 256; w += 256) sx_hi[w] = 0u;
            } else {
                for (int w = nr * kPf5SxStride + tid; w < kPf5Nrc * kPf5SxStride;
                     w += 256) {
                    sx_hi[w] = 0u;
                    sx_lo[w] = 0u;
                }
            }
            if constexpr (TR::kHasBeta) {
                for (int w = nr * kXsStride + tid; w < kPf5Nrc * kXsStride; w += 256)
                    sxs[w] = 0.0f;
            }
        }
    }
    __syncthreads();
    const uint8_t* gbase = W.gate + size_t(slot) * W.gate_stride;
    const uint8_t* ubase = W.up + size_t(slot) * W.up_stride;
    const int o0 = (int(blockIdx.x) * kPfWarps + warp) * kPfRowsPerWarp;
    const int q = lane & 3, rowg = lane >> 2;
    const int n_tiles = (nr + 7) >> 3;
    float accg[4][4] = {}, accu[4][4] = {};
    uint32_t* wt = sw + warp * (16 * kSW);
    const uint32_t* rwa = wt + rowg * kSW;
    const uint32_t* rwb = wt + (rowg + 8) * kSW;
    int8_t* ssc = ssc_all + warp * 256;
    constexpr int kRowBytes = TR::kRowBytes2048;
    for (int kb = 0; kb < 8; ++kb) {
        uint32_t gdval = 0u;
        if constexpr (pf5_async_stage<QT>())
            gdval = pf5_stage_async_begin<QT, 8>(gbase, o0, kb, wt, lane, evf_pol);
        pf_stage_x_tile<QT, 2048, pf5_ilv<QT>() ? 1 : (pf5_fast_path<QT>() ? 2 : 0)>(
            x_dev, nr, s_in, kb, tid, sx_hi, sx_lo, sxs);
        __syncthreads();
        if constexpr (pf5_async_stage<QT>()) {
            pf5_stage_async_end<QT>(gdval, wt, lane);
        } else {
            pf_stage_warp<QT, 8, true>(gbase, kRowBytes, o0, kb, wt, lane, evf_pol);
            __syncwarp();
        }
        pf5_prep_scale_tab<QT>(wt, lane, ssc);
        __syncwarp();
        pf5_tile_chunk_dispatch<QT>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nr, q, rowg, n_tiles,
                                    accg);
        __syncwarp();
        if constexpr (pf5_async_stage<QT>()) {
            const uint32_t udval =
                pf5_stage_async_begin<QT, 8>(ubase, o0, kb, wt, lane, evf_pol);
            pf5_stage_async_end<QT>(udval, wt, lane);
        } else {
            pf_stage_warp<QT, 8, true>(ubase, kRowBytes, o0, kb, wt, lane, evf_pol);
            __syncwarp();
        }
        pf5_prep_scale_tab<QT>(wt, lane, ssc);
        __syncwarp();
        pf5_tile_chunk_dispatch<QT>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nr, q, rowg, n_tiles,
                                    accu);
        __syncthreads();
    }
    float* ebuf = reinterpret_cast<float*>(sx_hi) + warp * (8 * 20);
    pf_gu_epilogue(accg, accu, s_dst, ebuf, y_inter, o0, nr, n_tiles, lane, q, rowg);
}


template <int QT>
__global__ void __launch_bounds__(256, 2) moe_gguf_pf_down5_kernel(
    GgufMoeSnapshot W, const float* __restrict__ y_in, float* __restrict__ partial,
    const int32_t* __restrict__ g_slot, const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_routes, const int32_t* __restrict__ n_groups_dev,
    const float* __restrict__ orig_weight, int col_base) {
    using TR = QTraits<QT>;
    constexpr int kSW = TR::kStageWords;
    constexpr int kOutStride = kMoeLargeColBlock;
    constexpr int kSxsWords = TR::kHasBeta ? kPf5Nrc * kXsStride : 0;
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* sx_hi = smem;
    uint32_t* sx_lo = smem + kPf5Nrc * pf5_sx_stride<QT>();
    float* sxs = reinterpret_cast<float*>(smem + 2 * kPf5Nrc * pf5_sx_stride<QT>());
    uint32_t* sw = smem + 2 * kPf5Nrc * pf5_sx_stride<QT>() + kSxsWords;
    int* s_in = reinterpret_cast<int*>(sw + kPfWarps * 16 * kSW);
    int* s_dst = s_in + kPf5Nrc;
    int8_t* ssc_all = reinterpret_cast<int8_t*>(s_dst + kPf5Nrc);
    float* s_wgt = reinterpret_cast<float*>(ssc_all + pf5_scale_tab_bytes<QT>());

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint64_t evf_pol = make_evf_policy();
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = g_off[g], ge = g_off[g + 1];
    const int nr = min(kPf5Nrc, ge - gb);
    const int slot = g_slot[g];
    if (tid < kPf5Nrc) {
        if (tid < nr) {
            const int id = g_routes[gb + tid];
            s_in[tid] = id;
            s_dst[tid] = id;
            s_wgt[tid] = orig_weight ? orig_weight[id] : 1.0f;
        } else {
            s_in[tid] = 0;
            s_dst[tid] = 0;
            s_wgt[tid] = 0.0f;
        }
    }
    // Zero-pad absent routes once so the inner route loop is branch-free.
    if constexpr (pf5_fast_path<QT>()) {
        if (nr < kPf5Nrc) {
            if constexpr (pf5_ilv<QT>()) {
                for (int w = nr * 256 + tid; w < kPf5Nrc * 256; w += 256) sx_hi[w] = 0u;
            } else {
                for (int w = nr * kPf5SxStride + tid; w < kPf5Nrc * kPf5SxStride;
                     w += 256) {
                    sx_hi[w] = 0u;
                    sx_lo[w] = 0u;
                }
            }
            if constexpr (TR::kHasBeta) {
                for (int w = nr * kXsStride + tid; w < kPf5Nrc * kXsStride; w += 256)
                    sxs[w] = 0.0f;
            }
        }
    }
    __syncthreads();
    const uint8_t* wbase = W.down + size_t(slot) * W.down_stride;
    // CTA covers 256 of the 512 column-block output rows: warp w owns local
    // rows tile0 = blockIdx*256 + w*16 and tile1 = tile0 + 128.
    const int tile0 = int(blockIdx.x) * 256 + warp * kPfRowsPerWarp;
    const int tile1 = tile0 + 128;
    const int q = lane & 3, rowg = lane >> 2;
    const int n_tiles = (nr + 7) >> 3;
    float accA[4][4] = {}, accB[4][4] = {};
    uint32_t* wt = sw + warp * (16 * kSW);
    const uint32_t* rwa = wt + rowg * kSW;
    const uint32_t* rwb = wt + (rowg + 8) * kSW;
    int8_t* ssc = ssc_all + warp * 256;
    for (int kb = 0; kb < 2; ++kb) {
        uint32_t d0val = 0u;
        if constexpr (pf5_async_stage<QT>())
            d0val = pf5_stage_async_begin<QT, 2>(wbase, col_base + tile0, kb, wt, lane,
                                                 evf_pol);
        pf_stage_x_tile<QT, 512, pf5_ilv<QT>() ? 1 : (pf5_fast_path<QT>() ? 2 : 0)>(
            y_in, nr, s_in, kb, tid, sx_hi, sx_lo, sxs);
        __syncthreads();
        if constexpr (pf5_async_stage<QT>()) {
            pf5_stage_async_end<QT>(d0val, wt, lane);
        } else {
            pf_stage_warp<QT, 2, true>(wbase, 0, col_base + tile0, kb, wt, lane, evf_pol);
            __syncwarp();
        }
        pf5_prep_scale_tab<QT>(wt, lane, ssc);
        __syncwarp();
        pf5_tile_chunk_dispatch<QT>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nr, q, rowg, n_tiles,
                                    accA);
        __syncwarp();
        if constexpr (pf5_async_stage<QT>()) {
            const uint32_t d1val =
                pf5_stage_async_begin<QT, 2>(wbase, col_base + tile1, kb, wt, lane,
                                             evf_pol);
            pf5_stage_async_end<QT>(d1val, wt, lane);
        } else {
            pf_stage_warp<QT, 2, true>(wbase, 0, col_base + tile1, kb, wt, lane, evf_pol);
            __syncwarp();
        }
        pf5_prep_scale_tab<QT>(wt, lane, ssc);
        __syncwarp();
        pf5_tile_chunk_dispatch<QT>(rwa, rwb, sx_hi, sx_lo, sxs, ssc, nr, q, rowg, n_tiles,
                                    accB);
        __syncthreads();
    }
    float* ebuf = reinterpret_cast<float*>(sx_hi) + warp * (8 * 20);
    const int rloc = lane & 15, rhalf = lane >> 4;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt < n_tiles) {
            const int c0 = 2 * q, c1 = c0 + 1;
            const int col0 = nt * 8 + c0, col1 = col0 + 1;
            const float w0 = (col0 < nr) ? s_wgt[col0] : 0.0f;
            const float w1 = (col1 < nr) ? s_wgt[col1] : 0.0f;
            ebuf[c0 * 20 + rowg] = accA[nt][0] * w0;
            ebuf[c1 * 20 + rowg] = accA[nt][1] * w1;
            ebuf[c0 * 20 + rowg + 8] = accA[nt][2] * w0;
            ebuf[c1 * 20 + rowg + 8] = accA[nt][3] * w1;
            __syncwarp();
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int cc = it * 2 + rhalf;
                const int col = nt * 8 + cc;
                if (col < nr)
                    partial[size_t(s_dst[col]) * kOutStride + tile0 + rloc] =
                        ebuf[cc * 20 + rloc];
            }
            __syncwarp();
            ebuf[c0 * 20 + rowg] = accB[nt][0] * w0;
            ebuf[c1 * 20 + rowg] = accB[nt][1] * w1;
            ebuf[c0 * 20 + rowg + 8] = accB[nt][2] * w0;
            ebuf[c1 * 20 + rowg + 8] = accB[nt][3] * w1;
            __syncwarp();
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int cc = it * 2 + rhalf;
                const int col = nt * 8 + cc;
                if (col < nr)
                    partial[size_t(s_dst[col]) * kOutStride + tile1 + rloc] =
                        ebuf[cc * 20 + rloc];
            }
            __syncwarp();
        }
    }
}

// ---------------------------------------------------------------------------
// Phase W3A: exact INT8 mma.m16n8k32.s8 prefill path for L32-repacked experts.
// Opt-in via Q4_MOE_I8=1 (see moe_i8_path_enabled): verified exact but
// measured slower than the FP16 hi/lo path on sm_86 (equal MMA issue rate;
// 4-digit expansion issues the same MMA count with extra int accumulation).
//
// One 32-thread warp computes 16 output rows x up to 32 routes (4 n-tiles)
// per 32-element K tile using mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.
// Input activation rows are quantized once per 256-element superblock into
// signed Q8 bytes stored in a bank-conflict-free padded shared layout
// ([route][68 words], 16B pad), with one float scale per route/superblock.
// Weight blocks are decoded from the same QTraits shared staging used by the
// FP16 path:
//   * Q3_K: per-16 scales are folded into signed int8 A bytes (minus a -1
//     offset to avoid the +128 overflow) through a scale LUT built once per
//     superblock and a 4-PRMT byte lookup; all 8 k32 tiles accumulate in split
//     int32 high/low digit accumulators with the exact digit-sum correction.
//   * Q2_K: per-16 (scale,min) pairs: sc*q folded via 4-lane SWAR byte
//     multiply; the min offset term is evaluated exactly from per-16-group
//     digit sums and the min nibbles at superblock flush.
//   * Q2_0: 4 x 64-element block scales; codes map to q-1 via fixed PRMT, and
//     int32 accumulation spans the two k32 tiles of each 64-element block.
//   * Q5_K: per-32 scales; q term uses the four-digit MMA set and the min
//     offset uses exact per-32 digit sums.
// All integer sums are exact; the only approximation versus the FP16 hi/lo
// path is the 32-bit four-digit activation expansion.
// ---------------------------------------------------------------------------
constexpr int kI8MaxRoutes = kPf5Nrc;  // 32 routes per group
constexpr int kI8SxStride = 64;  // uint32 words per route (swizzled, 16B conflict-free)
constexpr int kI8SxWords = kI8MaxRoutes * kI8SxStride;
constexpr int kI8SxLoOff = kI8SxWords;
constexpr int kI8Sx2Off = 2 * kI8SxWords;
constexpr int kI8SxSOff = 3 * kI8SxWords;
constexpr int kI8SxScaleOff = 4 * kI8SxWords;
constexpr int kI8SxSumOff = kI8SxScaleOff + 32;
constexpr float kI8DigScale = 1.0f / 2081157128.0f;  // max / (127 * 254^3)
// W5A: 3-digit base-254 with per-k32 activation scale (x = S*(254^2 h +
// 254 l + q)); S = max32 / (127 * 254^2) = max32 / 8,193,532. Combined with
// the exact Q3_K per-16 int8 weight LUT this cuts k32 MMA issue from 4 f16
// (hi/lo) to 3 s8 while keeping the RMS quant error <= FP16 hi/lo.
constexpr float kI8DigScale3 = 1.0f / 8193532.0f;  // max32 / (127 * 254^2)
template <int QT>
constexpr int i8_sum_stride() {
    return (QT == GQ_Q3_K) ? 32 : ((QT == GQ_Q2_K || QT == GQ_Q5_K) ? 512 : 0);
}
template <int QT>
constexpr int i8_sum_words() { return 2 * i8_sum_stride<QT>(); }
template <int QT>
constexpr int i8_sw_base() { return kI8SxSumOff + i8_sum_words<QT>(); }

__device__ __forceinline__ void i8_mma_s8_acc(int32_t c[4], const uint32_t a[4],
                                              uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void i8_mma_s8_out(int32_t d[4], const uint32_t a[4],
                                              uint32_t b0, uint32_t b1) {
    const int z = 0;
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
          "r"(z), "r"(z), "r"(z), "r"(z));
}
__device__ __forceinline__ void i8_mma_quad_acc2(int32_t P[4], int32_t Q[4],
                                                 const uint32_t a[4], uint32_t bh0,
                                                 uint32_t bh1, uint32_t bl0,
                                                 uint32_t bl1, uint32_t bq0,
                                                 uint32_t bq1, uint32_t bs0,
                                                 uint32_t bs1) {
    // Consume each digit MMA through one shared 4-register buffer (exact same
    // integer sums) instead of keeping four 4-register results live at once;
    // this trims 12 registers so the 32-route kernels fit 2 CTAs/SM at 128
    // registers with zero spills.
    int32_t t[4];
    i8_mma_s8_out(t, a, bh0, bh1);
    P[0] += 254 * t[0];
    P[1] += 254 * t[1];
    P[2] += 254 * t[2];
    P[3] += 254 * t[3];
    i8_mma_s8_out(t, a, bl0, bl1);
    P[0] += t[0];
    P[1] += t[1];
    P[2] += t[2];
    P[3] += t[3];
    i8_mma_s8_out(t, a, bq0, bq1);
    Q[0] += 254 * t[0];
    Q[1] += 254 * t[1];
    Q[2] += 254 * t[2];
    Q[3] += 254 * t[3];
    i8_mma_s8_out(t, a, bs0, bs1);
    Q[0] += t[0];
    Q[1] += t[1];
    Q[2] += t[2];
    Q[3] += t[3];
}

// W5A: accumulate (254*P + Q) * s into acc for the 3-digit base-254 per-k32
// representation (P = 254*H + L + Psum, Q = Q + Qsum; |P| < 2^28).
// Exact int32->float split at 2^12 keeps the multiply exact:
//   phi = P >> 12 (<= 15 bits), plo = P - phi*4096 (12 bits)
//   p_hi = phi * 254 * 4096 (exact float, <= 23 bits)
//   p_lo = plo * 254 + Q (|.| < 2^24 -> exact int32 and exact float)
__device__ __forceinline__ float i8_acc_scaled3(float acc, int32_t P, int32_t Q, float s) {
    const int32_t phi = P >> 12;
    const int32_t plo = P - phi * 4096;
    const float p_hi = (__int2float_rn(phi) * 254.0f) * 4096.0f;
    const float p_lo = __int2float_rn(plo * 254 + Q);
    float a = fmaf(p_hi, s, acc);
    a = fmaf(p_lo, s, a);
    return a;
}

// Accumulate (64516*P + Q) * s into a float accumulator with a two-float
// compensation path (P/Q are exact int32 sums, |P| < 2^31).
__device__ __forceinline__ float i8_acc_scaled(float acc, int32_t P, int32_t Q, float s) {
    const int32_t phi = P >> 8;
    const int32_t plo = P - phi * 256;
    const float p_hi = __int2float_rn(phi) * 256.0f;
    const float p_lo = __int2float_rn(plo);
    const float main_hi = 64516.0f * p_hi;
    float main_lo = fmaf(64516.0f, p_hi, -main_hi);
    main_lo = fmaf(64516.0f, p_lo, main_lo);
    main_lo += __int2float_rn(Q);
    const float c_hi = main_hi * s;
    float c_lo = fmaf(main_hi, s, -c_hi);
    c_lo = fmaf(main_lo, s, c_lo);
    const float sum = acc + c_hi;
    const float bb = sum - acc;
    const float err = (acc - (sum - bb)) + (c_hi - bb);
    return sum + (err + c_lo);
}

__device__ __forceinline__ int i8_sum4_s8(uint32_t w) {
    int r;
    const int ones = 0x01010101;
    const int zero = 0;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(w), "r"(ones), "r"(zero));
    return r;
}
__device__ __forceinline__ void i8_mma_quad_out(int32_t h[4], int32_t l[4],
                                                int32_t q[4], int32_t s[4],
                                                const uint32_t a[4], uint32_t bh0,
                                                uint32_t bh1, uint32_t bl0,
                                                uint32_t bl1, uint32_t bq0,
                                                uint32_t bq1, uint32_t bs0,
                                                uint32_t bs1) {
    i8_mma_s8_out(h, a, bh0, bh1);
    i8_mma_s8_out(l, a, bl0, bl1);
    i8_mma_s8_out(q, a, bq0, bq1);
    i8_mma_s8_out(s, a, bs0, bs1);
}

// Byte-lookup: returns { tab[c0], tab[c1], tab[c2], tab[c3] } for four 0..7
// code bytes packed at bit offsets 0,8,16,24 (tab lo=bytes0..3, hi=bytes4..7).
__device__ __forceinline__ uint32_t i8_lut_prmt(uint32_t code, uint32_t lo,
                                                uint32_t hi) {
    const uint32_t r0 = __byte_perm(lo, hi, code);
    const uint32_t r1 = __byte_perm(lo, hi, code >> 16);
    return __byte_perm(r0, r1, 0x6420u);
}

// Q2_K: multiply four 0..3 code bytes in q2 by unsigned 4-bit scale sc.
__device__ __forceinline__ uint32_t i8_fold_q2k(uint32_t q2, uint32_t sc) {
    const uint32_t lo = (q2 & 0x00FF00FFu) * sc;
    const uint32_t hi = ((q2 >> 8) & 0x00FF00FFu) * sc;
    return lo | (hi << 8);
}

template <int QT>
__device__ __forceinline__ void i8_prep_tables(const uint32_t* __restrict__ swarp,
                                               int lane, int8_t* __restrict__ ssc,
                                               uint32_t* __restrict__ sraw,
                                               uint32_t* __restrict__ slut) {
    if constexpr (QT == GQ_Q3_K) {
        constexpr int kSW = QTraits<QT>::kStageWords;
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = lane + 32 * it;  // 0..255
            const int row = idx >> 4, l16 = idx & 15;
            const uint32_t* rw = swarp + row * kSW;
            const int byte_nib = 4 * ((l16 >> 2) & 1) + (l16 & 3);
            const uint32_t w = rw[24 + (byte_nib >> 2)];
            const int nib_sh = 8 * (byte_nib & 3) + 4 * (l16 >> 3);
            const uint32_t nib = (w >> nib_sh) & 15u;
            const int byte_hi = 2 * ((l16 >> 1) & 1) + (l16 & 1);
            const int hi_sh = 8 * byte_hi + 2 * (l16 >> 2);
            const uint32_t hi2 = (rw[26] >> hi_sh) & 3u;
            ssc[idx] = int8_t(int(nib | (hi2 << 4)) - 32);
        }
    } else if constexpr (QT == GQ_Q2_K) {
        constexpr int kSW = QTraits<QT>::kStageWords;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = lane + 32 * it;  // 0..63 words (16 rows x 4)
            const int row = idx >> 2, w = idx & 3;
            sraw[idx] = swarp[row * kSW + w];
        }
    } else {
        (void)swarp; (void)lane; (void)ssc; (void)sraw; (void)slut;
    }
}

// Quantize one 256-element superblock of up to 32 routes into a four-digit
// signed int8 expansion (base 254): x ~= S*(254^3 h + 254^2 l + 254 q + s),
// S = max/(127*254^3), ~32-bit mantissa precision.
// SUM_MODE: 0 none, 1 warp-total x sum (Q3_K offset), 2 per-16-group sum.
template <int IN_STRIDE, int SUM_MODE>
__device__ __forceinline__ void i8_stage_x_kb(const float* __restrict__ x_in, int nr,
                                              const int* __restrict__ s_in, int kb,
                                              int tid, uint32_t* __restrict__ sxQ,
                                              uint32_t* __restrict__ sxQL,
                                              uint32_t* __restrict__ sxQ2,
                                              uint32_t* __restrict__ sxS,
                                              float* __restrict__ sxScale,
                                              int32_t* __restrict__ sxSum) {
    const int lane = tid & 31, warp = tid >> 5;
    const int lane8 = lane * 8;
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int rt = warp + 8 * rr;
        uint32_t h0 = 0u, h1 = 0u, l0 = 0u, l1 = 0u;
        uint32_t q0 = 0u, q1 = 0u, s0w = 0u, s1w = 0u;
        float scale = 0.0f;
        int comb = 0, comb2 = 0;
        if (rt < nr) {
            const float* xp = x_in + size_t(s_in[rt]) * IN_STRIDE + kb * 256 + lane8;
            const float4 a = *reinterpret_cast<const float4*>(xp);
            const float4 b = *reinterpret_cast<const float4*>(xp + 4);
            float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                             fmaxf(fabsf(a.z), fabsf(a.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)),
                                 fmaxf(fabsf(b.z), fabsf(b.w))));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            const bool nz = mx > 0.0f;
            const float inv = nz ? (127.0f / mx) : 0.0f;
            scale = nz ? (mx * kI8DigScale) : 0.0f;
            auto quant4 = [&](const float4& v, uint32_t& hw, uint32_t& lw,
                              uint32_t& qw, uint32_t& sw) {
                int hq[4], lq[4], qq[4], sq[4];
                const float f[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float vv = f[i] * inv;
                    int h = __float2int_rn(vv);
                    h = max(-127, min(127, h));
                    const float r1 = (vv - float(h)) * 254.0f;
                    int l = __float2int_rn(r1);
                    l = max(-127, min(127, l));
                    const float r2 = (r1 - float(l)) * 254.0f;
                    int qv = __float2int_rn(r2);
                    qv = max(-127, min(127, qv));
                    const float r3 = (r2 - float(qv)) * 254.0f;
                    int sv = __float2int_rn(r3);
                    sv = max(-127, min(127, sv));
                    hq[i] = h;
                    lq[i] = l;
                    qq[i] = qv;
                    sq[i] = sv;
                }
                hw = uint32_t(uint8_t(int8_t(hq[0]))) |
                     (uint32_t(uint8_t(int8_t(hq[1]))) << 8) |
                     (uint32_t(uint8_t(int8_t(hq[2]))) << 16) |
                     (uint32_t(uint8_t(int8_t(hq[3]))) << 24);
                lw = uint32_t(uint8_t(int8_t(lq[0]))) |
                     (uint32_t(uint8_t(int8_t(lq[1]))) << 8) |
                     (uint32_t(uint8_t(int8_t(lq[2]))) << 16) |
                     (uint32_t(uint8_t(int8_t(lq[3]))) << 24);
                qw = uint32_t(uint8_t(int8_t(qq[0]))) |
                     (uint32_t(uint8_t(int8_t(qq[1]))) << 8) |
                     (uint32_t(uint8_t(int8_t(qq[2]))) << 16) |
                     (uint32_t(uint8_t(int8_t(qq[3]))) << 24);
                sw = uint32_t(uint8_t(int8_t(sq[0]))) |
                     (uint32_t(uint8_t(int8_t(sq[1]))) << 8) |
                     (uint32_t(uint8_t(int8_t(sq[2]))) << 16) |
                     (uint32_t(uint8_t(int8_t(sq[3]))) << 24);
            };
            quant4(a, h0, l0, q0, s0w);
            quant4(b, h1, l1, q1, s1w);
            if constexpr (SUM_MODE != 0) {
                const int sh = i8_sum4_s8(h0) + i8_sum4_s8(h1);
                const int sl = i8_sum4_s8(l0) + i8_sum4_s8(l1);
                const int sq = i8_sum4_s8(q0) + i8_sum4_s8(q1);
                const int ss = i8_sum4_s8(s0w) + i8_sum4_s8(s1w);
                comb = 254 * sh + sl;
                comb2 = 254 * sq + ss;
            }
        }
        const int swz = (rt & 7) * 4;
        const int sw0 = (lane * 2) ^ swz;
        const int sw1 = (lane * 2 + 1) ^ swz;
        const size_t rtb = size_t(rt) * kI8SxStride;
        sxQ[rtb + sw0] = h0; sxQ[rtb + sw1] = h1;
        sxQL[rtb + sw0] = l0; sxQL[rtb + sw1] = l1;
        sxQ2[rtb + sw0] = q0; sxQ2[rtb + sw1] = q1;
        sxS[rtb + sw0] = s0w; sxS[rtb + sw1] = s1w;
        if (lane == 0) sxScale[rt] = scale;
        int32_t* sxSum2 = sxSum + ((SUM_MODE == 1) ? 32 : 512);
        if constexpr (SUM_MODE == 1) {
            int s = comb, s2 = comb2;
            s += __shfl_xor_sync(0xffffffffu, s, 16);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 16);
            s += __shfl_xor_sync(0xffffffffu, s, 8);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 8);
            s += __shfl_xor_sync(0xffffffffu, s, 4);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 4);
            s += __shfl_xor_sync(0xffffffffu, s, 2);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 1);
            s2 += __shfl_xor_sync(0xffffffffu, s2, 1);
            if (lane == 0) {
                sxSum[rt] = s;
                sxSum2[rt] = s2;
            }
        } else if constexpr (SUM_MODE == 2) {
            const int s = comb + __shfl_xor_sync(0xffffffffu, comb, 1);
            const int s2 = comb2 + __shfl_xor_sync(0xffffffffu, comb2, 1);
            if ((lane & 1) == 0) {
                sxSum[rt * 16 + (lane >> 1)] = s;
                sxSum2[rt * 16 + (lane >> 1)] = s2;
            }
        }
    }
}

// W5A: 3-digit base-254 per-k32 activation staging for Q3_K. Each lane holds
// 8 contiguous elements of a 256-element superblock; 4-lane groups (lanes
// 4kg..4kg+3) cover the 32-element k32 tile kg. Max/scale and digit sums are
// reduced within each 4-lane group (no cross-tile shuffle). sxS is repurposed
// as metadata storage: q3Scale[32 routes][8 kg] (256 floats) followed by
// q3Sum[32][8][2] int32 (Psum = 254*sum_h + sum_l, Qsum = sum_q).
// GROUPS=true additionally emits Q2_K per-16-element group digit sums into
// grpP[32][16] / grpQ[32][16] (words 256..767 and 768..1279 of sxS).
template <int IN_STRIDE, bool GROUPS>
__device__ __forceinline__ void i8_stage_x_kb_q3_3d(
    const float* __restrict__ x_in, int nr, const int* __restrict__ s_in, int kb,
    int tid, uint32_t* __restrict__ sxQ, uint32_t* __restrict__ sxQL,
    uint32_t* __restrict__ sxQ2, float* __restrict__ q3Scale,
    int32_t* __restrict__ q3Sum, int32_t* __restrict__ grpP,
    int32_t* __restrict__ grpQ) {
    const int lane = tid & 31, warp = tid >> 5;
    const int lane8 = lane * 8;
    const int kg = lane >> 2;  // k32 tile index 0..7 within the 256 block
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        const int rt = warp + 8 * rr;
        uint32_t h0 = 0u, h1 = 0u, l0 = 0u, l1 = 0u, q0 = 0u, q1 = 0u;
        float scale = 0.0f;
        int sh_w = 0, sl_w = 0, sq_w = 0;
        if (rt < nr) {
            const float* xp = x_in + size_t(s_in[rt]) * IN_STRIDE + kb * 256 + lane8;
            const float4 a = *reinterpret_cast<const float4*>(xp);
            const float4 b = *reinterpret_cast<const float4*>(xp + 4);
            float mx = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)),
                             fmaxf(fabsf(a.z), fabsf(a.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(b.x), fabsf(b.y)),
                                 fmaxf(fabsf(b.z), fabsf(b.w))));
            // Reduce max over the 4 lanes covering this k32 tile (32 elems).
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const bool nz = mx > 0.0f;
            const float inv = nz ? (127.0f / mx) : 0.0f;
            scale = nz ? (mx * kI8DigScale3) : 0.0f;
            auto quant4 = [&](const float4& v, uint32_t& hw, uint32_t& lw,
                              uint32_t& qw) {
                int hq[4], lq[4], qq[4];
                const float f[4] = {v.x, v.y, v.z, v.w};
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float vv = f[i] * inv;
                    int h = __float2int_rn(vv);
                    h = max(-127, min(127, h));
                    const float r1 = (vv - float(h)) * 254.0f;
                    int l = __float2int_rn(r1);
                    l = max(-127, min(127, l));
                    const float r2 = (r1 - float(l)) * 254.0f;
                    int qv = __float2int_rn(r2);
                    qv = max(-127, min(127, qv));
                    hq[i] = h;
                    lq[i] = l;
                    qq[i] = qv;
                }
                hw = uint32_t(uint8_t(int8_t(hq[0]))) |
                     (uint32_t(uint8_t(int8_t(hq[1]))) << 8) |
                     (uint32_t(uint8_t(int8_t(hq[2]))) << 16) |
                     (uint32_t(uint8_t(int8_t(hq[3]))) << 24);
                lw = uint32_t(uint8_t(int8_t(lq[0]))) |
                     (uint32_t(uint8_t(int8_t(lq[1]))) << 8) |
                     (uint32_t(uint8_t(int8_t(lq[2]))) << 16) |
                     (uint32_t(uint8_t(int8_t(lq[3]))) << 24);
                qw = uint32_t(uint8_t(int8_t(qq[0]))) |
                     (uint32_t(uint8_t(int8_t(qq[1]))) << 8) |
                     (uint32_t(uint8_t(int8_t(qq[2]))) << 16) |
                     (uint32_t(uint8_t(int8_t(qq[3]))) << 24);
            };
            quant4(a, h0, l0, q0);
            quant4(b, h1, l1, q1);
            sh_w = i8_sum4_s8(h0) + i8_sum4_s8(h1);
            sl_w = i8_sum4_s8(l0) + i8_sum4_s8(l1);
            sq_w = i8_sum4_s8(q0) + i8_sum4_s8(q1);
        }
        if constexpr (GROUPS) {
            // Per-16-element group sums (2-lane reduction: lanes 2g, 2g+1).
            const int gh = sh_w + __shfl_xor_sync(0xffffffffu, sh_w, 1);
            const int gl = sl_w + __shfl_xor_sync(0xffffffffu, sl_w, 1);
            const int gq = sq_w + __shfl_xor_sync(0xffffffffu, sq_w, 1);
            if ((lane & 1) == 0) {
                const int gidx = rt * 16 + (lane >> 1);
                grpP[gidx] = 254 * gh + gl;
                grpQ[gidx] = gq;
            }
            sh_w = gh + __shfl_xor_sync(0xffffffffu, gh, 2);
            sl_w = gl + __shfl_xor_sync(0xffffffffu, gl, 2);
            sq_w = gq + __shfl_xor_sync(0xffffffffu, gq, 2);
        } else {
            sh_w += __shfl_xor_sync(0xffffffffu, sh_w, 1);
            sh_w += __shfl_xor_sync(0xffffffffu, sh_w, 2);
            sl_w += __shfl_xor_sync(0xffffffffu, sl_w, 1);
            sl_w += __shfl_xor_sync(0xffffffffu, sl_w, 2);
            sq_w += __shfl_xor_sync(0xffffffffu, sq_w, 1);
            sq_w += __shfl_xor_sync(0xffffffffu, sq_w, 2);
        }
        const int swz = (rt & 7) * 4;
        const int sw0 = (lane * 2) ^ swz;
        const int sw1 = (lane * 2 + 1) ^ swz;
        const size_t rtb = size_t(rt) * kI8SxStride;
        sxQ[rtb + sw0] = h0;
        sxQ[rtb + sw1] = h1;
        sxQL[rtb + sw0] = l0;
        sxQL[rtb + sw1] = l1;
        sxQ2[rtb + sw0] = q0;
        sxQ2[rtb + sw1] = q1;
        if ((lane & 3) == 0) {
            const int idx = rt * 8 + kg;
            q3Scale[idx] = scale;
            if (q3Sum) {
                q3Sum[idx * 2 + 0] = 254 * sh_w + sl_w;
                q3Sum[idx * 2 + 1] = sq_w;
            }
        }
    }
}

// One superblock (8 k32 tiles) of one 16-row projection for NNT route tiles.
template <int QT, int NNT>
__device__ __forceinline__ void i8_proj_kb(
    const uint32_t* __restrict__ swarp, const uint32_t* __restrict__ sxQ,
    const uint32_t* __restrict__ sxQL, const uint32_t* __restrict__ sxQ2,
    const uint32_t* __restrict__ sxS, const float* __restrict__ sxScale,
    const int32_t* __restrict__ sxSum, int lane, float (&acc)[4][4]) {
    constexpr int kSW = QTraits<QT>::kStageWords;
    const int rg = lane >> 2, t4 = lane & 3;
    const uint32_t* rw0 = swarp + rg * kSW;
    const uint32_t* rw8 = swarp + (rg + 8) * kSW;
    const int swz = rg * 4;
    if constexpr (QT == GQ_Q3_K) {
        // W5A: 3-digit base-254 per-k32: 3 s8 MMAs per k32, flushed with the
        // exact per-k32 scale and digit-sum correction (sxS holds q3Scale /
        // q3Sum metadata written by i8_stage_x_kb_q3_3d).
        const float d0 = half_bits_to_float(rw0[27] & 0xFFFFu);
        const float d8 = half_bits_to_float(rw8[27] & 0xFFFFu);
        const float* q3Scale = reinterpret_cast<const float*>(sxS);
        const int32_t* q3Sum = reinterpret_cast<const int32_t*>(sxS + 256);
        for (int kg = 0; kg < 8; ++kg) {
            const int row = lane >> 1, gs = lane & 1;
            const int l16 = (kg << 1) | gs;
            const uint32_t* rws = swarp + row * kSW;
            const int byte_nib = 4 * ((l16 >> 2) & 1) + (l16 & 3);
            const uint32_t wn = rws[24 + (byte_nib >> 2)];
            const int nib_sh = 8 * (byte_nib & 3) + 4 * (l16 >> 3);
            const uint32_t nib = (wn >> nib_sh) & 15u;
            const int byte_hi = 2 * ((l16 >> 1) & 1) + (l16 & 1);
            const int hi_sh = 8 * byte_hi + 2 * (l16 >> 2);
            const uint32_t hi2 = (rws[26] >> hi_sh) & 3u;
            const int sc = int(nib | (hi2 << 4)) - 32;
            const int s2 = sc + sc, s3 = s2 + sc, s4 = s2 + s2;
            const uint32_t lo = uint32_t(uint8_t(-s4 - 1)) |
                                (uint32_t(uint8_t(-s3 - 1)) << 8) |
                                (uint32_t(uint8_t(-s2 - 1)) << 16) |
                                (uint32_t(uint8_t(-sc - 1)) << 24);
            const uint32_t hi = 0xFFu |
                                (uint32_t(uint8_t(sc - 1)) << 8) |
                                (uint32_t(uint8_t(s2 - 1)) << 16) |
                                (uint32_t(uint8_t(s3 - 1)) << 24);
            const int qoff = 8 + 8 * (kg >> 2) + t4;
            const int hoff0 = t4, hoff1 = 4 + t4;
            const uint32_t shq = uint32_t(2 * (kg & 3));
            const uint32_t shh = uint32_t(kg);
            const int w0 = (kg * 8 + t4) ^ swz;
            const int w1 = (kg * 8 + t4 + 4) ^ swz;
            uint32_t a[4];
            {
                const uint32_t tl = __shfl_sync(0xffffffffu, lo, 2 * rg);
                const uint32_t th = __shfl_sync(0xffffffffu, hi, 2 * rg);
                const uint32_t qw = rw0[qoff], hw = rw0[hoff0];
                const uint32_t code = ((qw >> shq) & 0x03030303u) |
                                      (((hw >> shh) & 0x01010101u) << 2);
                a[0] = i8_lut_prmt(code, tl, th);
            }
            {
                const uint32_t tl = __shfl_sync(0xffffffffu, lo, 2 * rg + 16);
                const uint32_t th = __shfl_sync(0xffffffffu, hi, 2 * rg + 16);
                const uint32_t qw = rw8[qoff], hw = rw8[hoff0];
                const uint32_t code = ((qw >> shq) & 0x03030303u) |
                                      (((hw >> shh) & 0x01010101u) << 2);
                a[1] = i8_lut_prmt(code, tl, th);
            }
            {
                const uint32_t tl = __shfl_sync(0xffffffffu, lo, 2 * rg + 1);
                const uint32_t th = __shfl_sync(0xffffffffu, hi, 2 * rg + 1);
                const uint32_t qw = rw0[qoff + 4], hw = rw0[hoff1];
                const uint32_t code = ((qw >> shq) & 0x03030303u) |
                                      (((hw >> shh) & 0x01010101u) << 2);
                a[2] = i8_lut_prmt(code, tl, th);
            }
            {
                const uint32_t tl = __shfl_sync(0xffffffffu, lo, 2 * rg + 17);
                const uint32_t th = __shfl_sync(0xffffffffu, hi, 2 * rg + 17);
                const uint32_t qw = rw8[qoff + 4], hw = rw8[hoff1];
                const uint32_t code = ((qw >> shq) & 0x03030303u) |
                                      (((hw >> shh) & 0x01010101u) << 2);
                a[3] = i8_lut_prmt(code, tl, th);
            }
            #pragma unroll
            for (int nt = 0; nt < NNT; ++nt) {
                const size_t base = size_t(nt * 8 + rg) * kI8SxStride;
                int32_t H[4], L[4], Q[4];
                i8_mma_s8_out(H, a, sxQ[base + w0], sxQ[base + w1]);
                i8_mma_s8_out(L, a, sxQL[base + w0], sxQL[base + w1]);
                i8_mma_s8_out(Q, a, sxQ2[base + w0], sxQ2[base + w1]);
                const int rr = nt * 8 + 2 * t4;
                const int ix0 = (rr * 8 + kg) * 2;
                const int ix1 = ((rr + 1) * 8 + kg) * 2;
                const int32_t ps0 = q3Sum[ix0], qs0 = q3Sum[ix0 + 1];
                const int32_t ps1 = q3Sum[ix1], qs1 = q3Sum[ix1 + 1];
                const float sx0 = q3Scale[rr * 8 + kg];
                const float sx1 = q3Scale[(rr + 1) * 8 + kg];
                acc[nt][0] = i8_acc_scaled3(
                    acc[nt][0], 254 * H[0] + L[0] + ps0, Q[0] + qs0, d0 * sx0);
                acc[nt][1] = i8_acc_scaled3(
                    acc[nt][1], 254 * H[1] + L[1] + ps1, Q[1] + qs1, d0 * sx1);
                acc[nt][2] = i8_acc_scaled3(
                    acc[nt][2], 254 * H[2] + L[2] + ps0, Q[2] + qs0, d8 * sx0);
                acc[nt][3] = i8_acc_scaled3(
                    acc[nt][3], 254 * H[3] + L[3] + ps1, Q[3] + qs1, d8 * sx1);
            }
        }
    } else if constexpr (QT == GQ_Q2_K) {
        // W5A: 3-digit base-254 per-k32 for Q2_K: weight A = sc*q (no offset),
        // min term evaluated per k32 from the two 16-group digit sums.
        const uint32_t dd0 = rw0[20], dd8 = rw8[20];
        const float d0 = half_bits_to_float(dd0 & 0xFFFFu);
        const float dm0 = half_bits_to_float(dd0 >> 16);
        const float d8 = half_bits_to_float(dd8 & 0xFFFFu);
        const float dm8 = half_bits_to_float(dd8 >> 16);
        const uint8_t* sb0 = reinterpret_cast<const uint8_t*>(rw0);
        const uint8_t* sb8 = reinterpret_cast<const uint8_t*>(rw8);
        const float* q3Scale = reinterpret_cast<const float*>(sxS);
        const int32_t* grpP = reinterpret_cast<const int32_t*>(sxS + 256);
        const int32_t* grpQ = reinterpret_cast<const int32_t*>(sxS + 768);
        for (int kg = 0; kg < 8; ++kg) {
            const uint16_t p0 = *reinterpret_cast<const uint16_t*>(sb0 + 2 * kg);
            const uint16_t p8 = *reinterpret_cast<const uint16_t*>(sb8 + 2 * kg);
            const uint32_t sc0 = p0 & 15u;
            const uint32_t sc1 = (p0 >> 8) & 15u;
            const uint32_t sc80 = p8 & 15u;
            const uint32_t sc81 = (p8 >> 8) & 15u;
            const int m0g0 = int(sb0[2 * kg]) >> 4;
            const int m0g1 = int(sb0[2 * kg + 1]) >> 4;
            const int m8g0 = int(sb8[2 * kg]) >> 4;
            const int m8g1 = int(sb8[2 * kg + 1]) >> 4;
            const int qoff = 4 + 8 * (kg >> 2) + t4;
            const uint32_t shq = uint32_t(2 * (kg & 3));
            uint32_t aq[4];
            aq[0] = i8_fold_q2k((rw0[qoff] >> shq) & 0x03030303u, sc0);
            aq[1] = i8_fold_q2k((rw8[qoff] >> shq) & 0x03030303u, sc80);
            aq[2] = i8_fold_q2k((rw0[qoff + 4] >> shq) & 0x03030303u, sc1);
            aq[3] = i8_fold_q2k((rw8[qoff + 4] >> shq) & 0x03030303u, sc81);
            const int w0 = (kg * 8 + t4) ^ swz;
            const int w1 = (kg * 8 + t4 + 4) ^ swz;
            #pragma unroll
            for (int nt = 0; nt < NNT; ++nt) {
                const size_t base = size_t(nt * 8 + rg) * kI8SxStride;
                int32_t H[4], L[4], Q[4];
                i8_mma_s8_out(H, aq, sxQ[base + w0], sxQ[base + w1]);
                i8_mma_s8_out(L, aq, sxQL[base + w0], sxQL[base + w1]);
                i8_mma_s8_out(Q, aq, sxQ2[base + w0], sxQ2[base + w1]);
                const int rr = nt * 8 + 2 * t4;
                const int r1 = rr + 1;
                const float sx0 = q3Scale[rr * 8 + kg];
                const float sx1 = q3Scale[r1 * 8 + kg];
                acc[nt][0] = i8_acc_scaled3(acc[nt][0], 254 * H[0] + L[0], Q[0],
                                            d0 * sx0);
                acc[nt][1] = i8_acc_scaled3(acc[nt][1], 254 * H[1] + L[1], Q[1],
                                            d0 * sx1);
                acc[nt][2] = i8_acc_scaled3(acc[nt][2], 254 * H[2] + L[2], Q[2],
                                            d8 * sx0);
                acc[nt][3] = i8_acc_scaled3(acc[nt][3], 254 * H[3] + L[3], Q[3],
                                            d8 * sx1);
                const int g0 = 2 * kg, g1 = g0 + 1;
                const int32_t p00 = grpP[rr * 16 + g0], q00 = grpQ[rr * 16 + g0];
                const int32_t p01 = grpP[rr * 16 + g1], q01 = grpQ[rr * 16 + g1];
                const int32_t p10 = grpP[r1 * 16 + g0], q10 = grpQ[r1 * 16 + g0];
                const int32_t p11 = grpP[r1 * 16 + g1], q11 = grpQ[r1 * 16 + g1];
                const int32_t b00_P = m0g0 * p00 + m0g1 * p01;
                const int32_t b00_Q = m0g0 * q00 + m0g1 * q01;
                const int32_t b01_P = m0g0 * p10 + m0g1 * p11;
                const int32_t b01_Q = m0g0 * q10 + m0g1 * q11;
                const int32_t b80_P = m8g0 * p00 + m8g1 * p01;
                const int32_t b80_Q = m8g0 * q00 + m8g1 * q01;
                const int32_t b81_P = m8g0 * p10 + m8g1 * p11;
                const int32_t b81_Q = m8g0 * q10 + m8g1 * q11;
                acc[nt][0] = i8_acc_scaled3(acc[nt][0], b00_P, b00_Q, -dm0 * sx0);
                acc[nt][1] = i8_acc_scaled3(acc[nt][1], b01_P, b01_Q, -dm0 * sx1);
                acc[nt][2] = i8_acc_scaled3(acc[nt][2], b80_P, b80_Q, -dm8 * sx0);
                acc[nt][3] = i8_acc_scaled3(acc[nt][3], b81_P, b81_Q, -dm8 * sx1);
            }
        }
    } else if constexpr (QT == GQ_Q2_0) {
        // W5A: 3-digit base-254 per-k32 for Q2_0 (weight byte = q-1 exact,
        // per-64-element block scale d, no min term).
        const float* q3Scale = reinterpret_cast<const float*>(sxS);
        for (int kg = 0; kg < 8; ++kg) {
            auto q20_dw = [&](const uint32_t* rw, int l16) -> uint32_t {
                const uint32_t b = (rw[l16] >> (8 * t4)) & 0xFFu;
                const uint32_t spr = (b & 3u) | ((b & 0xCu) << 6) |
                                     ((b & 0x30u) << 12) | ((b & 0xC0u) << 18);
                return i8_lut_prmt(spr, 0x020100FFu, 0u);
            };
            const int l16a = 2 * kg;
            uint32_t a[4];
            a[0] = q20_dw(rw0, l16a);
            a[1] = q20_dw(rw8, l16a);
            a[2] = q20_dw(rw0, l16a + 1);
            a[3] = q20_dw(rw8, l16a + 1);
            const int blk = kg >> 1;
            const uint32_t w0b = rw0[16 + (blk >> 1)];
            const uint32_t w8b = rw8[16 + (blk >> 1)];
            const float d0 = half_bits_to_float((blk & 1) ? (w0b >> 16)
                                                           : (w0b & 0xFFFFu));
            const float d8 = half_bits_to_float((blk & 1) ? (w8b >> 16)
                                                           : (w8b & 0xFFFFu));
            const int w0 = (kg * 8 + t4) ^ swz;
            const int w1 = (kg * 8 + t4 + 4) ^ swz;
            #pragma unroll
            for (int nt = 0; nt < NNT; ++nt) {
                const size_t base = size_t(nt * 8 + rg) * kI8SxStride;
                int32_t H[4], L[4], Q[4];
                i8_mma_s8_out(H, a, sxQ[base + w0], sxQ[base + w1]);
                i8_mma_s8_out(L, a, sxQL[base + w0], sxQL[base + w1]);
                i8_mma_s8_out(Q, a, sxQ2[base + w0], sxQ2[base + w1]);
                const int rr = nt * 8 + 2 * t4;
                const float sx0 = q3Scale[rr * 8 + kg];
                const float sx1 = q3Scale[(rr + 1) * 8 + kg];
                acc[nt][0] = i8_acc_scaled3(acc[nt][0], 254 * H[0] + L[0], Q[0],
                                            d0 * sx0);
                acc[nt][1] = i8_acc_scaled3(acc[nt][1], 254 * H[1] + L[1], Q[1],
                                            d0 * sx1);
                acc[nt][2] = i8_acc_scaled3(acc[nt][2], 254 * H[2] + L[2], Q[2],
                                            d8 * sx0);
                acc[nt][3] = i8_acc_scaled3(acc[nt][3], 254 * H[3] + L[3], Q[3],
                                            d8 * sx1);
            }
        }
    } else {
        static_assert(QT == GQ_Q5_K, "i8_proj_kb: bad quant type");
        const float d0 = half_bits_to_float(rw0[0] & 0xFFFFu);
        const float dm0 = half_bits_to_float(rw0[0] >> 16);
        const float d8 = half_bits_to_float(rw8[0] & 0xFFFFu);
        const float dm8 = half_bits_to_float(rw8[0] >> 16);
        for (int kg = 0; kg < 8; ++kg) {
            uint32_t sc0, m0, sc8, m8;
            if (kg < 4) {
                sc0 = (rw0[1] >> (8 * kg)) & 63u;
                m0 = (rw0[2] >> (8 * kg)) & 63u;
                sc8 = (rw8[1] >> (8 * kg)) & 63u;
                m8 = (rw8[2] >> (8 * kg)) & 63u;
            } else {
                const int s4 = kg - 4;
                const uint32_t a0 = (rw0[3] >> (8 * s4)) & 0xFFu;
                const uint32_t b0 = (rw0[1] >> (8 * s4)) & 0xFFu;
                const uint32_t c0 = (rw0[2] >> (8 * s4)) & 0xFFu;
                const uint32_t a8 = (rw8[3] >> (8 * s4)) & 0xFFu;
                const uint32_t b8 = (rw8[1] >> (8 * s4)) & 0xFFu;
                const uint32_t c8 = (rw8[2] >> (8 * s4)) & 0xFFu;
                sc0 = (a0 & 15u) | ((b0 >> 6) << 4);
                m0 = (a0 >> 4) | ((c0 >> 6) << 4);
                sc8 = (a8 & 15u) | ((b8 >> 6) << 4);
                m8 = (a8 >> 4) | ((c8 >> 6) << 4);
            }
            const int cqbase = 2 * (kg >> 1);
            const uint32_t nsh = uint32_t(4 * (kg & 1));
            const uint32_t hsh = uint32_t(kg);
            auto q5_dw = [&](const uint32_t* rw, int cq, int h16) -> uint32_t {
                const uint32_t qsw = rw[12 + cq * 4 + t4];
                const uint32_t hmw = rw[4 + h16 * 4 + t4];
                return ((qsw >> nsh) & 0x0F0F0F0Fu) |
                       (((hmw >> hsh) & 0x01010101u) << 4);
            };
            uint32_t aq[4];
            aq[0] = q5_dw(rw0, cqbase, 0);
            aq[1] = q5_dw(rw8, cqbase, 0);
            aq[2] = q5_dw(rw0, cqbase + 1, 1);
            aq[3] = q5_dw(rw8, cqbase + 1, 1);
            const float dsc0 = d0 * float(sc0);
            const float dsc8 = d8 * float(sc8);
            const int m0i = int(m0), m8i = int(m8);
            const int w0 = (kg * 8 + t4) ^ swz;
            const int w1 = (kg * 8 + t4 + 4) ^ swz;
            #pragma unroll
            for (int nt = 0; nt < NNT; ++nt) {
                const size_t base = size_t(nt * 8 + rg) * kI8SxStride;
                int32_t h4[4], l4[4], q4[4], s4[4];
                i8_mma_quad_out(h4, l4, q4, s4, aq, sxQ[base + w0],
                                sxQ[base + w1], sxQL[base + w0],
                                sxQL[base + w1], sxQ2[base + w0],
                                sxQ2[base + w1], sxS[base + w0], sxS[base + w1]);
                int32_t P[4], Q[4];
                #pragma unroll
                for (int z = 0; z < 4; ++z) {
                    P[z] = 254 * h4[z] + l4[z];
                    Q[z] = 254 * q4[z] + s4[z];
                }
                const int rr = nt * 8 + 2 * t4;
                const float sx0 = sxScale[rr], sx1 = sxScale[rr + 1];
                const int32_t* sum2 = sxSum + i8_sum_stride<QT>();
                const int s0A = sxSum[rr * 16 + 2 * kg] + sxSum[rr * 16 + 2 * kg + 1];
                const int s1A = sxSum[(rr + 1) * 16 + 2 * kg] +
                                sxSum[(rr + 1) * 16 + 2 * kg + 1];
                const int s0B = sum2[rr * 16 + 2 * kg] + sum2[rr * 16 + 2 * kg + 1];
                const int s1B = sum2[(rr + 1) * 16 + 2 * kg] +
                                sum2[(rr + 1) * 16 + 2 * kg + 1];
                float a0 = i8_acc_scaled(acc[nt][0], P[0], Q[0], dsc0 * sx0);
                float a1 = i8_acc_scaled(acc[nt][1], P[1], Q[1], dsc0 * sx1);
                float a2 = i8_acc_scaled(acc[nt][2], P[2], Q[2], dsc8 * sx0);
                float a3 = i8_acc_scaled(acc[nt][3], P[3], Q[3], dsc8 * sx1);
                acc[nt][0] = i8_acc_scaled(a0, m0i * s0A, m0i * s0B, -dm0 * sx0);
                acc[nt][1] = i8_acc_scaled(a1, m0i * s1A, m0i * s1B, -dm0 * sx1);
                acc[nt][2] = i8_acc_scaled(a2, m8i * s0A, m8i * s0B, -dm8 * sx0);
                acc[nt][3] = i8_acc_scaled(a3, m8i * s1A, m8i * s1B, -dm8 * sx1);
            }
        }
    }
}

template <int QT, int NNT>
__device__ __forceinline__ void i8_proj_kb_dispatch_nnt(
    const uint32_t* __restrict__ swarp, const uint32_t* __restrict__ sxQ,
    const uint32_t* __restrict__ sxQL, const uint32_t* __restrict__ sxQ2,
    const uint32_t* __restrict__ sxS, const float* __restrict__ sxScale,
    const int32_t* __restrict__ sxSum, int lane, float (&acc)[4][4]) {
    i8_proj_kb<QT, NNT>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum, lane, acc);
}

template <int QT>
__device__ __forceinline__ void i8_proj_kb_dispatch(
    const uint32_t* __restrict__ swarp, const uint32_t* __restrict__ sxQ,
    const uint32_t* __restrict__ sxQL, const uint32_t* __restrict__ sxQ2,
    const uint32_t* __restrict__ sxS, const float* __restrict__ sxScale,
    const int32_t* __restrict__ sxSum, int lane, int n_tiles, float (&acc)[4][4]) {
    if (n_tiles <= 1)
        i8_proj_kb_dispatch_nnt<QT, 1>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum,
                                       lane, acc);
    else if (n_tiles == 2)
        i8_proj_kb_dispatch_nnt<QT, 2>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum,
                                       lane, acc);
    else if (n_tiles == 3)
        i8_proj_kb_dispatch_nnt<QT, 3>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum,
                                       lane, acc);
    else
        i8_proj_kb_dispatch_nnt<QT, 4>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum,
                                       lane, acc);
}

template <int QT>
constexpr int i8_sum_mode() {
    return (QT == GQ_Q3_K) ? 1
                           : ((QT == GQ_Q2_K || QT == GQ_Q5_K) ? 2 : 0);
}

template <int QT, bool DOWN>
constexpr int i8_smem_words() {
    constexpr int kSW = QTraits<QT>::kStageWords;
    return i8_sw_base<QT>() + kPfWarps * 16 * kSW + (DOWN ? 96 : 64);
}

template <int QT, bool DOWN>
constexpr int i8_smem_bytes() {
    return ((i8_smem_words<QT, DOWN>() * 4 + 15) / 16) * 16;
}

// W5A: Q3_K's 3-digit per-k32 path needs only 3 live digit MMA result sets
// (no cross-k32 int accumulators), fitting 128 regs -> 2 CTAs/SM. The other
// quant types keep their 4-digit path at 1 CTA/SM (opt-in).
template <int QT>
struct I8LaunchBounds {
    static constexpr int minBlocks =
        (QT == GQ_Q3_K || QT == GQ_Q2_K || QT == GQ_Q2_0) ? 2 : 1;
};

template <int QT>
__global__ void __launch_bounds__(256, I8LaunchBounds<QT>::minBlocks)
moe_gguf_pf_gu_i8_kernel(
    GgufMoeSnapshot W, const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_token, const int32_t* __restrict__ route_orig,
    int large) {
    constexpr int kSW = QTraits<QT>::kStageWords;
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* sxQ = smem;
    uint32_t* sxQL = smem + kI8SxLoOff;
    uint32_t* sxQ2 = smem + kI8Sx2Off;
    uint32_t* sxS = smem + kI8SxSOff;
    float* sxScale = reinterpret_cast<float*>(smem + kI8SxScaleOff);
    int32_t* sxSum = reinterpret_cast<int32_t*>(smem + kI8SxSumOff);
    uint32_t* sw = smem + i8_sw_base<QT>();
    constexpr int kSwWords = kPfWarps * 16 * kSW;
    int* s_in = reinterpret_cast<int*>(sw + kSwWords);
    int* s_dst = s_in + kI8MaxRoutes;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint64_t evf_pol = make_evf_policy();
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = min(kI8MaxRoutes, ge - gb);
    const int slot = group_slot[g];
    if (tid < kI8MaxRoutes) {
        if (tid < nr) {
            if (large) {
                const int orig = group_routes[gb + tid];
                s_in[tid] = orig >> 3;
                s_dst[tid] = orig;
            } else {
                const int rk = group_routes[gb + tid];
                s_in[tid] = route_token[rk];
                s_dst[tid] = route_orig[rk];
            }
        } else {
            s_in[tid] = 0;
            s_dst[tid] = 0;
        }
    }
    __syncthreads();
    const uint8_t* gbase = W.gate + size_t(slot) * W.gate_stride;
    const uint8_t* ubase = W.up + size_t(slot) * W.up_stride;
    const int o0 = (int(blockIdx.x) * kPfWarps + warp) * kPfRowsPerWarp;
    const int n_tiles = (nr + 7) >> 3;
    float accg[4][4] = {}, accu[4][4] = {};
    uint32_t* swarp = sw + warp * (16 * kSW);
    constexpr int kRowBytes = QTraits<QT>::kRowBytes2048;
    for (int kb = 0; kb < 8; ++kb) {
        uint32_t gdval = 0u;
        if constexpr (pf5_async_stage<QT>())
            gdval = pf5_stage_async_begin<QT, 8>(gbase, o0, kb, swarp, lane, evf_pol);
        if constexpr (QT == GQ_Q3_K) {
            i8_stage_x_kb_q3_3d<2048, false>(
                x_dev, nr, s_in, kb, tid, sxQ, sxQL, sxQ2,
                reinterpret_cast<float*>(sxS), reinterpret_cast<int32_t*>(sxS + 256),
                nullptr, nullptr);
        } else if constexpr (QT == GQ_Q2_K) {
            i8_stage_x_kb_q3_3d<2048, true>(
                x_dev, nr, s_in, kb, tid, sxQ, sxQL, sxQ2,
                reinterpret_cast<float*>(sxS), nullptr,
                reinterpret_cast<int32_t*>(sxS + 256),
                reinterpret_cast<int32_t*>(sxS + 768));
        } else if constexpr (QT == GQ_Q2_0) {
            i8_stage_x_kb_q3_3d<2048, false>(
                x_dev, nr, s_in, kb, tid, sxQ, sxQL, sxQ2,
                reinterpret_cast<float*>(sxS), nullptr, nullptr, nullptr);
        } else {
            i8_stage_x_kb<2048, i8_sum_mode<QT>()>(x_dev, nr, s_in, kb, tid, sxQ, sxQL,
                                                   sxQ2, sxS, sxScale, sxSum);
        }
        __syncthreads();
        if constexpr (pf5_async_stage<QT>()) {
            pf5_stage_async_end<QT>(gdval, swarp, lane);
        } else {
            pf_stage_warp<QT, 8, true>(gbase, kRowBytes, o0, kb, swarp, lane,
                                       evf_pol);
            __syncwarp();
        }
        i8_proj_kb_dispatch<QT>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum, lane, n_tiles, accg);
        __syncwarp();
        if constexpr (pf5_async_stage<QT>()) {
            const uint32_t udval =
                pf5_stage_async_begin<QT, 8>(ubase, o0, kb, swarp, lane, evf_pol);
            pf5_stage_async_end<QT>(udval, swarp, lane);
        } else {
            pf_stage_warp<QT, 8, true>(ubase, kRowBytes, o0, kb, swarp, lane,
                                       evf_pol);
            __syncwarp();
        }
        i8_proj_kb_dispatch<QT>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum, lane, n_tiles, accu);
        __syncthreads();
    }
    float* ebuf = reinterpret_cast<float*>(sxQ) + warp * (8 * 20);
    pf_gu_epilogue(accg, accu, s_dst, ebuf, y_inter, o0, nr, n_tiles, lane, lane & 3,
                   lane >> 2);
}

template <int QT>
__global__ void __launch_bounds__(256, I8LaunchBounds<QT>::minBlocks)
moe_gguf_pf_down_i8_kernel(
    GgufMoeSnapshot W, const float* __restrict__ y_in, float* __restrict__ partial,
    const int32_t* __restrict__ g_slot, const int32_t* __restrict__ g_off,
    const int32_t* __restrict__ g_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_orig, const float* __restrict__ route_weight,
    const float* __restrict__ orig_weight, int col_base, int large) {
    constexpr int kSW = QTraits<QT>::kStageWords;
    extern __shared__ __align__(16) uint32_t smem[];
    uint32_t* sxQ = smem;
    uint32_t* sxQL = smem + kI8SxLoOff;
    uint32_t* sxQ2 = smem + kI8Sx2Off;
    uint32_t* sxS = smem + kI8SxSOff;
    float* sxScale = reinterpret_cast<float*>(smem + kI8SxScaleOff);
    int32_t* sxSum = reinterpret_cast<int32_t*>(smem + kI8SxSumOff);
    uint32_t* sw = smem + i8_sw_base<QT>();
    constexpr int kSwWords = kPfWarps * 16 * kSW;
    int* s_in = reinterpret_cast<int*>(sw + kSwWords);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const uint64_t evf_pol = make_evf_policy();
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = g_off[g], ge = g_off[g + 1];
    const int nr = min(kI8MaxRoutes, ge - gb);
    const int slot = g_slot[g];
    if (tid < kI8MaxRoutes) {
        int* s_dst = s_in + kI8MaxRoutes;
        float* s_wgt = reinterpret_cast<float*>(s_dst + kI8MaxRoutes);
        if (tid < nr) {
            const int id = g_routes[gb + tid];
            if (large) {
                s_in[tid] = id;
                s_dst[tid] = id;
                s_wgt[tid] = orig_weight ? orig_weight[id] : 1.0f;
            } else {
                const int orig = route_orig[id];
                s_in[tid] = orig;
                s_dst[tid] = id;
                s_wgt[tid] = route_weight[id];
            }
        } else {
            s_in[tid] = 0;
            s_dst[tid] = 0;
            s_wgt[tid] = 0.0f;
        }
    }
    __syncthreads();
    const uint8_t* wbase = W.down + size_t(slot) * W.down_stride;
    const int tile0 = int(blockIdx.x) * 256 + warp * kPfRowsPerWarp;
    const int tile1 = tile0 + 128;
    const int n_tiles = (nr + 7) >> 3;
    float accA[4][4] = {}, accB[4][4] = {};
    uint32_t* swarp = sw + warp * (16 * kSW);
    for (int kb = 0; kb < 2; ++kb) {
        uint32_t d0val = 0u;
        if constexpr (pf5_async_stage<QT>())
            d0val = pf5_stage_async_begin<QT, 2>(wbase, col_base + tile0, kb, swarp,
                                                 lane, evf_pol);
        if constexpr (QT == GQ_Q3_K) {
            i8_stage_x_kb_q3_3d<512, false>(
                y_in, nr, s_in, kb, tid, sxQ, sxQL, sxQ2,
                reinterpret_cast<float*>(sxS), reinterpret_cast<int32_t*>(sxS + 256),
                nullptr, nullptr);
        } else if constexpr (QT == GQ_Q2_K) {
            i8_stage_x_kb_q3_3d<512, true>(
                y_in, nr, s_in, kb, tid, sxQ, sxQL, sxQ2,
                reinterpret_cast<float*>(sxS), nullptr,
                reinterpret_cast<int32_t*>(sxS + 256),
                reinterpret_cast<int32_t*>(sxS + 768));
        } else if constexpr (QT == GQ_Q2_0) {
            i8_stage_x_kb_q3_3d<512, false>(
                y_in, nr, s_in, kb, tid, sxQ, sxQL, sxQ2,
                reinterpret_cast<float*>(sxS), nullptr, nullptr, nullptr);
        } else {
            i8_stage_x_kb<512, i8_sum_mode<QT>()>(y_in, nr, s_in, kb, tid, sxQ, sxQL,
                                                  sxQ2, sxS, sxScale, sxSum);
        }
        __syncthreads();
        if constexpr (pf5_async_stage<QT>()) {
            pf5_stage_async_end<QT>(d0val, swarp, lane);
        } else {
            pf_stage_warp<QT, 2, true>(wbase, 0, col_base + tile0, kb, swarp, lane,
                                       evf_pol);
            __syncwarp();
        }
        i8_proj_kb_dispatch<QT>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum, lane, n_tiles, accA);
        __syncwarp();
        if constexpr (pf5_async_stage<QT>()) {
            const uint32_t d1val =
                pf5_stage_async_begin<QT, 2>(wbase, col_base + tile1, kb, swarp, lane,
                                             evf_pol);
            pf5_stage_async_end<QT>(d1val, swarp, lane);
        } else {
            pf_stage_warp<QT, 2, true>(wbase, 0, col_base + tile1, kb, swarp, lane,
                                       evf_pol);
            __syncwarp();
        }
        i8_proj_kb_dispatch<QT>(swarp, sxQ, sxQL, sxQ2, sxS, sxScale, sxSum, lane, n_tiles, accB);
        __syncthreads();
    }
    float* ebuf = reinterpret_cast<float*>(sxQ) + warp * (8 * 20);
    const int rloc = lane & 15, rhalf = lane >> 4;
    const int q = lane & 3, rowg = lane >> 2;
    int* s_dst = s_in + kI8MaxRoutes;
    float* s_wgt = reinterpret_cast<float*>(s_dst + kI8MaxRoutes);
    const int out_stride = large ? kMoeLargeColBlock : kDownOut;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        if (nt < n_tiles) {
            const int c0 = 2 * q, c1 = c0 + 1;
            const int col0 = nt * 8 + c0, col1 = col0 + 1;
            const float w0 = (col0 < nr) ? s_wgt[col0] : 0.0f;
            const float w1 = (col1 < nr) ? s_wgt[col1] : 0.0f;
            ebuf[c0 * 20 + rowg] = accA[nt][0] * w0;
            ebuf[c1 * 20 + rowg] = accA[nt][1] * w1;
            ebuf[c0 * 20 + rowg + 8] = accA[nt][2] * w0;
            ebuf[c1 * 20 + rowg + 8] = accA[nt][3] * w1;
            __syncwarp();
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int cc = it * 2 + rhalf;
                const int col = nt * 8 + cc;
                if (col < nr)
                    partial[size_t(s_dst[col]) * out_stride + tile0 + rloc] =
                        ebuf[cc * 20 + rloc];
            }
            __syncwarp();
            ebuf[c0 * 20 + rowg] = accB[nt][0] * w0;
            ebuf[c1 * 20 + rowg] = accB[nt][1] * w1;
            ebuf[c0 * 20 + rowg + 8] = accB[nt][2] * w0;
            ebuf[c1 * 20 + rowg + 8] = accB[nt][3] * w1;
            __syncwarp();
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int cc = it * 2 + rhalf;
                const int col = nt * 8 + cc;
                if (col < nr)
                    partial[size_t(s_dst[col]) * out_stride + tile1 + rloc] =
                        ebuf[cc * 20 + rloc];
            }
            __syncwarp();
        }
    }
}

constexpr bool i8_pf_qt_supported(int qt) {
    return qt == GQ_Q2_0 || qt == GQ_Q2_K || qt == GQ_Q3_K || qt == GQ_Q5_K;
}

// ---------------------------------------------------------------------------
// Decode scalar dot helpers (one 256-element superblock per call)
// ---------------------------------------------------------------------------
template <int QT, int R>
__device__ __forceinline__ void decode_dot_256(const uint8_t* __restrict__ blk,
                                               const float* __restrict__ sx, int nrc,
                                               int lane, float (&acc)[R],
                                               float* __restrict__ stab) {
    if constexpr (QT == GQ_Q2_0) {
        const int sh = 2 * (lane & 3);
        const int l22 = lane >> 2;
        #pragma unroll 2
        for (int qb = 0; qb < 4; ++qb) {
            const uint8_t* bp = blk + qb * 18;
            const float d = half_bits_to_float(ld_cs_u16(bp));
            const uint32_t q0 = ld_cs_u8(bp + 2 + l22);
            const uint32_t q1 = ld_cs_u8(bp + 2 + 8 + l22);
            const float w0 = float(int((q0 >> sh) & 3u) - 1) * d;
            const float w1 = float(int((q1 >> sh) & 3u) - 1) * d;
            const float* xp = sx + lane + (qb * 2) * 32;
            #pragma unroll
            for (int t = 0; t < R; ++t) {
                if (R <= 2 || t < nrc) {
                    acc[t] = fmaf(w0, xp[t * 256], acc[t]);
                    acc[t] = fmaf(w1, xp[t * 256 + 32], acc[t]);
                }
            }
        }
    } else if constexpr (QT == GQ_Q2_K) {
        const uint32_t dd = ld_cs_u32(blk + 80);
        const float d = half_bits_to_float(dd & 0xFFFFu);
        const float dmin = half_bits_to_float(dd >> 16);
        const uint32_t q0 = ld_cs_u8(blk + 16 + lane);
        const uint32_t q1 = ld_cs_u8(blk + 48 + lane);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (lane < 16) {
            const int h = lane & 1, s32 = lane >> 1;
            const int c128 = s32 >> 2, j = s32 & 3;
            const int sb = c128 * 8 + j * 2 + h;
            const uint32_t scb = ld_cs_u8(blk + sb);
            stab[2 * lane] = d * float(scb & 15u);
            stab[2 * lane + 1] = -(dmin * float(scb >> 4));
        }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        const int h = lane >> 4;
        #pragma unroll
        for (int s32 = 0; s32 < 8; ++s32) {
            const uint32_t qb = (s32 < 4) ? q0 : q1;
            const int j = s32 & 3;
            const int qv = int(qb >> (2 * j)) & 3;
            const float2 sm = *reinterpret_cast<const float2*>(&stab[2 * (2 * s32 + h)]);
            const float w = fmaf(sm.x, float(qv), sm.y);
            const float* xp = sx + lane + s32 * 32;
            #pragma unroll
            for (int t = 0; t < R; ++t)
                if (R <= 2 || t < nrc) acc[t] = fmaf(w, xp[t * 256], acc[t]);
        }
    } else if constexpr (QT == GQ_Q3_K) {
        const uint32_t hm = ld_cs_u8(blk + lane);
        const uint32_t q0 = ld_cs_u8(blk + 32 + lane);
        const uint32_t q1 = ld_cs_u8(blk + 64 + lane);
        const int h = lane >> 4;
        uint32_t sb1p = ld_cs_u8(blk + 96 + h);
        sb1p |= ld_cs_u8(blk + 98 + h) << 8;
        sb1p |= ld_cs_u8(blk + 100 + h) << 16;
        sb1p |= ld_cs_u8(blk + 102 + h) << 24;
        uint32_t sb2p = ld_cs_u8(blk + 104 + h);
        sb2p |= ld_cs_u8(blk + 106 + h) << 8;
        // Keep the packed scale bytes in 2 regs (prevent NVVM from folding
        // the unrolled extracts back to 6 live byte regs and spilling).
        asm volatile("" : "+r"(sb1p), "+r"(sb2p));
        const float dall = half_bits_to_float(ld_cs_u16(blk + 108));
        #pragma unroll
        for (int s32 = 0; s32 < 8; ++s32) {
            const uint32_t qb = (s32 < 4) ? q0 : q1;
            const int j = s32 & 3;
            const int qv = int(qb >> (2 * j)) & 3;
            const int hi = ((hm >> s32) & 1u) ? 0 : -4;
            const int nib = int(sb1p >> (8 * j + ((s32 < 4) ? 0 : 4))) & 15;
            const int hi2 = int(sb2p >> (8 * (s32 & 1) + 2 * (s32 >> 1))) & 3;
            const float fsc = dall * float((nib | (hi2 << 4)) - 32);
            const float w = fsc * float(qv + hi);
            const float* xp = sx + lane + s32 * 32;
            #pragma unroll
            for (int t = 0; t < R; ++t)
                if (R <= 2 || t < nrc) acc[t] = fmaf(w, xp[t * 256], acc[t]);
        }
    } else if constexpr (QT == GQ_Q4_K) {
        const uint32_t dd = ld_cs_u32(blk);
        const float d = half_bits_to_float(dd & 0xFFFFu);
        const float dmin = half_bits_to_float(dd >> 16);
        uint32_t qb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) qb[j] = ld_cs_u8(blk + 16 + j * 32 + lane);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (lane < 8) {
            const int idx = lane;
            uint32_t sc, m;
            if (idx < 4) {
                sc = ld_cs_u8(blk + 4 + idx) & 63u;
                m = ld_cs_u8(blk + 8 + idx) & 63u;
            } else {
                const uint32_t a = ld_cs_u8(blk + 8 + idx);
                const uint32_t b = ld_cs_u8(blk + idx);
                const uint32_t c = ld_cs_u8(blk + 4 + idx);
                sc = (a & 15u) | ((b >> 6) << 4);
                m = (a >> 4) | ((c >> 6) << 4);
            }
            stab[2 * idx] = d * float(sc);
            stab[2 * idx + 1] = -(dmin * float(m));
        }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        #pragma unroll
        for (int s32 = 0; s32 < 8; ++s32) {
            const uint32_t b = qb[s32 >> 1];
            const uint32_t nib = (s32 & 1) ? (b >> 4) : (b & 15u);
            const float2 sm = *reinterpret_cast<const float2*>(&stab[2 * s32]);
            const float w = fmaf(sm.x, float(nib), sm.y);
            const float* xp = sx + lane + s32 * 32;
            #pragma unroll
            for (int t = 0; t < R; ++t)
                if (R <= 2 || t < nrc) acc[t] = fmaf(w, xp[t * 256], acc[t]);
        }
    } else {
        static_assert(QT == GQ_Q5_K, "decode_dot_256: bad quant type");
        const uint32_t dd = ld_cs_u32(blk);
        const float d = half_bits_to_float(dd & 0xFFFFu);
        const float dmin = half_bits_to_float(dd >> 16);
        const uint32_t qhl = ld_cs_u8(blk + 16 + lane);
        uint32_t qlb[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) qlb[j] = ld_cs_u8(blk + 48 + j * 32 + lane);
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        if (lane < 8) {
            const int idx = lane;
            uint32_t sc, m;
            if (idx < 4) {
                sc = ld_cs_u8(blk + 4 + idx) & 63u;
                m = ld_cs_u8(blk + 8 + idx) & 63u;
            } else {
                const uint32_t a = ld_cs_u8(blk + 8 + idx);
                const uint32_t b = ld_cs_u8(blk + idx);
                const uint32_t c = ld_cs_u8(blk + 4 + idx);
                sc = (a & 15u) | ((b >> 6) << 4);
                m = (a >> 4) | ((c >> 6) << 4);
            }
            stab[2 * idx] = d * float(sc);
            stab[2 * idx + 1] = -(dmin * float(m));
        }
        asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
        #pragma unroll
        for (int s32 = 0; s32 < 8; ++s32) {
            const uint32_t b = qlb[s32 >> 1];
            const uint32_t nib = (s32 & 1) ? (b >> 4) : (b & 15u);
            const uint32_t hv = ((qhl >> s32) & 1u) << 4;
            const float2 sm = *reinterpret_cast<const float2*>(&stab[2 * s32]);
            const float w = fmaf(sm.x, float(nib | hv), sm.y);
            const float* xp = sx + lane + s32 * 32;
            #pragma unroll
            for (int t = 0; t < R; ++t)
                if (R <= 2 || t < nrc) acc[t] = fmaf(w, xp[t * 256], acc[t]);
        }
    }
}

// ---------------------------------------------------------------------------
// Decode kernels
// ---------------------------------------------------------------------------
template <int GQT, int UQT, int R>
__device__ __forceinline__ void decode_gu_chunk(
    const uint8_t* __restrict__ gbase, const uint8_t* __restrict__ ubase,
    const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int* __restrict__ s_tok, const int* __restrict__ s_orig, float (*sx)[256],
    float* __restrict__ stab, int nrc, int o_base, int tid, int lane) {
    constexpr int kSegG = QTraits<GQT>::kSegBytes;
    constexpr int kSegU = QTraits<UQT>::kSegBytes;
    constexpr int kRowBytesG = QTraits<GQT>::kRowBytes2048;
    constexpr int kRowBytesU = QTraits<UQT>::kRowBytes2048;
    float accg[kDecPairsPerWarp][R];
    float accu[kDecPairsPerWarp][R];
    #pragma unroll
    for (int rr = 0; rr < kDecPairsPerWarp; ++rr)
        #pragma unroll
        for (int t = 0; t < R; ++t) {
            accg[rr][t] = 0.0f;
            accu[rr][t] = 0.0f;
        }
    #pragma unroll 1
    for (int kb = 0; kb < 8; ++kb) {
        for (int idx = tid; idx < nrc * 64; idx += 128) {
            const int rt = idx >> 6, c = idx & 63;
            const float4 v = *reinterpret_cast<const float4*>(
                x_dev + size_t(s_tok[rt]) * 2048 + kb * 256 + c * 4);
            *reinterpret_cast<float4*>(&sx[rt][c * 4]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < kDecPairsPerWarp; ++rr) {
            const int o = o_base + rr;
            const uint8_t* gb = gbase + size_t(o) * kRowBytesG + kb * kSegG;
            const uint8_t* ub = ubase + size_t(o) * kRowBytesU + kb * kSegU;
            decode_dot_256<GQT, R>(gb, &sx[0][0], nrc, lane, accg[rr], stab);
            decode_dot_256<UQT, R>(ub, &sx[0][0], nrc, lane, accu[rr], stab);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < kDecPairsPerWarp; ++rr) {
        const int o = o_base + rr;
        #pragma unroll
        for (int t = 0; t < R; ++t) {
            if (R <= 2 || t < nrc) {
                float gv = accg[rr][t];
                float uv = accu[rr][t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    gv += __shfl_xor_sync(0xffffffffu, gv, off);
                    uv += __shfl_xor_sync(0xffffffffu, uv, off);
                }
                if (lane == 0) {
                    const float h = silu_mul(gv, uv);
                    y_inter[size_t(s_orig[t]) * kGateOut + o] = h;
                }
            }
        }
    }
}

template <int GQT, int UQT>
constexpr int kDecGuMinBlocks = (GQT == UQT) ? 6 : 5;

template <int GQT, int UQT>
__global__ void __launch_bounds__(128, kDecGuMinBlocks<GQT, UQT>)
moe_gguf_dec_gu_kernel(
    GgufMoeSnapshot W, const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_token, const int32_t* __restrict__ route_orig) {
    __shared__ __align__(16) float sx[kRtileDec][256];
    __shared__ float stab[kDecWarps][32];
    __shared__ int s_tok[kRtileDec], s_orig[kRtileDec];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = ge - gb;
    if (nr <= 0) return;
    const int slot = group_slot[g];
    const uint8_t* gbase = W.gate + size_t(slot) * W.gate_stride;
    const uint8_t* ubase = W.up + size_t(slot) * W.up_stride;
    const int o_base =
        int(blockIdx.x) * (kDecWarps * kDecPairsPerWarp) + warp * kDecPairsPerWarp;
    float* my_stab = stab[warp];
    for (int rc = 0; rc < nr; rc += kRtileDec) {
        const int nrc = min(kRtileDec, nr - rc);
        __syncthreads();
        if (tid < kRtileDec) {
            if (tid < nrc) {
                const int rk = group_routes[gb + rc + tid];
                s_tok[tid] = route_token[rk];
                s_orig[tid] = route_orig[rk];
            } else {
                s_tok[tid] = 0;
                s_orig[tid] = 0;
            }
        }
        __syncthreads();
        if (nrc == 1)
            decode_gu_chunk<GQT, UQT, 1>(gbase, ubase, x_dev, y_inter, s_tok, s_orig,
                                         sx, my_stab, nrc, o_base, tid, lane);
        else if (nrc == 2)
            decode_gu_chunk<GQT, UQT, 2>(gbase, ubase, x_dev, y_inter, s_tok, s_orig,
                                         sx, my_stab, nrc, o_base, tid, lane);
        else if (nrc <= 4)
            decode_gu_chunk<GQT, UQT, 4>(gbase, ubase, x_dev, y_inter, s_tok, s_orig,
                                         sx, my_stab, nrc, o_base, tid, lane);
        else
            decode_gu_chunk<GQT, UQT, 8>(gbase, ubase, x_dev, y_inter, s_tok, s_orig,
                                         sx, my_stab, nrc, o_base, tid, lane);
    }
}

template <int QDT, int R>
__device__ __forceinline__ void decode_dn_chunk(
    const uint8_t* __restrict__ dbase, const float* __restrict__ y_in,
    float* __restrict__ partial, const int* __restrict__ s_in,
    const int* __restrict__ s_dst, const float* __restrict__ s_wgt,
    float (*sy)[256], float* __restrict__ stab, int nrc, int o_base, int tid,
    int lane) {
    constexpr int kSeg = QTraits<QDT>::kSegBytes;
    constexpr int kRowBytes = QTraits<QDT>::kRowBytes512;
    float acc[kDecRowsPerWarp][R];
    #pragma unroll
    for (int rr = 0; rr < kDecRowsPerWarp; ++rr)
        #pragma unroll
        for (int t = 0; t < R; ++t) acc[rr][t] = 0.0f;
    #pragma unroll 1
    for (int kb = 0; kb < 2; ++kb) {
        for (int idx = tid; idx < nrc * 64; idx += 128) {
            const int rt = idx >> 6, c = idx & 63;
            const float4 v = *reinterpret_cast<const float4*>(
                y_in + size_t(s_in[rt]) * 512 + kb * 256 + c * 4);
            *reinterpret_cast<float4*>(&sy[rt][c * 4]) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int rr = 0; rr < kDecRowsPerWarp; ++rr) {
            const int o = o_base + rr;
            const uint8_t* db = dbase + size_t(o) * kRowBytes + kb * kSeg;
            decode_dot_256<QDT, R>(db, &sy[0][0], nrc, lane, acc[rr], stab);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < kDecRowsPerWarp; ++rr) {
        const int o = o_base + rr;
        #pragma unroll
        for (int t = 0; t < R; ++t) {
            if (R <= 2 || t < nrc) {
                float v = acc[rr][t];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0)
                    partial[size_t(s_dst[t]) * kDownOut + o] = v * s_wgt[t];
            }
        }
    }
}

template <int QDT>
__global__ void __launch_bounds__(128, 6) moe_gguf_dec_dn_kernel(
    GgufMoeSnapshot W, const float* __restrict__ y_in, float* __restrict__ partial,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_orig, const float* __restrict__ route_weight) {
    __shared__ __align__(16) float sy[kRtileDec][256];
    __shared__ float stab[kDecWarps][32];
    __shared__ int s_in[kRtileDec], s_dst[kRtileDec];
    __shared__ float s_wgt[kRtileDec];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = ge - gb;
    if (nr <= 0) return;
    const int slot = group_slot[g];
    const uint8_t* dbase = W.down + size_t(slot) * W.down_stride;
    const int o_base =
        int(blockIdx.x) * (kDecWarps * kDecRowsPerWarp) + warp * kDecRowsPerWarp;
    float* my_stab = stab[warp];
    for (int rc = 0; rc < nr; rc += kRtileDec) {
        const int nrc = min(kRtileDec, nr - rc);
        __syncthreads();
        if (tid < kRtileDec) {
            if (tid < nrc) {
                const int rk = group_routes[gb + rc + tid];
                const int orig = route_orig[rk];
                s_in[tid] = orig;
                s_dst[tid] = orig;
                s_wgt[tid] = route_weight[rk];
            } else {
                s_in[tid] = 0;
                s_dst[tid] = 0;
                s_wgt[tid] = 0.0f;
            }
        }
        __syncthreads();
        if (nrc == 1)
            decode_dn_chunk<QDT, 1>(dbase, y_in, partial, s_in, s_dst, s_wgt, sy,
                                    my_stab, nrc, o_base, tid, lane);
        else if (nrc == 2)
            decode_dn_chunk<QDT, 2>(dbase, y_in, partial, s_in, s_dst, s_wgt, sy,
                                    my_stab, nrc, o_base, tid, lane);
        else if (nrc <= 4)
            decode_dn_chunk<QDT, 4>(dbase, y_in, partial, s_in, s_dst, s_wgt, sy,
                                    my_stab, nrc, o_base, tid, lane);
        else
            decode_dn_chunk<QDT, 8>(dbase, y_in, partial, s_in, s_dst, s_wgt, sy,
                                    my_stab, nrc, o_base, tid, lane);
    }
}

// ---------------------------------------------------------------------------
// Phase 8B (O1): L32 repacked GGUF decode kernels (Q2_0 / Q2_K / Q3_K / Q5_K).
//
// Every weight byte is read straight from the 128B-aligned L32 SoA planes
// (moe_gguf_layout.h): 16B-aligned uint4 qs/hmask loads (ld.global.cs), 4B/
// 2B-aligned cached meta loads (scales / d / dmin) shared across the 4-row
// warp tile. Each warp half (16 lanes) owns one 256-element superblock per
// row: half 0 = gate (gu) or even row (down), half 1 = up or odd row. The
// per-16-element arithmetic is IDENTICAL to the legacy staged kernel
// (PRMT 0x4B magic float decode, same FMA association and lane reduction), so
// outputs are bit-exact. Direct loads remove the shared staging / warp sync /
// PRMT realignment of raw misaligned 110B/84B/72B/176B blocks.
// ---------------------------------------------------------------------------
template <int QT>
constexpr bool dec_need_sum_v = (QT == GQ_Q2_K) || (QT == GQ_Q5_K);

template <bool NEED_SUM>
__device__ __forceinline__ void dec_load_x16(const float* __restrict__ xp,
                                             float (&xv)[16], float& xsum) {
    const float4 a0 = *reinterpret_cast<const float4*>(xp + 0);
    const float4 a1 = *reinterpret_cast<const float4*>(xp + 4);
    const float4 a2 = *reinterpret_cast<const float4*>(xp + 8);
    const float4 a3 = *reinterpret_cast<const float4*>(xp + 12);
    xv[0] = a0.x; xv[1] = a0.y; xv[2] = a0.z; xv[3] = a0.w;
    xv[4] = a1.x; xv[5] = a1.y; xv[6] = a1.z; xv[7] = a1.w;
    xv[8] = a2.x; xv[9] = a2.y; xv[10] = a2.z; xv[11] = a2.w;
    xv[12] = a3.x; xv[13] = a3.y; xv[14] = a3.z; xv[15] = a3.w;
    if constexpr (NEED_SUM) {
        const float s0 = ((a0.x + a0.y) + (a0.z + a0.w)) +
                         ((a1.x + a1.y) + (a1.z + a1.w));
        const float s1 = ((a2.x + a2.y) + (a2.z + a2.w)) +
                         ((a3.x + a3.y) + (a3.z + a3.w));
        xsum = s0 + s1;
    } else {
        xsum = 0.0f;
    }
}

constexpr int kDecFastRP = 4;  // row-pairs per warp per route pass (down)
constexpr int kDecGuRP = 4;    // gate/up rows per warp (W5A A/B: RP=2 regressed +2.9%)
constexpr int kDecFastRMax = 4;
constexpr int kDecSxStride = 20;                // floats per l16 slice
constexpr int kDecSxRoute = 16 * kDecSxStride;  // 320 floats per route

struct LFields {
    uint4 a, b;
    uint32_t m0, m1, m2, m3;
};

// Per-lane induction pointers into the L32 planes for the warp's p=0 row.
// K only affects the plane base offsets; the kb strides are qs_kb..d_kb
// (same for K=2/8), so one `advance` works for both geometries.
template <int QT> struct L32Ptrs {
    const uint8_t* qs;
    const uint8_t* hm;
    const uint8_t* sc;
    const uint8_t* sc_sw;
    const uint8_t* dd;
    const uint8_t* d;
};

template <int QT, int K>
__device__ __forceinline__ L32Ptrs<QT> dec_make_ptrs(const uint8_t* __restrict__ tile,
                                                      int base_row, int l16) {
    using LT = L32T<QT, K>;
    L32Ptrs<QT> p{};
    const int cc = l16 >> 3;
    if constexpr (QT == GQ_Q3_K) {
        p.qs = tile + LT::qs_off + base_row * 64 + ((l16 & 1) + 2 * cc) * 16;
        p.hm = tile + LT::hm_off + base_row * 32 + (l16 & 1) * 16;
        const uint8_t* sc = tile + LT::sc_off + base_row * 12;
        p.sc = sc;
        p.sc_sw = sc + (((l16 >> 2) & 1) * 4);
        p.d = tile + LT::d_off + base_row * 2;
    } else if constexpr (QT == GQ_Q2_K) {
        p.qs = tile + LT::qs_off + base_row * 64 + ((l16 & 1) + 2 * cc) * 16;
        p.sc = tile + LT::sc_off + base_row * 16 + l16;
        p.dd = tile + LT::dd_off + base_row * 4;
    } else if constexpr (QT == GQ_Q2_0) {
        const int sb = l16 >> 2, g = l16 & 3;
        p.qs = tile + LT::qs_off + base_row * 64 + sb * 16 + g * 4;
        p.d = tile + LT::d_off + base_row * 8 + sb * 2;
    } else {
        static_assert(QT == GQ_Q5_K, "dec_make_ptrs: bad quant type");
        const int h16 = l16 & 1;
        const int cq = 2 * (l16 >> 2) + h16;
        p.qs = tile + LT::qs_off + base_row * 128 + cq * 16;
        p.hm = tile + LT::hm_off + base_row * 32 + h16 * 16;
        p.sc = tile + LT::sc_off + base_row * 12;
        p.dd = tile + LT::dd_off + base_row * 4;
    }
    return p;
}

template <int QT>
__device__ __forceinline__ void dec_advance_ptrs(L32Ptrs<QT>& p) {
    using L = L32Q<QT>;
    p.qs += 32 * L::kQs;
    p.hm += 32 * L::kHm;
    p.sc += 32 * L::kSc;
    p.sc_sw += 32 * L::kSc;
    p.dd += 32 * L::kDd;
    p.d += 32 * L::kD;
}

// Load the block for row offset `p * ROW_STRIDE` (p compile-time unrolled ->
// immediate offsets, zero per-p address arithmetic).
template <int QT, int ROW_STRIDE>
__device__ __forceinline__ void dec_load_fields_row(const L32Ptrs<QT>& __restrict__ ptrs,
                                                    int p, LFields& f) {
    if constexpr (QT == GQ_Q3_K) {
        f.a = __ldcs(reinterpret_cast<const uint4*>(ptrs.qs + p * ROW_STRIDE * 64));
        f.b = __ldcs(reinterpret_cast<const uint4*>(ptrs.hm + p * ROW_STRIDE * 32));
        f.m0 = *reinterpret_cast<const uint32_t*>(ptrs.sc_sw + p * ROW_STRIDE * 12);
        f.m1 = *reinterpret_cast<const uint32_t*>(ptrs.sc + p * ROW_STRIDE * 12 + 8);
        f.m2 = *reinterpret_cast<const uint16_t*>(ptrs.d + p * ROW_STRIDE * 2);
        f.m3 = 0;
    } else if constexpr (QT == GQ_Q2_K) {
        f.a = __ldcs(reinterpret_cast<const uint4*>(ptrs.qs + p * ROW_STRIDE * 64));
        f.m0 = *reinterpret_cast<const uint8_t*>(ptrs.sc + p * ROW_STRIDE * 16);
        f.m1 = *reinterpret_cast<const uint32_t*>(ptrs.dd + p * ROW_STRIDE * 4);
        f.b = make_uint4(0, 0, 0, 0);
        f.m2 = 0;
        f.m3 = 0;
    } else if constexpr (QT == GQ_Q2_0) {
        f.m0 = __ldcs(reinterpret_cast<const uint32_t*>(ptrs.qs + p * ROW_STRIDE * 64));
        f.m1 = *reinterpret_cast<const uint16_t*>(ptrs.d + p * ROW_STRIDE * 8);
        f.a = make_uint4(0, 0, 0, 0);
        f.b = make_uint4(0, 0, 0, 0);
        f.m2 = 0;
        f.m3 = 0;
    } else {
        static_assert(QT == GQ_Q5_K, "dec_load_fields_row: bad quant type");
        f.a = __ldcs(reinterpret_cast<const uint4*>(ptrs.qs + p * ROW_STRIDE * 128));
        f.b = __ldcs(reinterpret_cast<const uint4*>(ptrs.hm + p * ROW_STRIDE * 32));
        const uint8_t* scp = ptrs.sc + p * ROW_STRIDE * 12;
        f.m0 = *reinterpret_cast<const uint32_t*>(scp);
        f.m1 = *reinterpret_cast<const uint32_t*>(scp + 4);
        f.m2 = *reinterpret_cast<const uint32_t*>(scp + 8);
        f.m3 = *reinterpret_cast<const uint32_t*>(ptrs.dd + p * ROW_STRIDE * 4);
    }
}

template <int QT, int K, int ROW_STRIDE>
__device__ __forceinline__ void dec_load_fields_l32(const uint8_t* __restrict__ tile,
                                                    int kb, int base_row, int l16,
                                                    LFields& f) {
    (void)kb;
    L32Ptrs<QT> p = dec_make_ptrs<QT, K>(tile, base_row, l16);
    dec_load_fields_row<QT, ROW_STRIDE>(p, 0, f);
}

template <int QT, int K>
__device__ __forceinline__ void dec_dot_fields_l32(const LFields& f, int l16,
                                                   const float (&xv)[16], float xsum,
                                                   float& acc) {
    const int cc = l16 >> 3;
    if constexpr (QT == GQ_Q3_K) {
        const uint4 qs4 = f.a, hm4 = f.b;
        const uint32_t sw = f.m0, sc2 = f.m1;
        const float dall = half_bits_to_float(f.m2);
        const int qshift = 2 * ((l16 >> 1) & 3);
        const int nibshift = 8 * (l16 & 3) + 4 * cc;
        const int hi2shift = 8 * (2 * ((l16 >> 1) & 1) + (l16 & 1)) + 2 * (l16 >> 2);
        const uint32_t hrot = uint32_t((l16 >> 1) + 30) & 31u;
        uint32_t q4[4];
        q4[0] = ((qs4.x >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.x, hm4.x, hrot) & 0x04040404u);
        q4[1] = ((qs4.y >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.y, hm4.y, hrot) & 0x04040404u);
        q4[2] = ((qs4.z >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.z, hm4.z, hrot) & 0x04040404u);
        q4[3] = ((qs4.w >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.w, hm4.w, hrot) & 0x04040404u);
        const uint32_t nib = (sw >> nibshift) & 15u;
        const uint32_t hi2 = (sc2 >> hi2shift) & 3u;
        const float fsc = dall * float(int(nib | (hi2 << 4)) - 32);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[0], 0x0000004Bu, 0x4650u + bi);
            t0 = fmaf(__uint_as_float(mq) - 8388612.0f, xv[bi], t0);
        }
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[1], 0x0000004Bu, 0x4650u + bi);
            t1 = fmaf(__uint_as_float(mq) - 8388612.0f, xv[4 + bi], t1);
        }
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[2], 0x0000004Bu, 0x4650u + bi);
            t2 = fmaf(__uint_as_float(mq) - 8388612.0f, xv[8 + bi], t2);
        }
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[3], 0x0000004Bu, 0x4650u + bi);
            t3 = fmaf(__uint_as_float(mq) - 8388612.0f, xv[12 + bi], t3);
        }
        const float tt = (t0 + t1) + (t2 + t3);
        acc = fmaf(fsc, tt, acc);
    } else if constexpr (QT == GQ_Q2_K) {
        const uint4 qs4 = f.a;
        const uint32_t scb = f.m0, dd = f.m1;
        const uint32_t sc = uint32_t(scb & 15u);
        const uint32_t mn = uint32_t(scb >> 4);
        const float d = half_bits_to_float(dd & 0xFFFFu);
        const float dmin = half_bits_to_float(dd >> 16);
        const float scalef = d * float(int(sc));
        const float minoff = -(dmin * float(int(mn)));
        const int qshift = 2 * ((l16 >> 1) & 3);
        const uint32_t q4[4] = {(qs4.x >> qshift) & 0x03030303u,
                                (qs4.y >> qshift) & 0x03030303u,
                                (qs4.z >> qshift) & 0x03030303u,
                                (qs4.w >> qshift) & 0x03030303u};
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[0], 0x0000004Bu, 0x4650u + bi);
            t0 = fmaf(__uint_as_float(mq) - 8388608.0f, xv[bi], t0);
        }
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[1], 0x0000004Bu, 0x4650u + bi);
            t1 = fmaf(__uint_as_float(mq) - 8388608.0f, xv[4 + bi], t1);
        }
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[2], 0x0000004Bu, 0x4650u + bi);
            t2 = fmaf(__uint_as_float(mq) - 8388608.0f, xv[8 + bi], t2);
        }
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            const uint32_t mq = __byte_perm(q4[3], 0x0000004Bu, 0x4650u + bi);
            t3 = fmaf(__uint_as_float(mq) - 8388608.0f, xv[12 + bi], t3);
        }
        const float tt = (t0 + t1) + (t2 + t3);
        acc = fmaf(scalef, tt, acc);
        acc = fmaf(minoff, xsum, acc);
    } else if constexpr (QT == GQ_Q2_0) {
        const uint32_t qw = f.m0;
        const float d = half_bits_to_float(f.m1);
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Spread 4 x 2-bit fields to bytes [v0, v1, v2, v3] with two
            // nibble multiplies (no carry into the kept 2-bit lanes).
            const uint32_t lo = (qw >> (8 * j)) & 0xFu;
            const uint32_t hi = (qw >> (8 * j + 4)) & 0xFu;
            const uint32_t sp =
                (((lo * 0x41u) | (hi * 0x410000u)) & 0x03030303u);
            const float q0 =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4650u)) - 8388609.0f;
            const float q1 =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4651u)) - 8388609.0f;
            const float q2 =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4652u)) - 8388609.0f;
            const float q3 =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4653u)) - 8388609.0f;
            t0 = fmaf(q0, xv[4 * j + 0], t0);
            t1 = fmaf(q1, xv[4 * j + 1], t1);
            t2 = fmaf(q2, xv[4 * j + 2], t2);
            t3 = fmaf(q3, xv[4 * j + 3], t3);
        }
        const float tt = (t0 + t1) + (t2 + t3);
        acc = fmaf(d, tt, acc);
    } else {
        static_assert(QT == GQ_Q5_K, "dec_dot_fields_l32: bad quant type");
        const uint4 ql4 = f.a, qh4 = f.b;
        const int sb32 = l16 >> 1;
        uint32_t scv, mv;
        if (sb32 < 4) {
            scv = (f.m0 >> (8 * sb32)) & 63u;
            mv = (f.m1 >> (8 * sb32)) & 63u;
        } else {
            const uint32_t s4 = uint32_t(sb32 - 4);
            const uint32_t a = (f.m2 >> (8 * s4)) & 0xFFu;
            const uint32_t b = (f.m0 >> (8 * s4)) & 0xFFu;
            const uint32_t c = (f.m1 >> (8 * s4)) & 0xFFu;
            scv = (a & 15u) | ((b >> 6) << 4);
            mv = (a >> 4) | ((c >> 6) << 4);
        }
        const uint32_t dd = f.m3;
        const float d = half_bits_to_float(dd & 0xFFFFu);
        const float dmin = half_bits_to_float(dd >> 16);
        const float scalef = d * float(int(scv));
        const float minoff = -(dmin * float(int(mv)));
        const uint32_t nsh = 4u * uint32_t(sb32 & 1);
        const uint32_t hsh = uint32_t(sb32);
        const uint32_t qla[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
        const uint32_t qha[4] = {qh4.x, qh4.y, qh4.z, qh4.w};
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qw = ((qla[j] >> nsh) & 0x0F0F0F0Fu) |
                                (((qha[j] >> hsh) & 0x01010101u) << 4);
            const float q0 =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4650u)) - 8388608.0f;
            const float q1 =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4651u)) - 8388608.0f;
            const float q2 =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4652u)) - 8388608.0f;
            const float q3 =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4653u)) - 8388608.0f;
            t0 = fmaf(q0, xv[4 * j + 0], t0);
            t1 = fmaf(q1, xv[4 * j + 1], t1);
            t2 = fmaf(q2, xv[4 * j + 2], t2);
            t3 = fmaf(q3, xv[4 * j + 3], t3);
        }
        const float tt = (t0 + t1) + (t2 + t3);
        acc = fmaf(scalef, tt, acc);
        acc = fmaf(minoff, xsum, acc);
    }
}

template <int QT, int K>
__device__ __forceinline__ void dec_apply_l32(const uint8_t* __restrict__ tile, int kb,
                                              int row, int l16, const float (&xv)[16],
                                              float xsum, float& acc) {
    LFields f;
    dec_load_fields_l32<QT, K>(tile, kb, row, l16, f);
    dec_dot_fields_l32<QT, K>(f, l16, xv, xsum, acc);
}

// ---- gate/up decode (4 row pairs per warp) ----
template <int GQT, int UQT>
__device__ __forceinline__ void dec_gu_route_l32(
    const uint8_t* __restrict__ gate_e, const uint8_t* __restrict__ up_e,
    const float* __restrict__ x_dev, float* __restrict__ y_inter, int o_base, int tok,
    int orig, int lane) {
    using GT = L32T<GQT, 8>;
    using UT = L32T<UQT, 8>;
    constexpr bool need_sum = dec_need_sum_v<GQT> || dec_need_sum_v<UQT>;
    const int l16 = lane & 15, half = lane >> 4;
    const int tile_i = o_base >> 5;
    const int r0 = o_base & 31;
    const uint8_t* gtile = gate_e + size_t(tile_i) * GT::tile_bytes;
    const uint8_t* utile = up_e + size_t(tile_i) * UT::tile_bytes;
    float acc[kDecGuRP];
#pragma unroll
    for (int p = 0; p < kDecGuRP; ++p) acc[p] = 0.0f;
    if constexpr (GQT == UQT) {
        const uint8_t* tp = half ? utile : gtile;
        L32Ptrs<GQT> ptrs = dec_make_ptrs<GQT, 8>(tp, r0, l16);
        const float* xp = x_dev + size_t(tok) * kHidden + 16 * l16;
        #pragma unroll 1
        for (int kb = 0; kb < 8; ++kb) {
            if constexpr (GQT == GQ_Q3_K) {
                if ((lane & 15) == 0 && kb < 7) {
                    // L2 + L1 prefetch next kb's 4-row qs/hm tile (immediate
                    // offsets from the live plane pointers -> no extra regs).
                    asm volatile("prefetch.global.L2 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+1024];" :: "l"(ptrs.hm));
                    asm volatile("prefetch.global.L1 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+1024];" :: "l"(ptrs.hm));
                }
                if ((lane & 15) == 0 && kb < 5) {
                    // W5A: 3-kb-ahead L2 prefetch to cover DRAM latency.
                    asm volatile("prefetch.global.L2 [%0+6144];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+6272];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+3072];" :: "l"(ptrs.hm));
                }
            } else if constexpr (GQT == GQ_Q2_K) {
                if ((lane & 15) == 0 && kb < 7) {
                    asm volatile("prefetch.global.L2 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+512];" :: "l"(ptrs.sc));
                    asm volatile("prefetch.global.L1 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+512];" :: "l"(ptrs.sc));
                }
            }
            float xv[16];
            float xsum;
            dec_load_x16<need_sum>(xp + kb * 256, xv, xsum);
            LFields lf[kDecGuRP];
            #pragma unroll
            for (int p = 0; p < kDecGuRP; ++p)
                dec_load_fields_row<GQT, 1>(ptrs, p, lf[p]);
            #pragma unroll
            for (int p = 0; p < kDecGuRP; ++p)
                dec_dot_fields_l32<GQT, 8>(lf[p], l16, xv, xsum, acc[p]);
            dec_advance_ptrs<GQT>(ptrs);
        }
    } else {
        L32Ptrs<GQT> gpts = dec_make_ptrs<GQT, 8>(gtile, r0, l16);
        L32Ptrs<UQT> upts = dec_make_ptrs<UQT, 8>(utile, r0, l16);
        #pragma unroll 1
        for (int kb = 0; kb < 8; ++kb) {
            float xv[16];
            float xsum;
            dec_load_x16<need_sum>(x_dev + size_t(tok) * kHidden + kb * 256 + 16 * l16,
                                   xv, xsum);
            #pragma unroll
            for (int p = 0; p < kDecGuRP; ++p) {
                LFields f;
                if (half == 0) {
                    dec_load_fields_row<GQT, 1>(gpts, p, f);
                    dec_dot_fields_l32<GQT, 8>(f, l16, xv, xsum, acc[p]);
                } else {
                    dec_load_fields_row<UQT, 1>(upts, p, f);
                    dec_dot_fields_l32<UQT, 8>(f, l16, xv, xsum, acc[p]);
                }
            }
            dec_advance_ptrs<GQT>(gpts);
            dec_advance_ptrs<UQT>(upts);
        }
    }
    #pragma unroll
    for (int p = 0; p < kDecGuRP; ++p) {
        float v = acc[p];
        #pragma unroll
        for (int off = 1; off <= 8; off <<= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        const float u = __shfl_xor_sync(0xffffffffu, v, 16);
        if (lane == 0) y_inter[size_t(orig) * kGateOut + o_base + p] = silu_mul(v, u);
    }
}

// Decode-once weight helpers for the rare multi-route path (nrc = 2..4):
// decode the lane's block to exact integer-valued floats ONCE, then dot the
// same weights against each route's x. Same FMA grouping/order as the fused
// path, so every route's accumulation is bit-identical.
template <int QT, int K>
__device__ __forceinline__ void dec_decode_weights_l32(const LFields& f, int l16,
                                                       float (&wv)[16], float& fsc,
                                                       float& minoff) {
    const int cc = l16 >> 3;
    if constexpr (QT == GQ_Q3_K) {
        const uint4 qs4 = f.a, hm4 = f.b;
        const int qshift = 2 * ((l16 >> 1) & 3);
        const int nibshift = 8 * (l16 & 3) + 4 * cc;
        const int hi2shift = 8 * (2 * ((l16 >> 1) & 1) + (l16 & 1)) + 2 * (l16 >> 2);
        const uint32_t hrot = uint32_t((l16 >> 1) + 30) & 31u;
        uint32_t q4[4];
        q4[0] = ((qs4.x >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.x, hm4.x, hrot) & 0x04040404u);
        q4[1] = ((qs4.y >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.y, hm4.y, hrot) & 0x04040404u);
        q4[2] = ((qs4.z >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.z, hm4.z, hrot) & 0x04040404u);
        q4[3] = ((qs4.w >> qshift) & 0x03030303u) |
                (__funnelshift_r(hm4.w, hm4.w, hrot) & 0x04040404u);
        const uint32_t nib = (f.m0 >> nibshift) & 15u;
        const uint32_t hi2 = (f.m1 >> hi2shift) & 3u;
        const float dall = half_bits_to_float(f.m2);
        fsc = dall * float(int(nib | (hi2 << 4)) - 32);
        minoff = 0.0f;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t mq = __byte_perm(q4[w], 0x0000004Bu, 0x4650u + bi);
                wv[4 * w + bi] = __uint_as_float(mq) - 8388612.0f;
            }
        }
    } else if constexpr (QT == GQ_Q2_K) {
        const uint4 qs4 = f.a;
        const uint32_t scb = f.m0, dd = f.m1;
        const uint32_t sc = uint32_t(scb & 15u);
        const uint32_t mn = uint32_t(scb >> 4);
        const float d = half_bits_to_float(dd & 0xFFFFu);
        const float dmin = half_bits_to_float(dd >> 16);
        fsc = d * float(int(sc));
        minoff = -(dmin * float(int(mn)));
        const int qshift = 2 * ((l16 >> 1) & 3);
        const uint32_t q4[4] = {(qs4.x >> qshift) & 0x03030303u,
                                (qs4.y >> qshift) & 0x03030303u,
                                (qs4.z >> qshift) & 0x03030303u,
                                (qs4.w >> qshift) & 0x03030303u};
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            #pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                const uint32_t mq = __byte_perm(q4[w], 0x0000004Bu, 0x4650u + bi);
                wv[4 * w + bi] = __uint_as_float(mq) - 8388608.0f;
            }
        }
    } else if constexpr (QT == GQ_Q2_0) {
        const uint32_t qw = f.m0;
        fsc = half_bits_to_float(f.m1);
        minoff = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t lo = (qw >> (8 * j)) & 0xFu;
            const uint32_t hi = (qw >> (8 * j + 4)) & 0xFu;
            const uint32_t sp = ((lo * 0x41u) | (hi * 0x410000u)) & 0x03030303u;
            wv[4 * j + 0] =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4650u)) - 8388609.0f;
            wv[4 * j + 1] =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4651u)) - 8388609.0f;
            wv[4 * j + 2] =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4652u)) - 8388609.0f;
            wv[4 * j + 3] =
                __uint_as_float(__byte_perm(sp, 0x0000004Bu, 0x4653u)) - 8388609.0f;
        }
    } else {
        static_assert(QT == GQ_Q5_K, "dec_decode_weights_l32: bad quant type");
        const uint4 ql4 = f.a, qh4 = f.b;
        const int sb32 = l16 >> 1;
        uint32_t scv, mv;
        if (sb32 < 4) {
            scv = (f.m0 >> (8 * sb32)) & 63u;
            mv = (f.m1 >> (8 * sb32)) & 63u;
        } else {
            const uint32_t s4 = uint32_t(sb32 - 4);
            const uint32_t a = (f.m2 >> (8 * s4)) & 0xFFu;
            const uint32_t b = (f.m0 >> (8 * s4)) & 0xFFu;
            const uint32_t c = (f.m1 >> (8 * s4)) & 0xFFu;
            scv = (a & 15u) | ((b >> 6) << 4);
            mv = (a >> 4) | ((c >> 6) << 4);
        }
        const uint32_t dd = f.m3;
        const float d = half_bits_to_float(dd & 0xFFFFu);
        const float dmin = half_bits_to_float(dd >> 16);
        fsc = d * float(int(scv));
        minoff = -(dmin * float(int(mv)));
        const uint32_t nsh = 4u * uint32_t(sb32 & 1);
        const uint32_t hsh = uint32_t(sb32);
        const uint32_t qla[4] = {ql4.x, ql4.y, ql4.z, ql4.w};
        const uint32_t qha[4] = {qh4.x, qh4.y, qh4.z, qh4.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t qw = ((qla[j] >> nsh) & 0x0F0F0F0Fu) |
                                (((qha[j] >> hsh) & 0x01010101u) << 4);
            wv[4 * j + 0] =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4650u)) - 8388608.0f;
            wv[4 * j + 1] =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4651u)) - 8388608.0f;
            wv[4 * j + 2] =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4652u)) - 8388608.0f;
            wv[4 * j + 3] =
                __uint_as_float(__byte_perm(qw, 0x0000004Bu, 0x4653u)) - 8388608.0f;
        }
    }
}

template <int QT>
__device__ __forceinline__ void dec_dot_weights_l32(const float (&wv)[16], float fsc,
                                                    float minoff, const float (&xv)[16],
                                                    float xsum, float& acc) {
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    if constexpr (QT == GQ_Q3_K || QT == GQ_Q2_K) {
        #pragma unroll
        for (int bi = 0; bi < 4; ++bi) {
            t0 = fmaf(wv[0 * 4 + bi], xv[bi], t0);
            t1 = fmaf(wv[1 * 4 + bi], xv[4 + bi], t1);
            t2 = fmaf(wv[2 * 4 + bi], xv[8 + bi], t2);
            t3 = fmaf(wv[3 * 4 + bi], xv[12 + bi], t3);
        }
    } else {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            t0 = fmaf(wv[4 * j + 0], xv[4 * j + 0], t0);
            t1 = fmaf(wv[4 * j + 1], xv[4 * j + 1], t1);
            t2 = fmaf(wv[4 * j + 2], xv[4 * j + 2], t2);
            t3 = fmaf(wv[4 * j + 3], xv[4 * j + 3], t3);
        }
    }
    const float tt = (t0 + t1) + (t2 + t3);
    acc = fmaf(fsc, tt, acc);
    if constexpr (QT == GQ_Q2_K || QT == GQ_Q5_K) acc = fmaf(minoff, xsum, acc);
}

// Rare multi-route path (nrc = 2..4): kept out-of-line so the hot single-route
// path keeps its register budget. Weights are decoded once and dotted against
// every route in the group.
template <int GQT, int UQT>
__device__ __noinline__ void dec_gu_batch_l32(
    const uint8_t* __restrict__ gate_e, const uint8_t* __restrict__ up_e,
    const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int* __restrict__ s_tok, const int* __restrict__ s_orig, int nrc, int o_base,
    int tid, int lane, float* __restrict__ sx) {
    using GT = L32T<GQT, 8>;
    using UT = L32T<UQT, 8>;
    constexpr bool need_sum = dec_need_sum_v<GQT> || dec_need_sum_v<UQT>;
    const int l16 = lane & 15, half = lane >> 4;
    const int tile_i = o_base >> 5;
    const int r0 = o_base & 31;
    const uint8_t* gtile = gate_e + size_t(tile_i) * GT::tile_bytes;
    const uint8_t* utile = up_e + size_t(tile_i) * UT::tile_bytes;
    float acc[kDecGuRP][kDecFastRMax];
    #pragma unroll
    for (int p = 0; p < kDecGuRP; ++p)
        #pragma unroll
        for (int t = 0; t < kDecFastRMax; ++t) acc[p][t] = 0.0f;
    if constexpr (GQT == UQT) {
        L32Ptrs<GQT> ptrs = dec_make_ptrs<GQT, 8>(half ? utile : gtile, r0, l16);
        #pragma unroll 1
        for (int kb = 0; kb < 8; ++kb) {
            if constexpr (GQT == GQ_Q3_K) {
                if ((lane & 15) == 0 && kb < 7) {
                    // L2 + L1 prefetch next kb's 4-row qs/hm tile (immediate
                    // offsets from the live plane pointers -> no extra regs).
                    asm volatile("prefetch.global.L2 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+1024];" :: "l"(ptrs.hm));
                    asm volatile("prefetch.global.L1 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+1024];" :: "l"(ptrs.hm));
                }
                if ((lane & 15) == 0 && kb < 5) {
                    // W5A: 3-kb-ahead L2 prefetch to cover DRAM latency.
                    asm volatile("prefetch.global.L2 [%0+6144];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+6272];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+3072];" :: "l"(ptrs.hm));
                }
            } else if constexpr (GQT == GQ_Q2_K) {
                if ((lane & 15) == 0 && kb < 7) {
                    asm volatile("prefetch.global.L2 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L2 [%0+512];" :: "l"(ptrs.sc));
                    asm volatile("prefetch.global.L1 [%0+2048];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+2176];" :: "l"(ptrs.qs));
                    asm volatile("prefetch.global.L1 [%0+512];" :: "l"(ptrs.sc));
                }
            }
            for (int idx = tid; idx < nrc * 64; idx += 128) {
                const int t = idx >> 6, e = idx & 63;
                const float4 v = *reinterpret_cast<const float4*>(
                    x_dev + size_t(s_tok[t]) * kHidden + kb * 256 + e * 4);
                *reinterpret_cast<float4*>(
                    sx + t * kDecSxRoute + (e >> 2) * kDecSxStride + (e & 3) * 4) = v;
            }
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < kDecGuRP; ++p) {
                LFields f;
                dec_load_fields_row<GQT, 1>(ptrs, p, f);
                float wv[16];
                float fsc, minoff;
                dec_decode_weights_l32<GQT, 8>(f, l16, wv, fsc, minoff);
                #pragma unroll
                for (int t = 0; t < kDecFastRMax; ++t) {
                    if (t < nrc) {
                        float xv[16];
                        float xsum;
                        dec_load_x16<need_sum>(
                            sx + t * kDecSxRoute + l16 * kDecSxStride, xv, xsum);
                        dec_dot_weights_l32<GQT>(wv, fsc, minoff, xv, xsum, acc[p][t]);
                    }
                }
            }
            dec_advance_ptrs<GQT>(ptrs);
            __syncthreads();
        }
    } else {
        L32Ptrs<GQT> gpts = dec_make_ptrs<GQT, 8>(gtile, r0, l16);
        L32Ptrs<UQT> upts = dec_make_ptrs<UQT, 8>(utile, r0, l16);
        #pragma unroll 1
        for (int kb = 0; kb < 8; ++kb) {
            for (int idx = tid; idx < nrc * 64; idx += 128) {
                const int t = idx >> 6, e = idx & 63;
                const float4 v = *reinterpret_cast<const float4*>(
                    x_dev + size_t(s_tok[t]) * kHidden + kb * 256 + e * 4);
                *reinterpret_cast<float4*>(
                    sx + t * kDecSxRoute + (e >> 2) * kDecSxStride + (e & 3) * 4) = v;
            }
            __syncthreads();
            #pragma unroll
            for (int t = 0; t < kDecFastRMax; ++t) {
                if (t < nrc) {
                    float xv[16];
                    float xsum;
                    dec_load_x16<need_sum>(sx + t * kDecSxRoute + l16 * kDecSxStride, xv,
                                           xsum);
                    #pragma unroll
                    for (int p = 0; p < kDecGuRP; ++p) {
                        LFields f;
                        if (half == 0) {
                            dec_load_fields_row<GQT, 1>(gpts, p, f);
                            dec_dot_fields_l32<GQT, 8>(f, l16, xv, xsum, acc[p][t]);
                        } else {
                            dec_load_fields_row<UQT, 1>(upts, p, f);
                            dec_dot_fields_l32<UQT, 8>(f, l16, xv, xsum, acc[p][t]);
                        }
                    }
                }
            }
            dec_advance_ptrs<GQT>(gpts);
            dec_advance_ptrs<UQT>(upts);
            __syncthreads();
        }
    }
    #pragma unroll
    for (int t = 0; t < kDecFastRMax; ++t) {
        if (t < nrc) {
            const int orig = s_orig[t];
            #pragma unroll
            for (int p = 0; p < kDecGuRP; ++p) {
                float v = acc[p][t];
                #pragma unroll
                for (int off = 1; off <= 8; off <<= 1)
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                const float u = __shfl_xor_sync(0xffffffffu, v, 16);
                if (lane == 0)
                    y_inter[size_t(orig) * kGateOut + o_base + p] = silu_mul(v, u);
            }
        }
    }
}

template <int GQT, int UQT>
constexpr int kDecGuFastMinBlocks =
    (GQT == GQ_Q5_K || UQT == GQ_Q5_K)
        ? ((GQT == UQT) ? 4 : 3)
        : ((GQT == GQ_Q3_K || UQT == GQ_Q3_K)
               ? ((GQT == UQT) ? 5 : 4)
               : ((GQT == UQT) ? 6 : 5));

template <int GQT, int UQT>
__global__ void __launch_bounds__(128, kDecGuFastMinBlocks<GQT, UQT>)
moe_gguf_dec_gu_fast_kernel(
    GgufMoeSnapshot W, const float* __restrict__ x_dev, float* __restrict__ y_inter,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_token, const int32_t* __restrict__ route_orig) {
    __shared__ __align__(16) float sx[kDecFastRMax * kDecSxRoute];
    __shared__ int s_tok[kDecFastRMax], s_orig[kDecFastRMax];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = ge - gb;
    if (nr <= 0) return;
    const int slot = group_slot[g];
    const uint8_t* gate_e = W.gate + size_t(slot) * W.gate_stride;
    const uint8_t* up_e = W.up + size_t(slot) * W.up_stride;
    const int o_base = (int(blockIdx.x) * kDecWarps + warp) * kDecGuRP;
    if (nr == 1) {
        const int rk = group_routes[gb];
        dec_gu_route_l32<GQT, UQT>(gate_e, up_e, x_dev, y_inter, o_base, route_token[rk],
                                   route_orig[rk], lane);
        return;
    }
    for (int rc = 0; rc < nr; rc += kDecFastRMax) {
        const int nrc = min(kDecFastRMax, nr - rc);
        if (nrc == 1) {
            const int rk = group_routes[gb + rc];
            dec_gu_route_l32<GQT, UQT>(gate_e, up_e, x_dev, y_inter, o_base,
                                       route_token[rk], route_orig[rk], lane);
        } else {
            if (tid < nrc) {
                const int rk = group_routes[gb + rc + tid];
                s_tok[tid] = route_token[rk];
                s_orig[tid] = route_orig[rk];
            }
            __syncthreads();
            dec_gu_batch_l32<GQT, UQT>(gate_e, up_e, x_dev, y_inter, s_tok, s_orig, nrc,
                                       o_base, tid, lane, sx);
            __syncthreads();
        }
    }
}

// ---- down decode (8 rows per warp, 2 kb) ----
template <int QDT>
__device__ __forceinline__ void dec_dn_route_l32(
    const uint8_t* __restrict__ down_e, const float* __restrict__ y_in,
    float* __restrict__ partial, int tile_i, int r0, int orig, float wgt, int lane) {
    using DT = L32T<QDT, 2>;
    constexpr bool need_sum = dec_need_sum_v<QDT>;
    const int l16 = lane & 15, half = lane >> 4;
    const uint8_t* tilep = down_e + size_t(tile_i) * DT::tile_bytes;
    const int row0 = tile_i * 32 + r0;
    L32Ptrs<QDT> ptrs = dec_make_ptrs<QDT, 2>(tilep, r0 + half, l16);
    const float* xp = y_in + size_t(orig) * 512 + 16 * l16;
    float acc[kDecFastRP] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        if constexpr (QDT == GQ_Q3_K) {
            if (lane == 0 && kb == 0) {
                asm volatile("prefetch.global.L2 [%0+2048];" :: "l"(ptrs.qs));
                asm volatile("prefetch.global.L2 [%0+2176];" :: "l"(ptrs.qs));
                asm volatile("prefetch.global.L2 [%0+1024];" :: "l"(ptrs.hm));
            }
        }
        float xv[16];
        float xsum;
        dec_load_x16<need_sum>(xp + kb * 256, xv, xsum);
        LFields lf[kDecFastRP];
        #pragma unroll
        for (int p = 0; p < kDecFastRP; ++p)
            dec_load_fields_row<QDT, 2>(ptrs, p, lf[p]);
        #pragma unroll
        for (int p = 0; p < kDecFastRP; ++p)
            dec_dot_fields_l32<QDT, 2>(lf[p], l16, xv, xsum, acc[p]);
        dec_advance_ptrs<QDT>(ptrs);
    }
    #pragma unroll
    for (int p = 0; p < kDecFastRP; ++p) {
        float v = acc[p];
        #pragma unroll
        for (int off = 1; off <= 8; off <<= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0 || lane == 16)
            partial[size_t(orig) * kDownOut + row0 + 2 * p + (lane >> 4)] = v * wgt;
    }
}

template <int QDT>
__device__ __noinline__ void dec_dn_batch4_l32(
    const uint8_t* __restrict__ down_e, const float* __restrict__ y_in,
    float* __restrict__ partial, const int* __restrict__ s_orig,
    const float* __restrict__ s_wgt, int nrc, int tile_i, int r0, int tid, int lane,
    float* __restrict__ sx) {
    using DT = L32T<QDT, 2>;
    constexpr bool need_sum = dec_need_sum_v<QDT>;
    const int l16 = lane & 15, half = lane >> 4;
    const uint8_t* tilep = down_e + size_t(tile_i) * DT::tile_bytes;
    const int row0 = tile_i * 32 + r0;
    L32Ptrs<QDT> ptrs = dec_make_ptrs<QDT, 2>(tilep, r0 + half, l16);
    float acc[kDecFastRP][kDecFastRMax];
    #pragma unroll
    for (int p = 0; p < kDecFastRP; ++p)
        #pragma unroll
        for (int t = 0; t < kDecFastRMax; ++t) acc[p][t] = 0.0f;
    #pragma unroll 1
    for (int kb = 0; kb < 2; ++kb) {
        if constexpr (QDT == GQ_Q3_K) {
            if (lane == 0 && kb == 0) {
                asm volatile("prefetch.global.L2 [%0+2048];" :: "l"(ptrs.qs));
                asm volatile("prefetch.global.L2 [%0+2176];" :: "l"(ptrs.qs));
                asm volatile("prefetch.global.L2 [%0+1024];" :: "l"(ptrs.hm));
            }
        }
        for (int idx = tid; idx < nrc * 64; idx += 128) {
            const int t = idx >> 6, e = idx & 63;
            const float4 v = *reinterpret_cast<const float4*>(
                y_in + size_t(s_orig[t]) * 512 + kb * 256 + e * 4);
            *reinterpret_cast<float4*>(
                sx + t * kDecSxRoute + (e >> 2) * kDecSxStride + (e & 3) * 4) = v;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < kDecFastRP; ++p) {
            LFields f;
            dec_load_fields_row<QDT, 2>(ptrs, p, f);
            float wv[16];
            float fsc, minoff;
            dec_decode_weights_l32<QDT, 2>(f, l16, wv, fsc, minoff);
            #pragma unroll
            for (int t = 0; t < kDecFastRMax; ++t) {
                if (t < nrc) {
                    float xv[16];
                    float xsum;
                    dec_load_x16<need_sum>(sx + t * kDecSxRoute + l16 * kDecSxStride, xv,
                                           xsum);
                    dec_dot_weights_l32<QDT>(wv, fsc, minoff, xv, xsum, acc[p][t]);
                }
            }
        }
        dec_advance_ptrs<QDT>(ptrs);
        __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < kDecFastRMax; ++t) {
        if (t < nrc) {
            const int orig = s_orig[t];
            const float wgt = s_wgt[t];
            #pragma unroll
            for (int p = 0; p < kDecFastRP; ++p) {
                float v = acc[p][t];
                #pragma unroll
                for (int off = 1; off <= 8; off <<= 1)
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0 || lane == 16)
                    partial[size_t(orig) * kDownOut + row0 + 2 * p + (lane >> 4)] =
                        v * wgt;
            }
        }
    }
}

template <int QDT>
constexpr int kDecDnFastMinBlocks =
    (QDT == GQ_Q5_K) ? 4 : ((QDT == GQ_Q3_K) ? 5 : 6);

template <int QDT>
__global__ void __launch_bounds__(128, kDecDnFastMinBlocks<QDT>)
moe_gguf_dec_dn_fast_kernel(
    GgufMoeSnapshot W, const float* __restrict__ y_in, float* __restrict__ partial,
    const int32_t* __restrict__ group_slot, const int32_t* __restrict__ group_offset,
    const int32_t* __restrict__ group_routes, const int32_t* __restrict__ n_groups_dev,
    const int32_t* __restrict__ route_orig, const float* __restrict__ route_weight) {
    __shared__ __align__(16) float sx[kDecFastRMax * kDecSxRoute];
    __shared__ int s_orig[kDecFastRMax];
    __shared__ float s_wgt[kDecFastRMax];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = blockIdx.z;
    if (g >= *n_groups_dev) return;
    const int gb = group_offset[g], ge = group_offset[g + 1];
    const int nr = ge - gb;
    if (nr <= 0) return;
    const int slot = group_slot[g];
    const uint8_t* down_e = W.down + size_t(slot) * W.down_stride;
    const int tile_i = int(blockIdx.x);
    const int r0 = warp * 8;
    if (nr == 1) {
        const int rk = group_routes[gb];
        dec_dn_route_l32<QDT>(down_e, y_in, partial, tile_i, r0, route_orig[rk],
                              route_weight[rk], lane);
        return;
    }
    for (int rc = 0; rc < nr; rc += kDecFastRMax) {
        const int nrc = min(kDecFastRMax, nr - rc);
        if (nrc == 1) {
            const int rk = group_routes[gb + rc];
            dec_dn_route_l32<QDT>(down_e, y_in, partial, tile_i, r0, route_orig[rk],
                                  route_weight[rk], lane);
        } else {
            if (tid < nrc) {
                const int rk = group_routes[gb + rc + tid];
                s_orig[tid] = route_orig[rk];
                s_wgt[tid] = route_weight[rk];
            }
            __syncthreads();
            dec_dn_batch4_l32<QDT>(down_e, y_in, partial, s_orig, s_wgt, nrc, tile_i, r0,
                                   tid, lane, sx);
            __syncthreads();
        }
    }
}

// ---------------------------------------------------------------------------
// Phase 8B (O1): in-place L32 repack kernel (one CTA per 32-row tile).
// Loads the raw tile coalesced (uint4) into shared, then writes the L32 SoA
// planes coalesced; the permutation stays inside the tile's own byte range so
// no extra VRAM is used and no cross-CTA hazard exists.
// ---------------------------------------------------------------------------
template <int T, int K>
__global__ void __launch_bounds__(256) moe_gguf_l32_repack_kernel(
    uint8_t* __restrict__ base, uint64_t stride) {
    constexpr l32::TileInfo ti = l32::tile_info(uint32_t(T), K);
    constexpr int kTB = ti.tile_bytes;
    static_assert(kTB % 16 == 0, "L32 tile must be 16B aligned");
    static_assert(kTB <= 48 * 1024, "L32 tile must fit static shared");
    __shared__ __align__(16) uint8_t smem[kTB];
    const int tid = threadIdx.x;
    uint8_t* gp = base + size_t(blockIdx.y) * size_t(stride) +
                  size_t(blockIdx.x) * size_t(kTB);
    constexpr int n16 = kTB / 16;
    const uint4* src = reinterpret_cast<const uint4*>(gp);
    uint4* smem4 = reinterpret_cast<uint4*>(smem);
    for (int i = tid; i < n16; i += 256) smem4[i] = src[i];
    __syncthreads();

    auto copy16 = [&](int src_off, int dst_off) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(smem + src_off);
        uint4 v;
        v.x = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
        v.y = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
        v.z = uint32_t(h[4]) | (uint32_t(h[5]) << 16);
        v.w = uint32_t(h[6]) | (uint32_t(h[7]) << 16);
        *reinterpret_cast<uint4*>(gp + dst_off) = v;
    };

    // QS plane
    {
        constexpr int qsch = ti.f.qs / 16;
        constexpr int rpu = l32::kRowsPerTile * qsch;
        constexpr int total = K * rpu;
        for (int u = tid; u < total; u += 256) {
            const int kb = u / rpu;
            const int rem = u - kb * rpu;
            const int r = rem / qsch;
            const int c = rem - r * qsch;
            const int raw_off =
                (r * K + kb) * ti.f.blk + l32::raw_qs_off(uint32_t(T), c);
            const int dst_off = ti.qs_off + kb * ti.qs_kb + r * ti.f.qs + c * 16;
            copy16(raw_off, dst_off);
        }
    }
    // HM / QH plane
    if constexpr (ti.f.hm > 0) {
        constexpr int hmch = ti.f.hm / 16;
        constexpr int rpu = l32::kRowsPerTile * hmch;
        constexpr int total = K * rpu;
        for (int u = tid; u < total; u += 256) {
            const int kb = u / rpu;
            const int rem = u - kb * rpu;
            const int r = rem / hmch;
            const int c = rem - r * hmch;
            const int raw_off =
                (r * K + kb) * ti.f.blk + l32::raw_hm_off(uint32_t(T), c);
            const int dst_off = ti.hm_off + kb * ti.hm_kb + r * ti.f.hm + c * 16;
            copy16(raw_off, dst_off);
        }
    }
    // SC plane
    if constexpr (ti.f.sc > 0) {
        constexpr int total = K * l32::kRowsPerTile;
        for (int u = tid; u < total; u += 256) {
            const int kb = u / l32::kRowsPerTile;
            const int r = u - kb * l32::kRowsPerTile;
            const int raw_off =
                (r * K + kb) * ti.f.blk + l32::raw_sc_off(uint32_t(T));
            const int dst_off = ti.sc_off + kb * ti.sc_kb + r * ti.f.sc;
            if constexpr (ti.f.sc == 16) {
                copy16(raw_off, dst_off);
            } else {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(smem + raw_off);
                uint32_t w0 = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
                uint32_t w1 = uint32_t(h[2]) | (uint32_t(h[3]) << 16);
                uint32_t w2 = uint32_t(h[4]) | (uint32_t(h[5]) << 16);
                uint32_t* d = reinterpret_cast<uint32_t*>(gp + dst_off);
                d[0] = w0;
                d[1] = w1;
                d[2] = w2;
            }
        }
    }
    // DD plane
    if constexpr (ti.f.dd > 0) {
        constexpr int total = K * l32::kRowsPerTile;
        for (int u = tid; u < total; u += 256) {
            const int kb = u / l32::kRowsPerTile;
            const int r = u - kb * l32::kRowsPerTile;
            const int raw_off =
                (r * K + kb) * ti.f.blk + l32::raw_dd_off(uint32_t(T));
            const int dst_off = ti.dd_off + kb * ti.dd_kb + r * 4;
            const uint16_t* h = reinterpret_cast<const uint16_t*>(smem + raw_off);
            uint32_t v = uint32_t(h[0]) | (uint32_t(h[1]) << 16);
            *reinterpret_cast<uint32_t*>(gp + dst_off) = v;
        }
    }
    // D plane
    if constexpr (ti.f.d > 0) {
        constexpr int total = K * l32::kRowsPerTile;
        for (int u = tid; u < total; u += 256) {
            const int kb = u / l32::kRowsPerTile;
            const int r = u - kb * l32::kRowsPerTile;
            const int base_off = (r * K + kb) * ti.f.blk;
            const int dst_off = ti.d_off + kb * ti.d_kb + r * ti.f.d;
            if constexpr (T == 42) {
                uint16_t* d = reinterpret_cast<uint16_t*>(gp + dst_off);
                #pragma unroll
                for (int sb = 0; sb < 4; ++sb) {
                    const uint16_t* h = reinterpret_cast<const uint16_t*>(
                        smem + base_off + l32::raw_d_off(uint32_t(T), sb));
                    d[sb] = h[0];
                }
            } else {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(
                    smem + base_off + l32::raw_d_off(uint32_t(T), 0));
                *reinterpret_cast<uint16_t*>(gp + dst_off) = h[0];
            }
        }
    }
}

template <int T, int K>
void launch_l32_repack(uint8_t* base, uint64_t stride, int n_hot, int rows,
                       cudaStream_t stream) {
    constexpr l32::TileInfo ti = l32::tile_info(uint32_t(T), K);
    if (rows % l32::kRowsPerTile != 0)
        throw std::runtime_error("moe_gguf repack: rows not tile aligned");
    const int tiles_per = rows / l32::kRowsPerTile;
    if (stride != uint64_t(tiles_per) * uint64_t(ti.tile_bytes))
        throw std::runtime_error("moe_gguf repack: stride mismatch");
    dim3 grid(tiles_per, n_hot);
    moe_gguf_l32_repack_kernel<T, K><<<grid, 256, 0, stream>>>(base, stride);
    cudaError_t ce = cudaGetLastError();
    if (ce != cudaSuccess)
        throw std::runtime_error(std::string("moe_gguf repack launch: ") +
                                 cudaGetErrorString(ce));
}

}  // namespace

extern "C" uint32_t q4_moe_gguf_repack_hot_launch(
    uint8_t* gate, uint8_t* up, uint8_t* down, uint32_t gate_type, uint32_t up_type,
    uint32_t down_type, uint64_t gate_stride, uint64_t up_stride, uint64_t down_stride,
    int n_hot, cudaStream_t stream) {
    uint32_t mask = 0;
    auto one = [&](uint8_t* base, uint32_t type, uint64_t stride, int rows, int K) {
        if (!base || n_hot <= 0 || !l32::repackable(type)) return false;
        switch (type) {
            case GGUF_TYPE_Q2_0:
                if (K == 8) launch_l32_repack<42, 8>(base, stride, n_hot, rows, stream);
                else launch_l32_repack<42, 2>(base, stride, n_hot, rows, stream);
                return true;
            case GGUF_TYPE_Q2_K:
                if (K == 8) launch_l32_repack<10, 8>(base, stride, n_hot, rows, stream);
                else launch_l32_repack<10, 2>(base, stride, n_hot, rows, stream);
                return true;
            case GGUF_TYPE_Q3_K:
                if (K == 8) launch_l32_repack<11, 8>(base, stride, n_hot, rows, stream);
                else launch_l32_repack<11, 2>(base, stride, n_hot, rows, stream);
                return true;
            case GGUF_TYPE_Q5_K:
                if (K == 8) launch_l32_repack<13, 8>(base, stride, n_hot, rows, stream);
                else launch_l32_repack<13, 2>(base, stride, n_hot, rows, stream);
                return true;
            default: break;
        }
        return false;
    };
    if (one(gate, gate_type, gate_stride, 512, 8)) mask |= 1u;
    if (one(up, up_type, up_stride, 512, 8)) mask |= 2u;
    if (one(down, down_type, down_stride, 2048, 2)) mask |= 4u;
    return mask;
}

void moe_gguf_repack_slot_launch(const GgufMoeGpu& w, int slot, cudaStream_t stream) {
    if (!w.gate || slot < 0 || slot >= w.n_hot || w.repack_mask == 0) return;
    auto one = [&](uint8_t* base, uint32_t type, uint64_t stride, int rows, int K,
                   uint32_t bit) {
        if (!(w.repack_mask & bit) || !base || !l32::repackable(type)) return;
        uint8_t* slot_base = base + size_t(slot) * size_t(stride);
        switch (type) {
            case GGUF_TYPE_Q2_0:
                if (K == 8) launch_l32_repack<42, 8>(slot_base, stride, 1, rows, stream);
                else launch_l32_repack<42, 2>(slot_base, stride, 1, rows, stream);
                return;
            case GGUF_TYPE_Q2_K:
                if (K == 8) launch_l32_repack<10, 8>(slot_base, stride, 1, rows, stream);
                else launch_l32_repack<10, 2>(slot_base, stride, 1, rows, stream);
                return;
            case GGUF_TYPE_Q3_K:
                if (K == 8) launch_l32_repack<11, 8>(slot_base, stride, 1, rows, stream);
                else launch_l32_repack<11, 2>(slot_base, stride, 1, rows, stream);
                return;
            case GGUF_TYPE_Q5_K:
                if (K == 8) launch_l32_repack<13, 8>(slot_base, stride, 1, rows, stream);
                else launch_l32_repack<13, 2>(slot_base, stride, 1, rows, stream);
                return;
            default: return;
        }
    };
    one(w.gate, w.gate_type, w.gate_stride, 512, 8, 1u);
    one(w.up, w.up_type, w.up_stride, 512, 8, 2u);
    one(w.down, w.down_type, w.down_stride, 2048, 2, 4u);
}

namespace {
// ---------------------------------------------------------------------------
// Snapshot / bounds helpers
// ---------------------------------------------------------------------------
inline GgufMoeSnapshot snapshot_of(const GgufMoeGpu& w) {
    GgufMoeSnapshot s;
    s.gate = w.gate;
    s.up = w.up;
    s.down = w.down;
    s.gate_stride = w.gate_stride;
    s.up_stride = w.up_stride;
    s.down_stride = w.down_stride;
    s.gate_type = w.gate_type;
    s.up_type = w.up_type;
    s.down_type = w.down_type;
    s.n_hot = w.n_hot;
    s.repack_mask = w.repack_mask;
    if (w.gate_type == 0 || w.up_type == 0 || w.down_type == 0)
        throw std::runtime_error("moe_gguf: expert placement missing (types are 0)");
    if (s.repack_mask & ~7u)
        throw std::runtime_error("moe_gguf: bad repack_mask");
    if ((s.repack_mask & 1u) && !l32::repackable(w.gate_type))
        throw std::runtime_error("moe_gguf: gate repacked with unsupported type");
    if ((s.repack_mask & 2u) && !l32::repackable(w.up_type))
        throw std::runtime_error("moe_gguf: up repacked with unsupported type");
    if ((s.repack_mask & 4u) && !l32::repackable(w.down_type))
        throw std::runtime_error("moe_gguf: down repacked with unsupported type");
    if ((s.repack_mask & 3u) != 0u && (s.repack_mask & 3u) != 3u)
        throw std::runtime_error("moe_gguf: gate/up repack mismatch");
    s.gate_row_bytes = gguf_row_bytes(w.gate_type, Qwen4Config::kHidden);
    s.up_row_bytes = gguf_row_bytes(w.up_type, Qwen4Config::kHidden);
    s.down_row_bytes = gguf_row_bytes(w.down_type, Qwen4Config::kMoeInter);
    if (s.gate_row_bytes == 0 || s.up_row_bytes == 0 || s.down_row_bytes == 0)
        throw std::runtime_error("moe_gguf: unsupported expert tensor row bytes");
    const uint64_t want_g = s.gate_row_bytes * Qwen4Config::kMoeInter;
    const uint64_t want_u = s.up_row_bytes * Qwen4Config::kMoeInter;
    const uint64_t want_d = s.down_row_bytes * Qwen4Config::kHidden;
    if (s.gate_stride != want_g || s.up_stride != want_u || s.down_stride != want_d)
        throw std::runtime_error("moe_gguf: expert stride mismatch");
    if (!s.gate || !s.up || !s.down)
        throw std::runtime_error("moe_gguf: null expert base pointer");
    if (s.n_hot <= 0 || s.n_hot > Qwen4Config::kExperts)
        throw std::runtime_error("moe_gguf: n_hot out of range");
    return s;
}

int max_groups_bound(int n_routes_max) {
    if (n_routes_max <= 0) return 0;
    const int lo = 256 + (n_routes_max + 31) / 32;
    return n_routes_max < lo ? n_routes_max : lo;
}

// ---- decode dispatch ----
template <int GQT>
void dispatch_dec_gate_up_u(int uqt, const dim3& grid, cudaStream_t stream,
                            const GgufMoeSnapshot& W, const float* x_dev,
                            float* y_inter, const GpuMoeGgufView& v) {
    switch (uqt) {
#define Q4_DEC_GU_CASE(U)                                                                  \
    case U:                                                                                \
        moe_gguf_dec_gu_kernel<GQT, U><<<grid, 128, 0, stream>>>(                          \
            W, x_dev, y_inter, v.group_slot, v.group_offset, v.group_routes, v.n_groups,   \
            v.route_token, v.route_orig);                                                 \
        return;
        Q4_DEC_GU_CASE(GQ_Q2_0)
        Q4_DEC_GU_CASE(GQ_Q2_K)
        Q4_DEC_GU_CASE(GQ_Q3_K)
        Q4_DEC_GU_CASE(GQ_Q4_K)
        Q4_DEC_GU_CASE(GQ_Q5_K)
#undef Q4_DEC_GU_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad up quant tag");
}

void launch_dec_gate_up(const GgufMoeSnapshot& W, const GpuMoeGgufView& v,
                        const dim3& grid, const float* x_dev, float* y_inter, int gqt,
                        int uqt, cudaStream_t stream) {
    switch (gqt) {
#define Q4_DEC_GU_GATE_CASE(G)                                                            \
    case G:                                                                               \
        dispatch_dec_gate_up_u<G>(uqt, grid, stream, W, x_dev, y_inter, v);               \
        return;
        Q4_DEC_GU_GATE_CASE(GQ_Q2_0)
        Q4_DEC_GU_GATE_CASE(GQ_Q2_K)
        Q4_DEC_GU_GATE_CASE(GQ_Q3_K)
        Q4_DEC_GU_GATE_CASE(GQ_Q4_K)
        Q4_DEC_GU_GATE_CASE(GQ_Q5_K)
#undef Q4_DEC_GU_GATE_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad gate quant tag");
}

template <int QDT>
void dispatch_dec_down_qt(const dim3& grid, cudaStream_t stream, const GgufMoeSnapshot& W,
                          const float* y_in, float* partial, const GpuMoeGgufView& v) {
    moe_gguf_dec_dn_kernel<QDT><<<grid, 128, 0, stream>>>(
        W, y_in, partial, v.group_slot, v.group_offset, v.group_routes, v.n_groups,
        v.route_orig, v.route_weight);
}

void launch_dec_down(int qdt, const dim3& grid, cudaStream_t stream,
                     const GgufMoeSnapshot& W, const float* y_in, float* partial,
                     const GpuMoeGgufView& v) {
    switch (qdt) {
#define Q4_DEC_DN_CASE(Q)                                                                 \
    case Q:                                                                               \
        dispatch_dec_down_qt<Q>(grid, stream, W, y_in, partial, v);                       \
        return;
        Q4_DEC_DN_CASE(GQ_Q2_0)
        Q4_DEC_DN_CASE(GQ_Q2_K)
        Q4_DEC_DN_CASE(GQ_Q3_K)
        Q4_DEC_DN_CASE(GQ_Q4_K)
        Q4_DEC_DN_CASE(GQ_Q5_K)
#undef Q4_DEC_DN_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad down quant tag");
}

inline bool dec_fast_qt(int qt) {
    return qt == GQ_Q2_K || qt == GQ_Q3_K || qt == GQ_Q2_0 || qt == GQ_Q5_K;
}

template <int GQT>
void dispatch_dec_gu_fast_u(int uqt, const dim3& grid, cudaStream_t stream,
                            const GgufMoeSnapshot& W, const float* x_dev, float* y_inter,
                            const GpuMoeGgufView& v) {
    switch (uqt) {
#define Q4_DEC_GU_FAST_CASE(U)                                                            \
    case U:                                                                               \
        moe_gguf_dec_gu_fast_kernel<GQT, U><<<grid, 128, 0, stream>>>(                    \
            W, x_dev, y_inter, v.group_slot, v.group_offset, v.group_routes, v.n_groups,  \
            v.route_token, v.route_orig);                                                 \
        return;
        Q4_DEC_GU_FAST_CASE(GQ_Q2_0)
        Q4_DEC_GU_FAST_CASE(GQ_Q2_K)
        Q4_DEC_GU_FAST_CASE(GQ_Q3_K)
        Q4_DEC_GU_FAST_CASE(GQ_Q5_K)
#undef Q4_DEC_GU_FAST_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad fast up quant tag");
}

void launch_dec_gate_up_fast(const GgufMoeSnapshot& W, const GpuMoeGgufView& v,
                             const dim3& grid, const float* x_dev, float* y_inter,
                             int gqt, int uqt, cudaStream_t stream) {
    switch (gqt) {
#define Q4_DEC_GU_FAST_GATE_CASE(G)                                                       \
    case G:                                                                               \
        dispatch_dec_gu_fast_u<G>(uqt, grid, stream, W, x_dev, y_inter, v);               \
        return;
        Q4_DEC_GU_FAST_GATE_CASE(GQ_Q2_0)
        Q4_DEC_GU_FAST_GATE_CASE(GQ_Q2_K)
        Q4_DEC_GU_FAST_GATE_CASE(GQ_Q3_K)
        Q4_DEC_GU_FAST_GATE_CASE(GQ_Q5_K)
#undef Q4_DEC_GU_FAST_GATE_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad fast gate quant tag");
}

void launch_dec_down_fast(int qdt, const dim3& grid, cudaStream_t stream,
                          const GgufMoeSnapshot& W, const float* y_in, float* partial,
                          const GpuMoeGgufView& v) {
    switch (qdt) {
#define Q4_DEC_DN_FAST_CASE(Q)                                                            \
    case Q:                                                                               \
        moe_gguf_dec_dn_fast_kernel<Q><<<grid, 128, 0, stream>>>(                         \
            W, y_in, partial, v.group_slot, v.group_offset, v.group_routes, v.n_groups,   \
            v.route_orig, v.route_weight);                                                \
        return;
        Q4_DEC_DN_FAST_CASE(GQ_Q2_0)
        Q4_DEC_DN_FAST_CASE(GQ_Q2_K)
        Q4_DEC_DN_FAST_CASE(GQ_Q3_K)
        Q4_DEC_DN_FAST_CASE(GQ_Q5_K)
#undef Q4_DEC_DN_FAST_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad fast down quant tag");
}

// ---- prefill dispatch ----
template <int QT>
void dispatch_pf_gu_fused5(const dim3& grid, cudaStream_t stream, const GgufMoeSnapshot& W,
                           const float* x_dev, float* y_inter, const GpuMoeGgufView& v) {
    constexpr int smem_bytes = pf5_smem_bytes<QT>();
    auto kern = moe_gguf_pf_gu_fused5_kernel<QT>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e =
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("moe_gguf pf5 smem attr: ") +
                                     cudaGetErrorString(e));
        (void)cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        attr_set = true;
    }
    kern<<<grid, 256, smem_bytes, stream>>>(
        W, x_dev, y_inter, v.dn_group_slot, v.dn_group_offset, v.dn_group_routes,
        v.n_down_groups, v.route_token, v.route_orig);
}

template <int QT>
void dispatch_pf_down5(const dim3& grid, cudaStream_t stream, const GgufMoeSnapshot& W,
                       const float* y_in, float* partial, const GpuMoeGgufView& v,
                       int col_base) {
    constexpr int smem_bytes = pf5_smem_bytes<QT>() + 32 * sizeof(float);
    auto kern = moe_gguf_pf_down5_kernel<QT>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e =
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("moe_gguf down5 smem attr: ") +
                                     cudaGetErrorString(e));
        (void)cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        attr_set = true;
    }
    kern<<<grid, 256, smem_bytes, stream>>>(
        W, y_in, partial, v.dn_group_slot, v.dn_group_offset, v.dn_group_routes,
        v.n_down_groups, v.orig_weight, col_base);
}

template <int QT>
void dispatch_pf_gu_i8(const dim3& grid, cudaStream_t stream, const GgufMoeSnapshot& W,
                       const float* x_dev, float* y_inter, const GpuMoeGgufView& v,
                       bool large) {
    constexpr int smem_bytes = i8_smem_bytes<QT, false>();
    auto kern = moe_gguf_pf_gu_i8_kernel<QT>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e =
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("moe_gguf i8 gu smem attr: ") +
                                     cudaGetErrorString(e));
        (void)cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        attr_set = true;
    }
    const int32_t* gs = large ? v.dn_group_slot : v.group_slot;
    const int32_t* go = large ? v.dn_group_offset : v.group_offset;
    const int32_t* gr = large ? v.dn_group_routes : v.group_routes;
    const int32_t* ng = large ? v.n_down_groups : v.n_groups;
    kern<<<grid, 256, smem_bytes, stream>>>(
        W, x_dev, y_inter, gs, go, gr, ng, v.route_token, v.route_orig, large ? 1 : 0);
}

template <int QT>
void dispatch_pf_down_i8(const dim3& grid, cudaStream_t stream, const GgufMoeSnapshot& W,
                         const float* y_in, float* partial, const GpuMoeGgufView& v,
                         int col_base, bool large) {
    constexpr int smem_bytes = i8_smem_bytes<QT, true>();
    auto kern = moe_gguf_pf_down_i8_kernel<QT>;
    static bool attr_set = false;
    if (!attr_set) {
        cudaError_t e =
            cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);
        if (e != cudaSuccess)
            throw std::runtime_error(std::string("moe_gguf i8 down smem attr: ") +
                                     cudaGetErrorString(e));
        (void)cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
        attr_set = true;
    }
    dim3 g = grid;
    g.x = (large ? kMoeLargeColBlock : kDownOut) / 256;
    const int32_t* gs = large ? v.dn_group_slot : v.group_slot;
    const int32_t* go = large ? v.dn_group_offset : v.group_offset;
    const int32_t* gr = large ? v.dn_group_routes : v.group_routes;
    const int32_t* ng = large ? v.n_down_groups : v.n_groups;
    kern<<<g, 256, smem_bytes, stream>>>(
        W, y_in, partial, gs, go, gr, ng, v.route_orig, v.route_weight, v.orig_weight,
        col_base, large ? 1 : 0);
}

template <int QT, bool REP>
void dispatch_pf_gu_fused(const dim3& grid, cudaStream_t stream, const GgufMoeSnapshot& W,
                          const float* x_dev, float* y_inter, const GpuMoeGgufView& v) {
    moe_gguf_pf_gu_fused_kernel<QT, REP><<<grid, 256, 0, stream>>>(
        W, x_dev, y_inter, v.group_slot, v.group_offset, v.group_routes, v.n_groups,
        v.route_token, v.route_orig);
}

template <int GQT, bool REP>
void dispatch_pf_gu_mixed_u(int uqt, const dim3& grid, cudaStream_t stream,
                            const GgufMoeSnapshot& W, const float* x_dev,
                            float* y_inter, const GpuMoeGgufView& v) {
    switch (uqt) {
#define Q4_PF_MIX_CASE(U)                                                                 \
    case U:                                                                               \
        moe_gguf_pf_gu_mixed_kernel<GQT, U, REP><<<grid, 256, 0, stream>>>(                \
            W, x_dev, y_inter, v.group_slot, v.group_offset, v.group_routes, v.n_groups,   \
            v.route_token, v.route_orig);                                                 \
        return;
        Q4_PF_MIX_CASE(GQ_Q2_0)
        Q4_PF_MIX_CASE(GQ_Q2_K)
        Q4_PF_MIX_CASE(GQ_Q3_K)
        Q4_PF_MIX_CASE(GQ_Q4_K)
        Q4_PF_MIX_CASE(GQ_Q5_K)
#undef Q4_PF_MIX_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad up quant tag");
}

static uint32_t moe_i8_path_mask() {
    // W5A: 3-digit base-254 per-k32 path (3 s8 MMAs per k32 vs 4 f16 hi/lo,
    // 2 CTAs/SM). Default: Q3_K enabled; Q4_MOE_I8=0 disables, =1 enables all
    // supported types, or a token list e.g. "q3k,q2k,q20" selects types.
    static const uint32_t mask = []() -> uint32_t {
        const char* e = std::getenv("Q4_MOE_I8");
        if (e && e[0]) {
            const std::string s(e);
            if (s == "0") return 0u;
            if (s == "1") return 0xffffffffu;
            uint32_t m = 0u;
            if (s.find("q20") != std::string::npos) m |= 1u << GQ_Q2_0;
            if (s.find("q2k") != std::string::npos) m |= 1u << GQ_Q2_K;
            if (s.find("q3k") != std::string::npos) m |= 1u << GQ_Q3_K;
            if (s.find("q5k") != std::string::npos) m |= 1u << GQ_Q5_K;
            return m;
        }
        // Default remains the fused FP16 hi/lo prefill path: W5A measured the
        // 3-digit per-k32 INT8 path slower (32K gu +22.6%, dn +33.3%) and
        // Q3_K-only PPL 2.91712 > 2.9112 gate; kept opt-in via Q4_MOE_I8.
        return 0u;
    }();
    return mask;
}
static bool moe_i8_path_enabled(int qt) {
    return (moe_i8_path_mask() & (1u << qt)) != 0u;
}

void launch_pf_gate_up(const GgufMoeSnapshot& W, const GpuMoeGgufView& v,
                       const dim3& grid, const float* x_dev, float* y_inter, int gqt,
                       int uqt, cudaStream_t stream, bool large = false) {
    const bool rep = (W.repack_mask & 3u) == 3u;
    if (gqt == uqt) {
        switch (gqt) {
#define Q4_PF_FUSED_CASE(Q)                                                               \
    case Q:                                                                               \
        if (rep && moe_i8_path_enabled(Q)) {                                              \
            if constexpr (i8_pf_qt_supported(Q)) {                                        \
                dispatch_pf_gu_i8<Q>(grid, stream, W, x_dev, y_inter, v, large);          \
                return;                                                                   \
            }                                                                             \
        }                                                                                 \
        if (large && rep) {                                                               \
            dispatch_pf_gu_fused5<Q>(grid, stream, W, x_dev, y_inter, v);                 \
            return;                                                                       \
        }                                                                                 \
        if (rep)                                                                          \
            dispatch_pf_gu_fused<Q, true>(grid, stream, W, x_dev, y_inter, v);            \
        else                                                                              \
            dispatch_pf_gu_fused<Q, false>(grid, stream, W, x_dev, y_inter, v);           \
        return;
            Q4_PF_FUSED_CASE(GQ_Q2_0)
            Q4_PF_FUSED_CASE(GQ_Q2_K)
            Q4_PF_FUSED_CASE(GQ_Q3_K)
            Q4_PF_FUSED_CASE(GQ_Q4_K)
            Q4_PF_FUSED_CASE(GQ_Q5_K)
#undef Q4_PF_FUSED_CASE
            default: break;
        }
    }
    switch (gqt) {
#define Q4_PF_MIX_GATE_CASE(G)                                                            \
    case G:                                                                               \
        if (rep)                                                                          \
            dispatch_pf_gu_mixed_u<G, true>(uqt, grid, stream, W, x_dev, y_inter, v);     \
        else                                                                              \
            dispatch_pf_gu_mixed_u<G, false>(uqt, grid, stream, W, x_dev, y_inter, v);    \
        return;
        Q4_PF_MIX_GATE_CASE(GQ_Q2_0)
        Q4_PF_MIX_GATE_CASE(GQ_Q2_K)
        Q4_PF_MIX_GATE_CASE(GQ_Q3_K)
        Q4_PF_MIX_GATE_CASE(GQ_Q4_K)
        Q4_PF_MIX_GATE_CASE(GQ_Q5_K)
#undef Q4_PF_MIX_GATE_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad gate quant tag");
}

template <int QDT, bool REP>
void dispatch_pf_down_qt(bool large, const dim3& grid, cudaStream_t stream,
                         const GgufMoeSnapshot& W, const float* y_in, float* partial,
                         const GpuMoeGgufView& v, int col_base) {
    if (large) {
        moe_gguf_pf_down_kernel<QDT, true, REP><<<grid, 256, 0, stream>>>(
            W, y_in, partial, v.dn_group_slot, v.dn_group_offset, v.dn_group_routes,
            v.n_down_groups, v.route_orig, v.route_weight, v.orig_weight, col_base);
    } else {
        moe_gguf_pf_down_kernel<QDT, false, REP><<<grid, 256, 0, stream>>>(
            W, y_in, partial, v.group_slot, v.group_offset, v.group_routes, v.n_groups,
            v.route_orig, v.route_weight, v.orig_weight, col_base);
    }
}

void launch_pf_down(int qdt, bool large, const dim3& grid, cudaStream_t stream,
                    const GgufMoeSnapshot& W, const float* y_in, float* partial,
                    const GpuMoeGgufView& v, int col_base) {
    const bool rep = (W.repack_mask & 4u) != 0u;
    switch (qdt) {
#define Q4_PF_DN_CASE(Q)                                                                  \
    case Q:                                                                               \
        if (rep && moe_i8_path_enabled(Q) && l32::repackable(W.down_type)) {              \
            if constexpr (i8_pf_qt_supported(Q)) {                                        \
                dispatch_pf_down_i8<Q>(grid, stream, W, y_in, partial, v, col_base,       \
                                       large);                                            \
                return;                                                                   \
            }                                                                             \
        }                                                                                 \
        if (large && rep && l32::repackable(W.down_type)) {                               \
            dim3 g5 = grid;                                                               \
            g5.x = kMoeLargeColBlock / 256;                                               \
            dispatch_pf_down5<Q>(g5, stream, W, y_in, partial, v, col_base);              \
            return;                                                                       \
        }                                                                                 \
        if (rep && l32::repackable(W.down_type))                                          \
            dispatch_pf_down_qt<Q, true>(large, grid, stream, W, y_in, partial, v,        \
                                         col_base);                                       \
        else                                                                              \
            dispatch_pf_down_qt<Q, false>(large, grid, stream, W, y_in, partial, v,       \
                                          col_base);                                      \
        return;
        Q4_PF_DN_CASE(GQ_Q2_0)
        Q4_PF_DN_CASE(GQ_Q2_K)
        Q4_PF_DN_CASE(GQ_Q3_K)
        Q4_PF_DN_CASE(GQ_Q4_K)
        Q4_PF_DN_CASE(GQ_Q5_K)
#undef Q4_PF_DN_CASE
        default: break;
    }
    throw std::runtime_error("moe_gguf: bad down quant tag");
}

void require_view(const GpuMoeGgufView& v, bool need_groups, bool need_large,
                  const char* what) {
    if (!v.route_token || !v.route_slot || !v.route_orig || !v.route_weight ||
        !v.n_routes || !v.n_groups || !v.group_slot || !v.group_offset ||
        !v.group_routes || !v.host_mask)
        throw std::runtime_error(std::string(what) + ": schedule view not bound");
    if (need_large && (!v.dn_group_slot || !v.dn_group_offset || !v.dn_group_routes ||
                       !v.n_down_groups || !v.orig_weight))
        throw std::runtime_error(std::string(what) + ": large down schedule not bound");
    (void)need_groups;
}

}  // namespace

bool moe_gguf_type_supported(uint32_t ggml_type) {
    switch (ggml_type) {
        case GGUF_TYPE_Q2_0:
        case GGUF_TYPE_Q2_K:
        case GGUF_TYPE_Q3_K:
        case GGUF_TYPE_Q4_K:
        case GGUF_TYPE_Q5_K: return true;
        default: return false;
    }
}

GgufMoeSnapshot moe_gguf_snapshot(const GgufMoeGpu& w) { return snapshot_of(w); }

bool moe_gguf_large_oneshot_ok(const GgufMoeGpu& w) {
    const bool rep = (w.repack_mask & 3u) == 3u;
    return rep && w.gate_type == w.up_type && l32::repackable(w.gate_type);
}

void moe_gguf_launch_decode_stage(GpuMoeContext& ctx, const GgufMoeGpu& w,
                                  const float* x_dev, int T, int stage,
                                  cudaStream_t stream) {
    if (T <= 0 || T > 16)
        throw std::runtime_error("moe_gguf_launch_decode: T must be 1..16");
    const GgufMoeSnapshot W = snapshot_of(w);
    const int gqt = gguf_qt_of(W.gate_type, "gate");
    const int uqt = gguf_qt_of(W.up_type, "up");
    const int dqt = gguf_qt_of(W.down_type, "down");
    const GpuMoeGgufView v = gpu_moe_gguf_view(ctx);
    require_view(v, true, false, "moe_gguf_launch_decode");
    if (!v.partial_dev || !v.y_inter)
        throw std::runtime_error("moe_gguf_launch_decode: decode scratch not bound");
    const int nr_max = T * 8;
    const int mg = nr_max < 256 ? nr_max : 256;
    const bool gu_rep = (W.repack_mask & 3u) == 3u;
    if (stage <= 0) {
        subprof_begin("moe.gguf_gu", stream);
        if (dec_fast_qt(gqt) && dec_fast_qt(uqt) && gu_rep) {
            launch_dec_gate_up_fast(
                W, v, dim3(kGateOut / (kDecWarps * kDecGuRP), 1, mg), x_dev, v.y_inter,
                gqt, uqt, stream);
        } else {
            launch_dec_gate_up(W, v, dim3(kGateOut / (kDecWarps * kDecPairsPerWarp), 1, mg),
                               x_dev, v.y_inter, gqt, uqt, stream);
        }
        subprof_end("moe.gguf_gu", stream);
    }
    if (stage != 0) {
        subprof_begin("moe.gguf_dn", stream);
        const bool dn_rep = (W.repack_mask & 4u) != 0u;
        if (dec_fast_qt(dqt) && dn_rep) {
            launch_dec_down_fast(dqt,
                                 dim3(kDownOut / (kDecWarps * 2 * kDecFastRP), 1, mg),
                                 stream, W, v.y_inter, v.partial_dev, v);
        } else {
            launch_dec_down(dqt, dim3(kDownOut / (kDecWarps * kDecRowsPerWarp), 1, mg),
                            stream, W, v.y_inter, v.partial_dev, v);
        }
        subprof_end("moe.gguf_dn", stream);
    }
}

void moe_gguf_launch_decode(GpuMoeContext& ctx, const GgufMoeGpu& w,
                            const float* x_dev, int T, cudaStream_t stream) {
    moe_gguf_launch_decode_stage(ctx, w, x_dev, T, -1, stream);
}

void moe_gguf_launch_prefill(GpuMoeContext& ctx, const GgufMoeGpu& w,
                             const float* x_dev, int T, cudaStream_t stream) {
    if (T <= 0 || T * 8 > kRouteCap)
        throw std::runtime_error("moe_gguf_launch_prefill: T out of range");
    const GgufMoeSnapshot W = snapshot_of(w);
    const int gqt = gguf_qt_of(W.gate_type, "gate");
    const int uqt = gguf_qt_of(W.up_type, "up");
    const int dqt = gguf_qt_of(W.down_type, "down");
    const GpuMoeGgufView v = gpu_moe_gguf_view(ctx);
    require_view(v, true, false, "moe_gguf_launch_prefill");
    if (!v.pf_y_inter || !v.pf_partial)
        throw std::runtime_error("moe_gguf_launch_prefill: prefill scratch not bound");
    const int nr_max = T * 8;
    const int mg = max_groups_bound(nr_max);
    const dim3 g_gu(kGateOut / (kPfWarps * kPfRowsPerWarp), 1, mg);
    subprof_begin("moe.gguf_gu", stream);
    launch_pf_gate_up(W, v, g_gu, x_dev, v.pf_y_inter, gqt, uqt, stream);
    subprof_end("moe.gguf_gu", stream);
    const dim3 g_dn(kDownOut / (kPfWarps * kPfRowsPerWarp), 1, mg);
    subprof_begin("moe.gguf_dn", stream);
    launch_pf_down(dqt, false, g_dn, stream, W, v.pf_y_inter, v.pf_partial, v, 0);
    subprof_end("moe.gguf_dn", stream);
}

void moe_gguf_launch_prefill_pass(GpuMoeContext& ctx, const GgufMoeGpu& w,
                                  const float* x_dev, int T, cudaStream_t stream) {
    if (T <= 0 || T * 8 > kMoeLargeMaxRoutes)
        throw std::runtime_error("moe_gguf_launch_prefill_pass: T out of range");
    const GgufMoeSnapshot W = snapshot_of(w);
    const int gqt = gguf_qt_of(W.gate_type, "gate");
    const int uqt = gguf_qt_of(W.up_type, "up");
    const GpuMoeGgufView v = gpu_moe_gguf_view(ctx);
    require_view(v, true, false, "moe_gguf_launch_prefill_pass");
    if (!v.lp_y_inter)
        throw std::runtime_error("moe_gguf_launch_prefill_pass: large scratch not bound");
    const bool oneshot = moe_gguf_large_oneshot_ok(w);
    // One-shot (repacked gate==up): the gate/up kernel reads the complete
    // global group schedule (dn_group_*, built over all hot routes by the
    // plan kernel) in a single launch. Fallback (mixed/raw quant types) uses
    // the per-pass schedule with <= kMoeLargePassRoutes routes per pass.
    const int nr_max = oneshot ? (T * 8 < kMoeLargeMaxRoutes ? T * 8 : kMoeLargeMaxRoutes)
                               : kMoeLargePassRoutes;
    const int mg = max_groups_bound(nr_max);
    const dim3 g_gu(kGateOut / (kPfWarps * kPfRowsPerWarp), 1, mg);
    subprof_begin("moe.gguf_gu", stream);
    launch_pf_gate_up(W, v, g_gu, x_dev, v.lp_y_inter, gqt, uqt, stream, true);
    subprof_end("moe.gguf_gu", stream);
}

void moe_gguf_launch_prefill_down(GpuMoeContext& ctx, const GgufMoeGpu& w, int T,
                                  int col_block, cudaStream_t stream) {
    if (T <= 0 || T * 8 > kMoeLargeMaxRoutes)
        throw std::runtime_error("moe_gguf_launch_prefill_down: T out of range");
    if (col_block < 0 || col_block >= kMoeLargeColBlocks)
        throw std::runtime_error("moe_gguf_launch_prefill_down: col_block out of range");
    const GgufMoeSnapshot W = snapshot_of(w);
    const int dqt = gguf_qt_of(W.down_type, "down");
    const GpuMoeGgufView v = gpu_moe_gguf_view(ctx);
    require_view(v, true, true, "moe_gguf_launch_prefill_down");
    if (!v.lp_y_inter || !v.lp_partial)
        throw std::runtime_error("moe_gguf_launch_prefill_down: large scratch not bound");
    const int n_all = T * 8;
    const int mg = max_groups_bound(n_all);
    const dim3 g_dn(kMoeLargeColBlock / (kPfWarps * kPfRowsPerWarp), 1, mg);
    subprof_begin("moe.gguf_dn", stream);
    launch_pf_down(dqt, true, g_dn, stream, W, v.lp_y_inter, v.lp_partial, v,
                   col_block * kMoeLargeColBlock);
    subprof_end("moe.gguf_dn", stream);
}

}  // namespace q4
