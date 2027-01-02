#include "kernels/cuda/qsa.h"

#include "kernels/cuda/exl3_math.cuh"
#include "kernels/cuda/subprof.h"

#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace q4 {
namespace {

#define QSA_CUDA_TRY(expr)                                                                \
    do {                                                                                  \
        cudaError_t qsa_err__ = (expr);                                                   \
        if (qsa_err__ != cudaSuccess)                                                     \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(qsa_err__)); \
    } while (0)

constexpr int kE = 2048;
constexpr int kHeads = 16;
constexpr int kKvHeads = 2;
constexpr int kD = 256;
constexpr int kKvDim = kKvHeads * kD;  // 512
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxRow = 2 * kIdxDim;  // 256
constexpr int kPage = 128;
constexpr int kBudget = 2048;
constexpr int kPoolP = 4;
constexpr int kMaxSelPools = kBudget / kPoolP;  // 512
constexpr int kMaxKept = kMaxSelPools * kPoolP + kPoolP - 1;  // 2051
constexpr float kAttnScale = 0.0625f;  // fl(1/sqrtf(256))
constexpr float kIdxScale = 0.08838834764831845f;  // fl(1/sqrtf(128))
constexpr float kEps = 1e-6f;

__device__ __forceinline__ float h2f(uint16_t u) {
    return __half2float(__ushort_as_half(u));
}

// Wave 8B: read-only global loads with 256B L2 prefetch hint for the QSA
// verify cell streams (each cell reads contiguous K/V/scale chunks shared over
// multiple lanes / tokens).
__device__ __forceinline__ uint32_t qsa_ld_nc_l2_32(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint16_t qsa_ld_nc_l2_16(const void* p) {
    uint16_t v;
    asm volatile("ld.global.nc.L2::256B.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t qsa_ld_nc_l2_8(const void* p) {
    uint32_t v;
    asm volatile("ld.global.nc.L2::256B.u8 %0, [%1];" : "=r"(v) : "l"(p));
    return v & 0xFFu;
}


__device__ __forceinline__ uint16_t f2h(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

// Exact packed f16x2 subtraction (HADD2). Used by the integer->binary16
// magic-number conversion below.
__device__ __forceinline__ uint32_t qsa_hsub2_bits(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// Expand the 8 nibbles of r0 into two byte-packed words:
//   p0 = [n0, n1, n2, n3], p1 = [n4, n5, n6, n7] (each byte 0..15).
__device__ __forceinline__ void qsa_nibbles8_to_bytes(uint32_t r0, uint32_t& p0,
                                                       uint32_t& p1) {
    const uint32_t xlo = r0 & 0x0F0F0F0Fu;
    const uint32_t xhi = (r0 >> 4) & 0x0F0F0F0Fu;
    p0 = __byte_perm(xlo, xhi, 0x5140u);
    p1 = __byte_perm(xlo, xhi, 0x7362u);
}

// Convert 4 small non-negative integers (<=63) held one per byte of pbytes
// into two half2 words of (value - bias): binary16(1024 + u) has bit pattern
// 0x6400 | u exactly, and binary16(1024 + bias) likewise, so one exact HADD2
// per pair reproduces cvt.rn.f16x2.f32(float(u - bias), ...) bit-for-bit.
// magic_bias = packed half2(1024 + bias).
__device__ __forceinline__ void qsa_small4_to_h2(uint32_t pbytes, uint32_t magic_bias,
                                                 uint32_t& h01, uint32_t& h23) {
    const uint32_t m01 = __byte_perm(pbytes, 0u, 0x4140u) | 0x64006400u;
    const uint32_t m23 = __byte_perm(pbytes, 0u, 0x4342u) | 0x64006400u;
    h01 = qsa_hsub2_bits(m01, magic_bias);
    h23 = qsa_hsub2_bits(m23, magic_bias);
}

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// P5C-1 symmetric per-32 INT8 quantization with FP16 group scale.
// Each lane holds one element of a 32-element contiguous group (dim = 32*k+lane);
// warp_max_f gives the group amax, the f16 scale bits are stored once per group,
// and every lane stores its quantized int8 component.
constexpr float kInv127 = 1.0f / 127.0f;

__device__ __forceinline__ void quant_store_group(float v, int lane, int8_t* dst_q,
                                                  int q_off, uint16_t* dst_sc, int sc_idx) {
    const float amax = warp_max_f(fabsf(v));
    const uint16_t sb = f2h(amax * kInv127);
    const float s = h2f(sb);
    int qi = 0;
    if (s > 0.0f) {
        qi = __float2int_rn(v / s);
        qi = max(-127, min(127, qi));
    }
    dst_q[q_off + lane] = static_cast<int8_t>(qi);
    if (lane == 0) dst_sc[sc_idx] = sb;
}

// Phase 8V: M-RoPE lane component for the interleaved [11,11,10,0] sections
// (pair i takes t if i%3==0, h if i%3==1 else w). MROPE=false keeps the exact
// text path (all components equal the scalar cell position).
template <bool MROPE>
__device__ __forceinline__ float mrope_phi_base(int lane, int scalar_pos,
                                                const int32_t* p3) {
    if constexpr (!MROPE) {
        return float(scalar_pos);
    } else {
        return float(p3[lane % 3]);
    }
}

// RMSNorm + IMRoPE (exact shared arithmetic with warp_norm_rope_store<256>) then
// quantize the 256-dim vector into 8 per-32 int8 groups + f16 scales.
template <bool MROPE = false>
__device__ __forceinline__ void warp_norm_rope_quant_store_256(const float* __restrict__ src,
                                                               int8_t* __restrict__ dst_q,
                                                               uint16_t* __restrict__ dst_sc,
                                                               const float* __restrict__ gamma,
                                                               int pos, float theta_step, int lane,
                                                               const int32_t* p3 = nullptr) {
    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float x = src[lane + 32 * k];
        v[k] = x;
        ss = fmaf(x, x, ss);
    }
    ss = warp_sum_f(ss);
    const float r = 1.0f / sqrtf(ss / 256.0f + kEps);
#pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = (v[k] * r) * gamma[lane + 32 * k];
    float phi = mrope_phi_base<MROPE>(lane, pos, p3);
    for (int j = 0; j < lane; ++j) phi *= theta_step;
    const float cs = cosf(phi);
    const float sn = sinf(phi);
    const float x0 = v[0], x1 = v[1];
    v[0] = fmaf(x0, cs, -(x1 * sn));
    v[1] = fmaf(x0, sn, (x1 * cs));
#pragma unroll
    for (int k = 0; k < 8; ++k) quant_store_group(v[k], lane, dst_q, 32 * k, dst_sc, k);
}

// Plain 256-dim quantized store (V cache): 8 per-32 groups.
__device__ __forceinline__ void warp_quant_store_256(const float* __restrict__ src,
                                                     int8_t* __restrict__ dst_q,
                                                     uint16_t* __restrict__ dst_sc, int lane) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = src[lane + 32 * k];
        const float amax = warp_max_f(fabsf(v));
        const uint16_t sb = f2h(amax * kInv127);
        const float s = h2f(sb);
        int qi = 0;
        if (s > 0.0f) {
            qi = __float2int_rn(v / s);
            qi = max(-127, min(127, qi));
        }
        dst_q[32 * k + lane] = static_cast<int8_t>(qi);
        if (lane == 0) dst_sc[k] = sb;
    }
}

// Plain 128-dim quantized store (raw indexer keys): 4 per-32 groups.
__device__ __forceinline__ void warp_quant_store_128(const float* __restrict__ src,
                                                     int8_t* __restrict__ dst_q,
                                                     uint16_t* __restrict__ dst_sc, int lane) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v = src[lane + 32 * k];
        const float amax = warp_max_f(fabsf(v));
        const uint16_t sb = f2h(amax * kInv127);
        const float s = h2f(sb);
        int qi = 0;
        if (s > 0.0f) {
            qi = __float2int_rn(v / s);
            qi = max(-127, min(127, qi));
        }
        dst_q[32 * k + lane] = static_cast<int8_t>(qi);
        if (lane == 0) dst_sc[k] = sb;
    }
}

template <int W, bool OutHalf, bool MROPE = false>
__device__ __forceinline__ void warp_norm_rope_store(const float* __restrict__ src,
                                                     void* __restrict__ dstp,
                                                     const float* __restrict__ gamma,
                                                     int pos, float theta_step, int lane,
                                                     const int32_t* p3 = nullptr) {
    static_assert(W == 128 || W == 256, "W must be 128 or 256");
    constexpr int K = W / 32;
    float v[K];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float x = src[lane + 32 * k];
        v[k] = x;
        ss = fmaf(x, x, ss);
    }
    ss = warp_sum_f(ss);
    const float mean = ss / float(W);
    const float r = 1.0f / sqrtf(mean + kEps);
#pragma unroll
    for (int k = 0; k < K; ++k) v[k] = (v[k] * r) * gamma[lane + 32 * k];
    // IMRoPE (text token: all active components equal position p, e never
    // selected by [11,11,10,0]): pair dims lane and lane+32. M-RoPE reads the
    // token's (t,h,w) triple from p3 for the lane's interleaved component.
    float phi = mrope_phi_base<MROPE>(lane, pos, p3);
    for (int j = 0; j < lane; ++j) phi *= theta_step;
    const float cs = cosf(phi);
    const float sn = sinf(phi);
    const float x0 = v[0], x1 = v[1];
    v[0] = fmaf(x0, cs, -(x1 * sn));
    v[1] = fmaf(x0, sn, (x1 * cs));
#pragma unroll
    for (int k = 0; k < K; ++k) {
        if (OutHalf) {
            reinterpret_cast<uint16_t*>(dstp)[lane + 32 * k] = f2h(v[k]);
        } else {
            reinterpret_cast<float*>(dstp)[lane + 32 * k] = v[k];
        }
    }
}

__global__ void set_pos_kernel(int32_t* pos_dev, int pos0) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *pos_dev = pos0;
}

template <bool MROPE = false>
__global__ void qsa_q_prepare_kernel(const float* __restrict__ qg,
                                     const float* __restrict__ q_norm_g,
                                     float* __restrict__ qn, float theta_step, int T,
                                     const int32_t* __restrict__ pos_dev,
                                     const int32_t* __restrict__ p3,
                                     const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / kHeads;
    const int h = blk % kHeads;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int slot = pos0 + t;
    const int lane = threadIdx.x & 31;
    const float* src = qg + size_t(t) * 8192 + h * 512;
    float* dst = qn + (size_t(t) * kHeads + h) * kD;
    const int32_t* tokp = nullptr;
    int eff = slot;
    if constexpr (MROPE) {
        tokp = p3 + 3 * size_t(slot);
    } else {
        eff += (rope_off != nullptr) ? *rope_off : 0;
    }
    warp_norm_rope_store<256, false, MROPE>(src, dst, q_norm_g, eff, theta_step, lane,
                                            tokp);
}

template <bool PREFILL, bool MROPE = false>
__global__ void qsa_kv_index_kernel(const float* __restrict__ kproj,
                                    const float* __restrict__ vproj,
                                    const float* __restrict__ idx_qk,
                                    const float* __restrict__ k_norm_g,
                                    const float* __restrict__ iq_norm_g,
                                    int8_t* __restrict__ k_pool,
                                    uint16_t* __restrict__ k_scale,
                                    int8_t* __restrict__ v_pool,
                                    uint16_t* __restrict__ v_scale,
                                    int8_t* __restrict__ raw_buf,
                                    uint16_t* __restrict__ raw_sc,
                                    const int32_t* __restrict__ pt,
                                    float* __restrict__ qidx, float theta_step,
                                    const int32_t* __restrict__ pos_dev, int T,
                                    const int32_t* __restrict__ p3,
                                    const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / 9;
    const int role = blk % 9;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int lane = threadIdx.x & 31;
    const int pos = pos0 + t;
    const int page = pt[pos >> 7];
    const int off = pos & 127;
    const size_t cell = size_t(page) * kPage + size_t(off);
    int eff = pos;
    if constexpr (!MROPE) eff += (rope_off != nullptr) ? *rope_off : 0;
    if (role < 2) {
        const int g = role;
        const float* src = kproj + size_t(t) * kKvDim + g * kD;
        const int32_t* tokp = nullptr;
        if constexpr (MROPE) tokp = p3 + 3 * size_t(pos);
        warp_norm_rope_quant_store_256<MROPE>(src, k_pool + cell * kKvDim + g * kD,
                                              k_scale + cell * 16 + g * 8, k_norm_g, eff,
                                              theta_step, lane, tokp);
    } else if (role < 4) {
        const int g = role - 2;
        const float* src = vproj + size_t(t) * kKvDim + g * kD;
        warp_quant_store_256(src, v_pool + cell * kKvDim + g * kD,
                             v_scale + cell * 16 + g * 8, lane);
    } else if (role < 8) {
        const int j = role - 4;
        const float* src = idx_qk + size_t(t) * 640 + j * kIdxDim;
        float* dst = qidx + (size_t(t) * kIdxHeads + j) * kIdxDim;
        const int32_t* tokp = nullptr;
        if constexpr (MROPE) tokp = p3 + 3 * size_t(pos);
        warp_norm_rope_store<128, false, MROPE>(src, dst, iq_norm_g, eff, theta_step, lane,
                                                tokp);
    } else {
        const float* src = idx_qk + size_t(t) * 640 + 512;
        const size_t roff = PREFILL ? size_t(t)
                                    : (size_t(pos) & size_t(kQsaRawRing - 1));
        warp_quant_store_128(src, raw_buf + roff * kIdxRow, raw_sc + roff * 4, lane);
    }
}

// Completes one pool ending at the token's position (p+1)%4 == 0. Raw keys
// are read from the per-layer raw ring and the pooled key is stored in the
// compact contiguous per-pool array at pool index j = p>>2.
template <bool MROPE = false>
__global__ void qsa_pool_kernel(const int8_t* __restrict__ idx_ring,
                                const uint16_t* __restrict__ idx_ring_sc,
                                int8_t* __restrict__ idx_pool,
                                uint16_t* __restrict__ idx_scale,
                                const float* __restrict__ ik_norm_g,
                                float theta_step, const int32_t* __restrict__ pos_dev, int T,
                                const int32_t* __restrict__ p3,
                                const int32_t* __restrict__ rope_off) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int p = pos0 + t;
    if (((p + 1) & 3) != 0) return;
    if (p < 3) return;
    const int lane = threadIdx.x & 31;
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < kPoolP; ++m) {
        const int cidx = p - 3 + m;
        const size_t roff = size_t(cidx) & size_t(kQsaRawRing - 1);
        const int8_t* raw = idx_ring + roff * kIdxRow;
        const uint16_t* sc = idx_ring_sc + roff * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            r[k] += float(raw[32 * k + lane]) * h2f(sc[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= 0.25f;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(r[k], r[k], ss);
    ss = warp_sum_f(ss);
    const float inv = 1.0f / sqrtf(ss / 128.0f + kEps);
    // RMSNorm then IMRoPE at the first member's position (text: p_first).
    const int p_first = p - 3;
    const int32_t* f3 = nullptr;
    int eff_first = p_first;
    if constexpr (MROPE) {
        f3 = p3 + 3 * size_t(p_first);
    } else {
        eff_first += (rope_off != nullptr) ? *rope_off : 0;
    }
    float phi = mrope_phi_base<MROPE>(lane, eff_first, f3);
    for (int j = 0; j < lane; ++j) phi *= theta_step;
    const float cs = cosf(phi);
    const float sn = sinf(phi);
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = (r[k] * inv) * ik_norm_g[lane + 32 * k];
    const float x0 = r[0], x1 = r[1];
    r[0] = fmaf(x0, cs, -(x1 * sn));
    r[1] = fmaf(x0, sn, (x1 * cs));
    const size_t j = size_t(p >> 2);
    int8_t* dst = idx_pool + j * 128;
    uint16_t* dsc = idx_scale + j * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) quant_store_group(r[k], lane, dst, 32 * k, dsc, k);
}

// INT8 prefill pool completion: raw keys from the shared chunk scratch for
// cidx >= pos0, earlier raw keys from the per-layer ring; pooled key and its
// 4 f16 scales land in the compact per-pool arrays at j = p>>2.
template <bool MROPE = false>
__global__ void qsa_pool_int8_prefill_kernel(
    const int8_t* __restrict__ idx_ring, const uint16_t* __restrict__ idx_ring_sc,
    const int8_t* __restrict__ idx_raw, const uint16_t* __restrict__ idx_raw_sc,
    int8_t* __restrict__ idx_pool, uint16_t* __restrict__ idx_scale,
    const float* __restrict__ ik_norm_g, float theta_step,
    const int32_t* __restrict__ pos_dev, int pos0_arg, int T,
    const int32_t* __restrict__ p3 = nullptr) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int p = pos0 + t;
    if (((p + 1) & 3) != 0) return;
    if (p < 3) return;
    const int lane = threadIdx.x & 31;
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < kPoolP; ++m) {
        const int cidx = p - 3 + m;
        const int8_t* kvbase;
        const uint16_t* scbase;
        size_t off;
        if (cidx < pos0) {
            off = size_t(cidx) & size_t(kQsaRawRing - 1);
            kvbase = idx_ring;
            scbase = idx_ring_sc;
        } else {
            off = size_t(cidx - pos0);
            kvbase = idx_raw;
            scbase = idx_raw_sc;
        }
        const int8_t* raw = kvbase + off * kIdxRow;
        const uint16_t* sc = scbase + off * 4;
#pragma unroll
        for (int k = 0; k < 4; ++k)
            r[k] += float(raw[32 * k + lane]) * h2f(sc[k]);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= 0.25f;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(r[k], r[k], ss);
    ss = warp_sum_f(ss);
    const float inv = 1.0f / sqrtf(ss / 128.0f + kEps);
    const int p_first = p - 3;
    const int32_t* f3 = nullptr;
    if constexpr (MROPE) f3 = p3 + 3 * size_t(p_first);
    float phi = mrope_phi_base<MROPE>(lane, p_first, f3);
    for (int j = 0; j < lane; ++j) phi *= theta_step;
    const float cs = cosf(phi);
    const float sn = sinf(phi);
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = (r[k] * inv) * ik_norm_g[lane + 32 * k];
    const float x0 = r[0], x1 = r[1];
    r[0] = fmaf(x0, cs, -(x1 * sn));
    r[1] = fmaf(x0, sn, (x1 * cs));
    const size_t j = size_t(p >> 2);
    int8_t* dst = idx_pool + j * 128;
    uint16_t* dsc = idx_scale + j * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) quant_store_group(r[k], lane, dst, 32 * k, dsc, k);
}

__device__ __forceinline__ int block_sum_int(int v, int* sh) {
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    int s = 0;
    if (tid == 0) {
        for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += sh[i];
        sh[0] = s;
    }
    __syncthreads();
    const int out = sh[0];
    __syncthreads();
    return out;
}

// Indexer pool scores: one warp per pool, lane owns 4 contiguous dims (coalesced
// 8B loads of the pooled key row, reused across all 4 indexer heads). Grid is
// T * kScoreBlocks blocks; only the first n_vis pools per token are scored.
constexpr int kScoreBlocks = 16;
__global__ void __launch_bounds__(128) qsa_pool_score_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, float* __restrict__ pool_scores,
    int max_pools, int T, const int32_t* __restrict__ pos_dev) {
    const int t = blockIdx.x / kScoreBlocks;
    const int part = blockIdx.x % kScoreBlocks;
    if (t >= T) return;
    const int p = (*pos_dev) + t;
    const int n_vis = (p + 1) >> 2;
    if (n_vis <= kMaxSelPools) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* qbase = qidx + size_t(t) * kIdxHeads * kIdxDim;
    float qreg[4][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(qbase + h * kIdxDim + lane * 4);
        qreg[h][0] = qv.x; qreg[h][1] = qv.y; qreg[h][2] = qv.z; qreg[h][3] = qv.w;
    }
    const int w0 = part * 4 + warp;  // 0..31 within this token
    for (int j = w0; j < n_vis; j += kScoreBlocks * 4) {
        const uint32_t raw =
            *reinterpret_cast<const uint32_t*>(idx_pool + size_t(j) * 128 + lane * 4);
        const float s = h2f(idx_scale[size_t(j) * 4 + (lane >> 3)]);
        const float f0 = float(static_cast<int8_t>(raw)) * s;
        const float f1 = float(static_cast<int8_t>(raw >> 8)) * s;
        const float f2 = float(static_cast<int8_t>(raw >> 16)) * s;
        const float f3 = float(static_cast<int8_t>(raw >> 24)) * s;
        float a = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float dot = fmaf(qreg[h][0], f0, fmaf(qreg[h][1], f1, fmaf(qreg[h][2], f2, qreg[h][3] * f3)));
            dot = warp_sum_f(dot);
            a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
        }
        if (lane == 0) pool_scores[size_t(t) * max_pools + j] = a;
    }
}

// Linear/decode multi-CTA pool-score kernel: identical per-(t,j) body to
// qsa_pool_score_kernel (one warp owns pool j, fixed h=0..3 fmaf + warp_sum_f
// + ReLU/kIdxScale order), but a 2-D grid (pool-worker block, token) so
// decode fills all SMs instead of T * kScoreBlocks CTAs. Every (t,j) is
// still computed by exactly one warp in the same arithmetic order, so
// pool_scores is bit-identical.
__global__ void __launch_bounds__(128) qsa_pool_score_multi_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, float* __restrict__ pool_scores,
    int max_pools, int T, const int32_t* __restrict__ pos_dev) {
    const int part = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T) return;
    const int p = (*pos_dev) + t;
    const int n_vis = (p + 1) >> 2;
    if (n_vis <= kMaxSelPools) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* qbase = qidx + size_t(t) * kIdxHeads * kIdxDim;
    float qreg[4][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(qbase + h * kIdxDim + lane * 4);
        qreg[h][0] = qv.x; qreg[h][1] = qv.y; qreg[h][2] = qv.z; qreg[h][3] = qv.w;
    }
    const int w0 = part * 4 + warp;
    const int wstride = int(gridDim.x) * 4;
    for (int j = w0; j < n_vis; j += wstride) {
        const uint32_t raw =
            *reinterpret_cast<const uint32_t*>(idx_pool + size_t(j) * 128 + lane * 4);
        const float s = h2f(idx_scale[size_t(j) * 4 + (lane >> 3)]);
        const float f0 = float(static_cast<int8_t>(raw)) * s;
        const float f1 = float(static_cast<int8_t>(raw >> 8)) * s;
        const float f2 = float(static_cast<int8_t>(raw >> 16)) * s;
        const float f3 = float(static_cast<int8_t>(raw >> 24)) * s;
        float a = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float dot = fmaf(qreg[h][0], f0, fmaf(qreg[h][1], f1, fmaf(qreg[h][2], f2, qreg[h][3] * f3)));
            dot = warp_sum_f(dot);
            a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
        }
        if (lane == 0) pool_scores[size_t(t) * max_pools + j] = a;
    }
}

// Phase 7C-5B: vectorized (float4) radix select shared by linear and tree
// kernels. Uses per-warp 256-bin histograms with __match_any_sync leader
// aggregation for n_vis > 2048 (no shared atomics), and a single 256-bin
// atomic histogram for small n_vis. Exact same 4-pass float-bit threshold and
// ordered emit as the legacy implementation (scores stride is 16B aligned via
// QsaContext::max_pools rounding to a multiple of 4).
struct QsaSelShared {
    int32_t s_sel[512];
    int s_gt[16], s_eq[16];
    union {
        unsigned sw_hist[16][256];
        // Phase 8D (F1): shared candidate staging for exact sampled top-512.
        struct {
            uint32_t cand_val[2560];
            uint32_t cand_idx[2560];
        } f1;
    } U;
    unsigned sh_hist[256];
    unsigned sh_prefix;
    int sh_rank;
    uint32_t bitmap[2048];  // up to 65536 pools (ctx 262144)
    int f1_cnt;
    int f1_flag;
};

__device__ __forceinline__ unsigned qsa_clamp_bits(float v) {
    unsigned b = __float_as_uint(v);
    if (b > 0x7f800000u) b = 0x7f800000u;
    return b;
}

// Phase 8D (F1): exact shared radix select over a small shared key array.
// Finds the rank-th largest key among entries where (!use_filter ||
// vals[i] == filter_val); key = select_idx ? idxs[i] : vals[i]. Returns the
// exact threshold bits out_thr and the tie rank out_rem (>=1) within equal
// keys, using the same strict bit order and tie rule as the full-row radix.
__device__ __forceinline__ void qsa_f1_radix_select(
    QsaSelShared& S, const uint32_t* __restrict__ vals,
    const uint32_t* __restrict__ idxs, int n, int rank, uint32_t filter_val,
    bool use_filter, bool select_idx, uint32_t& out_thr, int& out_rem) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    constexpr unsigned kMasks[4] = {0u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    unsigned prefix = 0u;
    int r = rank;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned mask = kMasks[pass];
        if (tid < 256) S.sh_hist[tid] = 0u;
        __syncthreads();
        for (int i = tid; i < n; i += int(blockDim.x)) {
            if (use_filter && vals[i] != filter_val) continue;
            const uint32_t key = select_idx ? idxs[i] : vals[i];
            if ((key & mask) == prefix)
                atomicAdd(&S.sh_hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        int v_save = 0, c_save = 0, bin_save = 0;
        if (tid < 256) {
            bin_save = 255 - tid;
            c_save = int(S.sh_hist[bin_save]);
            int v = c_save;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int u = __shfl_up_sync(0xffffffffu, v, off);
                if (lane >= off) v += u;
            }
            v_save = v;
            if (lane == 31) S.s_gt[warp] = v;
        }
        __syncthreads();
        if (tid < 256) {
            int wbase = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w)
                if (w < warp) wbase += S.s_gt[w];
            const int incl = wbase + v_save;
            const int excl = incl - c_save;
            if (excl < r && incl >= r) {
                S.sh_prefix = prefix | (uint32_t(bin_save) << shift);
                S.sh_rank = r - excl;
            }
        }
        __syncthreads();
        prefix = S.sh_prefix;
        r = S.sh_rank;
    }
    out_thr = prefix;
    out_rem = r;
}

// Phase 8D (F1): exact stateless self-sampling top-512 select. One sector-
// sampled (1/32) pass estimates a safe lower-bit threshold; one full-row pass
// stages every value >= that threshold (<=2560) certification-guaranteed; an
// exact shared radix select resolves the threshold and equal-value ties by
// index order; a shared bitmap emits selected pools in ascending index order
// (bit-identical result to the 4-pass full-row radix). Returns false (caller
// runs the exact full-row radix fallback) when the sample bracket or staging
// capacity cannot certify the result.
__device__ __forceinline__ bool qsa_select_core_f1(
    QsaSelShared& S, const float* __restrict__ scores,
    int32_t* __restrict__ sel_pools_row, int32_t* __restrict__ sel_count_p,
    int32_t* __restrict__ kept_cells_row, int32_t* __restrict__ kept_count_p,
    int n_cells, int n_vis, int tail) {
    constexpr int kCap = 2560;
    const int tid = threadIdx.x;
    if (n_vis > 65536) return false;
    // (1) sector-aligned sample (every 32nd float, 1/32 of the row).
    const int S_n = (n_vis + 31) >> 5;
    if (S_n < 1 || S_n > kCap) return false;
    for (int sidx = tid; sidx < S_n; sidx += int(blockDim.x))
        S.U.f1.cand_val[sidx] = qsa_clamp_bits(scores[sidx * 32]);
    __syncthreads();
    const int target = 1200;
    int r_s = int((long long)target * S_n + (n_vis >> 1)) / n_vis;
    if (r_s < 1) r_s = 1;
    if (r_s > S_n) r_s = S_n;
    uint32_t lo_bits = 0u;
    int dummy_rem = 0;
    qsa_f1_radix_select(S, S.U.f1.cand_val, nullptr, S_n, r_s, 0u, false, false,
                        lo_bits, dummy_rem);
    // (2) single full-row pass: stage all values with clamped bits >= lo_bits.
    if (tid == 0) S.f1_cnt = 0;
    __syncthreads();
    auto stage_one = [&](int i, float v) {
        const uint32_t b = qsa_clamp_bits(v);
        if (b >= lo_bits) {
            const int pos = atomicAdd(&S.f1_cnt, 1);
            if (pos < kCap) {
                S.U.f1.cand_val[pos] = b;
                S.U.f1.cand_idx[pos] = uint32_t(i);
            }
        }
    };
    {
        const int step = int(blockDim.x) * 4;
        for (int base = tid * 4; base < n_vis; base += step) {
            const int lim = n_vis - base;
            if (lim >= 4) {
                const float4 v = *reinterpret_cast<const float4*>(scores + base);
                stage_one(base, v.x);
                stage_one(base + 1, v.y);
                stage_one(base + 2, v.z);
                stage_one(base + 3, v.w);
            } else {
                for (int k = 0; k < lim; ++k) stage_one(base + k, scores[base + k]);
            }
        }
    }
    __syncthreads();
    const int cnt = S.f1_cnt;
    if (cnt < kMaxSelPools || cnt > kCap) return false;
    // (3) exact threshold + equal-value tie count over staged candidates.
    uint32_t thr = 0u;
    int eq_need = 0;
    qsa_f1_radix_select(S, S.U.f1.cand_val, S.U.f1.cand_idx, cnt, kMaxSelPools, 0u,
                        false, false, thr, eq_need);
    if (tid == 0) S.f1_flag = 0;
    __syncthreads();
    for (int i = tid; i < cnt; i += int(blockDim.x))
        if (S.U.f1.cand_val[i] == thr) atomicAdd(&S.f1_flag, 1);
    __syncthreads();
    const int cnt_eq = S.f1_flag;
    if (eq_need < 1 || eq_need > cnt_eq) return false;
    // (4) mark the exact top-512 set in the pool bitmap.
    const int nwords = (n_vis + 31) >> 5;
    for (int w = tid; w < nwords; w += int(blockDim.x)) S.bitmap[w] = 0u;
    __syncthreads();
    for (int i = tid; i < cnt; i += int(blockDim.x)) {
        if (S.U.f1.cand_val[i] > thr) {
            const uint32_t idx = S.U.f1.cand_idx[i];
            atomicOr(&S.bitmap[idx >> 5], 1u << (idx & 31));
        }
    }
    if (eq_need == cnt_eq) {
        for (int i = tid; i < cnt; i += int(blockDim.x)) {
            if (S.U.f1.cand_val[i] == thr) {
                const uint32_t idx = S.U.f1.cand_idx[i];
                atomicOr(&S.bitmap[idx >> 5], 1u << (idx & 31));
            }
        }
    } else {
        // Pick the earliest eq_need indices (ascending index == rank
        // cnt_eq-eq_need+1 in descending index order; indices are unique).
        uint32_t idx_thr = 0u;
        int idx_rem = 0;
        qsa_f1_radix_select(S, S.U.f1.cand_val, S.U.f1.cand_idx, cnt,
                            cnt_eq - eq_need + 1, thr, true, true, idx_thr, idx_rem);
        for (int i = tid; i < cnt; i += int(blockDim.x)) {
            if (S.U.f1.cand_val[i] == thr && S.U.f1.cand_idx[i] <= idx_thr) {
                const uint32_t idx = S.U.f1.cand_idx[i];
                atomicOr(&S.bitmap[idx >> 5], 1u << (idx & 31));
            }
        }
    }
    __syncthreads();
    // (5) emit selected pools in ascending index order via bitmap scan.
    {
        const int lane = tid & 31;
        const int warp = tid >> 5;
        const int WPT = (nwords + int(blockDim.x) - 1) / int(blockDim.x);
        int my_cnt = 0;
        const int w0 = tid * WPT;
        const int w1 = (w0 + WPT < nwords) ? (w0 + WPT) : nwords;
        for (int w = w0; w < w1; ++w) my_cnt += __popc(S.bitmap[w]);
        int v = my_cnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int u = __shfl_up_sync(0xffffffffu, v, off);
            if (lane >= off) v += u;
        }
        if (lane == 31) S.s_gt[warp] = v;
        __syncthreads();
        int wbase = 0;
#pragma unroll
        for (int w = 0; w < 16; ++w)
            if (w < warp) wbase += S.s_gt[w];
        int pos = wbase + (v - my_cnt);
        for (int w = w0; w < w1; ++w) {
            uint32_t bits = S.bitmap[w];
            const int widx = w * 32;
            while (bits) {
                const int bit = __ffs(int(bits)) - 1;
                bits &= bits - 1;
                const int pool = widx + bit;
                if (pool < n_vis && pos < kMaxSelPools) sel_pools_row[pos] = pool;
                ++pos;
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < kMaxSelPools * kPoolP; i += int(blockDim.x)) {
        const int pool = sel_pools_row[i / kPoolP];
        kept_cells_row[i] = pool * kPoolP + (i % kPoolP);
    }
    if (tid < tail) kept_cells_row[kMaxSelPools * kPoolP + tid] = n_vis * kPoolP + tid;
    if (tid == 0) {
        *kept_count_p = kMaxSelPools * kPoolP + tail;
        *sel_count_p = kMaxSelPools;
    }
    return true;
}

// Exact 4-pass full-row radix select (fallback path, unchanged algorithm).
__device__ __forceinline__ void qsa_select_core_radix(
    QsaSelShared& S, const float* __restrict__ scores,
    int32_t* __restrict__ sel_pools_row, int32_t* __restrict__ sel_count_p,
    int32_t* __restrict__ kept_cells_row, int32_t* __restrict__ kept_count_p,
    int n_cells, int n_vis, int tail) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (tid == 0) {
        S.sh_prefix = 0u;
        S.sh_rank = kMaxSelPools;
    }
    __syncthreads();
    constexpr unsigned kMasks[4] = {0u, 0xFF000000u, 0xFFFF0000u, 0xFFFFFF00u};
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - 8 * pass;
        const unsigned mask = kMasks[pass];
        const unsigned prefix = S.sh_prefix;
        if (n_vis <= 2048) {
            if (tid < 256) S.sh_hist[tid] = 0u;
            __syncthreads();
            const int step = int(blockDim.x) * 4;
            for (int base = tid * 4; base < n_vis; base += step) {
                const int lim = n_vis - base;
                if (lim >= 4) {
                    const float4 v = *reinterpret_cast<const float4*>(scores + base);
                    const unsigned b0 = __float_as_uint(v.x);
                    const unsigned b1 = __float_as_uint(v.y);
                    const unsigned b2 = __float_as_uint(v.z);
                    const unsigned b3 = __float_as_uint(v.w);
                    const unsigned bb[4] = {b0, b1, b2, b3};
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        unsigned b = bb[k];
                        if (b > 0x7f800000u) b = 0x7f800000u;
                        if ((b & mask) == prefix)
                            atomicAdd(&S.sh_hist[(b >> shift) & 0xFFu], 1u);
                    }
                } else {
                    for (int j = base; j < n_vis; ++j) {
                        unsigned b = __float_as_uint(scores[j]);
                        if (b > 0x7f800000u) b = 0x7f800000u;
                        if ((b & mask) == prefix)
                            atomicAdd(&S.sh_hist[(b >> shift) & 0xFFu], 1u);
                    }
                }
            }
            __syncthreads();
        } else {
            for (int i = tid; i < 16 * 256; i += int(blockDim.x))
                reinterpret_cast<unsigned*>(S.U.sw_hist)[i] = 0u;
            __syncthreads();
            const int step = int(blockDim.x) * 4;
            auto add_bin = [&](float v, bool valid) {
                unsigned bin;
                if (valid) {
                    unsigned b = __float_as_uint(v);
                    if (b > 0x7f800000u) b = 0x7f800000u;
                    bin = ((b & mask) == prefix) ? ((b >> shift) & 0xFFu) : 256u;
                } else {
                    bin = 257u + unsigned(lane);
                }
                const unsigned grp = __match_any_sync(0xffffffffu, bin);
                if (lane == (__ffs(grp) - 1) && bin < 256u)
                    S.U.sw_hist[warp][bin] += __popc(grp);
            };
            for (int base0 = 0; base0 < n_vis; base0 += step) {
                const int base = base0 + tid * 4;
                const int lim = n_vis - base;
                if (lim >= 4) {
                    const float4 v = *reinterpret_cast<const float4*>(scores + base);
                    add_bin(v.x, true);
                    add_bin(v.y, true);
                    add_bin(v.z, true);
                    add_bin(v.w, true);
                } else {
                    add_bin((base < n_vis) ? scores[base] : 0.0f, base < n_vis);
                    add_bin((base + 1 < n_vis) ? scores[base + 1] : 0.0f,
                            base + 1 < n_vis);
                    add_bin((base + 2 < n_vis) ? scores[base + 2] : 0.0f,
                            base + 2 < n_vis);
                    add_bin((base + 3 < n_vis) ? scores[base + 3] : 0.0f,
                            base + 3 < n_vis);
                }
            }
            __syncthreads();
            if (tid < 256) {
                unsigned ssum = 0u;
                for (int w = 0; w < 16; ++w) ssum += S.U.sw_hist[w][tid];
                S.sh_hist[tid] = ssum;
            }
            __syncthreads();
        }
        if (tid < 32) {
            const int r = S.sh_rank;
            const int bhi = 255 - lane * 8;
            int gsum = 0;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) gsum += int(S.sh_hist[bhi - jj]);
            int incl = gsum;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xffffffffu, incl, off);
                if (lane >= off) incl += v;
            }
            const unsigned ge = __ballot_sync(0xffffffffu, incl >= r);
            const int l = __ffs(ge) - 1;
            int chosen = 0, newrank = r;
            if (lane == l) {
                int rem = r - (incl - gsum);
                int cum = 0;
                for (int jj = 0; jj < 8; ++jj) {
                    const int b = bhi - jj;
                    const int c = int(S.sh_hist[b]);
                    if (cum + c >= rem) {
                        chosen = b;
                        newrank = rem - cum;
                        break;
                    }
                    cum += c;
                }
            }
            chosen = __shfl_sync(0xffffffffu, chosen, l);
            newrank = __shfl_sync(0xffffffffu, newrank, l);
            if (lane == 0) {
                S.sh_prefix = prefix | (unsigned(chosen) << shift);
                S.sh_rank = newrank;
            }
        }
        __syncthreads();
    }
    const unsigned thr = S.sh_prefix;
    const int chunk4 = ((n_vis + 3) / 4 + int(blockDim.x) - 1) / int(blockDim.x);
    const int j0 = tid * chunk4 * 4;
    const int j1 = (j0 + chunk4 * 4 < n_vis) ? (j0 + chunk4 * 4) : n_vis;
    int ngt = 0, neq = 0;
    for (int p = j0; p < j1; p += 4) {
        if (p + 3 < j1) {
            const float4 v = *reinterpret_cast<const float4*>(scores + p);
            const unsigned b0 = __float_as_uint(v.x);
            const unsigned b1 = __float_as_uint(v.y);
            const unsigned b2 = __float_as_uint(v.z);
            const unsigned b3 = __float_as_uint(v.w);
            if (b0 > thr) ++ngt; else if (b0 == thr) ++neq;
            if (b1 > thr) ++ngt; else if (b1 == thr) ++neq;
            if (b2 > thr) ++ngt; else if (b2 == thr) ++neq;
            if (b3 > thr) ++ngt; else if (b3 == thr) ++neq;
        } else {
            for (int j = p; j < j1; ++j) {
                const unsigned b = __float_as_uint(scores[j]);
                if (b > thr) ++ngt;
                else if (b == thr) ++neq;
            }
        }
    }
    int gt = ngt, eq = neq;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int g2 = __shfl_up_sync(0xffffffffu, gt, off);
        const int e2 = __shfl_up_sync(0xffffffffu, eq, off);
        if (lane >= off) { gt += g2; eq += e2; }
    }
    if (lane == 31) { S.s_gt[warp] = gt; S.s_eq[warp] = eq; }
    __syncthreads();
    int gpre = 0, epre = 0, total_gt = 0;
#pragma unroll
    for (int wi = 0; wi < 16; ++wi) {
        const int gtot = S.s_gt[wi];
        const int etot = S.s_eq[wi];
        if (wi < warp) { gpre += gtot; epre += etot; }
        total_gt += gtot;
    }
    const int gt_base = gpre + (gt - ngt);
    const int eq_base = epre + (eq - neq);
    int need = kMaxSelPools - total_gt;
    if (need < 0) need = 0;
    int ties_left = need - eq_base;
    if (ties_left < 0) ties_left = 0;
    if (ties_left > neq) ties_left = neq;
    int pos = gt_base + (eq_base < need ? eq_base : need);
    auto emit_one = [&](int idx, float val) {
        const unsigned b = __float_as_uint(val);
        bool take = (b > thr);
        if (!take && b == thr && ties_left > 0) { take = true; --ties_left; }
        if (take) {
            if (pos < kMaxSelPools) {
                S.s_sel[pos] = idx;
                sel_pools_row[pos] = idx;
            }
            ++pos;
        }
    };
    for (int p = j0; p < j1; p += 4) {
        if (p + 3 < j1) {
            const float4 v = *reinterpret_cast<const float4*>(scores + p);
            emit_one(p, v.x);
            emit_one(p + 1, v.y);
            emit_one(p + 2, v.z);
            emit_one(p + 3, v.w);
        } else {
            for (int j = p; j < j1; ++j) emit_one(j, scores[j]);
        }
    }
    __syncthreads();
    for (int i = tid; i < kMaxSelPools * kPoolP; i += int(blockDim.x)) {
        const int pool = S.s_sel[i / kPoolP];
        kept_cells_row[i] = pool * kPoolP + (i % kPoolP);
    }
    if (tid < tail) kept_cells_row[kMaxSelPools * kPoolP + tid] = n_vis * kPoolP + tid;
    if (tid == 0) {
        *kept_count_p = kMaxSelPools * kPoolP + tail;
        *sel_count_p = kMaxSelPools;
    }
}


__device__ __forceinline__ void qsa_select_core(
    QsaSelShared& S, const float* __restrict__ scores,
    int32_t* __restrict__ sel_pools_row, int32_t* __restrict__ sel_count_p,
    int32_t* __restrict__ kept_cells_row, int32_t* __restrict__ kept_count_p,
    int n_cells, int n_vis, int tail) {
    const int tid = threadIdx.x;
    if (n_vis <= kMaxSelPools) {
        for (int i = tid; i < n_cells; i += blockDim.x) kept_cells_row[i] = i;
        if (tid == 0) {
            *kept_count_p = n_cells;
            *sel_count_p = n_vis;
        }
        for (int i = tid; i < n_vis; i += blockDim.x) sel_pools_row[i] = i;
        return;
    }
    if (n_vis > 1024) {
        if (qsa_select_core_f1(S, scores, sel_pools_row, sel_count_p, kept_cells_row,
                               kept_count_p, n_cells, n_vis, tail))
            return;
    }
    qsa_select_core_radix(S, scores, sel_pools_row, sel_count_p, kept_cells_row,
                          kept_count_p, n_cells, n_vis, tail);
}

__global__ void __launch_bounds__(512) qsa_select_kernel(
    const float* __restrict__ pool_scores, int32_t* __restrict__ sel_pools,
    int32_t* __restrict__ sel_count, int32_t* __restrict__ kept_cells,
    int32_t* __restrict__ kept_count, int max_pools, int T,
    const int32_t* __restrict__ pos_dev, int pos_off) {
    __shared__ QsaSelShared S;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int p = (*pos_dev) + pos_off + t;
    const int n_cells = p + 1;
    const int n_vis = n_cells >> 2;
    const int tail = n_cells & 3;
    qsa_select_core(S, pool_scores + size_t(t) * max_pools,
                    sel_pools + size_t(t) * 512, sel_count + t,
                    kept_cells + size_t(t) * 2052, kept_count + t, n_cells, n_vis, tail);
}

__global__ void __launch_bounds__(512) qsa_select_tree_kernel(
    const float* __restrict__ pool_scores, int32_t* __restrict__ sel_pools,
    int32_t* __restrict__ sel_count, int32_t* __restrict__ kept_cells,
    int32_t* __restrict__ kept_count, int max_pools, const TreeMeta* __restrict__ meta,
    int T) {
    __shared__ QsaSelShared S;
    const int t = blockIdx.x;
    if (t >= T) return;
    const int p = meta->pos[t];
    const int n_cells = p + 1;
    const int n_vis = n_cells >> 2;
    const int tail = n_cells & 3;
    qsa_select_core(S, pool_scores + size_t(t) * max_pools,
                    sel_pools + size_t(t) * 512, sel_count + t,
                    kept_cells + size_t(t) * 2052, kept_count + t, n_cells, n_vis, tail);
}

__device__ __forceinline__ float warp_sum_f_all(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// Flash-decoding split attention: one block per (t, h, split), 4 warps split
// the split's kept cells, reduce in shared, write partial (m, l, acc[256]).
// Block order is t, h inner and split outer so the T*16 blocks of a split
// co-schedule and share the same K/V cell slice in L2 (8 heads per KV group
// read identical K/V rows). Each lane owns 8 contiguous dims (one per-32 INT8
// group spans 4 lanes): vectorized uint2 int8 loads + one f16 group scale.
__global__ void __launch_bounds__(128) qsa_attention_split_kernel(
    const float* __restrict__ qn, const int32_t* __restrict__ kept_cells,
    const int32_t* __restrict__ kept_count, const int32_t* __restrict__ pt,
    const int8_t* __restrict__ k_pool, const uint16_t* __restrict__ k_scale,
    const int8_t* __restrict__ v_pool, const uint16_t* __restrict__ v_scale,
    float* __restrict__ partial, int splits, int T) {
    __shared__ float sm[4], sl[4], sacc[4 * 256];
    const int block = blockIdx.x;
    const int t = block % T;
    const int h = (block / T) % kHeads;
    const int s = block / (T * kHeads);
    const int th = t * kHeads + h;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = h >> 3;
    const int dbase = lane * 8;
    const int scol = g * 8 + (lane >> 2);
    const float* qsrc = qn + (size_t(t) * kHeads + h) * kD + dbase;
    float q[8];
    {
        const float4 qa = *reinterpret_cast<const float4*>(qsrc);
        const float4 qb = *reinterpret_cast<const float4*>(qsrc + 4);
        q[0] = qa.x; q[1] = qa.y; q[2] = qa.z; q[3] = qa.w;
        q[4] = qb.x; q[5] = qb.y; q[6] = qb.z; q[7] = qb.w;
    }
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int count = kept_count[t];
    const int begin = (count * s) / splits;
    const int end = (count * (s + 1)) / splits;
    const int32_t* cl = kept_cells + size_t(t) * 2052;
    for (int i = begin + warp; i < end; i += 4) {
        const int cidx = cl[i];
        const int page = pt[cidx >> 7];
        const int off = cidx & 127;
        const size_t cell = size_t(page) * kPage + size_t(off);
        const size_t base = cell * kKvDim + g * kD + dbase;
        const size_t sb = cell * 16 + scol;
        const uint2 kraw = *reinterpret_cast<const uint2*>(k_pool + base);
        const float ks = h2f(k_scale[sb]);
        float dot = q[0] * float(static_cast<int8_t>(kraw.x));
        dot = fmaf(q[1], float(static_cast<int8_t>(kraw.x >> 8)), dot);
        dot = fmaf(q[2], float(static_cast<int8_t>(kraw.x >> 16)), dot);
        dot = fmaf(q[3], float(static_cast<int8_t>(kraw.x >> 24)), dot);
        dot = fmaf(q[4], float(static_cast<int8_t>(kraw.y)), dot);
        dot = fmaf(q[5], float(static_cast<int8_t>(kraw.y >> 8)), dot);
        dot = fmaf(q[6], float(static_cast<int8_t>(kraw.y >> 16)), dot);
        dot = fmaf(q[7], float(static_cast<int8_t>(kraw.y >> 24)), dot);
        dot *= ks;
        dot = warp_sum_f_all(dot);
        const float score = dot * kAttnScale;
        const float mnew = fmaxf(m, score);
        const float alpha = __expf(m - mnew);
        const float w = __expf(score - mnew);
        l = fmaf(l, alpha, w);
        m = mnew;
        const uint2 vraw = *reinterpret_cast<const uint2*>(v_pool + base);
        const float ws = w * h2f(v_scale[sb]);
        acc[0] = fmaf(acc[0], alpha, ws * float(static_cast<int8_t>(vraw.x)));
        acc[1] = fmaf(acc[1], alpha, ws * float(static_cast<int8_t>(vraw.x >> 8)));
        acc[2] = fmaf(acc[2], alpha, ws * float(static_cast<int8_t>(vraw.x >> 16)));
        acc[3] = fmaf(acc[3], alpha, ws * float(static_cast<int8_t>(vraw.x >> 24)));
        acc[4] = fmaf(acc[4], alpha, ws * float(static_cast<int8_t>(vraw.y)));
        acc[5] = fmaf(acc[5], alpha, ws * float(static_cast<int8_t>(vraw.y >> 8)));
        acc[6] = fmaf(acc[6], alpha, ws * float(static_cast<int8_t>(vraw.y >> 16)));
        acc[7] = fmaf(acc[7], alpha, ws * float(static_cast<int8_t>(vraw.y >> 24)));
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int k = 0; k < 8; ++k) sacc[warp * 256 + dbase + k] = acc[k];
    __syncthreads();
    if (warp == 0) {
        const float mall = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float lall = 0.0f;
        float out[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            if (sl[wi] <= 0.0f) continue;
            const float aw = __expf(sm[wi] - mall);
            lall += sl[wi] * aw;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                out[k] = fmaf(sacc[wi * 256 + dbase + k], aw, out[k]);
        }
        float* dst = partial + (size_t(th) * splits + s) * 258;
        if (lane == 0) {
            dst[0] = (lall > 0.0f) ? mall : -INFINITY;
            dst[1] = lall;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[2 + dbase + k] = out[k];
    }
}

__global__ void qsa_attention_merge_kernel(
    const float* __restrict__ qg, const float* __restrict__ partial,
    float* __restrict__ gated, int splits, int T) {
    const int block = blockIdx.x;  // t*16+h
    const int h = block % kHeads;
    const int t = block / kHeads;
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const int dbase = lane * 8;
    const size_t th_base = size_t(block) * splits;
    float mg = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float ms = partial[(th_base + s) * 258 + 0];
        if (partial[(th_base + s) * 258 + 1] > 0.0f) mg = fmaxf(mg, ms);
    }
    float ltot = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < splits; ++s) {
        const float* ps = partial + (th_base + s) * 258;
        if (ps[1] <= 0.0f) continue;
        const float aw = __expf(ps[0] - mg);
        ltot += ps[1] * aw;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = fmaf(ps[2 + dbase + k], aw, acc[k]);
    }
    const float inv = ltot > 0.0f ? 1.0f / ltot : 0.0f;
    const float* gate_src = qg + size_t(t) * 8192 + h * 512 + 256 + dbase;
    float* dst = gated + (size_t(t) * kHeads + h) * kD + dbase;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float sig = 1.0f / (1.0f + __expf(-gate_src[k]));
        dst[k] = (acc[k] * inv) * sig;
    }
}

// Phase 7C-5B TIER 1A-2 diagnostic: captures kept_cells + counts for the
// current decode token row range into the probe buffer (env-gated; zero
// overhead when Q4_PROBE_KV_LRU is unset since the launch is skipped).
__global__ void qsa_probe_record_kernel(int slot, int32_t* round_dev, int32_t* buf,
                                        int32_t* counts, int cap_rounds,
                                        const int32_t* kept_cells,
                                        const int32_t* kept_count, int T) {
    const int r = *round_dev;
    if (r >= cap_rounds) {
        if (slot == 9 && blockIdx.x == 0 && threadIdx.x == 0) *round_dev = r + 1;
        return;
    }
    const int t = blockIdx.x;
    if (t < 16) {
        const int cnt = (t < T) ? kept_count[t] : 0;
        if (threadIdx.x == 0)
            counts[(size_t(slot) * cap_rounds + r) * 16 + t] = cnt;
        if (t < T && cnt > 0) {
            const size_t dst = ((size_t(slot) * cap_rounds + r) * 16 + t) * 2052;
            const int32_t* src = kept_cells + size_t(t) * 2052;
            for (int i = threadIdx.x; i < cnt; i += blockDim.x)
                buf[dst + i] = src[i];
        }
    }
    if (slot == 9 && blockIdx.x == 0 && threadIdx.x == 0) *round_dev = r + 1;
}

__global__ void qsa_q_prepare_tree_kernel(const float* __restrict__ qg,
                                          const float* __restrict__ q_norm_g,
                                          float* __restrict__ qn, float theta_step,
                                          const TreeMeta* __restrict__ meta, int T,
                                          const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / kHeads;
    const int h = blk % kHeads;
    if (t >= T) return;
    const int pos = meta->pos[t];
    const int eff = pos + ((rope_off != nullptr) ? *rope_off : 0);
    const int lane = threadIdx.x & 31;
    const float* src = qg + size_t(t) * 8192 + h * 512;
    float* dst = qn + (size_t(t) * kHeads + h) * kD;
    warp_norm_rope_store<256, false>(src, dst, q_norm_g, eff, theta_step, lane);
}

__global__ void qsa_kv_tree_index_kernel(const float* __restrict__ kproj,
                                         const float* __restrict__ vproj,
                                         const float* __restrict__ idx_qk,
                                         const float* __restrict__ k_norm_g,
                                         const float* __restrict__ iq_norm_g,
                                         int8_t* __restrict__ k_tree,
                                         uint16_t* __restrict__ k_tree_sc,
                                         int8_t* __restrict__ v_tree,
                                         uint16_t* __restrict__ v_tree_sc,
                                         int8_t* __restrict__ idx_tree,
                                         uint16_t* __restrict__ idx_tree_sc,
                                         float* __restrict__ qidx, float theta_step,
                                         const TreeMeta* __restrict__ meta, int slot, int T,
                                         const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / 9;
    const int role = blk % 9;
    if (t >= T) return;
    const int pos = meta->pos[t];
    const int eff = pos + ((rope_off != nullptr) ? *rope_off : 0);
    const int lane = threadIdx.x & 31;
    const size_t node = size_t(slot) * 16 + size_t(t);
    if (role < 2) {
        const int g = role;
        const float* src = kproj + size_t(t) * kKvDim + g * kD;
        warp_norm_rope_quant_store_256(src, k_tree + node * kKvDim + g * kD,
                                       k_tree_sc + node * 16 + g * 8, k_norm_g, eff,
                                       theta_step, lane);
    } else if (role < 4) {
        const int g = role - 2;
        const float* src = vproj + size_t(t) * kKvDim + g * kD;
        warp_quant_store_256(src, v_tree + node * kKvDim + g * kD,
                             v_tree_sc + node * 16 + g * 8, lane);
    } else if (role < 8) {
        const int j = role - 4;
        const float* src = idx_qk + size_t(t) * 640 + j * kIdxDim;
        float* dst = qidx + (size_t(t) * kIdxHeads + j) * kIdxDim;
        warp_norm_rope_store<128, false>(src, dst, iq_norm_g, eff, theta_step, lane);
    } else {
        const float* src = idx_qk + size_t(t) * 640 + 512;
        warp_quant_store_128(src, idx_tree + node * kIdxDim, idx_tree_sc + node * 4, lane);
    }
}

__global__ void qsa_tree_pool_kernel(const int8_t* __restrict__ idx_ring,
                                     const uint16_t* __restrict__ idx_ring_sc,
                                     const int8_t* __restrict__ idx_tree,
                                     const uint16_t* __restrict__ idx_tree_sc,
                                     int8_t* __restrict__ pool_tree,
                                     uint16_t* __restrict__ pool_tree_sc,
                                     const float* __restrict__ ik_norm_g, float theta_step,
                                     const TreeMeta* __restrict__ meta, int slot, int T,
                                     const int32_t* __restrict__ rope_off) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos = meta->pos[t];
    if (((pos + 1) & 3) != 0) return;
    if (pos < 3) return;
    const int start = meta->start;
    const int lane = threadIdx.x & 31;
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < kPoolP; ++m) {
        const int cidx = pos - 3 + m;
        if (cidx < start) {
            const size_t roff = size_t(cidx) & size_t(kQsaRawRing - 1);
            const int8_t* raw = idx_ring + roff * kIdxRow;
            const uint16_t* sc = idx_ring_sc + roff * 4;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                r[k] += float(raw[32 * k + lane]) * h2f(sc[k]);
        } else {
            const int u = tree_ancestor_at_depth(meta, t, cidx - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            const int8_t* raw = idx_tree + tnode * kIdxDim;
            const uint16_t* sc = idx_tree_sc + tnode * 4;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                r[k] += float(raw[32 * k + lane]) * h2f(sc[k]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= 0.25f;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(r[k], r[k], ss);
    ss = warp_sum_f(ss);
    const float inv = 1.0f / sqrtf(ss / 128.0f + kEps);
    const int p_first = pos - 3;
    const int eff_first = p_first + ((rope_off != nullptr) ? *rope_off : 0);
    float phi = float(eff_first);
    for (int j = 0; j < lane; ++j) phi *= theta_step;
    const float cs = cosf(phi);
    const float sn = sinf(phi);
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = (r[k] * inv) * ik_norm_g[lane + 32 * k];
    const float x0 = r[0], x1 = r[1];
    r[0] = fmaf(x0, cs, -(x1 * sn));
    r[1] = fmaf(x0, sn, (x1 * cs));
    const size_t tnode = size_t(slot) * 16 + size_t(t);
    int8_t* dst = pool_tree + tnode * kIdxDim;
    uint16_t* dsc = pool_tree_sc + tnode * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) quant_store_group(r[k], lane, dst, 32 * k, dsc, k);
}

__global__ void __launch_bounds__(128) qsa_pool_score_tree_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, const int8_t* __restrict__ pool_tree,
    const uint16_t* __restrict__ pool_tree_sc, float* __restrict__ pool_scores,
    int max_pools, const TreeMeta* __restrict__ meta, int slot, int T) {
    const int t = blockIdx.x / kScoreBlocks;
    const int part = blockIdx.x % kScoreBlocks;
    if (t >= T) return;
    const int pos = meta->pos[t];
    const int n_vis = (pos + 1) >> 2;
    if (n_vis <= kMaxSelPools) return;
    const int start = meta->start;
    const int n_past = start >> 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* qbase = qidx + size_t(t) * kIdxHeads * kIdxDim;
    float qreg[4][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(qbase + h * kIdxDim + lane * 4);
        qreg[h][0] = qv.x; qreg[h][1] = qv.y; qreg[h][2] = qv.z; qreg[h][3] = qv.w;
    }
    const int w0 = part * 4 + warp;
    for (int j = w0; j < n_vis; j += kScoreBlocks * 4) {
        uint32_t raw;
        float s;
        if (j < n_past) {
            raw = *reinterpret_cast<const uint32_t*>(idx_pool + size_t(j) * 128 + lane * 4);
            s = h2f(idx_scale[size_t(j) * 4 + (lane >> 3)]);
        } else {
            const int pos_end = 4 * j + 3;
            const int u = tree_ancestor_at_depth(meta, t, pos_end - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            raw = *reinterpret_cast<const uint32_t*>(pool_tree + tnode * kIdxDim + lane * 4);
            s = h2f(pool_tree_sc[tnode * 4 + (lane >> 3)]);
        }
        const float f0 = float(static_cast<int8_t>(raw)) * s;
        const float f1 = float(static_cast<int8_t>(raw >> 8)) * s;
        const float f2 = float(static_cast<int8_t>(raw >> 16)) * s;
        const float f3 = float(static_cast<int8_t>(raw >> 24)) * s;
        float a = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float dot = fmaf(qreg[h][0], f0, fmaf(qreg[h][1], f1, fmaf(qreg[h][2], f2, qreg[h][3] * f3)));
            dot = warp_sum_f(dot);
            a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
        }
        if (lane == 0) pool_scores[size_t(t) * max_pools + j] = a;
    }
}


// Split attention over the selected cell list: cells < start read the paged
// KV cache; cells >= start map to the node's ancestor at depth (cell - start)
// in the per-layer tree K/V scratch.
__global__ void __launch_bounds__(128) qsa_attention_split_tree_kernel(
    const float* __restrict__ qn, const int32_t* __restrict__ kept_cells,
    const int32_t* __restrict__ kept_count, const int32_t* __restrict__ pt,
    const int8_t* __restrict__ k_pool, const uint16_t* __restrict__ k_scale,
    const int8_t* __restrict__ v_pool, const uint16_t* __restrict__ v_scale,
    const int8_t* __restrict__ k_tree, const uint16_t* __restrict__ k_tree_sc,
    const int8_t* __restrict__ v_tree, const uint16_t* __restrict__ v_tree_sc,
    float* __restrict__ partial, int splits, int T, int slot,
    const TreeMeta* __restrict__ meta) {
    __shared__ float sm[4], sl[4], sacc[4 * 256];
    const int block = blockIdx.x;
    const int t = block % T;
    const int h = (block / T) % kHeads;
    const int s = block / (T * kHeads);
    const int th = t * kHeads + h;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = h >> 3;
    const int dbase = lane * 8;
    const int scol = g * 8 + (lane >> 2);
    const int start = meta->start;
    const float* qsrc = qn + (size_t(t) * kHeads + h) * kD + dbase;
    float q[8];
    {
        const float4 qa = *reinterpret_cast<const float4*>(qsrc);
        const float4 qb = *reinterpret_cast<const float4*>(qsrc + 4);
        q[0] = qa.x; q[1] = qa.y; q[2] = qa.z; q[3] = qa.w;
        q[4] = qb.x; q[5] = qb.y; q[6] = qb.z; q[7] = qb.w;
    }
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int count = kept_count[t];
    const int begin = (count * s) / splits;
    const int end = (count * (s + 1)) / splits;
    const int32_t* cl = kept_cells + size_t(t) * 2052;
    for (int i = begin + warp; i < end; i += 4) {
        const int cidx = cl[i];
        const int8_t* kptr;
        const int8_t* vptr;
        size_t sbase;
        if (cidx < start) {
            const int page = pt[cidx >> 7];
            const int off = cidx & 127;
            const size_t cell = size_t(page) * kPage + size_t(off);
            const size_t base = cell * kKvDim + g * kD + dbase;
            kptr = k_pool + base;
            vptr = v_pool + base;
            sbase = cell * 16 + scol;
        } else {
            const int u = tree_ancestor_at_depth(meta, t, cidx - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            const size_t base = tnode * kKvDim + g * kD + dbase;
            kptr = k_tree + base;
            vptr = v_tree + base;
            sbase = tnode * 16 + scol;
        }
        const uint2 kraw = *reinterpret_cast<const uint2*>(kptr);
        const uint16_t* ksc = (cidx < start) ? k_scale : k_tree_sc;
        const uint16_t* vsc = (cidx < start) ? v_scale : v_tree_sc;
        const float ks = h2f(ksc[sbase]);
        float dot = q[0] * float(static_cast<int8_t>(kraw.x));
        dot = fmaf(q[1], float(static_cast<int8_t>(kraw.x >> 8)), dot);
        dot = fmaf(q[2], float(static_cast<int8_t>(kraw.x >> 16)), dot);
        dot = fmaf(q[3], float(static_cast<int8_t>(kraw.x >> 24)), dot);
        dot = fmaf(q[4], float(static_cast<int8_t>(kraw.y)), dot);
        dot = fmaf(q[5], float(static_cast<int8_t>(kraw.y >> 8)), dot);
        dot = fmaf(q[6], float(static_cast<int8_t>(kraw.y >> 16)), dot);
        dot = fmaf(q[7], float(static_cast<int8_t>(kraw.y >> 24)), dot);
        dot *= ks;
        dot = warp_sum_f_all(dot);
        const float score = dot * kAttnScale;
        const float mnew = fmaxf(m, score);
        const float alpha = __expf(m - mnew);
        const float w = __expf(score - mnew);
        l = fmaf(l, alpha, w);
        m = mnew;
        const uint2 vraw = *reinterpret_cast<const uint2*>(vptr);
        const float ws = w * h2f(vsc[sbase]);
        acc[0] = fmaf(acc[0], alpha, ws * float(static_cast<int8_t>(vraw.x)));
        acc[1] = fmaf(acc[1], alpha, ws * float(static_cast<int8_t>(vraw.x >> 8)));
        acc[2] = fmaf(acc[2], alpha, ws * float(static_cast<int8_t>(vraw.x >> 16)));
        acc[3] = fmaf(acc[3], alpha, ws * float(static_cast<int8_t>(vraw.x >> 24)));
        acc[4] = fmaf(acc[4], alpha, ws * float(static_cast<int8_t>(vraw.y)));
        acc[5] = fmaf(acc[5], alpha, ws * float(static_cast<int8_t>(vraw.y >> 8)));
        acc[6] = fmaf(acc[6], alpha, ws * float(static_cast<int8_t>(vraw.y >> 16)));
        acc[7] = fmaf(acc[7], alpha, ws * float(static_cast<int8_t>(vraw.y >> 24)));
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int k = 0; k < 8; ++k) sacc[warp * 256 + dbase + k] = acc[k];
    __syncthreads();
    if (warp == 0) {
        const float mall = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float lall = 0.0f;
        float out[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            if (sl[wi] <= 0.0f) continue;
            const float aw = __expf(sm[wi] - mall);
            lall += sl[wi] * aw;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                out[k] = fmaf(sacc[wi * 256 + dbase + k], aw, out[k]);
        }
        float* dst = partial + (size_t(th) * splits + s) * 258;
        if (lane == 0) {
            dst[0] = (lall > 0.0f) ? mall : -INFINITY;
            dst[1] = lall;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[2 + dbase + k] = out[k];
    }
}

// Winning-path cache commit: one block per QSA layer slot, 128 threads.
// Copies quantized int8 rows + f16 per-32 scales from the per-layer tree
// scratch into the paged caches along the winning path.
__global__ void qsa_tree_commit_kernel(QsaCommitDesc d) {
    const int l = blockIdx.x;
    if (l >= d.nlayers) return;
    const int start = d.start;
    const int tid = threadIdx.x;
    int8_t* kp = d.k_pool[l];
    uint16_t* ksc = d.k_scale[l];
    int8_t* vp = d.v_pool[l];
    uint16_t* vsc = d.v_scale[l];
    int8_t* ip = d.idx_pool[l];
    uint16_t* isc = d.idx_scale[l];
    int8_t* ir = d.idx_ring[l];
    uint16_t* irs = d.idx_ring_sc[l];
    const int32_t* pt = d.page_table[l];
    for (int i = 0; i < d.path.produced; ++i) {
        const int node = d.path.node[i];
        const int pos = start + i;
        const int page = pt[pos >> 7];
        const int off = pos & 127;
        const size_t cell = size_t(page) * kPage + size_t(off);
        const size_t tnode = size_t(l) * 16 + size_t(node);
        const uint32_t kv = *reinterpret_cast<const uint32_t*>(
            d.k_tree + tnode * kKvDim + size_t(tid) * 4);
        *reinterpret_cast<uint32_t*>(kp + cell * kKvDim + size_t(tid) * 4) = kv;
        const uint32_t vv = *reinterpret_cast<const uint32_t*>(
            d.v_tree + tnode * kKvDim + size_t(tid) * 4);
        *reinterpret_cast<uint32_t*>(vp + cell * kKvDim + size_t(tid) * 4) = vv;
        if (tid < 8) {
            const uint32_t ks = *reinterpret_cast<const uint32_t*>(
                d.k_tree_sc + tnode * 16 + size_t(tid) * 2);
            *reinterpret_cast<uint32_t*>(ksc + cell * 16 + size_t(tid) * 2) = ks;
            const uint32_t vs = *reinterpret_cast<const uint32_t*>(
                d.v_tree_sc + tnode * 16 + size_t(tid) * 2);
            *reinterpret_cast<uint32_t*>(vsc + cell * 16 + size_t(tid) * 2) = vs;
        }
        const size_t roff = size_t(pos) & size_t(kQsaRawRing - 1);
        if (tid < 32) {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                d.idx_tree + tnode * kIdxDim + size_t(tid) * 4);
            *reinterpret_cast<uint32_t*>(ir + roff * kIdxRow + size_t(tid) * 4) = raw;
        }
        if (tid < 2) {
            const uint32_t is = *reinterpret_cast<const uint32_t*>(
                d.idx_tree_sc + tnode * 4 + size_t(tid) * 2);
            *reinterpret_cast<uint32_t*>(irs + roff * 4 + size_t(tid) * 2) = is;
        }
        if (((pos + 1) & 3) == 0 && pos >= 3) {
            const size_t j = size_t(pos >> 2);
            if (tid < 32) {
                const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                    d.pool_tree + tnode * kIdxDim + size_t(tid) * 4);
                *reinterpret_cast<uint32_t*>(ip + j * 128 + size_t(tid) * 4) = pk;
            }
            if (tid < 2) {
                const uint32_t ps = *reinterpret_cast<const uint32_t*>(
                    d.pool_tree_sc + tnode * 4 + size_t(tid) * 2);
                *reinterpret_cast<uint32_t*>(isc + j * 4 + size_t(tid) * 2) = ps;
            }
        }
    }
}

// ===========================================================================
// Phase 5F-1: FWHT128-rotated per-32 symmetric Q4 paged KV + Lightning
// Indexer cache (kv_mode == kQsaKvQ4Rot / kQsaKvK8V4Rot).
//
// Layout per cell (all elements stored in rotated coordinates, natural index
// order: element d lives in nibble d of packed Q4 / byte d of INT8):
//   Q4Rot   : K 256B packed nibbles + 16 f16 scales (288 B), V same (288 B),
//             indexer raw 64B + pooled 64B nibbles + 8 f16 scales (144 B).
//   K8V4Rot : K 512B rotated INT8 + 16 f16 scales (544 B), V Q4Rot, idx Q4Rot.
// Q4 nibbles are offset-binary (q + 8) in [1..15] for q in [-7,7], group scale
// = f16(amax / 7). The normalized Sylvester FWHT128 (H_128^2 = I) is applied
// per 128-dim block on write and to Q / q_idx; V accumulates in rotated space
// and is un-rotated ONCE after final softmax normalization, before the gate.
// ===========================================================================
__device__ __forceinline__ void qsa_load4(const float* __restrict__ p, int lane,
                                          float v[4]) {
    const float4 a = *reinterpret_cast<const float4*>(p + lane * 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
}
__device__ __forceinline__ void qsa_store4(float* __restrict__ p, int lane,
                                           const float v[4]) {
    *reinterpret_cast<float4*>(p + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

// 4-per-lane IMRoPE (dims 4L..4L+3): text token rotation pairs (i, i+32) for
// i in 0..31 only; phi sequence matches warp_norm_rope_store / rope_apply_d.
// All 32 lanes execute the shuffle (partner lane^8); lanes >= 16 are inactive.
// MROPE=true reads each pair's (t,h,w) component from the token's p3 triple.
template <bool MROPE = false>
__device__ __forceinline__ void qsa_rope64_4pl(float v[4], int lane, int pos,
                                               float theta_step,
                                               const int32_t* p3 = nullptr) {
    float o[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) o[k] = __shfl_xor_sync(0xffffffffu, v[k], 8);
    if (lane < 16) {
        const int base = (lane & 7) * 4;
        const bool hi = (lane & 8) != 0;
        if constexpr (!MROPE) {
            float phi = float(pos);
            for (int j = 0; j < base; ++j) phi *= theta_step;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float cs = cosf(phi);
                const float sn = sinf(phi);
                const float x0 = hi ? o[k] : v[k];
                const float x1 = hi ? v[k] : o[k];
                v[k] = hi ? fmaf(x0, sn, x1 * cs) : fmaf(x0, cs, -(x1 * sn));
                phi *= theta_step;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int pair = base + k;
                float phi = float(p3[pair % 3]);
                for (int j = 0; j < pair; ++j) phi *= theta_step;
                const float cs = cosf(phi);
                const float sn = sinf(phi);
                const float x0 = hi ? o[k] : v[k];
                const float x1 = hi ? v[k] : o[k];
                v[k] = hi ? fmaf(x0, sn, x1 * cs) : fmaf(x0, cs, -(x1 * sn));
            }
        }
    }
}

// Per-32 symmetric Q4 store of 4 contiguous rotated values (lane owns dims
// 4L..4L+3 of a 128-dim block; group = 8 consecutive lanes). Writes 2 packed
// bytes at dst + 2L and the group f16 scale (lane&7==0) at dst_sc[sc_off+g].
__device__ __forceinline__ void qsa_q4_store_block4(float v[4], int lane,
                                                    uint8_t* __restrict__ dst,
                                                    uint16_t* __restrict__ dst_sc,
                                                    int sc_off) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                       fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const uint16_t sb = f2h(amax * (1.0f / 7.0f));
    const float s = h2f(sb);
    uint32_t pk = 0x8888u;
    if (s > 0.0f) {
        const float inv = 1.0f / s;
        pk = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int qi = __float2int_rn(v[k] * inv);
            qi = max(-7, min(7, qi));
            pk |= uint32_t(qi + 8) << (4 * k);
        }
    }
    *reinterpret_cast<uint16_t*>(dst + lane * 2) = static_cast<uint16_t>(pk);
    if ((lane & 7) == 0) dst_sc[sc_off + (lane >> 3)] = sb;
}

// Per-32 symmetric INT8 store of 4 rotated values (K8V4Rot K path).
__device__ __forceinline__ void qsa_q8rot_store_block4(float v[4], int lane,
                                                       int8_t* __restrict__ dst,
                                                       uint16_t* __restrict__ dst_sc,
                                                       int sc_off) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                       fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const uint16_t sb = f2h(amax * kInv127);
    const float s = h2f(sb);
    uint32_t pk = 0u;
    if (s > 0.0f) {
        const float inv = 1.0f / s;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int qi = __float2int_rn(v[k] * inv);
            qi = max(-127, min(127, qi));
            pk |= uint32_t(uint8_t(int8_t(qi))) << (8 * k);
        }
    }
    *reinterpret_cast<uint32_t*>(dst + lane * 4) = pk;
    if ((lane & 7) == 0) dst_sc[sc_off + (lane >> 3)] = sb;
}

// P5I-1: Lloyd-Max 2-bit Gaussian levels/threshold (unit variance).
__device__ __forceinline__ float qsa_q2_level(int c) {
    const float sgn = (c & 2) ? 1.0f : -1.0f;
    const float mag = (c == 0 || c == 3) ? 1.5104f : 0.4528f;
    return sgn * mag;
}

// P5K-2C-2: Lloyd-Max 3-bit Gaussian levels (unit variance): code bit 2 is the
// sign, bits 0..1 select magnitude [0.245094, 0.756005, 1.343909, 2.151946].
__device__ __forceinline__ float qsa_q3_level(int c) {
    const int m = c & 3;
    const float mag = m == 0 ? 0.245094f
                    : (m == 1 ? 0.756005f : (m == 2 ? 1.343909f : 2.151946f));
    return (c & 4) ? mag : -mag;
}

// Per-32 Q6 store of 4 rotated values (lane owns dims 4L..4L+3 of a 128-dim
// block, group = 8 lanes). Low 4 bits (u=q+32 in [1..63]) go to 2 bytes at
// dst_lo + 2L; high 2 bits go to 1 byte at dst_hi + L; scale = amax/31.
__device__ __forceinline__ void qsa_q6rot_store_block4(float v[4], int lane,
                                                       uint8_t* __restrict__ dst_lo,
                                                       uint8_t* __restrict__ dst_hi,
                                                       uint16_t* __restrict__ dst_sc,
                                                       int sc_off) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                       fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const uint16_t sb = f2h(amax * (1.0f / 31.0f));
    const float s = h2f(sb);
    uint32_t lo_pk = 0u;
    uint32_t hi_pk = 0xAAu;  // all q=0 -> u=32 -> hi=2
    if (s > 0.0f) {
        const float inv = 1.0f / s;
        lo_pk = 0u;
        hi_pk = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int qi = __float2int_rn(v[k] * inv);
            qi = max(-31, min(31, qi));
            const uint32_t u = uint32_t(qi + 32);
            lo_pk |= (u & 0xFu) << (4 * k);
            hi_pk |= (u >> 4) << (2 * k);
        }
    }
    *reinterpret_cast<uint16_t*>(dst_lo + lane * 2) = static_cast<uint16_t>(lo_pk);
    dst_hi[lane] = static_cast<uint8_t>(hi_pk);
    if ((lane & 7) == 0) dst_sc[sc_off + (lane >> 3)] = sb;
}

// Per-32 Lloyd-Max 2-bit Gaussian store of 4 rotated values: 1 byte/lane
// (4 codes, 2 bits each) + f16 sigma = sqrt(mean(x^2)) per 32-value group.
__device__ __forceinline__ void qsa_q2rot_store_block4(float v[4], int lane,
                                                       uint8_t* __restrict__ dst,
                                                       uint16_t* __restrict__ dst_sc,
                                                       int sc_off) {
    float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    const uint16_t sb = f2h(sqrtf(fmaxf(sq * (1.0f / 32.0f), 0.0f)));
    const float s = h2f(sb);
    const float thr = 0.9816f * s;
    uint32_t pk = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int c = int(v[k] >= -thr) + int(v[k] >= 0.0f) + int(v[k] >= thr);
        pk |= uint32_t(c) << (2 * k);
    }
    dst[lane] = static_cast<uint8_t>(pk);
    if ((lane & 7) == 0) dst_sc[sc_off + (lane >> 3)] = sb;
}

// P5K-2C-2: per-32 Lloyd-Max 3-bit Gaussian store of 4 rotated values. Each
// store lane writes 1 byte of low-2-bit magnitude codes (4 vals/byte) to
// dst_lo + lane, and the 8-lane group OR-packs 8 x 4-bit sign nibbles into one
// uint32 at dst_hi + (lane>>3)*4 (4 bytes per 32-value group). Scale = f16
// sigma = sqrt(mean x^2) per group.
__device__ __forceinline__ void qsa_q3rot_store_block4(float v[4], int lane,
                                                       uint8_t* __restrict__ dst_lo,
                                                       uint8_t* __restrict__ dst_hi,
                                                       uint16_t* __restrict__ dst_sc,
                                                       int sc_off) {
    float sq = fmaf(v[0], v[0], fmaf(v[1], v[1], fmaf(v[2], v[2], v[3] * v[3])));
    sq += __shfl_xor_sync(0xffffffffu, sq, 1);
    sq += __shfl_xor_sync(0xffffffffu, sq, 2);
    sq += __shfl_xor_sync(0xffffffffu, sq, 4);
    const uint16_t sb = f2h(sqrtf(fmaxf(sq * (1.0f / 32.0f), 0.0f)));
    const float s = h2f(sb);
    const float t0 = 0.500550f * s;
    const float t1 = 1.049957f * s;
    const float t2 = 1.747928f * s;
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = fabsf(v[k]);
        const int m = int(a >= t0) + int(a >= t1) + int(a >= t2);
        const int c = m | (int(v[k] >= 0.0f) << 2);
        lo |= uint32_t(c & 3) << (2 * k);
        hi |= uint32_t((c >> 2) & 1) << k;
    }
    dst_lo[lane] = static_cast<uint8_t>(lo);
    uint32_t h = hi << (4 * (lane & 7));
    h |= __shfl_xor_sync(0xffffffffu, h, 1);
    h |= __shfl_xor_sync(0xffffffffu, h, 2);
    h |= __shfl_xor_sync(0xffffffffu, h, 4);
    if ((lane & 7) == 0) {
        *reinterpret_cast<uint32_t*>(dst_hi + (lane >> 3) * 4) = h;
        dst_sc[sc_off + (lane >> 3)] = sb;
    }
}

// P5K-2C-2: per-32 symmetric Q5 store of 4 rotated values: offset-binary
// u=q+16 (q in [-15,15]) -> 16-bit low nibbles at dst_lo + lane*2 and 8 x
// 4-bit high nibbles OR-packed into one uint32 at dst_hi + (lane>>3)*4.
// Scale = f16 amax/15.
__device__ __forceinline__ void qsa_q5rot_store_block4(float v[4], int lane,
                                                       uint8_t* __restrict__ dst_lo,
                                                       uint8_t* __restrict__ dst_hi,
                                                       uint16_t* __restrict__ dst_sc,
                                                       int sc_off) {
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])),
                       fmaxf(fabsf(v[2]), fabsf(v[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const uint16_t sb = f2h(amax * (1.0f / 15.0f));
    const float s = h2f(sb);
    uint32_t lo = 0u, hi = 0xFu;  // s==0 -> u=16 (low 0, high bit 1)
    if (s > 0.0f) {
        const float inv = 1.0f / s;
        lo = 0u;
        hi = 0u;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            int qi = __float2int_rn(v[k] * inv);
            qi = max(-15, min(15, qi));
            const uint32_t u = uint32_t(qi + 16);
            lo |= (u & 0xFu) << (4 * k);
            hi |= ((u >> 4) & 1u) << k;
        }
    }
    *reinterpret_cast<uint16_t*>(dst_lo + lane * 2) = static_cast<uint16_t>(lo);
    uint32_t h = hi << (4 * (lane & 7));
    h |= __shfl_xor_sync(0xffffffffu, h, 1);
    h |= __shfl_xor_sync(0xffffffffu, h, 2);
    h |= __shfl_xor_sync(0xffffffffu, h, 4);
    if ((lane & 7) == 0) {
        *reinterpret_cast<uint32_t*>(dst_hi + (lane >> 3) * 4) = h;
        dst_sc[sc_off + (lane >> 3)] = sb;
    }
}

// 256-dim RMSNorm + IMRoPE + per-128-block FWHT128 (4-per-lane layout).
template <bool MROPE = false>
__device__ __forceinline__ void qsa_norm_rope_rot_256(const float* __restrict__ src,
                                                      const float* __restrict__ gamma,
                                                      int pos, float theta_step, int lane,
                                                      float v0[4], float v1[4],
                                                      const int32_t* p3 = nullptr) {
    qsa_load4(src, lane, v0);
    qsa_load4(src + 128, lane, v1);
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(v0[k], v0[k], ss);
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(v1[k], v1[k], ss);
    ss = warp_sum_f(ss);
    const float r = 1.0f / sqrtf(ss / 256.0f + kEps);
    const float4 g0 = *reinterpret_cast<const float4*>(gamma + lane * 4);
    const float4 g1 = *reinterpret_cast<const float4*>(gamma + 128 + lane * 4);
    v0[0] = (v0[0] * r) * g0.x; v0[1] = (v0[1] * r) * g0.y;
    v0[2] = (v0[2] * r) * g0.z; v0[3] = (v0[3] * r) * g0.w;
    v1[0] = (v1[0] * r) * g1.x; v1[1] = (v1[1] * r) * g1.y;
    v1[2] = (v1[2] * r) * g1.z; v1[3] = (v1[3] * r) * g1.w;
    qsa_rope64_4pl<MROPE>(v0, lane, pos, theta_step, p3);
    q4cuda::fwht128_warp(v0, lane);
    q4cuda::fwht128_warp(v1, lane);
}

// 128-dim RMSNorm + IMRoPE + FWHT128 (q_idx / 128-dim heads).
template <bool MROPE = false>
__device__ __forceinline__ void qsa_norm_rope_rot_128(const float* __restrict__ src,
                                                      const float* __restrict__ gamma,
                                                      int pos, float theta_step, int lane,
                                                      float v[4], const int32_t* p3 = nullptr) {
    qsa_load4(src, lane, v);
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(v[k], v[k], ss);
    ss = warp_sum_f(ss);
    const float r = 1.0f / sqrtf(ss / 128.0f + kEps);
    const float4 g = *reinterpret_cast<const float4*>(gamma + lane * 4);
    v[0] = (v[0] * r) * g.x; v[1] = (v[1] * r) * g.y;
    v[2] = (v[2] * r) * g.z; v[3] = (v[3] * r) * g.w;
    qsa_rope64_4pl<MROPE>(v, lane, pos, theta_step, p3);
    q4cuda::fwht128_warp(v, lane);
}

template <bool MROPE = false>
__global__ void qsa_q_prepare_q4_kernel(const float* __restrict__ qg,
                                        const float* __restrict__ q_norm_g,
                                        float* __restrict__ qn, float theta_step, int T,
                                        const int32_t* __restrict__ pos_dev,
                                        const int32_t* __restrict__ p3,
                                        const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / kHeads;
    const int h = blk % kHeads;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int slot = pos0 + t;
    const int lane = threadIdx.x & 31;
    const float* src = qg + size_t(t) * 8192 + h * 512;
    float* dst = qn + (size_t(t) * kHeads + h) * kD;
    float v0[4], v1[4];
    const int32_t* tokp = nullptr;
    int eff = slot;
    if constexpr (MROPE) {
        tokp = p3 + 3 * size_t(slot);
    } else {
        eff += (rope_off != nullptr) ? *rope_off : 0;
    }
    qsa_norm_rope_rot_256<MROPE>(src, q_norm_g, eff, theta_step, lane, v0, v1, tokp);
    qsa_store4(dst, lane, v0);
    qsa_store4(dst + 128, lane, v1);
}

__global__ void qsa_q_prepare_tree_q4_kernel(const float* __restrict__ qg,
                                             const float* __restrict__ q_norm_g,
                                             float* __restrict__ qn, float theta_step,
                                             const TreeMeta* __restrict__ meta, int T,
                                             const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / kHeads;
    const int h = blk % kHeads;
    if (t >= T) return;
    const int pos = meta->pos[t];
    const int eff = pos + ((rope_off != nullptr) ? *rope_off : 0);
    const int lane = threadIdx.x & 31;
    const float* src = qg + size_t(t) * 8192 + h * 512;
    float* dst = qn + (size_t(t) * kHeads + h) * kD;
    float v0[4], v1[4];
    qsa_norm_rope_rot_256(src, q_norm_g, eff, theta_step, lane, v0, v1);
    qsa_store4(dst, lane, v0);
    qsa_store4(dst + 128, lane, v1);
}

template <int KB, int VB, int IB, bool PREFILL, bool MROPE = false>
__global__ void qsa_kv_index_q4_kernel(const float* __restrict__ kproj,
                                       const float* __restrict__ vproj,
                                       const float* __restrict__ idx_qk,
                                       const float* __restrict__ k_norm_g,
                                       const float* __restrict__ iq_norm_g,
                                       int8_t* __restrict__ k_pool,
                                       uint16_t* __restrict__ k_scale,
                                       int8_t* __restrict__ v_pool,
                                       uint16_t* __restrict__ v_scale,
                                       int8_t* __restrict__ idx_raw,
                                       uint16_t* __restrict__ idx_raw_sc,
                                       const int32_t* __restrict__ pt,
                                       float* __restrict__ qidx, float theta_step,
                                       const int32_t* __restrict__ pos_dev, int T,
                                       const int32_t* __restrict__ p3,
                                       const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / 9;
    const int role = blk % 9;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int lane = threadIdx.x & 31;
    const int pos = pos0 + t;
    const int page = pt[pos >> 7];
    const int off = pos & 127;
    const size_t cell = size_t(page) * kPage + size_t(off);
    int eff = pos;
    if constexpr (!MROPE) eff += (rope_off != nullptr) ? *rope_off : 0;
    if (role < 2) {
        const int g = role;
        const float* src = kproj + size_t(t) * kKvDim + g * kD;
        float v0[4], v1[4];
        const int32_t* tokp = nullptr;
        if constexpr (MROPE) tokp = p3 + 3 * size_t(pos);
        qsa_norm_rope_rot_256<MROPE>(src, k_norm_g, eff, theta_step, lane, v0, v1, tokp);
        uint16_t* sc = k_scale + cell * 16 + g * 8;
        if constexpr (KB == 4) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(k_pool) + cell * 256 + g * 128;
            qsa_q4_store_block4(v0, lane, dst, sc, 0);
            qsa_q4_store_block4(v1, lane, dst + 64, sc, 4);
        } else if constexpr (KB == 8) {
            int8_t* dst = k_pool + cell * 512 + g * 256;
            qsa_q8rot_store_block4(v0, lane, dst, sc, 0);
            qsa_q8rot_store_block4(v1, lane, dst + 128, sc, 4);
        } else if constexpr (KB == 5) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(k_pool) + cell * 320 + g * 160;
            qsa_q5rot_store_block4(v0, lane, dst, dst + 128, sc, 0);
            qsa_q5rot_store_block4(v1, lane, dst + 64, dst + 144, sc, 4);
        } else {  // KB == 6
            uint8_t* dst = reinterpret_cast<uint8_t*>(k_pool) + cell * 384 + g * 192;
            uint8_t* hi = dst + 128;
            qsa_q6rot_store_block4(v0, lane, dst, hi, sc, 0);
            qsa_q6rot_store_block4(v1, lane, dst + 64, hi + 32, sc, 4);
        }
    } else if (role < 4) {
        const int g = role - 2;
        const float* src = vproj + size_t(t) * kKvDim + g * kD;
        float v0[4], v1[4];
        qsa_load4(src, lane, v0);
        qsa_load4(src + 128, lane, v1);
        q4cuda::fwht128_warp(v0, lane);
        q4cuda::fwht128_warp(v1, lane);
        uint16_t* sc = v_scale + cell * 16 + g * 8;
        if constexpr (VB == 4) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(v_pool) + cell * 256 + g * 128;
            qsa_q4_store_block4(v0, lane, dst, sc, 0);
            qsa_q4_store_block4(v1, lane, dst + 64, sc, 4);
        } else if constexpr (VB == 3) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(v_pool) + cell * 192 + g * 96;
            qsa_q3rot_store_block4(v0, lane, dst, dst + 64, sc, 0);
            qsa_q3rot_store_block4(v1, lane, dst + 32, dst + 80, sc, 4);
        } else {  // VB == 2
            uint8_t* dst = reinterpret_cast<uint8_t*>(v_pool) + cell * 128 + g * 64;
            qsa_q2rot_store_block4(v0, lane, dst, sc, 0);
            qsa_q2rot_store_block4(v1, lane, dst + 32, sc, 4);
        }
    } else if (role < 8) {
        const int j = role - 4;
        const float* src = idx_qk + size_t(t) * 640 + j * kIdxDim;
        float* dst = qidx + (size_t(t) * kIdxHeads + j) * kIdxDim;
        float v[4];
        const int32_t* tokp = nullptr;
        if constexpr (MROPE) tokp = p3 + 3 * size_t(pos);
        qsa_norm_rope_rot_128<MROPE>(src, iq_norm_g, eff, theta_step, lane, v, tokp);
        qsa_store4(dst, lane, v);
    } else {
        const float* src = idx_qk + size_t(t) * 640 + 512;
        float v[4];
        qsa_load4(src, lane, v);
        q4cuda::fwht128_warp(v, lane);
        const size_t roff = PREFILL ? size_t(t)
                                    : (size_t(pos) & size_t(kQsaRawRing - 1));
        uint16_t* sc = idx_raw_sc + roff * 4;
        if constexpr (IB == 4) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(idx_raw) + roff * 64;
            qsa_q4_store_block4(v, lane, dst, sc, 0);
        } else {  // IB == 2
            uint8_t* dst = reinterpret_cast<uint8_t*>(idx_raw) + roff * 32;
            qsa_q2rot_store_block4(v, lane, dst, sc, 0);
        }
    }
}

template <int KB, int VB, int IB>
__global__ void qsa_kv_tree_index_q4_kernel(const float* __restrict__ kproj,
                                            const float* __restrict__ vproj,
                                            const float* __restrict__ idx_qk,
                                            const float* __restrict__ k_norm_g,
                                            const float* __restrict__ iq_norm_g,
                                            int8_t* __restrict__ k_tree,
                                            uint16_t* __restrict__ k_tree_sc,
                                            int8_t* __restrict__ v_tree,
                                            uint16_t* __restrict__ v_tree_sc,
                                            int8_t* __restrict__ idx_tree,
                                            uint16_t* __restrict__ idx_tree_sc,
                                            float* __restrict__ qidx, float theta_step,
                                            const TreeMeta* __restrict__ meta, int slot,
                                            int T, const int32_t* __restrict__ rope_off) {
    const int blk = blockIdx.x;
    const int t = blk / 9;
    const int role = blk % 9;
    if (t >= T) return;
    const int pos = meta->pos[t];
    const int eff = pos + ((rope_off != nullptr) ? *rope_off : 0);
    const int lane = threadIdx.x & 31;
    const size_t tnode = size_t(slot) * 16 + size_t(t);
    if (role < 2) {
        const int g = role;
        const float* src = kproj + size_t(t) * kKvDim + g * kD;
        float v0[4], v1[4];
        qsa_norm_rope_rot_256(src, k_norm_g, eff, theta_step, lane, v0, v1);
        uint16_t* sc = k_tree_sc + tnode * 16 + g * 8;
        if constexpr (KB == 4) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(k_tree) + tnode * 256 + g * 128;
            qsa_q4_store_block4(v0, lane, dst, sc, 0);
            qsa_q4_store_block4(v1, lane, dst + 64, sc, 4);
        } else if constexpr (KB == 8) {
            int8_t* dst = k_tree + tnode * 512 + g * 256;
            qsa_q8rot_store_block4(v0, lane, dst, sc, 0);
            qsa_q8rot_store_block4(v1, lane, dst + 128, sc, 4);
        } else if constexpr (KB == 5) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(k_tree) + tnode * 320 + g * 160;
            qsa_q5rot_store_block4(v0, lane, dst, dst + 128, sc, 0);
            qsa_q5rot_store_block4(v1, lane, dst + 64, dst + 144, sc, 4);
        } else {  // KB == 6
            uint8_t* dst = reinterpret_cast<uint8_t*>(k_tree) + tnode * 384 + g * 192;
            uint8_t* hi = dst + 128;
            qsa_q6rot_store_block4(v0, lane, dst, hi, sc, 0);
            qsa_q6rot_store_block4(v1, lane, dst + 64, hi + 32, sc, 4);
        }
    } else if (role < 4) {
        const int g = role - 2;
        const float* src = vproj + size_t(t) * kKvDim + g * kD;
        float v0[4], v1[4];
        qsa_load4(src, lane, v0);
        qsa_load4(src + 128, lane, v1);
        q4cuda::fwht128_warp(v0, lane);
        q4cuda::fwht128_warp(v1, lane);
        uint16_t* sc = v_tree_sc + tnode * 16 + g * 8;
        if constexpr (VB == 4) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(v_tree) + tnode * 256 + g * 128;
            qsa_q4_store_block4(v0, lane, dst, sc, 0);
            qsa_q4_store_block4(v1, lane, dst + 64, sc, 4);
        } else if constexpr (VB == 3) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(v_tree) + tnode * 192 + g * 96;
            qsa_q3rot_store_block4(v0, lane, dst, dst + 64, sc, 0);
            qsa_q3rot_store_block4(v1, lane, dst + 32, dst + 80, sc, 4);
        } else {  // VB == 2
            uint8_t* dst = reinterpret_cast<uint8_t*>(v_tree) + tnode * 128 + g * 64;
            qsa_q2rot_store_block4(v0, lane, dst, sc, 0);
            qsa_q2rot_store_block4(v1, lane, dst + 32, sc, 4);
        }
    } else if (role < 8) {
        const int j = role - 4;
        const float* src = idx_qk + size_t(t) * 640 + j * kIdxDim;
        float* dst = qidx + (size_t(t) * kIdxHeads + j) * kIdxDim;
        float v[4];
        qsa_norm_rope_rot_128(src, iq_norm_g, eff, theta_step, lane, v);
        qsa_store4(dst, lane, v);
    } else {
        const float* src = idx_qk + size_t(t) * 640 + 512;
        float v[4];
        qsa_load4(src, lane, v);
        q4cuda::fwht128_warp(v, lane);
        uint16_t* sc = idx_tree_sc + tnode * 4;
        if constexpr (IB == 4) {
            uint8_t* dst = reinterpret_cast<uint8_t*>(idx_tree) + tnode * 64;
            qsa_q4_store_block4(v, lane, dst, sc, 0);
        } else {  // IB == 2
            uint8_t* dst = reinterpret_cast<uint8_t*>(idx_tree) + tnode * 32;
            qsa_q2rot_store_block4(v, lane, dst, sc, 0);
        }
    }
}

// Linear canonical pool completion: averages the 4 decoded+un-rotated raw
// keys from the per-layer raw ring, RMSNorm + IMRoPE at p-3, rotates and
// Q4-quantizes the pooled key into the compact per-pool array at j = p>>2.
template <int IB, bool MROPE = false>
__global__ void qsa_pool_q4_kernel(
    const int8_t* __restrict__ idx_ring, const uint16_t* __restrict__ idx_ring_sc,
    int8_t* __restrict__ idx_pool, uint16_t* __restrict__ idx_scale,
    const float* __restrict__ ik_norm_g, float theta_step,
    const int32_t* __restrict__ pos_dev, int T,
    const int32_t* __restrict__ p3, const int32_t* __restrict__ rope_off) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int p = pos0 + t;
    if (((p + 1) & 3) != 0) return;
    if (p < 3) return;
    const int lane = threadIdx.x & 31;
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < kPoolP; ++m) {
        const int cidx = p - 3 + m;
        const size_t roff = size_t(cidx) & size_t(kQsaRawRing - 1);
        const float s = h2f(idx_ring_sc[roff * 4 + (lane >> 3)]);
        float f[4];
        if constexpr (IB == 4) {
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(idx_ring) + roff * 64 + lane * 2);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                f[k] = float(int((raw >> (4 * k)) & 0xFu) - 8) * s;
        } else {  // IB == 2
            const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                reinterpret_cast<const uint8_t*>(idx_ring) + roff * 32 + lane);
#pragma unroll
            for (int k = 0; k < 4; ++k) f[k] = qsa_q2_level(int((raw >> (2 * k)) & 3u)) * s;
        }
        q4cuda::fwht128_warp(f, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] += f[k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= 0.25f;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(r[k], r[k], ss);
    ss = warp_sum_f(ss);
    const float inv = 1.0f / sqrtf(ss / 128.0f + kEps);
    const float4 g = *reinterpret_cast<const float4*>(ik_norm_g + lane * 4);
    r[0] = (r[0] * inv) * g.x; r[1] = (r[1] * inv) * g.y;
    r[2] = (r[2] * inv) * g.z; r[3] = (r[3] * inv) * g.w;
    const int32_t* f3 = nullptr;
    int eff_first = p - 3;
    if constexpr (MROPE) f3 = p3 + 3 * size_t(p - 3);
    else eff_first += (rope_off != nullptr) ? *rope_off : 0;
    qsa_rope64_4pl<MROPE>(r, lane, eff_first, theta_step, f3);
    q4cuda::fwht128_warp(r, lane);
    const size_t j = size_t(p >> 2);
    if constexpr (IB == 4) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(idx_pool) + j * 64;
        qsa_q4_store_block4(r, lane, dst, idx_scale + j * 4, 0);
    } else {  // IB == 2
        uint8_t* dst = reinterpret_cast<uint8_t*>(idx_pool) + j * 32;
        qsa_q2rot_store_block4(r, lane, dst, idx_scale + j * 4, 0);
    }
}

// Prefill pool completion: raw keys for cidx >= pos0 come from the shared
// chunk scratch (indexed by cidx - pos0), earlier raw keys from the per-layer
// ring; pooled keys land in the compact per-pool array at j = p>>2.
template <int IB, bool MROPE = false>
__global__ void qsa_pool_q4_prefill_kernel(
    const int8_t* __restrict__ idx_ring, const uint16_t* __restrict__ idx_ring_sc,
    const int8_t* __restrict__ idx_raw, const uint16_t* __restrict__ idx_raw_sc,
    int8_t* __restrict__ idx_pool, uint16_t* __restrict__ idx_scale,
    const float* __restrict__ ik_norm_g, float theta_step,
    const int32_t* __restrict__ pos_dev, int pos0_arg, int T,
    const int32_t* __restrict__ p3 = nullptr) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos0 = *pos_dev;
    const int p = pos0 + t;
    if (((p + 1) & 3) != 0) return;
    if (p < 3) return;
    const int lane = threadIdx.x & 31;
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < kPoolP; ++m) {
        const int cidx = p - 3 + m;
        const int8_t* kvbase;
        const uint16_t* scbase;
        size_t off;
        if (cidx < pos0) {
            off = size_t(cidx) & size_t(kQsaRawRing - 1);
            kvbase = idx_ring;
            scbase = idx_ring_sc;
        } else {
            off = size_t(cidx - pos0);
            kvbase = idx_raw;
            scbase = idx_raw_sc;
        }
        const float s = h2f(scbase[off * 4 + (lane >> 3)]);
        float f[4];
        if constexpr (IB == 4) {
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(kvbase) + off * 64 + lane * 2);
#pragma unroll
            for (int k = 0; k < 4; ++k)
                f[k] = float(int((raw >> (4 * k)) & 0xFu) - 8) * s;
        } else {  // IB == 2
            const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                reinterpret_cast<const uint8_t*>(kvbase) + off * 32 + lane);
#pragma unroll
            for (int k = 0; k < 4; ++k) f[k] = qsa_q2_level(int((raw >> (2 * k)) & 3u)) * s;
        }
        q4cuda::fwht128_warp(f, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] += f[k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= 0.25f;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(r[k], r[k], ss);
    ss = warp_sum_f(ss);
    const float inv = 1.0f / sqrtf(ss / 128.0f + kEps);
    const float4 g = *reinterpret_cast<const float4*>(ik_norm_g + lane * 4);
    r[0] = (r[0] * inv) * g.x; r[1] = (r[1] * inv) * g.y;
    r[2] = (r[2] * inv) * g.z; r[3] = (r[3] * inv) * g.w;
    const int32_t* f3 = nullptr;
    if constexpr (MROPE) f3 = p3 + 3 * size_t(p - 3);
    qsa_rope64_4pl<MROPE>(r, lane, p - 3, theta_step, f3);
    q4cuda::fwht128_warp(r, lane);
    const size_t j = size_t(p >> 2);
    if constexpr (IB == 4) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(idx_pool) + j * 64;
        qsa_q4_store_block4(r, lane, dst, idx_scale + j * 4, 0);
    } else {  // IB == 2
        uint8_t* dst = reinterpret_cast<uint8_t*>(idx_pool) + j * 32;
        qsa_q2rot_store_block4(r, lane, dst, idx_scale + j * 4, 0);
    }
}

template <int IB>
__global__ void qsa_tree_pool_q4_kernel(
    const int8_t* __restrict__ idx_ring, const uint16_t* __restrict__ idx_ring_sc,
    const int8_t* __restrict__ idx_tree, const uint16_t* __restrict__ idx_tree_sc,
    int8_t* __restrict__ pool_tree, uint16_t* __restrict__ pool_tree_sc,
    const float* __restrict__ ik_norm_g, float theta_step,
    const TreeMeta* __restrict__ meta, int slot, int T,
    const int32_t* __restrict__ rope_off) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int pos = meta->pos[t];
    if (((pos + 1) & 3) != 0) return;
    if (pos < 3) return;
    const int start = meta->start;
    const int lane = threadIdx.x & 31;
    float r[4] = {0.f, 0.f, 0.f, 0.f};
    for (int m = 0; m < kPoolP; ++m) {
        const int cidx = pos - 3 + m;
        float s;
        float f[4];
        if (cidx < start) {
            const size_t roff = size_t(cidx) & size_t(kQsaRawRing - 1);
            s = h2f(idx_ring_sc[roff * 4 + (lane >> 3)]);
            if constexpr (IB == 4) {
                const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(idx_ring) + roff * 64 + lane * 2);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    f[k] = float(int((raw >> (4 * k)) & 0xFu) - 8) * s;
            } else {
                const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                    reinterpret_cast<const uint8_t*>(idx_ring) + roff * 32 + lane);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    f[k] = qsa_q2_level(int((raw >> (2 * k)) & 3u)) * s;
            }
        } else {
            const int u = tree_ancestor_at_depth(meta, t, cidx - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            s = h2f(idx_tree_sc[tnode * 4 + (lane >> 3)]);
            if constexpr (IB == 4) {
                const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(idx_tree) + tnode * 64 + lane * 2);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    f[k] = float(int((raw >> (4 * k)) & 0xFu) - 8) * s;
            } else {
                const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                    reinterpret_cast<const uint8_t*>(idx_tree) + tnode * 32 + lane);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    f[k] = qsa_q2_level(int((raw >> (2 * k)) & 3u)) * s;
            }
        }
        q4cuda::fwht128_warp(f, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] += f[k];
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] *= 0.25f;
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) ss = fmaf(r[k], r[k], ss);
    ss = warp_sum_f(ss);
    const float inv = 1.0f / sqrtf(ss / 128.0f + kEps);
    const float4 g = *reinterpret_cast<const float4*>(ik_norm_g + lane * 4);
    r[0] = (r[0] * inv) * g.x; r[1] = (r[1] * inv) * g.y;
    r[2] = (r[2] * inv) * g.z; r[3] = (r[3] * inv) * g.w;
    const int eff_first = pos - 3 + ((rope_off != nullptr) ? *rope_off : 0);
    qsa_rope64_4pl(r, lane, eff_first, theta_step);
    q4cuda::fwht128_warp(r, lane);
    const size_t tnode = size_t(slot) * 16 + size_t(t);
    if constexpr (IB == 4) {
        uint8_t* dst = reinterpret_cast<uint8_t*>(pool_tree) + tnode * 64;
        qsa_q4_store_block4(r, lane, dst, pool_tree_sc + tnode * 4, 0);
    } else {
        uint8_t* dst = reinterpret_cast<uint8_t*>(pool_tree) + tnode * 32;
        qsa_q2rot_store_block4(r, lane, dst, pool_tree_sc + tnode * 4, 0);
    }
}

template <int IB>
__global__ void __launch_bounds__(128) qsa_pool_score_q4_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, float* __restrict__ pool_scores,
    int max_pools, int T, const int32_t* __restrict__ pos_dev) {
    const int t = blockIdx.x / kScoreBlocks;
    const int part = blockIdx.x % kScoreBlocks;
    if (t >= T) return;
    const int p = (*pos_dev) + t;
    const int n_vis = (p + 1) >> 2;
    if (n_vis <= kMaxSelPools) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* qbase = qidx + size_t(t) * kIdxHeads * kIdxDim;
    float qreg[kIdxHeads][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(qbase + h * kIdxDim + lane * 4);
        qreg[h][0] = qv.x; qreg[h][1] = qv.y; qreg[h][2] = qv.z; qreg[h][3] = qv.w;
    }
    const int w0 = part * 4 + warp;
    for (int j = w0; j < n_vis; j += kScoreBlocks * 4) {
        const float s = h2f(idx_scale[size_t(j) * 4 + (lane >> 3)]);
        float f0, f1, f2, f3;
        if constexpr (IB == 4) {
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 64 + lane * 2);
            f0 = float(int(raw & 0xFu) - 8) * s;
            f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
            f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
            f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
        } else {
            const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 32 + lane);
            f0 = qsa_q2_level(int(raw & 3u)) * s;
            f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
            f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
            f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
        }
        float a = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float dot = fmaf(qreg[h][0], f0,
                             fmaf(qreg[h][1], f1, fmaf(qreg[h][2], f2, qreg[h][3] * f3)));
            dot = warp_sum_f(dot);
            a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
        }
        if (lane == 0) pool_scores[size_t(t) * max_pools + j] = a;
    }
}

// Linear/decode multi-CTA Q4/Q2 pool-score kernel: identical per-(t,j) body
// to qsa_pool_score_q4_kernel (one warp owns pool j, fixed h=0..3 fmaf +
// warp_sum_f + ReLU/kIdxScale order); only the warp->pool assignment changes
// (2-D grid: pool-worker block, token), so pool_scores is bit-identical.
template <int IB>
__global__ void __launch_bounds__(128) qsa_pool_score_multi_q4_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, float* __restrict__ pool_scores,
    int max_pools, int T, const int32_t* __restrict__ pos_dev) {
    const int part = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T) return;
    const int p = (*pos_dev) + t;
    const int n_vis = (p + 1) >> 2;
    if (n_vis <= kMaxSelPools) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* qbase = qidx + size_t(t) * kIdxHeads * kIdxDim;
    float qreg[kIdxHeads][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(qbase + h * kIdxDim + lane * 4);
        qreg[h][0] = qv.x; qreg[h][1] = qv.y; qreg[h][2] = qv.z; qreg[h][3] = qv.w;
    }
    const int w0 = part * 4 + warp;
    const int wstride = int(gridDim.x) * 4;
    for (int j = w0; j < n_vis; j += wstride) {
        const float s = h2f(idx_scale[size_t(j) * 4 + (lane >> 3)]);
        float f0, f1, f2, f3;
        if constexpr (IB == 4) {
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 64 + lane * 2);
            f0 = float(int(raw & 0xFu) - 8) * s;
            f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
            f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
            f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
        } else {
            const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 32 + lane);
            f0 = qsa_q2_level(int(raw & 3u)) * s;
            f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
            f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
            f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
        }
        float a = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float dot = fmaf(qreg[h][0], f0,
                             fmaf(qreg[h][1], f1, fmaf(qreg[h][2], f2, qreg[h][3] * f3)));
            dot = warp_sum_f(dot);
            a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
        }
        if (lane == 0) pool_scores[size_t(t) * max_pools + j] = a;
    }
}

template <int IB>
__global__ void __launch_bounds__(128) qsa_pool_score_tree_q4_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, const int8_t* __restrict__ pool_tree,
    const uint16_t* __restrict__ pool_tree_sc, float* __restrict__ pool_scores,
    int max_pools, const TreeMeta* __restrict__ meta, int slot, int T) {
    const int t = blockIdx.x / kScoreBlocks;
    const int part = blockIdx.x % kScoreBlocks;
    if (t >= T) return;
    const int pos = meta->pos[t];
    const int n_vis = (pos + 1) >> 2;
    if (n_vis <= kMaxSelPools) return;
    const int start = meta->start;
    const int n_past = start >> 2;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float* qbase = qidx + size_t(t) * kIdxHeads * kIdxDim;
    float qreg[kIdxHeads][4];
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 qv = *reinterpret_cast<const float4*>(qbase + h * kIdxDim + lane * 4);
        qreg[h][0] = qv.x; qreg[h][1] = qv.y; qreg[h][2] = qv.z; qreg[h][3] = qv.w;
    }
    const int w0 = part * 4 + warp;
    for (int j = w0; j < n_vis; j += kScoreBlocks * 4) {
        float s;
        float f0, f1, f2, f3;
        if (j < n_past) {
            s = h2f(idx_scale[size_t(j) * 4 + (lane >> 3)]);
            if constexpr (IB == 4) {
                const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 64 + lane * 2);
                f0 = float(int(raw & 0xFu) - 8) * s;
                f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
                f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
                f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
            } else {
                const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                    reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 32 + lane);
                f0 = qsa_q2_level(int(raw & 3u)) * s;
                f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
                f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
                f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
            }
        } else {
            const int pos_end = 4 * j + 3;
            const int u = tree_ancestor_at_depth(meta, t, pos_end - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            s = h2f(pool_tree_sc[tnode * 4 + (lane >> 3)]);
            if constexpr (IB == 4) {
                const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(pool_tree) + tnode * 64 + lane * 2);
                f0 = float(int(raw & 0xFu) - 8) * s;
                f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
                f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
                f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
            } else {
                const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                    reinterpret_cast<const uint8_t*>(pool_tree) + tnode * 32 + lane);
                f0 = qsa_q2_level(int(raw & 3u)) * s;
                f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
                f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
                f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
            }
        }
        float a = 0.0f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float dot = fmaf(qreg[h][0], f0,
                             fmaf(qreg[h][1], f1, fmaf(qreg[h][2], f2, qreg[h][3] * f3)));
            dot = warp_sum_f(dot);
            a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
        }
        if (lane == 0) pool_scores[size_t(t) * max_pools + j] = a;
    }
}

// Phase 7C-5B: multi-token single-pass tree indexer pool scoring over the
// compact contiguous 72 B/pool (Q4) / 40 B/pool (Q2) array. Each warp loads
// a pooled key ONCE and scores it against all T tree tokens' q_idx heads
// (q staged in dynamic shared memory), eliminating the T-fold redundant key
// traffic and the per-pool page-table gathers of the legacy per-token kernel.
// Per (token, head) arithmetic order (FMA chain, warp_sum_f, ReLU/KIdxScale
// accumulation, tree-pool ancestor mapping) is identical to the legacy
// kernel -> bit-exact scores and top-512 selection.
template <int IB>
__global__ void __launch_bounds__(128) qsa_pool_score_tree_q4_multi_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, const int8_t* __restrict__ pool_tree,
    const uint16_t* __restrict__ pool_tree_sc, float* __restrict__ pool_scores,
    int max_pools, const TreeMeta* __restrict__ meta, int slot, int T) {
    // Wave 8B: two tree tokens share each pooled key load/dequant (each warp
    // still owns one token pair and two pools per half-warp). Per-(token,head)
    // FMA/shuffle/ReLU accumulation order is unchanged -> bit-identical.
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wglob = int(blockIdx.x) * 4 + warp;
    const int pairs = (T + 1) >> 1;
    const int nworkers = int(gridDim.x) * 4 / pairs;
    const int pairidx = wglob % pairs;
    const int pworker = wglob / pairs;
    const int tokA = 2 * pairidx;
    const int tokB = tokA + 1;
    const int r = lane & 15;
    const int g = lane >> 4;  // 0: pool j0, 1: pool j1
    const int start = meta->start;
    const int n_past = start >> 2;
    const bool actA = tokA < T && (((meta->pos[tokA] + 1) >> 2) > kMaxSelPools);
    const bool actB = tokB < T && (((meta->pos[tokB] + 1) >> 2) > kMaxSelPools);
    if (actA || actB) {
        float qA[kIdxHeads][8];
        float qB[kIdxHeads][8];
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), b0 = a0;
            float4 a1 = a0, b1 = a0;
            if (actA) {
                const float* qa = qidx + size_t(tokA) * kIdxHeads * kIdxDim + h * kIdxDim;
                a0 = *reinterpret_cast<const float4*>(qa + r * 4);
                b0 = *reinterpret_cast<const float4*>(qa + (r + 16) * 4);
            }
            if (actB) {
                const float* qb = qidx + size_t(tokB) * kIdxHeads * kIdxDim + h * kIdxDim;
                a1 = *reinterpret_cast<const float4*>(qb + r * 4);
                b1 = *reinterpret_cast<const float4*>(qb + (r + 16) * 4);
            }
            qA[h][0] = a0.x; qA[h][1] = a0.y; qA[h][2] = a0.z; qA[h][3] = a0.w;
            qA[h][4] = b0.x; qA[h][5] = b0.y; qA[h][6] = b0.z; qA[h][7] = b0.w;
            qB[h][0] = a1.x; qB[h][1] = a1.y; qB[h][2] = a1.z; qB[h][3] = a1.w;
            qB[h][4] = b1.x; qB[h][5] = b1.y; qB[h][6] = b1.z; qB[h][7] = b1.w;
        }
        const int sj0 = r >> 3;
        const int sj1 = 2 + sj0;
        for (int jp = 2 * pworker; jp < n_past; jp += 2 * nworkers) {
            const int jw = jp + g;
            const int j = (jw < n_past) ? jw : jp;
            const float s0 = h2f(qsa_ld_nc_l2_16(&idx_scale[size_t(j) * 4 + sj0]));
            const float s1 = h2f(qsa_ld_nc_l2_16(&idx_scale[size_t(j) * 4 + sj1]));
            float f0[4], f1[4];
            if constexpr (IB == 4) {
                const uint16_t raw0 = qsa_ld_nc_l2_16(
                    reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 64 + r * 2);
                const uint16_t raw1 = qsa_ld_nc_l2_16(
                    reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 64 +
                    (r + 16) * 2);
                f0[0] = float(int(raw0 & 0xFu) - 8) * s0;
                f0[1] = float(int((raw0 >> 4) & 0xFu) - 8) * s0;
                f0[2] = float(int((raw0 >> 8) & 0xFu) - 8) * s0;
                f0[3] = float(int((raw0 >> 12) & 0xFu) - 8) * s0;
                f1[0] = float(int(raw1 & 0xFu) - 8) * s1;
                f1[1] = float(int((raw1 >> 4) & 0xFu) - 8) * s1;
                f1[2] = float(int((raw1 >> 8) & 0xFu) - 8) * s1;
                f1[3] = float(int((raw1 >> 12) & 0xFu) - 8) * s1;
            } else {
                const uint32_t raw0 = qsa_ld_nc_l2_8(
                    reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 32 + r);
                const uint32_t raw1 = qsa_ld_nc_l2_8(
                    reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 32 + r + 16);
                f0[0] = qsa_q2_level(int(raw0 & 3u)) * s0;
                f0[1] = qsa_q2_level(int((raw0 >> 2) & 3u)) * s0;
                f0[2] = qsa_q2_level(int((raw0 >> 4) & 3u)) * s0;
                f0[3] = qsa_q2_level(int((raw0 >> 6) & 3u)) * s0;
                f1[0] = qsa_q2_level(int(raw1 & 3u)) * s1;
                f1[1] = qsa_q2_level(int((raw1 >> 2) & 3u)) * s1;
                f1[2] = qsa_q2_level(int((raw1 >> 4) & 3u)) * s1;
                f1[3] = qsa_q2_level(int((raw1 >> 6) & 3u)) * s1;
            }
            float aA = 0.0f, aB = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                if (actA) {
                    const float d0 = fmaf(qA[h][0], f0[0],
                                          fmaf(qA[h][1], f0[1],
                                               fmaf(qA[h][2], f0[2], qA[h][3] * f0[3])));
                    const float d1 = fmaf(qA[h][4], f1[0],
                                          fmaf(qA[h][5], f1[1],
                                               fmaf(qA[h][6], f1[2], qA[h][7] * f1[3])));
                    float v = d0 + d1;
                    v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
                    aA = fmaf(fmaxf(v, 0.0f), kIdxScale, aA);
                }
                if (actB) {
                    const float d0 = fmaf(qB[h][0], f0[0],
                                          fmaf(qB[h][1], f0[1],
                                               fmaf(qB[h][2], f0[2], qB[h][3] * f0[3])));
                    const float d1 = fmaf(qB[h][4], f1[0],
                                          fmaf(qB[h][5], f1[1],
                                               fmaf(qB[h][6], f1[2], qB[h][7] * f1[3])));
                    float v = d0 + d1;
                    v += __shfl_xor_sync(0xffffffffu, v, 8, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 4, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 2, 16);
                    v += __shfl_xor_sync(0xffffffffu, v, 1, 16);
                    aB = fmaf(fmaxf(v, 0.0f), kIdxScale, aB);
                }
            }
            if (r == 0 && jw < n_past) {
                if (actA) pool_scores[size_t(tokA) * max_pools + jw] = aA;
                if (actB) pool_scores[size_t(tokB) * max_pools + jw] = aB;
            }
        }
    }
    // Tree-side pools j >= n_past (unchanged).
    if (wglob < T * 4) {
        const int tt = wglob >> 2;
        const int j = n_past + (wglob & 3);
        const int nv = (meta->pos[tt] + 1) >> 2;
        if (nv > kMaxSelPools && j < nv) {
            float qreg[kIdxHeads][4];
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                const float4 qv = *reinterpret_cast<const float4*>(
                    qidx + size_t(tt) * kIdxHeads * kIdxDim + h * kIdxDim + lane * 4);
                qreg[h][0] = qv.x; qreg[h][1] = qv.y; qreg[h][2] = qv.z; qreg[h][3] = qv.w;
            }
            const int pos_end = 4 * j + 3;
            const int u = tree_ancestor_at_depth(meta, tt, pos_end - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            const float s = h2f(pool_tree_sc[tnode * 4 + (lane >> 3)]);
            float f0, f1, f2, f3;
            if constexpr (IB == 4) {
                const uint16_t raw = *reinterpret_cast<const uint16_t*>(
                    reinterpret_cast<const uint8_t*>(pool_tree) + tnode * 64 + lane * 2);
                f0 = float(int(raw & 0xFu) - 8) * s;
                f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
                f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
                f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
            } else {
                const uint8_t raw = *reinterpret_cast<const uint8_t*>(
                    reinterpret_cast<const uint8_t*>(pool_tree) + tnode * 32 + lane);
                f0 = qsa_q2_level(int(raw & 3u)) * s;
                f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
                f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
                f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
            }
            float a = 0.0f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                float dot = fmaf(qreg[h][0], f0,
                                 fmaf(qreg[h][1], f1, fmaf(qreg[h][2], f2, qreg[h][3] * f3)));
                dot = warp_sum_f(dot);
                a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
            }
            if (lane == 0) pool_scores[size_t(tt) * max_pools + j] = a;
        }
    }
}

__device__ __forceinline__ uint32_t qsa_pool_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void qsa_pool_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
__device__ __forceinline__ void qsa_pool_ldm_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

// P5L-2: Tensor Core (mma.m16n8k16.f32.f16.f16.f32) multi-token tiled
// indexer pool scoring for Q4Rot-family caches (IB == 4).
//
// Each CTA scores a QT=16 token x PN=64 pool tile:
//   - pooled key Q4 nibbles (offset-binary int4, value nibble-8 in [-8,7]) are
//     staged in shared memory as exact fp16 integers (-8..7 are exactly
//     representable); the per-32 f16 key scales stay fp32 in shared memory and
//     are applied to each 32-dim partial dot in fp32 before the head sum.
//   - the 16x4 query table [QT][4][128] is staged as fp16.
//   - 8 warps: warp w owns the 8-pool n-tile w*8..w*8+7 and computes all 4
//     heads (m16n8k16 per 16-dim k-step; 4 x 32-dim blocks with fp32 scale
//     merge). Row/col mapping follows mma.m16n8k16 fragments; the shared row
//     stride is 136 half (17 x 16 B) so A/B fragment loads are bank-conflict
//     free. Output rows are tokens 0..15, cols are the 8 pools of the warp.
// Only q is rounded to fp16 (rms rel err ~1.4e-4); key nibbles/scales, ReLU,
// per-head kIdxScale accumulation and store guards follow the FP32 reference.
// G1/L4: one CTA scores up to kMmaTokenSub x 16 tokens against the same 64
// pooled keys staged once in shared, reusing sk/sscale and cutting the
// nibble->fp16 key unpack traffic/conversion proportionally (the per-(t,j)
// arithmetic order is unchanged -> bit-identical pool_scores).
constexpr int kMmaTokenSub = 4;
template <int IB>
__global__ void __launch_bounds__(256) qsa_pool_score_tiled_mma_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, float* __restrict__ pool_scores, int max_pools,
    int tb, int batch_off, int pool_base, int n_vis_max,
    const int32_t* __restrict__ pos_dev) {
    static_assert(IB == 4, "qsa_pool_score_tiled_mma_kernel handles IB==4 only");
    constexpr int kS = 136;  // half per shared row (128 + 8 pad = 272 B, 16B aligned)
    __shared__ alignas(16) uint16_t sq[4 * 16 * kS];   // [head][token][dim]
    __shared__ alignas(16) uint16_t sk[64 * kS];       // [pool][dim]
    __shared__ alignas(16) float sscale[64 * 4];       // [pool][32-dim block]
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int pbase = pool_base + int(blockIdx.x) * 64;
    // --- Stage 64 pooled keys from the compact contiguous per-pool array ---
    {
        const int pl = tid >> 2;
        const int chunk = tid & 3;
        const int j = pbase + pl;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (j < n_vis_max) {
            v = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 64 + chunk * 16);
        }
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
        uint32_t* dst = reinterpret_cast<uint32_t*>(sk + pl * kS) + chunk * 16;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t p0, p1, a, b, c, d;
            qsa_nibbles8_to_bytes(w[q], p0, p1);
            qsa_small4_to_h2(p0, 0x64086408u, a, b);
            qsa_small4_to_h2(p1, 0x64086408u, c, d);
            *reinterpret_cast<uint4*>(dst + q * 4) = make_uint4(a, b, c, d);
        }
    }
    if (tid < 64) {
        const int pl = tid;
        const int j = pbase + pl;
        float4 sc = make_float4(0.f, 0.f, 0.f, 0.f);
        if (j < n_vis_max) {
            const uint2 raw =
                *reinterpret_cast<const uint2*>(idx_scale + size_t(j) * 4);
            sc.x = h2f(uint16_t(raw.x & 0xFFFFu));
            sc.y = h2f(uint16_t(raw.x >> 16));
            sc.z = h2f(uint16_t(raw.y & 0xFFFFu));
            sc.w = h2f(uint16_t(raw.y >> 16));
        }
        *reinterpret_cast<float4*>(sscale + pl * 4) = sc;
    }
    // --- Tensor Core m16n8k16 over 4 heads x 4 32-dim blocks ---
    const int group = lane >> 2;
    const int tib = lane & 3;
    const int jc = pbase + warp * 8 + 2 * tib;
    // ldmatrix fragment addresses: A = 16 tokens x 16 dims (row-major sq),
    // B = 8 pools x 16 dims (row-major sk, non-transposed m8n8 matches the
    // mma B fragment {K[pool g][dim 2t], K[pool g][dim 2t+1]}).
    const int qa_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int qa_col = ((lane >> 4) & 1) << 3;
    const int kb_row = warp * 8 + (lane & 7);
    const int kb_col = ((lane >> 3) & 1) << 3;
    const int pos_base = (*pos_dev) + batch_off;
    const int tok_block = int(blockIdx.y) * (16 * kMmaTokenSub);
#pragma unroll 1
    for (int sub = 0; sub < kMmaTokenSub; ++sub) {
        const int tbase = tok_block + sub * 16;
        if (tbase >= tb) break;
        if (sub > 0) __syncthreads();  // previous sub-tile done reading sq
        // --- Stage 16 query tokens x 4 heads x 128 dims as fp16 ---
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int g4 = tid + it * 256;
            const int row = g4 >> 5;  // token*4 + head
            const int d4 = g4 & 31;   // float4 index along 128 dims
            const int tloc = row >> 2;
            const int h = row & 3;
            const int tglob = tbase + tloc;
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tglob < tb)
                qv = *reinterpret_cast<const float4*>(qidx + size_t(tglob) * 512 + h * 128 +
                                                      d4 * 4);
            const __half2 h0 = __floats2half2_rn(qv.x, qv.y);
            const __half2 h1 = __floats2half2_rn(qv.z, qv.w);
            const uint32_t u0 = *reinterpret_cast<const uint32_t*>(&h0);
            const uint32_t u1 = *reinterpret_cast<const uint32_t*>(&h1);
            uint32_t* qdst =
                reinterpret_cast<uint32_t*>(sq + (h * 16 + tloc) * kS + d4 * 4);
            qdst[0] = u0;
            qdst[1] = u1;
        }
        __syncthreads();
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float h0 = 0.f, h1 = 0.f, h2 = 0.f, h3 = 0.f;
#pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int dim0 = blk * 32 + kk * 16;
                    uint32_t fa0, fa1, fa2, fa3, fb0, fb1;
                    qsa_pool_ldm_x4(
                        fa0, fa1, fa2, fa3,
                        qsa_pool_smem_u32(sq + (h * 16 + qa_row) * kS + dim0 + qa_col));
                    qsa_pool_ldm_x2(
                        fb0, fb1,
                        qsa_pool_smem_u32(sk + kb_row * kS + dim0 + kb_col));
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(fa0), "r"(fa1), "r"(fa2), "r"(fa3), "r"(fb0), "r"(fb1));
                }
                const float s0 = sscale[(warp * 8 + 2 * tib) * 4 + blk];
                const float s1 = sscale[(warp * 8 + 2 * tib + 1) * 4 + blk];
                h0 = fmaf(d0, s0, h0);
                h1 = fmaf(d1, s1, h1);
                h2 = fmaf(d2, s0, h2);
                h3 = fmaf(d3, s1, h3);
            }
            a0 = fmaf(fmaxf(h0, 0.f), kIdxScale, a0);
            a1 = fmaf(fmaxf(h1, 0.f), kIdxScale, a1);
            a2 = fmaf(fmaxf(h2, 0.f), kIdxScale, a2);
            a3 = fmaf(fmaxf(h3, 0.f), kIdxScale, a3);
        }
        // --- Store (rows = tokens, cols = 8 pools/warp) ---
        const int ta = tbase + group;
        if (ta < tb) {
            const int nvis = (pos_base + ta + 1) >> 2;
            if (jc < nvis) pool_scores[size_t(ta) * max_pools + jc] = a0;
            if (jc + 1 < nvis) pool_scores[size_t(ta) * max_pools + jc + 1] = a1;
        }
        const int tb_tok = ta + 8;
        if (tb_tok < tb) {
            const int nvis = (pos_base + tb_tok + 1) >> 2;
            if (jc < nvis) pool_scores[size_t(tb_tok) * max_pools + jc] = a2;
            if (jc + 1 < nvis) pool_scores[size_t(tb_tok) * max_pools + jc + 1] = a3;
        }
    }
}

// Tiled indexer pool scoring (prefill M>16): Q4 pooled keys (64 B/pool) staged
// once in shared and reused across 16 queries, matching the untitled decode
// scorer's per-query arithmetic. P5K-2B: uint4 key staging + 4-head x 2-query
// interleaved warp reductions (same per-query FP32 op order).
template <int IB>
__global__ void __launch_bounds__(256) qsa_pool_score_tiled_q4_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, float* __restrict__ pool_scores,
    int max_pools, int tb, int batch_off, int pool_base, int n_vis_max,
    const int32_t* __restrict__ pos_dev) {
    __shared__ alignas(16) uint16_t skey[64][32];
    __shared__ alignas(16) float sscale[64][4];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qbase = blockIdx.y * 16;
    const int pbase = pool_base + int(blockIdx.x) * 64;
    if constexpr (IB == 4) {
        const int pl = tid >> 2;
        const int chunk = tid & 3;
        const int j = pbase + pl;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (j < n_vis_max) {
            v = *reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 64 + chunk * 16);
        }
        *reinterpret_cast<uint4*>(&skey[pl][chunk * 8]) = v;
    } else {
        for (int i = tid; i < 64 * 32; i += 256) {
            const int pl = i >> 5;
            const int w = i & 31;
            const int j = pbase + pl;
            uint16_t raw = 0u;
            if (j < n_vis_max) {
                raw = *reinterpret_cast<const uint8_t*>(
                    reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 32 + w);
            }
            skey[pl][w] = raw;
        }
    }
    if (tid < 64) {
        const int pl = tid;
        const int j = pbase + pl;
        float4 sc4 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (j < n_vis_max) {
            const uint2 raw =
                *reinterpret_cast<const uint2*>(idx_scale + size_t(j) * 4);
            sc4.x = h2f(uint16_t(raw.x & 0xFFFFu));
            sc4.y = h2f(uint16_t(raw.x >> 16));
            sc4.z = h2f(uint16_t(raw.y & 0xFFFFu));
            sc4.w = h2f(uint16_t(raw.y >> 16));
        }
        *reinterpret_cast<float4*>(&sscale[pl][0]) = sc4;
    }
    __syncthreads();
    const int t0 = qbase + warp * 2;
    const int t1 = t0 + 1;
    const bool v0 = t0 < tb;
    const bool v1 = t1 < tb;
    const int pos_base = (*pos_dev) + batch_off;
    const int nvis0 = v0 ? ((pos_base + t0 + 1) >> 2) : 0;
    const int nvis1 = v1 ? ((pos_base + t1 + 1) >> 2) : 0;
    float q0[kIdxHeads][4], q1[kIdxHeads][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        if (v0)
            a = *reinterpret_cast<const float4*>(qidx + size_t(t0) * 512 + h * 128 + lane * 4);
        q0[h][0] = a.x; q0[h][1] = a.y; q0[h][2] = a.z; q0[h][3] = a.w;
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (v1)
            b = *reinterpret_cast<const float4*>(qidx + size_t(t1) * 512 + h * 128 + lane * 4);
        q1[h][0] = b.x; q1[h][1] = b.y; q1[h][2] = b.z; q1[h][3] = b.w;
    }
    if (v0 && v1) {
        for (int pl = 0; pl < 64; ++pl) {
            const int j = pbase + pl;
            if (j >= n_vis_max) break;
            const uint16_t raw = skey[pl][lane];
            const float s = sscale[pl][lane >> 3];
            float f0, f1, f2, f3;
            if constexpr (IB == 4) {
                f0 = float(int(raw & 0xFu) - 8) * s;
                f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
                f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
                f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
            } else {
                f0 = qsa_q2_level(int(raw & 3u)) * s;
                f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
                f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
                f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
            }
            float d0[4], d1[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                d0[h] = fmaf(q0[h][0], f0,
                             fmaf(q0[h][1], f1, fmaf(q0[h][2], f2, q0[h][3] * f3)));
#pragma unroll
            for (int h = 0; h < 4; ++h)
                d1[h] = fmaf(q1[h][0], f0,
                             fmaf(q1[h][1], f1, fmaf(q1[h][2], f2, q1[h][3] * f3)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    d0[h] += __shfl_xor_sync(0xffffffffu, d0[h], off);
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    d1[h] += __shfl_xor_sync(0xffffffffu, d1[h], off);
            }
            float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                a0 = fmaf(fmaxf(d0[h], 0.0f), kIdxScale, a0);
                a1 = fmaf(fmaxf(d1[h], 0.0f), kIdxScale, a1);
            }
            if (lane == 0) {
                if (j < nvis0) pool_scores[size_t(t0) * max_pools + j] = a0;
                if (j < nvis1) pool_scores[size_t(t1) * max_pools + j] = a1;
            }
        }
    } else if (v0) {
        for (int pl = 0; pl < 64; ++pl) {
            const int j = pbase + pl;
            if (j >= n_vis_max) break;
            const uint16_t raw = skey[pl][lane];
            const float s = sscale[pl][lane >> 3];
            float f0, f1, f2, f3;
            if constexpr (IB == 4) {
                f0 = float(int(raw & 0xFu) - 8) * s;
                f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
                f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
                f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
            } else {
                f0 = qsa_q2_level(int(raw & 3u)) * s;
                f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
                f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
                f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
            }
            float d[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                d[h] = fmaf(q0[h][0], f0,
                            fmaf(q0[h][1], f1,
                                 fmaf(q0[h][2], f2, q0[h][3] * f3)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    d[h] += __shfl_xor_sync(0xffffffffu, d[h], off);
            }
            float a = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) a = fmaf(fmaxf(d[h], 0.0f), kIdxScale, a);
            if (lane == 0 && j < nvis0) pool_scores[size_t(t0) * max_pools + j] = a;
        }
    } else if (v1) {
        for (int pl = 0; pl < 64; ++pl) {
            const int j = pbase + pl;
            if (j >= n_vis_max) break;
            const uint16_t raw = skey[pl][lane];
            const float s = sscale[pl][lane >> 3];
            float f0, f1, f2, f3;
            if constexpr (IB == 4) {
                f0 = float(int(raw & 0xFu) - 8) * s;
                f1 = float(int((raw >> 4) & 0xFu) - 8) * s;
                f2 = float(int((raw >> 8) & 0xFu) - 8) * s;
                f3 = float(int((raw >> 12) & 0xFu) - 8) * s;
            } else {
                f0 = qsa_q2_level(int(raw & 3u)) * s;
                f1 = qsa_q2_level(int((raw >> 2) & 3u)) * s;
                f2 = qsa_q2_level(int((raw >> 4) & 3u)) * s;
                f3 = qsa_q2_level(int((raw >> 6) & 3u)) * s;
            }
            float d[4];
#pragma unroll
            for (int h = 0; h < 4; ++h)
                d[h] = fmaf(q1[h][0], f0,
                            fmaf(q1[h][1], f1,
                                 fmaf(q1[h][2], f2, q1[h][3] * f3)));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int h = 0; h < 4; ++h)
                    d[h] += __shfl_xor_sync(0xffffffffu, d[h], off);
            }
            float a = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) a = fmaf(fmaxf(d[h], 0.0f), kIdxScale, a);
            if (lane == 0 && j < nvis1) pool_scores[size_t(t1) * max_pools + j] = a;
        }
    }
}

// P5K-2B: ex2.approx.ftz matches __expf's MUFU.EX2 for all arguments >= -87.3
// (only the subnormal/slow-path guard is dropped). Used in prefill attention.
__device__ __forceinline__ float qsa_expf_ftz(float x) {
    const float y = x * 1.4426950408889634f;
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(y));
    return r;
}

// One cell for the 1-head per-warp split decode/tree kernels (lane owns 8
// contiguous rotated dims of the 256-dim kv head).
template <int KB, int VB>
__device__ __forceinline__ void qsa_q4_cell_8dim(
    const void* __restrict__ kptr, uint16_t ksc_u, const void* __restrict__ vptr,
    uint16_t vsc_u, const float q[8], float& m, float& l, float acc[8], int lane) {
    float dot;
    if constexpr (KB == 4) {
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(kptr) + lane * 4);
        dot = q[0] * float(int(kw & 0xFu) - 8);
        dot = fmaf(q[1], float(int((kw >> 4) & 0xFu) - 8), dot);
        dot = fmaf(q[2], float(int((kw >> 8) & 0xFu) - 8), dot);
        dot = fmaf(q[3], float(int((kw >> 12) & 0xFu) - 8), dot);
        dot = fmaf(q[4], float(int((kw >> 16) & 0xFu) - 8), dot);
        dot = fmaf(q[5], float(int((kw >> 20) & 0xFu) - 8), dot);
        dot = fmaf(q[6], float(int((kw >> 24) & 0xFu) - 8), dot);
        dot = fmaf(q[7], float(int((kw >> 28) & 0xFu) - 8), dot);
    } else if constexpr (KB == 6) {
        const uint8_t* kp = static_cast<const uint8_t*>(kptr);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(kp + 128 + lane * 2);
        auto kv = [&](int k) {
            return float(int(((lo >> (4 * k)) & 0xFu) | (((hi >> (2 * k)) & 3u) << 4)) - 32);
        };
        dot = q[0] * kv(0);
        dot = fmaf(q[1], kv(1), dot);
        dot = fmaf(q[2], kv(2), dot);
        dot = fmaf(q[3], kv(3), dot);
        dot = fmaf(q[4], kv(4), dot);
        dot = fmaf(q[5], kv(5), dot);
        dot = fmaf(q[6], kv(6), dot);
        dot = fmaf(q[7], kv(7), dot);
    } else if constexpr (KB == 5) {
        const uint8_t* kp = static_cast<const uint8_t*>(kptr);
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
        const uint32_t hi = kp[128 + lane];
        auto kv = [&](int k) {
            return float(int(((lo >> (4 * k)) & 0xFu) |
                             (((hi >> k) & 1u) << 4)) - 16);
        };
        dot = q[0] * kv(0);
        dot = fmaf(q[1], kv(1), dot);
        dot = fmaf(q[2], kv(2), dot);
        dot = fmaf(q[3], kv(3), dot);
        dot = fmaf(q[4], kv(4), dot);
        dot = fmaf(q[5], kv(5), dot);
        dot = fmaf(q[6], kv(6), dot);
        dot = fmaf(q[7], kv(7), dot);
    } else {  // KB == 8
        const uint2 kw = *reinterpret_cast<const uint2*>(
            static_cast<const int8_t*>(kptr) + lane * 8);
        dot = q[0] * float(static_cast<int8_t>(kw.x));
        dot = fmaf(q[1], float(static_cast<int8_t>(kw.x >> 8)), dot);
        dot = fmaf(q[2], float(static_cast<int8_t>(kw.x >> 16)), dot);
        dot = fmaf(q[3], float(static_cast<int8_t>(kw.x >> 24)), dot);
        dot = fmaf(q[4], float(static_cast<int8_t>(kw.y)), dot);
        dot = fmaf(q[5], float(static_cast<int8_t>(kw.y >> 8)), dot);
        dot = fmaf(q[6], float(static_cast<int8_t>(kw.y >> 16)), dot);
        dot = fmaf(q[7], float(static_cast<int8_t>(kw.y >> 24)), dot);
    }
    dot *= h2f(ksc_u);
    dot = warp_sum_f(dot);
    const float score = dot * kAttnScale;
    const float mnew = fmaxf(m, score);
    const float alpha = __expf(m - mnew);
    const float w = __expf(score - mnew);
    l = fmaf(l, alpha, w);
    m = mnew;
    const float ws = w * h2f(vsc_u);
    if constexpr (VB == 4) {
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(vptr) + lane * 4);
        acc[0] = fmaf(acc[0], alpha, ws * float(int(vw & 0xFu) - 8));
        acc[1] = fmaf(acc[1], alpha, ws * float(int((vw >> 4) & 0xFu) - 8));
        acc[2] = fmaf(acc[2], alpha, ws * float(int((vw >> 8) & 0xFu) - 8));
        acc[3] = fmaf(acc[3], alpha, ws * float(int((vw >> 12) & 0xFu) - 8));
        acc[4] = fmaf(acc[4], alpha, ws * float(int((vw >> 16) & 0xFu) - 8));
        acc[5] = fmaf(acc[5], alpha, ws * float(int((vw >> 20) & 0xFu) - 8));
        acc[6] = fmaf(acc[6], alpha, ws * float(int((vw >> 24) & 0xFu) - 8));
        acc[7] = fmaf(acc[7], alpha, ws * float(int((vw >> 28) & 0xFu) - 8));
    } else if constexpr (VB == 3) {
        const uint8_t* vp = static_cast<const uint8_t*>(vptr);
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(vp + lane * 2);
        const uint32_t hi = vp[64 + lane];
        auto lv = [&](int k) {
            return qsa_q3_level(int(((lo >> (2 * k)) & 3u) | (((hi >> k) & 1u) << 2)));
        };
        acc[0] = fmaf(acc[0], alpha, ws * lv(0));
        acc[1] = fmaf(acc[1], alpha, ws * lv(1));
        acc[2] = fmaf(acc[2], alpha, ws * lv(2));
        acc[3] = fmaf(acc[3], alpha, ws * lv(3));
        acc[4] = fmaf(acc[4], alpha, ws * lv(4));
        acc[5] = fmaf(acc[5], alpha, ws * lv(5));
        acc[6] = fmaf(acc[6], alpha, ws * lv(6));
        acc[7] = fmaf(acc[7], alpha, ws * lv(7));
    } else {  // VB == 2
        const uint32_t vw = *reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(vptr) + lane * 2);
        acc[0] = fmaf(acc[0], alpha, ws * qsa_q2_level(int(vw & 3u)));
        acc[1] = fmaf(acc[1], alpha, ws * qsa_q2_level(int((vw >> 2) & 3u)));
        acc[2] = fmaf(acc[2], alpha, ws * qsa_q2_level(int((vw >> 4) & 3u)));
        acc[3] = fmaf(acc[3], alpha, ws * qsa_q2_level(int((vw >> 6) & 3u)));
        acc[4] = fmaf(acc[4], alpha, ws * qsa_q2_level(int((vw >> 8) & 3u)));
        acc[5] = fmaf(acc[5], alpha, ws * qsa_q2_level(int((vw >> 10) & 3u)));
        acc[6] = fmaf(acc[6], alpha, ws * qsa_q2_level(int((vw >> 12) & 3u)));
        acc[7] = fmaf(acc[7], alpha, ws * qsa_q2_level(int((vw >> 14) & 3u)));
    }
}

// Phase 7C-5B: decode one K/V vector (lane owns 8 contiguous dims) into
// float values with the exact same dequant arithmetic as qsa_q4_cell_8dim.
template <int KB>
__device__ __forceinline__ void qsa_q4_k_decode8(const uint8_t* kp, int lane, float k[8]) {
    if constexpr (KB == 4) {
        const uint32_t kw = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
        k[0] = float(int(kw & 0xFu) - 8);
        k[1] = float(int((kw >> 4) & 0xFu) - 8);
        k[2] = float(int((kw >> 8) & 0xFu) - 8);
        k[3] = float(int((kw >> 12) & 0xFu) - 8);
        k[4] = float(int((kw >> 16) & 0xFu) - 8);
        k[5] = float(int((kw >> 20) & 0xFu) - 8);
        k[6] = float(int((kw >> 24) & 0xFu) - 8);
        k[7] = float(int((kw >> 28) & 0xFu) - 8);
    } else if constexpr (KB == 6) {
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
        const uint32_t hi = *reinterpret_cast<const uint16_t*>(kp + 128 + lane * 2);
        auto kv = [&](int j) {
            return float(int(((lo >> (4 * j)) & 0xFu) | (((hi >> (2 * j)) & 3u) << 4)) - 32);
        };
        k[0] = kv(0); k[1] = kv(1); k[2] = kv(2); k[3] = kv(3);
        k[4] = kv(4); k[5] = kv(5); k[6] = kv(6); k[7] = kv(7);
    } else if constexpr (KB == 5) {
        const uint32_t lo = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
        const uint32_t hi = kp[128 + lane];
        auto kv = [&](int j) {
            return float(int(((lo >> (4 * j)) & 0xFu) |
                             (((hi >> j) & 1u) << 4)) - 16);
        };
        k[0] = kv(0); k[1] = kv(1); k[2] = kv(2); k[3] = kv(3);
        k[4] = kv(4); k[5] = kv(5); k[6] = kv(6); k[7] = kv(7);
    } else {  // KB == 8
        const uint2 kw = *reinterpret_cast<const uint2*>(kp + lane * 8);
        k[0] = float(static_cast<int8_t>(kw.x));
        k[1] = float(static_cast<int8_t>(kw.x >> 8));
        k[2] = float(static_cast<int8_t>(kw.x >> 16));
        k[3] = float(static_cast<int8_t>(kw.x >> 24));
        k[4] = float(static_cast<int8_t>(kw.y));
        k[5] = float(static_cast<int8_t>(kw.y >> 8));
        k[6] = float(static_cast<int8_t>(kw.y >> 16));
        k[7] = float(static_cast<int8_t>(kw.y >> 24));
    }
}

template <int VB>
__device__ __forceinline__ void qsa_q4_v_decode8(const uint8_t* vp, int lane, float v[8]) {
    if constexpr (VB == 4) {
        const uint32_t vw = *reinterpret_cast<const uint32_t*>(vp + lane * 4);
        v[0] = float(int(vw & 0xFu) - 8);
        v[1] = float(int((vw >> 4) & 0xFu) - 8);
        v[2] = float(int((vw >> 8) & 0xFu) - 8);
        v[3] = float(int((vw >> 12) & 0xFu) - 8);
        v[4] = float(int((vw >> 16) & 0xFu) - 8);
        v[5] = float(int((vw >> 20) & 0xFu) - 8);
        v[6] = float(int((vw >> 24) & 0xFu) - 8);
        v[7] = float(int((vw >> 28) & 0xFu) - 8);
    } else if constexpr (VB == 3) {
        const uint32_t lo = *reinterpret_cast<const uint16_t*>(vp + lane * 2);
        const uint32_t hi = vp[64 + lane];
        auto lv = [&](int j) {
            return qsa_q3_level(int(((lo >> (2 * j)) & 3u) | (((hi >> j) & 1u) << 2)));
        };
        v[0] = lv(0); v[1] = lv(1); v[2] = lv(2); v[3] = lv(3);
        v[4] = lv(4); v[5] = lv(5); v[6] = lv(6); v[7] = lv(7);
    } else {  // VB == 2
        const uint32_t vw = *reinterpret_cast<const uint16_t*>(vp + lane * 2);
        v[0] = qsa_q2_level(int(vw & 3u));
        v[1] = qsa_q2_level(int((vw >> 2) & 3u));
        v[2] = qsa_q2_level(int((vw >> 4) & 3u));
        v[3] = qsa_q2_level(int((vw >> 6) & 3u));
        v[4] = qsa_q2_level(int((vw >> 8) & 3u));
        v[5] = qsa_q2_level(int((vw >> 10) & 3u));
        v[6] = qsa_q2_level(int((vw >> 12) & 3u));
        v[7] = qsa_q2_level(int((vw >> 14) & 3u));
    }
}

struct QsaRawKV {
    uint32_t k0, k1, v0;
    uint16_t ksc, vsc;
};

template <int KB, int VB>
__device__ __forceinline__ void qsa_raw_kv_load(const uint8_t* kptr, const uint8_t* vptr,
                                                uint16_t ksc, uint16_t vsc, int lane,
                                                QsaRawKV& r) {
    r.ksc = ksc;
    r.vsc = vsc;
    if constexpr (KB == 4) {
        r.k0 = *reinterpret_cast<const uint32_t*>(kptr + lane * 4);
        r.k1 = 0u;
    } else if constexpr (KB == 6) {
        r.k0 = *reinterpret_cast<const uint32_t*>(kptr + lane * 4);
        r.k1 = *reinterpret_cast<const uint16_t*>(kptr + 128 + lane * 2);
    } else if constexpr (KB == 5) {
        r.k0 = *reinterpret_cast<const uint32_t*>(kptr + lane * 4);
        r.k1 = kptr[128 + lane];
    } else {  // KB == 8
        const uint2 kw = *reinterpret_cast<const uint2*>(kptr + lane * 8);
        r.k0 = kw.x;
        r.k1 = kw.y;
    }
    if constexpr (VB == 4) {
        r.v0 = *reinterpret_cast<const uint32_t*>(vptr + lane * 4);
    } else if constexpr (VB == 3) {
        r.v0 = uint32_t(*reinterpret_cast<const uint16_t*>(vptr + lane * 2)) |
               (uint32_t(vptr[64 + lane]) << 16);
    } else {  // VB == 2
        r.v0 = uint32_t(*reinterpret_cast<const uint16_t*>(vptr + lane * 2));
    }
}

template <int KB>
__device__ __forceinline__ void qsa_decode_k_raw(const QsaRawKV& r, int lane, float k[8]) {
    (void)lane;
    if constexpr (KB == 4) {
        const uint32_t kw = r.k0;
        k[0] = float(int(kw & 0xFu) - 8);
        k[1] = float(int((kw >> 4) & 0xFu) - 8);
        k[2] = float(int((kw >> 8) & 0xFu) - 8);
        k[3] = float(int((kw >> 12) & 0xFu) - 8);
        k[4] = float(int((kw >> 16) & 0xFu) - 8);
        k[5] = float(int((kw >> 20) & 0xFu) - 8);
        k[6] = float(int((kw >> 24) & 0xFu) - 8);
        k[7] = float(int((kw >> 28) & 0xFu) - 8);
    } else if constexpr (KB == 6) {
        auto kv = [&](int j) {
            return float(int(((r.k0 >> (4 * j)) & 0xFu) |
                             (((r.k1 >> (2 * j)) & 3u) << 4)) - 32);
        };
        k[0] = kv(0); k[1] = kv(1); k[2] = kv(2); k[3] = kv(3);
        k[4] = kv(4); k[5] = kv(5); k[6] = kv(6); k[7] = kv(7);
    } else if constexpr (KB == 5) {
        auto kv = [&](int j) {
            return float(int(((r.k0 >> (4 * j)) & 0xFu) |
                             (((r.k1 >> j) & 1u) << 4)) - 16);
        };
        k[0] = kv(0); k[1] = kv(1); k[2] = kv(2); k[3] = kv(3);
        k[4] = kv(4); k[5] = kv(5); k[6] = kv(6); k[7] = kv(7);
    } else {  // KB == 8
        k[0] = float(static_cast<int8_t>(r.k0));
        k[1] = float(static_cast<int8_t>(r.k0 >> 8));
        k[2] = float(static_cast<int8_t>(r.k0 >> 16));
        k[3] = float(static_cast<int8_t>(r.k0 >> 24));
        k[4] = float(static_cast<int8_t>(r.k1));
        k[5] = float(static_cast<int8_t>(r.k1 >> 8));
        k[6] = float(static_cast<int8_t>(r.k1 >> 16));
        k[7] = float(static_cast<int8_t>(r.k1 >> 24));
    }
}

template <int VB>
__device__ __forceinline__ void qsa_decode_v_raw(const QsaRawKV& r, int lane, float v[8]) {
    (void)lane;
    if constexpr (VB == 4) {
        const uint32_t vw = r.v0;
        v[0] = float(int(vw & 0xFu) - 8);
        v[1] = float(int((vw >> 4) & 0xFu) - 8);
        v[2] = float(int((vw >> 8) & 0xFu) - 8);
        v[3] = float(int((vw >> 12) & 0xFu) - 8);
        v[4] = float(int((vw >> 16) & 0xFu) - 8);
        v[5] = float(int((vw >> 20) & 0xFu) - 8);
        v[6] = float(int((vw >> 24) & 0xFu) - 8);
        v[7] = float(int((vw >> 28) & 0xFu) - 8);
    } else if constexpr (VB == 3) {
        const uint32_t lo = r.v0 & 0xFFFFu;
        const uint32_t hi = (r.v0 >> 16) & 0xFFu;
        auto lv = [&](int j) {
            return qsa_q3_level(int(((lo >> (2 * j)) & 3u) | (((hi >> j) & 1u) << 2)));
        };
        v[0] = lv(0); v[1] = lv(1); v[2] = lv(2); v[3] = lv(3);
        v[4] = lv(4); v[5] = lv(5); v[6] = lv(6); v[7] = lv(7);
    } else {  // VB == 2
        v[0] = qsa_q2_level(int(r.v0 & 3u));
        v[1] = qsa_q2_level(int((r.v0 >> 2) & 3u));
        v[2] = qsa_q2_level(int((r.v0 >> 4) & 3u));
        v[3] = qsa_q2_level(int((r.v0 >> 6) & 3u));
        v[4] = qsa_q2_level(int((r.v0 >> 8) & 3u));
        v[5] = qsa_q2_level(int((r.v0 >> 10) & 3u));
        v[6] = qsa_q2_level(int((r.v0 >> 12) & 3u));
        v[7] = qsa_q2_level(int((r.v0 >> 14) & 3u));
    }
}

// Phase 7C-5B: 4-head-grouped split attention over the selected cell list.
// All 4 heads of a head group share the same KV head (g = h0 >> 3) so each
// K/V cell is loaded and dequantized ONCE per block (4x less KV traffic and
// 4x fewer blocks than the per-head kernel). Per-head arithmetic order
// (dot FMA chain, warp_sum_f, online softmax, V accumulation, 4-warp split
// reduction) is identical to qsa_attention_split_tree_q4_kernel.
template <int KB, int VB>
__global__ void __launch_bounds__(128, 5) qsa_attention_split_tree_q4_group_kernel(
    const float* __restrict__ qn, const int32_t* __restrict__ kept_cells,
    const int32_t* __restrict__ kept_count, const int32_t* __restrict__ pt,
    const int8_t* __restrict__ k_pool, const uint16_t* __restrict__ k_scale,
    const int8_t* __restrict__ v_pool, const uint16_t* __restrict__ v_scale,
    const int8_t* __restrict__ k_tree, const uint16_t* __restrict__ k_tree_sc,
    const int8_t* __restrict__ v_tree, const uint16_t* __restrict__ v_tree_sc,
    float* __restrict__ partial, int splits, int T, int slot,
    const TreeMeta* __restrict__ meta) {
    constexpr int HG = 4;
    __shared__ float sm[4][HG], sl[4][HG];
    // Two-stage epilogue buffer: heads {0,1} then {2,3} (8 KiB instead of 16)
    __shared__ float sacc[4][2 * 256];
    // q staged in shared (4 KiB) to cut per-thread live registers so the
    // kernel holds 5 resident CTAs/SM (96 regs limit, zero spills).
    __shared__ alignas(16) float4 sq[HG][32][2];
    const int block = blockIdx.x;
    const int t = block % T;
    const int hg = (block / T) % (kHeads / HG);
    const int s = block / (T * (kHeads / HG));
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int h0 = hg * HG;
    const int g = h0 >> 3;
    // Stage q (4 heads x 32 lanes x 8 floats) using all 128 threads.
    for (int i = tid; i < HG * 32; i += 128) {
        const int hh = i >> 5;
        const int l = i & 31;
        const float* qsrc = qn + (size_t(t) * kHeads + h0 + hh) * kD + l * 8;
        const float4 qa = *reinterpret_cast<const float4*>(qsrc);
        const float4 qb = *reinterpret_cast<const float4*>(qsrc + 4);
        sq[hh][l][0] = qa;
        sq[hh][l][1] = qb;
    }
    __syncthreads();
    float m[HG], l[HG];
    float acc[HG][8];
#pragma unroll
    for (int hh = 0; hh < HG; ++hh) {
        m[hh] = -INFINITY;
        l[hh] = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[hh][k] = 0.0f;
    }
    const int count = kept_count[t];
    const int end = (count * (s + 1)) / splits;
    const int32_t* cl = kept_cells + size_t(t) * 2052;
    constexpr size_t kKCell = KB == 4 ? 256 : (KB == 5 ? 320 : (KB == 6 ? 384 : 512));
    constexpr size_t kKHead = KB == 4 ? 128 : (KB == 5 ? 160 : (KB == 6 ? 192 : 256));
    constexpr size_t kVStride =
        VB == 4 ? 256 : (VB == 2 ? 128 : (VB == 3 ? 192 : 512));
    constexpr size_t kVHead = VB == 4 ? 128 : (VB == 2 ? 64 : (VB == 3 ? 96 : 256));
    auto load_cell = [&](int idx, QsaRawKV& out) {
        const int cidx = cl[idx];
        const uint8_t* kptr;
        const uint8_t* vptr;
        uint16_t ksc_u, vsc_u;
        const int start = meta->start;
        const int scol = g * 8 + (lane >> 2);
        if (cidx < start) {
            const int page = pt[cidx >> 7];
            const int off = cidx & 127;
            const size_t cell = size_t(page) * kPage + size_t(off);
            kptr = reinterpret_cast<const uint8_t*>(k_pool) + cell * kKCell + g * kKHead;
            vptr = reinterpret_cast<const uint8_t*>(v_pool) + cell * kVStride + g * kVHead;
            ksc_u = k_scale[cell * 16 + scol];
            vsc_u = v_scale[cell * 16 + scol];
        } else {
            const int u = tree_ancestor_at_depth(meta, t, cidx - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            kptr = reinterpret_cast<const uint8_t*>(k_tree) + tnode * kKCell + g * kKHead;
            vptr = reinterpret_cast<const uint8_t*>(v_tree) + tnode * kVStride + g * kVHead;
            ksc_u = k_tree_sc[tnode * 16 + scol];
            vsc_u = v_tree_sc[tnode * 16 + scol];
        }
        qsa_raw_kv_load<KB, VB>(kptr, vptr, ksc_u, vsc_u, lane, out);
    };
    const int i0 = (count * s) / splits + warp;
    if (i0 < end) {
        QsaRawKV cur, nxt;
        load_cell(i0, cur);
        for (int i = i0; i < end; i += 4) {
            if (i + 4 < end) load_cell(i + 4, nxt);
            float kf[8], vf[8];
            qsa_decode_k_raw<KB>(cur, lane, kf);
            qsa_decode_v_raw<VB>(cur, lane, vf);
            const float ks = h2f(cur.ksc);
            const float vs = h2f(cur.vsc);
#pragma unroll
            for (int hh = 0; hh < HG; ++hh) {
                const float4 qa = sq[hh][lane][0];
                const float4 qb = sq[hh][lane][1];
                float dot = qa.x * kf[0];
                dot = fmaf(qa.y, kf[1], dot);
                dot = fmaf(qa.z, kf[2], dot);
                dot = fmaf(qa.w, kf[3], dot);
                dot = fmaf(qb.x, kf[4], dot);
                dot = fmaf(qb.y, kf[5], dot);
                dot = fmaf(qb.z, kf[6], dot);
                dot = fmaf(qb.w, kf[7], dot);
                dot *= ks;
                dot = warp_sum_f(dot);
                const float score = dot * kAttnScale;
                const float mnew = fmaxf(m[hh], score);
                const float alpha = __expf(m[hh] - mnew);
                const float w = __expf(score - mnew);
                l[hh] = fmaf(l[hh], alpha, w);
                m[hh] = mnew;
                const float ws = w * vs;
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    acc[hh][k] = fmaf(acc[hh][k], alpha, ws * vf[k]);
            }
            if (i + 4 < end) cur = nxt;
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int hh = 0; hh < HG; ++hh) {
            sm[warp][hh] = m[hh];
            sl[warp][hh] = l[hh];
        }
    }
    // Epilogue: heads 0,1 then 2,3 through the 2-head shared accumulator.
    const int dbase = lane * 8;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int k = 0; k < 8; ++k) sacc[warp][hh * 256 + dbase + k] = acc[hh][k];
    __syncthreads();
    if (warp < 2) {
        const int hh = warp;
        const float mall = fmaxf(fmaxf(sm[0][hh], sm[1][hh]), fmaxf(sm[2][hh], sm[3][hh]));
        float lall = 0.0f;
        float out[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            if (sl[wi][hh] <= 0.0f) continue;
            const float aw = __expf(sm[wi][hh] - mall);
            lall += sl[wi][hh] * aw;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                out[k] = fmaf(sacc[wi][hh * 256 + dbase + k], aw, out[k]);
        }
        const int th = t * kHeads + h0 + hh;
        float* dst = partial + (size_t(th) * splits + s) * 258;
        if (lane == 0) {
            dst[0] = (lall > 0.0f) ? mall : -INFINITY;
            dst[1] = lall;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[2 + dbase + k] = out[k];
    }
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int k = 0; k < 8; ++k) sacc[warp][hh * 256 + dbase + k] = acc[2 + hh][k];
    __syncthreads();
    if (warp >= 2) {
        const int hh = warp - 2;
        const int ch = 2 + hh;
        const float mall = fmaxf(fmaxf(sm[0][ch], sm[1][ch]), fmaxf(sm[2][ch], sm[3][ch]));
        float lall = 0.0f;
        float out[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            if (sl[wi][ch] <= 0.0f) continue;
            const float aw = __expf(sm[wi][ch] - mall);
            lall += sl[wi][ch] * aw;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                out[k] = fmaf(sacc[wi][hh * 256 + dbase + k], aw, out[k]);
        }
        const int th = t * kHeads + h0 + ch;
        float* dst = partial + (size_t(th) * splits + s) * 258;
        if (lane == 0) {
            dst[0] = (lall > 0.0f) ? mall : -INFINITY;
            dst[1] = lall;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[2 + dbase + k] = out[k];
    }
}

template <int KB, int VB>
__global__ void __launch_bounds__(128, 1) qsa_attention_split_q4_kernel(
    const float* __restrict__ qn, const int32_t* __restrict__ kept_cells,
    const int32_t* __restrict__ kept_count, const int32_t* __restrict__ pt,
    const int8_t* __restrict__ k_pool, const uint16_t* __restrict__ k_scale,
    const int8_t* __restrict__ v_pool, const uint16_t* __restrict__ v_scale,
    float* __restrict__ partial, int splits, int T) {
    __shared__ float sm[4], sl[4], sacc[4 * 256];
    const int block = blockIdx.x;
    const int t = block % T;
    const int h = (block / T) % kHeads;
    const int s = block / (T * kHeads);
    const int th = t * kHeads + h;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = h >> 3;
    const int dbase = lane * 8;
    const int scol = g * 8 + (lane >> 2);
    const float* qsrc = qn + (size_t(t) * kHeads + h) * kD + dbase;
    float q[8];
    {
        const float4 qa = *reinterpret_cast<const float4*>(qsrc);
        const float4 qb = *reinterpret_cast<const float4*>(qsrc + 4);
        q[0] = qa.x; q[1] = qa.y; q[2] = qa.z; q[3] = qa.w;
        q[4] = qb.x; q[5] = qb.y; q[6] = qb.z; q[7] = qb.w;
    }
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int count = kept_count[t];
    const int begin = (count * s) / splits;
    const int end = (count * (s + 1)) / splits;
    const int32_t* cl = kept_cells + size_t(t) * 2052;
    constexpr size_t kKCell = KB == 4 ? 256 : (KB == 5 ? 320 : (KB == 6 ? 384 : 512));
    constexpr size_t kKHead = KB == 4 ? 128 : (KB == 5 ? 160 : (KB == 6 ? 192 : 256));
    constexpr size_t kVStride =
        VB == 4 ? 256 : (VB == 2 ? 128 : (VB == 3 ? 192 : 512));
    constexpr size_t kVHead = VB == 4 ? 128 : (VB == 2 ? 64 : (VB == 3 ? 96 : 256));
    for (int i = begin + warp; i < end; i += 4) {
        const int cidx = cl[i];
        const int page = pt[cidx >> 7];
        const int off = cidx & 127;
        const size_t cell = size_t(page) * kPage + size_t(off);
        const uint8_t* kptr = reinterpret_cast<const uint8_t*>(k_pool) +
                              cell * kKCell + g * kKHead;
        const uint8_t* vptr = reinterpret_cast<const uint8_t*>(v_pool) +
                              cell * kVStride + g * kVHead;
        qsa_q4_cell_8dim<KB, VB>(kptr, k_scale[cell * 16 + scol], vptr,
                                 v_scale[cell * 16 + scol], q, m, l, acc, lane);
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int k = 0; k < 8; ++k) sacc[warp * 256 + dbase + k] = acc[k];
    __syncthreads();
    if (warp == 0) {
        const float mall = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float lall = 0.0f;
        float out[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            if (sl[wi] <= 0.0f) continue;
            const float aw = __expf(sm[wi] - mall);
            lall += sl[wi] * aw;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                out[k] = fmaf(sacc[wi * 256 + dbase + k], aw, out[k]);
        }
        float* dst = partial + (size_t(th) * splits + s) * 258;
        if (lane == 0) {
            dst[0] = (lall > 0.0f) ? mall : -INFINITY;
            dst[1] = lall;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[2 + dbase + k] = out[k];
    }
}

template <int KB, int VB>
__global__ void __launch_bounds__(128, 1) qsa_attention_split_tree_q4_kernel(
    const float* __restrict__ qn, const int32_t* __restrict__ kept_cells,
    const int32_t* __restrict__ kept_count, const int32_t* __restrict__ pt,
    const int8_t* __restrict__ k_pool, const uint16_t* __restrict__ k_scale,
    const int8_t* __restrict__ v_pool, const uint16_t* __restrict__ v_scale,
    const int8_t* __restrict__ k_tree, const uint16_t* __restrict__ k_tree_sc,
    const int8_t* __restrict__ v_tree, const uint16_t* __restrict__ v_tree_sc,
    float* __restrict__ partial, int splits, int T, int slot,
    const TreeMeta* __restrict__ meta) {
    __shared__ float sm[4], sl[4], sacc[4 * 256];
    const int block = blockIdx.x;
    const int t = block % T;
    const int h = (block / T) % kHeads;
    const int s = block / (T * kHeads);
    const int th = t * kHeads + h;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = h >> 3;
    const int dbase = lane * 8;
    const int scol = g * 8 + (lane >> 2);
    const int start = meta->start;
    const float* qsrc = qn + (size_t(t) * kHeads + h) * kD + dbase;
    float q[8];
    {
        const float4 qa = *reinterpret_cast<const float4*>(qsrc);
        const float4 qb = *reinterpret_cast<const float4*>(qsrc + 4);
        q[0] = qa.x; q[1] = qa.y; q[2] = qa.z; q[3] = qa.w;
        q[4] = qb.x; q[5] = qb.y; q[6] = qb.z; q[7] = qb.w;
    }
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int count = kept_count[t];
    const int begin = (count * s) / splits;
    const int end = (count * (s + 1)) / splits;
    const int32_t* cl = kept_cells + size_t(t) * 2052;
    constexpr size_t kKCell = KB == 4 ? 256 : (KB == 5 ? 320 : (KB == 6 ? 384 : 512));
    constexpr size_t kKHead = KB == 4 ? 128 : (KB == 5 ? 160 : (KB == 6 ? 192 : 256));
    constexpr size_t kVStride =
        VB == 4 ? 256 : (VB == 2 ? 128 : (VB == 3 ? 192 : 512));
    constexpr size_t kVHead = VB == 4 ? 128 : (VB == 2 ? 64 : (VB == 3 ? 96 : 256));
    for (int i = begin + warp; i < end; i += 4) {
        const int cidx = cl[i];
        const uint8_t* kptr;
        const uint8_t* vptr;
        uint16_t ksc_u, vsc_u;
        if (cidx < start) {
            const int page = pt[cidx >> 7];
            const int off = cidx & 127;
            const size_t cell = size_t(page) * kPage + size_t(off);
            kptr = reinterpret_cast<const uint8_t*>(k_pool) + cell * kKCell + g * kKHead;
            vptr = reinterpret_cast<const uint8_t*>(v_pool) + cell * kVStride + g * kVHead;
            ksc_u = k_scale[cell * 16 + scol];
            vsc_u = v_scale[cell * 16 + scol];
        } else {
            const int u = tree_ancestor_at_depth(meta, t, cidx - start);
            const size_t tnode = size_t(slot) * 16 + size_t(u);
            kptr = reinterpret_cast<const uint8_t*>(k_tree) + tnode * kKCell + g * kKHead;
            vptr = reinterpret_cast<const uint8_t*>(v_tree) + tnode * kVStride + g * kVHead;
            ksc_u = k_tree_sc[tnode * 16 + scol];
            vsc_u = v_tree_sc[tnode * 16 + scol];
        }
        qsa_q4_cell_8dim<KB, VB>(kptr, ksc_u, vptr, vsc_u, q, m, l, acc, lane);
    }
    if (lane == 0) { sm[warp] = m; sl[warp] = l; }
#pragma unroll
    for (int k = 0; k < 8; ++k) sacc[warp * 256 + dbase + k] = acc[k];
    __syncthreads();
    if (warp == 0) {
        const float mall = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
        float lall = 0.0f;
        float out[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            if (sl[wi] <= 0.0f) continue;
            const float aw = __expf(sm[wi] - mall);
            lall += sl[wi] * aw;
#pragma unroll
            for (int k = 0; k < 8; ++k)
                out[k] = fmaf(sacc[wi * 256 + dbase + k], aw, out[k]);
        }
        float* dst = partial + (size_t(th) * splits + s) * 258;
        if (lane == 0) {
            dst[0] = (lall > 0.0f) ? mall : -INFINITY;
            dst[1] = lall;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) dst[2 + dbase + k] = out[k];
    }
}

// Final split-KV reduction + FWHT128 un-rotation of O_rot + sigmoid gate.
// Wave 8B: 256 threads map one thread per output dimension (coalesced split
// loads, 1/8 the loop depth); split max/softmax scale/inv are still computed
// sequentially in s=0..splits-1 order by thread 0 into shared, and each
// dimension accumulates splits in the identical ascending s order => bit-exact
// to the legacy 32-thread warp-per-head reduction. The FWHT128 + sigmoid gate
// + fused Q8 quantization epilogue still runs on warp 0 with the same lane
// mapping and arithmetic order.
__global__ void qsa_attention_merge_q4_kernel(
    const float* __restrict__ qg, const float* __restrict__ partial,
    float* __restrict__ gated, int splits, int T, uint2* __restrict__ bpack,
    float* __restrict__ bscale, int nb) {
    __shared__ alignas(16) float sO[256];
    __shared__ float s_aw[32];
    __shared__ float s_inv;
    const int block = blockIdx.x;  // t*16+h
    const int h = block % kHeads;
    const int t = block / kHeads;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const size_t th_base = size_t(block) * splits;
    if (tid == 0) {
        float mg = -INFINITY;
        for (int s = 0; s < splits; ++s) {
            const float ms = partial[(th_base + s) * 258 + 0];
            if (partial[(th_base + s) * 258 + 1] > 0.0f) mg = fmaxf(mg, ms);
        }
        float ltot = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float* ps = partial + (th_base + s) * 258;
            float aw = 0.0f;
            if (ps[1] > 0.0f) {
                aw = __expf(ps[0] - mg);
                ltot += ps[1] * aw;
            }
            s_aw[s] = aw;
        }
        s_inv = ltot > 0.0f ? 1.0f / ltot : 0.0f;
    }
    __syncthreads();
    if (tid < 256) {
        float acc = 0.0f;
        for (int s = 0; s < splits; ++s) {
            const float* ps = partial + (th_base + s) * 258;
            if (ps[1] <= 0.0f) continue;
            acc = fmaf(ps[2 + tid], s_aw[s], acc);
        }
        sO[tid] = acc * s_inv;
    }
    __syncthreads();
    if (tid >= 32) return;
    float v0[4], v1[4];
    qsa_load4(sO, lane, v0);
    qsa_load4(sO + 128, lane, v1);
    q4cuda::fwht128_warp(v0, lane);
    q4cuda::fwht128_warp(v1, lane);
    const float* gate_src = qg + size_t(t) * 8192 + h * 512 + 256;
    float* dst = gated + (size_t(t) * kHeads + h) * kD;
    __syncwarp();  // all lanes finished reading pre-gate sO
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int i0 = lane * 4 + k;
        const float gv0 = v0[k] * (1.0f / (1.0f + __expf(-gate_src[i0])));
        dst[i0] = gv0;
        sO[i0] = gv0;
        const int i1 = 128 + lane * 4 + k;
        const float gv1 = v1[k] * (1.0f / (1.0f + __expf(-gate_src[i1])));
        dst[i1] = gv1;
        sO[i1] = gv1;
    }
    // Phase 7C-5B: fuse the gated [T][4096] Q8_0 activation quantization into
    // the merge epilogue (bit-identical to quantize_pack_kernel<NT>).
    __syncwarp();
    {
        const int b = lane >> 2;
        const int t4q = lane & 3;
        const int B = h * 8 + b;
        const int dim0 = b * 32 + t4q * 4;
        const float4 x0 = *reinterpret_cast<const float4*>(sO + dim0);
        const float4 x1 = *reinterpret_cast<const float4*>(sO + dim0 + 16);
        float mx = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)),
                             fmaxf(fabsf(x1.z), fabsf(x1.w))));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        const float inv = mx > 0.0f ? 127.0f / mx : 0.0f;
        const float sc = mx / 127.0f;
        auto pack4 = [&](const float4& v) -> uint32_t {
            int q0 = __float2int_rn(v.x * inv);
            int q1 = __float2int_rn(v.y * inv);
            int q2 = __float2int_rn(v.z * inv);
            int q3 = __float2int_rn(v.w * inv);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            q2 = max(-127, min(127, q2));
            q3 = max(-127, min(127, q3));
            return uint32_t(uint8_t(int8_t(q0))) |
                   (uint32_t(uint8_t(int8_t(q1))) << 8) |
                   (uint32_t(uint8_t(int8_t(q2))) << 16) |
                   (uint32_t(uint8_t(int8_t(q3))) << 24);
        };
        const int nt = t >> 3;
        const int gt = t & 7;
        const int lane_dst = 4 * gt + t4q;
        bpack[(size_t(nt) * size_t(nb) + size_t(B)) * 32 + size_t(lane_dst)] =
            make_uint2(pack4(x0), pack4(x1));
        if (t4q == 0) bscale[size_t(B) * 16 + nt * 8 + gt] = sc;
    }
}


// P5K-2B: SM86 Tensor Core (mma.sync.m16n8k16) prefill attention for compact
// rotated caches (sparse kept-cell list AND dense causal pos0+T <= 2048).
// Every token t has 8 Q heads [8, 256] sharing the exact same 256-dim kept
// cell vectors -> all 8 Q heads fit in ONE N=8 MMA.
// Grid dim3(kKvHeads, T), 128 threads (4 warps), 11552 B smem (6 blocks/SM;
// K/V share one union with Q/epilogue -> 4 barriers/chunk).
//   * sQ / sQl [8][264] half: Q hi + residual lo (B operand, split precision)
//   * sKV[16][264] half: 16 cells cell-major, K then overwritten by V
//   * sS[4][16][8] fp32 warp score partials
//   * sc.sKsc -> sc.sVsc [16][8] fp32 per-cell per-32 scales (union)
//   * sPf[8][16] fp32 softmax weights, sAlpha/sInvL
// Score GEMM: quantized K integers (<=127) are exact in f16; the per-32 f16
// scale is applied in FP32 after a 32-dim group MMA, and Q is split (hi+lo)
// so the dot product matches the FP32 reference to ~1e-5 (no f16 rounding
// amplification in softmax). V (VB==4) is likewise exact f16 integers with
// the V scale folded into split hi+lo P operands; VB==2 stores rounded
// level*scale. Per 16-cell tile:
//   (0) issue K and V raw loads (4 cells/warp) together
//   (1) K dequant -> sK; (2) score GEMM (4 warps x 64 K dims = 2 groups)
//   (3) V dequant -> sV (aliased over K); (4) FP32 online softmax (half-warp
//   per head); (5) output GEMM O[8][256] = alpha*O + P[8][16] @ V[16][256]
//   (each warp 64 output dims, A = V^T via ldmatrix.x4.trans)
// Epilogue: normalize by 1/l, FWHT128 un-rotate + sigmoid gate.
// ===========================================================================
__device__ __forceinline__ uint32_t qsa_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t qsa_f2h2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

// Round a pair of f32 to (hi, lo) f16 pairs so that hi + lo reproduces the
// f32 inputs to ~2^-22 relative (hi = rn(a), lo = rn(a - hi), exact residual).
__device__ __forceinline__ void qsa_f2h2_split(float a, float b, uint32_t& hi, uint32_t& lo) {
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(hi) : "f"(a), "f"(b));
    const float ha = __half2float(__ushort_as_half(uint16_t(hi & 0xFFFFu)));
    const float hb = __half2float(__ushort_as_half(uint16_t(hi >> 16)));
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(lo) : "f"(a - ha), "f"(b - hb));
}

// Split 4 f32 values into two packed hi half2 and two packed lo half2.
__device__ __forceinline__ void qsa_f2h2_split4(float x0, float x1, float x2, float x3,
                                                uint32_t& bh0, uint32_t& bh1, uint32_t& bl0,
                                                uint32_t& bl1) {
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(bh0) : "f"(x0), "f"(x1));
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(bh1) : "f"(x2), "f"(x3));
    const float h0 = __half2float(__ushort_as_half(uint16_t(bh0 & 0xFFFFu)));
    const float h1 = __half2float(__ushort_as_half(uint16_t(bh0 >> 16)));
    const float h2 = __half2float(__ushort_as_half(uint16_t(bh1 & 0xFFFFu)));
    const float h3 = __half2float(__ushort_as_half(uint16_t(bh1 >> 16)));
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(bl0) : "f"(x0 - h0), "f"(x1 - h1));
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(bl1) : "f"(x2 - h2), "f"(x3 - h3));
}

__device__ __forceinline__ void qsa_ldm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                           uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void qsa_ldm_x4_trans(uint32_t& r0, uint32_t& r1, uint32_t& r2,
                                                 uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void qsa_ldm_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void qsa_mma_m16n8k16(float& c0, float& c1, float& c2, float& c3,
                                                 uint32_t a0, uint32_t a1, uint32_t a2,
                                                 uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

struct QsaMmaSmem {
    static constexpr int kStride = 264;  // 256 + 8 half pad (16B row align)
    // Single union: Q hi/lo (read once for hoisted fragments), then reused for
    // K, then V (K/V alias -> 4 barriers/chunk), then epilogue O.
    // 8448 + 2048 + 512 + 512 + 32 = 11,552 B -> allows 6 CTAs/SM.
    union {
        struct QParts {
            alignas(16) uint16_t sQ[8][kStride];   // Q hi f16 (mma B operand)
            alignas(16) uint16_t sQl[8][kStride];  // Q residual lo f16
        } q;
        alignas(16) uint16_t sK[16][kStride];      // K (cell-major)
        alignas(16) uint16_t sV[16][kStride];      // V (cell-major)
        alignas(16) float sO[8][260];              // epilogue: 8 heads x 256
    } u;
    alignas(16) float sS[4][16][8];         // per-warp score partials (f32)
    alignas(16) uint16_t sKsc[16][8];       // K per-cell per-32 scale (f16 raw)
    alignas(16) uint16_t sVsc[16][8];       // V per-cell per-32 scale (f16 raw)
    alignas(16) float sPf[8][16];           // softmax weights (f32)
    alignas(16) float sAlpha[8];
};

// Exact f16 packing of 8 K dims (lane*8..lane*8+7) from raw words.
// KB==4: r0 = uint32 8 nibbles; KB==5: r0 = 8 low nibbles, r1 = 8 high 1-bit
// (byte); KB==6: r0 = 8 low nibbles, r1 = 8 high 2-bit; KB==8: r0/r1 = int8s.
template <int KB>
__device__ __forceinline__ uint4 qsa_mma_pack_k(uint32_t r0, uint32_t r1) {
    if constexpr (KB == 4) {
        uint32_t p0, p1, h01, h23, h45, h67;
        qsa_nibbles8_to_bytes(r0, p0, p1);
        qsa_small4_to_h2(p0, 0x64086408u, h01, h23);
        qsa_small4_to_h2(p1, 0x64086408u, h45, h67);
        return make_uint4(h01, h23, h45, h67);
    } else if constexpr (KB == 6) {
        uint32_t p0, p1, h01, h23, h45, h67;
        qsa_nibbles8_to_bytes(r0, p0, p1);
        const uint32_t h = r1;
        const uint32_t h0 = ((h & 0x0003u) << 4) | ((h & 0x000Cu) << 10) |
                            ((h & 0x0030u) << 16) | ((h & 0x00C0u) << 22);
        const uint32_t h1 = ((h & 0x0300u) >> 4) | ((h & 0x0C00u) << 2) |
                            ((h & 0x3000u) << 8) | ((h & 0xC000u) << 14);
        p0 |= h0;
        p1 |= h1;
        qsa_small4_to_h2(p0, 0x64206420u, h01, h23);
        qsa_small4_to_h2(p1, 0x64206420u, h45, h67);
        return make_uint4(h01, h23, h45, h67);
    }
    float q[8];
    if constexpr (KB == 5) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t u = ((r0 >> (4 * k)) & 0xFu) | (((r1 >> k) & 1u) << 4);
            q[k] = float(int(u) - 16);
        }
    } else {  // KB == 8
        q[0] = float(static_cast<int8_t>(r0));
        q[1] = float(static_cast<int8_t>(r0 >> 8));
        q[2] = float(static_cast<int8_t>(r0 >> 16));
        q[3] = float(static_cast<int8_t>(r0 >> 24));
        q[4] = float(static_cast<int8_t>(r1));
        q[5] = float(static_cast<int8_t>(r1 >> 8));
        q[6] = float(static_cast<int8_t>(r1 >> 16));
        q[7] = float(static_cast<int8_t>(r1 >> 24));
    }
    return make_uint4(qsa_f2h2(q[0], q[1]), qsa_f2h2(q[2], q[3]),
                      qsa_f2h2(q[4], q[5]), qsa_f2h2(q[6], q[7]));
}

// Pack 8 V dims (lane*8..lane*8+7) from raw words. VB==4: exact f16 integers
// (scale folded into P); VB==3: 3-bit Lloyd-Max levels * sigma; VB==2: 2-bit
// Lloyd-Max levels * sigma. r0 for VB==3 = low 16 bits | (high byte << 16).
template <int VB>
__device__ __forceinline__ uint4 qsa_mma_pack_v(uint32_t r0, float vs) {
    if constexpr (VB == 4) {
        uint32_t p0, p1, h01, h23, h45, h67;
        qsa_nibbles8_to_bytes(r0, p0, p1);
        qsa_small4_to_h2(p0, 0x64086408u, h01, h23);
        qsa_small4_to_h2(p1, 0x64086408u, h45, h67);
        return make_uint4(h01, h23, h45, h67);
    }
    float q[8];
    if constexpr (VB == 3) {
        const uint32_t lo = r0 & 0xFFFFu;
        const uint32_t hi = (r0 >> 16) & 0xFFu;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int c = int(((lo >> (2 * k)) & 3u) | (((hi >> k) & 1u) << 2));
            q[k] = qsa_q3_level(c) * vs;
        }
    } else {  // VB == 2
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = qsa_q2_level(int((r0 >> (2 * k)) & 3u)) * vs;
    }
    return make_uint4(qsa_f2h2(q[0], q[1]), qsa_f2h2(q[2], q[3]),
                      qsa_f2h2(q[4], q[5]), qsa_f2h2(q[6], q[7]));
}

template <bool DENSE, int KB, int VB>
__global__ void __launch_bounds__(128, 6)
qsa_attn_prefill_mma_q4_kernel(const float* __restrict__ qn,
                               const int32_t* __restrict__ kept_cells,
                               const int32_t* __restrict__ kept_count,
                               const int32_t* __restrict__ pt,
                               const int8_t* __restrict__ k_pool,
                               const uint16_t* __restrict__ k_scale,
                               const int8_t* __restrict__ v_pool,
                               const uint16_t* __restrict__ v_scale,
                               const float* __restrict__ qg, float* __restrict__ gated,
                               int T, int pos0) {
    (void)pos0;
    constexpr size_t kKCell = KB == 4 ? 256 : (KB == 5 ? 320 : (KB == 6 ? 384 : 512));
    constexpr size_t kKHead = KB == 4 ? 128 : (KB == 5 ? 160 : (KB == 6 ? 192 : 256));
    constexpr size_t kVStride = VB == 4 ? 256 : (VB == 3 ? 192 : 128);
    constexpr size_t kVHead = VB == 4 ? 128 : (VB == 3 ? 96 : 64);
    const int kv = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ QsaMmaSmem sm;

    // ---- load Q [8 heads][256] -> half hi/lo sQ/sQl ----
    {
        const float* qbase = qn + (size_t(t) * kHeads + kv * 8) * kD;
        for (int i = tid; i < 512; i += 128) {
            const int h = i >> 6;   // 64 float4 per head
            const int c4 = i & 63;
            const float4 v = *reinterpret_cast<const float4*>(qbase + h * kD + c4 * 4);
            uint32_t* dh = reinterpret_cast<uint32_t*>(&sm.u.q.sQ[h][c4 * 4]);
            uint32_t* dl = reinterpret_cast<uint32_t*>(&sm.u.q.sQl[h][c4 * 4]);
            qsa_f2h2_split(v.x, v.y, dh[0], dl[0]);
            qsa_f2h2_split(v.z, v.w, dh[1], dl[1]);
        }
    }
    // Preload this warp's Q hi/lo MMA fragments once (constant across chunks).
    __syncthreads();
    uint32_t qh[4][2], ql[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = warp * 64 + i * 16;
        qsa_ldm_x2(qh[i][0], qh[i][1],
                   qsa_smem_u32(&sm.u.q.sQ[lane & 7][d0 + (((lane >> 3) & 1) << 3)]));
        qsa_ldm_x2(ql[i][0], ql[i][1],
                   qsa_smem_u32(&sm.u.q.sQl[lane & 7][d0 + (((lane >> 3) & 1) << 3)]));
    }
    __syncthreads();  // sQ/sQl (union) reads done before first sK write

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[i][k] = 0.0f;

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int h0 = 2 * tig;
    const int h1 = h0 + 1;
    const int sh = tid >> 4;   // softmax head 0..7
    const int sci = tid & 15;  // softmax cell 0..15
    // Bank-conflict-free swizzles (exact same values, only smem addresses):
    //   sS[w][cell][head ^ (((cell>>2)&3)<<1)]  (read: 16 cells x 2 heads/warp)
    //   sPf[head][cell ^ m(head)]               (read: 8 heads x 4 cells/lane)
    const int sS_st0 = g * 8 + (h0 ^ (((g >> 2) & 3) << 1));
    const int sS_st1 = (g + 8) * 8 + (h0 ^ ((((g + 8) >> 2) & 3) << 1));
    const int sS_rd = sci * 8 + (sh ^ (((sci >> 2) & 3) << 1));
    const int pf_m = ((sh >> 1) & 1) | (((sh >> 2) & 1) << 3);
    const int pf_wr = sh * 16 + (sci ^ pf_m);
    const int pf_mr = ((g >> 1) & 1) | (((g >> 2) & 1) << 3);
    const int pf_rd = (g << 4) | ((2 * tig) ^ pf_mr);
    float m_run = -INFINITY, l_run = 0.0f;

    const int count = DENSE ? (pos0 + t + 1) : kept_count[t];
    const int32_t* kc_row = kept_cells + size_t(t) * 2052;

    for (int base = 0; base < count; base += 16) {
        const int ncell = (count - base < 16) ? (count - base) : 16;
        // Warp w owns cells warp*4 .. warp*4+3. kept_cells emits aligned
        // 4-cell groups (pool*4 + (i&3), dense indices, or the trailing tail
        // cells) whose ids are consecutive and always share one 128-cell page,
        // so one index load + one page-table lookup per warp replaces 4 + 4
        // dependent global loads and yields the 4 physical cells as phys0+j.
        const int ci0 = warp * 4;
        const bool full = (ci0 + 4 <= ncell);
        int phys0 = 0;
        if (full) {
            int cid0;
            if constexpr (DENSE) {
                cid0 = base + ci0;
            } else {
                cid0 = kc_row[base + ci0];
            }
            phys0 = (pt[cid0 >> 7] << 7) + (cid0 & 127);
        }
        // ---- (0) issue K and V raw loads for this warp's 4 cells ----
        uint32_t kr0[4], kr1[4], vr[4];
        uint16_t ksc[4], vsc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ci = ci0 + j;
            const bool valid = full || (ci < ncell);
            int phys;
            if (full) {
                phys = phys0 + j;
            } else {
                const int ci_s = valid ? ci : 0;
                int cid;
                if constexpr (DENSE) {
                    cid = base + ci_s;
                } else {
                    cid = kc_row[base + ci_s];
                }
                phys = (pt[cid >> 7] << 7) + (cid & 127);
            }
            const size_t ph = size_t(phys);
            const uint8_t* kp = reinterpret_cast<const uint8_t*>(k_pool) +
                                ph * kKCell + size_t(kv) * kKHead;
            const uint8_t* vp = reinterpret_cast<const uint8_t*>(v_pool) +
                                ph * kVStride + size_t(kv) * kVHead;
            const size_t sbase = ph * 16 + size_t(kv) * 8 + size_t(lane >> 2);
            ksc[j] = valid ? k_scale[sbase] : uint16_t(0);
            vsc[j] = valid ? v_scale[sbase] : uint16_t(0);
            if constexpr (KB == 4) {
                kr0[j] = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
                kr1[j] = 0u;
            } else if constexpr (KB == 5) {
                kr0[j] = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
                kr1[j] = uint32_t(kp[128 + lane]);
            } else if constexpr (KB == 6) {
                kr0[j] = *reinterpret_cast<const uint32_t*>(kp + lane * 4);
                kr1[j] = uint32_t(*reinterpret_cast<const uint16_t*>(kp + 128 + lane * 2));
            } else {  // KB == 8
                const uint2 kw = *reinterpret_cast<const uint2*>(kp + lane * 8);
                kr0[j] = kw.x;
                kr1[j] = kw.y;
            }
            if constexpr (VB == 4) {
                vr[j] = *reinterpret_cast<const uint32_t*>(vp + lane * 4);
            } else if constexpr (VB == 3) {
                vr[j] = uint32_t(*reinterpret_cast<const uint16_t*>(vp + lane * 2)) |
                        (uint32_t(vp[64 + lane]) << 16);
            } else {  // VB == 2
                vr[j] = uint32_t(*reinterpret_cast<const uint16_t*>(vp + lane * 2));
            }
        }
        // ---- (1) K dequant -> sK (warp's 4 cells) ----
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ci = warp * 4 + j;
            const uint4 out = qsa_mma_pack_k<KB>(kr0[j], kr1[j]);
            if ((lane & 3) == 0) sm.sKsc[ci][lane >> 2] = ksc[j];
            *reinterpret_cast<uint4*>(&sm.u.sK[ci][lane * 8]) = out;
        }
        __syncthreads();
        // ---- (2) score GEMM: 4 warps x 64 K dims each (2 groups of 32) ----
        {
            float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = warp * 64 + i * 16;
                uint32_t a0, a1, a2, a3;
                qsa_ldm_x4(a0, a1, a2, a3,
                           qsa_smem_u32(&sm.u.sK[lane & 15][d0 + ((lane >> 4) << 3)]));
                const int gi = i >> 1;
                qsa_mma_m16n8k16(c[gi][0], c[gi][1], c[gi][2], c[gi][3], a0, a1, a2, a3,
                                 qh[i][0], qh[i][1]);
                qsa_mma_m16n8k16(c[gi][0], c[gi][1], c[gi][2], c[gi][3], a0, a1, a2, a3,
                                 ql[i][0], ql[i][1]);
            }
            const int gA = 2 * warp, gB = gA + 1;
            const float ksA0 = h2f(sm.sKsc[g][gA]);
            const float ksA1 = h2f(sm.sKsc[g + 8][gA]);
            const float ksB0 = h2f(sm.sKsc[g][gB]);
            const float ksB1 = h2f(sm.sKsc[g + 8][gB]);
            const float sc0 = c[0][0] * ksA0 + c[1][0] * ksB0;
            const float sc1 = c[0][1] * ksA0 + c[1][1] * ksB0;
            const float sc2 = c[0][2] * ksA1 + c[1][2] * ksB1;
            const float sc3 = c[0][3] * ksA1 + c[1][3] * ksB1;
            float* sSw = reinterpret_cast<float*>(&sm.sS[warp][0][0]);
            *reinterpret_cast<float2*>(sSw + sS_st0) = make_float2(sc0, sc1);
            *reinterpret_cast<float2*>(sSw + sS_st1) = make_float2(sc2, sc3);
        }
        __syncthreads();
        // ---- (3) V dequant -> sV + V scale ----
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ci = warp * 4 + j;
            const uint4 out = qsa_mma_pack_v<VB>(vr[j], h2f(vsc[j]));
            if constexpr (VB == 4) {
                if ((lane & 3) == 0) sm.sVsc[ci][lane >> 2] = vsc[j];
            }
            *reinterpret_cast<uint4*>(&sm.u.sV[ci][lane * 8]) = out;
        }
        // ---- (4) FP32 online softmax over 16 cells x 8 heads ----
        {
            const float* sSb = reinterpret_cast<const float*>(&sm.sS[0][0][0]);
            float sc = sSb[sS_rd] + sSb[128 + sS_rd] + sSb[256 + sS_rd] + sSb[384 + sS_rd];
            sc *= kAttnScale;
            const bool valid = (sci < ncell);
            if (!valid) sc = -INFINITY;
            float tmax = sc;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1)
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            const float mnew = fmaxf(m_run, tmax);
            const float alpha = (m_run == -INFINITY) ? 0.0f : qsa_expf_ftz(m_run - mnew);
            float p = 0.0f;
            if (valid) p = qsa_expf_ftz(sc - mnew);
            float tsum = p;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1)
                tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
            m_run = mnew;
            l_run = fmaf(l_run, alpha, tsum);
            reinterpret_cast<float*>(&sm.sPf[0][0])[pf_wr] = p;
            if (sci == 0) sm.sAlpha[sh] = alpha;
        }
        __syncthreads();
        // ---- (5) output GEMM O[8][256] = alpha*O + P[8][16] @ V[16][256] ----
        {
            const float a0v = sm.sAlpha[h0];
            const float a1v = sm.sAlpha[h1];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][0] *= a0v;
                acc[i][1] *= a1v;
                acc[i][2] *= a0v;
                acc[i][3] *= a1v;
            }
            uint32_t bh[2][2], bl[2][2];
            const int c0 = 2 * tig, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int gg = 2 * warp + gi;
                const float* pfb = reinterpret_cast<const float*>(&sm.sPf[0][0]);
                float x0 = pfb[pf_rd], x1 = pfb[pf_rd ^ 1];
                float x2 = pfb[pf_rd ^ 8], x3 = pfb[pf_rd ^ 9];
                if constexpr (VB == 4) {
                    x0 *= h2f(sm.sVsc[c0][gg]);
                    x1 *= h2f(sm.sVsc[c1][gg]);
                    x2 *= h2f(sm.sVsc[c2][gg]);
                    x3 *= h2f(sm.sVsc[c3][gg]);
                }
                qsa_f2h2_split4(x0, x1, x2, x3, bh[gi][0], bh[gi][1], bl[gi][0], bl[gi][1]);
            }
            const int cell = (lane & 7) | ((lane & 16) >> 1);
            const int coloff = ((lane >> 3) & 1) << 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a0, a1, a2, a3;
                qsa_ldm_x4_trans(
                    a0, a1, a2, a3,
                    qsa_smem_u32(&sm.u.sV[cell][warp * 64 + i * 16 + coloff]));
                const int gi = i >> 1;
                qsa_mma_m16n8k16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3,
                                 bh[gi][0], bh[gi][1]);
                qsa_mma_m16n8k16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3,
                                 bl[gi][0], bl[gi][1]);
            }
        }
        __syncthreads();  // sV reads done before next chunk overwrites union with sK
    }
    // Final 1/l published into the now-dead sS buffer by the softmax threads.
    if (sci == 0) sm.sS[0][0][sh] = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __syncthreads();
    // ---- epilogue: normalize, FWHT128 un-rotate, sigmoid gate ----
    {
        const float inv0 = sm.sS[0][0][h0];
        const float inv1 = sm.sS[0][0][h1];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d0 = warp * 64 + i * 16 + g;
            sm.u.sO[h0][d0] = acc[i][0] * inv0;
            sm.u.sO[h1][d0] = acc[i][1] * inv1;
            sm.u.sO[h0][d0 + 8] = acc[i][2] * inv0;
            sm.u.sO[h1][d0 + 8] = acc[i][3] * inv1;
        }
    }
    __syncthreads();
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        const int h = warp * 2 + hh;
        const float4 a = *reinterpret_cast<const float4*>(&sm.u.sO[h][lane * 4]);
        const float4 b = *reinterpret_cast<const float4*>(&sm.u.sO[h][128 + lane * 4]);
        float v0[4] = {a.x, a.y, a.z, a.w};
        float v1[4] = {b.x, b.y, b.z, b.w};
        q4cuda::fwht128_warp(v0, lane);
        q4cuda::fwht128_warp(v1, lane);
        const float* gate_src = qg + size_t(t) * 8192 + size_t(kv * 8 + h) * 512 + 256;
        float* dst = gated + (size_t(t) * kHeads + kv * 8 + h) * kD;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i0 = lane * 4 + k;
            const int i1 = 128 + i0;
            dst[i0] = v0[k] * (1.0f / (1.0f + __expf(-gate_src[i0])));
            dst[i1] = v1[k] * (1.0f / (1.0f + __expf(-gate_src[i1])));
        }
    }
}

// W5A: Tensor Core hi/lo MMA decode tree split-K attention (replaces the
// scalar FP32 qsa_attention_split_tree_q4_group_kernel). Mirrors the proven
// prefill MMA kernel above: 8 Q heads share one N=8 MMA against 16-cell chunks
// (score GEMM A=K cells x K-dim, B=Q hi/lo; online softmax over cells; output
// GEMM A=V^T dims x cells, B=P split hi/lo scaled by per-cell V scales), with
// the pool/tree ancestor cell source and split-K partial output [m,l,O].
template <int KB, int VB>
__global__ void __launch_bounds__(128, 5)
qsa_attention_split_tree_mma_q4_kernel(
    const float* __restrict__ qn, const int32_t* __restrict__ kept_cells,
    const int32_t* __restrict__ kept_count, const int32_t* __restrict__ pt,
    const int8_t* __restrict__ k_pool, const uint16_t* __restrict__ k_scale,
    const int8_t* __restrict__ v_pool, const uint16_t* __restrict__ v_scale,
    const int8_t* __restrict__ k_tree, const uint16_t* __restrict__ k_tree_sc,
    const int8_t* __restrict__ v_tree, const uint16_t* __restrict__ v_tree_sc,
    float* __restrict__ partial, int splits, int T, int slot,
    const TreeMeta* __restrict__ meta) {
    constexpr size_t kKCell = KB == 4 ? 256 : (KB == 5 ? 320 : (KB == 6 ? 384 : 512));
    constexpr size_t kKHead = KB == 4 ? 128 : (KB == 5 ? 160 : (KB == 6 ? 192 : 256));
    constexpr size_t kVStride = VB == 4 ? 256 : (VB == 2 ? 128 : (VB == 3 ? 192 : 512));
    constexpr size_t kVHead = VB == 4 ? 128 : (VB == 2 ? 64 : (VB == 3 ? 96 : 256));
    const int block = blockIdx.x;
    const int kv = block % kKvHeads;
    const int t = (block / kKvHeads) % T;
    const int s = block / (kKvHeads * T);
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ QsaMmaSmem sm;

    // ---- load Q [8 heads][256] -> half hi/lo sQ/sQl ----
    {
        const float* qbase = qn + (size_t(t) * kHeads + kv * 8) * kD;
        for (int i = tid; i < 512; i += 128) {
            const int h = i >> 6;
            const int c4 = i & 63;
            const float4 v = *reinterpret_cast<const float4*>(qbase + h * kD + c4 * 4);
            uint32_t* dh = reinterpret_cast<uint32_t*>(&sm.u.q.sQ[h][c4 * 4]);
            uint32_t* dl = reinterpret_cast<uint32_t*>(&sm.u.q.sQl[h][c4 * 4]);
            qsa_f2h2_split(v.x, v.y, dh[0], dl[0]);
            qsa_f2h2_split(v.z, v.w, dh[1], dl[1]);
        }
    }
    __syncthreads();
    uint32_t qh[4][2], ql[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d0 = warp * 64 + i * 16;
        qsa_ldm_x2(qh[i][0], qh[i][1],
                   qsa_smem_u32(&sm.u.q.sQ[lane & 7][d0 + (((lane >> 3) & 1) << 3)]));
        qsa_ldm_x2(ql[i][0], ql[i][1],
                   qsa_smem_u32(&sm.u.q.sQl[lane & 7][d0 + (((lane >> 3) & 1) << 3)]));
    }
    __syncthreads();

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[i][k] = 0.0f;

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int h0 = 2 * tig;
    const int h1 = h0 + 1;
    const int sh = tid >> 4;
    const int sci = tid & 15;
    const int sS_st0 = g * 8 + (h0 ^ (((g >> 2) & 3) << 1));
    const int sS_st1 = (g + 8) * 8 + (h0 ^ ((((g + 8) >> 2) & 3) << 1));
    const int sS_rd = sci * 8 + (sh ^ (((sci >> 2) & 3) << 1));
    const int pf_m = ((sh >> 1) & 1) | (((sh >> 2) & 1) << 3);
    const int pf_wr = sh * 16 + (sci ^ pf_m);
    const int pf_mr = ((g >> 1) & 1) | (((g >> 2) & 1) << 3);
    const int pf_rd = (g << 4) | ((2 * tig) ^ pf_mr);
    float m_run = -INFINITY, l_run = 0.0f;

    const int count = kept_count[t];
    const int begin = (count * s) / splits;
    const int end = (count * (s + 1)) / splits;
    const int32_t* kc_row = kept_cells + size_t(t) * 2052;
    const int start = meta->start;

    for (int base = begin; base < end; base += 16) {
        const int ncell = (end - base < 16) ? (end - base) : 16;
        const int ci0 = warp * 4;
        const bool full = (ci0 + 4 <= ncell);
        // ---- (0) load raw K/V for this warp's 4 cells ----
        uint32_t kr0[4], kr1[4], vr[4];
        uint16_t ksc[4], vsc[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ci = ci0 + j;
            const bool valid = full || (ci < ncell);
            const int ci_s = valid ? ci : 0;
            const int cidx = kc_row[base + ci_s];
            const uint8_t* kp;
            const uint8_t* vp;
            uint16_t ksu, vsu;
            if (cidx < start) {
                const int page = pt[cidx >> 7];
                const int off = cidx & 127;
                const size_t cell = size_t(page) * kPage + size_t(off);
                kp = reinterpret_cast<const uint8_t*>(k_pool) + cell * kKCell +
                     size_t(kv) * kKHead;
                vp = reinterpret_cast<const uint8_t*>(v_pool) + cell * kVStride +
                     size_t(kv) * kVHead;
                ksu = qsa_ld_nc_l2_16(&k_scale[cell * 16 + kv * 8 + (lane >> 2)]);
                vsu = qsa_ld_nc_l2_16(&v_scale[cell * 16 + kv * 8 + (lane >> 2)]);
            } else {
                const int u = tree_ancestor_at_depth(meta, t, cidx - start);
                const size_t tnode = size_t(slot) * 16 + size_t(u);
                kp = reinterpret_cast<const uint8_t*>(k_tree) + tnode * kKCell +
                     size_t(kv) * kKHead;
                vp = reinterpret_cast<const uint8_t*>(v_tree) + tnode * kVStride +
                     size_t(kv) * kVHead;
                ksu = qsa_ld_nc_l2_16(&k_tree_sc[tnode * 16 + kv * 8 + (lane >> 2)]);
                vsu = qsa_ld_nc_l2_16(&v_tree_sc[tnode * 16 + kv * 8 + (lane >> 2)]);
            }
            if (!valid) { ksu = 0; vsu = 0; }
            ksc[j] = ksu;
            vsc[j] = vsu;
            if constexpr (KB == 4) {
                kr0[j] = valid ? qsa_ld_nc_l2_32(kp + lane * 4) : 0u;
                kr1[j] = 0u;
            } else if constexpr (KB == 5) {
                kr0[j] = valid ? qsa_ld_nc_l2_32(kp + lane * 4) : 0u;
                kr1[j] = valid ? qsa_ld_nc_l2_8(kp + 128 + lane) : 0u;
            } else if constexpr (KB == 6) {
                kr0[j] = valid ? qsa_ld_nc_l2_32(kp + lane * 4) : 0u;
                kr1[j] = valid ? uint32_t(qsa_ld_nc_l2_16(kp + 128 + lane * 2)) : 0u;
            } else {
                uint2 kw = make_uint2(0u, 0u);
                if (valid) {
                    asm volatile("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];"
                                 : "=r"(kw.x), "=r"(kw.y)
                                 : "l"(kp + lane * 8));
                }
                kr0[j] = kw.x;
                kr1[j] = kw.y;
            }
            if constexpr (VB == 4) {
                vr[j] = valid ? qsa_ld_nc_l2_32(vp + lane * 4) : 0u;
            } else if constexpr (VB == 3) {
                vr[j] = valid ? (uint32_t(qsa_ld_nc_l2_16(vp + lane * 2)) |
                                 (qsa_ld_nc_l2_8(vp + 64 + lane) << 16)) : 0u;
            } else {
                vr[j] = valid ? uint32_t(qsa_ld_nc_l2_16(vp + lane * 2)) : 0u;
            }
        }
        // ---- (1) K dequant -> sK ----
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ci = ci0 + j;
            const uint4 out = qsa_mma_pack_k<KB>(kr0[j], kr1[j]);
            if ((lane & 3) == 0) sm.sKsc[ci][lane >> 2] = ksc[j];
            *reinterpret_cast<uint4*>(&sm.u.sK[ci][lane * 8]) = out;
        }
        __syncthreads();
        // ---- (2) score GEMM: 4 warps x 64 K dims each ----
        {
            float c[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d0 = warp * 64 + i * 16;
                uint32_t a0, a1, a2, a3;
                qsa_ldm_x4(a0, a1, a2, a3,
                           qsa_smem_u32(&sm.u.sK[lane & 15][d0 + ((lane >> 4) << 3)]));
                const int gi = i >> 1;
                qsa_mma_m16n8k16(c[gi][0], c[gi][1], c[gi][2], c[gi][3], a0, a1, a2, a3,
                                 qh[i][0], qh[i][1]);
                qsa_mma_m16n8k16(c[gi][0], c[gi][1], c[gi][2], c[gi][3], a0, a1, a2, a3,
                                 ql[i][0], ql[i][1]);
            }
            const int gA = 2 * warp, gB = gA + 1;
            const float ksA0 = h2f(sm.sKsc[g][gA]);
            const float ksA1 = h2f(sm.sKsc[g + 8][gA]);
            const float ksB0 = h2f(sm.sKsc[g][gB]);
            const float ksB1 = h2f(sm.sKsc[g + 8][gB]);
            const float sc0 = c[0][0] * ksA0 + c[1][0] * ksB0;
            const float sc1 = c[0][1] * ksA0 + c[1][1] * ksB0;
            const float sc2 = c[0][2] * ksA1 + c[1][2] * ksB1;
            const float sc3 = c[0][3] * ksA1 + c[1][3] * ksB1;
            float* sSw = reinterpret_cast<float*>(&sm.sS[warp][0][0]);
            *reinterpret_cast<float2*>(sSw + sS_st0) = make_float2(sc0, sc1);
            *reinterpret_cast<float2*>(sSw + sS_st1) = make_float2(sc2, sc3);
        }
        __syncthreads();
        // ---- (3) V dequant -> sV ----
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int ci = ci0 + j;
            const uint4 out = qsa_mma_pack_v<VB>(vr[j], h2f(vsc[j]));
            if constexpr (VB == 4) {
                if ((lane & 3) == 0) sm.sVsc[ci][lane >> 2] = vsc[j];
            }
            *reinterpret_cast<uint4*>(&sm.u.sV[ci][lane * 8]) = out;
        }
        // ---- (4) FP32 online softmax over 16 cells x 8 heads ----
        {
            const float* sSb = reinterpret_cast<const float*>(&sm.sS[0][0][0]);
            float sc = sSb[sS_rd] + sSb[128 + sS_rd] + sSb[256 + sS_rd] +
                       sSb[384 + sS_rd];
            sc *= kAttnScale;
            const bool valid = (sci < ncell);
            if (!valid) sc = -INFINITY;
            float tmax = sc;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1)
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, off));
            const float mnew = fmaxf(m_run, tmax);
            const float alpha = (m_run == -INFINITY) ? 0.0f : qsa_expf_ftz(m_run - mnew);
            float p = 0.0f;
            if (valid) p = qsa_expf_ftz(sc - mnew);
            float tsum = p;
#pragma unroll
            for (int off = 1; off < 16; off <<= 1)
                tsum += __shfl_xor_sync(0xffffffffu, tsum, off);
            m_run = mnew;
            l_run = fmaf(l_run, alpha, tsum);
            reinterpret_cast<float*>(&sm.sPf[0][0])[pf_wr] = p;
            if (sci == 0) sm.sAlpha[sh] = alpha;
        }
        __syncthreads();
        // ---- (5) output GEMM O = alpha*O + P @ V ----
        {
            const float a0v = sm.sAlpha[h0];
            const float a1v = sm.sAlpha[h1];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[i][0] *= a0v;
                acc[i][1] *= a1v;
                acc[i][2] *= a0v;
                acc[i][3] *= a1v;
            }
            uint32_t bh[2][2], bl[2][2];
            const int c0 = 2 * tig, c1 = c0 + 1, c2 = c0 + 8, c3 = c2 + 1;
#pragma unroll
            for (int gi = 0; gi < 2; ++gi) {
                const int gg = 2 * warp + gi;
                const float* pfb = reinterpret_cast<const float*>(&sm.sPf[0][0]);
                float x0 = pfb[pf_rd], x1 = pfb[pf_rd ^ 1];
                float x2 = pfb[pf_rd ^ 8], x3 = pfb[pf_rd ^ 9];
                if constexpr (VB == 4) {
                    x0 *= h2f(sm.sVsc[c0][gg]);
                    x1 *= h2f(sm.sVsc[c1][gg]);
                    x2 *= h2f(sm.sVsc[c2][gg]);
                    x3 *= h2f(sm.sVsc[c3][gg]);
                }
                qsa_f2h2_split4(x0, x1, x2, x3, bh[gi][0], bh[gi][1], bl[gi][0],
                                bl[gi][1]);
            }
            const int cell = (lane & 7) | ((lane & 16) >> 1);
            const int coloff = ((lane >> 3) & 1) << 3;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t a0, a1, a2, a3;
                qsa_ldm_x4_trans(
                    a0, a1, a2, a3,
                    qsa_smem_u32(&sm.u.sV[cell][warp * 64 + i * 16 + coloff]));
                const int gi = i >> 1;
                qsa_mma_m16n8k16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3,
                                 bh[gi][0], bh[gi][1]);
                qsa_mma_m16n8k16(acc[i][0], acc[i][1], acc[i][2], acc[i][3], a0, a1, a2, a3,
                                 bl[gi][0], bl[gi][1]);
            }
        }
        __syncthreads();
    }
    // Split partial [m, l, 256 unnormalized rotated O dims] per head.
    if (sci == 0) {
        float* dst =
            partial + ((size_t(t) * kHeads + kv * 8 + sh) * splits + s) * 258;
        dst[0] = (l_run > 0.0f) ? m_run : -INFINITY;
        dst[1] = l_run;
    }
    {
        const size_t th0 = size_t(t) * kHeads + kv * 8 + h0;
        float* d0p = partial + (th0 * splits + s) * 258;
        float* d1p = partial + ((th0 + 1) * splits + s) * 258;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = warp * 64 + i * 16 + g;
            d0p[2 + d] = acc[i][0];
            d1p[2 + d] = acc[i][1];
            d0p[2 + d + 8] = acc[i][2];
            d1p[2 + d + 8] = acc[i][3];
        }
    }
}

// Winning-path cache commit for compact rotated tree scratch.
template <int KB, int VB, int IB>
__global__ void qsa_tree_commit_q4_kernel(QsaCommitDesc d) {
    const int l = blockIdx.x;
    if (l >= d.nlayers) return;
    const int start = d.start;
    const int tid = threadIdx.x;
    int8_t* kp = d.k_pool[l];
    uint16_t* ksc = d.k_scale[l];
    int8_t* vp = d.v_pool[l];
    uint16_t* vsc = d.v_scale[l];
    int8_t* ip = d.idx_pool[l];
    uint16_t* isc = d.idx_scale[l];
    int8_t* ir = d.idx_ring[l];
    uint16_t* irs = d.idx_ring_sc[l];
    const int32_t* pt = d.page_table[l];
    constexpr int kKCell = KB == 4 ? 256 : (KB == 5 ? 320 : (KB == 6 ? 384 : 512));
    constexpr int kVStride = VB == 4 ? 256 : (VB == 2 ? 128 : (VB == 3 ? 192 : 512));
    constexpr int kIData = IB == 4 ? 64 : 32;   // compact pooled/raw key bytes
    constexpr int kIdxRaw = kIData;
    constexpr int kKW = kKCell / 4;
    constexpr int kVW = kVStride / 4;
    constexpr int kIW = kIdxRaw / 4;
    for (int i = 0; i < d.path.produced; ++i) {
        const int node = d.path.node[i];
        const int pos = start + i;
        const int page = pt[pos >> 7];
        const int off = pos & 127;
        const size_t cell = size_t(page) * kPage + size_t(off);
        const size_t tnode = size_t(l) * 16 + size_t(node);
        if (tid < kKW) {
            const uint32_t kv = *reinterpret_cast<const uint32_t*>(
                d.k_tree + tnode * kKCell + size_t(tid) * 4);
            *reinterpret_cast<uint32_t*>(kp + cell * kKCell + size_t(tid) * 4) = kv;
        }
        if (tid < kVW) {
            const uint32_t vv = *reinterpret_cast<const uint32_t*>(
                d.v_tree + tnode * kVStride + size_t(tid) * 4);
            *reinterpret_cast<uint32_t*>(vp + cell * kVStride + size_t(tid) * 4) = vv;
        }
        if (tid < 8) {
            const uint32_t ks = *reinterpret_cast<const uint32_t*>(
                d.k_tree_sc + tnode * 16 + size_t(tid) * 2);
            *reinterpret_cast<uint32_t*>(ksc + cell * 16 + size_t(tid) * 2) = ks;
            const uint32_t vs = *reinterpret_cast<const uint32_t*>(
                d.v_tree_sc + tnode * 16 + size_t(tid) * 2);
            *reinterpret_cast<uint32_t*>(vsc + cell * 16 + size_t(tid) * 2) = vs;
        }
        const size_t roff = size_t(pos) & size_t(kQsaRawRing - 1);
        if (tid < kIW) {
            const uint32_t raw = *reinterpret_cast<const uint32_t*>(
                d.idx_tree + tnode * kIdxRaw + size_t(tid) * 4);
            *reinterpret_cast<uint32_t*>(ir + roff * kIdxRaw + size_t(tid) * 4) = raw;
        }
        if (tid < 2) {
            const uint32_t is = *reinterpret_cast<const uint32_t*>(
                d.idx_tree_sc + tnode * 4 + size_t(tid) * 2);
            *reinterpret_cast<uint32_t*>(irs + roff * 4 + size_t(tid) * 2) = is;
        }
        if (((pos + 1) & 3) == 0 && pos >= 3) {
            const size_t j = size_t(pos >> 2);
            if (tid < kIW) {
                const uint32_t pk = *reinterpret_cast<const uint32_t*>(
                    d.pool_tree + tnode * kIdxRaw + size_t(tid) * 4);
                *reinterpret_cast<uint32_t*>(ip + j * kIdxRaw + size_t(tid) * 4) = pk;
            }
            if (tid < 2) {
                const uint32_t ps = *reinterpret_cast<const uint32_t*>(
                    d.pool_tree_sc + tnode * 4 + size_t(tid) * 2);
                *reinterpret_cast<uint32_t*>(isc + j * 4 + size_t(tid) * 2) = ps;
            }
        }
    }
}

// -------------------- P5I-1 template dispatchers --------------------
template <int KB, int VB, int IB, bool PREFILL, bool MROPE = false>
static void qsa_launch_kv_index_q4(const float* kproj, const float* vproj,
                                   const float* idx_qk, const float* k_norm_g,
                                   const float* iq_norm_g, int8_t* k_pool,
                                   uint16_t* k_scale, int8_t* v_pool,
                                   uint16_t* v_scale, int8_t* idx_raw,
                                   uint16_t* idx_raw_sc, const int32_t* pt, float* qidx,
                                   float theta_step, const int32_t* pos_dev, int T,
                                   cudaStream_t stream, const int32_t* p3,
                                   const int32_t* rope_off) {
    qsa_kv_index_q4_kernel<KB, VB, IB, PREFILL, MROPE><<<T * 9, 32, 0, stream>>>(
        kproj, vproj, idx_qk, k_norm_g, iq_norm_g, k_pool, k_scale, v_pool, v_scale,
        idx_raw, idx_raw_sc, pt, qidx, theta_step, pos_dev, T, MROPE ? p3 : nullptr,
        rope_off);
}

template <int KB, int VB, int IB>
static void qsa_launch_kv_tree_index_q4(const float* kproj, const float* vproj,
                                        const float* idx_qk, const float* k_norm_g,
                                        const float* iq_norm_g, int8_t* k_tree,
                                        uint16_t* k_tree_sc, int8_t* v_tree,
                                        uint16_t* v_tree_sc, int8_t* idx_tree,
                                        uint16_t* idx_tree_sc, float* qidx,
                                        float theta_step, const TreeMeta* meta, int slot,
                                        int T, cudaStream_t stream,
                                        const int32_t* rope_off) {
    qsa_kv_tree_index_q4_kernel<KB, VB, IB><<<T * 9, 32, 0, stream>>>(
        kproj, vproj, idx_qk, k_norm_g, iq_norm_g, k_tree, k_tree_sc, v_tree, v_tree_sc,
        idx_tree, idx_tree_sc, qidx, theta_step, meta, slot, T, rope_off);
}

template <int KB, int VB>
static void qsa_launch_attn_split_q4(const float* qn, const int32_t* kept_cells,
                                     const int32_t* kept_count, const int32_t* pt,
                                     const int8_t* k_pool, const uint16_t* k_scale,
                                     const int8_t* v_pool, const uint16_t* v_scale,
                                     float* partial, int splits, int T,
                                     cudaStream_t stream) {
    qsa_attention_split_q4_kernel<KB, VB><<<T * kHeads * splits, 128, 0, stream>>>(
        qn, kept_cells, kept_count, pt, k_pool, k_scale, v_pool, v_scale, partial, splits, T);
}

template <int KB, int VB>
static void qsa_launch_attn_split_tree_q4(const float* qn, const int32_t* kept_cells,
                                          const int32_t* kept_count, const int32_t* pt,
                                          const int8_t* k_pool, const uint16_t* k_scale,
                                          const int8_t* v_pool, const uint16_t* v_scale,
                                          const int8_t* k_tree, const uint16_t* k_tree_sc,
                                          const int8_t* v_tree, const uint16_t* v_tree_sc,
                                          float* partial, int splits, int T, int slot,
                                          const TreeMeta* meta, cudaStream_t stream) {
    // Wave 6A: the hi/lo MMA decode-tree kernel is numerically accurate
    // (maxabs ~1e-5, rms ~1e-6 vs the scalar path), cuts verify by
    // 0.5-1.1 ms/round and is now the default under the Wave 6A
    // PPL + det_2x=True gate (measured 32K/64K/128K decode +1%/+6.7%/+95%
    // with unchanged PPL and det_2x=True; new greedy SHAs locked).
    // Q4_QSA_DEC_MMA=0 restores the scalar split-K path for A/B / fallback.
    static const bool use_mma = []() {
        const char* e = std::getenv("Q4_QSA_DEC_MMA");
        return !(e && e[0] == '0');
    }();
    if (use_mma) {
        qsa_attention_split_tree_mma_q4_kernel<KB, VB>
            <<<T * kKvHeads * splits, 128, 0, stream>>>(
                qn, kept_cells, kept_count, pt, k_pool, k_scale, v_pool, v_scale, k_tree,
                k_tree_sc, v_tree, v_tree_sc, partial, splits, T, slot, meta);
    } else {
        qsa_attention_split_tree_q4_group_kernel<KB, VB>
            <<<T * (kHeads / 4) * splits, 128, 0, stream>>>(
                qn, kept_cells, kept_count, pt, k_pool, k_scale, v_pool, v_scale, k_tree,
                k_tree_sc, v_tree, v_tree_sc, partial, splits, T, slot, meta);
    }
}

template <int KB, int VB, int IB>
static void qsa_launch_commit_q4(const QsaCommitDesc& desc, cudaStream_t stream) {
    qsa_tree_commit_q4_kernel<KB, VB, IB><<<desc.nlayers, 128, 0, stream>>>(desc);
}

template <bool DENSE, int KB, int VB>
static void qsa_launch_prefill_mma_q4(const float* qn, const int32_t* kept_cells,
                                      const int32_t* kept_count, const int32_t* pt,
                                      const int8_t* k_pool, const uint16_t* k_scale,
                                      const int8_t* v_pool, const uint16_t* v_scale,
                                      const float* qg, float* gated, int T, int pos0,
                                      cudaStream_t stream) {
    qsa_attn_prefill_mma_q4_kernel<DENSE, KB, VB>
        <<<dim3(kKvHeads, T), 128, 0, stream>>>(qn, kept_cells, kept_count, pt, k_pool,
                                                k_scale, v_pool, v_scale, qg, gated, T,
                                                pos0);
}

static void qsa_kv_index_dispatch_impl(int kv_mode, bool prefill, const float* kproj,
                                       const float* vproj, const float* idx_qk,
                                       const float* k_norm_g, const float* iq_norm_g,
                                       int8_t* k_pool, uint16_t* k_scale, int8_t* v_pool,
                                       uint16_t* v_scale, int8_t* idx_raw,
                                       uint16_t* idx_raw_sc, const int32_t* pt, float* qidx,
                                       float theta_step, const int32_t* pos_dev, int T,
                                       cudaStream_t stream, const int32_t* p3,
                                       const int32_t* rope_off) {
#define QSA_CI(KB, VB, IB) \
    do { \
        if (prefill) { \
            if (p3) \
                qsa_launch_kv_index_q4<KB, VB, IB, true, true>( \
                    kproj, vproj, idx_qk, k_norm_g, iq_norm_g, k_pool, k_scale, v_pool, \
                    v_scale, idx_raw, idx_raw_sc, pt, qidx, theta_step, pos_dev, T, stream, \
                    p3, rope_off); \
            else \
                qsa_launch_kv_index_q4<KB, VB, IB, true>( \
                    kproj, vproj, idx_qk, k_norm_g, iq_norm_g, k_pool, k_scale, v_pool, \
                    v_scale, idx_raw, idx_raw_sc, pt, qidx, theta_step, pos_dev, T, stream, \
                    nullptr, nullptr); \
        } else { \
            if (p3) \
                qsa_launch_kv_index_q4<KB, VB, IB, false, true>( \
                    kproj, vproj, idx_qk, k_norm_g, iq_norm_g, k_pool, k_scale, v_pool, \
                    v_scale, idx_raw, idx_raw_sc, pt, qidx, theta_step, pos_dev, T, stream, \
                    p3, rope_off); \
            else \
                qsa_launch_kv_index_q4<KB, VB, IB, false>( \
                    kproj, vproj, idx_qk, k_norm_g, iq_norm_g, k_pool, k_scale, v_pool, \
                    v_scale, idx_raw, idx_raw_sc, pt, qidx, theta_step, pos_dev, T, stream, \
                    nullptr, rope_off); \
        } \
    } while (0)
    switch (kv_mode) {
        case kQsaKvQ4Rot: QSA_CI(4, 4, 4); break;
        case kQsaKvK8V4Rot: QSA_CI(8, 4, 4); break;
        case kQsaKvK6V4Rot: QSA_CI(6, 4, 4); break;
        case kQsaKvK6V3Rot: QSA_CI(6, 3, 4); break;
        case kQsaKvK5V3Rot: QSA_CI(5, 3, 4); break;
        case kQsaKvK8V2Rot: QSA_CI(8, 2, 2); break;
        case kQsaKvK6V2Rot: QSA_CI(6, 2, 2); break;
        default: break;
    }
#undef QSA_CI
}

static void qsa_kv_index_dispatch(int kv_mode, const float* kproj, const float* vproj,
                                  const float* idx_qk, const float* k_norm_g,
                                  const float* iq_norm_g, int8_t* k_pool,
                                  uint16_t* k_scale, int8_t* v_pool, uint16_t* v_scale,
                                  int8_t* idx_ring, uint16_t* idx_ring_sc,
                                  const int32_t* pt, float* qidx, float theta_step,
                                  const int32_t* pos_dev, int T, cudaStream_t stream,
                                  const int32_t* p3, const int32_t* rope_off) {
    qsa_kv_index_dispatch_impl(kv_mode, false, kproj, vproj, idx_qk, k_norm_g, iq_norm_g,
                               k_pool, k_scale, v_pool, v_scale, idx_ring, idx_ring_sc, pt,
                               qidx, theta_step, pos_dev, T, stream, p3, rope_off);
}

static void qsa_kv_index_prefill_dispatch(int kv_mode, const float* kproj,
                                          const float* vproj, const float* idx_qk,
                                          const float* k_norm_g, const float* iq_norm_g,
                                          int8_t* k_pool, uint16_t* k_scale, int8_t* v_pool,
                                          uint16_t* v_scale, int8_t* idx_raw,
                                          uint16_t* idx_raw_sc, const int32_t* pt,
                                          float* qidx, float theta_step,
                                          const int32_t* pos_dev, int T,
                                          cudaStream_t stream,
                                          const int32_t* p3 = nullptr) {
    qsa_kv_index_dispatch_impl(kv_mode, true, kproj, vproj, idx_qk, k_norm_g, iq_norm_g,
                               k_pool, k_scale, v_pool, v_scale, idx_raw, idx_raw_sc, pt,
                               qidx, theta_step, pos_dev, T, stream, p3, nullptr);
}

static void qsa_kv_tree_index_dispatch(int kv_mode, const float* kproj, const float* vproj,
                                       const float* idx_qk, const float* k_norm_g,
                                       const float* iq_norm_g, int8_t* k_tree,
                                       uint16_t* k_tree_sc, int8_t* v_tree,
                                       uint16_t* v_tree_sc, int8_t* idx_tree,
                                       uint16_t* idx_tree_sc, float* qidx, float theta_step,
                                       const TreeMeta* meta, int slot, int T,
                                       cudaStream_t stream, const int32_t* rope_off) {
#define QSA_CT(KB, VB, IB) \
    qsa_launch_kv_tree_index_q4<KB, VB, IB>(kproj, vproj, idx_qk, k_norm_g, iq_norm_g, \
                                            k_tree, k_tree_sc, v_tree, v_tree_sc, idx_tree, \
                                            idx_tree_sc, qidx, theta_step, meta, slot, T, \
                                            stream, rope_off)
    switch (kv_mode) {
        case kQsaKvQ4Rot: QSA_CT(4, 4, 4); break;
        case kQsaKvK8V4Rot: QSA_CT(8, 4, 4); break;
        case kQsaKvK6V4Rot: QSA_CT(6, 4, 4); break;
        case kQsaKvK6V3Rot: QSA_CT(6, 3, 4); break;
        case kQsaKvK5V3Rot: QSA_CT(5, 3, 4); break;
        case kQsaKvK8V2Rot: QSA_CT(8, 2, 2); break;
        case kQsaKvK6V2Rot: QSA_CT(6, 2, 2); break;
        default: break;
    }
#undef QSA_CT
}

static void qsa_attn_split_dispatch(int kv_mode, const float* qn, const int32_t* kept_cells,
                                    const int32_t* kept_count, const int32_t* pt,
                                    const int8_t* k_pool, const uint16_t* k_scale,
                                    const int8_t* v_pool, const uint16_t* v_scale,
                                    float* partial, int splits, int T,
                                    cudaStream_t stream) {
#define QSA_AS(KB, VB) \
    qsa_launch_attn_split_q4<KB, VB>(qn, kept_cells, kept_count, pt, k_pool, k_scale, \
                                     v_pool, v_scale, partial, splits, T, stream)
    switch (kv_mode) {
        case kQsaKvQ4Rot: QSA_AS(4, 4); break;
        case kQsaKvK8V4Rot: QSA_AS(8, 4); break;
        case kQsaKvK6V4Rot: QSA_AS(6, 4); break;
        case kQsaKvK6V3Rot: QSA_AS(6, 3); break;
        case kQsaKvK5V3Rot: QSA_AS(5, 3); break;
        case kQsaKvK8V2Rot: QSA_AS(8, 2); break;
        case kQsaKvK6V2Rot: QSA_AS(6, 2); break;
        default: break;
    }
#undef QSA_AS
}

static void qsa_attn_split_tree_dispatch(int kv_mode, const float* qn,
                                         const int32_t* kept_cells,
                                         const int32_t* kept_count, const int32_t* pt,
                                         const int8_t* k_pool, const uint16_t* k_scale,
                                         const int8_t* v_pool, const uint16_t* v_scale,
                                         const int8_t* k_tree, const uint16_t* k_tree_sc,
                                         const int8_t* v_tree, const uint16_t* v_tree_sc,
                                         float* partial, int splits, int T, int slot,
                                         const TreeMeta* meta, cudaStream_t stream) {
#define QSA_AST(KB, VB) \
    qsa_launch_attn_split_tree_q4<KB, VB>(qn, kept_cells, kept_count, pt, k_pool, k_scale, \
                                          v_pool, v_scale, k_tree, k_tree_sc, v_tree, \
                                          v_tree_sc, partial, splits, T, slot, meta, stream)
    switch (kv_mode) {
        case kQsaKvQ4Rot: QSA_AST(4, 4); break;
        case kQsaKvK8V4Rot: QSA_AST(8, 4); break;
        case kQsaKvK6V4Rot: QSA_AST(6, 4); break;
        case kQsaKvK6V3Rot: QSA_AST(6, 3); break;
        case kQsaKvK5V3Rot: QSA_AST(5, 3); break;
        case kQsaKvK8V2Rot: QSA_AST(8, 2); break;
        case kQsaKvK6V2Rot: QSA_AST(6, 2); break;
        default: break;
    }
#undef QSA_AST
}

static void qsa_commit_dispatch(const QsaCommitDesc& desc, cudaStream_t stream) {
    switch (desc.kv_mode) {
        case kQsaKvQ4Rot: qsa_launch_commit_q4<4, 4, 4>(desc, stream); break;
        case kQsaKvK8V4Rot: qsa_launch_commit_q4<8, 4, 4>(desc, stream); break;
        case kQsaKvK6V4Rot: qsa_launch_commit_q4<6, 4, 4>(desc, stream); break;
        case kQsaKvK6V3Rot: qsa_launch_commit_q4<6, 3, 4>(desc, stream); break;
        case kQsaKvK5V3Rot: qsa_launch_commit_q4<5, 3, 4>(desc, stream); break;
        case kQsaKvK8V2Rot: qsa_launch_commit_q4<8, 2, 2>(desc, stream); break;
        case kQsaKvK6V2Rot: qsa_launch_commit_q4<6, 2, 2>(desc, stream); break;
        default: break;
    }
}

static void qsa_prefill_gqa_dispatch(int kv_mode, bool dense, const float* qn,
                                     const int32_t* kept_cells, const int32_t* kept_count,
                                     const int32_t* pt, const int8_t* k_pool,
                                     const uint16_t* k_scale, const int8_t* v_pool,
                                     const uint16_t* v_scale, const float* qg,
                                     float* gated, int T, int pos0, cudaStream_t stream) {
#define QSA_PG(KB, VB) \
    do { \
        if (dense) \
            qsa_launch_prefill_mma_q4<true, KB, VB>(qn, kept_cells, kept_count, pt, \
                                                    k_pool, k_scale, v_pool, v_scale, qg, \
                                                    gated, T, pos0, stream); \
        else \
            qsa_launch_prefill_mma_q4<false, KB, VB>(qn, kept_cells, kept_count, pt, \
                                                     k_pool, k_scale, v_pool, v_scale, qg, \
                                                     gated, T, pos0, stream); \
    } while (0)
    switch (kv_mode) {
        case kQsaKvQ4Rot: QSA_PG(4, 4); break;
        case kQsaKvK8V4Rot: QSA_PG(8, 4); break;
        case kQsaKvK6V4Rot: QSA_PG(6, 4); break;
        case kQsaKvK6V3Rot: QSA_PG(6, 3); break;
        case kQsaKvK5V3Rot: QSA_PG(5, 3); break;
        case kQsaKvK8V2Rot: QSA_PG(8, 2); break;
        case kQsaKvK6V2Rot: QSA_PG(6, 2); break;
        default: break;
    }
#undef QSA_PG
}


static void qsa_pool_dispatch(int kv_mode, int8_t* idx_ring, uint16_t* idx_ring_sc,
                              int8_t* idx_pool, uint16_t* idx_scale,
                              const float* ik_norm_g, float theta_step,
                              const int32_t* pos_dev, int T, cudaStream_t stream,
                              const int32_t* p3, const int32_t* rope_off) {
    if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot) {
        if (p3)
            qsa_pool_q4_kernel<2, true><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_pool, idx_scale, ik_norm_g, theta_step, pos_dev,
                T, p3, rope_off);
        else
            qsa_pool_q4_kernel<2><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_pool, idx_scale, ik_norm_g, theta_step, pos_dev,
                T, nullptr, rope_off);
    } else {
        if (p3)
            qsa_pool_q4_kernel<4, true><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_pool, idx_scale, ik_norm_g, theta_step, pos_dev,
                T, p3, rope_off);
        else
            qsa_pool_q4_kernel<4><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_pool, idx_scale, ik_norm_g, theta_step, pos_dev,
                T, nullptr, rope_off);
    }
}

static void qsa_pool_prefill_dispatch(int kv_mode, int8_t* idx_ring, uint16_t* idx_ring_sc,
                                      const int8_t* idx_raw, const uint16_t* idx_raw_sc,
                                      int8_t* idx_pool, uint16_t* idx_scale,
                                      const float* ik_norm_g, float theta_step,
                                      const int32_t* pos_dev, int pos0, int T,
                                      cudaStream_t stream, const int32_t* p3 = nullptr) {
    if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot) {
        if (p3)
            qsa_pool_q4_prefill_kernel<2, true><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_raw, idx_raw_sc, idx_pool, idx_scale, ik_norm_g,
                theta_step, pos_dev, pos0, T, p3);
        else
            qsa_pool_q4_prefill_kernel<2><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_raw, idx_raw_sc, idx_pool, idx_scale, ik_norm_g,
                theta_step, pos_dev, pos0, T);
    } else {
        if (p3)
            qsa_pool_q4_prefill_kernel<4, true><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_raw, idx_raw_sc, idx_pool, idx_scale, ik_norm_g,
                theta_step, pos_dev, pos0, T, p3);
        else
            qsa_pool_q4_prefill_kernel<4><<<T, 32, 0, stream>>>(
                idx_ring, idx_ring_sc, idx_raw, idx_raw_sc, idx_pool, idx_scale, ik_norm_g,
                theta_step, pos_dev, pos0, T);
    }
}

// Copies the last min(T, kQsaRawRing) raw indexer keys of a prefill chunk from
// the shared scratch into the per-layer raw ring (pos & (kQsaRawRing-1)).
__global__ void qsa_ring_save_kernel(const int8_t* __restrict__ idx_raw,
                                     const uint16_t* __restrict__ idx_raw_sc,
                                     int8_t* __restrict__ idx_ring,
                                     uint16_t* __restrict__ idx_ring_sc,
                                     int pos0, int T, int raw_bytes, int skip) {
    const int tid = threadIdx.x;
    const int t = skip + blockIdx.x;
    if (t >= T) return;
    const int pos = pos0 + t;
    const size_t roff = size_t(pos) & size_t(kQsaRawRing - 1);
    const int words = raw_bytes / 4;
    for (int i = tid; i < words; i += 32) {
        reinterpret_cast<uint32_t*>(idx_ring)[roff * words + i] =
            reinterpret_cast<const uint32_t*>(idx_raw)[size_t(t) * words + i];
    }
    if (tid < 2) {
        reinterpret_cast<uint32_t*>(idx_ring_sc)[roff * 2 + tid] =
            reinterpret_cast<const uint32_t*>(idx_raw_sc)[size_t(t) * 2 + tid];
    }
}

static void qsa_tree_pool_dispatch(int kv_mode, const int8_t* idx_ring,
                                   const uint16_t* idx_ring_sc, const int8_t* idx_tree,
                                   const uint16_t* idx_tree_sc, int8_t* pool_tree,
                                   uint16_t* pool_tree_sc, const float* ik_norm_g,
                                   float theta_step, const TreeMeta* meta, int slot, int T,
                                   cudaStream_t stream, const int32_t* rope_off) {
    if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot)
        qsa_tree_pool_q4_kernel<2><<<T, 32, 0, stream>>>(
            idx_ring, idx_ring_sc, idx_tree, idx_tree_sc, pool_tree, pool_tree_sc,
            ik_norm_g, theta_step, meta, slot, T, rope_off);
    else
        qsa_tree_pool_q4_kernel<4><<<T, 32, 0, stream>>>(
            idx_ring, idx_ring_sc, idx_tree, idx_tree_sc, pool_tree, pool_tree_sc,
            ik_norm_g, theta_step, meta, slot, T, rope_off);
}

// Linear/decode pool-score grid: 576 CTAs = 12 CTAs/SM (48 warps/SM at 40
// regs/thread) on the 48-SM sm_86 target; the old grid T * kScoreBlocks
// launched only 16 CTAs at T=1 (33% of SMs). Warps per token are gridDim.x*4;
// each (t, j) pool is still scored by one warp in the same h=0..3 fmaf +
// warp_sum_f order -> bit-identical pool_scores.
constexpr int kScoreMultiCtas = 576;
static int qsa_pool_score_blocks_per_t(int T) {
    if (T <= 0) return 1;
    const int bpt = (kScoreMultiCtas + T - 1) / T;
    return bpt < 1 ? 1 : bpt;
}

static void qsa_pool_score_dispatch(int kv_mode, const float* qidx,
                                    const int8_t* idx_pool, const uint16_t* idx_scale,
                                    float* pool_scores, int max_pools, int T,
                                    const int32_t* pos_dev, cudaStream_t stream) {
    if (T <= 0) return;
    const dim3 grid(qsa_pool_score_blocks_per_t(T), T);
    if (kv_mode == kQsaKvInt8)
        qsa_pool_score_multi_kernel<<<grid, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, T, pos_dev);
    else if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot)
        qsa_pool_score_multi_q4_kernel<2><<<grid, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, T, pos_dev);
    else
        qsa_pool_score_multi_q4_kernel<4><<<grid, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, T, pos_dev);
}

// Tree-verify pool-score grid: same 576-CTA = 12 CTAs/SM balance as the
// linear dispatch (G1), with the 1-D grid rounded up until gridDim.x*4 is
// divisible by T so every tree token gets the exact same number of pool
// worker warps (nworkers = gridDim.x*4/T). Each (t, j) pool is still scored
// by one warp in the identical h=0..3 fmaf + warp_sum_f order, so the
// multi-token tree kernel stays bit-identical to the legacy per-token
// qsa_pool_score_tree_q4_kernel at every T (including T=4/8/16 verify).
static void qsa_pool_score_tree_dispatch(int kv_mode, const float* qidx,
                                         const int8_t* idx_pool, const uint16_t* idx_scale,
                                         const int8_t* pool_tree,
                                         const uint16_t* pool_tree_sc, float* pool_scores,
                                         int max_pools, const TreeMeta* meta, int slot, int T,
                                         cudaStream_t stream) {
    if (T <= 0) return;
    int pgrid = 480;
    const int pairs = (T + 1) >> 1;
    while ((pgrid * 4) % pairs != 0) ++pgrid;
    if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot)
        qsa_pool_score_tree_q4_multi_kernel<2><<<pgrid, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_tree, pool_tree_sc, pool_scores, max_pools,
            meta, slot, T);
    else
        qsa_pool_score_tree_q4_multi_kernel<4><<<pgrid, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_tree, pool_tree_sc, pool_scores, max_pools,
            meta, slot, T);
}

static void qsa_pool_score_tiled_dispatch(int kv_mode, const float* qidx,
                                          const int8_t* idx_pool, const uint16_t* idx_scale,
                                          float* pool_scores, int max_pools, int tb,
                                          int batch_off, int pool_base, int n_vis_max,
                                          const int32_t* pos_dev, cudaStream_t stream) {
    const int nvis_tile = n_vis_max;
    const int chunks = (nvis_tile + 63) / 64;
    if (chunks <= 0) return;
    if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot) {
        const dim3 grid(chunks, (tb + 15) / 16);
        qsa_pool_score_tiled_q4_kernel<2><<<grid, 256, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, tb, batch_off, pool_base,
            n_vis_max, pos_dev);
    } else {
        const dim3 grid(chunks, (tb + 16 * kMmaTokenSub - 1) / (16 * kMmaTokenSub));
        qsa_pool_score_tiled_mma_kernel<4><<<grid, 256, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, tb, batch_off, pool_base,
            n_vis_max, pos_dev);
    }
}

}  // namespace

// Phase 8E O2: layout self-check for the per-array elastic KV carve. Ensures
// qsa_kv_array_sizes() partitions qsa_layer_kv_bytes() exactly for every KV
// mode and representative context lengths (called from qsa_context_init).
static void qsa_kv_layout_selfcheck() {
    static const uint64_t kTokens[] = {8192ull, 16384ull, 65536ull, 131072ull, 262144ull};
    for (int mode = kQsaKvInt8; mode <= kQsaKvK5V3Rot; ++mode) {
        for (uint64_t t : kTokens) {
            const QsaKvArraySizes s = qsa_kv_array_sizes(mode, t);
            const uint64_t sum = s.k_pool + s.k_scale + s.v_pool + s.v_scale + s.idx_pool +
                                 s.idx_scale + s.idx_ring + s.idx_ring_sc;
            if (sum != qsa_layer_kv_bytes(mode, t))
                throw std::runtime_error("qsa_kv_layout_selfcheck: mode " +
                                         std::to_string(mode) + " tokens " +
                                         std::to_string(t) + " sum " + std::to_string(sum) +
                                         " != " + std::to_string(qsa_layer_kv_bytes(mode, t)));
        }
    }
}

// G1 test hooks: legacy T*kScoreBlocks vs multi-CTA linear pool score, and
// the production pool-select kernel on caller-owned buffers.
void qsa_pool_score_legacy_test(int kv_mode, const float* qidx, const int8_t* idx_pool,
                                const uint16_t* idx_scale, float* pool_scores, int max_pools,
                                int T, const int32_t* pos_dev, cudaStream_t stream) {
    if (kv_mode == kQsaKvInt8)
        qsa_pool_score_kernel<<<T * kScoreBlocks, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, T, pos_dev);
    else if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot)
        qsa_pool_score_q4_kernel<2><<<T * kScoreBlocks, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, T, pos_dev);
    else
        qsa_pool_score_q4_kernel<4><<<T * kScoreBlocks, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_scores, max_pools, T, pos_dev);
}

void qsa_pool_score_multi_test(int kv_mode, const float* qidx, const int8_t* idx_pool,
                               const uint16_t* idx_scale, float* pool_scores, int max_pools,
                               int T, const int32_t* pos_dev, cudaStream_t stream) {
    qsa_pool_score_dispatch(kv_mode, qidx, idx_pool, idx_scale, pool_scores, max_pools, T,
                            pos_dev, stream);
}

void qsa_select_test(const float* pool_scores, int32_t* sel_pools, int32_t* sel_count,
                     int32_t* kept_cells, int32_t* kept_count, int max_pools, int T,
                     const int32_t* pos_dev, int pos_off, cudaStream_t stream) {
    qsa_select_kernel<<<T, 512, 0, stream>>>(pool_scores, sel_pools, sel_count, kept_cells,
                                             kept_count, max_pools, T, pos_dev, pos_off);
}

// G1 tree-verify test hooks: legacy T*kScoreBlocks per-token tree pool score
// vs the 576-CTA balanced multi-token tree dispatch on caller buffers.
void qsa_pool_score_tree_legacy_test(int kv_mode, const float* qidx,
                                     const int8_t* idx_pool, const uint16_t* idx_scale,
                                     const int8_t* pool_tree, const uint16_t* pool_tree_sc,
                                     float* pool_scores, int max_pools,
                                     const TreeMeta* meta_dev, int slot, int T,
                                     cudaStream_t stream) {
    if (kv_mode == kQsaKvK8V2Rot || kv_mode == kQsaKvK6V2Rot)
        qsa_pool_score_tree_q4_kernel<2><<<T * kScoreBlocks, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_tree, pool_tree_sc, pool_scores, max_pools,
            meta_dev, slot, T);
    else
        qsa_pool_score_tree_q4_kernel<4><<<T * kScoreBlocks, 128, 0, stream>>>(
            qidx, idx_pool, idx_scale, pool_tree, pool_tree_sc, pool_scores, max_pools,
            meta_dev, slot, T);
}

void qsa_pool_score_tree_multi_test(int kv_mode, const float* qidx, const int8_t* idx_pool,
                                    const uint16_t* idx_scale, const int8_t* pool_tree,
                                    const uint16_t* pool_tree_sc, float* pool_scores,
                                    int max_pools, const TreeMeta* meta_dev, int slot, int T,
                                    cudaStream_t stream) {
    qsa_pool_score_tree_dispatch(kv_mode, qidx, idx_pool, idx_scale, pool_tree, pool_tree_sc,
                                 pool_scores, max_pools, meta_dev, slot, T, stream);
}

// P5L-2 unit-test entry point: runs the prefill tiled indexer pool-score
// kernel on caller-owned synthetic buffers (no engine state touched).
void qsa_pool_score_tiled_test(int kv_mode, const float* qidx, const int32_t* pt,
                               const int8_t* idx_pool, const uint16_t* idx_scale,
                               float* pool_scores, int max_pools, int tb, int pool_base,
                               int n_vis_max, const int32_t* pos_dev,
                               cudaStream_t stream) {
    (void)pt;
    qsa_pool_score_tiled_dispatch(kv_mode, qidx, idx_pool, idx_scale, pool_scores,
                                  max_pools, tb, 0, pool_base, n_vis_max, pos_dev, stream);
}

// P5L-2 unit-test reference hook: the locked legacy FP32 tiled kernel (IB==4).
void qsa_pool_score_tiled_legacy_test(const float* qidx, const int32_t* pt,
                                      const int8_t* idx_pool, const uint16_t* idx_scale,
                                      float* pool_scores, int max_pools, int tb, int pool_base,
                                      int n_vis_max, const int32_t* pos_dev,
                                      cudaStream_t stream) {
    (void)pt;
    const int chunks = (n_vis_max + 63) / 64;
    if (chunks <= 0) return;
    const dim3 grid(chunks, (tb + 15) / 16);
    qsa_pool_score_tiled_q4_kernel<4><<<grid, 256, 0, stream>>>(
        qidx, idx_pool, idx_scale, pool_scores, max_pools, tb, 0, pool_base, n_vis_max,
        pos_dev);
}


bool qsa_context_init(QsaContext& c, int Tmax, int max_ctx_tokens, cudaStream_t stream,
                      std::string& err) {
    (void)stream;
    try {
        qsa_kv_layout_selfcheck();
        c = QsaContext{};
        c.Tmax = Tmax;
        c.max_ctx_tokens = max_ctx_tokens;
        c.max_pools = ((max_ctx_tokens / 4 + 2 + 3) / 4) * 4;
        QSA_CUDA_TRY(cudaMalloc(&c.qg, size_t(Tmax) * 8192 * 4));
        QSA_CUDA_TRY(cudaMalloc(&c.kproj, size_t(Tmax) * 512 * 4));
        QSA_CUDA_TRY(cudaMalloc(&c.vproj, size_t(Tmax) * 512 * 4));
        QSA_CUDA_TRY(cudaMalloc(&c.idx_qk, size_t(Tmax) * 640 * 4));
        QSA_CUDA_TRY(cudaMalloc(&c.qn, size_t(Tmax) * kHeads * 256 * 4));
        QSA_CUDA_TRY(cudaMalloc(&c.qidx, size_t(Tmax) * kIdxHeads * kIdxDim * 4));
        QSA_CUDA_TRY(cudaMalloc(&c.gated, size_t(Tmax) * 4096 * 4));
        QSA_CUDA_TRY(cudaMalloc(&c.kept_cells, size_t(Tmax) * 2052 * sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.kept_count, size_t(Tmax) * sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.sel_pools, size_t(Tmax) * 512 * sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.sel_count, size_t(Tmax) * sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.pool_scores, size_t(Tmax) * c.max_pools * sizeof(float)));
        // Phase 7C-5B: shared large-M prefill raw indexer scratch (worst-case
        // INT8 128 B/key, 4 f16 scales/key, 512 tokens per sub-slice).
        QSA_CUDA_TRY(cudaMalloc(&c.idx_raw_l,
                                size_t(QsaContext::kIdxRawCap) * 128ull));
        QSA_CUDA_TRY(cudaMalloc(&c.idx_raw_sc_l,
                                size_t(QsaContext::kIdxRawCap) * 4ull * sizeof(uint16_t)));
        QSA_CUDA_TRY(cudaMemset(c.idx_raw_l, 0, size_t(QsaContext::kIdxRawCap) * 128ull));
        QSA_CUDA_TRY(cudaMemset(c.idx_raw_sc_l, 0,
                                size_t(QsaContext::kIdxRawCap) * 4ull * sizeof(uint16_t)));
        {
            const char* pe = std::getenv("Q4_PROBE_KV_LRU");
            if (pe && pe[0] == '1') {
                c.probe_enabled = 1;
                c.probe_cap_rounds = 64;
                const size_t ntok = size_t(10) * size_t(c.probe_cap_rounds) * 16ull;
                QSA_CUDA_TRY(cudaMalloc(&c.probe_buf, ntok * 2052ull * sizeof(int32_t)));
                QSA_CUDA_TRY(cudaMalloc(&c.probe_counts, ntok * sizeof(int32_t)));
                QSA_CUDA_TRY(cudaMalloc(&c.probe_round, sizeof(int32_t)));
                QSA_CUDA_TRY(cudaMemset(c.probe_round, 0, sizeof(int32_t)));
                QSA_CUDA_TRY(cudaMemset(c.probe_counts, 0, ntok * sizeof(int32_t)));
            }
        }
        c.attn_splits = 16;
        QSA_CUDA_TRY(cudaMalloc(&c.attn_partial,
                                size_t(Tmax) * kHeads * size_t(c.attn_splits) * 258 * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.pos_dev, sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMemset(c.pos_dev, 0, sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.rope_pos_off, sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMemset(c.rope_pos_off, 0, sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.k_tree, size_t(kQsaTreeSlots) * 16 * kKvDim * sizeof(int8_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.k_tree_sc,
                                size_t(kQsaTreeSlots) * 16 * 16 * sizeof(uint16_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.v_tree, size_t(kQsaTreeSlots) * 16 * kKvDim * sizeof(int8_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.v_tree_sc,
                                size_t(kQsaTreeSlots) * 16 * 16 * sizeof(uint16_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.idx_tree,
                                size_t(kQsaTreeSlots) * 16 * kIdxDim * sizeof(int8_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.idx_tree_sc,
                                size_t(kQsaTreeSlots) * 16 * 4 * sizeof(uint16_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.pool_tree,
                                size_t(kQsaTreeSlots) * 16 * kIdxDim * sizeof(int8_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.pool_tree_sc,
                                size_t(kQsaTreeSlots) * 16 * 4 * sizeof(uint16_t)));
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        qsa_context_free(c);
        return false;
    }
}

void qsa_context_free(QsaContext& c) {
    const bool ol = c.decode_overlaid;
    auto cfd = [&](auto*& p) {
        if (!ol && p) cudaFree(p);
        p = nullptr;
    };
    cfd(c.qg);
    cfd(c.kproj);
    cfd(c.vproj);
    cfd(c.idx_qk);
    cfd(c.qn);
    cfd(c.qidx);
    cfd(c.gated);
    cfd(c.kept_cells);
    cfd(c.kept_count);
    cfd(c.sel_pools);
    cfd(c.sel_count);
    cfd(c.pool_scores);
    cfd(c.attn_partial);
    if (c.pos_dev) cudaFree(c.pos_dev);
    if (c.rope_pos_off) cudaFree(c.rope_pos_off);
    if (c.idx_raw_l) cudaFree(c.idx_raw_l);
    if (c.idx_raw_sc_l) cudaFree(c.idx_raw_sc_l);
    if (c.probe_buf) cudaFree(c.probe_buf);
    if (c.probe_counts) cudaFree(c.probe_counts);
    if (c.probe_round) cudaFree(c.probe_round);
    cfd(c.k_tree);
    cfd(c.k_tree_sc);
    cfd(c.v_tree);
    cfd(c.v_tree_sc);
    cfd(c.idx_tree);
    cfd(c.idx_tree_sc);
    cfd(c.pool_tree);
    cfd(c.pool_tree_sc);
    if (c.pool_scores_l) cudaFree(c.pool_scores_l);
    if (c.kept_cells_l) cudaFree(c.kept_cells_l);
    if (c.kept_count_l) cudaFree(c.kept_count_l);
    if (c.sel_pools_l) cudaFree(c.sel_pools_l);
    if (c.sel_count_l) cudaFree(c.sel_count_l);
    if (c.owns_l) {
        if (c.qg_l) cudaFree(c.qg_l);
        if (c.kproj_l) cudaFree(c.kproj_l);
        if (c.vproj_l) cudaFree(c.vproj_l);
        if (c.idx_qk_l) cudaFree(c.idx_qk_l);
        if (c.qn_l) cudaFree(c.qn_l);
        if (c.qidx_l) cudaFree(c.qidx_l);
        if (c.gated_l) cudaFree(c.gated_l);
    }
    c = QsaContext{};
}

static size_t qsa_align256(size_t v) { return (v + 255ull) & ~255ull; }

uint64_t qsa_decode_overlay_bytes(const QsaContext& c) {
    const size_t T = size_t(c.Tmax);
    uint64_t total = 0;
    total += qsa_align256(T * 8192 * 4);
    total += qsa_align256(T * kKvDim * 4) * 2;
    total += qsa_align256(T * 640 * 4);
    total += qsa_align256(T * kHeads * 256 * 4);
    total += qsa_align256(T * kIdxHeads * kIdxDim * 4);
    total += qsa_align256(T * 4096 * 4);
    total += qsa_align256(T * 2052 * 4);
    total += qsa_align256(T * 4);
    total += qsa_align256(T * 512 * 4);
    total += qsa_align256(T * 4);
    total += qsa_align256(T * size_t(c.max_pools) * 4);
    total += qsa_align256(T * kHeads * size_t(c.attn_splits) * 258 * 4);
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * kKvDim);
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * 16 * sizeof(uint16_t));
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * kKvDim);
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * 16 * sizeof(uint16_t));
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * kIdxDim);
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * 4 * sizeof(uint16_t));
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * kIdxDim);
    total += qsa_align256(size_t(kQsaTreeSlots) * 16 * 4 * sizeof(uint16_t));
    return total;
}

void* qsa_decode_overlay_rebind(QsaContext& c, void* base_in) {
    if (c.decode_overlaid) return base_in;
    uint8_t* base = reinterpret_cast<uint8_t*>(base_in);
    size_t off = 0;
    auto take = [&](size_t bytes) -> void* {
        off = qsa_align256(off);
        void* p = base + off;
        off += bytes;
        return p;
    };
    const size_t T = size_t(c.Tmax);
    void* p_qg = take(T * 8192 * 4);
    void* p_kp = take(T * kKvDim * 4);
    void* p_vp = take(T * kKvDim * 4);
    void* p_iq = take(T * 640 * 4);
    void* p_qn = take(T * kHeads * 256 * 4);
    void* p_qi = take(T * kIdxHeads * kIdxDim * 4);
    void* p_ga = take(T * 4096 * 4);
    void* p_kc = take(T * 2052 * 4);
    void* p_kn = take(T * 4);
    void* p_sp = take(T * 512 * 4);
    void* p_sc = take(T * 4);
    void* p_ps = take(T * size_t(c.max_pools) * 4);
    void* p_ap = take(T * kHeads * size_t(c.attn_splits) * 258 * 4);
    void* p_kt = take(size_t(kQsaTreeSlots) * 16 * kKvDim);
    void* p_kts = take(size_t(kQsaTreeSlots) * 16 * 16 * sizeof(uint16_t));
    void* p_vt = take(size_t(kQsaTreeSlots) * 16 * kKvDim);
    void* p_vts = take(size_t(kQsaTreeSlots) * 16 * 16 * sizeof(uint16_t));
    void* p_it = take(size_t(kQsaTreeSlots) * 16 * kIdxDim);
    void* p_its = take(size_t(kQsaTreeSlots) * 16 * 4 * sizeof(uint16_t));
    void* p_pt = take(size_t(kQsaTreeSlots) * 16 * kIdxDim);
    void* p_pts = take(size_t(kQsaTreeSlots) * 16 * 4 * sizeof(uint16_t));
    auto cf = [](auto*& p) {
        if (p) cudaFree(p);
        p = nullptr;
    };
    cf(c.qg); cf(c.kproj); cf(c.vproj); cf(c.idx_qk); cf(c.qn); cf(c.qidx);
    cf(c.gated); cf(c.kept_cells); cf(c.kept_count); cf(c.sel_pools); cf(c.sel_count);
    cf(c.pool_scores); cf(c.attn_partial);
    cf(c.k_tree); cf(c.k_tree_sc); cf(c.v_tree); cf(c.v_tree_sc);
    cf(c.idx_tree); cf(c.idx_tree_sc); cf(c.pool_tree); cf(c.pool_tree_sc);
    c.qg = reinterpret_cast<float*>(p_qg);
    c.kproj = reinterpret_cast<float*>(p_kp);
    c.vproj = reinterpret_cast<float*>(p_vp);
    c.idx_qk = reinterpret_cast<float*>(p_iq);
    c.qn = reinterpret_cast<float*>(p_qn);
    c.qidx = reinterpret_cast<float*>(p_qi);
    c.gated = reinterpret_cast<float*>(p_ga);
    c.kept_cells = reinterpret_cast<int32_t*>(p_kc);
    c.kept_count = reinterpret_cast<int32_t*>(p_kn);
    c.sel_pools = reinterpret_cast<int32_t*>(p_sp);
    c.sel_count = reinterpret_cast<int32_t*>(p_sc);
    c.pool_scores = reinterpret_cast<float*>(p_ps);
    c.attn_partial = reinterpret_cast<float*>(p_ap);
    c.k_tree = reinterpret_cast<int8_t*>(p_kt);
    c.k_tree_sc = reinterpret_cast<uint16_t*>(p_kts);
    c.v_tree = reinterpret_cast<int8_t*>(p_vt);
    c.v_tree_sc = reinterpret_cast<uint16_t*>(p_vts);
    c.idx_tree = reinterpret_cast<int8_t*>(p_it);
    c.idx_tree_sc = reinterpret_cast<uint16_t*>(p_its);
    c.pool_tree = reinterpret_cast<int8_t*>(p_pt);
    c.pool_tree_sc = reinterpret_cast<uint16_t*>(p_pts);
    c.decode_overlaid = true;
    return base + qsa_align256(off);
}

void qsa_forward_launch_dev(const QsaLayerGpu& W, const int32_t* page_table, int pages,
                            const float* x, int T, QsaContext& c, const DenseScratch& dense,
                            float* y_out, bool compute_pool_scores, cudaStream_t stream) {
    (void)pages;
    static const float kThetaStep = std::pow(1e7f, -2.0f / 64.0f);
    const bool q4 = c.kv_mode != kQsaKvInt8;
    subprof_begin("qsa.qkv", stream);
    // Quantize x once, then run q/k/v projections against the cached Q8 x.
    q8_quantize_launch(x, T, 2048, dense, stream);
    // P5K-2C-1: single fused q+k+v launch over all 9216 output rows.
    q8_gemm_packed_qkv3_launch(W.q, c.qg, W.k, c.kproj, W.v, c.vproj, T, dense, stream);
    f16_linear_launch(W.index_qk, 640, 2048, x, T, c.idx_qk, stream);
    subprof_end("qsa.qkv", stream);
    subprof_begin("qsa.kv_index", stream);
    const int32_t* mp3 = c.mrope_pos3;
    if (!q4) {
        if (mp3) {
            qsa_q_prepare_kernel<true><<<T * kHeads, 32, 0, stream>>>(
                c.qg, W.q_norm_g, c.qn, kThetaStep, T, c.pos_dev, mp3, c.rope_pos_off);
            qsa_kv_index_kernel<false, true><<<T * 9, 32, 0, stream>>>(
                c.kproj, c.vproj, c.idx_qk, W.k_norm_g, W.iq_norm_g, W.k_pool, W.k_scale,
                W.v_pool, W.v_scale, W.idx_ring, W.idx_ring_sc, page_table, c.qidx,
                kThetaStep, c.pos_dev, T, mp3, c.rope_pos_off);
            qsa_pool_kernel<true><<<T, 32, 0, stream>>>(
                W.idx_ring, W.idx_ring_sc, W.idx_pool, W.idx_scale, W.ik_norm_g, kThetaStep,
                c.pos_dev, T, mp3, c.rope_pos_off);
        } else {
            qsa_q_prepare_kernel<false><<<T * kHeads, 32, 0, stream>>>(
                c.qg, W.q_norm_g, c.qn, kThetaStep, T, c.pos_dev, nullptr, c.rope_pos_off);
            qsa_kv_index_kernel<false><<<T * 9, 32, 0, stream>>>(
                c.kproj, c.vproj, c.idx_qk, W.k_norm_g, W.iq_norm_g, W.k_pool, W.k_scale,
                W.v_pool, W.v_scale, W.idx_ring, W.idx_ring_sc, page_table, c.qidx,
                kThetaStep, c.pos_dev, T, nullptr, c.rope_pos_off);
            qsa_pool_kernel<false><<<T, 32, 0, stream>>>(
                W.idx_ring, W.idx_ring_sc, W.idx_pool, W.idx_scale, W.ik_norm_g, kThetaStep,
                c.pos_dev, T, nullptr, c.rope_pos_off);
        }
        subprof_end("qsa.kv_index", stream);
        subprof_begin("qsa.pool_score", stream);
        if (compute_pool_scores) {
            qsa_pool_score_dispatch(c.kv_mode, c.qidx, W.idx_pool, W.idx_scale,
                                    c.pool_scores, c.max_pools, T, c.pos_dev, stream);
        }
        subprof_end("qsa.pool_score", stream);
    } else {
        if (mp3)
            qsa_q_prepare_q4_kernel<true><<<T * kHeads, 32, 0, stream>>>(
                c.qg, W.q_norm_g, c.qn, kThetaStep, T, c.pos_dev, mp3, c.rope_pos_off);
        else
            qsa_q_prepare_q4_kernel<false><<<T * kHeads, 32, 0, stream>>>(
                c.qg, W.q_norm_g, c.qn, kThetaStep, T, c.pos_dev, nullptr, c.rope_pos_off);
        qsa_kv_index_dispatch(c.kv_mode, c.kproj, c.vproj, c.idx_qk, W.k_norm_g,
                              W.iq_norm_g, W.k_pool, W.k_scale, W.v_pool, W.v_scale,
                              W.idx_ring, W.idx_ring_sc, page_table, c.qidx, kThetaStep,
                              c.pos_dev, T, stream, mp3, c.rope_pos_off);
        qsa_pool_dispatch(c.kv_mode, W.idx_ring, W.idx_ring_sc, W.idx_pool, W.idx_scale,
                          W.ik_norm_g, kThetaStep, c.pos_dev, T, stream, mp3,
                          c.rope_pos_off);
        subprof_end("qsa.kv_index", stream);
        subprof_begin("qsa.pool_score", stream);
        if (compute_pool_scores) {
            qsa_pool_score_dispatch(c.kv_mode, c.qidx, W.idx_pool, W.idx_scale,
                                    c.pool_scores, c.max_pools, T, c.pos_dev, stream);
        }
        subprof_end("qsa.pool_score", stream);
    }
    subprof_begin("qsa.pool_select", stream);
    qsa_select_kernel<<<T, 512, 0, stream>>>(
        c.pool_scores, c.sel_pools, c.sel_count, c.kept_cells, c.kept_count,
        c.max_pools, T, c.pos_dev, 0);
    if (c.probe_enabled)
        qsa_probe_record_kernel<<<T, 128, 0, stream>>>(
            W.slot, c.probe_round, c.probe_buf, c.probe_counts, c.probe_cap_rounds,
            c.kept_cells, c.kept_count, T);
    subprof_end("qsa.pool_select", stream);
    const int splits = c.attn_splits;
    subprof_begin("qsa.attn_split", stream);
    if (!q4) {
        qsa_attention_split_kernel<<<T * kHeads * splits, 128, 0, stream>>>(
            c.qn, c.kept_cells, c.kept_count, page_table, W.k_pool, W.k_scale, W.v_pool,
            W.v_scale, c.attn_partial, splits, T);
        qsa_attention_merge_kernel<<<T * kHeads, 32, 0, stream>>>(
            c.qg, c.attn_partial, c.gated, splits, T);
    } else {
        qsa_attn_split_dispatch(c.kv_mode, c.qn, c.kept_cells, c.kept_count, page_table,
                                W.k_pool, W.k_scale, W.v_pool, W.v_scale, c.attn_partial,
                                splits, T, stream);
        qsa_attention_merge_q4_kernel<<<T * kHeads, 256, 0, stream>>>(
            c.qg, c.attn_partial, c.gated, splits, T, dense.bpack, dense.bscale, W.o.I / 32);
    }
    subprof_end("qsa.attn_split", stream);
    subprof_begin("qsa.out", stream);
    if (!q4)
        q8_linear_launch(W.o, c.gated, T, y_out, dense, stream);
    else
        q8_gemm_launch(W.o, T, dense, y_out, stream);
    subprof_end("qsa.out", stream);
}

void qsa_forward_launch(const QsaLayerGpu& W, const int32_t* page_table, int pages,
                        const float* x, int T, int pos0, QsaContext& c,
                        const DenseScratch& dense, float* y_out, cudaStream_t stream) {
    set_pos_kernel<<<1, 1, 0, stream>>>(c.pos_dev, pos0);
    const bool compute_scores = ((pos0 + T) >> 2) > kMaxSelPools;
    qsa_forward_launch_dev(W, page_table, pages, x, T, c, dense, y_out, compute_scores, stream);
}

void qsa_forward_tree_launch_dev(const QsaLayerGpu& W, const int32_t* page_table, int pages,
                                 const float* x, int T, QsaContext& c, const DenseScratch& dense,
                                 float* y_out, bool compute_pool_scores,
                                 const TreeMeta* meta_dev, cudaStream_t stream) {
    (void)pages;
    static const float kThetaStep = std::pow(1e7f, -2.0f / 64.0f);
    const bool q4 = c.kv_mode != kQsaKvInt8;
    subprof_begin("qsa.qkv", stream);
    q8_quantize_launch(x, T, 2048, dense, stream);
    // P5K-2C-1: single fused q+k+v launch over all 9216 output rows.
    q8_gemm_packed_qkv3_launch(W.q, c.qg, W.k, c.kproj, W.v, c.vproj, T, dense, stream);
    f16_linear_launch(W.index_qk, 640, 2048, x, T, c.idx_qk, stream);
    subprof_end("qsa.qkv", stream);
    subprof_begin("qsa.kv_index", stream);
    if (!q4) {
        qsa_q_prepare_tree_kernel<<<T * kHeads, 32, 0, stream>>>(
            c.qg, W.q_norm_g, c.qn, kThetaStep, meta_dev, T, c.rope_pos_off);
        qsa_kv_tree_index_kernel<<<T * 9, 32, 0, stream>>>(
            c.kproj, c.vproj, c.idx_qk, W.k_norm_g, W.iq_norm_g, c.k_tree, c.k_tree_sc,
            c.v_tree, c.v_tree_sc, c.idx_tree, c.idx_tree_sc, c.qidx, kThetaStep, meta_dev,
            W.slot, T, c.rope_pos_off);
        qsa_tree_pool_kernel<<<T, 32, 0, stream>>>(
            W.idx_ring, W.idx_ring_sc, c.idx_tree, c.idx_tree_sc, c.pool_tree,
            c.pool_tree_sc, W.ik_norm_g, kThetaStep, meta_dev, W.slot, T, c.rope_pos_off);
        subprof_end("qsa.kv_index", stream);
        subprof_begin("qsa.pool_score", stream);
        if (compute_pool_scores) {
            qsa_pool_score_tree_kernel<<<T * kScoreBlocks, 128, 0, stream>>>(
                c.qidx, W.idx_pool, W.idx_scale, c.pool_tree, c.pool_tree_sc,
                c.pool_scores, c.max_pools, meta_dev, W.slot, T);
        }
        subprof_end("qsa.pool_score", stream);
    } else {
        qsa_q_prepare_tree_q4_kernel<<<T * kHeads, 32, 0, stream>>>(
            c.qg, W.q_norm_g, c.qn, kThetaStep, meta_dev, T, c.rope_pos_off);
        qsa_kv_tree_index_dispatch(c.kv_mode, c.kproj, c.vproj, c.idx_qk, W.k_norm_g,
                                   W.iq_norm_g, c.k_tree, c.k_tree_sc, c.v_tree,
                                   c.v_tree_sc, c.idx_tree, c.idx_tree_sc, c.qidx,
                                   kThetaStep, meta_dev, W.slot, T, stream, c.rope_pos_off);
        qsa_tree_pool_dispatch(c.kv_mode, W.idx_ring, W.idx_ring_sc, c.idx_tree,
                               c.idx_tree_sc, c.pool_tree, c.pool_tree_sc, W.ik_norm_g,
                               kThetaStep, meta_dev, W.slot, T, stream, c.rope_pos_off);
        subprof_end("qsa.kv_index", stream);
        subprof_begin("qsa.pool_score", stream);
        if (compute_pool_scores) {
            qsa_pool_score_tree_dispatch(c.kv_mode, c.qidx, W.idx_pool, W.idx_scale,
                                         c.pool_tree, c.pool_tree_sc, c.pool_scores,
                                         c.max_pools, meta_dev, W.slot, T, stream);
        }
        subprof_end("qsa.pool_score", stream);
    }
    subprof_begin("qsa.pool_select", stream);
    qsa_select_tree_kernel<<<T, 512, 0, stream>>>(
        c.pool_scores, c.sel_pools, c.sel_count, c.kept_cells, c.kept_count, c.max_pools,
        meta_dev, T);
    if (c.probe_enabled)
        qsa_probe_record_kernel<<<T, 128, 0, stream>>>(
            W.slot, c.probe_round, c.probe_buf, c.probe_counts, c.probe_cap_rounds,
            c.kept_cells, c.kept_count, T);
    subprof_end("qsa.pool_select", stream);
    const int splits = c.attn_splits;
    subprof_begin("qsa.attn_split", stream);
    if (!q4) {
        qsa_attention_split_tree_kernel<<<T * kHeads * splits, 128, 0, stream>>>(
            c.qn, c.kept_cells, c.kept_count, page_table, W.k_pool, W.k_scale, W.v_pool,
            W.v_scale, c.k_tree, c.k_tree_sc, c.v_tree, c.v_tree_sc, c.attn_partial, splits,
            T, W.slot, meta_dev);
        qsa_attention_merge_kernel<<<T * kHeads, 32, 0, stream>>>(
            c.qg, c.attn_partial, c.gated, splits, T);
    } else {
        qsa_attn_split_tree_dispatch(c.kv_mode, c.qn, c.kept_cells, c.kept_count,
                                     page_table, W.k_pool, W.k_scale, W.v_pool, W.v_scale,
                                     c.k_tree, c.k_tree_sc, c.v_tree, c.v_tree_sc,
                                     c.attn_partial, splits, T, W.slot, meta_dev, stream);
        qsa_attention_merge_q4_kernel<<<T * kHeads, 256, 0, stream>>>(
            c.qg, c.attn_partial, c.gated, splits, T, dense.bpack, dense.bscale, W.o.I / 32);
    }
    subprof_end("qsa.attn_split", stream);
    subprof_begin("qsa.out", stream);
    if (!q4)
        q8_linear_launch(W.o, c.gated, T, y_out, dense, stream);
    else
        q8_gemm_launch(W.o, T, dense, y_out, stream);
    subprof_end("qsa.out", stream);
}

void qsa_tree_commit_launch(const QsaCommitDesc& desc, cudaStream_t stream) {
    if (desc.nlayers <= 0 || desc.path.produced <= 0) return;
    if (desc.kv_mode == kQsaKvInt8)
        qsa_tree_commit_kernel<<<desc.nlayers, 128, 0, stream>>>(desc);
    else
        qsa_commit_dispatch(desc, stream);
}

// ===========================================================================
// Phase 5C-2: large-M chunked prefill QSA + tiled Lightning Indexer
// ===========================================================================
namespace {

// Tiled indexer pool scoring: one CTA handles 16 queries (8 warps x 2) and a
// 64-pool chunk; each pooled INT8 key block is loaded into shared memory ONCE
// and reused across all 16 queries (16x global key traffic reduction at 64K+
// context vs the per-token decode scorer). Per-query arithmetic is identical
// to qsa_pool_score_kernel.
__global__ void __launch_bounds__(256) qsa_pool_score_tiled_kernel(
    const float* __restrict__ qidx, const int8_t* __restrict__ idx_pool,
    const uint16_t* __restrict__ idx_scale, float* __restrict__ pool_scores,
    int max_pools, int tb, int batch_off, int pool_base, int n_vis_max,
    const int32_t* __restrict__ pos_dev) {
    __shared__ alignas(16) uint32_t skey[64][32];
    __shared__ float sscale[64][4];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int qbase = blockIdx.y * 16;
    const int pbase = pool_base + int(blockIdx.x) * 64;
    for (int i = tid; i < 64 * 32; i += 256) {
        const int pl = i >> 5;
        const int w = i & 31;
        const int j = pbase + pl;
        uint32_t raw = 0u;
        if (j < n_vis_max) {
            raw = *reinterpret_cast<const uint32_t*>(
                reinterpret_cast<const uint8_t*>(idx_pool) + size_t(j) * 128 + w * 4);
        }
        skey[pl][w] = raw;
    }
    if (tid < 64 * 4) {
        const int pl = tid >> 2;
        const int g = tid & 3;
        const int j = pbase + pl;
        float s = 0.0f;
        if (j < n_vis_max) {
            s = h2f(idx_scale[size_t(j) * 4 + g]);
        }
        sscale[pl][g] = s;
    }
    __syncthreads();
    const int t0 = qbase + warp * 2;
    const int t1 = t0 + 1;
    const bool v0 = t0 < tb;
    const bool v1 = t1 < tb;
    const int pos_base = (*pos_dev) + batch_off;
    const int nvis0 = v0 ? ((pos_base + t0 + 1) >> 2) : 0;
    const int nvis1 = v1 ? ((pos_base + t1 + 1) >> 2) : 0;
    float q0[4][4], q1[4][4];
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        if (v0)
            a = *reinterpret_cast<const float4*>(qidx + size_t(t0) * 512 + h * 128 + lane * 4);
        q0[h][0] = a.x; q0[h][1] = a.y; q0[h][2] = a.z; q0[h][3] = a.w;
        float4 b = make_float4(0.f, 0.f, 0.f, 0.f);
        if (v1)
            b = *reinterpret_cast<const float4*>(qidx + size_t(t1) * 512 + h * 128 + lane * 4);
        q1[h][0] = b.x; q1[h][1] = b.y; q1[h][2] = b.z; q1[h][3] = b.w;
    }
    for (int pl = 0; pl < 64; ++pl) {
        const int j = pbase + pl;
        if (j >= n_vis_max) break;
        const uint32_t raw = skey[pl][lane];
        const float s = sscale[pl][lane >> 3];
        const float f0 = float(static_cast<int8_t>(raw)) * s;
        const float f1 = float(static_cast<int8_t>(raw >> 8)) * s;
        const float f2 = float(static_cast<int8_t>(raw >> 16)) * s;
        const float f3 = float(static_cast<int8_t>(raw >> 24)) * s;
        if (v0 && j < nvis0) {
            float a = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = fmaf(q0[h][0], f0,
                                 fmaf(q0[h][1], f1, fmaf(q0[h][2], f2, q0[h][3] * f3)));
                dot = warp_sum_f(dot);
                a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
            }
            if (lane == 0) pool_scores[size_t(t0) * max_pools + j] = a;
        }
        if (v1 && j < nvis1) {
            float a = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                float dot = fmaf(q1[h][0], f0,
                                 fmaf(q1[h][1], f1, fmaf(q1[h][2], f2, q1[h][3] * f3)));
                dot = warp_sum_f(dot);
                a = fmaf(fmaxf(dot, 0.0f), kIdxScale, a);
            }
            if (lane == 0) pool_scores[size_t(t1) * max_pools + j] = a;
        }
    }
}

// P5C-2C tiled GQA prefill attention (exact FP32, replaces the 1-query/CTA
// 8-warp kernel: p.qsa.attn_split 814 ms over 4K -> ~2xC faster).
// Each warp owns one (token, kv_head, head_half): 4 GQA Q-heads live in
// registers (q[4][8], acc[4][8]) and each lane owns 8 contiguous dims, so every
// K/V cell is loaded + dequantized ONCE per 4 heads. Arithmetic (dot fmaf
// order, warp_sum_f_all, online softmax, acc fmaf, output gate) is bit-
// identical to the validated scalar kernel, so prefill PPL/SHA match the T<=16
// path. Dense path (pos0 + T <= 2048): cells 0..pos0+t are contiguous; CTA =
// (token_pair, kv_head) with 4 warps (2 tokens x 2 head halves) sharing a
// staged raw int8 K/V smem tile (16 cells). Sparse/mixed path: CTA = 2 warps
// (head halves) of one (token, kv_head), single pass over kept_cells with
// fused online softmax + gate (no merge kernel), coalesced loads + prefetch.

__device__ __forceinline__ float qsa_warp_sum_f_all(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ void qsa_load_cell_kv(
    const int8_t* __restrict__ k_pool, const uint16_t* __restrict__ k_scale,
    const int8_t* __restrict__ v_pool, const uint16_t* __restrict__ v_scale,
    int phys, int kv, int lane, uint2& kraw, uint2& vraw, uint16_t& ksc, uint16_t& vsc) {
    const size_t base = size_t(phys) * 512 + kv * 256 + lane * 8;
    kraw = *reinterpret_cast<const uint2*>(k_pool + base);
    vraw = *reinterpret_cast<const uint2*>(v_pool + base);
    const size_t sb = size_t(phys) * 16 + kv * 8 + (lane >> 2);
    ksc = k_scale[sb];
    vsc = v_scale[sb];
}

// Process one cell for all 8 Q-heads of this kv_head (lane owns dims lane*8+0..7).
__device__ __forceinline__ void qsa_process_cell_f32(uint2 kraw, uint2 vraw, uint16_t ksc_u,
                                                     uint16_t vsc_u, const float (&q)[4][8],
                                                     float (&acc)[4][8], float (&m)[4],
                                                     float (&l)[4], int lane) {
    const float ks = h2f(ksc_u);
    const float vs = h2f(vsc_u);
    const float k0 = float(static_cast<int8_t>(kraw.x)) * ks;
    const float k1 = float(static_cast<int8_t>(kraw.x >> 8)) * ks;
    const float k2 = float(static_cast<int8_t>(kraw.x >> 16)) * ks;
    const float k3 = float(static_cast<int8_t>(kraw.x >> 24)) * ks;
    const float k4 = float(static_cast<int8_t>(kraw.y)) * ks;
    const float k5 = float(static_cast<int8_t>(kraw.y >> 8)) * ks;
    const float k6 = float(static_cast<int8_t>(kraw.y >> 16)) * ks;
    const float k7 = float(static_cast<int8_t>(kraw.y >> 24)) * ks;
    const float v0 = float(static_cast<int8_t>(vraw.x)) * vs;
    const float v1 = float(static_cast<int8_t>(vraw.x >> 8)) * vs;
    const float v2 = float(static_cast<int8_t>(vraw.x >> 16)) * vs;
    const float v3 = float(static_cast<int8_t>(vraw.x >> 24)) * vs;
    const float v4 = float(static_cast<int8_t>(vraw.y)) * vs;
    const float v5 = float(static_cast<int8_t>(vraw.y >> 8)) * vs;
    const float v6 = float(static_cast<int8_t>(vraw.y >> 16)) * vs;
    const float v7 = float(static_cast<int8_t>(vraw.y >> 24)) * vs;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = q[h][0] * k0;
        dot = fmaf(q[h][1], k1, dot);
        dot = fmaf(q[h][2], k2, dot);
        dot = fmaf(q[h][3], k3, dot);
        dot = fmaf(q[h][4], k4, dot);
        dot = fmaf(q[h][5], k5, dot);
        dot = fmaf(q[h][6], k6, dot);
        dot = fmaf(q[h][7], k7, dot);
        dot = qsa_warp_sum_f_all(dot);
        const float score = dot * kAttnScale;
        const float mnew = fmaxf(m[h], score);
        const float alpha = __expf(m[h] - mnew);
        const float w = __expf(score - mnew);
        l[h] = fmaf(l[h], alpha, w);
        m[h] = mnew;
        acc[h][0] = fmaf(acc[h][0], alpha, w * v0);
        acc[h][1] = fmaf(acc[h][1], alpha, w * v1);
        acc[h][2] = fmaf(acc[h][2], alpha, w * v2);
        acc[h][3] = fmaf(acc[h][3], alpha, w * v3);
        acc[h][4] = fmaf(acc[h][4], alpha, w * v4);
        acc[h][5] = fmaf(acc[h][5], alpha, w * v5);
        acc[h][6] = fmaf(acc[h][6], alpha, w * v6);
        acc[h][7] = fmaf(acc[h][7], alpha, w * v7);
    }
}

__device__ __forceinline__ void qsa_store_head_out(const float* __restrict__ qg,
                                                   float* __restrict__ gated, int t, int h,
                                                   int lane, const float acc[8], float l) {
    const float inv = l > 0.f ? 1.0f / l : 0.0f;
    const float* gate_src = qg + size_t(t) * 8192 + h * 512 + 256 + lane * 8;
    float* dst = gated + (size_t(t) * kHeads + h) * kD + lane * 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float sig = 1.0f / (1.0f + __expf(-gate_src[k]));
        dst[k] = (acc[k] * inv) * sig;
    }
}

template <bool DENSE>
__global__ void __launch_bounds__(DENSE ? 128 : 64)
qsa_attn_prefill_gqa_kernel(const float* __restrict__ qn,
                            const int32_t* __restrict__ kept_cells,
                            const int32_t* __restrict__ kept_count,
                            const int32_t* __restrict__ pt,
                            const int8_t* __restrict__ k_pool,
                            const uint16_t* __restrict__ k_scale,
                            const int8_t* __restrict__ v_pool,
                            const uint16_t* __restrict__ v_scale,
                            const float* __restrict__ qg, float* __restrict__ gated,
                            int T, int pos0) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kv = blockIdx.y;
    int hbase;
    int t;
    bool t_store = true;
    if constexpr (DENSE) {
        t = blockIdx.x * 2 + (warp >> 1);
        hbase = (warp & 1) * 4;
        t_store = (t < T);
        if (!t_store) t = T - 1;  // odd-T duplicate warp: computed, store masked
    } else {
        t = blockIdx.x;
        hbase = warp * 4;
    }
    // Q in registers: 4 heads x 8 dims (lane owns dims lane*8..lane*8+7).
    float q[4][8];
    {
        const int dbase = lane * 8;
#pragma unroll
        for (int hl = 0; hl < 4; ++hl) {
            const float* qsrc = qn + (size_t(t) * kHeads + (kv * 8 + hbase + hl)) * kD + dbase;
            const float4 qa = *reinterpret_cast<const float4*>(qsrc);
            const float4 qb = *reinterpret_cast<const float4*>(qsrc + 4);
            q[hl][0] = qa.x; q[hl][1] = qa.y; q[hl][2] = qa.z; q[hl][3] = qa.w;
            q[hl][4] = qb.x; q[hl][5] = qb.y; q[hl][6] = qb.z; q[hl][7] = qb.w;
        }
    }
    float acc[4][8];
#pragma unroll
    for (int h = 0; h < 4; ++h)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[h][k] = 0.f;
    float m[4], l[4];
#pragma unroll
    for (int h = 0; h < 4; ++h) { m[h] = -INFINITY; l[h] = 0.f; }

    if constexpr (DENSE) {
        // CTA = (token_pair, kv_head), 128 threads = 2 tokens x 2 head halves; all 4 warps share one staged
        // raw int8 K/V tile (16 cells) in smem.
        __shared__ alignas(16) uint8_t sK[16][256];
        __shared__ alignas(16) uint8_t sV[16][256];
        __shared__ uint16_t sKsc[16][8];
        __shared__ uint16_t sVsc[16][8];
        const int tid = threadIdx.x;  // 0..63
        const int warp = tid >> 5;    // token in pair
        const int p_lo = pos0 + blockIdx.x * 2;
        const int p_hi = (blockIdx.x * 2 + 1 < T) ? (p_lo + 1) : p_lo;
        const int limit = pos0 + t;
        const int n_tiles = (p_hi + 16) >> 4;  // ceil((p_hi+1)/16)
        for (int tile = 0; tile < n_tiles; ++tile) {
            const int base = tile * 16;
            // Stage 16 cells: 64 threads x 8 iterations of 16B chunks (K,V).
            for (int i = tid; i < 16 * 32; i += 128) {
                const int cell = i >> 5;
                const int sub = i & 31;
                const int cid = base + cell;
                uint4 v = make_uint4(0, 0, 0, 0);
                if (cid <= p_hi) {
                    const int phys = (pt[cid >> 7] << 7) + (cid & 127);
                    const size_t off = size_t(phys) * 512 + kv * 256 + (sub & 15) * 16;
                    v = *reinterpret_cast<const uint4*>(
                        (sub < 16 ? k_pool : v_pool) + off);
                }
                *reinterpret_cast<uint4*>(sub < 16 ? &sK[cell][(sub & 15) * 16]
                                                    : &sV[cell][(sub & 15) * 16]) = v;
            }
            if (tid < 16 * 8) {
                const int i = tid;
                const int cell = i >> 3;
                const int g = i & 7;
                const int cid = base + cell;
                uint16_t ka = 0, va = 0;
                if (cid <= p_hi) {
                    const int phys = (pt[cid >> 7] << 7) + (cid & 127);
                    const size_t sb = size_t(phys) * 16 + kv * 8 + g;
                    ka = k_scale[sb];
                    va = v_scale[sb];
                }
                sKsc[cell][g] = ka;
                sVsc[cell][g] = va;
            }
            __syncthreads();
            const int ncell = (p_hi - base + 1 < 16) ? (p_hi - base + 1) : 16;
            for (int ci = 0; ci < ncell; ++ci) {
                const int cid = base + ci;
                if (cid > limit) break;  // warp-uniform causal bound
                const uint2 kraw = *reinterpret_cast<const uint2*>(&sK[ci][lane * 8]);
                const uint2 vraw = *reinterpret_cast<const uint2*>(&sV[ci][lane * 8]);
                const uint16_t ksc = sKsc[ci][lane >> 2];
                const uint16_t vsc = sVsc[ci][lane >> 2];
                qsa_process_cell_f32(kraw, vraw, ksc, vsc, q, acc, m, l, lane);
            }
            __syncthreads();  // protect smem tile before restaging
        }
        if (t_store) {
#pragma unroll
            for (int hl = 0; hl < 4; ++hl)
                qsa_store_head_out(qg, gated, t, kv * 8 + hbase + hl, lane, acc[hl], l[hl]);
        }
    } else {
        // Sparse / mixed: CTA = 2 warps (head halves) for one (token, kv_head);
        // single pass over kept_cells, direct coalesced global loads + prefetch.
        const int count = kept_count[t];
        const int32_t* kc_row = kept_cells + size_t(t) * 2052;
        auto cell_phys = [&](int i) {
            const int cid = kc_row[i];
            return (pt[cid >> 7] << 7) + (cid & 127);
        };
        if (count > 0) {
            uint2 kraw, vraw;
            uint16_t ksc, vsc;
            qsa_load_cell_kv(k_pool, k_scale, v_pool, v_scale, cell_phys(0), kv, lane,
                             kraw, vraw, ksc, vsc);
            for (int i = 0; i < count; ++i) {
                uint2 nkraw = kraw, nvraw = vraw;
                uint16_t nksc = ksc, nvsc = vsc;
                if (i + 1 < count) {
                    qsa_load_cell_kv(k_pool, k_scale, v_pool, v_scale, cell_phys(i + 1), kv,
                                     lane, nkraw, nvraw, nksc, nvsc);
                }
                qsa_process_cell_f32(kraw, vraw, ksc, vsc, q, acc, m, l, lane);
                kraw = nkraw; vraw = nvraw; ksc = nksc; vsc = nvsc;
            }
        }
#pragma unroll
        for (int hl = 0; hl < 4; ++hl)
            qsa_store_head_out(qg, gated, t, kv * 8 + hbase + hl, lane, acc[hl], l[hl]);
    }
}

}  // namespace


static bool qsa_prefill_aux_alloc(QsaContext& c, int max_M, std::string& err) {
    try {
        const int rows = max_M < 64 ? max_M : 64;
        QSA_CUDA_TRY(cudaMalloc(&c.pool_scores_l,
                                size_t(rows) * size_t(c.max_pools) * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.kept_cells_l, size_t(max_M) * 2052 * sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.kept_count_l, size_t(max_M) * sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.sel_pools_l, size_t(max_M) * 512 * sizeof(int32_t)));
        QSA_CUDA_TRY(cudaMalloc(&c.sel_count_l, size_t(max_M) * sizeof(int32_t)));
        c.pool_scores_rows = rows;
        c.owns_aux = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

static void qsa_prefill_aux_free(QsaContext& c) {
    if (c.owns_aux) {
        auto cf = [](auto*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cf(c.pool_scores_l); cf(c.kept_cells_l); cf(c.kept_count_l);
        cf(c.sel_pools_l); cf(c.sel_count_l);
    }
    c.pool_scores_l = nullptr;
    c.kept_cells_l = nullptr;
    c.kept_count_l = nullptr;
    c.sel_pools_l = nullptr;
    c.sel_count_l = nullptr;
    c.pool_scores_rows = 0;
    c.owns_aux = false;
}

bool qsa_prefill_scratch_init(QsaContext& c, int max_M, cudaStream_t stream,
                              std::string& err) {
    (void)stream;
    try {
        if (max_M < 1 || max_M > 512) throw std::runtime_error("max_M out of range");
        QSA_CUDA_TRY(cudaMalloc(&c.qg_l, size_t(max_M) * 8192 * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.kproj_l, size_t(max_M) * kKvDim * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.vproj_l, size_t(max_M) * kKvDim * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.idx_qk_l, size_t(max_M) * 640 * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.qn_l, size_t(max_M) * kHeads * kD * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.qidx_l, size_t(max_M) * kIdxHeads * kIdxDim * sizeof(float)));
        QSA_CUDA_TRY(cudaMalloc(&c.gated_l, size_t(max_M) * 4096 * sizeof(float)));
        if (!qsa_prefill_aux_alloc(c, max_M, err)) throw std::runtime_error(err);
        c.max_M_l = max_M;
        c.owns_l = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        qsa_prefill_scratch_free(c);
        return false;
    }
}

void qsa_prefill_scratch_free(QsaContext& c) {
    if (c.owns_l) {
        auto cf = [](float*& p) {
            if (p) {
                cudaFree(p);
                p = nullptr;
            }
        };
        cf(c.qg_l); cf(c.kproj_l); cf(c.vproj_l); cf(c.idx_qk_l);
        cf(c.qn_l); cf(c.qidx_l); cf(c.gated_l);
    }
    qsa_prefill_aux_free(c);
    c.qg_l = c.kproj_l = c.vproj_l = c.idx_qk_l = nullptr;
    c.qn_l = c.qidx_l = c.gated_l = nullptr;
    c.max_M_l = 0;
    c.owns_l = false;
}

void qsa_prefill_scratch_alias(QsaContext& c, int max_M, float* qg_buf, float* gated_buf,
                               float* rest_buf, float* aux_meta_buf, size_t aux_meta_words,
                               float* pool_buf, size_t pool_words) {
    qsa_prefill_scratch_free(c);
    c.max_M_l = max_M;
    c.owns_l = false;
    c.qg_l = qg_buf;
    c.gated_l = gated_buf;
    c.kproj_l = rest_buf;
    c.vproj_l = rest_buf + size_t(max_M) * 512;
    c.idx_qk_l = rest_buf + size_t(max_M) * (512 + 512);
    c.qn_l = rest_buf + size_t(max_M) * (512 + 512 + 640);
    c.qidx_l = rest_buf + size_t(max_M) * (512 + 512 + 640 + 4096);
    // Zero-allocation alias of select metadata into aux_meta_buf (typically
    // GDN prefill z, unused during QSA layers) and token-tiled pool scores
    // into pool_buf (typically GDN prefill qn).
    const size_t kept_w = size_t(max_M) * 2052;
    const size_t sel_w = size_t(max_M) * 512;
    if (!aux_meta_buf || aux_meta_words < kept_w + sel_w + size_t(max_M) * 2)
        throw std::runtime_error("qsa_prefill_scratch_alias: aux_meta too small");
    if (!pool_buf || c.max_pools <= 0)
        throw std::runtime_error("qsa_prefill_scratch_alias: bad pool buffer");
    int rows = int(pool_words / size_t(c.max_pools));
    if (rows > 64) rows = 64;
    if (rows < 1)
        throw std::runtime_error("qsa_prefill_scratch_alias: pool_buf too small");
    int32_t* base = reinterpret_cast<int32_t*>(aux_meta_buf);
    c.kept_cells_l = base;
    c.sel_pools_l = base + kept_w;
    c.kept_count_l = base + kept_w + sel_w;
    c.sel_count_l = c.kept_count_l + max_M;
    c.pool_scores_l = pool_buf;
    c.pool_scores_rows = rows;
    c.owns_aux = false;
}

void qsa_prefill_scratch_share(QsaContext& dst, const QsaContext& src) {
    qsa_prefill_scratch_free(dst);
    dst.max_M_l = src.max_M_l;
    dst.owns_l = false;
    dst.owns_aux = false;
    dst.qg_l = src.qg_l;
    dst.kproj_l = src.kproj_l;
    dst.vproj_l = src.vproj_l;
    dst.idx_qk_l = src.idx_qk_l;
    dst.qn_l = src.qn_l;
    dst.qidx_l = src.qidx_l;
    dst.gated_l = src.gated_l;
    dst.pool_scores_l = src.pool_scores_l;
    dst.pool_scores_rows = src.pool_scores_rows;
    dst.kept_cells_l = src.kept_cells_l;
    dst.kept_count_l = src.kept_count_l;
    dst.sel_pools_l = src.sel_pools_l;
    dst.sel_count_l = src.sel_count_l;
}

// Phase 13I full-T pool-score cache, kept file-scope so the engine can release
// it before elastic-KV growth (headroom must not be spent on a transient cache).
static float* g_qsa_prefill_big_buf = nullptr;
static int g_qsa_prefill_big_rows = 0;
static int g_qsa_prefill_big_stride = 0;

void qsa_prefill_cache_release() {
    if (g_qsa_prefill_big_buf) {
        cudaFree(g_qsa_prefill_big_buf);
        g_qsa_prefill_big_buf = nullptr;
        g_qsa_prefill_big_rows = 0;
        g_qsa_prefill_big_stride = 0;
    }
}

void qsa_forward_prefill_launch_dev(const QsaLayerGpu& W, const int32_t* page_table,
                                    int pages, const float* x, int T, int pos0,
                                    QsaContext& c, PrefillDenseScratch& dense, float* y_out,
                                    bool compute_pool_scores, cudaStream_t stream) {
    (void)pages;
    static const float kThetaStep = std::pow(1e7f, -2.0f / 64.0f);
    subprof_begin("p.qsa.quant_q", stream);
    q8_quantize_prefill_launch(x, T, 2048, dense, stream);
    subprof_end("p.qsa.quant_q", stream);
    subprof_begin("p.qsa.qkv", stream);
    q8_gemm_prefill_launch(W.q, T, dense, c.qg_l, kPrefillEpiNone, stream);
    q8_gemm_prefill_launch(W.k, T, dense, c.kproj_l, kPrefillEpiNone, stream);
    q8_gemm_prefill_launch(W.v, T, dense, c.vproj_l, kPrefillEpiNone, stream);
    subprof_end("p.qsa.qkv", stream);
    subprof_begin("p.qsa.index_qk", stream);
    f16_linear_prefill_launch(W.index_qk, 640, 2048, x, T, 640, c.idx_qk_l, stream);
    subprof_end("p.qsa.index_qk", stream);
    const bool q4 = c.kv_mode != kQsaKvInt8;
    const int32_t* mp3 = c.mrope_pos3;
    subprof_begin("p.qsa.q_prep", stream);
    if (!q4) {
        if (mp3)
            qsa_q_prepare_kernel<true><<<T * kHeads, 32, 0, stream>>>(
                c.qg_l, W.q_norm_g, c.qn_l, kThetaStep, T, c.pos_dev, mp3, nullptr);
        else
            qsa_q_prepare_kernel<false><<<T * kHeads, 32, 0, stream>>>(
                c.qg_l, W.q_norm_g, c.qn_l, kThetaStep, T, c.pos_dev, nullptr, nullptr);
    } else {
        if (mp3)
            qsa_q_prepare_q4_kernel<true><<<T * kHeads, 32, 0, stream>>>(
                c.qg_l, W.q_norm_g, c.qn_l, kThetaStep, T, c.pos_dev, mp3, nullptr);
        else
            qsa_q_prepare_q4_kernel<false><<<T * kHeads, 32, 0, stream>>>(
                c.qg_l, W.q_norm_g, c.qn_l, kThetaStep, T, c.pos_dev, nullptr, nullptr);
    }
    subprof_end("p.qsa.q_prep", stream);
    subprof_begin("p.qsa.kv_index", stream);
    if (!q4) {
        if (mp3)
            qsa_kv_index_kernel<true, true><<<T * 9, 32, 0, stream>>>(
                c.kproj_l, c.vproj_l, c.idx_qk_l, W.k_norm_g, W.iq_norm_g, W.k_pool,
                W.k_scale, W.v_pool, W.v_scale, c.idx_raw_l, c.idx_raw_sc_l, page_table,
                c.qidx_l, kThetaStep, c.pos_dev, T, mp3, nullptr);
        else
            qsa_kv_index_kernel<true><<<T * 9, 32, 0, stream>>>(
                c.kproj_l, c.vproj_l, c.idx_qk_l, W.k_norm_g, W.iq_norm_g, W.k_pool,
                W.k_scale, W.v_pool, W.v_scale, c.idx_raw_l, c.idx_raw_sc_l, page_table,
                c.qidx_l, kThetaStep, c.pos_dev, T, nullptr, nullptr);
    } else {
        qsa_kv_index_prefill_dispatch(c.kv_mode, c.kproj_l, c.vproj_l, c.idx_qk_l,
                                      W.k_norm_g, W.iq_norm_g, W.k_pool, W.k_scale, W.v_pool,
                                      W.v_scale, c.idx_raw_l, c.idx_raw_sc_l, page_table,
                                      c.qidx_l, kThetaStep, c.pos_dev, T, stream, mp3);
    }
    subprof_end("p.qsa.kv_index", stream);
    subprof_begin("p.qsa.pool_kernel", stream);
    if (!q4) {
        if (mp3)
            qsa_pool_int8_prefill_kernel<true><<<T, 32, 0, stream>>>(
                W.idx_ring, W.idx_ring_sc, c.idx_raw_l, c.idx_raw_sc_l, W.idx_pool,
                W.idx_scale, W.ik_norm_g, kThetaStep, c.pos_dev, pos0, T, mp3);
        else
            qsa_pool_int8_prefill_kernel<false><<<T, 32, 0, stream>>>(
                W.idx_ring, W.idx_ring_sc, c.idx_raw_l, c.idx_raw_sc_l, W.idx_pool,
                W.idx_scale, W.ik_norm_g, kThetaStep, c.pos_dev, pos0, T);
    } else {
        qsa_pool_prefill_dispatch(c.kv_mode, W.idx_ring, W.idx_ring_sc, c.idx_raw_l,
                                  c.idx_raw_sc_l, W.idx_pool, W.idx_scale, W.ik_norm_g,
                                  kThetaStep, c.pos_dev, pos0, T, stream, mp3);
    }
    if (T > 0) {
        const int raw_bytes = int(qsa_kv_idx_raw_bytes(c.kv_mode));
        const int skip = T > kQsaRawRing ? T - kQsaRawRing : 0;
        qsa_ring_save_kernel<<<T - skip, 32, 0, stream>>>(
            c.idx_raw_l, c.idx_raw_sc_l, W.idx_ring, W.idx_ring_sc, pos0, T, raw_bytes, skip);
    }
    subprof_end("p.qsa.pool_kernel", stream);
    // P5C-2B: token-tiled indexer pool-score + select so pool_scores only
    // holds pool_scores_rows tokens (aliased into GDN prefill scratch -> 0
    // extra VRAM); each tile must run score then select before the buffer is
    // reused by the next tile.
    // Prefill optimization (L4): the aliased scratch only fits a small number
    // of rows (<=64), so 512-token sub-slices were split into ~8-14 tiny
    // pool_score/select launches with mostly-idle grids. Allocate a cached
    // partial-row buffer up to a fixed budget that covers a full 512-token
    // QSA call at 256K max_pools (136 MiB -> 543 rows) so each call runs as
    // ONE saturated pool_score launch + ONE select launch. Falls back to the
    // tiled path if VRAM does not leave the elastic headroom + slack intact.
    int tile_rows = c.pool_scores_rows > 0 ? c.pool_scores_rows : T;
    float* pool_scores_buf = c.pool_scores_l;
    if (compute_pool_scores && T > tile_rows && c.max_pools > 0) {
        const size_t row_bytes = size_t(c.max_pools) * sizeof(float);
        const size_t kBigCacheBudget = size_t(136) * 1024 * 1024;
        int want_rows = T;
        if (size_t(T) * row_bytes > kBigCacheBudget) {
            want_rows = int(kBigCacheBudget / row_bytes);
            if (want_rows < 1) want_rows = 1;
        }
        if (want_rows > tile_rows) {
            if (g_qsa_prefill_big_buf != nullptr &&
                (g_qsa_prefill_big_rows < want_rows ||
                 g_qsa_prefill_big_stride != c.max_pools)) {
                cudaFree(g_qsa_prefill_big_buf);
                g_qsa_prefill_big_buf = nullptr;
                g_qsa_prefill_big_rows = 0;
                g_qsa_prefill_big_stride = 0;
            }
            const size_t bytes = size_t(want_rows) * row_bytes;
            if (g_qsa_prefill_big_buf == nullptr) {
                size_t fb = 0, tb = 0;
                const uint64_t need = uint64_t(bytes) + (66ull << 20);
                if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && uint64_t(fb) >= need) {
                    if (cudaMalloc(&g_qsa_prefill_big_buf, bytes) == cudaSuccess) {
                        g_qsa_prefill_big_rows = want_rows;
                        g_qsa_prefill_big_stride = c.max_pools;
                    } else {
                        g_qsa_prefill_big_buf = nullptr;
                    }
                }
            }
            if (g_qsa_prefill_big_buf != nullptr && g_qsa_prefill_big_rows >= 1 &&
                g_qsa_prefill_big_stride == c.max_pools) {
                pool_scores_buf = g_qsa_prefill_big_buf;
                const int spin =
                    g_qsa_prefill_big_rows < T ? g_qsa_prefill_big_rows : T;
                if (spin > tile_rows) tile_rows = spin;
            }
        }
    }
    for (int t0 = 0; t0 < T; t0 += tile_rows) {
        const int tb = (T - t0 < tile_rows) ? (T - t0) : tile_rows;
        if (compute_pool_scores) {
            subprof_begin("p.qsa.pool_score", stream);
            const int nvis_tile = (pos0 + t0 + tb) >> 2;
            const int chunks = (nvis_tile + 63) / 64;
            if (chunks > 0) {
                const dim3 grid(chunks, (tb + 15) / 16);
                if (!q4) {
                    qsa_pool_score_tiled_kernel<<<grid, 256, 0, stream>>>(
                        c.qidx_l + size_t(t0) * 512, W.idx_pool, W.idx_scale,
                        pool_scores_buf, c.max_pools, tb, t0, 0, nvis_tile, c.pos_dev);
                } else {
                    (void)grid;
                    qsa_pool_score_tiled_dispatch(
                        c.kv_mode, c.qidx_l + size_t(t0) * 512, W.idx_pool, W.idx_scale,
                        pool_scores_buf, c.max_pools, tb, t0, 0, nvis_tile, c.pos_dev,
                        stream);
                }
            }
            subprof_end("p.qsa.pool_score", stream);
        }
        subprof_begin("p.qsa.select", stream);
        qsa_select_kernel<<<tb, 512, 0, stream>>>(
            pool_scores_buf, c.sel_pools_l + size_t(t0) * 512,
            c.sel_count_l + t0, c.kept_cells_l + size_t(t0) * 2052,
            c.kept_count_l + t0, c.max_pools, tb, c.pos_dev, t0);
        subprof_end("p.qsa.select", stream);
    }
    // Diagnostic kept-cell probe hook for the prefill path (env-gated; no-op
    // when Q4_PROBE_KV_LRU is unset). Optional Q4_PROBE_MIN_POS samples later
    // slices when the 64-round probe buffer would otherwise cover only the
    // first calls.
    if (c.probe_enabled) {
        static const int probe_min_pos = []() {
            const char* e = std::getenv("Q4_PROBE_MIN_POS");
            return (e && e[0]) ? std::atoi(e) : 0;
        }();
        if (pos0 >= probe_min_pos) {
            const int pT = T < 16 ? T : 16;
            qsa_probe_record_kernel<<<pT, 128, 0, stream>>>(
                W.slot, c.probe_round, c.probe_buf, c.probe_counts, c.probe_cap_rounds,
                c.kept_cells_l, c.kept_count_l, pT);
        }
    }
    subprof_begin("p.qsa.attn_split", stream);
    if (!q4) {
        if (pos0 + T <= 2048) {
            const int pairs = (T + 1) / 2;
            qsa_attn_prefill_gqa_kernel<true><<<dim3(pairs, kKvHeads), 128, 0, stream>>>(
                c.qn_l, nullptr, nullptr, page_table, W.k_pool, W.k_scale, W.v_pool,
                W.v_scale, c.qg_l, c.gated_l, T, pos0);
        } else {
            qsa_attn_prefill_gqa_kernel<false><<<dim3(T, kKvHeads), 64, 0, stream>>>(
                c.qn_l, c.kept_cells_l, c.kept_count_l, page_table, W.k_pool, W.k_scale,
                W.v_pool, W.v_scale, c.qg_l, c.gated_l, T, pos0);
        }
    } else {
        const bool dense = (pos0 + T <= 2048);
        qsa_prefill_gqa_dispatch(c.kv_mode, dense, c.qn_l, c.kept_cells_l, c.kept_count_l,
                                 page_table, W.k_pool, W.k_scale, W.v_pool, W.v_scale,
                                 c.qg_l, c.gated_l, T, pos0, stream);
    }
    subprof_end("p.qsa.attn_split", stream);
    subprof_begin("p.qsa.quant_o", stream);
    q8_quantize_prefill_launch(c.gated_l, T, 4096, dense, stream);
    subprof_end("p.qsa.quant_o", stream);
    subprof_begin("p.qsa.out", stream);
    q8_gemm_prefill_launch(W.o, T, dense, y_out, kPrefillEpiNone, stream);
    subprof_end("p.qsa.out", stream);
}

}  // namespace q4
