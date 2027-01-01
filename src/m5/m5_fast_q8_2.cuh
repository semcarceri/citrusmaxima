#pragma once
// Residual two-level q8 ("q8_2") activation quantization for high-accuracy
// dp4a decode.  Each 32-element block is represented as x ~= d1*q1 + d2*q2
// with two signed int8 vectors: d1 = amax/127, q1 = rn(x/d1); r = x - d1*q1,
// d2 = max|r|/127, q2 = rn(r/d2).  Effective activation precision ~16 bits
// (error <= d1/(2*127^2)), ~100x below single q8_1, while keeping the exact
// same 2 memory instructions per token/chunk in the Q4T kernels: one uint4
// (q1[8], q2[8] lane-major) and one broadcast float4 (d1, d2, sum_x, pad).
#include "m5/m5_fast_q8_1.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace m5 {
namespace fast {
namespace q81 {

__device__ __forceinline__ uint32_t pack4_s8(int q0, int q1, int q2, int q3) {
    return (uint32_t(uint8_t(int8_t(q0)))) |
           (uint32_t(uint8_t(int8_t(q1))) << 8) |
           (uint32_t(uint8_t(int8_t(q2))) << 16) |
           (uint32_t(uint8_t(int8_t(q3))) << 24);
}

__device__ __forceinline__ int q82_round7(float v, float inv) {
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

// One warp per 256-element chunk of one row; each lane owns 8 elements
// (4 lanes = one 32-element block).  Output layout:
//   q[row][chunk][lane][16B] = q1 bytes[8] then q2 bytes[8], row stride 2*K
//   ds[row][chunk*8 + block][float4] = {d1, d2, sum_x, 0}, row stride K/32
template <bool CLAMP>
__global__ void __launch_bounds__(64) quantize_q8_2_kernel(
    const float* __restrict__ x, int64_t K, int rows, uint8_t* __restrict__ q,
    float4* __restrict__ ds) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nb = int(K >> 8);
    const int wid = int(blockIdx.x) * 2 + warp;
    const int total = rows * nb;
    if (wid >= total) return;
    const int row = wid / nb;
    const int c = wid - row * nb;
    const float* xp = x + size_t(row) * size_t(K) + size_t(c) * 256 + lane * 8;
    float v[8];
    {
        const float4 a = *reinterpret_cast<const float4*>(xp);
        const float4 b = *reinterpret_cast<const float4*>(xp + 4);
        v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
        v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
    }
    if constexpr (CLAMP) {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = cu::clamp_relu2_scalar(v[i]);
    }
    float amax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
    // Reduce across the 4 lanes sharing this 32-element block (xor 1, 2).
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    const float d1 = amax * (1.0f / 127.0f);
    const float inv1 = (d1 > 0.f) ? (1.0f / d1) : 0.f;
    int q1[8];
    float r[8];
    float rmax = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q1[i] = q82_round7(v[i], inv1);
        r[i] = fmaf(-d1, float(q1[i]), v[i]);
        rmax = fmaxf(rmax, fabsf(r[i]));
    }
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));
    const float d2 = rmax * (1.0f / 127.0f);
    const float inv2 = (d2 > 0.f) ? (1.0f / d2) : 0.f;
    int q2[8];
    float lsum = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q2[i] = q82_round7(r[i], inv2);
        lsum += fmaf(d2, float(q2[i]), d1 * float(q1[i]));
    }
    // Block sum of reconstructed x (4 lanes per block).
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    uint8_t* qp = q + size_t(row) * size_t(2 * K) + size_t(c) * 512 + lane * 16;
    *reinterpret_cast<uint4*>(qp) = make_uint4(
        pack4_s8(q1[0], q1[1], q1[2], q1[3]), pack4_s8(q1[4], q1[5], q1[6], q1[7]),
        pack4_s8(q2[0], q2[1], q2[2], q2[3]), pack4_s8(q2[4], q2[5], q2[6], q2[7]));
    if ((lane & 3) == 0) {
        const int sb = lane >> 2;
        ds[size_t(row) * size_t(K >> 5) + size_t(c) * 8 + sb] =
            make_float4(d1, d2, lsum, 0.f);
    }
}

inline void quantize_q8_2(const float* x, int rows, int64_t K, uint8_t* q, float4* ds,
                          bool clamp_act = false, cudaStream_t stream = 0) {
    if (rows <= 0) return;
    if ((K & 255) != 0) throw std::runtime_error("quantize_q8_2: K % 256 != 0");
    const int total = rows * int(K >> 8);
    const int blocks = (total + 1) / 2;
    if (clamp_act)
        quantize_q8_2_kernel<true><<<blocks, 64, 0, stream>>>(x, K, rows, q, ds);
    else
        quantize_q8_2_kernel<false><<<blocks, 64, 0, stream>>>(x, K, rows, q, ds);
}

// Accumulate one weight row x one token for lane's 8 elements:
//   dot = s0 * (d1*dp4a(w,q1) + d2*dp4a(w,q2)) - s1 * sum_x / 4
// qv = {q1[0..3], q1[4..7], q2[0..3], q2[4..7]} as 4 packed int8 words.
// dv = {d1, d2, sum_x, 0}.
template <int TYPE>
__device__ __forceinline__ void q82_acc(float& acc, uint32_t w0, uint32_t w1, float s0,
                                        float s1, uint4 qv, float4 dv) {
    const int di1 = dp4a_u32(w0, qv.x, dp4a_u32(w1, qv.y, 0));
    const int di2 = dp4a_u32(w0, qv.z, dp4a_u32(w1, qv.w, 0));
    const float xd = fmaf(dv.y, float(di2), dv.x * float(di1));
    if constexpr (TYPE == T_Q4_K) {
        acc = fmaf(s0, xd, acc - s1 * (0.25f * dv.z));
    } else {
        (void)s1;
        acc = fmaf(s0, xd, acc);
    }
}

}  // namespace q81
}  // namespace fast
}  // namespace m5
