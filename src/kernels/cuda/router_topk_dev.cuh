#pragma once
// P5K-1A / P7C-5A: 1-warp-per-token router top-8 over 257 logits, shared
// between the standalone decode kernel (dense_ops.cu) and the fused
// router-topk + MoE schedule bucketize kernel (moe_exl3.cu). Softmax
// arithmetic is bit-identical to the old 256-thread kernel: each lane owns 8
// strided columns (lane + 32*k); the 8 warp butterfly sums reproduce the old
// per-warp sums (same tree/order), summed sequentially in warp order 0..7,
// then inv = 1/s and p = e * inv. Selection uses 64-bit branchless keys
// (prob bits << 32 | ~idx, ties -> lower idx), a local Batcher odd-even merge
// sort per lane and 8 rounds of warp max-pop. Caller supplies a full warp
// (lane 0..31) and the target token index `t`.
#include <cstdint>
#include <cuda_runtime.h>

namespace q4 {

__device__ __forceinline__ void router_topk_warp_impl(
    const float* __restrict__ logits, int t, int stride,
    const int16_t* __restrict__ hot_map, const int16_t* __restrict__ cold_map,
    int32_t* __restrict__ top_ids, float* __restrict__ top_weights,
    int16_t* __restrict__ route_hot_slot, int16_t* __restrict__ route_cold_slot,
    int16_t* __restrict__ route_ids_out, int lane) {
    const float* row = logits + size_t(t) * size_t(stride);
    float e[8];
    float lmax = -INFINITY;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int col = lane + 32 * k;
        const float v = row[col];
        e[k] = v;
        lmax = fmaxf(lmax, v);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        lmax = fmaxf(lmax, __shfl_xor_sync(0xffffffffu, lmax, off));
    // expf
#pragma unroll
    for (int k = 0; k < 8; ++k) e[k] = expf(e[k] - lmax);
    // Bit-exact sum: 8 independent warp butterfly sums (each matches the old
    // per-warp sum), then sequential sum in warp order 0..7.
    float wsum[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) wsum[k] = e[k];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k)
            wsum[k] += __shfl_xor_sync(0xffffffffu, wsum[k], off);
    }
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) s += wsum[k];
    const float inv = 1.0f / s;
    uint64_t key[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int col = lane + 32 * k;
        const float p = e[k] * inv;
        const uint32_t u = __float_as_uint(p);  // p >= 0
        key[k] = (uint64_t(u) << 32) | uint64_t(0xFFFFFFFFu - uint32_t(col));
    }
    // Local descending Batcher odd-even merge sort network for 8 keys
    // (19 comparators; verified over all 8! permutations).
#define CMPX(a, b) do { uint64_t hi_ = (a) > (b) ? (a) : (b); uint64_t lo_ = (a) > (b) ? (b) : (a); (a) = hi_; (b) = lo_; } while (0)
    CMPX(key[0], key[1]); CMPX(key[2], key[3]); CMPX(key[4], key[5]); CMPX(key[6], key[7]);
    CMPX(key[0], key[2]); CMPX(key[1], key[3]); CMPX(key[4], key[6]); CMPX(key[5], key[7]);
    CMPX(key[1], key[2]); CMPX(key[5], key[6]);
    CMPX(key[0], key[4]); CMPX(key[1], key[5]); CMPX(key[2], key[6]); CMPX(key[3], key[7]);
    CMPX(key[2], key[4]); CMPX(key[3], key[5]);
    CMPX(key[1], key[2]); CMPX(key[3], key[4]); CMPX(key[5], key[6]);
#undef CMPX
    uint64_t outc[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        uint64_t best = key[0];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            uint32_t lo = uint32_t(best);
            uint32_t hi = uint32_t(best >> 32);
            lo = __shfl_xor_sync(0xffffffffu, lo, off);
            hi = __shfl_xor_sync(0xffffffffu, hi, off);
            const uint64_t o = (uint64_t(hi) << 32) | lo;
            if (o > best) best = o;
        }
        outc[r] = best;
        const bool win = (key[0] == best);
        key[0] = win ? key[1] : key[0];
        key[1] = win ? key[2] : key[1];
        key[2] = win ? key[3] : key[2];
        key[3] = win ? key[4] : key[3];
        key[4] = win ? key[5] : key[4];
        key[5] = win ? key[6] : key[5];
        key[6] = win ? key[7] : key[6];
        key[7] = win ? 0ull : key[7];
    }
    if (lane == 0) {
        float outv[8];
        int outi[8];
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            outv[r] = __uint_as_float(uint32_t(outc[r] >> 32));
            outi[r] = int(0xFFFFFFFFu - uint32_t(outc[r]));
            sum += outv[r];
        }
        float S = sum;
        if (S < 6.103515625e-5f) S = 6.103515625e-5f;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int id = outi[r];
            top_ids[size_t(t) * 8 + r] = id;
            top_weights[size_t(t) * 8 + r] = outv[r] / S;
            if (route_ids_out) route_ids_out[size_t(t) * 8 + r] = int16_t(id);
            if (route_hot_slot)
                route_hot_slot[size_t(t) * 8 + r] = hot_map ? hot_map[id] : int16_t(-1);
            if (route_cold_slot)
                route_cold_slot[size_t(t) * 8 + r] = cold_map ? cold_map[id] : int16_t(-1);
        }
    }
}

}  // namespace q4
