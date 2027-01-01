// Fast exact GDN core for Mistral 5 Nano (NemoChonk 95B-A7B, 24 heads,
// kKD=128, kVD=64, kR=3, 32 GDN layers).
//
// Drop-in replacement for m5_gpu.cu's gdn_core_batch_kernel:
//   m5::fast::gdn_core_batch(Sbase, q_b, k_b, v_b, conv_w, hist, gate_b,
//                            alpha_b, beta_b, ssm_a, ssm_dt, norm_w, orecur_b,
//                            M, state_ckpt_base, hist_ckpt_base, state_stride,
//                            hist_stride, eps)
// One 512-thread block per head (grid=24), processes M tokens sequentially.
// State rows are owned per warp and kept in registers across tokens (no
// shared-memory state traffic), conv+SiLU history is fused once per token,
// beta/gate SiLU are precomputed once per token in shared memory, and the
// three sequential Householder updates per row are fused in registers with
// no inter-update __syncthreads.  Arithmetic order is identical to the
// reference kernel, so outputs/state/checkpoints are bit-exact.
#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cmath>

namespace m5 {
namespace fast {
namespace gdn {

constexpr int kNG = 24;
constexpr int kKD = 128;
constexpr int kVD = 64;
constexpr int kR = 3;
constexpr int kQDim = kNG * kKD;                 // 3072
constexpr int kKDim = kNG * kR * kKD;            // 9216
constexpr int kVDim = kNG * kR * kVD;            // 4608
constexpr int kGDim = kNG * kVD;                 // 1536
constexpr int kConvCh = kQDim + kKDim + kVDim;   // 16896

__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ double block_sum_d(double v, double* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        const int nw = blockDim.x >> 5;
        for (int w = 0; w < nw; ++w) t += sh[w];
        sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

template <int THREADS>
__global__ void __launch_bounds__(THREADS) gdn_core_batch_kernel(
    float* __restrict__ Sbase, const float* __restrict__ q_b,
    const float* __restrict__ k_b, const float* __restrict__ v_b,
    const float* __restrict__ conv_w, float* __restrict__ hist,
    const float* __restrict__ gate_b, const float* __restrict__ alpha_b,
    const float* __restrict__ beta_b, const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt, const float* __restrict__ norm_w,
    float* __restrict__ orecur_b, int M, float* __restrict__ state_ckpt_base,
    float* __restrict__ hist_ckpt_base, size_t state_stride,
    size_t hist_stride, float eps) {
    constexpr int NW = THREADS / 32;
    constexpr int ROWS = (kVD + NW - 1) / NW;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ __align__(16) float sq[kKD];
    __shared__ __align__(16) float skv[kR * kKD];
    __shared__ __align__(16) float svv[kR * kVD];
    __shared__ float so[kVD];
    __shared__ float sdec;
    __shared__ float sbt[kR];
    __shared__ float ssil[kVD];
    __shared__ double shd[NW];
    constexpr int kHeadCh = kKD + kR * kKD + kR * kVD;
    float* Sg = Sbase + size_t(h) * (kVD * kKD);
    float4 st[ROWS];
    int jrow[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int j = warp + r * NW;
        jrow[r] = j;
        st[r] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (j < kVD)
            st[r] = *reinterpret_cast<const float4*>(Sg + size_t(j) * kKD + lane * 4);
    }
    const float out_scale = 1.0f / sqrtf(float(kKD));
    for (int t = 0; t < M; ++t) {
        const float* q = q_b + size_t(t) * kQDim;
        const float* k = k_b + size_t(t) * kKDim;
        const float* v = v_b + size_t(t) * kVDim;
        const float* gate = gate_b + size_t(t) * kGDim;
        const float* alpha = alpha_b + size_t(t) * kNG;
        const float* beta = beta_b + size_t(t) * kNG * kR;
        float* orecur = orecur_b + size_t(t) * kGDim;
        if (tid == 0) {
            const float x = alpha[h] + ssm_dt[h];
            const float sp = x > 20.f ? x : (x < -20.f ? expf(x) : log1pf(expf(x)));
            sdec = expf(ssm_a[h] * sp);
        }
        if (tid < kR) {
            const float bval = beta[size_t(tid * kNG + h)];
            sbt[tid] = 1.0f / (1.0f + expf(-bval));
        }
        if (tid < kVD) {
            const float g = gate[h * kVD + tid];
            ssil[tid] = g / (1.0f + expf(-g));
        }
        for (int idx = tid; idx < kHeadCh; idx += THREADS) {
            int gch;
            float cur;
            float* dst;
            if (idx < kKD) {
                gch = h * kKD + idx;
                cur = q[gch];
                dst = &sq[idx];
            } else if (idx < kKD + kR * kKD) {
                const int r = idx - kKD;
                const int u = r / kKD;
                const int d = r - u * kKD;
                const int krow = (u * kNG + h) * kKD + d;
                gch = kQDim + krow;
                cur = k[krow];
                dst = &skv[r];
            } else {
                const int r = idx - kKD - kR * kKD;
                const int u = r / kVD;
                const int d = r - u * kVD;
                const int vrow = (u * kNG + h) * kVD + d;
                gch = kQDim + kKDim + vrow;
                cur = v[vrow];
                dst = &svv[r];
            }
            const float4 w = *reinterpret_cast<const float4*>(conv_w + size_t(gch) * 4);
            const float h0 = hist[gch];
            const float h1 = hist[kConvCh + gch];
            const float h2 = hist[2 * kConvCh + gch];
            const float acc = w.x * h0 + w.y * h1 + w.z * h2 + w.w * cur;
            *dst = acc / (1.0f + expf(-acc));
            hist[gch] = h1;
            hist[kConvCh + gch] = h2;
            hist[2 * kConvCh + gch] = cur;
            if (hist_ckpt_base && t + 1 < M) {
                float* hc = hist_ckpt_base + size_t(t + 1) * hist_stride;
                hc[gch] = h1;
                hc[kConvCh + gch] = h2;
                hc[2 * kConvCh + gch] = cur;
            }
        }
        __syncthreads();
        if (warp < 4) {
            float* base = (warp == 0) ? sq : (skv + (warp - 1) * kKD);
            double ss = 0.0;
            const int d0 = lane * 4;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x = base[d0 + i];
                ss += double(x) * double(x);
            }
            for (int off = 16; off > 0; off >>= 1)
                ss += __shfl_xor_sync(0xffffffffu, ss, off);
            const float inv = 1.0f / sqrtf(float(ss) + 1e-6f);
#pragma unroll
            for (int i = 0; i < 4; ++i) base[d0 + i] *= inv;
        }
        const float dec = sdec;
        __syncthreads();
        const float4 qv = *reinterpret_cast<const float4*>(sq + lane * 4);
        float4 kv[kR];
#pragma unroll
        for (int u = 0; u < kR; ++u)
            kv[u] = *reinterpret_cast<const float4*>(skv + u * kKD + lane * 4);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int j = jrow[r];
            if (j >= kVD) continue;
            float4 s = st[r];
            s.x *= dec;
            s.y *= dec;
            s.z *= dec;
            s.w *= dec;
#pragma unroll
            for (int u = 0; u < kR; ++u) {
                const float4 k0 = kv[u];
                float dot = s.x * k0.x + s.y * k0.y + s.z * k0.z + s.w * k0.w;
                dot = warp_sum_f(dot);
                const float delta = (svv[u * kVD + j] - dot) * sbt[u];
                s.x += delta * k0.x;
                s.y += delta * k0.y;
                s.z += delta * k0.z;
                s.w += delta * k0.w;
            }
            st[r] = s;
            float dot = s.x * qv.x + s.y * qv.y + s.z * qv.z + s.w * qv.w;
            dot = warp_sum_f(dot);
            if (lane == 0) so[j] = dot * out_scale * ssil[j];
            if (state_ckpt_base && t + 1 < M) {
                float* dst = state_ckpt_base + size_t(t + 1) * state_stride +
                             size_t(h) * (kVD * kKD);
                *reinterpret_cast<float4*>(dst + size_t(j) * kKD + lane * 4) = s;
            }
        }
        __syncthreads();
        double ss = (tid < kVD) ? double(so[tid]) * double(so[tid]) : 0.0;
        const double total = block_sum_d(ss, shd);
        if (tid < kVD) {
            const float inv = 1.0f / sqrtf(float(total / double(kVD)) + eps);
            orecur[h * kVD + tid] = so[tid] * inv * norm_w[h * kVD + tid];
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int j = jrow[r];
        if (j < kVD)
            *reinterpret_cast<float4*>(Sg + size_t(j) * kKD + lane * 4) = st[r];
    }
}

inline void gdn_core_batch(float* Sbase, const float* q_b, const float* k_b,
                           const float* v_b, const float* conv_w, float* hist,
                           const float* gate_b, const float* alpha_b,
                           const float* beta_b, const float* ssm_a,
                           const float* ssm_dt, const float* norm_w,
                           float* orecur_b, int M, float* state_ckpt_base,
                           float* hist_ckpt_base, size_t state_stride,
                           size_t hist_stride, float eps, cudaStream_t stream = 0) {
    if (M <= 0) return;
    gdn_core_batch_kernel<512><<<kNG, 512, 0, stream>>>(
        Sbase, q_b, k_b, v_b, conv_w, hist, gate_b, alpha_b, beta_b, ssm_a, ssm_dt,
        norm_w, orecur_b, M, state_ckpt_base, hist_ckpt_base, state_stride,
        hist_stride, eps);
}

}  // namespace gdn
}  // namespace fast
}  // namespace m5
