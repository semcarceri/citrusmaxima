#include "kernels/cuda/ple_gpu.h"

#include "kernels/cuda/subprof.h"

#include <cuda_fp16.h>
#include <cmath>
#include <stdexcept>

namespace q4 {
namespace {

#define PLE_CUDA_TRY(expr)                                                                   \
    do {                                                                                     \
        cudaError_t ple_err__ = (expr);                                                      \
        if (ple_err__ != cudaSuccess)                                                        \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(ple_err__)); \
    } while (0)

constexpr int kE = 2048;
constexpr int kS = 8192;
constexpr int kHc = 4;
constexpr int kHist = 9;
constexpr float kEps = 1e-6f;

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double block_sum_d(double v, double* sh) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int w = tid >> 5;
    v = warp_sum_d(v);
    if (lane == 0) sh[w] = v;
    __syncthreads();
    if (tid == 0) {
        double s = 0.0;
        for (int i = 0; i < 8; ++i) s += sh[i];
        sh[8] = s;
    }
    __syncthreads();
    const double out = sh[8];
    __syncthreads();
    return out;
}

// RMSNorm kappa [T][8192] per stream with gamma_key (1+w) -> khat [T][4][2048].
__global__ void ple_khat_norm_kernel(const float* __restrict__ kappa,
                                     const float* __restrict__ gamma_key,
                                     float* __restrict__ khat, int T) {
    __shared__ double sh[16];
    const int blk = blockIdx.x;
    const int t = blk / kHc;
    const int s = blk % kHc;
    if (t >= T) return;
    const int tid = threadIdx.x;  // 0..255
    const int i0 = tid * 8;
    const float* src = kappa + size_t(t) * kS + size_t(s) * kE + i0;
    const float4 a0 = *reinterpret_cast<const float4*>(src);
    const float4 a1 = *reinterpret_cast<const float4*>(src + 4);
    const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    double ss = 0.0;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += double(v[k] * v[k]);
    const double total = block_sum_d(ss, sh);
    const float m = float(total / double(kE));
    const float r = 1.0f / sqrtf(m + kEps);
    const float* g = gamma_key + size_t(s) * kE + i0;
    const float4 g0 = *reinterpret_cast<const float4*>(g);
    const float4 g1 = *reinterpret_cast<const float4*>(g + 4);
    float* dst = khat + (size_t(t) * kHc + size_t(s)) * kE + i0;
    *reinterpret_cast<float4*>(dst) =
        make_float4((v[0] * r) * g0.x, (v[1] * r) * g0.y, (v[2] * r) * g0.z, (v[3] * r) * g0.w);
    *reinterpret_cast<float4*>(dst + 4) =
        make_float4((v[4] * r) * g1.x, (v[5] * r) * g1.y, (v[6] * r) * g1.z, (v[7] * r) * g1.w);
}

// For each (t, stream): RMSNorm(h_in) with gamma_query, dot khat in double,
// sigmoid gate, u = val*gate, RMSNorm(u) with gamma_conv -> nvec.
__global__ void ple_apply_prep_kernel(const float* __restrict__ res,
                                      const float* __restrict__ khat,
                                      const float* __restrict__ val,
                                      const float* __restrict__ gamma_query,
                                      const float* __restrict__ gamma_conv,
                                      float* __restrict__ u,
                                      float* __restrict__ nvec, int T) {
    __shared__ double sh[16];
    const int blk = blockIdx.x;
    const int t = blk / kHc;
    const int s = blk % kHc;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const int i0 = tid * 8;
    const float* hsrc = res + size_t(t) * kS + size_t(s) * kE + i0;
    const float4 h0 = *reinterpret_cast<const float4*>(hsrc);
    const float4 h1 = *reinterpret_cast<const float4*>(hsrc + 4);
    const float h[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
    double ss = 0.0;
#pragma unroll
    for (int k = 0; k < 8; ++k) ss += double(h[k] * h[k]);
    const double htot = block_sum_d(ss, sh);
    const float hr = 1.0f / sqrtf(float(htot / double(kE)) + kEps);
    const float* gq = gamma_query + size_t(s) * kE + i0;
    const float4 gq0 = *reinterpret_cast<const float4*>(gq);
    const float4 gq1 = *reinterpret_cast<const float4*>(gq + 4);
    const float qh[8] = {(h[0] * hr) * gq0.x, (h[1] * hr) * gq0.y,
                         (h[2] * hr) * gq0.z, (h[3] * hr) * gq0.w,
                         (h[4] * hr) * gq1.x, (h[5] * hr) * gq1.y,
                         (h[6] * hr) * gq1.z, (h[7] * hr) * gq1.w};
    const float* kp = khat + (size_t(t) * kHc + size_t(s)) * kE + i0;
    const float4 k0 = *reinterpret_cast<const float4*>(kp);
    const float4 k1 = *reinterpret_cast<const float4*>(kp + 4);
    const float kk[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
    double dot = 0.0;
#pragma unroll
    for (int k = 0; k < 8; ++k) dot += double(kk[k] * qh[k]);
    const double dots = block_sum_d(dot, sh);
    const float cE = 0.02209708691207961f;  // 1/sqrt(2048)
    const float a = float(dots) * cE;
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float sm = (a > 0.0f) ? mag : (a < 0.0f ? -mag : 0.0f);
    const float gate = 1.0f / (1.0f + expf(-sm));
    const float* vp = val + size_t(t) * kE + i0;
    const float4 v0 = *reinterpret_cast<const float4*>(vp);
    const float4 v1 = *reinterpret_cast<const float4*>(vp + 4);
    const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    float uv[8];
    double uss = 0.0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        uv[k] = vv[k] * gate;
        uss += double(uv[k] * uv[k]);
    }
    float* udst = u + size_t(t) * kS + size_t(s) * kE + i0;
    *reinterpret_cast<float4*>(udst) = make_float4(uv[0], uv[1], uv[2], uv[3]);
    *reinterpret_cast<float4*>(udst + 4) = make_float4(uv[4], uv[5], uv[6], uv[7]);
    const double utot = block_sum_d(uss, sh);
    const float ur = 1.0f / sqrtf(float(utot / double(kE)) + kEps);
    const float* gc = gamma_conv + size_t(s) * kE + i0;
    const float4 gc0 = *reinterpret_cast<const float4*>(gc);
    const float4 gc1 = *reinterpret_cast<const float4*>(gc + 4);
    float* ndst = nvec + size_t(t) * kS + size_t(s) * kE + i0;
    *reinterpret_cast<float4*>(ndst) =
        make_float4((uv[0] * ur) * gc0.x, (uv[1] * ur) * gc0.y,
                    (uv[2] * ur) * gc0.z, (uv[3] * ur) * gc0.w);
    *reinterpret_cast<float4*>(ndst + 4) =
        make_float4((uv[4] * ur) * gc1.x, (uv[5] * ur) * gc1.y,
                    (uv[6] * ur) * gc1.z, (uv[7] * ur) * gc1.w);
}

// Per-channel gated conv1d + residual + sliding 9-row history update.
__global__ void ple_conv_apply_kernel(const uint16_t* __restrict__ conv_w_f16,
                                      const float* __restrict__ u,
                                      const float* __restrict__ nvec,
                                      float* __restrict__ res_io,
                                      float* __restrict__ hist, int T) {
    const int cch = blockIdx.x * blockDim.x + threadIdx.x;
    if (cch >= kS) return;
    const float w0 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 0]));
    const float w1 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 1]));
    const float w2 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 2]));
    const float w3 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 3]));
    float* hc = hist + size_t(cch) * kHist;
    float h[kHist];
#pragma unroll
    for (int k = 0; k < kHist; ++k) h[k] = hc[k];
    for (int t = 0; t < T; ++t) {
        const float nv = nvec[size_t(t) * kS + cch];
        float y = w0 * h[0] + w1 * h[3];
        y += w2 * h[6];
        y = fmaf(w3, nv, y);
        const float o = y / (1.0f + expf(-y));
        const float hrow = res_io[size_t(t) * kS + cch];
        const float uv = u[size_t(t) * kS + cch];
        res_io[size_t(t) * kS + cch] = hrow + (uv + o);
#pragma unroll
        for (int k = 0; k < kHist - 1; ++k) h[k] = h[k + 1];
        h[kHist - 1] = nv;
    }
#pragma unroll
    for (int k = 0; k < kHist; ++k) hc[k] = h[k];
}

// P5B-2D tree gated conv1d: each node's taps at lags 3/6/9 come from its
// ancestor chain (or the committed 9-row history snapshot); hist is read-only.
__global__ void ple_conv_apply_tree_kernel(const uint16_t* __restrict__ conv_w_f16,
                                           const float* __restrict__ u,
                                           const float* __restrict__ nvec,
                                           float* __restrict__ res_io,
                                           const float* __restrict__ hist,
                                           const TreeMeta* __restrict__ meta, int T) {
    __shared__ int s_anc[16][3];  // ancestor node for lags 3,6,9 or -1 (history)
    if (threadIdx.x < T) {
        const int t = threadIdx.x;
        const int d = int(meta->depth[t]);
        const int lags[3] = {3, 6, 9};
#pragma unroll
        for (int q = 0; q < 3; ++q) {
            const int td = d - lags[q];
            s_anc[t][q] = (td >= 0) ? tree_ancestor_at_depth(meta, t, td) : -1;
        }
    }
    __syncthreads();
    const int cch = blockIdx.x * blockDim.x + threadIdx.x;
    if (cch >= kS) return;
    const float w0 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 0]));
    const float w1 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 1]));
    const float w2 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 2]));
    const float w3 = __half2float(__ushort_as_half(conv_w_f16[size_t(cch) * 4 + 3]));
    const float* hc = hist + size_t(cch) * kHist;
    for (int t = 0; t < T; ++t) {
        const int d = int(meta->depth[t]);
        const float nv = nvec[size_t(t) * kS + cch];
        const int a3 = s_anc[t][0];
        const int a6 = s_anc[t][1];
        const int a9 = s_anc[t][2];
        const int h9_idx = d < 9 ? d : 8;
        const int h6_idx = (3 + d) < 9 ? (3 + d) : 8;
        const int h3_idx = (6 + d) < 9 ? (6 + d) : 8;
        const float v_l9 = (a9 >= 0) ? nvec[size_t(a9) * kS + cch] : hc[h9_idx];
        const float v_l6 = (a6 >= 0) ? nvec[size_t(a6) * kS + cch] : hc[h6_idx];
        const float v_l3 = (a3 >= 0) ? nvec[size_t(a3) * kS + cch] : hc[h3_idx];
        float y = w0 * v_l9 + w1 * v_l6;
        y += w2 * v_l3;
        y = fmaf(w3, nv, y);
        const float o = y / (1.0f + expf(-y));
        const float hrow = res_io[size_t(t) * kS + cch];
        const float uv = u[size_t(t) * kS + cch];
        res_io[size_t(t) * kS + cch] = hrow + (uv + o);
    }
}

// Exact rollback of the 9-row conv history: restore snapshot then replay the
// first `produced` nvec rows (same shift sequence as ple_conv_apply_kernel).
__global__ void ple_hist_rollback_kernel(const float* __restrict__ hist_snap,
                                         const float* __restrict__ nvec_save,
                                         float* __restrict__ hist, int produced) {
    const int cch = blockIdx.x * blockDim.x + threadIdx.x;
    if (cch >= kS) return;
    float h[kHist];
    const float* src = hist_snap + size_t(cch) * kHist;
#pragma unroll
    for (int k = 0; k < kHist; ++k) h[k] = src[k];
    for (int t = 0; t < produced; ++t) {
        const float nv = nvec_save[size_t(t) * kS + cch];
#pragma unroll
        for (int k = 0; k < kHist - 1; ++k) h[k] = h[k + 1];
        h[kHist - 1] = nv;
    }
    float* dst = hist + size_t(cch) * kHist;
#pragma unroll
    for (int k = 0; k < kHist; ++k) dst[k] = h[k];
}

// P5B-2D tree rollback: replay the winning path's nvec rows (indexed by
// path.node) into the snapshot history so the result is bit-exact.
__global__ void ple_hist_rollback_tree_kernel(const float* __restrict__ hist_snap,
                                              const float* __restrict__ nvec_rows,
                                              float* __restrict__ hist,
                                              RollbackPath path) {
    const int cch = blockIdx.x * blockDim.x + threadIdx.x;
    if (cch >= kS) return;
    float h[kHist];
    const float* src = hist_snap + size_t(cch) * kHist;
#pragma unroll
    for (int k = 0; k < kHist; ++k) h[k] = src[k];
    for (int i = 0; i < path.produced; ++i) {
        const int nd = path.node[i];
        const float nv = nvec_rows[size_t(nd) * kS + cch];
#pragma unroll
        for (int k = 0; k < kHist - 1; ++k) h[k] = h[k + 1];
        h[kHist - 1] = nv;
    }
    float* dst = hist + size_t(cch) * kHist;
#pragma unroll
    for (int k = 0; k < kHist; ++k) dst[k] = h[k];
}

}  // namespace

bool ple_gpu_context_init(PleGpuContext& c, int Tmax, cudaStream_t stream, std::string& err) {
    (void)stream;
    try {
        c = PleGpuContext{};
        c.Tmax = Tmax;
        PLE_CUDA_TRY(cudaMalloc(&c.z, size_t(Tmax) * kE * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.kappa, size_t(Tmax) * kS * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.val, size_t(Tmax) * kE * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.khat, size_t(Tmax) * kHc * kE * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.u, size_t(Tmax) * kS * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.nvec, size_t(Tmax) * kS * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.hist, size_t(kS) * kHist * sizeof(float)));
        PLE_CUDA_TRY(cudaMemset(c.hist, 0, size_t(kS) * kHist * sizeof(float)));
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        ple_gpu_context_free(c);
        return false;
    }
}

void ple_gpu_context_free(PleGpuContext& c) {
    auto cf = [](float*& p) {
        if (p) {
            cudaFree(p);
            p = nullptr;
        }
    };
    cf(c.z); cf(c.kappa); cf(c.val); cf(c.khat); cf(c.u); cf(c.nvec); cf(c.hist);
    cf(c.z_l); cf(c.kappa_l); cf(c.val_l);
    c = PleGpuContext{};
}

void ple_gpu_reset(PleGpuContext& c, cudaStream_t stream) {
    if (!c.hist) return;
    PLE_CUDA_TRY(cudaMemsetAsync(c.hist, 0, size_t(kS) * kHist * sizeof(float), stream));
}

void ple_gpu_forward_launch(const Qwen4Gpu& g, PleGpuContext& pc, const float* z_dev,
                            float* res_io, int T, const DenseScratch& dense,
                            cudaStream_t stream) {
    // Projections: quantize z once, then key [8192][2048] and value [2048][2048].
    q8_quantize_launch(z_dev, T, kE, dense, stream);
    q8_gemm_launch(g.ple_key, T, dense, pc.kappa, stream);
    q8_gemm_launch(g.ple_value, T, dense, pc.val, stream);
    ple_khat_norm_kernel<<<T * kHc, 256, 0, stream>>>(pc.kappa, g.ple_norm_key, pc.khat, T);
    ple_apply_prep_kernel<<<T * kHc, 256, 0, stream>>>(
        res_io, pc.khat, pc.val, g.ple_norm_query, g.ple_norm_conv, pc.u, pc.nvec, T);
    ple_conv_apply_kernel<<<(kS + 255) / 256, 256, 0, stream>>>(
        g.ple_conv, pc.u, pc.nvec, res_io, pc.hist, T);
}

void ple_gpu_snapshot_hist(const PleGpuContext& c, float* hist_snap, cudaStream_t stream) {
    if (!c.hist || !hist_snap) return;
    PLE_CUDA_TRY(cudaMemcpyAsync(hist_snap, c.hist, size_t(kS) * kHist * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
}

void ple_gpu_save_nvec(const PleGpuContext& c, int T, float* nvec_save, cudaStream_t stream) {
    if (!c.nvec || !nvec_save || T <= 0) return;
    PLE_CUDA_TRY(cudaMemcpyAsync(nvec_save, c.nvec, size_t(T) * kS * sizeof(float),
                                 cudaMemcpyDeviceToDevice, stream));
}

void ple_gpu_rollback_hist_launch(PleGpuContext& c, const float* hist_snap,
                                  const float* nvec_save, int produced, cudaStream_t stream) {
    if (!c.hist) return;
    ple_hist_rollback_kernel<<<(kS + 255) / 256, 256, 0, stream>>>(
        hist_snap, nvec_save, c.hist, produced);
}

void ple_gpu_forward_launch_tree(const Qwen4Gpu& g, PleGpuContext& pc, const float* z_dev,
                                 float* res_io, int T, const DenseScratch& dense,
                                 const TreeMeta* meta_dev, cudaStream_t stream) {
    q8_quantize_launch(z_dev, T, kE, dense, stream);
    q8_gemm_launch(g.ple_key, T, dense, pc.kappa, stream);
    q8_gemm_launch(g.ple_value, T, dense, pc.val, stream);
    ple_khat_norm_kernel<<<T * kHc, 256, 0, stream>>>(pc.kappa, g.ple_norm_key, pc.khat, T);
    ple_apply_prep_kernel<<<T * kHc, 256, 0, stream>>>(
        res_io, pc.khat, pc.val, g.ple_norm_query, g.ple_norm_conv, pc.u, pc.nvec, T);
    ple_conv_apply_tree_kernel<<<(kS + 255) / 256, 256, 0, stream>>>(
        g.ple_conv, pc.u, pc.nvec, res_io, pc.hist, meta_dev, T);
}

void ple_gpu_rollback_hist_tree_launch(PleGpuContext& c, const float* hist_snap,
                                       const float* nvec_rows, const RollbackPath& path,
                                       cudaStream_t stream) {
    if (!c.hist) return;
    ple_hist_rollback_tree_kernel<<<(kS + 255) / 256, 256, 0, stream>>>(
        hist_snap, nvec_rows, c.hist, path);
}

// ===========================================================================
// Phase 5C-2: large-M chunked prefill PLE Engram path
// ===========================================================================
bool ple_gpu_prefill_init(PleGpuContext& c, int max_M, cudaStream_t stream,
                          std::string& err) {
    (void)stream;
    try {
        if (c.z_l || c.kappa_l || c.val_l) {
            err = "ple_gpu_prefill_init: already initialized";
            return false;
        }
        if (max_M < 1 || max_M > 512) throw std::runtime_error("max_M out of range");
        c.max_M_l = max_M;
        PLE_CUDA_TRY(cudaMalloc(&c.z_l, size_t(max_M) * kE * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.kappa_l, size_t(max_M) * kS * sizeof(float)));
        PLE_CUDA_TRY(cudaMalloc(&c.val_l, size_t(max_M) * kE * sizeof(float)));
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        if (c.z_l) { cudaFree(c.z_l); c.z_l = nullptr; }
        if (c.kappa_l) { cudaFree(c.kappa_l); c.kappa_l = nullptr; }
        if (c.val_l) { cudaFree(c.val_l); c.val_l = nullptr; }
        c.max_M_l = 0;
        return false;
    }
}

void ple_gpu_forward_prefill_launch(const Qwen4Gpu& g, PleGpuContext& pc,
                                    const float* z_dev, float* res_io, int M,
                                    PrefillDenseScratch& dense, cudaStream_t stream) {
    subprof_begin("p.ple.quant", stream);
    q8_quantize_prefill_launch(z_dev, M, kE, dense, stream);
    subprof_end("p.ple.quant", stream);
    subprof_begin("p.ple.kv", stream);
    q8_gemm_prefill_launch(g.ple_key, M, dense, pc.kappa_l, kPrefillEpiNone, stream);
    q8_gemm_prefill_launch(g.ple_value, M, dense, pc.val_l, kPrefillEpiNone, stream);
    subprof_end("p.ple.kv", stream);
    // Elementwise stages + sequential conv history run in batches of 16 tokens
    // using the existing T<=16 staging buffers (bit-exact token-order update).
    subprof_begin("p.ple.elem", stream);
    for (int t0 = 0; t0 < M; t0 += 16) {
        const int tb = (M - t0 < 16) ? (M - t0) : 16;
        ple_khat_norm_kernel<<<tb * kHc, 256, 0, stream>>>(
            pc.kappa_l + size_t(t0) * kS, g.ple_norm_key, pc.khat, tb);
        ple_apply_prep_kernel<<<tb * kHc, 256, 0, stream>>>(
            res_io + size_t(t0) * kS, pc.khat, pc.val_l + size_t(t0) * kE,
            g.ple_norm_query, g.ple_norm_conv, pc.u, pc.nvec, tb);
        ple_conv_apply_kernel<<<(kS + 255) / 256, 256, 0, stream>>>(
            g.ple_conv, pc.u, pc.nvec, res_io + size_t(t0) * kS, pc.hist, tb);
    }
    subprof_end("p.ple.elem", stream);
}

}  // namespace q4
