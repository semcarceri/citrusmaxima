// Phase 5E-1B-i: standalone self-contained Qwen4 MTP drafter GPU module (sm_86).
// See src/runtime/mtp_drafter.h for the interface contract.
#include "runtime/mtp_drafter.h"
#include "kernels/cuda/qsa.h"

#include "common/half.h"
#include "memory/vram_planner.h"
#include "reference/exl3_ref.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace q4 {
namespace {

#define MTP_CUDA_TRY(expr)                                                                 \
    do {                                                                                  \
        cudaError_t mtp_err__ = (expr);                                                   \
        if (mtp_err__ != cudaSuccess)                                                     \
            throw std::runtime_error(std::string(#expr " failed: ") +                     \
                                     cudaGetErrorString(mtp_err__));                      \
    } while (0)

constexpr int kMtpHeads = 16;
constexpr int kMtpKvHeads = 2;
constexpr int kMtpHeadDim = 256;
constexpr int kMtpKvDim = 512;
constexpr int kMtpIdxDim = 128;
constexpr int kMtpPage = 128;
constexpr int kMtpMaxSelPools = 512;  // 2048 cells / 4
constexpr int kMtpColdLayer = 40;
constexpr int kMtpColdExperts = 256;

inline float bf16_to_float(uint16_t bits) {
    uint32_t u = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

__device__ __forceinline__ float mtp_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void mtp_set_pos_kernel(int32_t* pos_dev, int pos) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *pos_dev = pos;
}

// RMSNorm_2048 of one target embed row (F16) with gamma = 1 + w (f32).
// Token id source: *tok_id_dev when non-null (device-chained decode),
// else tok_ids[m] when scalar_id == 0, else host scalar tok_id.
__global__ void __launch_bounds__(256) mtp_embed_rmsnorm_kernel(
    const uint16_t* __restrict__ embed, const uint32_t* __restrict__ tok_ids,
    uint32_t tok_id, int scalar_id, const uint32_t* __restrict__ tok_id_dev,
    const float* __restrict__ gamma, float* __restrict__ out, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    uint32_t id;
    if (tok_id_dev != nullptr)
        id = *tok_id_dev;
    else if (scalar_id)
        id = tok_id;
    else
        id = tok_ids[m];
    const uint16_t* row = embed + size_t(id) * 2048;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int j = tid + k * 256;
        const float x = __half2float(__ushort_as_half(row[j]));
        v[k] = x;
        ss = fmaf(x, x, ss);
    }
    __shared__ float s_w[8];
    __shared__ float s_tot;
    const float ws = mtp_warp_sum(ss);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_w[lane] : 0.0f;
        t = mtp_warp_sum(t);
        if (lane == 0) s_tot = t;
    }
    __syncthreads();
    const float inv = rsqrtf(s_tot / 2048.0f + 1e-6f);
    float* dst = out + size_t(m) * 2048;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int j = tid + k * 256;
        dst[j] = v[k] * inv * gamma[j];
    }
}

// Phase 5E-1C: RMSNorm_2048 of one pre-decoded FP32 target embed row
// (EXL3 ring-decoded on host by embed_decode_row); one block per token.
__global__ void __launch_bounds__(256) mtp_emb_f32_rmsnorm_kernel(
    const float* __restrict__ emb, const float* __restrict__ gamma,
    float* __restrict__ out, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* row = emb + size_t(m) * 2048;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float v[8];
    float ss = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int j = tid + k * 256;
        const float val = row[j];
        v[k] = val;
        ss = fmaf(val, val, ss);
    }
    __shared__ float s_w[8];
    __shared__ float s_tot;
    const float ws = mtp_warp_sum(ss);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 8) ? s_w[lane] : 0.0f;
        t = mtp_warp_sum(t);
        if (lane == 0) s_tot = t;
    }
    __syncthreads();
    const float inv = rsqrtf(s_tot / 2048.0f + 1e-6f);
    float* dst = out + size_t(m) * 2048;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int j = tid + k * 256;
        dst[j] = v[k] * inv * gamma[j];
    }
}

// Global RMSNorm over all 8192 hidden dims with gamma = 1 + w (f32).
// Two-pass (sum-of-squares then normalize) keeps register pressure tiny.
__global__ void __launch_bounds__(512) mtp_hidden_rmsnorm_kernel(
    const float* __restrict__ h_in, const float* __restrict__ gamma,
    float* __restrict__ out, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* src = h_in + size_t(m) * 8192;
    float* dst = out + size_t(m) * 8192;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float ss = 0.0f;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int base = p * 2048 + tid * 4;
        const float4 a = *reinterpret_cast<const float4*>(src + base);
        ss = fmaf(a.x, a.x, ss);
        ss = fmaf(a.y, a.y, ss);
        ss = fmaf(a.z, a.z, ss);
        ss = fmaf(a.w, a.w, ss);
    }
    __shared__ float s_w[16];
    __shared__ float s_tot;
    const float ws = mtp_warp_sum(ss);
    if (lane == 0) s_w[warp] = ws;
    __syncthreads();
    if (warp == 0) {
        float t = (lane < 16) ? s_w[lane] : 0.0f;
        t = mtp_warp_sum(t);
        if (lane == 0) s_tot = t;
    }
    __syncthreads();
    const float inv = rsqrtf(s_tot / 8192.0f + 1e-6f);
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int base = p * 2048 + tid * 4;
        const float4 a = *reinterpret_cast<const float4*>(src + base);
        const float4 g = *reinterpret_cast<const float4*>(gamma + base);
        float4 o;
        o.x = a.x * inv * g.x;
        o.y = a.y * inv * g.y;
        o.z = a.z * inv * g.z;
        o.w = a.w * inv * g.w;
        *reinterpret_cast<float4*>(dst + base) = o;
    }
}

// R_mtp[m][s][j] += e[m][j] for the four HC streams.
__global__ void __launch_bounds__(256) mtp_add_e_bcast_kernel(
    const float* __restrict__ e_buf, float* __restrict__ r_mtp, int M) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* e = e_buf + size_t(m) * 2048;
    float* r = r_mtp + size_t(m) * 8192;
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int off = p * 1024 + tid * 4;
        const float4 ev = *reinterpret_cast<const float4*>(e + off);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            float4* rp = reinterpret_cast<float4*>(r + s * 2048 + off);
            float4 rv = *rp;
            rv.x += ev.x;
            rv.y += ev.y;
            rv.z += ev.z;
            rv.w += ev.w;
            *rp = rv;
        }
    }
}

// Full FP64 EXL3 weight W = diag(svh) H_O W_hat H_I diag(suh) in row-major
// [O][I] (production rotation order implemented by exl3_dequant_host_f64).
void dequant_full_f64(const Exl3MatrixHost& m, std::vector<double>& out) {
    exl3_dequant_host_f64(m, true, out);
    if (out.size() != size_t(m.O) * size_t(m.I))
        throw std::runtime_error("dequant_full_f64: size mismatch");
}

struct DensePackJob {
    const Exl3MatrixHost* mat = nullptr;
    int O = 0, I = 0;
    bool to_f16 = false;
    std::vector<int8_t> qw;
    std::vector<uint16_t> sc;
    std::vector<uint16_t> hf16;
    std::exception_ptr ex;
};

struct Q8Host {
    std::vector<int8_t> w;
    std::vector<uint16_t> sc;
};

uint64_t hc_weight_bytes(const HcHost& hc) {
    const uint64_t R = uint64_t(hc.R);
    const uint64_t H = uint64_t(hc.HC) * uint64_t(hc.E);
    uint64_t b = 0;
    b += R * H + R * (H / 32) * 2;  // down packed Q8 [O=R][I=H]
    b += H * R + H * (R / 32) * 2;  // up packed Q8 [O=H][I=R]
    if (hc.inject != nullptr) {
        b += uint64_t(hc.HC) * H + uint64_t(hc.HC) * (H / 32) * 2;  // inject Q8 row-major
    }
    b += H * 2;  // norm f16
    return b;
}

template <typename T>
void free_dev_ptr(T*& p) {
    if (p != nullptr) {
        cudaFree(reinterpret_cast<void*>(p));
        p = nullptr;
    }
}

// Releases owned HC weights/norm while leaving borrowed scratch untouched.
void hc_gpu_release_weights_only(GpuHcContext& ctx) {
    if (ctx.down_w) cudaFree(const_cast<int8_t*>(ctx.down_w));
    if (ctx.down_sc) cudaFree(const_cast<uint16_t*>(ctx.down_sc));
    if (ctx.up_w) cudaFree(const_cast<int8_t*>(ctx.up_w));
    if (ctx.up_sc) cudaFree(const_cast<uint16_t*>(ctx.up_sc));
    if (ctx.inject_w) cudaFree(const_cast<int8_t*>(ctx.inject_w));
    if (ctx.inject_sc) cudaFree(const_cast<uint16_t*>(ctx.inject_sc));
    if (ctx.norm) cudaFree(const_cast<__half*>(ctx.norm));
    ctx = GpuHcContext{};
}

}  // namespace

void mtp_gpu_set_cold_pool(MtpGpu& g, int8_t* pool_weights, uint16_t* pool_scales,
                           int16_t* pool_rowsums) {
    g.cold_pool_w = pool_weights;
    g.cold_pool_scales = pool_scales;
    g.cold_pool_rowsums = pool_rowsums;
}

bool mtp_gpu_init(MtpGpu& g, MtpModel& m, ColdExpertEngine& cold, int max_seq_len,
                  int max_chunk, cudaStream_t stream, std::string& err,
                  const MtpBorrowedScratch* borrow, int kv_mode) {
    // Preserve optional pool pointers across the state reset below.
    int8_t* pool_w = g.cold_pool_w;
    uint16_t* pool_s = g.cold_pool_scales;
    int16_t* pool_r = g.cold_pool_rowsums;
    g = MtpGpu{};
    g.cold_pool_w = pool_w;
    g.cold_pool_scales = pool_s;
    g.cold_pool_rowsums = pool_r;
    if (kv_mode < kQsaKvInt8 || kv_mode > kQsaKvK5V3Rot) {
        err = "mtp_gpu_init: bad kv_mode";
        return false;
    }
    g.kv_mode = kv_mode;

    if (max_seq_len < kMtpPage) {
        err = "mtp_gpu_init: max_seq_len must be >= 128";
        return false;
    }
    if (max_chunk < 8 || max_chunk > 256 || (max_chunk % 8) != 0) {
        err = "mtp_gpu_init: max_chunk must be a multiple of 8 in [8, 256]";
        return false;
    }
    if (m.experts.size() != size_t(kMtpColdExperts) || !m.fc_embedding.suh ||
        !m.fc_hidden.suh || !m.layer0.router || !m.layer0.shared.gate_weight ||
        !m.pre_fc_norm_embedding || !m.pre_fc_norm_hidden) {
        err = "mtp_gpu_init: invalid MtpModel";
        return false;
    }
    const int mtp_slot_base = cold_engine_mtp_slot_base(&cold);
    if (!cold_engine_has_mtp_layer(&cold) || mtp_slot_base < 0 ||
        cold_engine_total_slots(&cold) < mtp_slot_base + kMtpColdExperts) {
        err = "mtp_gpu_init: ColdExpertEngine has no layer-40 MTP pool (mtp_slots=256)";
        return false;
    }
    // Clean pool-pointer accessor fallback (zero redundant repack work).
    if (!g.cold_pool_w || !g.cold_pool_scales || !g.cold_pool_rowsums) {
        int8_t* pw = nullptr;
        uint16_t* ps = nullptr;
        int16_t* pr = nullptr;
        cold_engine_int8_pool(&cold, &pw, &ps, &pr);
        if (pw && ps && pr) {
            g.cold_pool_w = pw;
            g.cold_pool_scales = ps;
            g.cold_pool_rowsums = pr;
        }
    }
    // Keep the local pool pointers used by the packing lambda in sync with the
    // accessor fallback above (borrowed/private init without mtp_gpu_set_cold_pool).
    pool_w = g.cold_pool_w;
    pool_s = g.cold_pool_scales;
    pool_r = g.cold_pool_rowsums;

    try {
        MTP_CUDA_TRY(cudaFree(nullptr));  // ensure the primary context exists
        size_t free0 = 0, total0 = 0;
        MTP_CUDA_TRY(cudaMemGetInfo(&free0, &total0));

        VramPlanConfig pcfg;
        pcfg.max_ctx_tokens = max_seq_len;
        pcfg.use_mtp = true;
        pcfg.kv_mode = kv_mode;
        const VramPlan plan = plan_vram(pcfg);

        uint64_t dense_req = 0;
        const int pages = max_seq_len / kMtpPage;
        const uint64_t ctx_tokens = uint64_t(pages) * 128ull;
        const uint64_t kv_req =
            qsa_layer_kv_bytes(kv_mode, ctx_tokens) + uint64_t(pages) * 4ull;

        // ---- (1) Host dequant K=6/K=8 EXL3 -> packed Q8_0 / F16 in parallel ----
        DensePackJob jobs[10];
        auto add_job = [&](int idx, const Exl3MatrixHost& mat, bool to_f16) {
            jobs[idx].mat = &mat;
            jobs[idx].O = mat.O;
            jobs[idx].I = mat.I;
            jobs[idx].to_f16 = to_f16;
        };
        add_job(0, m.fc_embedding, false);
        add_job(1, m.fc_hidden, false);
        add_job(2, m.layer0.qsa.q_proj, false);
        add_job(3, m.layer0.qsa.k_proj, false);
        add_job(4, m.layer0.qsa.v_proj, false);
        add_job(5, m.layer0.qsa.o_proj, false);
        add_job(6, m.layer0.qsa.index_qk_proj, true);
        add_job(7, m.layer0.shared.gate_proj, false);
        add_job(8, m.layer0.shared.up_proj, false);
        add_job(9, m.layer0.shared.down_proj, false);
        {
            std::vector<std::thread> th;
            th.reserve(10);
            for (int j = 0; j < 10; ++j) {
                th.emplace_back([&jobs, j] {
                    DensePackJob& job = jobs[j];
                    try {
                        std::vector<double> w;
                        dequant_full_f64(*job.mat, w);
                        if (w.size() != size_t(job.O) * size_t(job.I))
                            throw std::runtime_error("mtp_gpu_init: exl3 dequant size mismatch");
                        std::vector<uint16_t> h16(size_t(job.O) * size_t(job.I));
                        for (size_t i = 0; i < h16.size(); ++i)
                            h16[i] = float_to_half_bits(float(w[i]));
                        if (job.to_f16) {
                            job.hf16.swap(h16);
                        } else {
                            job.qw.resize(size_t(job.O) * size_t(job.I));
                            job.sc.resize(size_t(job.O) * size_t(job.I / 32));
                            quantize_f16_matrix_to_q8_host(h16.data(), job.O, job.I,
                                                           job.qw.data(), job.sc.data(), true);
                        }
                    } catch (...) {
                        job.ex = std::current_exception();
                    }
                });
            }
            for (auto& t : th) t.join();
            for (int j = 0; j < 10; ++j)
                if (jobs[j].ex) std::rethrow_exception(jobs[j].ex);
        }

        auto upload_q8 = [&](Q8MatrixGpu& dst, const DensePackJob& job) {
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&dst.w), job.qw.size()));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&dst.scale),
                                    job.sc.size() * sizeof(uint16_t)));
            MTP_CUDA_TRY(cudaMemcpyAsync(dst.w, job.qw.data(), job.qw.size(),
                                         cudaMemcpyHostToDevice, stream));
            MTP_CUDA_TRY(cudaMemcpyAsync(dst.scale, job.sc.data(),
                                         job.sc.size() * sizeof(uint16_t),
                                         cudaMemcpyHostToDevice, stream));
            dst.I = job.I;
            dst.O = job.O;
            dst.packed = true;
            dst.quant = Q8;
            dst.hi = nullptr;
            dst.wres = nullptr;
            dst.rscale = nullptr;
            dense_req += uint64_t(job.qw.size()) + uint64_t(job.sc.size()) * 2ull;
        };
        auto upload_u16 = [&](uint16_t*& dst, const std::vector<uint16_t>& src) {
            const size_t bytes = src.size() * sizeof(uint16_t);
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&dst), bytes));
            MTP_CUDA_TRY(cudaMemcpyAsync(dst, src.data(), bytes, cudaMemcpyHostToDevice, stream));
            dense_req += bytes;
        };
        auto upload_f32 = [&](float*& dst, const std::vector<float>& src) {
            const size_t bytes = src.size() * sizeof(float);
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&dst), bytes));
            MTP_CUDA_TRY(cudaMemcpyAsync(dst, src.data(), bytes, cudaMemcpyHostToDevice, stream));
            dense_req += bytes;
        };

        upload_q8(g.fc_embedding, jobs[0]);
        upload_q8(g.fc_hidden, jobs[1]);
        upload_q8(g.qsa_layer.q, jobs[2]);
        upload_q8(g.qsa_layer.k, jobs[3]);
        upload_q8(g.qsa_layer.v, jobs[4]);
        upload_q8(g.qsa_layer.o, jobs[5]);
        upload_u16(g.qsa_layer.index_qk, jobs[6].hf16);
        upload_q8(g.shared.gate, jobs[7]);
        upload_q8(g.shared.up, jobs[8]);
        upload_q8(g.shared.down, jobs[9]);

        // ---- (2) QSA layer-0 norm gammas (BF16 zero-centred -> f32 1+w) ----
        {
            std::vector<float> qn(256), kn(256), iqn(128), ikn(128);
            for (int i = 0; i < 256; ++i) {
                qn[size_t(i)] = 1.0f + bf16_to_float(m.layer0.qsa.q_norm[i]);
                kn[size_t(i)] = 1.0f + bf16_to_float(m.layer0.qsa.k_norm[i]);
            }
            for (int i = 0; i < 128; ++i) {
                iqn[size_t(i)] = 1.0f + bf16_to_float(m.layer0.qsa.iq_norm[i]);
                ikn[size_t(i)] = 1.0f + bf16_to_float(m.layer0.qsa.ik_norm[i]);
            }
            upload_f32(g.qsa_layer.q_norm_g, qn);
            upload_f32(g.qsa_layer.k_norm_g, kn);
            upload_f32(g.qsa_layer.iq_norm_g, iqn);
            upload_f32(g.qsa_layer.ik_norm_g, ikn);
        }
        g.qsa_layer.slot = 0;

        // ---- (3) router + shared gate F16 [257][2048] ----
        {
            const size_t n = size_t(257) * 2048;
            std::vector<uint16_t> rg(n);
            std::memcpy(rg.data(), m.layer0.router, size_t(256) * 2048 * sizeof(uint16_t));
            std::memcpy(rg.data() + size_t(256) * 2048, m.layer0.shared.gate_weight,
                        2048 * sizeof(uint16_t));
            upload_u16(g.router_gate, rg);
            g.shared.gate_weight = g.router_gate + size_t(256) * 2048;
        }

        // ---- (4) HC mixers (attn/mlp/head) via hc_gpu_init ----
        if (!hc_gpu_init(g.hc_attn, m.layer0.hc_attn, stream, err)) return false;
        if (!hc_gpu_init(g.hc_mlp, m.layer0.hc_mlp, stream, err)) return false;
        if (!hc_gpu_init(g.hc_head, m.head_hc, stream, err)) return false;
        {
            const GpuHcContext* bh = (borrow != nullptr) ? borrow->hc_scratch : nullptr;
            const bool can_share_hc =
                bh != nullptr && bh->xn != nullptr && bh->lo != nullptr && bh->inj != nullptr &&
                bh->gate_buf != nullptr && bh->partial != nullptr && bh->bpack != nullptr &&
                bh->bscale != nullptr && bh->Tmax >= 1 && bh->R > 0 && bh->E > 0 &&
                bh->HC > 0;
            if (can_share_hc) {
                GpuHcContext* ctxs[3] = {&g.hc_attn, &g.hc_mlp, &g.hc_head};
                for (GpuHcContext* c : ctxs) {
                    hc_gpu_scratch_free(*c);  // drop private scratch, keep owned weights
                    c->xn = bh->xn;
                    c->lo = bh->lo;
                    c->inj = bh->inj;
                    c->gate_buf = bh->gate_buf;
                    c->partial = bh->partial;
                    c->bpack = bh->bpack;
                    c->bscale = bh->bscale;
                    c->Tmax = bh->Tmax;
                    c->R = bh->R;
                    c->E = bh->E;
                    c->HC = bh->HC;
                }
                g.borrowed_hc = true;
            }
        }
        dense_req += hc_weight_bytes(m.layer0.hc_attn) + hc_weight_bytes(m.layer0.hc_mlp) +
                     hc_weight_bytes(m.head_hc);

        // ---- (5) pre-fc norm gammas (f32 1+w) ----
        {
            std::vector<float> ne(2048), nh(8192);
            for (int i = 0; i < 2048; ++i)
                ne[size_t(i)] = 1.0f + bf16_to_float(m.pre_fc_norm_embedding[i]);
            for (int i = 0; i < 8192; ++i)
                nh[size_t(i)] = 1.0f + half_to_float(m.pre_fc_norm_hidden[i]);
            upload_f32(g.pre_fc_norm_embedding, ne);
            upload_f32(g.pre_fc_norm_hidden, nh);
        }
        if (dense_req > plan.mtp_dense_bytes) {
            throw std::runtime_error("mtp_gpu_init: dense weights " +
                                     std::to_string(dense_req) + " exceed planner budget " +
                                     std::to_string(plan.mtp_dense_bytes));
        }
        if (kv_req != plan.mtp_kv_cache_bytes) {
            throw std::runtime_error("mtp_gpu_init: kv bytes " + std::to_string(kv_req) +
                                     " != planner budget " +
                                     std::to_string(plan.mtp_kv_cache_bytes));
        }

        // ---- (6) 1-layer paged QSA KV + compact pooled indexer cache + raw ring ----
        {
            const size_t np = size_t(pages);
            const size_t k_cell_b = qsa_kv_k_bytes(kv_mode);
            const size_t v_cell_b = qsa_kv_v_bytes(kv_mode);
            const size_t k_bytes = np * 128 * k_cell_b;
            const size_t v_bytes = np * 128 * v_cell_b;
            const size_t pool_slots = np * 32 + 2;  // ctx_tokens/4 + 2
            const size_t raw_key_b = size_t(qsa_kv_idx_raw_bytes(kv_mode));
            const size_t i_key_bytes = pool_slots * size_t(qsa_kv_idx_pool_key_bytes(kv_mode));
            const size_t i_sc_bytes = pool_slots * 8ull;
            const size_t ring_key_bytes = size_t(kQsaRawRing) * raw_key_b;
            const size_t ring_sc_bytes = size_t(kQsaRawRing) * 8ull;
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.k_pool), k_bytes));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.k_scale),
                                    np * 128 * 16 * sizeof(uint16_t)));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.v_pool), v_bytes));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.v_scale),
                                    np * 128 * 16 * sizeof(uint16_t)));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.idx_pool),
                                    i_key_bytes));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.idx_scale),
                                    i_sc_bytes));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.idx_ring),
                                    ring_key_bytes));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.qsa_layer.idx_ring_sc),
                                    ring_sc_bytes));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.page_table),
                                    np * sizeof(int32_t)));
            std::vector<int32_t> pt(np);
            for (size_t i = 0; i < np; ++i) pt[i] = int32_t(i);
            MTP_CUDA_TRY(cudaMemcpyAsync(g.page_table, pt.data(), np * sizeof(int32_t),
                                         cudaMemcpyHostToDevice, stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.k_pool, 0, k_bytes, stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.k_scale, 0,
                                         np * 128 * 16 * sizeof(uint16_t), stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.v_pool, 0, v_bytes, stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.v_scale, 0,
                                         np * 128 * 16 * sizeof(uint16_t), stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.idx_pool, 0, i_key_bytes, stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.idx_scale, 0, i_sc_bytes, stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.idx_ring, 0, ring_key_bytes, stream));
            MTP_CUDA_TRY(cudaMemsetAsync(g.qsa_layer.idx_ring_sc, 0, ring_sc_bytes, stream));
            g.pages = pages;
        }

        // ---- (7) contexts + scratch (borrow target engine scratch when given) ----
        if (!qsa_context_init(g.kv_mtp, 16, max_seq_len, stream, err)) return false;
        g.kv_mtp.kv_mode = kv_mode;
        g.kv_mtp.seq_len = 0;
        {
            const QsaContext* bq = (borrow != nullptr) ? borrow->qsa_prefill : nullptr;
            const bool can_share_qsa =
                bq != nullptr && bq->max_M_l >= max_chunk && bq->qg_l != nullptr &&
                bq->kproj_l != nullptr && bq->vproj_l != nullptr && bq->idx_qk_l != nullptr &&
                bq->qn_l != nullptr && bq->qidx_l != nullptr && bq->gated_l != nullptr &&
                bq->pool_scores_l != nullptr && bq->kept_cells_l != nullptr &&
                bq->kept_count_l != nullptr && bq->sel_pools_l != nullptr &&
                bq->sel_count_l != nullptr;
            if (can_share_qsa) {
                qsa_prefill_scratch_share(g.kv_mtp, *bq);
                g.borrowed_qsa_prefill = true;
            } else if (!qsa_prefill_scratch_init(g.kv_mtp, max_chunk, stream, err)) {
                return false;
            }
        }
        {
            const DenseScratch* bd = (borrow != nullptr) ? borrow->dense_dec : nullptr;
            const bool can_share_dense =
                bd != nullptr && bd->initialized && bd->max_T >= 16 && bd->max_I >= 4096 &&
                bd->bpack != nullptr && bd->bscale != nullptr;
            if (can_share_dense) {
                g.dense_dec = *bd;
                g.borrowed_dense_dec = true;
            } else if (!dense_scratch_init(g.dense_dec, 16, 4096, stream, err)) {
                return false;
            }
            g.dense_dec.need_rowmajor = false;
        }
        const int prefill_M =
            std::max(max_chunk, std::min(128, 4 * max_chunk));
        {
            const PrefillDenseScratch* bp = (borrow != nullptr) ? borrow->dense_pre : nullptr;
            const bool can_share_pre =
                bp != nullptr && bp->initialized && bp->max_M >= prefill_M &&
                bp->max_I >= 8192 && bp->bpack != nullptr && bp->bscale != nullptr &&
                bp->part != nullptr;
            if (can_share_pre) {
                g.dense_pre = *bp;
                g.borrowed_dense_pre = true;
            } else if (!prefill_dense_scratch_init(g.dense_pre, prefill_M, 8192, stream, err)) {
                return false;
            }
        }
        {
            const RouterSharedScratch* brs = (borrow != nullptr) ? borrow->rs_dec : nullptr;
            const bool can_share_rs =
                brs != nullptr && brs->top_ids != nullptr && brs->top_weights != nullptr &&
                brs->is_cold != nullptr && brs->router_gate_out != nullptr &&
                brs->route_hot_slot != nullptr && brs->route_cold_slot != nullptr &&
                brs->sh_gate != nullptr && brs->sh_up != nullptr && brs->sh_hidden != nullptr &&
                brs->sh_gate_scalar != nullptr && brs->sh_gated != nullptr;
            if (can_share_rs) {
                g.rs_dec = *brs;
                g.borrowed_rs_dec = true;
            } else if (!router_shared_scratch_init(g.rs_dec, 16, stream, err)) {
                return false;
            }
        }
        {
            const GpuMoeContext* bm = (borrow != nullptr) ? borrow->moe : nullptr;
            if (bm != nullptr && bm->ws != nullptr) {
                g.moe.ws = bm->ws;
                g.borrowed_moe = true;
            } else if (!gpu_moe_workspace_init(g.moe, stream, err)) {
                return false;
            }
        }
        if (!hc_prefill_context_init(g.hc_pc, max_chunk, stream, err)) return false;

        {
            const size_t mc = size_t(max_chunk);
            auto alloc_f32 = [&](float*& p, size_t n) {
                MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(float)));
            };
            alloc_f32(g.r_mtp, mc * 8192);
            alloc_f32(g.e_buf, mc * 2048);
            alloc_f32(g.h_norm, mc * 8192);
            alloc_f32(g.mixed, mc * 2048);
            alloc_f32(g.attn_out, mc * 2048);
            alloc_f32(g.mlp_out, mc * 2048);
            alloc_f32(g.h_head, mc * 2048);
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.hot_slot_map),
                                    size_t(256) * sizeof(int16_t)));
            MTP_CUDA_TRY(cudaMalloc(reinterpret_cast<void**>(&g.cold_slot_map),
                                    size_t(256) * sizeof(int16_t)));
            std::vector<int16_t> hm(256, int16_t(-1)), cm(256);
            for (int e = 0; e < 256; ++e) cm[size_t(e)] = int16_t(e);
            MTP_CUDA_TRY(cudaMemcpyAsync(g.hot_slot_map, hm.data(), 256 * sizeof(int16_t),
                                         cudaMemcpyHostToDevice, stream));
            MTP_CUDA_TRY(cudaMemcpyAsync(g.cold_slot_map, cm.data(), 256 * sizeof(int16_t),
                                         cudaMemcpyHostToDevice, stream));
        }

        // ---- (7b) snapshot MTP expert FP16 suh/svh scales into MtpGpu ----
        // The ColdExpertEngine layer-40 workers keep reading m.experts[*].{gate,
        // up,down}.{suh,svh}; repoint those views at persistent MtpGpu storage
        // BEFORE aligned_data.reset() below so they never dangle.
        {
            constexpr size_t kSuhPerExpert = 4608;  // gate 2048 + up 2048 + down 512
            constexpr size_t kSvhPerExpert = 3072;  // gate 512 + up 512 + down 2048
            g.expert_suh.resize(size_t(kMtpColdExperts) * kSuhPerExpert);
            g.expert_svh.resize(size_t(kMtpColdExperts) * kSvhPerExpert);
            for (int e = 0; e < kMtpColdExperts; ++e) {
                ExpertHost& ex = m.experts[size_t(e)];
                if (ex.gate.I != 2048 || ex.gate.O != 512 || ex.up.I != 2048 ||
                    ex.up.O != 512 || ex.down.I != 512 || ex.down.O != 2048 ||
                    ex.gate.suh == nullptr || ex.gate.svh == nullptr ||
                    ex.up.suh == nullptr || ex.up.svh == nullptr ||
                    ex.down.suh == nullptr || ex.down.svh == nullptr) {
                    throw std::runtime_error(
                        "mtp_gpu_init: MTP expert shape/scale mismatch");
                }
                uint16_t* su = g.expert_suh.data() + size_t(e) * kSuhPerExpert;
                uint16_t* sv = g.expert_svh.data() + size_t(e) * kSvhPerExpert;
                std::memcpy(su, ex.gate.suh, 2048 * sizeof(uint16_t));
                std::memcpy(su + 2048, ex.up.suh, 2048 * sizeof(uint16_t));
                std::memcpy(su + 4096, ex.down.suh, 512 * sizeof(uint16_t));
                std::memcpy(sv, ex.gate.svh, 512 * sizeof(uint16_t));
                std::memcpy(sv + 512, ex.up.svh, 512 * sizeof(uint16_t));
                std::memcpy(sv + 1024, ex.down.svh, 2048 * sizeof(uint16_t));
                ex.gate.suh = su;
                ex.gate.svh = sv;
                ex.up.suh = su + 2048;
                ex.up.svh = sv + 512;
                ex.down.suh = su + 4096;
                ex.down.svh = sv + 1024;
            }
        }

        // ---- (8) pack 256 layer-40 MTP experts into the cold INT8 pool ----
        if (g.cold_pool_w && g.cold_pool_scales && g.cold_pool_rowsums) {
            constexpr int kThreads = 16;
            std::vector<std::thread> th;
            th.reserve(kThreads);
            for (int t = 0; t < kThreads; ++t) {
                const int e0 = (kMtpColdExperts * t) / kThreads;
                const int e1 = (kMtpColdExperts * (t + 1)) / kThreads;
                th.emplace_back([&m, e0, e1, mtp_slot_base, pool_w, pool_s, pool_r] {
                    cold_pack_mtp_experts_int8(m.experts.data() + e0, e1 - e0,
                                               mtp_slot_base + e0, pool_w, pool_s, pool_r);
                });
            }
            for (auto& t : th) t.join();
        } else {
            // Fallback when pool pointers were not supplied: repack into the
            // engine's existing pool via the public repack API (identical
            // decode_matrix_to_int8_packed layout).
            std::vector<ColdRepackJob> rjobs(static_cast<size_t>(kMtpColdExperts));
            for (int e = 0; e < kMtpColdExperts; ++e) {
                rjobs[size_t(e)].expert = &m.experts[size_t(e)];
                rjobs[size_t(e)].slot = mtp_slot_base + e;
            }
            cold_engine_repack_async(&cold, rjobs.data(), kMtpColdExperts);
            cold_engine_repack_wait(&cold);
        }

        // Steady-state host RSS must not retain the 449 MiB realigned copy.
        m.aligned_data.reset();

        MTP_CUDA_TRY(cudaStreamSynchronize(stream));
        size_t free1 = 0, total1 = 0;
        MTP_CUDA_TRY(cudaMemGetInfo(&free1, &total1));
        const uint64_t measured = (free0 > free1) ? uint64_t(free0 - free1) : 0ull;
        g.dense_bytes = dense_req;
        g.kv_bytes = kv_req;
        g.scratch_bytes = measured > dense_req + kv_req ? measured - dense_req - kv_req : 0ull;
        g.max_seq_len = max_seq_len;
        g.max_chunk = max_chunk;
        g.initialized = true;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        mtp_gpu_free(g);
        return false;
    }
}

void mtp_gpu_free(MtpGpu& g) {
    if (g.borrowed_hc) {
        hc_gpu_release_weights_only(g.hc_attn);
        hc_gpu_release_weights_only(g.hc_mlp);
        hc_gpu_release_weights_only(g.hc_head);
    } else {
        hc_gpu_free(g.hc_attn);
        hc_gpu_free(g.hc_mlp);
        hc_gpu_free(g.hc_head);
    }
    hc_prefill_context_free(g.hc_pc);
    if (!g.borrowed_rs_dec) router_shared_scratch_free(g.rs_dec);
    if (!g.borrowed_moe) {
        gpu_moe_workspace_free(g.moe);
    } else {
        g.moe.ws = nullptr;
    }
    qsa_prefill_scratch_free(g.kv_mtp);
    qsa_context_free(g.kv_mtp);
    if (!g.borrowed_dense_pre) prefill_dense_scratch_free(g.dense_pre);
    if (!g.borrowed_dense_dec) dense_scratch_free(g.dense_dec);

    free_dev_ptr(g.r_mtp);
    free_dev_ptr(g.e_buf);
    free_dev_ptr(g.h_norm);
    free_dev_ptr(g.mixed);
    free_dev_ptr(g.attn_out);
    free_dev_ptr(g.mlp_out);
    free_dev_ptr(g.h_head);
    free_dev_ptr(g.hot_slot_map);
    free_dev_ptr(g.cold_slot_map);
    free_dev_ptr(g.page_table);

    free_dev_ptr(g.fc_embedding.w);
    free_dev_ptr(g.fc_embedding.scale);
    free_dev_ptr(g.fc_hidden.w);
    free_dev_ptr(g.fc_hidden.scale);
    free_dev_ptr(g.qsa_layer.q.w);
    free_dev_ptr(g.qsa_layer.q.scale);
    free_dev_ptr(g.qsa_layer.k.w);
    free_dev_ptr(g.qsa_layer.k.scale);
    free_dev_ptr(g.qsa_layer.v.w);
    free_dev_ptr(g.qsa_layer.v.scale);
    free_dev_ptr(g.qsa_layer.o.w);
    free_dev_ptr(g.qsa_layer.o.scale);
    free_dev_ptr(g.qsa_layer.index_qk);
    free_dev_ptr(g.qsa_layer.q_norm_g);
    free_dev_ptr(g.qsa_layer.k_norm_g);
    free_dev_ptr(g.qsa_layer.iq_norm_g);
    free_dev_ptr(g.qsa_layer.ik_norm_g);
    free_dev_ptr(g.shared.gate.w);
    free_dev_ptr(g.shared.gate.scale);
    free_dev_ptr(g.shared.up.w);
    free_dev_ptr(g.shared.up.scale);
    free_dev_ptr(g.shared.down.w);
    free_dev_ptr(g.shared.down.scale);
    free_dev_ptr(g.router_gate);
    free_dev_ptr(g.pre_fc_norm_embedding);
    free_dev_ptr(g.pre_fc_norm_hidden);
    free_dev_ptr(g.qsa_layer.k_pool);
    free_dev_ptr(g.qsa_layer.k_scale);
    free_dev_ptr(g.qsa_layer.v_pool);
    free_dev_ptr(g.qsa_layer.v_scale);
    free_dev_ptr(g.qsa_layer.idx_pool);
    free_dev_ptr(g.qsa_layer.idx_scale);
    free_dev_ptr(g.qsa_layer.idx_ring);
    free_dev_ptr(g.qsa_layer.idx_ring_sc);

    g = MtpGpu{};
}

void mtp_gpu_reset(MtpGpu& g, cudaStream_t stream) {
    if (!g.initialized) return;
    const size_t np = size_t(g.pages);
    const size_t k_cell_b = qsa_kv_k_bytes(g.kv_mode);
    const size_t v_cell_b = qsa_kv_v_bytes(g.kv_mode);
    const size_t pool_slots = np * 32 + 2;
    cudaMemsetAsync(g.qsa_layer.k_pool, 0, np * 128 * k_cell_b, stream);
    cudaMemsetAsync(g.qsa_layer.k_scale, 0, np * 128 * 16 * sizeof(uint16_t), stream);
    cudaMemsetAsync(g.qsa_layer.v_pool, 0, np * 128 * v_cell_b, stream);
    cudaMemsetAsync(g.qsa_layer.v_scale, 0, np * 128 * 16 * sizeof(uint16_t), stream);
    cudaMemsetAsync(g.qsa_layer.idx_pool, 0,
                    pool_slots * size_t(qsa_kv_idx_pool_key_bytes(g.kv_mode)), stream);
    cudaMemsetAsync(g.qsa_layer.idx_scale, 0, pool_slots * 8ull, stream);
    cudaMemsetAsync(g.qsa_layer.idx_ring, 0,
                    size_t(kQsaRawRing) * size_t(qsa_kv_idx_raw_bytes(g.kv_mode)), stream);
    cudaMemsetAsync(g.qsa_layer.idx_ring_sc, 0, size_t(kQsaRawRing) * 8ull, stream);
    cudaMemsetAsync(g.kv_mtp.pos_dev, 0, sizeof(int32_t), stream);
    g.kv_mtp.seq_len = 0;
}

void mtp_gpu_head_read(MtpGpu& g, const float* R_in_dev, float* h_head_out_dev,
                       cudaStream_t stream) {
    if (!g.initialized || !R_in_dev || !h_head_out_dev) return;
    hc_gpu_mix_launch(g.hc_head, R_in_dev, 1, h_head_out_dev, stream);
}

namespace {

// Exact MTP input fusion for M tokens.
//  e_norm[m] = RMSNorm_2048(embed[tok[m]], 1+w) ; e[m] = fc_embedding(e_norm[m])
//  h_norm[m] = RMSNorm_8192(h_in[m], 1+w)
//  R_mtp[m][s] = fc_hidden(h_norm[m][s]) + e[m]  (s = 0..3)
void mtp_input_fusion(MtpGpu& g, const uint16_t* embed_dev, const float* emb_f32_dev,
                      const float* h_in_dev, const uint32_t* tok_ids_dev,
                      uint32_t tok_id_scalar, const uint32_t* tok_id_dev, int M,
                      cudaStream_t stream) {
    // 1) embed RMSNorm -> staging in h_norm (flat [M][2048])
    if (emb_f32_dev != nullptr) {
        mtp_emb_f32_rmsnorm_kernel<<<M, 256, 0, stream>>>(
            emb_f32_dev, g.pre_fc_norm_embedding, g.h_norm, M);
    } else {
        mtp_embed_rmsnorm_kernel<<<M, 256, 0, stream>>>(
            embed_dev, tok_ids_dev, tok_id_scalar, tok_ids_dev != nullptr ? 0 : 1,
            tok_id_dev, g.pre_fc_norm_embedding, g.h_norm, M);
    }
    // 2) fc_embedding -> e_buf [M][2048]
    if (M <= 16) {
        q8_quantize_launch(g.h_norm, M, 2048, g.dense_dec, stream);
        q8_gemm_launch(g.fc_embedding, M, g.dense_dec, g.e_buf, stream);
    } else {
        q8_quantize_prefill_launch(g.h_norm, M, 2048, g.dense_pre, stream);
        q8_gemm_prefill_launch(g.fc_embedding, M, g.dense_pre, g.e_buf, kPrefillEpiNone,
                               stream);
    }
    // 3) global RMSNorm_8192 -> h_norm [M][8192]
    mtp_hidden_rmsnorm_kernel<<<M, 512, 0, stream>>>(h_in_dev, g.pre_fc_norm_hidden,
                                                     g.h_norm, M);
    // 4) fc_hidden over the 4 streams per token (M*4 rows of 2048)
    const int rows = M * 4;
    if (rows <= 16) {
        q8_quantize_launch(g.h_norm, rows, 2048, g.dense_dec, stream);
        q8_gemm_launch(g.fc_hidden, rows, g.dense_dec, g.r_mtp, stream);
    } else {
        const int gt = std::max(1, g.dense_pre.max_M / 4);
        for (int t0 = 0; t0 < M; t0 += gt) {
            const int tb = std::min(gt, M - t0);
            const int rb = tb * 4;
            q8_quantize_prefill_launch(g.h_norm + size_t(t0) * 8192, rb, 2048, g.dense_pre,
                                       stream);
            q8_gemm_prefill_launch(g.fc_hidden, rb, g.dense_pre,
                                   g.r_mtp + size_t(t0) * 8192, kPrefillEpiNone, stream);
        }
    }
    // 5) R_mtp[m][s] += e[m]
    mtp_add_e_bcast_kernel<<<M, 256, 0, stream>>>(g.e_buf, g.r_mtp, M);
}

}  // namespace

namespace {
void mtp_gpu_step_core(MtpGpu& g, const uint16_t* embed_dev, const float* emb_f32_dev,
                       const Exl3Gpu* lm_head, LmHeadContext* lm_s, ColdExpertEngine& cold,
                       const float* h_in_dev, uint32_t tok_id, const uint32_t* tok_id_dev,
                       int pos, float* R_out_dev, float* h_head_out_dev,
                       uint32_t* out_tok_dev, cudaStream_t stream) {
    if (!g.initialized) return;
    ColdDoorbell* doorbell = cold_engine_doorbell_dev(&cold);
    const int mtp_base = cold_engine_mtp_slot_base(&cold);
    if (!doorbell || mtp_base < 0) return;

    mtp_input_fusion(g, embed_dev, emb_f32_dev, h_in_dev, nullptr, tok_id, tok_id_dev, 1,
                     stream);

    // attn HC mix (read R_mtp)
    hc_gpu_mix_combine_launch(g.hc_attn, g.r_mtp, nullptr, nullptr, 1, g.mixed, stream);
    // QSA layer 0 at absolute pos
    qsa_forward_launch(g.qsa_layer, g.page_table, g.pages, g.mixed, 1, pos, g.kv_mtp,
                       g.dense_dec, g.attn_out, stream);
    // mlp HC combine(attn_out) + read
    hc_gpu_mix_combine_launch(g.hc_mlp, g.r_mtp, g.attn_out, g.hc_attn.inj, 1, g.mixed,
                              stream);
    // router + shared expert
    router_launch_fused(g.router_gate, g.mixed, 1, g.rs_dec, g.hot_slot_map,
                        g.cold_slot_map, stream, nullptr);
    shared_expert_fused_launch(g.shared, g.mixed, g.rs_dec, g.dense_dec, 1, stream);
    // cold layer-40 doorbell (all 256 MTP experts are cold; split INT8 path)
    gpu_moe_build_schedule_launch(g.moe, g.rs_dec.top_weights, g.rs_dec.route_hot_slot,
                                  g.rs_dec.route_cold_slot, nullptr, 1, 0, mtp_base,
                                  doorbell, g.mixed, kColdModeInt8VnniSplit, stream);
    // no hot routes -> GPU hot MoE compute is a no-op (skipped)
    const GpuMoeColdView view = gpu_moe_cold_view(g.moe);
    gpu_moe_combine_add_wait_launch(gpu_moe_partial_dev(g.moe),
                                    cold_engine_partial_dev(&cold),
                                    gpu_moe_host_mask_dev(g.moe), g.rs_dec.sh_gated,
                                    doorbell, view.n_cold, kColdModeInt8VnniSplit, 1,
                                    g.mlp_out, stream);
    // combine(mlp_out) into R_mtp (in-place safe: elementwise read-modify-write)
    hc_gpu_combine_launch(g.hc_mlp, g.r_mtp, g.mlp_out, 1, g.r_mtp, stream);

    if (R_out_dev != nullptr) {
        cudaMemcpyAsync(R_out_dev, g.r_mtp, size_t(8192) * sizeof(float),
                        cudaMemcpyDeviceToDevice, stream);
    }
    if (lm_head != nullptr && lm_s != nullptr && out_tok_dev != nullptr) {
        float* hd = (h_head_out_dev != nullptr) ? h_head_out_dev : g.h_head;
        hc_gpu_mix_launch(g.hc_head, g.r_mtp, 1, hd, stream);
        // P5E-2: when the draft-selector shortlist is active (same 771/1940
        // block map DFlash2 uses), draft argmax scans only the shortlist via
        // the existing fused top-16 selector (its top-1 has the identical
        // key_better tie-break as lm_head_argmax_launch) and copies top-1 out.
        // Falls back to the full lm_head + argmax if the shortlist is null.
        if (lm_s->short_map != nullptr && lm_s->short_blocks > 0 &&
            lm_s->short_blocks <= lm_head->O / 128 && (lm_head->O % 128) == 0 &&
            lm_head->O == lm_s->vocab && lm_s->part_vals != nullptr &&
            lm_s->part_ids != nullptr && lm_s->xpack != nullptr &&
            lm_s->topk_ids != nullptr && lm_s->topk_vals != nullptr) {
            lm_head_topk16_fused_launch(*lm_head, hd, 1, *lm_s, lm_s->topk_ids,
                                        lm_s->topk_vals, stream);
            cudaMemcpyAsync(out_tok_dev, lm_s->topk_ids, sizeof(int32_t),
                            cudaMemcpyDeviceToDevice, stream);
        } else {
            lm_head_forward_launch(*lm_head, hd, 1, *lm_s, stream);
            lm_head_argmax_launch(lm_s->logits, 1, lm_s->vocab,
                                  reinterpret_cast<int32_t*>(out_tok_dev), stream);
        }
    }
}
}  // namespace

void mtp_gpu_step(MtpGpu& g, const uint16_t* embed_dev, const Exl3Gpu* lm_head,
                  LmHeadContext* lm_s, ColdExpertEngine& cold, const float* h_in_dev,
                  uint32_t tok_id, int pos, float* R_out_dev, float* h_head_out_dev,
                  uint32_t* out_tok_dev, cudaStream_t stream) {
    mtp_gpu_step_core(g, embed_dev, nullptr, lm_head, lm_s, cold, h_in_dev, tok_id, nullptr,
                      pos, R_out_dev, h_head_out_dev, out_tok_dev, stream);
}

void mtp_gpu_step_emb(MtpGpu& g, const float* emb_2048_dev, const Exl3Gpu* lm_head,
                      LmHeadContext* lm_s, ColdExpertEngine& cold, const float* h_in_dev,
                      int pos, float* R_out_dev, float* h_head_out_dev,
                      uint32_t* out_tok_dev, cudaStream_t stream) {
    if (emb_2048_dev == nullptr) return;
    mtp_gpu_step_core(g, nullptr, emb_2048_dev, lm_head, lm_s, cold, h_in_dev, 0u, nullptr,
                      pos, R_out_dev, h_head_out_dev, out_tok_dev, stream);
}

void mtp_gpu_step_devtok(MtpGpu& g, const uint16_t* embed_dev, const Exl3Gpu* lm_head,
                         LmHeadContext* lm_s, ColdExpertEngine& cold, const float* h_in_dev,
                         const uint32_t* tok_id_dev, int pos, float* R_out_dev,
                         float* h_head_out_dev, uint32_t* out_tok_dev, cudaStream_t stream) {
    if (tok_id_dev == nullptr) return;
    mtp_gpu_step_core(g, embed_dev, nullptr, lm_head, lm_s, cold, h_in_dev, 0u, tok_id_dev,
                      pos, R_out_dev, h_head_out_dev, out_tok_dev, stream);
}

static void mtp_prefill_chunk_core(MtpGpu& g, const uint16_t* embed_dev,
                                   const float* embs_f32_dev, ColdExpertEngine& cold,
                                   const float* h_in_dev, const uint32_t* tok_ids_dev, int M,
                                   int pos0, cudaStream_t stream) {
    if (!g.initialized || M < 1 || M > g.max_chunk) return;
    if (pos0 < 0 || pos0 + M > g.pages * kMtpPage) return;
    ColdDoorbell* doorbell = cold_engine_doorbell_dev(&cold);
    const int mtp_base = cold_engine_mtp_slot_base(&cold);
    if (!doorbell || mtp_base < 0) return;

    mtp_input_fusion(g, embed_dev, embs_f32_dev, h_in_dev, tok_ids_dev, 0, nullptr, M, stream);

    // attn HC prefill mix (no previous block)
    hc_prefill_mix_combine_launch(g.hc_attn, g.hc_pc, g.dense_pre, g.r_mtp, nullptr,
                                  nullptr, M, g.mixed, stream);
    // chunked QSA layer 0 at positions [pos0 .. pos0+M-1]
    mtp_set_pos_kernel<<<1, 1, 0, stream>>>(g.kv_mtp.pos_dev, pos0);
    const bool compute_scores = ((pos0 + M) >> 2) > kMtpMaxSelPools;
    qsa_forward_prefill_launch_dev(g.qsa_layer, g.page_table, g.pages, g.mixed, M, pos0,
                                   g.kv_mtp, g.dense_pre, g.attn_out, compute_scores, stream);
    // mlp HC combine(attn_out) + prefill mix; pc.inj alias is read before overwrite
    hc_prefill_mix_combine_launch(g.hc_mlp, g.hc_pc, g.dense_pre, g.r_mtp, g.attn_out,
                                  g.hc_pc.inj, M, g.mixed, stream);

    // Router + shared + grouped cold layer-40 MoE in <=16-token slices.
    // (All-cold MTP can exceed the 128-task ColdSlot capacity in a single
    // prefill bucketizer launch for large M; 16 tokens bound tasks <= 128.)
    for (int t0 = 0; t0 < M; t0 += 16) {
        const int tb = std::min(16, M - t0);
        const float* xb = g.mixed + size_t(t0) * 2048;
        float* ob = g.mlp_out + size_t(t0) * 2048;
        router_launch_fused(g.router_gate, xb, tb, g.rs_dec, g.hot_slot_map,
                            g.cold_slot_map, stream, nullptr);
        shared_expert_fused_launch(g.shared, xb, g.rs_dec, g.dense_dec, tb, stream);
        gpu_moe_build_schedule_prefill_launch(g.moe, g.rs_dec.top_weights,
                                              g.rs_dec.route_hot_slot,
                                              g.rs_dec.route_cold_slot, nullptr, tb, 0,
                                              mtp_base, doorbell, xb, stream);
        const GpuMoeColdView view = gpu_moe_cold_view(g.moe);
        gpu_moe_combine_add_wait_launch(gpu_moe_partial_dev(g.moe),
                                        cold_engine_partial_dev(&cold),
                                        gpu_moe_host_mask_dev(g.moe), g.rs_dec.sh_gated,
                                        doorbell, view.n_cold, kColdModeInt8Vnni, tb, ob,
                                        stream);
    }
    // combine(mlp_out) into R_mtp (in-place elementwise safe)
    hc_prefill_combine_launch(g.hc_pc, g.r_mtp, g.mlp_out, M, g.r_mtp, stream);
}

void mtp_gpu_prefill_chunk(MtpGpu& g, const uint16_t* embed_dev, ColdExpertEngine& cold,
                           const float* h_in_dev, const uint32_t* tok_ids_dev, int M,
                           int pos0, cudaStream_t stream) {
    mtp_prefill_chunk_core(g, embed_dev, nullptr, cold, h_in_dev, tok_ids_dev, M, pos0, stream);
}

void mtp_gpu_prefill_chunk_emb(MtpGpu& g, const float* embs_M_2048_dev,
                               ColdExpertEngine& cold, const float* h_in_dev, int M,
                               int pos0, cudaStream_t stream) {
    if (embs_M_2048_dev == nullptr) return;
    mtp_prefill_chunk_core(g, nullptr, embs_M_2048_dev, cold, h_in_dev, nullptr, M, pos0, stream);
}

}  // namespace q4
