// CitrusMaxima Phase 5E-1B-i unit checks: standalone MTP GPU module.
//  (a) mtp_gpu_init: exact VRAM accounting within planner budget, aligned_data freed
//  (b) mtp_gpu_step pos=0..7 finite + pos=0 parity vs independent CPU reference
//      (input fusion + HC + QSA + shared/routed MoE + head HC; cos > 0.995)
//  (c) mtp_gpu_prefill_chunk(M=16) vs 16 sequential steps: R_out + KV parity
//      (cos > 0.998) and M=128 chunk / single-step latency measurements.
#include "common/half.h"
#include "format/qwen4_model.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "reference/exl3_ref.h"
#include "runtime/mtp_drafter.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

using namespace q4;

namespace {

struct Rng {
    uint64_t s = 0x9e3779b97f4a7c15ull;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return uint32_t(s >> 32);
    }
    double normal() {
        const double u1 = (double(next()) + 1.0) / 4294967297.0;
        const double u2 = (double(next()) + 1.0) / 4294967297.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
    }
};

struct CosParity {
    double cos = 0.0, rel_l2 = 0.0;
};

CosParity compare_vec(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0, na = 0, nb = 0, num = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
        const double d = a[i] - b[i];
        num += d * d;
    }
    CosParity p;
    p.cos = dot / (std::sqrt(na) * std::sqrt(nb));
    p.rel_l2 = std::sqrt(num / nb);
    return p;
}

CosParity compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    std::vector<double> da(a.begin(), a.end()), db(b.begin(), b.end());
    return compare_vec(da, db);
}

bool finite_f32(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("CUDA ERROR %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void matvec_f64(const std::vector<double>& W, int O, int I, const double* x, double* y) {
    for (int o = 0; o < O; ++o) {
        const double* wr = W.data() + size_t(o) * size_t(I);
        double s = 0.0;
        for (int i = 0; i < I; ++i) s += wr[i] * x[i];
        y[o] = s;
    }
}

double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Production-order full EXL3 linear weight [O][I], now directly provided by
// exl3_dequant_host_f64(m, true, out) (rotation order fixed in exl3_ref.cpp).
void dequant_full_f64(const Exl3MatrixHost& m, std::vector<double>& out) {
    exl3_dequant_host_f64(m, true, out);
    if (out.size() != size_t(m.O) * size_t(m.I))
        throw std::runtime_error("dequant_full_f64: size mismatch");
}

void dequant_parallel(const std::vector<const Exl3MatrixHost*>& mats,
                      std::vector<std::vector<double>>& out) {
    out.resize(mats.size());
    std::vector<std::thread> th;
    th.reserve(mats.size());
    for (size_t k = 0; k < mats.size(); ++k) {
        th.emplace_back([&, k] { dequant_full_f64(*mats[k], out[k]); });
    }
    for (auto& t : th) t.join();
}

// Dequantizes one page (first 16 cells) of the INT8 QSA KV/indexer cache.
void decode_kv_prefix(const std::vector<int8_t>& kp, const std::vector<uint16_t>& ks,
                      const std::vector<int8_t>& vp, const std::vector<uint16_t>& vs,
                      const std::vector<int8_t>& ip, const std::vector<uint16_t>& is, int cells,
                      std::vector<double>& kout, std::vector<double>& vout,
                      std::vector<double>& iout) {
    kout.resize(size_t(cells) * 512);
    vout.resize(size_t(cells) * 512);
    iout.resize(size_t(cells) * 256);
    for (int c = 0; c < cells; ++c) {
        for (int d = 0; d < 512; ++d) {
            const float s = half_to_float(ks[size_t(c) * 16 + size_t(d / 32)]);
            const float sv = half_to_float(vs[size_t(c) * 16 + size_t(d / 32)]);
            kout[size_t(c) * 512 + size_t(d)] = double(float(kp[size_t(c) * 512 + size_t(d)])) * s;
            vout[size_t(c) * 512 + size_t(d)] = double(float(vp[size_t(c) * 512 + size_t(d)])) * sv;
        }
        for (int d = 0; d < 256; ++d) {
            const float si = half_to_float(is[size_t(c) * 8 + size_t(d / 32)]);
            iout[size_t(c) * 256 + size_t(d)] = double(float(ip[size_t(c) * 256 + size_t(d)])) * si;
        }
    }
}

double median_ms(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = "models/qwen4-exl3-4.17bpw";
    if (const char* env = std::getenv("Q4_MODEL_DIR")) model_dir = env;
    if (argc > 1) model_dir = argv[1];
    bool ok = true;
    std::string err;
    cudaStream_t stream = nullptr;
    check_cuda(cudaStreamCreate(&stream), "stream create");
    using Clock = std::chrono::steady_clock;

    // ---- Schemas: MTP + target (embed_tokens / lm_head) ----
    MtpModel mtp;
    if (!load_mtp_schema(model_dir, mtp, err)) {
        std::printf("P5E1B setup load_mtp_schema FAIL: %s\n", err.c_str());
        return 2;
    }
    Qwen4Model target;
    if (!load_qwen4_schema(model_dir, target, err)) {
        std::printf("P5E1B setup load_qwen4_schema FAIL: %s\n", err.c_str());
        return 2;
    }
    bool schema_ok = mtp.aligned_data != nullptr && target.embed.trellis &&
                     target.lm_head.trellis && target.lm_head.bits == 5;
    std::printf("P5E1B setup: mtp_tensors=%llu aligned_copy_present=%d target_lm_head_K=%d\n",
                (unsigned long long)mtp.total_tensors,
                mtp.aligned_data != nullptr ? 1 : 0, target.lm_head.bits);
    ok = ok && schema_ok;

    // ---- Decoded target embed table (rows 0..255) as F16 on GPU ----
    constexpr int kEmbRows = 256;
    std::vector<uint16_t> emb_f16(size_t(kEmbRows) * 2048);
    std::vector<float> emb_f32(size_t(kEmbRows) * 2048);
    {
        std::vector<float> row(2048);
        for (int t = 0; t < kEmbRows; ++t) {
            embed_decode_row(target.embed, t, row.data());
            for (int j = 0; j < 2048; ++j) {
                const uint16_t hb = float_to_half_bits(row[size_t(j)]);
                emb_f16[size_t(t) * 2048 + size_t(j)] = hb;
                emb_f32[size_t(t) * 2048 + size_t(j)] = half_to_float(hb);
            }
        }
    }
    uint16_t* embed_dev = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&embed_dev), emb_f16.size() * 2),
               "embed_dev");
    check_cuda(cudaMemcpyAsync(embed_dev, emb_f16.data(), emb_f16.size() * 2,
                               cudaMemcpyHostToDevice, stream), "embed upload");

    // ---- Target lm_head native 5-bit EXL3 on GPU ----
    Exl3Gpu lm{};
    {
        const Exl3MatrixHost& lh = target.lm_head;
        lm.I = lh.I;
        lm.O = lh.O;
        lm.bits = lh.bits;
        const size_t tr_bytes = size_t(lh.trellis_bytes());
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&lm.trellis), tr_bytes), "lm trellis");
        check_cuda(cudaMemcpyAsync(lm.trellis, lh.trellis, tr_bytes, cudaMemcpyHostToDevice,
                                   stream), "lm trellis up");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&lm.suh), size_t(lh.I) * 2), "lm suh");
        check_cuda(cudaMemcpyAsync(lm.suh, lh.suh, size_t(lh.I) * 2, cudaMemcpyHostToDevice,
                                   stream), "lm suh up");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&lm.svh), size_t(lh.O) * 2), "lm svh");
        check_cuda(cudaMemcpyAsync(lm.svh, lh.svh, size_t(lh.O) * 2, cudaMemcpyHostToDevice,
                                   stream), "lm svh up");
    }
    LmHeadContext lm_s;
    if (!lm_head_context_init(lm_s, 1, stream, err)) {
        std::printf("P5E1B setup lm_head_context_init FAIL: %s\n", err.c_str());
        return 2;
    }

    // ---- Cold engine layer-40 pool (256 MTP experts, trunk_slots=0) ----
    constexpr int n_slots = 256;
    const size_t w_per = kInt8WeightBytesPerExpert;
    const size_t meta_per = kInt8MetaEntriesPerExpert;
    const size_t pool_bytes = size_t(n_slots) * kInt8ExpertBytes;
    void* raw = nullptr;
    bool alloc_ok = posix_memalign(&raw, size_t(2) << 20, pool_bytes) == 0 && raw;
    if (alloc_ok) {
#if defined(MADV_HUGEPAGE)
        (void)madvise(raw, pool_bytes, MADV_HUGEPAGE);
#endif
    }
    if (!alloc_ok) {
        std::printf("P5E1B cold pool alloc FAIL %.1f MiB\n", double(pool_bytes) / 1048576.0);
        return 2;
    }
    int8_t* W_pool = reinterpret_cast<int8_t*>(raw);
    uint16_t* S_pool = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(raw) +
                                                   size_t(n_slots) * w_per);
    int16_t* R_pool = reinterpret_cast<int16_t*>(reinterpret_cast<uint8_t*>(raw) +
                                                 size_t(n_slots) * w_per +
                                                 size_t(n_slots) * meta_per * 2);
    // MTP expert FP16 suh/svh persistence is now owned by MtpGpu: pass the
    // MtpModel expert array views directly so mtp_gpu_init() can repoint them
    // at g.expert_suh/expert_svh before releasing m.aligned_data.
    if (mtp.experts.size() != size_t(n_slots)) {
        std::printf("P5E1B setup mtp.experts size FAIL %zu\n", mtp.experts.size());
        return 2;
    }
    ColdExpertEngine* engine = nullptr;
    if (!cold_engine_init_pool_ext(engine, mtp.experts.data(), n_slots, W_pool, S_pool,
                                   R_pool, true, 0, 256, err)) {
        std::printf("P5E1B cold engine init FAIL: %s\n", err.c_str());
        return 2;
    }

    // ---- (a) mtp_gpu_init ----
    MtpGpu g;
    mtp_gpu_set_cold_pool(g, W_pool, S_pool, R_pool);
    VramPlanConfig pcfg;
    pcfg.max_ctx_tokens = 8192;
    pcfg.use_mtp = true;
    const VramPlan plan = plan_vram(pcfg);
    double init_ms = 0.0;
    bool init_ok = false;
    {
        const auto t0 = Clock::now();
        init_ok = mtp_gpu_init(g, mtp, *engine, 8192, 128, stream, err, nullptr);
        check_cuda(cudaStreamSynchronize(stream), "init sync");
        init_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }
    const bool a_ok = init_ok && g.initialized && mtp.aligned_data == nullptr &&
                      g.dense_bytes <= plan.mtp_dense_bytes &&
                      g.kv_bytes == plan.mtp_kv_cache_bytes && g.scratch_bytes > 0 &&
                      !g.borrowed_dense_dec && !g.borrowed_dense_pre && !g.borrowed_rs_dec &&
                      !g.borrowed_moe && !g.borrowed_qsa_prefill && !g.borrowed_hc;
    const uint64_t scratch_standalone = g.scratch_bytes;
    std::printf("UNIT P5E1B (a) init: %s time=%.2f ms aligned_data_freed=%d dense=%.4f MiB "
                "(budget=%.4f) kv=%.4f MiB (plan=%.4f) scratch=%.4f MiB total=%.4f MiB\n",
                a_ok ? "PASS" : "FAIL", init_ms, mtp.aligned_data == nullptr ? 1 : 0,
                double(g.dense_bytes) / 1048576.0, double(plan.mtp_dense_bytes) / 1048576.0,
                double(g.kv_bytes) / 1048576.0, double(plan.mtp_kv_cache_bytes) / 1048576.0,
                double(g.scratch_bytes) / 1048576.0,
                double(g.dense_bytes + g.kv_bytes + g.scratch_bytes) / 1048576.0);
    if (!init_ok) std::printf("  init err: %s\n", err.c_str());
    ok = ok && a_ok;
    if (!init_ok) return 2;

    cold_engine_arm(engine);
    mtp_gpu_reset(g, stream);
    check_cuda(cudaStreamSynchronize(stream), "reset");

    // ---- (b) step pos=0..7 finite + pos=0 CPU-reference parity ----
    const uint32_t ids8[8] = {3, 17, 42, 88, 7, 120, 77, 200};
    std::vector<float> h_in8(size_t(8) * 8192);
    {
        Rng rng;
        rng.s = 0x123456789abcdefull;
        for (float& v : h_in8) v = float(rng.normal() * 0.5);
    }
    float* h_in8_dev = nullptr;
    float* R_out_dev = nullptr;
    float* h_head_dev = nullptr;
    uint32_t* out_tok_dev = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&h_in8_dev), h_in8.size() * 4), "h_in8");
    check_cuda(cudaMemcpyAsync(h_in8_dev, h_in8.data(), h_in8.size() * 4,
                               cudaMemcpyHostToDevice, stream), "h_in8 up");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&R_out_dev), 8192 * 4), "R_out");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&h_head_dev), 2048 * 4), "h_head");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&out_tok_dev), 4), "out_tok");

    // Fast KV-refresh check: lm_head == nullptr skips head_hc/lm_head completely.
    {
        std::vector<float> sentinel(2048, 1234.5f), hh_chk(2048);
        check_cuda(cudaMemcpyAsync(h_head_dev, sentinel.data(), 2048 * 4,
                                   cudaMemcpyHostToDevice, stream), "sentinel up");
        std::vector<float> r_chk(8192);
        mtp_gpu_step(g, embed_dev, nullptr, nullptr, *engine, h_in8_dev, ids8[0], 0,
                     R_out_dev, h_head_dev, out_tok_dev, stream);
        check_cuda(cudaMemcpyAsync(r_chk.data(), R_out_dev, 8192 * 4,
                                   cudaMemcpyDeviceToHost, stream), "r_chk dn");
        check_cuda(cudaMemcpyAsync(hh_chk.data(), h_head_dev, 2048 * 4,
                                   cudaMemcpyDeviceToHost, stream), "hh_chk dn");
        check_cuda(cudaStreamSynchronize(stream), "fast refresh sync");
        bool skipped = true;
        for (float v : hh_chk) skipped = skipped && (v == 1234.5f);
        const bool r_ok = finite_f32(r_chk.data(), r_chk.size());
        const bool fast_ok = skipped && r_ok;
        std::printf("UNIT P5E1B (b1) fast KV refresh (lm_head=nullptr): %s head_hc_skipped=%d "
                    "R_finite=%d\n", fast_ok ? "PASS" : "FAIL", skipped ? 1 : 0,
                    r_ok ? 1 : 0);
        ok = ok && fast_ok;
    }
    mtp_gpu_reset(g, stream);
    check_cuda(cudaStreamSynchronize(stream), "reset2");

    float* R_seq_dev = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&R_seq_dev), size_t(16) * 8192 * 4),
               "R_seq");

    std::vector<std::vector<float>> R_out(8, std::vector<float>(8192));
    std::vector<float> h_head0(2048);
    bool step_finite = true, tok_range = true;
    for (int pos = 0; pos < 8; ++pos) {
        mtp_gpu_step(g, embed_dev, &lm, &lm_s, *engine, h_in8_dev + size_t(pos) * 8192,
                     ids8[pos], pos, R_out_dev, h_head_dev, out_tok_dev, stream);
        check_cuda(cudaMemcpyAsync(R_out[size_t(pos)].data(), R_out_dev, 8192 * 4,
                                   cudaMemcpyDeviceToHost, stream), "R dn");
        if (pos == 0)
            check_cuda(cudaMemcpyAsync(h_head0.data(), h_head_dev, 2048 * 4,
                                       cudaMemcpyDeviceToHost, stream), "hh dn");
        uint32_t tok = 0;
        check_cuda(cudaMemcpyAsync(&tok, out_tok_dev, 4, cudaMemcpyDeviceToHost, stream),
                   "tok dn");
        check_cuda(cudaStreamSynchronize(stream), "step sync");
        step_finite = step_finite && finite_f32(R_out[size_t(pos)].data(), 8192) &&
                      finite_f32(h_head0.data(), 2048);
        tok_range = tok_range && tok < uint32_t(Qwen4Config::kVocab);
    }
    std::printf("UNIT P5E1B (b2) steps pos=0..7: %s finite=%d lm_head_argmax_in_range=%d\n",
                (step_finite && tok_range) ? "PASS" : "FAIL", step_finite ? 1 : 0,
                tok_range ? 1 : 0);
    ok = ok && step_finite && tok_range;

    // ---- (b3) independent CPU reference at pos=0 ----
    bool ref_ok = false;
    {
        const auto t0 = Clock::now();
        // Init released mtp.aligned_data (required); map a private reference
        // copy of mtp4.safetensors for the CPU oracle only, then drop it.
        MtpModel ref_mtp;
        if (!load_mtp_schema(model_dir, ref_mtp, err)) {
            std::printf("P5E1B (b3) ref load_mtp_schema FAIL: %s\n", err.c_str());
            return 2;
        }
        // Dequant needed matrices with the host oracle helper.
        std::vector<const Exl3MatrixHost*> mats = {
            &ref_mtp.fc_embedding, &ref_mtp.fc_hidden, &ref_mtp.layer0.qsa.q_proj,
            &ref_mtp.layer0.qsa.v_proj, &ref_mtp.layer0.qsa.o_proj, &ref_mtp.layer0.shared.gate_proj,
            &ref_mtp.layer0.shared.up_proj, &ref_mtp.layer0.shared.down_proj};
        std::vector<std::vector<double>> W;
        dequant_parallel(mats, W);
        const auto& Wfce = W[0];
        const auto& Wfch = W[1];
        const auto& Wq = W[2];
        const auto& Wv = W[3];
        const auto& Wo = W[4];
        const auto& Wshg = W[5];
        const auto& Wshu = W[6];
        const auto& Wshd = W[7];

        // gamma = 1 + w (match GPU f32 values); pre_fc_norm_embedding is BF16,
        // pre_fc_norm_hidden is F16.
        std::vector<double> g_emb(2048), g_hid(8192);
        for (int i = 0; i < 2048; ++i) {
            const uint32_t u = uint32_t(ref_mtp.pre_fc_norm_embedding[i]) << 16;
            float f;
            std::memcpy(&f, &u, 4);
            g_emb[size_t(i)] = double(1.0f + f);
        }
        for (int i = 0; i < 8192; ++i)
            g_hid[size_t(i)] = double(1.0f + half_to_float(ref_mtp.pre_fc_norm_hidden[i]));

        // Input fusion
        std::vector<double> e_norm(2048), e(2048), h_norm(8192), R(8192);
        {
            const float* er = &emb_f32[size_t(ids8[0]) * 2048];
            double ss = 0.0;
            for (int j = 0; j < 2048; ++j) ss += double(er[j]) * double(er[j]);
            const double inv = 1.0 / std::sqrt(ss / 2048.0 + 1e-6);
            for (int j = 0; j < 2048; ++j)
                e_norm[size_t(j)] = double(er[j]) * inv * g_emb[size_t(j)];
            matvec_f64(Wfce, 2048, 2048, e_norm.data(), e.data());
            const float* hr = &h_in8[0];
            ss = 0.0;
            for (int j = 0; j < 8192; ++j) ss += double(hr[j]) * double(hr[j]);
            const double inv8 = 1.0 / std::sqrt(ss / 8192.0 + 1e-6);
            for (int j = 0; j < 8192; ++j)
                h_norm[size_t(j)] = double(hr[j]) * inv8 * g_hid[size_t(j)];
            std::vector<double> tmp(2048);
            for (int s = 0; s < 4; ++s) {
                matvec_f64(Wfch, 2048, 2048, &h_norm[size_t(s) * 2048], tmp.data());
                for (int o = 0; o < 2048; ++o)
                    R[size_t(s) * 2048 + size_t(o)] = tmp[size_t(o)] + e[size_t(o)];
            }
        }
        // attn HC mix (read only)
        std::vector<double> mixed(2048), inj(4);
        hc_mix_combine_oracle(ref_mtp.layer0.hc_attn, R.data(), nullptr, 1, mixed.data(), nullptr,
                              inj.data(), nullptr);
        // QSA at pos=0 (single key):
        //   gate = q_proj second 256 per head ; attn output = INT8-dequantized V
        std::vector<double> qproj(8192), vproj(512), vdeq(512), gated(4096), attn_out(2048);
        matvec_f64(Wq, 8192, 2048, mixed.data(), qproj.data());
        matvec_f64(Wv, 512, 2048, mixed.data(), vproj.data());
        for (int g = 0; g < 2; ++g) {
            for (int grp = 0; grp < 8; ++grp) {
                const int base = g * 256 + grp * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i)
                    amax = std::max(amax, std::fabs(float(vproj[size_t(base + i)])));
                const uint16_t sb = float_to_half_bits(amax * (1.0f / 127.0f));
                const float s = half_to_float(sb);
                for (int i = 0; i < 32; ++i) {
                    const float fv = float(vproj[size_t(base + i)]);
                    int qi = (s > 0.0f) ? int(std::lrintf(fv / s)) : 0;
                    qi = std::max(-127, std::min(127, qi));
                    vdeq[size_t(base + i)] = double(qi) * double(s);
                }
            }
        }
        for (int h = 0; h < 16; ++h) {
            const int g = h >> 3;
            for (int d = 0; d < 256; ++d) {
                const double gate = qproj[size_t(h) * 512 + 256 + size_t(d)];
                gated[size_t(h) * 256 + size_t(d)] =
                    vdeq[size_t(g) * 256 + size_t(d)] * sigmoid_d(gate);
            }
        }
        matvec_f64(Wo, 2048, 4096, gated.data(), attn_out.data());
        // combine attn into R
        std::vector<double> R_attn(8192);
        for (int s = 0; s < 4; ++s)
            for (int j = 0; j < 2048; ++j)
                R_attn[size_t(s) * 2048 + size_t(j)] =
                    R[size_t(s) * 2048 + size_t(j)] +
                    attn_out[size_t(j)] * inj[size_t(s)];
        // mlp HC mix
        std::vector<double> mixed_mlp(2048), inj_mlp(4);
        hc_mix_combine_oracle(ref_mtp.layer0.hc_mlp, R_attn.data(), nullptr, 1,
                              mixed_mlp.data(), nullptr, inj_mlp.data(), nullptr);
        // router top-8
        int top8[8];
        double w8[8];
        {
            std::vector<std::pair<double, int>> sc(256);
            for (int e = 0; e < 256; ++e) {
                const uint16_t* rrow = ref_mtp.layer0.router + size_t(e) * 2048;
                double s = 0.0;
                for (int j = 0; j < 2048; ++j)
                    s += double(half_to_float(rrow[j])) * mixed_mlp[size_t(j)];
                sc[size_t(e)] = {s, e};
            }
            std::sort(sc.begin(), sc.end(),
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            const double mx = sc[0].first;
            double ws = 0.0;
            for (int k = 0; k < 8; ++k) {
                top8[k] = sc[size_t(k)].second;
                w8[k] = std::exp(sc[size_t(k)].first - mx);
                ws += w8[k];
            }
            for (int k = 0; k < 8; ++k) w8[k] /= ws;
        }
        // shared expert
        std::vector<double> sh_g(512), sh_u(512), sh_h(512), mlp_out(2048);
        matvec_f64(Wshg, 512, 2048, mixed_mlp.data(), sh_g.data());
        matvec_f64(Wshu, 512, 2048, mixed_mlp.data(), sh_u.data());
        for (int i = 0; i < 512; ++i)
            sh_h[size_t(i)] = (sh_g[size_t(i)] * sigmoid_d(sh_g[size_t(i)])) * sh_u[size_t(i)];
        matvec_f64(Wshd, 2048, 512, sh_h.data(), mlp_out.data());
        double gate_scalar = 0.0;
        for (int j = 0; j < 2048; ++j)
            gate_scalar +=
                double(half_to_float(ref_mtp.layer0.shared.gate_weight[j])) * mixed_mlp[size_t(j)];
        const double sg = sigmoid_d(gate_scalar);
        std::vector<double> sh_gated_cpu(2048);
        for (int j = 0; j < 2048; ++j) {
            sh_gated_cpu[size_t(j)] = mlp_out[size_t(j)] * sg;
        }
        mlp_out = sh_gated_cpu;
        // routed experts top-8 (parallel per expert)
        std::vector<std::vector<double>> eout(8, std::vector<double>(2048));
        {
            std::vector<std::thread> th;
            for (int k = 0; k < 8; ++k) {
                th.emplace_back([&, k] {
                    const ExpertHost& ex = ref_mtp.experts[size_t(top8[k])];
                    std::vector<double> wg, wu, wd;
                    dequant_full_f64(ex.gate, wg);
                    dequant_full_f64(ex.up, wu);
                    dequant_full_f64(ex.down, wd);
                    std::vector<double> g512(512), u512(512), h512(512);
                    matvec_f64(wg, 512, 2048, mixed_mlp.data(), g512.data());
                    matvec_f64(wu, 512, 2048, mixed_mlp.data(), u512.data());
                    for (int i = 0; i < 512; ++i)
                        h512[size_t(i)] =
                            (g512[size_t(i)] * sigmoid_d(g512[size_t(i)])) * u512[size_t(i)];
                    matvec_f64(wd, 2048, 512, h512.data(), eout[size_t(k)].data());
                });
            }
            for (auto& t : th) t.join();
        }
        for (int k = 0; k < 8; ++k)
            for (int j = 0; j < 2048; ++j)
                mlp_out[size_t(j)] += w8[k] * eout[size_t(k)][size_t(j)];
        // final residual + head HC read
        std::vector<double> R_cpu(8192), h_head_cpu(2048);
        for (int s = 0; s < 4; ++s)
            for (int j = 0; j < 2048; ++j)
                R_cpu[size_t(s) * 2048 + size_t(j)] =
                    R_attn[size_t(s) * 2048 + size_t(j)] +
                    mlp_out[size_t(j)] * inj_mlp[size_t(s)];
        hc_mix_combine_oracle(ref_mtp.head_hc, R_cpu.data(), nullptr, 1, h_head_cpu.data(),
                              nullptr, nullptr, nullptr);

        std::vector<double> gpu_R(R_out[0].begin(), R_out[0].end());
        std::vector<double> gpu_h(h_head0.begin(), h_head0.end());
        const CosParity pr = compare_vec(gpu_R, R_cpu);
        const CosParity ph = compare_vec(gpu_h, h_head_cpu);
        const double cpu_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        ref_ok = pr.cos > 0.995 && ph.cos > 0.995 && std::isfinite(pr.cos) &&
                 std::isfinite(ph.cos);
        std::printf("UNIT P5E1B (b3) pos=0 CPU ref: %s R_out cos=%.7f rel_l2=%.6g | "
                    "h_head cos=%.7f rel_l2=%.6g cpu_time=%.1f ms\n",
                    ref_ok ? "PASS" : "FAIL", pr.cos, pr.rel_l2, ph.cos, ph.rel_l2, cpu_ms);
    }
    ok = ok && ref_ok;

    // ---- (b4) mtp_gpu_step_devtok: device-chained steps exact vs scalar ----
    bool devtok_ok = false;
    uint32_t tok0_scalar = 0;
    {
        constexpr int kChain = 8;
        uint32_t* tok_dev = nullptr;
        uint32_t* chain_toks_dev = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&tok_dev), 4), "tok_dev");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&chain_toks_dev), kChain * 4),
                   "chain_toks_dev");
        std::vector<float> R_scalar;
        R_scalar.reserve(size_t(kChain) * 8192);
        std::vector<uint32_t> toks_scalar(static_cast<size_t>(kChain), 0);
        mtp_gpu_reset(g, stream);
        check_cuda(cudaStreamSynchronize(stream), "devtok reset A");
        uint32_t cur = ids8[0];
        for (int i = 0; i < kChain; ++i) {
            mtp_gpu_step(g, embed_dev, &lm, &lm_s, *engine,
                         h_in8_dev + size_t(i) * 8192, cur, i, R_out_dev, h_head_dev,
                         out_tok_dev, stream);
            std::vector<float> tmp(8192);
            uint32_t got = 0;
            check_cuda(cudaMemcpyAsync(tmp.data(), R_out_dev, 8192 * 4,
                                       cudaMemcpyDeviceToHost, stream), "dR scalar");
            check_cuda(cudaMemcpyAsync(&got, out_tok_dev, 4, cudaMemcpyDeviceToHost, stream),
                       "dTok scalar");
            check_cuda(cudaStreamSynchronize(stream), "devtok scalar sync");
            toks_scalar[size_t(i)] = got;
            R_scalar.insert(R_scalar.end(), tmp.begin(), tmp.end());
            cur = got;
        }
        tok0_scalar = toks_scalar[0];
        // Device-chained run: seed once, then only on-stream D2D token chaining;
        // a single host synchronization at the end.
        mtp_gpu_reset(g, stream);
        check_cuda(cudaMemcpyAsync(tok_dev, &ids8[0], 4, cudaMemcpyHostToDevice, stream),
                   "seed tok");
        for (int i = 0; i < kChain; ++i) {
            mtp_gpu_step_devtok(g, embed_dev, &lm, &lm_s, *engine,
                                h_in8_dev + size_t(i) * 8192, tok_dev, i,
                                R_seq_dev + size_t(i) * 8192, h_head_dev, out_tok_dev,
                                stream);
            check_cuda(cudaMemcpyAsync(chain_toks_dev + i, out_tok_dev, 4,
                                       cudaMemcpyDeviceToDevice, stream), "rec tok");
            if (i + 1 < kChain)
                check_cuda(cudaMemcpyAsync(tok_dev, out_tok_dev, 4,
                                           cudaMemcpyDeviceToDevice, stream), "chain tok");
        }
        check_cuda(cudaStreamSynchronize(stream), "devtok chain sync");
        std::vector<float> R_dev(size_t(kChain) * 8192);
        std::vector<uint32_t> toks_dev(static_cast<size_t>(kChain), 0);
        check_cuda(cudaMemcpyAsync(R_dev.data(), R_seq_dev, R_dev.size() * 4,
                                   cudaMemcpyDeviceToHost, stream), "dR devtok");
        check_cuda(cudaMemcpyAsync(toks_dev.data(), chain_toks_dev, kChain * 4,
                                   cudaMemcpyDeviceToHost, stream), "dtok devtok");
        check_cuda(cudaStreamSynchronize(stream), "devtok read sync");
        const bool eq_r = std::memcmp(R_scalar.data(), R_dev.data(), R_scalar.size() * 4) == 0;
        const bool eq_tok = (toks_scalar == toks_dev);
        devtok_ok = eq_r && eq_tok;
        std::printf("UNIT P5E1B (b4) devtok chain(%d, single host sync): %s "
                    "R_bit_exact=%d tokens_equal=%d\n",
                    kChain, devtok_ok ? "PASS" : "FAIL", eq_r ? 1 : 0, eq_tok ? 1 : 0);
        cudaFree(tok_dev);
        cudaFree(chain_toks_dev);
    }
    ok = ok && devtok_ok;

    // ---- (c) chunk M=16 vs 16 sequential steps: R_out + KV parity ----
    constexpr int kChunk = 16;
    std::vector<uint32_t> ids16(kChunk);
    for (int m = 0; m < kChunk; ++m) ids16[size_t(m)] = uint32_t((m * 37 + 11) & 255);
    std::vector<float> h_in16(size_t(kChunk) * 8192);
    {
        Rng rng;
        rng.s = 0xfeedfacecafebeefull;
        for (float& v : h_in16) v = float(rng.normal() * 0.5);
    }
    float* h_in16_dev = nullptr;
    uint32_t* ids16_dev = nullptr;
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&h_in16_dev), h_in16.size() * 4), "h16");
    check_cuda(cudaMemcpyAsync(h_in16_dev, h_in16.data(), h_in16.size() * 4,
                               cudaMemcpyHostToDevice, stream), "h16 up");
    check_cuda(cudaMalloc(reinterpret_cast<void**>(&ids16_dev), kChunk * 4), "ids16");
    check_cuda(cudaMemcpyAsync(ids16_dev, ids16.data(), kChunk * 4, cudaMemcpyHostToDevice,
                               stream), "ids16 up");

    std::vector<float> R_chunk(size_t(kChunk) * 8192);
    std::vector<int8_t> kpA, vpA, ipA;
    std::vector<uint16_t> ksA, vsA, isA;
    const size_t kp_bytes = size_t(g.pages) * 128 * 512;
    const size_t ks_bytes = size_t(g.pages) * 128 * 16 * 2;
    const size_t ip_bytes = size_t(g.pages) * 128 * 256;
    const size_t is_bytes = size_t(g.pages) * 128 * 8 * 2;
    auto copy_kv_to = [&](std::vector<int8_t>& kp, std::vector<uint16_t>& ks,
                          std::vector<int8_t>& vp, std::vector<uint16_t>& vs,
                          std::vector<int8_t>& ip, std::vector<uint16_t>& is) {
        kp.resize(kp_bytes);
        ks.resize(ks_bytes / 2);
        vp.resize(kp_bytes);
        vs.resize(ks_bytes / 2);
        ip.resize(ip_bytes);
        is.resize(is_bytes / 2);
        check_cuda(cudaMemcpyAsync(kp.data(), g.qsa_layer.k_pool, kp_bytes,
                                   cudaMemcpyDeviceToHost, stream), "kp");
        check_cuda(cudaMemcpyAsync(ks.data(), g.qsa_layer.k_scale, ks_bytes,
                                   cudaMemcpyDeviceToHost, stream), "ks");
        check_cuda(cudaMemcpyAsync(vp.data(), g.qsa_layer.v_pool, kp_bytes,
                                   cudaMemcpyDeviceToHost, stream), "vp");
        check_cuda(cudaMemcpyAsync(vs.data(), g.qsa_layer.v_scale, ks_bytes,
                                   cudaMemcpyDeviceToHost, stream), "vs");
        check_cuda(cudaMemcpyAsync(ip.data(), g.qsa_layer.idx_pool, ip_bytes,
                                   cudaMemcpyDeviceToHost, stream), "ip");
        check_cuda(cudaMemcpyAsync(is.data(), g.qsa_layer.idx_scale, is_bytes,
                                   cudaMemcpyDeviceToHost, stream), "is");
    };
    std::vector<float> R_seq(size_t(kChunk) * 8192);
    std::vector<int8_t> kpB, vpB, ipB;
    std::vector<uint16_t> ksB, vsB, isB;
    double chunk16_ms = 0.0;
    {
        mtp_gpu_reset(g, stream);
        check_cuda(cudaStreamSynchronize(stream), "reset A");
        const auto t0 = Clock::now();
        mtp_gpu_prefill_chunk(g, embed_dev, *engine, h_in16_dev, ids16_dev, kChunk, 0, stream);
        check_cuda(cudaStreamSynchronize(stream), "chunk16 sync");
        chunk16_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        check_cuda(cudaMemcpyAsync(R_chunk.data(), g.r_mtp, R_chunk.size() * 4,
                                   cudaMemcpyDeviceToHost, stream), "R_chunk dn");
        copy_kv_to(kpA, ksA, vpA, vsA, ipA, isA);
        check_cuda(cudaStreamSynchronize(stream), "kv A sync");
    }
    {
        mtp_gpu_reset(g, stream);
        check_cuda(cudaStreamSynchronize(stream), "reset B");
        for (int m = 0; m < kChunk; ++m) {
            mtp_gpu_step(g, embed_dev, nullptr, nullptr, *engine,
                         h_in16_dev + size_t(m) * 8192, ids16[size_t(m)], m,
                         R_seq_dev + size_t(m) * 8192, nullptr, nullptr, stream);
        }
        check_cuda(cudaMemcpyAsync(R_seq.data(), R_seq_dev, R_seq.size() * 4,
                                   cudaMemcpyDeviceToHost, stream), "R_seq dn");
        copy_kv_to(kpB, ksB, vpB, vsB, ipB, isB);
        check_cuda(cudaStreamSynchronize(stream), "seq sync");
    }
    const CosParity pr16 = compare_f32(R_chunk, R_seq);
    std::vector<double> kA, vA, iA, kB, vB, iB;
    decode_kv_prefix(kpA, ksA, vpA, vsA, ipA, isA, kChunk, kA, vA, iA);
    decode_kv_prefix(kpB, ksB, vpB, vsB, ipB, isB, kChunk, kB, vB, iB);
    const CosParity pk = compare_vec(kA, kB);
    const CosParity pv = compare_vec(vA, vB);
    const CosParity pi = compare_vec(iA, iB);
    const bool finite16 = finite_f32(R_chunk.data(), R_chunk.size());
    const bool c_ok = finite16 && pr16.cos > 0.998 && pk.cos > 0.998 && pv.cos > 0.998 &&
                      pi.cos > 0.998;
    std::printf("UNIT P5E1B (c) chunk16 vs sequential: %s R cos=%.7f rel_l2=%.6g | "
                "KV cos K=%.7f V=%.7f idx=%.7f (chunk16=%.2f ms)\n",
                c_ok ? "PASS" : "FAIL", pr16.cos, pr16.rel_l2, pk.cos, pv.cos, pi.cos,
                chunk16_ms);
    ok = ok && c_ok;

    // ---- latency: single-step without/with lm_head + M=128 prefill chunk ----
    std::vector<double> step_no_lm, step_lm;
    {
        mtp_gpu_reset(g, stream);
        check_cuda(cudaStreamSynchronize(stream), "reset timing");
        // warm-up 4 steps
        for (int i = 0; i < 4; ++i) {
            mtp_gpu_step(g, embed_dev, nullptr, nullptr, *engine,
                         h_in16_dev + size_t(i) * 8192, ids16[size_t(i)], i, R_out_dev,
                         nullptr, nullptr, stream);
        }
        check_cuda(cudaStreamSynchronize(stream), "warm sync");
        for (int i = 0; i < 24; ++i) {
            const int pos = 4 + i;
            const auto t0 = Clock::now();
            mtp_gpu_step(g, embed_dev, nullptr, nullptr, *engine,
                         h_in16_dev + size_t(i % kChunk) * 8192, ids16[size_t(i % kChunk)],
                         pos, R_out_dev, nullptr, nullptr, stream);
            check_cuda(cudaStreamSynchronize(stream), "step no-lm sync");
            step_no_lm.push_back(
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        mtp_gpu_reset(g, stream);
        check_cuda(cudaStreamSynchronize(stream), "reset timing2");
        for (int i = 0; i < 2; ++i) {
            mtp_gpu_step(g, embed_dev, &lm, &lm_s, *engine,
                         h_in16_dev + size_t(i) * 8192, ids16[size_t(i)], i, R_out_dev,
                         h_head_dev, out_tok_dev, stream);
        }
        check_cuda(cudaStreamSynchronize(stream), "warm lm sync");
        for (int i = 0; i < 12; ++i) {
            const int pos = 2 + i;
            const auto t0 = Clock::now();
            mtp_gpu_step(g, embed_dev, &lm, &lm_s, *engine,
                         h_in16_dev + size_t(i % kChunk) * 8192, ids16[size_t(i % kChunk)],
                         pos, R_out_dev, h_head_dev, out_tok_dev, stream);
            check_cuda(cudaStreamSynchronize(stream), "step lm sync");
            step_lm.push_back(
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
    }
    std::vector<double> chunk128_ms;
    {
        constexpr int kBig = 128;
        std::vector<float> h_in128(size_t(kBig) * 8192);
        std::vector<uint32_t> ids128(kBig);
        Rng rng;
        rng.s = 0x0badc0de12345678ull;
        for (float& v : h_in128) v = float(rng.normal() * 0.5);
        for (int m = 0; m < kBig; ++m) ids128[size_t(m)] = uint32_t((m * 13 + 5) & 255);
        float* h128_dev = nullptr;
        uint32_t* i128_dev = nullptr;
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&h128_dev), h_in128.size() * 4), "h128");
        check_cuda(cudaMemcpyAsync(h128_dev, h_in128.data(), h_in128.size() * 4,
                                   cudaMemcpyHostToDevice, stream), "h128 up");
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&i128_dev), kBig * 4), "i128");
        check_cuda(cudaMemcpyAsync(i128_dev, ids128.data(), kBig * 4, cudaMemcpyHostToDevice,
                                   stream), "i128 up");
        check_cuda(cudaStreamSynchronize(stream), "h128 up sync");
        for (int rep = 0; rep < 5; ++rep) {
            mtp_gpu_reset(g, stream);
            check_cuda(cudaStreamSynchronize(stream), "reset128");
            const auto t0 = Clock::now();
            mtp_gpu_prefill_chunk(g, embed_dev, *engine, h128_dev, i128_dev, kBig, 0, stream);
            check_cuda(cudaStreamSynchronize(stream), "chunk128 sync");
            chunk128_ms.push_back(
                std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        // verify finite output of the last chunk
        std::vector<float> r_chk(size_t(kBig) * 8192);
        check_cuda(cudaMemcpyAsync(r_chk.data(), g.r_mtp, r_chk.size() * 4,
                                   cudaMemcpyDeviceToHost, stream), "r128 dn");
        check_cuda(cudaStreamSynchronize(stream), "r128 dn sync");
        const bool big_finite = finite_f32(r_chk.data(), r_chk.size());
        std::printf("UNIT P5E1B (c2) M=128 chunk finite=%d\n", big_finite ? 1 : 0);
        ok = ok && big_finite;
        cudaFree(h128_dev);
        cudaFree(i128_dev);
    }
    std::printf("P5E1B latency: step(no lm_head) min=%.3f median=%.3f ms | "
                "step(with lm_head) min=%.3f median=%.3f ms | "
                "prefill128 min=%.3f median=%.3f ms\n",
                *std::min_element(step_no_lm.begin(), step_no_lm.end()),
                median_ms(step_no_lm),
                *std::min_element(step_lm.begin(), step_lm.end()), median_ms(step_lm),
                *std::min_element(chunk128_ms.begin(), chunk128_ms.end()),
                median_ms(chunk128_ms));

    // ---- (d) borrowed-scratch init (MtpBorrowedScratch) + runtime parity ----
    cold_engine_disarm(engine);
    cold_engine_free(engine);
    mtp_gpu_free(g);
    bool borrow_ok = false;
    {
        MtpModel mtp2;
        std::string berr;
        if (!load_mtp_schema(model_dir, mtp2, berr)) {
            std::printf("P5E1B (d) load_mtp_schema FAIL: %s\n", berr.c_str());
            return 2;
        }
        ColdExpertEngine* engine2 = nullptr;
        if (!cold_engine_init_pool_ext(engine2, mtp2.experts.data(), n_slots, W_pool, S_pool,
                                       R_pool, true, 0, 256, berr)) {
            std::printf("P5E1B (d) cold engine init FAIL: %s\n", berr.c_str());
            return 2;
        }
        DenseScratch bdd;
        PrefillDenseScratch bdp;
        RouterSharedScratch brs;
        QsaContext bqsa;
        GpuMoeContext bmoe{};
        GpuHcContext bhc{};
        bool target_ok = true;
        target_ok = target_ok && dense_scratch_init(bdd, 16, 4096, stream, berr);
        target_ok = target_ok && prefill_dense_scratch_init(bdp, 128, 8192, stream, berr);
        target_ok = target_ok && router_shared_scratch_init(brs, 16, stream, berr);
        target_ok = target_ok && qsa_context_init(bqsa, 16, 8192, stream, berr);
        target_ok = target_ok && qsa_prefill_scratch_init(bqsa, 128, stream, berr);
        target_ok = target_ok && gpu_moe_workspace_init(bmoe, stream, berr);
        target_ok = target_ok && hc_gpu_scratch_init(bhc, 16, stream, berr);
        MtpBorrowedScratch borrow;
        borrow.dense_dec = &bdd;
        borrow.dense_pre = &bdp;
        borrow.rs_dec = &brs;
        borrow.moe = &bmoe;
        borrow.qsa_prefill = &bqsa;
        borrow.hc_scratch = &bhc;
        MtpGpu g2;
        bool init2 = false;
        double init2_ms = 0.0;
        if (target_ok) {
            const auto t0 = Clock::now();
            init2 = mtp_gpu_init(g2, mtp2, *engine2, 8192, 128, stream, berr, &borrow);
            check_cuda(cudaStreamSynchronize(stream), "init2 sync");
            init2_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            if (!init2) std::printf("  borrowed init err: %s\n", berr.c_str());
        }
        const bool flags_ok2 =
            init2 && g2.borrowed_dense_dec && g2.borrowed_dense_pre && g2.borrowed_rs_dec &&
            g2.borrowed_moe && g2.borrowed_qsa_prefill && g2.borrowed_hc;
        const bool alias_ok2 =
            g2.dense_dec.bpack == bdd.bpack && g2.dense_dec.bscale == bdd.bscale &&
            g2.dense_pre.bpack == bdp.bpack && g2.dense_pre.bscale == bdp.bscale &&
            g2.dense_pre.part == bdp.part && g2.rs_dec.sh_gated == brs.sh_gated &&
            g2.rs_dec.top_weights == brs.top_weights && g2.moe.ws == bmoe.ws &&
            g2.kv_mtp.qg_l == bqsa.qg_l && g2.kv_mtp.pool_scores_l == bqsa.pool_scores_l &&
            g2.hc_attn.xn == bhc.xn && g2.hc_mlp.xn == bhc.xn && g2.hc_head.xn == bhc.xn &&
            g2.hc_attn.bpack == bhc.bpack && g2.hc_head.bpack == bhc.bpack;
        const uint64_t d2 = g2.dense_bytes;
        const uint64_t kv2 = g2.kv_bytes;
        const uint64_t sc2 = g2.scratch_bytes;
        const bool init_fields_ok =
            init2 && mtp2.aligned_data == nullptr && d2 <= plan.mtp_dense_bytes &&
            kv2 == plan.mtp_kv_cache_bytes && sc2 > 0 && sc2 < scratch_standalone;
        bool runtime_ok = false;
        if (init2) {
            cold_engine_arm(engine2);
            mtp_gpu_reset(g2, stream);
            check_cuda(cudaStreamSynchronize(stream), "reset2");
            mtp_gpu_step(g2, embed_dev, &lm, &lm_s, *engine2, h_in8_dev, ids8[0], 0,
                         R_out_dev, h_head_dev, out_tok_dev, stream);
            std::vector<float> r_b(8192);
            uint32_t tok_b = 0;
            check_cuda(cudaMemcpyAsync(r_b.data(), R_out_dev, 8192 * 4,
                                       cudaMemcpyDeviceToHost, stream), "r_b");
            check_cuda(cudaMemcpyAsync(&tok_b, out_tok_dev, 4, cudaMemcpyDeviceToHost, stream),
                       "tok_b");
            check_cuda(cudaStreamSynchronize(stream), "borrow step sync");
            const bool step_eq =
                finite_f32(r_b.data(), r_b.size()) &&
                std::memcmp(r_b.data(), R_out[0].data(), 8192 * 4) == 0 &&
                tok_b == tok0_scalar;
            uint32_t* tok_dev2 = nullptr;
            check_cuda(cudaMalloc(reinterpret_cast<void**>(&tok_dev2), 4), "tok_dev2");
            const uint32_t seed = ids8[0];
            check_cuda(cudaMemcpyAsync(tok_dev2, &seed, 4, cudaMemcpyHostToDevice, stream),
                       "seed2");
            mtp_gpu_reset(g2, stream);
            check_cuda(cudaStreamSynchronize(stream), "reset2b");
            mtp_gpu_step_devtok(g2, embed_dev, &lm, &lm_s, *engine2, h_in8_dev, tok_dev2, 0,
                                R_out_dev, h_head_dev, out_tok_dev, stream);
            std::vector<float> r_b2(8192);
            uint32_t tok_b2 = 0;
            check_cuda(cudaMemcpyAsync(r_b2.data(), R_out_dev, 8192 * 4,
                                       cudaMemcpyDeviceToHost, stream), "r_b2");
            check_cuda(cudaMemcpyAsync(&tok_b2, out_tok_dev, 4, cudaMemcpyDeviceToHost, stream),
                       "tok_b2");
            check_cuda(cudaStreamSynchronize(stream), "borrow devtok sync");
            const bool dev_eq =
                finite_f32(r_b2.data(), r_b2.size()) &&
                std::memcmp(r_b2.data(), R_out[0].data(), 8192 * 4) == 0 &&
                tok_b2 == tok0_scalar;
            cudaFree(tok_dev2);
            runtime_ok = step_eq && dev_eq;
            cold_engine_disarm(engine2);
        }
        // Free engine2 before g2 (its views point into g2's persistent scales).
        cold_engine_free(engine2);
        mtp_gpu_free(g2);
        const bool targets_intact =
            bdd.bpack != nullptr && bdd.bscale != nullptr && bdp.bpack != nullptr &&
            bdp.part != nullptr && brs.sh_gated != nullptr && bmoe.ws != nullptr &&
            bqsa.qg_l != nullptr && bqsa.pool_scores_l != nullptr && bhc.xn != nullptr &&
            bhc.bpack != nullptr;
        borrow_ok = target_ok && init_fields_ok && flags_ok2 && alias_ok2 && runtime_ok &&
                    targets_intact && !g2.initialized;
        std::printf("UNIT P5E1B (d) borrowed scratch: %s init_ms=%.2f extra_scratch=%.4f MiB "
                    "(standalone=%.4f MiB) flags=%d alias=%d runtime_parity=%d "
                    "targets_intact=%d\n",
                    borrow_ok ? "PASS" : "FAIL", init2_ms,
                    double(sc2) / 1048576.0, double(scratch_standalone) / 1048576.0,
                    flags_ok2 ? 1 : 0, alias_ok2 ? 1 : 0, runtime_ok ? 1 : 0,
                    targets_intact ? 1 : 0);
        dense_scratch_free(bdd);
        prefill_dense_scratch_free(bdp);
        router_shared_scratch_free(brs);
        qsa_prefill_scratch_free(bqsa);
        qsa_context_free(bqsa);
        gpu_moe_workspace_free(bmoe);
        hc_gpu_scratch_free(bhc);
    }
    ok = ok && borrow_ok;

    lm_head_context_free(lm_s);
    cudaFree(lm.trellis);
    cudaFree(lm.suh);
    cudaFree(lm.svh);
    cudaFree(embed_dev);
    cudaFree(h_in8_dev);
    cudaFree(h_in16_dev);
    cudaFree(ids16_dev);
    cudaFree(R_out_dev);
    cudaFree(R_seq_dev);
    cudaFree(h_head_dev);
    cudaFree(out_tok_dev);
    std::free(raw);
    cudaStreamDestroy(stream);

    std::printf("P5E1B_UNIT_GATE: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
}
