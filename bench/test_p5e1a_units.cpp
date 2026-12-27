// CitrusMaxima EXL3/MTP unit checks:
//  (a) load_mtp_schema: all 3,131 tensors of mtp4.safetensors
//  (b) K=6 EXL3 host dequant of mtp.fc_embedding / mtp.fc_hidden (finite,
//      RMS in ~0.01-0.2, parity vs independent EXL3 reference decode)
//  (c) ColdExpertEngine layer-40 MTP support: packed INT8 pool + top-8 call
//  (d) vram_planner MTP budget at 8K / 64K / 128K
#include "common/half.h"
#include "format/qwen4_model.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "memory/vram_planner.h"
#include "reference/exl3_ref.h"

#include <cuda_runtime.h>

#include <algorithm>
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

bool finite_all(const std::vector<double>& v) {
    for (double x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

bool finite_f32(const float* p, size_t n) {
    for (size_t i = 0; i < n; ++i)
        if (!std::isfinite(p[i])) return false;
    return true;
}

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

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir = "models/qwen4-exl3-4.17bpw";
    if (const char* env = std::getenv("Q4_MODEL_DIR")) model_dir = env;
    if (argc > 1) model_dir = argv[1];
    bool ok = true;
    std::string err;

    // ---------------- (a) mtp4.safetensors schema loader ----------------
    MtpModel mtp;
    if (!load_mtp_schema(model_dir, mtp, err)) {
        std::printf("UNIT P5E1A (a) load_mtp_schema: FAIL: %s\n", err.c_str());
        return 2;
    }
    bool schema_ok = mtp.total_tensors == 3131 && (mtp.file || mtp.aligned_data);
    schema_ok = schema_ok && mtp.pre_fc_norm_embedding && mtp.pre_fc_norm_hidden;
    schema_ok = schema_ok && mtp.fc_embedding.bits == 6 && mtp.fc_embedding.I == 2048 &&
                mtp.fc_embedding.O == 2048;
    schema_ok = schema_ok && mtp.fc_hidden.bits == 6 && mtp.fc_hidden.I == 2048 &&
                mtp.fc_hidden.O == 2048;
    schema_ok = schema_ok && mtp.layer0.qsa.q_proj.bits == 8 &&
                mtp.layer0.qsa.k_proj.bits == 8 && mtp.layer0.qsa.v_proj.bits == 8 &&
                mtp.layer0.qsa.o_proj.bits == 8 && mtp.layer0.qsa.index_qk_proj.bits == 8;
    schema_ok = schema_ok && mtp.layer0.qsa.q_norm && mtp.layer0.qsa.k_norm &&
                mtp.layer0.qsa.iq_norm && mtp.layer0.qsa.ik_norm;
    schema_ok = schema_ok && mtp.layer0.hc_attn.inject && mtp.layer0.hc_mlp.inject &&
                mtp.layer0.hc_attn.norm && mtp.layer0.hc_mlp.norm;
    schema_ok = schema_ok && mtp.layer0.router && mtp.layer0.shared.gate_weight;
    schema_ok = schema_ok && mtp.layer0.shared.gate_proj.bits == 8 &&
                mtp.layer0.shared.up_proj.bits == 8 && mtp.layer0.shared.down_proj.bits == 8;
    schema_ok = schema_ok && mtp.head_hc.norm && mtp.head_hc.down && mtp.head_hc.up &&
                mtp.head_hc.inject == nullptr;
    schema_ok = schema_ok && mtp.experts.size() == 256;
    for (int e = 0; e < 256 && schema_ok; ++e) {
        const ExpertHost& ex = mtp.experts[size_t(e)];
        if (ex.expert_id != e || ex.gate.bits != 4 || ex.up.bits != 4 || ex.down.bits != 4 ||
            ex.gate.I != 2048 || ex.gate.O != 512 || ex.up.I != 2048 || ex.up.O != 512 ||
            ex.down.I != 512 || ex.down.O != 2048)
            schema_ok = false;
    }
    std::printf("UNIT P5E1A (a) load_mtp_schema: %s tensors=%llu fc_bits=%d,%d experts=%zu\n",
                schema_ok ? "PASS" : "FAIL", (unsigned long long)mtp.total_tensors,
                mtp.fc_embedding.bits, mtp.fc_hidden.bits, mtp.experts.size());
    ok = ok && schema_ok;

    // ---------------- (b) K=6 EXL3 host dequant of fc_embedding/fc_hidden ----------------
    struct RefStat {
        const char* name;
        const Exl3MatrixHost* m;
        double ref_min, ref_max, ref_rms;  // independent EXL3 bit-window reference
    };
    // P5E-2: refreshed after the exl3_ref.cpp rotation-order fix (production
    // order is x -> diag(suh) -> H_I on the input axis; the old hardcoded
    // stats above were from the pre-fix order with suh applied before H_I).
    // With the fix, exl3_dequant_host_f64(m, true) matches
    // reference forward with cos=1.000000000 (rel_l2=1.72e-15) on both
    // matrices; engine MTP acceptance was 100% on edit / 90.6% on code in
    // reference runs.
    const RefStat refs[2] = {
        {"mtp.fc_embedding", &mtp.fc_embedding, -0.392299196, 0.191978024, 0.011799727},
        {"mtp.fc_hidden", &mtp.fc_hidden, -0.392621886, 1.235637904, 0.020857822},
    };
    for (const auto& r : refs) {
        std::vector<double> w;
        exl3_dequant_host_f64(*r.m, true, w);
        bool finite = finite_all(w);
        double mn = w[0], mx = w[0], ss = 0.0;
        for (double v : w) {
            mn = std::min(mn, v);
            mx = std::max(mx, v);
            ss += v * v;
        }
        const double rms = std::sqrt(ss / double(w.size()));
        // Reference parity: independent Python decode using the EXL3
        // MSB-first bit-window formula + blockwise 128 FWHT.
        const double dmn = std::fabs(mn - r.ref_min);
        const double dmx = std::fabs(mx - r.ref_max);
        const double drms = std::fabs(rms - r.ref_rms) / r.ref_rms;
        const bool pass = finite && w.size() == 2048ull * 2048ull && rms >= 0.01 && rms <= 0.2 &&
                          dmn <= 1e-4 && dmx <= 1e-4 && drms <= 1e-4;
        std::printf("UNIT P5E1A (b) %s K=6 dequant: %s finite=%d n=%zu min=%.9f max=%.9f "
                    "rms=%.9f ref_rms=%.9f d_rms_rel=%.3g d_min=%.3g d_max=%.3g\n",
                    r.name, pass ? "PASS" : "FAIL", finite ? 1 : 0, w.size(), mn, mx, rms,
                    r.ref_rms, drms, dmn, dmx);
        ok = ok && pass;
    }

    // ---------------- (c) ColdExpertEngine layer-40 MTP support ----------------
    {
        constexpr int kColdPerLayer = 1;  // simulated trunk layout: 40 slots + 256 MTP
        const int trunk_slots = kColdTrunkLayers * kColdPerLayer;  // 40
        const int mtp_slots = kColdMtpExperts;                     // 256
        const int n_slots = trunk_slots + mtp_slots;               // 296
        const size_t w_per = kInt8WeightBytesPerExpert;
        const size_t meta_per = kInt8MetaEntriesPerExpert;
        const size_t total_bytes = size_t(n_slots) * kInt8ExpertBytes;
        void* raw = nullptr;
        bool alloc_ok = posix_memalign(&raw, size_t(2) << 20, total_bytes) == 0 && raw != nullptr;
        if (alloc_ok) {
#if defined(MADV_HUGEPAGE)
            (void)madvise(raw, total_bytes, MADV_HUGEPAGE);
#endif
        }
        if (!alloc_ok) {
            std::printf("UNIT P5E1A (c) cold layer-40: FAIL allocation %.2f MiB\n",
                        double(total_bytes) / 1048576.0);
            return 2;
        }
        int8_t* W = reinterpret_cast<int8_t*>(raw);
        uint16_t* S = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(raw) +
                                                  size_t(n_slots) * w_per);
        int16_t* R = reinterpret_cast<int16_t*>(reinterpret_cast<uint8_t*>(raw) +
                                                size_t(n_slots) * w_per +
                                                size_t(n_slots) * meta_per * 2);
        // ExpertHost pool: slots 0..39 dummy (trunk), 40..295 = MTP routed experts.
        std::vector<ExpertHost> pool_experts;
        pool_experts.resize(static_cast<size_t>(n_slots));
        for (int e = 0; e < kColdMtpExperts; ++e)
            pool_experts[size_t(trunk_slots + e)] = mtp.experts[size_t(e)];

        // Pack the full 256-expert layer-40 MTP INT8 pool across 16 host threads
        // using the new batch helper (appended to the shared arena layout).
        const auto t_pack0 = std::chrono::steady_clock::now();
        {
            constexpr int kThreads = 16;
            std::vector<std::thread> th;
            for (int t = 0; t < kThreads; ++t) {
                const int e0 = (kColdMtpExperts * t) / kThreads;
                const int e1 = (kColdMtpExperts * (t + 1)) / kThreads;
                th.emplace_back([&, e0, e1] {
                    cold_pack_mtp_experts_int8(mtp.experts.data() + e0, e1 - e0,
                                               trunk_slots + e0, W, S, R);
                });
            }
            for (auto& x : th) x.join();
        }
        const double pack_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pack0).count();

        ColdExpertEngine* engine = nullptr;
        bool init_ok = cold_engine_init_pool_ext(engine, pool_experts.data(), n_slots, W, S, R, true,
                                                 trunk_slots, mtp_slots, err);
        bool eng_ok = init_ok;
        if (!init_ok) {
            std::printf("UNIT P5E1A (c) cold layer-40: FAIL init: %s\n", err.c_str());
            std::free(raw);
            return 2;
        }
        eng_ok = eng_ok && cold_engine_total_slots(engine) == n_slots &&
                 cold_engine_has_mtp_layer(engine) &&
                 cold_engine_mtp_slot_base(engine) == trunk_slots &&
                 cold_engine_layer_slot(engine, 39, 0, kColdPerLayer) == 39 &&
                 cold_engine_layer_slot(engine, 40, 0, kColdPerLayer) == trunk_slots &&
                 cold_engine_layer_slot(engine, 40, 255, kColdPerLayer) == trunk_slots + 255 &&
                 cold_engine_layer_slot(engine, 40, 256, kColdPerLayer) == -1 &&
                 cold_engine_layer_slot(engine, 41, 0, kColdPerLayer) == -1;

        // Deterministic token vector + real router top-8 over the MTP layer.
        std::vector<float> x(2048);
        Rng rng;
        for (int i = 0; i < 2048; ++i) x[size_t(i)] = float(rng.normal());
        std::vector<std::pair<double, int>> scores(256);
        for (int e = 0; e < 256; ++e) {
            const uint16_t* row = mtp.layer0.router + size_t(e) * 2048;
            double s = 0.0;
            for (int i = 0; i < 2048; ++i)
                s += double(half_to_float(row[i])) * double(x[size_t(i)]);
            scores[size_t(e)] = {s, e};
        }
        std::sort(scores.begin(), scores.end(),
                  [](const auto& a, const auto& b) { return a.first > b.first; });
        int top8[8];
        float weights[8];
        double smax = scores[0].first, wsum = 0.0;
        for (int i = 0; i < 8; ++i) {
            top8[i] = scores[size_t(i)].second;
            weights[i] = float(std::exp(scores[size_t(i)].first - smax));
            wsum += double(weights[i]);
        }
        for (int i = 0; i < 8; ++i) weights[i] = float(double(weights[i]) / wsum);

        cold_engine_arm(engine);
        std::vector<int> task_offset(9), entry_expert(8), entry_token(8, 0), entry_orig(8);
        std::vector<float> entry_weight(8);
        for (int i = 0; i < 8; ++i) {
            task_offset[size_t(i)] = i;
            entry_expert[size_t(i)] =
                cold_engine_layer_slot(engine, kColdMtpLayer, top8[i], kColdPerLayer);
            entry_orig[size_t(i)] = i;
            entry_weight[size_t(i)] = weights[i];
            if (entry_expert[size_t(i)] < 0) eng_ok = false;
        }
        task_offset[8] = 8;

        // Direct EXL3 top-8 (reference) vs INT8 VNNI top-8 on the same 7 workers.
        std::vector<double> direct_sum(2048, 0.0), int8_sum(2048, 0.0);
        cold_engine_run_host(engine, x.data(), 1, task_offset, entry_expert, entry_token,
                             entry_orig, entry_weight, kColdModeDirectExl3);
        {
            const float* p = cold_engine_partial_host(engine);
            if (!finite_f32(p, size_t(8) * 2048)) eng_ok = false;
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 2048; ++j)
                    direct_sum[size_t(j)] += double(p[size_t(i) * 2048 + size_t(j)]);
        }
        cold_engine_run_host(engine, x.data(), 1, task_offset, entry_expert, entry_token,
                             entry_orig, entry_weight, kColdModeInt8Vnni);
        {
            const float* p = cold_engine_partial_host(engine);
            if (!finite_f32(p, size_t(8) * 2048)) eng_ok = false;
            for (int i = 0; i < 8; ++i)
                for (int j = 0; j < 2048; ++j)
                    int8_sum[size_t(j)] += double(p[size_t(i) * 2048 + size_t(j)]);
        }
        const CosParity par = compare_vec(int8_sum, direct_sum);
        double ss = 0.0;
        for (double v : int8_sum) ss += v * v;
        const double out_rms = std::sqrt(ss / 2048.0);
        const bool call_ok = eng_ok && finite_all(int8_sum) && finite_all(direct_sum) &&
                             out_rms > 1e-6 && par.cos > 0.999 && par.rel_l2 < 0.05;
        std::printf("UNIT P5E1A (c) cold layer-40 MTP top-8: %s pool=%d slots (trunk=%d mtp=%d, "
                    "mtp_bytes=%.1f MiB) pack=%.3fs top8=[%d,%d,%d,%d,%d,%d,%d,%d] "
                    "out_rms=%.6f cos_vs_direct=%.9f rel_l2=%.6g\n",
                    call_ok ? "PASS" : "FAIL", n_slots, trunk_slots, mtp_slots,
                    double(kColdMtpInt8Bytes) / 1048576.0, pack_s, top8[0], top8[1], top8[2], top8[3],
                    top8[4], top8[5], top8[6], top8[7], out_rms, par.cos, par.rel_l2);
        ok = ok && call_ok;
        cold_engine_free(engine);
        std::free(raw);
    }

    // ---------------- (d) vram_planner MTP budget ----------------
    {
        const int ctxs[3] = {8192, 65536, 131072};
        const uint64_t expect_dense = 65068032ull;  // 62.05 MiB
        const uint64_t expect_kv[3] = {11141376ull, 89131008ull, 178262016ull};
        bool plan_ok = true;
        for (int i = 0; i < 3; ++i) {
            VramPlanConfig cfg;
            cfg.max_ctx_tokens = ctxs[i];
            cfg.use_mtp = false;
            VramPlan p0 = plan_vram(cfg);
            cfg.use_mtp = true;
            VramPlan p1 = plan_vram(cfg);
            const bool row_ok = p0.mtp_bytes == 0 && !p0.use_mtp && p1.use_mtp &&
                                p1.mtp_dense_bytes == expect_dense &&
                                p1.mtp_kv_cache_bytes == expect_kv[i] &&
                                p1.mtp_bytes == p1.mtp_dense_bytes + p1.mtp_kv_cache_bytes &&
                                p1.host_mtp_cold_int8_bytes == 256ull * 3244032ull;
            std::printf("UNIT P5E1A (d) ctx=%d MTP budget: %s dense=%.4f MiB kv=%.4f MiB "
                        "total=%.4f MiB host_cold=%.1f MiB hot_per_layer=%d->%d\n",
                        ctxs[i], row_ok ? "PASS" : "FAIL",
                        double(p1.mtp_dense_bytes) / 1048576.0,
                        double(p1.mtp_kv_cache_bytes) / 1048576.0,
                        double(p1.mtp_bytes) / 1048576.0,
                        double(p1.host_mtp_cold_int8_bytes) / 1048576.0, p0.hot_per_layer,
                        p1.hot_per_layer);
            plan_ok = plan_ok && row_ok;
        }
        ok = ok && plan_ok;
    }

    std::printf("P5E1A_UNIT_GATE: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 2;
}
