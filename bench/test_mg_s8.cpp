// Stage 0 exact s8 decode contract test for Muse Glimmer 1.5 30B.
// Verifies the direct-to-s8 decomposition (A_w*q_w - B_w, exact Q3_K +128
// overflow flag correction, exact IQ2_XS/IQ2_S hi/lo split) against the CPU
// FP32 dequantizer on real GGUF tensors for all 13 quantized types, and scans
// the full model for Q3_K +128 overflow events and IQ2_XS/IQ2_S n0==n1 rate.
#include "mg/mg_model.h"
#include "mg/mg_quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace mg {
struct MgS8Check {
    double max_abs = 0.0;
    double rms = 0.0;
    int nan_inf = 0;
    int elems = 0;
    uint64_t ovf_elems = 0;
    double ref_rms = 0.0;
};
bool mg_gpu_s8_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                     bool iq2_single, MgS8Check& out, std::string& err);
bool mg_gpu_s8_gemm_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                          bool iq2_single, double& max_abs, double& max_rel,
                          std::string& err);
bool mg_gpu_s8_gemm_bench(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                          bool iq2_single, int iters, double& ms, double& tops,
                          std::string& err);
bool mg_gpu_lane8_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                        double& max_abs, std::string& err);
bool mg_gpu_verify_gemm_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                              double& max_rel, std::string& err);
bool mg_gpu_s8_coarse_check(const uint8_t* host_w, uint32_t type, int O, int K, int T,
                            int group, bool magic, double& max_rel, std::string& err);
}  // namespace mg

namespace {

int g_fail = 0;
void check(bool ok, const std::string& label) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", label.c_str());
    if (!ok) ++g_fail;
}

inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

struct ScanStats {
    uint64_t q3_ovf = 0;
    uint64_t q3_elems = 0;
    uint64_t q3_zero_scales = 0;
    uint64_t q3_groups16 = 0;
    uint64_t iq2_groups = 0;
    uint64_t iq2_eq = 0;
    uint64_t iq2_sum_abs_diff = 0;
};

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    bool bench_gemm = false;
    int bench_T = 1024;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--bench-gemm") bench_gemm = true;
        else if (a == "--bench-T" && i + 1 < argc) bench_T = std::stoi(argv[++i]);
        else {
            std::fprintf(stderr, "usage: %s --model <gguf>\n", argv[0]);
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "error: --model required\n");
        return 2;
    }
    mg::MgModel model;
    std::string err;
    if (!model.open_main(model_path, err)) {
        std::fprintf(stderr, "open error: %s\n", err.c_str());
        return 1;
    }

    const uint32_t kTypes[] = {
        mg::T_Q8_0,    mg::T_Q2_0,     mg::T_Q2_K,    mg::T_Q3_K,
        mg::T_Q4_K,    mg::T_IQ2_XXS,  mg::T_IQ2_XS,  mg::T_IQ3_XXS,
        mg::T_IQ1_S,   mg::T_IQ3_S,    mg::T_IQ2_S,   mg::T_IQ4_XS,
        mg::T_IQ1_M,
    };
    const auto& tensors = model.file().tensors();
    int tested = 0;
    double worst = 0.0;
    for (uint32_t qt : kTypes) {
        const mg::MgTensor* pick = nullptr;
        for (const auto& t : tensors) {
            if (t.type == qt && t.elems() >= 8192) {
                pick = &t;
                break;
            }
        }
        if (!pick) {
            check(false, std::string("missing tensor for type ") + mg::type_name(qt));
            continue;
        }
        const int64_t be = mg::type_block_elems(qt);
        int64_t n = std::min<uint64_t>(pick->elems(), 8192);
        n = (n / be) * be;
        mg::MgS8Check ck;
        if (!mg::mg_gpu_s8_check(pick->data, qt, n, false, ck, err)) {
            check(false, std::string("s8 check: ") + err);
            continue;
        }
        const bool ok = ck.max_abs < 1e-6 && ck.nan_inf == 0;
        std::printf("s8 %-8s(%2u) tensor=%-28s n=%lld exact: max_abs=%.3e rms=%.3e "
                    "nan_inf=%d ovf=%llu\n",
                    mg::type_name(qt), qt, pick->name.c_str(), (long long)n,
                    ck.max_abs, ck.rms, ck.nan_inf, (unsigned long long)ck.ovf_elems);
        check(ok, std::string("exact s8 contract ") + mg::type_name(qt) +
                      " max_abs < 1e-6");
        // M2B fast-decode lane-8 decoder parity vs the s8 contract.
        double l8max = 0.0;
        if (mg::mg_gpu_lane8_check(pick->data, qt, n, l8max, err)) {
            std::printf("lane8 %-8s tensor=%-28s n=%lld max_abs=%.3e\n",
                        mg::type_name(qt), pick->name.c_str(), (long long)n, l8max);
            check(l8max < 1e-4, std::string("fast lane8 decoder ") + mg::type_name(qt));
        } else {
            check(false, std::string("lane8 check: ") + err);
        }
        worst = std::max(worst, ck.max_abs);
        ++tested;

        if (qt == mg::T_IQ2_XS || qt == mg::T_IQ2_S) {
            mg::MgS8Check cs;
            if (!mg::mg_gpu_s8_check(pick->data, qt, n, true, cs, err)) {
                check(false, std::string("s8 single-mma check: ") + err);
            } else {
                std::printf("s8 %-8s single-mma full-range rescale: max_abs=%.5e "
                            "rms=%.5e ref_rms=%.5e rel_rms=%.4f%% nan_inf=%d\n",
                            mg::type_name(qt), cs.max_abs, cs.rms, cs.ref_rms,
                            100.0 * cs.rms / std::max(1e-30, cs.ref_rms), cs.nan_inf);
                check(cs.nan_inf == 0, std::string("single-mma IQ2 finite ") +
                                           mg::type_name(qt));
            }
        }
    }
    // s8 GEMM numeric checks across all quantized types present (first tensor
    // of each type with >= 64 rows, 64xcols slice, T=4 synthetic activation).
    {
        const uint32_t qlist[] = {mg::T_Q8_0, mg::T_Q2_0,  mg::T_Q2_K,  mg::T_Q3_K,
                                  mg::T_Q4_K, mg::T_IQ2_XXS, mg::T_IQ2_XS, mg::T_IQ3_XXS,
                                  mg::T_IQ1_S, mg::T_IQ3_S, mg::T_IQ2_S, mg::T_IQ4_XS,
                                  mg::T_IQ1_M};
        for (uint32_t qt : qlist) {
            const mg::MgTensor* pick = nullptr;
            for (const auto& t : tensors) {
                if (t.type == qt && t.rows() >= 64 && (t.cols() % 256) == 0) {
                    pick = &t;
                    break;
                }
            }
            if (!pick) continue;
            const int O = 64, K = int(pick->cols()), T = 4;
            double ma = 0, mr = 0;
            if (!mg::mg_gpu_s8_gemm_check(pick->data, qt, O, K, T, false, ma, mr, err)) {
                check(false, std::string("s8 gemm: ") + err);
                continue;
            }
            const bool is_b = (qt == mg::T_Q2_K || qt == mg::T_Q4_K ||
                               qt == mg::T_IQ1_S || qt == mg::T_IQ1_M);
            const double lim = is_b ? 5e-2 : 1e-4;
            std::printf("s8 GEMM %-8s [%dx%d] T=%d max_abs=%.4e max_rel=%.4e\n",
                        mg::type_name(qt), O, K, T, ma, mr);
            if (ma > lim) {
                std::printf("FAIL s8 GEMM %s max_abs %.3e > %.1e\n", mg::type_name(qt),
                            ma, lim);
                ++g_fail;
            }
            if (qt == mg::T_IQ2_XS || qt == mg::T_IQ2_S) {
                double mas = 0, mrs = 0;
                if (!mg::mg_gpu_s8_gemm_check(pick->data, qt, O, K, T, true, mas, mrs,
                                              err)) {
                    check(false, std::string("s8 gemm single: ") + err);
                } else {
                    std::printf("s8 GEMM %-8s SINGLE [%dx%d] T=%d max_abs=%.4e "
                                "max_rel=%.4e\n",
                                mg::type_name(qt), O, K, T, mas, mrs);
                    if (mas > 2e-2) {
                        std::printf("FAIL s8 GEMM single %s\n", mg::type_name(qt));
                        ++g_fail;
                    }
                }
            }
        }
    }
    check(tested == 13, "all 13 quantized types tested");
    std::printf("s8 exactness summary: types=%d worst_max_abs=%.3e\n", tested, worst);

    // M2B verify-GEMM (mma.s8) vs M=1 dp4a GEMV parity per quant type.
    {
        const uint32_t qlist[] = {mg::T_Q8_0, mg::T_Q2_0,  mg::T_Q2_K,  mg::T_Q3_K,
                                  mg::T_Q4_K, mg::T_IQ2_XXS, mg::T_IQ2_XS, mg::T_IQ3_XXS,
                                  mg::T_IQ1_S, mg::T_IQ3_S, mg::T_IQ2_S, mg::T_IQ4_XS,
                                  mg::T_IQ1_M};
        for (uint32_t qt : qlist) {
            const mg::MgTensor* pick = nullptr;
            for (const auto& t : tensors) {
                if (t.type == qt && t.rows() >= 64 && t.cols() >= 512 && (t.cols() % 256) == 0) {
                    pick = &t;
                    break;
                }
            }
            if (!pick) continue;
            const int O = 64, K = 512, T = 4;
            double mr = 0.0;
            if (!mg::mg_gpu_verify_gemm_check(pick->data, qt, O, K, T, mr, err)) {
                check(false, std::string("verify gemm: ") + err);
                continue;
            }
            std::printf("verify-GEMM %-8s tensor=%-28s O=%d K=%d T=%d max_rel=%.3e\n",
                        mg::type_name(qt), pick->name.c_str(), O, K, T, mr);
            check(mr < 2e-3, std::string("verify-GEMM parity ") + mg::type_name(qt));
            // Full-K / wide-O / T=16 parity on real model weights.
            const int Of = int(std::min<int64_t>(pick->rows(), 1024));
            const int Kf = int(pick->cols());
            double mrf = 0.0;
            if (!mg::mg_gpu_verify_gemm_check(pick->data, qt, Of, Kf, 16, mrf, err)) {
                check(false, std::string("verify gemm full: ") + err);
                continue;
            }
            std::printf("verify-GEMM-full %-8s O=%d K=%d T=16 max_rel=%.3e\n",
                        mg::type_name(qt), Of, Kf, mrf);
            check(mrf < 2e-3, std::string("verify-GEMM full parity ") + mg::type_name(qt));
        }
    }

    // M5 W8A8 coarse-group prefill check: blocked dequant-to-s8 + INT8-TC
    // coarse-group GEMM vs a double CPU reference of the same per-group
    // quantized contract.
    {
        const uint32_t qlist[] = {mg::T_Q8_0, mg::T_Q2_0,  mg::T_Q2_K,  mg::T_Q3_K,
                                  mg::T_Q4_K, mg::T_IQ2_XXS, mg::T_IQ2_XS, mg::T_IQ3_XXS,
                                  mg::T_IQ1_S, mg::T_IQ3_S, mg::T_IQ2_S, mg::T_IQ4_XS,
                                  mg::T_IQ1_M};
        struct CoarseCfg { int group; bool magic; double lim; const char* name; };
        const CoarseCfg cfgs[] = {{64, false, 1e-4, "G64"},
                                  {256, false, 1e-4, "G256"},
                                  {256, true, 5e-3, "G256MAGIC"}};
        for (uint32_t qt : qlist) {
            const mg::MgTensor* pick = nullptr;
            for (const auto& t : tensors) {
                if (t.type == qt && t.rows() >= 64 && t.cols() >= 512 &&
                    (t.cols() % 512) == 0) {
                    pick = &t;
                    break;
                }
            }
            if (!pick) continue;
            const int O = 64, K = 512, T = 4;
            for (const auto& c : cfgs) {
                double mr = 0.0;
                if (!mg::mg_gpu_s8_coarse_check(pick->data, qt, O, K, T, c.group, c.magic,
                                               mr, err)) {
                    check(false, std::string("s8-coarse: ") + err);
                    continue;
                }
                std::printf("s8-coarse %-8s %-9s [%dx%d] T=%d max_rel=%.3e\n",
                            mg::type_name(qt), c.name, O, K, T, mr);
                check(mr < c.lim, std::string("s8-coarse parity ") + mg::type_name(qt) +
                                      " " + c.name);
            }
        }
    }

    // Full-model scans (CPU, mmap pointers):
    ScanStats ss;
    for (const auto& t : tensors) {
        if (t.type == mg::T_Q3_K) {
            const int64_t blocks = int64_t(t.elems()) / 256;
            ss.q3_elems += t.elems();
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* blk = t.data + b * 110;
                const uint32_t a0 = ld32(blk + 96);
                const uint32_t a1 = ld32(blk + 100);
                const uint32_t tmp = ld32(blk + 104);
                constexpr uint32_t kLo4 = 0x0f0f0f0fu;
                constexpr uint32_t kHi2 = 0x03030303u;
                uint32_t w4[4];
                w4[0] = (a0 & kLo4) | (((tmp >> 0) & kHi2) << 4);
                w4[1] = (a1 & kLo4) | (((tmp >> 2) & kHi2) << 4);
                w4[2] = ((a0 >> 4) & kLo4) | (((tmp >> 4) & kHi2) << 4);
                w4[3] = ((a1 >> 4) & kLo4) | (((tmp >> 6) & kHi2) << 4);
                ss.q3_groups16 += 16;
                for (int is = 0; is < 16; ++is) {
                    const int sbyte =
                        int((w4[is >> 2] >> (8 * (is & 3))) & 0xFFu);
                    if (sbyte != 0) continue;
                    ++ss.q3_zero_scales;
                    const int ib = is >> 1;
                    const int half = is & 1;
                    const int n128 = ib >> 2;
                    const int j = ib & 3;
                    const int shift = 2 * j;
                    const uint32_t m_bit = 1u << ib;
                    const uint8_t* q = blk + 32 + n128 * 32 + half * 16;
                    const uint8_t* hm = blk + half * 16;
                    for (int l = 0; l < 16; ++l) {
                        const int lo = (q[l] >> shift) & 3;
                        const int hi = (hm[l] & m_bit) ? 0 : -4;
                        if (lo + hi == -4) ++ss.q3_ovf;
                    }
                }
            }
        } else if (t.type == mg::T_IQ2_XS || t.type == mg::T_IQ2_S) {
            const int64_t blocks = int64_t(t.elems()) / 256;
            const int64_t off = (t.type == mg::T_IQ2_XS) ? 66 : 74;
            for (int64_t b = 0; b < blocks; ++b) {
                const uint8_t* sc = t.data + b * (t.type == mg::T_IQ2_XS ? 74 : 82) + off;
                for (int i = 0; i < 8; ++i) {
                    const int n0 = sc[i] & 15;
                    const int n1 = sc[i] >> 4;
                    ++ss.iq2_groups;
                    if (n0 == n1) ++ss.iq2_eq;
                    ss.iq2_sum_abs_diff += uint64_t(n0 > n1 ? n0 - n1 : n1 - n0);
                }
            }
        }
    }
    std::printf("Q3_K full-model scan: elems=%llu ovf128=%llu frac=%.6f%% "
                "zero_scales=%llu/%llu (%.4f%%)\n",
                (unsigned long long)ss.q3_elems, (unsigned long long)ss.q3_ovf,
                100.0 * double(ss.q3_ovf) / double(ss.q3_elems),
                (unsigned long long)ss.q3_zero_scales,
                (unsigned long long)ss.q3_groups16,
                100.0 * double(ss.q3_zero_scales) / double(ss.q3_groups16));
    std::printf("IQ2_XS/S full-model scan: k32_groups=%llu n0==n1=%llu (%.4f%%) "
                "mean_|n0-n1|=%.4f\n",
                (unsigned long long)ss.iq2_groups, (unsigned long long)ss.iq2_eq,
                100.0 * double(ss.iq2_eq) / double(ss.iq2_groups),
                double(ss.iq2_sum_abs_diff) / double(ss.iq2_groups));
    check(ss.q3_elems == 2085617664ull, "Q3_K scanned elements 2,085,617,664");

    if (bench_gemm) {
        struct B { uint32_t t; const char* name; };
        const B bs[] = {{mg::T_IQ3_S, "IQ3_S"}, {mg::T_IQ3_XXS, "IQ3_XXS"},
                        {mg::T_IQ2_S, "IQ2_S"}, {mg::T_Q2_K, "Q2_K"},
                        {mg::T_Q3_K, "Q3_K"}, {mg::T_IQ1_M, "IQ1_M"},
                        {mg::T_IQ1_S, "IQ1_S"}, {mg::T_IQ2_XS, "IQ2_XS"},
                        {mg::T_Q8_0, "Q8_0"}, {mg::T_Q2_0, "Q2_0"},
                        {mg::T_Q4_K, "Q4_K"}, {mg::T_IQ2_XXS, "IQ2_XXS"},
                        {mg::T_IQ4_XS, "IQ4_XS"}};
        for (const auto& b : bs) {
            const mg::MgTensor* pick = nullptr;
            for (const auto& t : tensors) {
                if (t.type == b.t && t.rows() >= 64 && (t.cols() % 256) == 0) {
                    pick = &t;
                    break;
                }
            }
            if (!pick) continue;
            const int O = int(pick->rows()), K = int(pick->cols());
            for (int single = 0; single < 2; ++single) {
                if (single && b.t != mg::T_IQ2_S && b.t != mg::T_IQ2_XS) continue;
                double ms = 0, tops = 0;
                if (!mg::mg_gpu_s8_gemm_bench(pick->data, b.t, O, K, bench_T, single != 0,
                                              5, ms, tops, err)) {
                    std::printf("FAIL bench %s: %s\n", b.name, err.c_str());
                    continue;
                }
                const double gb =
                    double(mg::row_bytes(b.t, uint64_t(K)) * uint64_t(O)) /
                    (ms * 1e6);
                std::printf("GEMMBENCH %-8s %s O=%d K=%d T=%d: %.3f ms, %.2f TOPS, "
                            "%.1f GB/s\n",
                            b.name, single ? "SINGLE" : "EXACT ", O, K, bench_T, ms,
                            tops, gb);
            }
        }
    }
    std::printf("MG_S8_TEST: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL",
                g_fail);
    return g_fail == 0 ? 0 : 1;
}
