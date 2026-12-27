// Phase 8F: standalone host portability / CPU-ISA parity test.
// Exercises every runtime-dispatched CPU path across Q4_CPU_ISA modes
// (auto/avx512, avx2, scalar) and prints deterministic digests that must match
// across all three ISA backends:
//   * cold expert INT8 packing (EXL3 trellis + GGUF Q8_0 -> H*W*H INT8)
//   * cold expert forward (INT8 full M=12, INT8 split, direct EXL3, FP16)
//   * PLE Engram gather (Q8_0 ngram rows) + projection/RMSNorm/conv forward
//   * DFlash2 selector chain (p-vector projection + candidate fma chain)
//   * dense Q8 packer primitives (FWHT128, F16<->F32, 32x32 transpose,
//     quantize_f16_matrix_to_q8_host, dense EXL3->Q8 reconstruction)
//   * nproc-aware worker thread helpers / Q4_THREADS override

#include "common/cpu_dispatch.h"
#include "common/half.h"
#include "format/dense_pack_host.h"
#include "format/gguf_loader.h"
#include "format/qwen4_model.h"
#include "kernels/cpu/cold_expert_avx512.h"
#include "kernels/cpu/ple_engram.h"
#include "runtime/dflash2.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace q4;

namespace {

uint32_t g_rng = 0x9e3779b9u;
uint32_t rnd() {
    g_rng = g_rng * 1664525u + 1013904223u;
    return g_rng;
}
float rf(float lo, float hi) {
    return lo + (hi - lo) * (float(g_rng >> 8) / 16777216.0f);
}
uint16_t rhalf(float lo, float hi) { return float_to_half_bits(rf(lo, hi)); }

uint64_t fnv64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

void print_digest(const char* name, uint64_t h) {
    std::printf("DIGEST %s=%016llx\n", name, static_cast<unsigned long long>(h));
}

Exl3MatrixHost make_exl3(int I, int O, std::vector<uint16_t>& trellis,
                         std::vector<uint16_t>& suh, std::vector<uint16_t>& svh) {
    Exl3MatrixHost m;
    m.I = I;
    m.O = O;
    m.bits = 4;
    m.tile_words = 64;
    const int TI = I / 16, TO = O / 16;
    trellis.resize(size_t(TI) * size_t(TO) * 64);
    for (auto& w : trellis) w = uint16_t(rnd());
    suh.resize(size_t(I));
    for (auto& w : suh) w = rhalf(0.4f, 1.6f);
    svh.resize(size_t(O));
    for (auto& w : svh) w = rhalf(0.4f, 1.6f);
    m.trellis = trellis.data();
    m.suh = suh.data();
    m.svh = svh.data();
    return m;
}

void fill_q8_rows(uint8_t* raw, int rows, int cols) {
    const int nb = cols / 32;
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = raw + (size_t(r) * nb + b) * 34;
            const uint16_t sc = rhalf(0.002f, 0.05f);
            std::memcpy(blk, &sc, 2);
            for (int k = 0; k < 32; ++k) {
                blk[2 + k] = uint8_t(int8_t(int(rnd() % 255) - 127));
            }
        }
    }
}

bool test_cold_engine() {
    std::printf("[cold] start\n");
    const int rc_mul1 = cold_validate_mul1_cpu();
    std::printf("CHECK mul1_mismatches=%d\n", rc_mul1);
    if (rc_mul1 != 0) return false;

    std::vector<uint16_t> t0, u0, v0, t1, u1, v1, t2, u2, v2, t3, u3, v3;
    ExpertHost ex[2];
    ex[0].gate = make_exl3(2048, 512, t0, u0, v0);
    ex[0].up = make_exl3(2048, 512, t1, u1, v1);
    ex[0].down = make_exl3(512, 2048, t2, u2, v2);
    // second expert shares shapes; use separate storage
    ex[1].gate = make_exl3(2048, 512, t3, u3, v3);
    ex[1].up = ex[0].up;
    ex[1].down = ex[0].down;
    ex[1].gate.trellis = t3.data();
    ex[1].gate.suh = u3.data();
    ex[1].gate.svh = v3.data();

    // 1) EXL3 -> packed INT8 (public cold_pack_expert_int8)
    const size_t WE = kInt8WeightBytesPerExpert;  // 3 * 2048*512
    const size_t ME = kInt8MetaEntriesPerExpert;
    std::vector<int8_t> pool_w(2 * WE);
    std::vector<uint16_t> pool_sc(2 * ME);
    std::vector<int16_t> pool_rs(2 * ME);
    for (int e = 0; e < 2; ++e) {
        cold_pack_expert_int8(ex[e], pool_w.data() + size_t(e) * WE,
                              pool_sc.data() + size_t(e) * ME,
                              pool_rs.data() + size_t(e) * ME);
    }
    uint64_t hw = fnv64(pool_w.data(), pool_w.size());
    hw = fnv64(pool_sc.data(), pool_sc.size() * 2, hw);
    hw = fnv64(pool_rs.data(), pool_rs.size() * 2, hw);
    print_digest("cold_pack_int8", hw);

    // 2) GGUF Q8_0 -> H*W*H packed INT8 + FP16 conversion (engine pack paths)
    const int gate_rb = (2048 / 32) * 34;
    const int down_rb = (512 / 32) * 34;
    std::vector<uint8_t> gate_raw(size_t(512) * gate_rb), up_raw(size_t(512) * gate_rb),
        down_raw(size_t(2048) * down_rb);
    fill_q8_rows(gate_raw.data(), 512, 2048);
    fill_q8_rows(up_raw.data(), 512, 2048);
    fill_q8_rows(down_raw.data(), 2048, 512);
    std::vector<int8_t> gg_w(WE);
    std::vector<uint16_t> gg_sc(ME);
    std::vector<int16_t> gg_rs(ME);
    cold_pack_expert_fp32_int8(GGUF_TYPE_Q8_0, GGUF_TYPE_Q8_0, GGUF_TYPE_Q8_0,
                               gate_raw.data(), up_raw.data(), down_raw.data(), gg_w.data(),
                               gg_sc.data(), gg_rs.data());
    uint64_t hg = fnv64(gg_w.data(), gg_w.size());
    hg = fnv64(gg_sc.data(), gg_sc.size() * 2, hg);
    hg = fnv64(gg_rs.data(), gg_rs.size() * 2, hg);
    print_digest("cold_pack_gguf_hwh", hg);
    std::vector<uint16_t> fp16_w(static_cast<size_t>(kFp16ExpertElems));
    cold_pack_expert_fp16(GGUF_TYPE_Q8_0, GGUF_TYPE_Q8_0, GGUF_TYPE_Q8_0, gate_raw.data(),
                          up_raw.data(), down_raw.data(), fp16_w.data());
    print_digest("cold_pack_fp16", fnv64(fp16_w.data(), fp16_w.size() * 2));

    // 3) Cold INT8 engine: full M=12 task, split subtasks, direct EXL3.
    const int Tmax = 16;
    std::vector<float> xhost(size_t(Tmax) * 2048);
    for (auto& v : xhost) v = rf(-1.0f, 1.0f);
    ColdExpertEngine* eng = nullptr;
    std::string err;
    if (!cold_engine_init_pool_ext(eng, ex, 2, pool_w.data(), pool_sc.data(), pool_rs.data(),
                                   true, 2, 0, err)) {
        std::fprintf(stderr, "cold_engine_init_pool_ext failed: %s\n", err.c_str());
        return false;
    }
    cold_engine_arm(eng);
    // 3a) full INT8 task: 12 entries of expert 0 + 5 entries of expert 1
    {
        const int n0 = 12, n1 = 5;
        const int nent = n0 + n1;
        std::vector<int> off = {0, n0, nent};
        std::vector<int> ee, et, eo;
        std::vector<float> ew;
        for (int i = 0; i < n0; ++i) {
            ee.push_back(0); et.push_back(i); eo.push_back(i); ew.push_back(rf(0.5f, 1.5f));
        }
        for (int i = 0; i < n1; ++i) {
            ee.push_back(1); et.push_back(i + 1); eo.push_back(n0 + i); ew.push_back(rf(0.5f, 1.5f));
        }
        cold_engine_run_host(eng, xhost.data(), Tmax, off, ee, et, eo, ew, kColdModeInt8Vnni);
        float* out = cold_engine_partial_host(eng);
        print_digest("cold_int8_full_m12", fnv64(out, size_t(nent) * 2048 * sizeof(float)));
    }
    // 3b) split INT8 subtasks for 3 entries (2 from expert 0, 1 from expert 1)
    {
        std::vector<int> ee = {0, 0, 1};
        std::vector<int> et = {3, 7, 2};
        std::vector<int> eo = {0, 1, 2};
        std::vector<float> ew = {rf(0.5f, 1.5f), rf(0.5f, 1.5f), rf(0.5f, 1.5f)};
        cold_engine_run_host(eng, xhost.data(), Tmax, {}, ee, et, eo, ew,
                             kColdModeInt8VnniSplit);
        float* out = cold_engine_partial_host(eng);
        print_digest("cold_int8_split", fnv64(out, size_t(3) * 2048 * sizeof(float)));
        // Equivalent full tasks must be bit-identical to split subtasks.
        std::vector<int> off = {0, 1, 2, 3};
        std::vector<int> ee2 = {0, 0, 1};
        std::vector<int> eo2 = {0, 1, 2};
        cold_engine_run_host(eng, xhost.data(), Tmax, off, ee2, et, eo2, ew,
                             kColdModeInt8Vnni);
        const int cmp = std::memcmp(out, cold_engine_partial_host(eng),
                                    size_t(3) * 2048 * sizeof(float));
        std::printf("CHECK split_equals_full=%d\n", cmp == 0);
        if (cmp != 0) return false;
    }
    // 3c) direct EXL3 forward: 2 entries same expert
    {
        std::vector<int> off = {0, 2};
        std::vector<int> ee = {0, 0};
        std::vector<int> et = {1, 2};
        std::vector<int> eo = {0, 1};
        std::vector<float> ew = {rf(0.5f, 1.5f), rf(0.5f, 1.5f)};
        cold_engine_run_host(eng, xhost.data(), Tmax, off, ee, et, eo, ew,
                             kColdModeDirectExl3);
        print_digest("cold_direct_exl3",
                     fnv64(cold_engine_partial_host(eng), size_t(2) * 2048 * sizeof(float)));
    }
    cold_engine_disarm(eng);
    cold_engine_free(eng);

    // 4) FP16 cold engine (separate pool initialized with fp16 weights)
    {
        ExpertHost fex;
        fex.gate.trellis = nullptr;
        fex.up.trellis = nullptr;
        fex.down.trellis = nullptr;
        ColdExpertEngine* feng = nullptr;
        if (!cold_engine_init_pool_fp16_ext(feng, &fex, 1, nullptr, nullptr, nullptr, false,
                                            fp16_w.data(), 1, 0, err)) {
            std::fprintf(stderr, "cold_engine_init_pool_fp16_ext failed: %s\n", err.c_str());
            return false;
        }
        cold_engine_arm(feng);
        std::vector<int> off = {0, 4};
        std::vector<int> ee = {0, 0, 0, 0};
        std::vector<int> et = {0, 1, 2, 3};
        std::vector<int> eo = {0, 1, 2, 3};
        std::vector<float> ew = {rf(0.5f, 1.5f), rf(0.5f, 1.5f), rf(0.5f, 1.5f), rf(0.5f, 1.5f)};
        cold_engine_run_host(feng, xhost.data(), Tmax, off, ee, et, eo, ew, kColdModeFp16);
        print_digest("cold_fp16_m4",
                     fnv64(cold_engine_partial_host(feng), size_t(4) * 2048 * sizeof(float)));
        cold_engine_disarm(feng);
        cold_engine_free(feng);
    }
    std::printf("[cold] done\n");
    return true;
}

bool test_ple() {
    std::printf("[ple] start\n");
    Qwen4Model m;
    std::vector<uint16_t> kp(size_t(8192) * 2048), vp(size_t(2048) * 2048), conv(size_t(8192) * 4);
    for (auto& v : kp) v = rhalf(-0.01f, 0.01f);
    for (auto& v : vp) v = rhalf(-0.01f, 0.01f);
    for (auto& v : conv) v = rhalf(-0.01f, 0.01f);
    std::vector<uint16_t> nk(8192), nq(8192), nc(8192);
    for (auto& v : nk) v = uint16_t(rnd());
    for (auto& v : nq) v = uint16_t(rnd());
    for (auto& v : nc) v = uint16_t(rnd());
    m.ple.key_proj = kp.data();
    m.ple.value_proj = vp.data();
    m.ple.conv1d = conv.data();
    m.ple.norm_key = nk.data();
    m.ple.norm_query = nq.data();
    m.ple.norm_conv = nc.data();
    std::vector<int64_t> offs(16, 0), sizes(16, 256), mult = {1000003, 1000033, 1000037};
    m.ngram.head_offsets = offs.data();
    m.ngram.head_vocab_sizes = sizes.data();
    m.ngram.layer_multipliers = mult.data();
    std::vector<uint8_t> q8_rows(size_t(256) * 136);
    fill_q8_rows(q8_rows.data(), 256, 128);
    m.ngram.q8_rows = q8_rows.data();
    m.ngram.q8_row_bytes = 136;
    m.ngram.q8_rows_total = 256;

    PleContext pc;
    std::string err;
    if (!ple_context_init(pc, m, 16, 0, err)) {
        std::fprintf(stderr, "ple_context_init failed: %s\n", err.c_str());
        return false;
    }
    std::printf("[INFO] ple_nthreads=%d\n", pc.nthreads);
    std::vector<int> toks = {11, 23, 37, 41, 59, 67, 79, 97};
    std::vector<float> z(8 * 2048, 0.0f);
    if (!ple_gather_z_host(pc, toks.data(), 8, 0, z.data(), 8, err)) {
        std::fprintf(stderr, "ple_gather_z_host failed: %s\n", err.c_str());
        return false;
    }
    print_digest("ple_gather", fnv64(z.data(), z.size() * 4));
    ple_context_reset(pc);
    std::vector<float> hin(size_t(8) * 8192), hout(size_t(8) * 8192, 0.0f);
    for (auto& v : hin) v = rf(-0.5f, 0.5f);
    if (!ple_forward(pc, toks.data(), 8, hin.data(), hout.data(), 0, err)) {
        std::fprintf(stderr, "ple_forward failed: %s\n", err.c_str());
        return false;
    }
    print_digest("ple_forward", fnv64(hout.data(), hout.size() * 4));
    ple_context_free(pc);
    std::printf("[ple] done\n");
    return true;
}

bool test_dflash2_selector() {
    std::printf("[dflash2] start\n");
    std::vector<uint16_t> pred(size_t(1024) * 256), succ(size_t(1024) * 256);
    for (auto& v : pred) {
        const uint32_t u = 0x3c00u + uint32_t(rnd() % 0x0400u);
        v = uint16_t(u);
    }
    for (auto& v : succ) {
        const uint32_t u = 0x3c00u + uint32_t(rnd() % 0x0400u);
        v = uint16_t(u);
    }
    DFlash2Gpu d;
    d.pred_cb = pred.data();
    d.succ_cb = succ.data();
    int32_t cand[7][16];
    float unary[7][16], hproj[7][256];
    for (int p = 0; p < 7; ++p) {
        for (int k = 0; k < 16; ++k) {
            cand[p][k] = int32_t(rnd() % 1024);
            unary[p][k] = rf(-1.0f, 1.0f);
        }
        for (int r = 0; r < 256; ++r) hproj[p][r] = rf(-0.5f, 0.5f);
    }
    uint32_t out[7] = {};
    dflash2_select_chain_host(d, 17, 7, &cand[0][0], &unary[0][0], &hproj[0][0], out);
    print_digest("dflash2_selector", fnv64(out, sizeof(out)));
    uint32_t out2[7] = {};
    dflash2_select_chain_host(d, 333, 7, &cand[0][0], &unary[0][0], &hproj[0][0], out2);
    print_digest("dflash2_selector2", fnv64(out2, sizeof(out2)));
    std::printf("[dflash2] done\n");
    return true;
}

bool test_dense_pack() {
    std::printf("[dense] start\n");
    std::vector<float> v(128);
    for (auto& x : v) x = rf(-2.0f, 2.0f);
    dense_pack_fwht128_host(v.data());
    print_digest("dense_fwht128", fnv64(v.data(), v.size() * 4));
    std::vector<uint16_t> h(65536);
    for (int i = 0; i < 65536; ++i) h[i] = uint16_t(i & 0x7BFF);
    std::vector<float> f(65536);
    dense_pack_f16_to_f32_host(h.data(), f.data(), 65536);
    print_digest("dense_f16_to_f32", fnv64(f.data(), f.size() * 4));
    std::vector<float> rf32(8192);
    for (auto& x : rf32) x = rf(-1000.0f, 1000.0f);
    std::vector<uint16_t> rh(8192);
    dense_pack_f32_to_f16_host(rf32.data(), rh.data(), 8192);
    print_digest("dense_f32_to_f16", fnv64(rh.data(), rh.size() * 2));
    std::vector<uint16_t> t(1024), tt(1024);
    for (auto& x : t) x = uint16_t(rnd());
    dense_pack_transpose32x32_u16_host(tt.data(), t.data());
    int bad = 0;
    for (int r = 0; r < 32; ++r)
        for (int c = 0; c < 32; ++c)
            if (tt[c * 32 + r] != t[r * 32 + c]) ++bad;
    std::printf("CHECK transpose_bad=%d\n", bad);
    if (bad) return false;
    print_digest("dense_transpose", fnv64(tt.data(), tt.size() * 2));

    // quantize_f16_matrix_to_q8_host (packed + row-major)
    {
        const int O = 64, I = 256;
        std::vector<uint16_t> src(size_t(O) * I);
        for (auto& x : src) x = rhalf(-0.5f, 0.5f);
        std::vector<int8_t> w(size_t(O) * I);
        std::vector<uint16_t> sc(size_t(O) * (I / 32));
        quantize_f16_matrix_to_q8_host(src.data(), O, I, w.data(), sc.data(), true);
        uint64_t d1 = fnv64(w.data(), w.size());
        d1 = fnv64(sc.data(), sc.size() * 2, d1);
        print_digest("dense_q8_pack_packed", d1);
        std::vector<int8_t> w2(size_t(O) * I);
        std::vector<uint16_t> sc2(size_t(O) * (I / 32));
        quantize_f16_matrix_to_q8_host(src.data(), O, I, w2.data(), sc2.data(), false);
        uint64_t d2 = fnv64(w2.data(), w2.size());
        d2 = fnv64(sc2.data(), sc2.size() * 2, d2);
        print_digest("dense_q8_pack_rowmajor", d2);
    }
    // dense_pack_exl3_matrix_q8_host (synthetic K=8 matrix)
    {
        const int I = 128, O = 128;
        const int TI = I / 16, TO = O / 16;
        std::vector<uint16_t> tr(size_t(TI) * size_t(TO) * 16 * 8);
        for (auto& x : tr) x = uint16_t(rnd());
        std::vector<uint16_t> suh(I), svh(O);
        for (auto& x : suh) x = rhalf(0.4f, 1.9f);
        for (auto& x : svh) x = rhalf(0.4f, 1.9f);
        Exl3MatrixHost exm;
        exm.I = I;
        exm.O = O;
        exm.bits = 8;
        exm.tile_words = 16 * 8;
        exm.trellis = tr.data();
        exm.suh = suh.data();
        exm.svh = svh.data();
        std::vector<uint8_t> dst(size_t(O) * I + size_t(O) * (I / 32) * 2);
        dense_pack_exl3_matrix_q8_host(exm, dst.data());
        print_digest("dense_exl3_q8", fnv64(dst.data(), dst.size()));
    }
    std::printf("[dense] done\n");
    return true;
}

bool test_thread_helpers() {
    const int logical = cpu_detail::logical_cpus();
    const int phys = cpu_physical_count();
    const int auto_t = auto_worker_threads();
    const int auto_t8 = auto_worker_threads(8);
    const int cold_t = auto_cold_worker_threads(64);
    const auto pin = auto_cold_worker_cpus(cold_t);
    std::printf("[INFO] logical=%d physical=%d auto_threads=%d auto_cap8=%d cold_default=%d pins=",
                logical, phys, auto_t, auto_t8, cold_t);
    for (size_t i = 0; i < pin.size(); ++i) std::printf("%s%d", i ? "," : "", pin[i]);
    std::printf("\n");
    // Q4_THREADS override assertions.
    const char* e = std::getenv("Q4_THREADS");
    if (e && e[0]) {
        const int want = std::atoi(e);
        const int expect = want < 1 ? 1 : want;
        const int expect_cap2 = expect < 2 ? expect : 2;
        const bool ok = (auto_t == expect) && (auto_t8 == (expect < 8 ? expect : 8)) &&
                        (auto_worker_threads(2) == expect_cap2) &&
                        (cold_t == (expect > 64 ? 64 : expect));
        std::printf("CHECK threads_override=%d\n", ok ? 1 : 0);
        if (!ok) return false;
    }
    return logical >= 1 && phys >= 1 && cold_t >= 1 && auto_t >= 1;
}

}  // namespace

int main() {
    const CpuIsa isa = cpu_isa();
    std::printf("[INFO] isa=%s\n", cpu_isa_name(isa));
    bool ok = test_thread_helpers();
    ok = ok && test_dense_pack();
    ok = ok && test_dflash2_selector();
    ok = ok && test_ple();
    ok = ok && test_cold_engine();
    std::printf("CITRUS_PORTABILITY_TEST: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
