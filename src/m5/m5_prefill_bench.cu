// Standalone benchmark/validation driver for the M5 batched prefill module.
#include "m5/m5_prefill.h"
#include "m5/m5_model.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace m5;

static std::vector<uint32_t> read_u32_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint32_t> v;
    uint32_t x;
    while (f.read(reinterpret_cast<char*>(&x), 4)) v.push_back(x);
    return v;
}

static void usage() {
    std::cout << "usage: m5_prefill_bench --model FILE [--selftest] [--micro]"
                 " [--tokens-file F] [--tokens a,b,c] [--chunk N] [--max-chunk N]"
                 " [--max-ctx N] [--cache-gb X] [--repeat N] [--logits-out F]"
                 " [--compare-logits F] [--profile] [--quiet]"
                 " [--no-wave1] [--no-cpu-experts]\n";
}

int main(int argc, char** argv) {
    std::string model_path, tokens_file, tokens_arg, logits_out, compare_path, cases_arg,
        hidden_out;
    bool selftest = false, micro = false, profile = false, quiet = false;
    int max_ctx = 8192, max_chunk = 8200, chunk = 0, repeat = 1, micro_batch = 1024;
    double cache_gb = 12.0;
    bool kv_fp16 = false;
    bool accurate = false;
    bool no_wave1 = false, no_cpu = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing arg for " << a << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--selftest") selftest = true;
        else if (a == "--micro") micro = true;
        else if (a == "--tokens-file") tokens_file = next();
        else if (a == "--tokens") tokens_arg = next();
        else if (a == "--chunk") chunk = std::stoi(next());
        else if (a == "--max-chunk") max_chunk = std::stoi(next());
        else if (a == "--max-ctx") max_ctx = std::stoi(next());
        else if (a == "--cache-gb") cache_gb = std::stod(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--hidden-out") hidden_out = next();
        else if (a == "--compare-logits") compare_path = next();
        else if (a == "--profile") profile = true;
        else if (a == "--cases") cases_arg = next();
        else if (a == "--kv-fp16") kv_fp16 = true;
        else if (a == "--accurate") accurate = true;
        else if (a == "--no-wave1") no_wave1 = true;
        else if (a == "--no-cpu-experts") no_cpu = true;
        else if (a == "--mb") micro_batch = std::stoi(next());
        else if (a == "--quiet") quiet = true;
        else if (a == "--help" || a == "-h") { usage(); return 0; }
        else { std::cerr << "unknown arg " << a << "\n"; return 2; }
    }
    if (model_path.empty()) { usage(); return 2; }
    M5Model model;
    std::string err;
    if (!model.open(model_path, err)) {
        std::cerr << "model open failed: " << err << "\n";
        return 1;
    }
    if (selftest) {
        std::string report;
        const int fails = m5_prefill_selftest(model, report);
        std::cout << report;
        std::cout << "selftest: " << (fails ? "FAIL" : "PASS") << "\n";
        if (fails) return 1;
    }
    if (micro) {
        std::string report;
        m5_prefill_microbench(model, report);
        std::cout << report;
    }
    if (cases_arg.empty() && tokens_arg.empty() && tokens_file.empty()) return 0;
    std::vector<uint32_t> prompt;
    if (cases_arg.empty()) {
    if (!tokens_arg.empty()) {
        std::string s = tokens_arg;
        size_t pos = 0;
        while (pos < s.size()) {
            size_t comma = s.find(',', pos);
            if (comma == std::string::npos) comma = s.size();
            if (comma > pos) prompt.push_back(uint32_t(std::stoul(s.substr(pos, comma - pos))));
            pos = comma + 1;
        }
    } else {
        prompt = read_u32_file(tokens_file);
    }
    if (prompt.empty()) { std::cerr << "empty prompt\n"; return 2; }
    if (max_ctx < int(prompt.size())) max_ctx = int(prompt.size());
    }
    if (max_ctx < 1) max_ctx = 1;
    if (max_chunk < 1) max_chunk = 8200;
    M5PrefillOptions opts;
    opts.max_ctx = max_ctx;
    opts.max_chunk = max_chunk;
    opts.chunk = chunk;
    opts.expert_cache_gb = cache_gb;
    opts.micro_batch = micro_batch;
    opts.kv_fp16 = kv_fp16;
    opts.accurate_mode = accurate;
    if (no_wave1) {
        opts.tc_attn = opts.tc_indexer = opts.gdn_chunk = false;
        opts.gemm_v4 = opts.async_experts = opts.cpu_experts = false;
    }
    if (no_cpu) opts.cpu_experts = false;
    opts.verbose = !quiet;
    opts.profile = profile;
    M5Prefill pf;
    const auto t0 = std::chrono::steady_clock::now();
    if (!pf.init(&model, opts, err)) {
        std::cerr << "prefill init failed: " << err << "\n";
        return 1;
    }
    const double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!quiet) std::cout << pf.stats() << " init_s=" << init_s << "\n";
    if (!cases_arg.empty()) {
        size_t pos = 0;
        while (pos < cases_arg.size()) {
            size_t semi = cases_arg.find(';', pos);
            if (semi == std::string::npos) semi = cases_arg.size();
            std::string cs = cases_arg.substr(pos, semi - pos);
            pos = semi + 1;
            if (cs.empty()) continue;
            size_t bar = cs.find('|');
            std::string tstr = bar == std::string::npos ? cs : cs.substr(0, bar);
            std::string rpath = bar == std::string::npos ? "" : cs.substr(bar + 1);
            std::vector<uint32_t> pr;
            if (!tstr.empty() && tstr[0] == '@') {
                pr = read_u32_file(tstr.substr(1));
            } else {
                size_t p2 = 0;
                while (p2 < tstr.size()) {
                    size_t c = tstr.find(',', p2);
                    if (c == std::string::npos) c = tstr.size();
                    if (c > p2) pr.push_back(uint32_t(std::stoul(tstr.substr(p2, c - p2))));
                    p2 = c + 1;
                }
            }
            if (pr.empty()) continue;
            pf.reset();
            pf.reset_timings();
            std::vector<float> lg;
            const auto tc = std::chrono::steady_clock::now();
            try {
                pf.prefill(pr, &lg);
            } catch (const std::exception& e) {
                std::printf("case %s failed: %s\n", tstr.c_str(), e.what());
                continue;
            }
            const double tsec = std::chrono::duration<double>(
                                    std::chrono::steady_clock::now() - tc).count();
            std::printf("case n=%zu ok %.4fs %.2f tok/s", pr.size(), tsec,
                        double(pr.size()) / tsec);
            if (profile) {
                const M5PrefillTimings& tm = pf.timings();
                std::printf(" | total_inner=%.4f embed=%.3f dense=%.3f gdn=%.3f attn=%.3f "
                            "idx=%.3f router=%.3f shexp=%.3f experts=%.3f cpu=%.3f "
                            "dma=%.2fGB host_GB=%.2f vram_routes=%.0f head=%.3f",
                            tm.total_s, tm.embed_s, tm.dense_s, tm.gdn_s, tm.attn_s,
                            tm.idx_s, tm.moe_router_s, tm.moe_shexp_s, tm.moe_expert_s,
                            tm.moe_cpu_s, tm.moe_dma_bytes / 1e9, tm.moe_host_bytes / 1e9,
                            tm.moe_vram_hits, tm.head_s);
            }
            if (!rpath.empty()) {
                std::ifstream f(rpath, std::ios::binary);
                std::vector<char> raw((std::istreambuf_iterator<char>(f)),
                                      std::istreambuf_iterator<char>());
                const size_t nr = raw.size() / 4;
                std::vector<float> rb(nr);
                std::memcpy(rb.data(), raw.data(), nr * 4);
                if (nr == lg.size() && nr > 0) {
                    double mx = 0, sq = 0, mref = 0, max_rel = 0;
                    double cdot = 0, cn1 = 0, cn2 = 0;
                    size_t n_gt = 0;
                    int arg_a = 0, arg_b = 0;
                    for (size_t i = 0; i < nr; ++i) {
                        const double a = double(lg[i]), b = double(rb[i]);
                        const double d = std::fabs(a - b);
                        if (d > mx) mx = d;
                        if (std::fabs(b) > 1e-6) max_rel = std::max(max_rel, d / std::fabs(b));
                        sq += d * d;
                        cdot += a * b;
                        cn1 += a * a;
                        cn2 += b * b;
                        if (d > 1e-4) ++n_gt;
                        mref = std::max(mref, std::fabs(b));
                        if (lg[i] > lg[size_t(arg_a)]) arg_a = int(i);
                        if (rb[i] > rb[size_t(arg_b)]) arg_b = int(i);
                    }
                    const double cos = (cn1 > 0 && cn2 > 0) ? cdot / std::sqrt(cn1 * cn2) : 1.0;
                    std::printf(" max_abs=%.3e max_rel=%.3e rms=%.3e max_ref=%.3e cos=%.9f "
                                "n_gt1e-4=%zu argmax=%d/%d",
                                mx, max_rel, std::sqrt(sq / double(nr)), mref, cos, n_gt,
                                arg_a, arg_b);
                } else {
                    std::printf(" ref-size-mismatch");
                }
            }
            std::printf("\n");
            std::fflush(stdout);
        }
        return 0;
    }
    try {
    std::vector<float> logits;
    for (int r = 0; r < repeat; ++r) {
        pf.reset();
        pf.reset_timings();
        std::vector<float> hidden_rows;
        const auto ta = std::chrono::steady_clock::now();
        if (!hidden_out.empty())
            pf.prefill_with_hidden(prompt, &logits, &hidden_rows);
        else
            pf.prefill(prompt, &logits);
        const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - ta).count();
        const M5PrefillTimings& tm = pf.timings();
        if (!quiet) {
            std::printf("prefill n=%zu chunk=%d: %.4f s -> %.2f tok/s | total_inner=%.4f "
                        "embed=%.3f dense=%.3f gdn=%.3f attn=%.3f idx=%.3f moe=%.3f (router=%.3f "
                        "shexp=%.3f experts=%.3f cpu=%.3f dma=%.2fGB host_GB=%.2f "
                        "vram_routes=%.0f) head=%.3f\n",
                        prompt.size(), opts.chunk ? opts.chunk : max_chunk, dt,
                        double(prompt.size()) / dt, tm.total_s, tm.embed_s, tm.dense_s,
                        tm.gdn_s, tm.attn_s, tm.idx_s, tm.moe_s, tm.moe_router_s,
                        tm.moe_shexp_s,
                        tm.moe_expert_s, tm.moe_cpu_s, tm.moe_dma_bytes / 1e9,
                        tm.moe_host_bytes / 1e9, tm.moe_vram_hits, tm.head_s);
        } else {
            std::printf("prefill n=%zu: %.4f s -> %.2f tok/s\n", prompt.size(), dt,
                        double(prompt.size()) / dt);
        }
        if (!logits_out.empty() && !logits.empty()) {
            std::ofstream f(logits_out, std::ios::binary);
            f.write(reinterpret_cast<const char*>(logits.data()),
                    std::streamsize(logits.size() * 4));
        }
        if (!hidden_out.empty()) {
            std::ofstream f(hidden_out, std::ios::binary);
            f.write(reinterpret_cast<const char*>(hidden_rows.data()),
                    std::streamsize(hidden_rows.size() * 4));
        }
        if (!compare_path.empty()) {
            std::ifstream f(compare_path, std::ios::binary);
            std::vector<char> raw((std::istreambuf_iterator<char>(f)),
                                  std::istreambuf_iterator<char>());
            const size_t nr = raw.size() / 4;
            std::vector<float> rb(nr);
            std::memcpy(rb.data(), raw.data(), nr * 4);
            if (nr != logits.size()) {
                std::printf("compare: size mismatch %zu vs %zu\n", nr, logits.size());
            } else {
                double max_abs = 0, max_rel = 0, sumsq = 0, max_ref = 0;
                double cdot = 0, cn1 = 0, cn2 = 0;
                size_t n_gt = 0;
                for (size_t i = 0; i < nr; ++i) {
                    const double a = double(logits[i]), b = double(rb[i]);
                    const double d = std::fabs(a - b);
                    if (d > max_abs) max_abs = d;
                    if (std::fabs(b) > 1e-6) max_rel = std::max(max_rel, d / std::fabs(b));
                    max_ref = std::max(max_ref, std::fabs(b));
                    sumsq += d * d;
                    cdot += a * b;
                    cn1 += a * a;
                    cn2 += b * b;
                    if (d > 1e-4) ++n_gt;
                }
                const double cos = (cn1 > 0 && cn2 > 0) ? cdot / std::sqrt(cn1 * cn2) : 1.0;
                int arg_a = 0, arg_b = 0;
                for (size_t i = 0; i < nr; ++i) {
                    if (logits[i] > logits[size_t(arg_a)]) arg_a = int(i);
                    if (rb[i] > rb[size_t(arg_b)]) arg_b = int(i);
                }
                std::printf("compare_logits: max_abs=%.4e max_rel=%.4e rms=%.4e max_ref=%.4e "
                            "cos=%.9f n_gt1e-4=%zu argmax=%d/%d\n",
                            max_abs, max_rel, std::sqrt(sumsq / double(nr)), max_ref, cos,
                            n_gt, arg_a, arg_b);
            }
        }
    }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
