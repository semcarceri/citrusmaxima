// CitrusMaxima Mistral 5 Nano (NemoChonk) CUDA CLI + self-test driver.
#include "m5/m5_cpu.h"
#include "m5/m5_gpu.h"
#include "m5/m5_model.h"
#include "m5/m5_mtp.h"
#include "m5/m5_prefill.h"
#include "m5/m5_suffix.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

using namespace m5;

struct PinnedBuf {
    void* p = nullptr;
    size_t n = 0;
    bool alloc(size_t bytes) {
        n = bytes;
        if (p) cudaFreeHost(p);
        p = nullptr;
        if (bytes == 0) return true;
        return cudaMallocHost(&p, bytes) == cudaSuccess;
    }
    void release() {
        if (p) cudaFreeHost(p);
        p = nullptr;
        n = 0;
    }
    ~PinnedBuf() { release(); }
};

static std::vector<uint32_t> parse_tokens(const std::string& s) {
    std::vector<uint32_t> v;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        v.push_back(uint32_t(std::stoul(item)));
    }
    return v;
}

// Raw little-endian uint32 token IDs, consumed verbatim. No BOS/template is
// added here: every token in the file (including BOS=1 when the producer
// includes it, as experiments/mistral5/prompt_tokens/chat/*.u32 does) is
// forwarded exactly as written.
static std::vector<uint32_t> read_u32_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::vector<uint32_t> v;
    uint32_t x;
    while (f.read(reinterpret_cast<char*>(&x), 4)) v.push_back(x);
    return v;
}

static std::vector<int> top_ids(const std::vector<float>& logits, int n) {
    std::vector<int> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    n = std::min<int>(n, int(logits.size()));
    std::partial_sort(idx.begin(), idx.begin() + n, idx.end(), [&](int a, int b) {
        return logits[size_t(a)] > logits[size_t(b)] ||
               (logits[size_t(a)] == logits[size_t(b)] && a < b);
    });
    idx.resize(size_t(n));
    return idx;
}

static void compare_logits(const std::vector<float>& a, const std::vector<float>& b,
                           const char* la, const char* lb) {
    double maxabs = 0.0, maxrel = 0.0, sumsq = 0.0, maxref = 0.0;
    size_t argmax_diff = 0;
    float worst_ref = 0.f;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = std::fabs(double(a[i]) - double(b[i]));
        const double r = std::fabs(double(b[i]));
        if (d > maxabs) {
            maxabs = d;
            worst_ref = b[i];
        }
        maxref = std::max(maxref, r);
        if (r > 1e-6) maxrel = std::max(maxrel, d / r);
        sumsq += d * d;
        if (d > 1e-4) ++argmax_diff;
    }
    const double rms = std::sqrt(sumsq / double(a.size()));
    auto ta = top_ids(a, 5);
    auto tb = top_ids(b, 5);
    std::printf("compare_logits(%s vs %s): max_abs=%.6e max_rel=%.6e rms_abs=%.6e "
                "max_ref=%.6e n_gt1e-4=%zu\n",
                la, lb, maxabs, maxrel, rms, maxref, argmax_diff);
    std::printf("  %s top5:", la);
    for (int i : ta) std::printf(" %d:%.5f", i, a[size_t(i)]);
    std::printf("\n  %s top5:", lb);
    for (int i : tb) std::printf(" %d:%.5f", i, b[size_t(i)]);
    std::printf("\n");
    (void)worst_ref;
}

struct NgramDrafter {
    std::vector<uint32_t> seq;
    int max_n = 8;
    int min_n = 2;
    int window = 1024;

    // Propose up to D tokens following the current context (hist + pending).
    std::vector<uint32_t> propose(const std::vector<uint32_t>& hist, uint32_t pending,
                                  int D) {
        std::vector<uint32_t> out;
        if (D <= 0) return out;
        seq.assign(hist.begin(), hist.end());
        seq.push_back(pending);
        const int H = int(seq.size());
        const int maxn = std::min(max_n, H - 1);
        for (int n = maxn; n >= min_n; --n) {
            const int suf = H - n;
            int jlo = H - window - n;
            if (jlo < 0) jlo = 0;
            for (int j = H - n - 1; j >= jlo; --j) {
                bool match = true;
                for (int i = 0; i < n; ++i) {
                    if (seq[size_t(j + i)] != seq[size_t(suf + i)]) {
                        match = false;
                        break;
                    }
                }
                if (!match) continue;
                for (int i = 0; i < D; ++i) {
                    const int idx = j + n + i;
                    if (idx >= H) break;
                    out.push_back(seq[size_t(idx)]);
                }
                return out;
            }
        }
        return out;
    }
};

static int run_nll_mode(const M5Model& model, const std::string& tokens_path,
                       const std::string& nll_out_path, int window, int stride,
                       int nll_chunks, const std::string& json_path, bool kv_fp16,
                       bool prefill_accurate, double prefill_cache_gb, bool verbose,
                       double load_s, int kv_mode_sel = 0, bool nll_decode = false,
                       const std::string& host_down_sidecar = std::string()) {
    if (tokens_path.empty()) {
        std::cerr << "--nll-tokens-file is required for --nll-tokens-file mode\n";
        return 2;
    }
    if (window < 2 || stride < 1 || stride > window || window - stride < 1) {
        std::cerr << "invalid --nll-window/--nll-stride (need 2<=window, 1<=stride<=window, window-stride>=1)\n";
        return 2;
    }
    std::vector<uint32_t> tokens;
    try {
        tokens = read_u32_file(tokens_path);
    } catch (const std::exception& e) {
        std::cerr << "nll: " << e.what() << "\n";
        return 1;
    }
    const int avail = int(tokens.size() / size_t(window));
    int chunks = nll_chunks >= 0 ? nll_chunks : avail;
    if (chunks <= 0 || chunks > avail) {
        std::cerr << "nll: invalid chunk count " << chunks << " (tokens=" << tokens.size()
                  << " window=" << window << " full_windows=" << avail << ")\n";
        return 2;
    }
    std::printf("nll: tokens=%zu window=%d stride=%d chunks=%d scored_per_chunk=%d accurate=%d kv_fp16=%d\n",
                tokens.size(), window, stride, chunks, stride, prefill_accurate ? 1 : 0,
                kv_fp16 ? 1 : 0);
    std::cout.flush();
    std::string err;
    if (nll_decode) {
        // Decode-path teacher-forced NLL: scores the same windows through the
        // M5Gpu KV/indexer/attention decode path with the selected kv_mode
        // (fp32 / fp16 / k8v4rot), using batched forward_batch + hidden NLL.
        M5Gpu gpu;
        M5GpuOptions go;
        go.max_ctx = window;
        go.expert_cache_gb = 14.0;
        go.hot_cache = true;
        go.kv_mode = kv_mode_sel;
        go.kv_fp16 = (kv_mode_sel == 1);
        go.spec_batch = 8;
        go.verbose = false;
        if (!std::getenv("M5_PROMOTE")) setenv("M5_PROMOTE", "0", 1);
        if (!host_down_sidecar.empty()) go.host_down_sidecar = host_down_sidecar;
        const auto tg0 = std::chrono::steady_clock::now();
        if (!gpu.init(&model, go, err)) {
            std::cerr << "nll-decode: gpu init failed: " << err << "\n";
            return 1;
        }
        const double gpu_init_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - tg0).count();
        gpu.reset();
        gpu.prepare_decode_cache(false, true);  // general hot set (zero route hist)
        gpu.set_host_miss(true);
        std::printf("nll-decode: kv_mode=%s gpu_init_s=%.3f stats=%s\n",
                    kv_mode_sel == 2 ? "k8v4rot" : (kv_mode_sel == 1 ? "fp16" : "fp32"),
                    gpu_init_s, gpu.stats().c_str());
        std::cout.flush();
        const int start_pos = window - stride;
        std::vector<double> per_chunk_sum;
        per_chunk_sum.reserve(size_t(chunks));
        double total_sum = 0.0;
        long scored = 0;
        double pf_s = 0.0, head_s = 0.0;
        for (int ci = 0; ci < chunks; ++ci) {
            const uint32_t* ct = tokens.data() + size_t(ci) * size_t(window);
            gpu.reset();
            gpu.set_host_miss(true);
            gpu.prepare_decode_cache(true, true);
            const auto c0 = std::chrono::steady_clock::now();
            std::vector<float> hsel;
            std::vector<uint32_t> tgts;
            hsel.reserve(size_t(stride) * 3072);
            tgts.reserve(size_t(stride));
            std::vector<float> hr;
            std::vector<uint32_t> bt;
            const int need_lo = start_pos - 1;
            const int need_hi = window - 2;
            for (int p = 0; p <= need_hi; p += 8) {
                const int m = std::min(8, (need_hi + 1) - p);
                bt.assign(ct + p, ct + p + m);
                gpu.forward_batch(bt, nullptr, false);
                gpu.get_hidden(hr);
                if (int(hr.size()) < m * 3072)
                    throw std::runtime_error("nll-decode: hidden rows mismatch");
                for (int r = 0; r < m; ++r) {
                    const int pos = p + r;
                    if (pos >= need_lo && pos <= need_hi) {
                        hsel.insert(hsel.end(), hr.begin() + size_t(r) * 3072,
                                    hr.begin() + size_t(r + 1) * 3072);
                        tgts.push_back(ct[pos + 1]);
                    }
                }
            }
            pf_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
            const auto h0 = std::chrono::steady_clock::now();
            const int n_targets = int(tgts.size());
            std::vector<double> nlls(static_cast<size_t>(n_targets));
            gpu.score_hidden_nll(hsel.data(), n_targets, tgts.data(), nlls.data());
            head_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
            double csum = 0.0;
            for (int j = 0; j < n_targets; ++j) csum += nlls[size_t(j)];
            per_chunk_sum.push_back(csum);
            total_sum += csum;
            scored += n_targets;
            if (verbose) {
                std::printf("nll-decode: chunk %d/%d sum=%.6f ppl=%.6f\n", ci + 1, chunks,
                            csum, std::exp(csum / double(n_targets)));
                std::cout.flush();
            }
        }
        const double mean_nll = total_sum / double(scored);
        const double ppl = std::exp(mean_nll);
        std::printf("nll_result: chunks=%d window=%d stride=%d scored_tokens=%ld sum_nll=%.10f "
                    "mean_nll=%.10f ppl=%.10f pf_s=%.3f head_s=%.3f\n",
                    chunks, window, stride, scored, total_sum, mean_nll, ppl, pf_s, head_s);
        std::cout.flush();
        if (!json_path.empty()) {
            std::ofstream jf(json_path);
            jf << std::setprecision(12);
            jf << "{\n  \"ppl\": " << ppl << ",\n  \"mean_nll\": " << mean_nll
               << ",\n  \"sum_nll\": " << total_sum
               << ",\n  \"scored_tokens\": " << scored << ",\n  \"chunks\": " << chunks
               << ",\n  \"window\": " << window << ",\n  \"stride\": " << stride
               << ",\n  \"decode_path\": true,\n  \"kv_mode\": \""
               << (kv_mode_sel == 2 ? "k8v4rot" : (kv_mode_sel == 1 ? "fp16" : "fp32"))
               << "\",\n  \"load_s\": " << load_s << ",\n  \"gpu_init_s\": " << gpu_init_s
               << ",\n  \"prefill_s\": " << pf_s << ",\n  \"head_score_s\": " << head_s
               << ",\n  \"per_chunk\": [";
            for (int ci = 0; ci < chunks; ++ci) {
                const double csum = per_chunk_sum[size_t(ci)];
                jf << (ci ? "," : "") << "\n    {\"chunk\": " << ci
                   << ", \"scored_tokens\": " << stride << ", \"sum_nll\": " << csum
                   << ", \"ppl\": " << std::exp(csum / double(stride)) << "}";
            }
            jf << "\n  ]\n}\n";
        }
        return 0;
    }
    // Head scorer (target output head only; expert cache disabled to leave VRAM
    // for M5Prefill). Skip layers via normal init (light: ~3 GB VRAM).
    M5Gpu gpu;
    M5GpuOptions go;
    go.max_ctx = window;
    go.expert_cache_gb = 0.0;
    go.hot_cache = false;
    go.kv_fp16 = kv_fp16;
    go.verbose = false;
    const auto tg0 = std::chrono::steady_clock::now();
    if (!gpu.init(&model, go, err)) {
        std::cerr << "nll: gpu init failed: " << err << "\n";
        return 1;
    }
    const double gpu_init_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
    M5Prefill pf;
    M5PrefillOptions po;
    po.max_ctx = window;
    po.max_chunk = window;
    po.micro_batch = 1024;
    po.expert_cache_gb = prefill_cache_gb > 0.0 ? prefill_cache_gb : 8.0;
    po.pin_experts = true;
    po.kv_fp16 = kv_fp16;
    po.accurate_mode = prefill_accurate;
    po.verbose = verbose;
    po.profile = false;
    const auto tp0 = std::chrono::steady_clock::now();
    if (!pf.init(&model, po, err)) {
        std::cerr << "nll: prefill module init failed: " << err << "\n";
        return 1;
    }
    const double pf_init_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    if (verbose) {
        std::printf("nll: gpu_init_s=%.3f prefill_init_s=%.3f prefill_stats=%s\n", gpu_init_s,
                    pf_init_s, pf.stats().c_str());
        std::cout.flush();
    }
    std::ofstream nll_out;
    if (!nll_out_path.empty()) {
        nll_out.open(nll_out_path);
        if (!nll_out) {
            std::cerr << "nll: cannot open --nll-out " << nll_out_path << "\n";
            return 1;
        }
        nll_out << std::setprecision(10);
    }
    const int start_pos = window - stride;
    const int n_targets = stride;
    std::vector<double> per_chunk_sum;
    per_chunk_sum.reserve(size_t(chunks));
    double total_sum = 0.0;
    long scored = 0;
    double pf_s = 0.0, head_s = 0.0;
    std::vector<float> hidden;
    std::vector<double> nlls;
    nlls.resize(size_t(n_targets));
    for (int ci = 0; ci < chunks; ++ci) {
        const uint32_t* ct = tokens.data() + size_t(ci) * size_t(window);
        pf.reset();
        hidden.clear();
        const auto c0 = std::chrono::steady_clock::now();
        pf.prefill_with_hidden(ct, window, nullptr, &hidden);
        pf_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - c0).count();
        if (hidden.size() != size_t(window) * 3072) {
            std::cerr << "nll: prefill hidden rows size mismatch (" << hidden.size() << ")\n";
            return 1;
        }
        const auto h0 = std::chrono::steady_clock::now();
        gpu.score_hidden_nll(hidden.data() + size_t(start_pos - 1) * 3072, n_targets,
                             ct + start_pos, nlls.data());
        head_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - h0).count();
        double csum = 0.0;
        for (int j = 0; j < n_targets; ++j) {
            const double v = nlls[size_t(j)];
            csum += v;
            if (nll_out.is_open()) {
                nll_out << ci << ' ' << (start_pos + j) << ' ' << ct[start_pos + j] << ' '
                        << v << '\n';
            }
        }
        per_chunk_sum.push_back(csum);
        total_sum += csum;
        scored += n_targets;
        if (verbose) {
            std::printf("nll: chunk %d/%d sum=%.6f ppl=%.6f\n", ci + 1, chunks, csum,
                        std::exp(csum / double(n_targets)));
            std::cout.flush();
        }
    }
    if (nll_out.is_open()) nll_out.close();
    const double mean_nll = total_sum / double(scored);
    const double ppl = std::exp(mean_nll);
    const double elapsed_s = pf_s + head_s;
    std::printf("nll_result: chunks=%d window=%d stride=%d scored_tokens=%ld sum_nll=%.10f "
                "mean_nll=%.10f ppl=%.10f pf_s=%.3f head_s=%.3f\n",
                chunks, window, stride, scored, total_sum, mean_nll, ppl, pf_s, head_s);
    std::cout.flush();
    if (!json_path.empty()) {
        std::ofstream jf(json_path);
        jf << std::setprecision(12);
        jf << "{\n  \"ppl\": " << ppl << ",\n  \"mean_nll\": " << mean_nll
           << ",\n  \"sum_nll\": " << total_sum << ",\n  \"scored_tokens\": " << scored
           << ",\n  \"chunks\": " << chunks << ",\n  \"window\": " << window
           << ",\n  \"stride\": " << stride << ",\n  \"accurate_mode\": "
           << (prefill_accurate ? "true" : "false") << ",\n  \"kv_fp16\": "
           << (kv_fp16 ? "true" : "false") << ",\n  \"load_s\": " << load_s
           << ",\n  \"gpu_init_s\": " << gpu_init_s << ",\n  \"prefill_init_s\": " << pf_init_s
           << ",\n  \"prefill_s\": " << pf_s << ",\n  \"head_score_s\": " << head_s
           << ",\n  \"per_chunk\": [";
        for (int ci = 0; ci < chunks; ++ci) {
            const double csum = per_chunk_sum[size_t(ci)];
            jf << (ci ? "," : "") << "\n    {\"chunk\": " << ci
               << ", \"scored_tokens\": " << n_targets << ", \"sum_nll\": " << csum
               << ", \"ppl\": " << std::exp(csum / double(n_targets)) << "}";
        }
        jf << "\n  ]\n}\n";
        jf.close();
    }
    return 0;
}

int main(int argc, char** argv) {
    // Engine A/B: host AVX-512 persistent-spin pool (M5_HOST_POOL=1) is
    // slower when overlapped with GPU MoE hit kernels (plain essay 57.45 vs
    // 59.53 t/s, expert_cpu 2.99 vs 2.12 ms); default to the OpenMP path
    // while preserving explicit M5_HOST_POOL override.
    if (!std::getenv("M5_HOST_POOL")) setenv("M5_HOST_POOL", "0", 0);
    std::string model_path, tokens_arg, tokens_file, json_path, logits_out;
    int gen = 0;
    int max_ctx = 8192;
    int top_n = 0;
    double cache_gb = 14.0;
    bool check_only = false;
    bool selftest = false;
    bool moe_cpu_only = false;
    bool compare_cpu = false;
    bool compare_cpu_gen = false;
    bool verbose = true;
    int spec_ngram = 0;
    int spec_window = 1024;
    int spec_min_n = 2;
    bool batch_prefill = false;
    bool host_miss = false;
    bool admit_misses = false;
    std::string host_down_sidecar;
    bool kv_fp16 = false;
    int kv_mode_sel = 0;  // 0=fp32, 1=fp16, 2=k8v4rot
    bool prefill_module = false;
    int prefill_max_chunk = 0;
    double prefill_cache_gb = -1.0;
    bool prefill_profile = false;
    bool prefill_accurate = false;
    bool mtp_discard_verify = false;
    bool nll_mode = false;
    bool nll_decode = false;
    std::string nll_tokens_file, nll_out_path;
    int nll_window = 2048, nll_stride = 1024, nll_chunks = -1;
    std::string logits_steps;
    bool ignore_eos = false;
    std::string drafter_mode = "none";
    std::string mtp_model_path;
    int draft_tokens = 2;
    std::string draft_policy = "fixed";
    double draft_p_min = 0.0, draft_margin_min = 0.0;
    int mtp_suffix = -1;  // -1 auto (domain-gated codeedit), 0 off, >0 max extra tokens
    double adaptive_margin = 1.015;
    int adaptive_probe = 16;
    std::string mtp_draft_head = "default";
    bool mtp_debug = false;
    bool cache_gb_explicit = false;
    bool no_hot_cache = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::cerr << "missing arg for " << a << "\n";
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--tokens") tokens_arg = next();
        else if (a == "--tokens-file" || a == "--raw-tokens-file") tokens_file = next();
        else if (a == "--gen") gen = std::stoi(next());
        else if (a == "--max-ctx") max_ctx = std::stoi(next());
        else if (a == "--json") json_path = next();
        else if (a == "--logits-out") logits_out = next();
        else if (a == "--top") top_n = std::stoi(next());
        else if (a == "--expert-cache-gb") { cache_gb = std::stod(next()); cache_gb_explicit = true; }
        else if (a == "--moe-cpu-only") moe_cpu_only = true;
        else if (a == "--drafter") drafter_mode = next();
        else if (a == "--mtp-model") mtp_model_path = next();
        else if (a == "--draft-tokens") draft_tokens = std::stoi(next());
        else if (a == "--draft-policy") draft_policy = next();
        else if (a == "--adaptive-margin") adaptive_margin = std::stod(next());
        else if (a == "--adaptive-probe") adaptive_probe = std::stoi(next());
        else if (a == "--draft-p-min") draft_p_min = std::stod(next());
        else if (a == "--draft-margin-min") draft_margin_min = std::stod(next());
        else if (a == "--mtp-draft-head") mtp_draft_head = next();
        else if (a == "--mtp-suffix") mtp_suffix = std::stoi(next());
        else if (a == "--no-mtp-suffix") mtp_suffix = 0;
        else if (a == "--mtp-debug") mtp_debug = true;
        else if (a == "--no-hot-cache") no_hot_cache = true;
        else if (a == "--spec-ngram") spec_ngram = std::stoi(next());
        else if (a == "--spec-window") spec_window = std::stoi(next());
        else if (a == "--spec-min-n") spec_min_n = std::stoi(next());
        else if (a == "--batch-prefill") batch_prefill = true;
        else if (a == "--host-miss") host_miss = true;
        else if (a == "--admit-misses") admit_misses = true;
        else if (a == "--host-down-sidecar") host_down_sidecar = next();
        else if (a == "--kv-fp16") { kv_fp16 = true; kv_mode_sel = 1; }
        else if (a == "--kv-mode") {
            const std::string v = next();
            if (v == "fp32") kv_mode_sel = 0;
            else if (v == "fp16") kv_mode_sel = 1;
            else if (v == "k8v4rot") kv_mode_sel = 2;
            else { std::cerr << "--kv-mode must be fp32|fp16|k8v4rot\n"; return 2; }
        }
        else if (a == "--prefill-module") prefill_module = true;
        else if (a == "--prefill-max-chunk") prefill_max_chunk = std::stoi(next());
        else if (a == "--prefill-cache-gb") prefill_cache_gb = std::stod(next());
        else if (a == "--prefill-profile") prefill_profile = true;
        else if (a == "--prefill-accurate") prefill_accurate = true;
        else if (a == "--mtp-discard-verify") mtp_discard_verify = true;
        else if (a == "--nll-decode") nll_decode = true;
        else if (a == "--nll-tokens-file") { nll_tokens_file = next(); nll_mode = true; }
        else if (a == "--nll-window") nll_window = std::stoi(next());
        else if (a == "--nll-stride") nll_stride = std::stoi(next());
        else if (a == "--nll-chunks") nll_chunks = std::stoi(next());
        else if (a == "--nll-out") nll_out_path = next();
        else if (a == "--logits-steps") logits_steps = next();
        else if (a == "--ignore-eos") ignore_eos = true;
        else if (a == "--compare-cpu") compare_cpu = true;
        else if (a == "--compare-cpu-gen") { compare_cpu = true; compare_cpu_gen = true; }
        else if (a == "--quiet") verbose = false;
        else if (a == "--check") check_only = true;
        else if (a == "--selftest") selftest = true;
        else if (a == "--help" || a == "-h") {
            std::cout
                << "usage: citrus_m5 --model FILE [--check] [--selftest]"
                   " [--tokens 1,2,3 | --tokens-file F | --raw-tokens-file F]"
                   "   (tokens-file/raw-tokens-file are raw LE uint32 IDs used verbatim, no BOS added)"
                   " [--gen N] [--max-ctx N]"
                   " [--expert-cache-gb X] [--moe-cpu-only] [--compare-cpu]"
                   " [--compare-cpu-gen] [--json OUT] [--logits-out FILE] [--top N]"
                   " [--spec-ngram D] [--spec-window W] [--batch-prefill] [--host-miss]"
                   " [--admit-misses] [--host-down-sidecar FILE] [--kv-fp16]"
                   " [--kv-mode fp32|fp16|k8v4rot] [--prefill-module]"
                   " [--prefill-max-chunk N] [--prefill-cache-gb X] [--prefill-profile]"
                   " [--prefill-accurate]"
                   " [--nll-tokens-file F --nll-window W --nll-stride S --nll-chunks N --nll-out F]"
                   " [--nll-decode]"
                   " [--spec-min-n N] [--logits-steps FILE]"
                   " [--ignore-eos] [--drafter none|mtp] [--mtp-model FILE]"
                   " [--draft-tokens N] [--draft-policy fixed|adaptive]"
                   " [--mtp-discard-verify]"
                   " [--adaptive-margin X] [--adaptive-probe N]"
                   " [--draft-p-min P] [--draft-margin-min M]"
                   " [--mtp-draft-head default|q8|q4] [--mtp-suffix N] [--no-mtp-suffix]"
                   " [--mtp-debug]"
                   " [--no-hot-cache]\n";
            return 0;
        } else {
            std::cerr << "unknown arg " << a << "\n";
            return 2;
        }
    }
    if (model_path.empty()) {
        std::cerr << "--model required\n";
        return 2;
    }
    if (drafter_mode != "none" && drafter_mode != "mtp") {
        std::cerr << "unknown --drafter " << drafter_mode << " (use none|mtp)\n";
        return 2;
    }
    const bool use_mtp = drafter_mode == "mtp";
    if (use_mtp && spec_ngram > 0) {
        std::cerr << "--drafter mtp and --spec-ngram are mutually exclusive\n";
        return 2;
    }
    if (use_mtp && (draft_tokens < 1 || draft_tokens > 7)) {
        std::cerr << "--draft-tokens must be 1..7 for MTP verification batch (max 8 tokens)\n";
        return 2;
    }
    if (draft_policy != "fixed" && draft_policy != "adaptive") {
        std::cerr << "--draft-policy must be fixed|adaptive\n";
        return 2;
    }
    if (draft_p_min < 0.0 || draft_margin_min < 0.0) {
        std::cerr << "--draft-p-min/--draft-margin-min must be >= 0\n";
        return 2;
    }
    int mtp_head_opt = -1;
    if (mtp_draft_head != "default") {
        mtp_head_opt = mtp::mtp_draft_head_from_name(mtp_draft_head);
        if (mtp_head_opt < 0) {
            std::cerr << "--mtp-draft-head must be default|q8|q4\n";
            return 2;
        }
    }
    M5Model model;
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    if (!model.open(model_path, err)) {
        std::cerr << "model load failed: " << err << "\n";
        return 1;
    }
    const double load_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    int n_gdn = 0, n_attn = 0, n_moe = 0, n_dense = 0;
    for (const auto& l : model.layers) {
        if (l.is_gdn) ++n_gdn; else ++n_attn;
        if (l.is_moe) ++n_moe; else if (l.has_ffn) ++n_dense;
    }
    std::cout << "loaded model: layers=" << model.cfg.n_layers << " gdp=" << n_gdn
              << " attn=" << n_attn << " moe=" << n_moe << " dense_ffn=" << n_dense
              << " hidden=" << model.cfg.hidden << " vocab=" << model.cfg.vocab
              << " load_s=" << load_s << "\n";
    int selftest_rc = 0;
    if (selftest) {
        std::string report;
        const int fails = m5_gpu_selftest(model, report);
        std::cout << report;
        std::cout.flush();
        selftest_rc = fails;
        if (tokens_arg.empty() && tokens_file.empty() && gen == 0) return fails ? 1 : 0;
    }
    if (check_only && tokens_arg.empty() && tokens_file.empty()) return selftest_rc ? 1 : 0;
    if (kv_mode_sel == 1) kv_fp16 = true;
    if (nll_mode) {
        return run_nll_mode(model, nll_tokens_file, nll_out_path, nll_window, nll_stride,
                            nll_chunks, json_path, kv_fp16, prefill_accurate,
                            prefill_cache_gb, verbose, load_s, kv_mode_sel, nll_decode,
                            host_down_sidecar);
    }

    std::vector<uint32_t> prompt;
    if (!tokens_arg.empty()) {
        prompt = parse_tokens(tokens_arg);
    } else if (!tokens_file.empty()) {
        prompt = read_u32_file(tokens_file);
        if (prompt.empty()) {
            std::cerr << "tokens file is empty: " << tokens_file << "\n";
            return 2;
        }
        if (verbose)
            std::cout << "tokens_file=" << tokens_file << " raw_ids=" << prompt.size()
                      << " first_tok=" << prompt.front() << " (verbatim, no BOS added)\n";
    }
    if (prompt.empty()) prompt = {1};
    const int spec_slack =
        (use_mtp || spec_ngram > 0) ? std::max(16, draft_tokens + 10) : 4;
    if (max_ctx < int(prompt.size()) + std::max(gen, 1) + spec_slack)
        max_ctx = int(prompt.size()) + std::max(gen, 1) + spec_slack;
    // Full --max-ctx allocation (same as final22): smaller per-request
    // allocations change M5Prefill/max_ctx VRAM layout and expert-cache slot
    // counts, which flipped near-tie greedy tokens at 100K (token 33) against
    // the final22 parity reference.  Opt-in small sizing is available with
    // M5_ALLOC_CTX=small for memory-constrained runs.
    int alloc_ctx = max_ctx;
    {
        const char* ev = std::getenv("M5_ALLOC_CTX");
        if (ev && std::strcmp(ev, "small") == 0) {
            alloc_ctx = int(prompt.size()) + std::max(gen, 1) + spec_slack;
            if (alloc_ctx > max_ctx) alloc_ctx = max_ctx;
        }
    }
    const int ctx_cap = alloc_ctx;
    if (use_mtp) {
        if (mtp_model_path.empty()) {
            const size_t slash = model_path.find_last_of('/');
            const std::string dir = slash == std::string::npos ? std::string(".")
                                                                : model_path.substr(0, slash);
            mtp_model_path = dir + "/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
        }
        {
            std::ifstream mf(mtp_model_path, std::ios::binary);
            if (!mf) {
                std::cerr << "mtp model not found: " << mtp_model_path
                          << " (pass --mtp-model FILE)\n";
                return 1;
            }
        }
        // MTP weights (~2.53 GiB) + target dense/workspace must fit in 16 GB.
        // Target init picks the cache last, caps it by available VRAM minus a
        // 512 MiB reserve, and auto-clips at long ctx. Requesting 14 GB lets
        // it use all safe headroom (at 8K ~9.9 GB with MTP Q4, ~12.5 GB plain).
        if (!cache_gb_explicit) cache_gb = 14.0;
    }

    // Optional batched prefill module (m5_prefill.*): run prompt before
    // allocating the target decode engine; save state to host so the prefill
    // engine's VRAM is released before M5Gpu::init().
    PinnedBuf pf_host_gdp, pf_host_conv, pf_host_idx, pf_host_kv;
    std::vector<float> pf_logits;
    std::vector<float> pf_hidden;
    std::vector<uint64_t> pf_route_counts;
    double pf_init_s = 0.0, pf_core_s = 0.0;
    if (prefill_module) {
        M5Prefill pf;
        M5PrefillOptions po;
        po.max_ctx = alloc_ctx;
        const int np = int(prompt.size());
        int mc = prefill_max_chunk;
        if (mc <= 0) {
            if (np <= 1024) mc = 1024;
            else if (np <= 4096) mc = 4096;
            else if (np <= 5000) mc = 5000;
            else if (np <= 17000) mc = 17000;
            else if (np <= 65550) mc = std::min(65550, np + 512);
            else mc = 65550;
        }
        po.max_chunk = mc;
        po.micro_batch = 1024;
        po.expert_cache_gb = prefill_cache_gb >= 0.0 ? prefill_cache_gb : 12.0;
        po.pin_experts = true;
        po.kv_fp16 = (kv_mode_sel != 0);
        po.verbose = verbose;
        po.profile = prefill_profile;
        po.accurate_mode = prefill_accurate;
        const auto pi0 = std::chrono::steady_clock::now();
        if (!pf.init(&model, po, err)) {
            std::cerr << "prefill module init failed: " << err << "\n";
            return 1;
        }
        pf_init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pi0).count();
        if (pf.n_gdp_layers() != n_gdn || pf.n_attn_layers() != n_attn) {
            std::cerr << "prefill module layer geometry mismatch\n";
            return 1;
        }
        const auto pc0 = std::chrono::steady_clock::now();
        if (use_mtp && gen > 1)
            pf.prefill_with_hidden(prompt, &pf_logits, &pf_hidden);
        else
            pf.prefill(prompt, &pf_logits);
        pf.get_route_counts(pf_route_counts);
        if (gen > 1) {
            const size_t ngp = size_t(pf.n_gdp_layers());
            const size_t nat = size_t(pf.n_attn_layers());
            const size_t mctx = size_t(pf.max_ctx());
            const size_t gdp_elems = ngp * 24 * 64 * 128;
            const size_t conv_elems = ngp * 3 * 16896;
            const size_t idx_elems = nat * mctx * 128;
            const size_t kv_bytes = nat * mctx * 512 * ((kv_mode_sel != 0) ? 2 : 4);
            const size_t gdp_bytes = gdp_elems * sizeof(float);
            const size_t conv_bytes = conv_elems * sizeof(float);
            const size_t idx_bytes = idx_elems * sizeof(float);
            if (!pf_host_gdp.alloc(gdp_bytes) || !pf_host_conv.alloc(conv_bytes) ||
                !pf_host_idx.alloc(idx_bytes) || !pf_host_kv.alloc(kv_bytes)) {
                std::cerr << "prefill pinned host state allocation failed\n";
                return 1;
            }
            cudaError_t ce = cudaMemcpy(pf_host_gdp.p, pf.gdp_state(), gdp_bytes,
                                        cudaMemcpyDeviceToHost);
            if (ce == cudaSuccess)
                ce = cudaMemcpy(pf_host_conv.p, pf.conv_hist(), conv_bytes,
                                cudaMemcpyDeviceToHost);
            if (ce != cudaSuccess) {
                std::cerr << "prefill state copy failed: " << cudaGetErrorString(ce) << "\n";
                return 1;
            }
            try {
                // Phase M5-5: slice KV/indexer handoff to the valid prompt
                // length instead of copying the full max_ctx slabs.
                pf.export_kv_state(pf_host_kv.p, pf_host_idx.p, int(prompt.size()));
            } catch (const std::exception& e) {
                std::cerr << "prefill state copy failed: " << e.what() << "\n";
                return 1;
            }
        }
        pf_core_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - pc0).count();
        if (verbose)
            std::cout << "prefill_module: max_chunk=" << mc << " init_s=" << pf_init_s
                      << " core_s=" << pf_core_s << " stats=" << pf.stats() << "\n";
    }

    // Load/initialize the MTP drafter first so its VRAM is already accounted
    // for when the target engine sizes/clips its expert cache (target keeps a
    // 512 MiB reserve, giving >=512 MiB headroom with the default 7 GB cache).
    mtp::M5MtpDrafter mtp;
    double mtp_init_s = 0.0;
    if (use_mtp) {
        mtp::M5MtpOptions mo;
        mo.max_ctx = alloc_ctx;
        mo.verbose = verbose;
        mo.draft_head = mtp_head_opt;
        const auto tm0 = std::chrono::steady_clock::now();
        if (!mtp.init(mtp_model_path, mo, err)) {
            std::cerr << "mtp init failed: " << err << "\n";
            return 1;
        }
        mtp_init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tm0).count();
        mtp.reset();
        if (verbose) {
            const auto& mi = mtp.info();
            std::cout << "mtp: init_s=" << mtp_init_s << " tensors=" << mi.n_tensors
                      << " file_bytes=" << mi.file_bytes << " vram_experts="
                      << mi.vram_experts_bytes << " vram_other=" << mi.vram_other_bytes
                      << " draft_head=" << mtp::mtp_draft_head_name(mi.draft_head)
                      << " vram_head=" << mi.vram_head_bytes << "\n";
        }
    }

    M5GpuOptions opts;
    opts.max_ctx = alloc_ctx;
    opts.expert_cache_gb = cache_gb;
    opts.moe_cpu_only = moe_cpu_only;
    opts.verbose = verbose;
    opts.hot_cache = !no_hot_cache;
    opts.kv_mode = kv_mode_sel;
    opts.kv_fp16 = (kv_mode_sel == 1);
    opts.host_down_sidecar = host_down_sidecar;
    if (spec_ngram > 0 || use_mtp) opts.spec_batch = 8;
    M5Gpu gpu;
    const auto tg0 = std::chrono::steady_clock::now();
    if (!gpu.init(&model, opts, err)) {
        std::cerr << "gpu init failed: " << err << "\n";
        return 1;
    }
    const double gpu_init_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tg0).count();
    double vram_free_mib_after_init = 0.0, vram_total_mib = 0.0;
    {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            vram_free_mib_after_init = double(free_b) / (1024.0 * 1024.0);
            vram_total_mib = double(total_b) / (1024.0 * 1024.0);
        } else {
            cudaGetLastError();
        }
    }
    if (verbose) {
        std::cout << "gpu: init_s=" << gpu_init_s << " kv_fp16=" << int(gpu.kv_is_fp16())
                  << " " << gpu.stats() << "\n";
        std::cout << "vram: free_mib=" << vram_free_mib_after_init << " total_mib="
                  << vram_total_mib << " used_mib="
                  << (vram_total_mib - vram_free_mib_after_init) << "\n";
    }
    gpu.reset();
    std::vector<float> logits;
    std::vector<uint32_t> generated;
    std::vector<float> prompt_logits;

    double mtp_observe_s = 0.0;
    std::vector<float> mtp_hrow, mtp_hchunk;
    std::vector<uint32_t> mtp_tchunk;
    double cache_prep_s = 0.0, prefill_import_s = 0.0, prefill_s = 0.0;
    if (prefill_module) {
        if (gen > 1) {
            const auto im0 = std::chrono::steady_clock::now();
            gpu.import_state_from_host(pf_host_gdp.p, pf_host_conv.p, pf_host_kv.p,
                                       pf_host_idx.p, int(prompt.size()));
            prefill_import_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - im0).count();
            pf_host_gdp.release();
            pf_host_conv.release();
            pf_host_idx.release();
            pf_host_kv.release();
            if (!pf_route_counts.empty()) {
                gpu.set_route_counts(pf_route_counts.data(), pf_route_counts.size());
                pf_route_counts.clear();
                pf_route_counts.shrink_to_fit();
            }
            if (const char* rcf = std::getenv("M5_ROUTE_COUNTS_FILE")) {
                std::ifstream rf(rcf);
                if (rf) {
                    std::vector<uint64_t> cnt(size_t(n_gdn + n_attn) * 512, 0);
                    int l = 0, e = 0;
                    uint64_t c = 0;
                    while (rf >> l >> e >> c) {
                        if (l >= 0 && l < n_gdn + n_attn && e >= 0 && e < 512)
                            cnt[size_t(l) * 512 + size_t(e)] = c;
                    }
                    gpu.set_route_counts(cnt.data(), cnt.size());
                }
            }
            const auto cp0 = std::chrono::steady_clock::now();
            cache_prep_s = gpu.prepare_decode_cache(false, host_miss);
            cache_prep_s = std::chrono::duration<double>(
                               std::chrono::steady_clock::now() - cp0).count();
        }
        logits = pf_logits;
        prefill_s = pf_core_s + prefill_import_s + cache_prep_s;
        if (use_mtp && gen > 1 && !pf_hidden.empty()) {
            const auto o0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < prompt.size();) {
                const int cn = int(std::min<size_t>(8, prompt.size() - i));
                mtp.observe_target_batch(prompt.data() + i,
                                         pf_hidden.data() + i * size_t(3072),
                                         cn, int(i));
                i += size_t(cn);
            }
            const double obs_s = std::chrono::duration<double>(
                                     std::chrono::steady_clock::now() - o0).count();
            mtp_observe_s += obs_s;
            prefill_s += obs_s;
            pf_hidden.clear();
            pf_hidden.shrink_to_fit();
        }
    } else {
        const auto t_start = std::chrono::steady_clock::now();
        if (batch_prefill) {
            for (size_t i = 0; i < prompt.size(); i += 8) {
                const size_t n = std::min<size_t>(8, prompt.size() - i);
                std::vector<uint32_t> chunk(prompt.begin() + i, prompt.begin() + i + n);
                std::vector<float>* lp = (i + n == prompt.size()) ? &logits : nullptr;
                gpu.forward_batch(chunk, lp, false);
                if (use_mtp) {
                    gpu.get_hidden(mtp_hrow);
                    const auto o0 = std::chrono::steady_clock::now();
                    mtp.observe_target_batch(chunk.data(), mtp_hrow.data(), int(n), int(i));
                    mtp_observe_s += std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - o0).count();
                }
            }
        } else if (use_mtp) {
            int chunk_start = 0;
            for (size_t i = 0; i < prompt.size(); ++i) {
                gpu.forward_token(prompt[i], logits, i + 1 == prompt.size() || gen > 0);
                gpu.get_hidden(mtp_hrow);
                mtp_tchunk.push_back(prompt[i]);
                mtp_hchunk.insert(mtp_hchunk.end(), mtp_hrow.begin(), mtp_hrow.end());
                if (mtp_tchunk.size() == 8 || i + 1 == prompt.size()) {
                    const int cn = int(mtp_tchunk.size());
                    const auto o0 = std::chrono::steady_clock::now();
                    mtp.observe_target_batch(mtp_tchunk.data(), mtp_hchunk.data(), cn,
                                             chunk_start);
                    mtp_observe_s += std::chrono::duration<double>(
                                         std::chrono::steady_clock::now() - o0).count();
                    chunk_start += cn;
                    mtp_tchunk.clear();
                    mtp_hchunk.clear();
                }
            }
        } else {
            for (size_t i = 0; i < prompt.size(); ++i) {
                gpu.forward_token(prompt[i], logits, i + 1 == prompt.size() || gen > 0);
            }
        }
        if (gen > 1) {
            if (const char* rcf = std::getenv("M5_ROUTE_COUNTS_FILE")) {
                std::ifstream rf(rcf);
                if (rf) {
                    std::vector<uint64_t> cnt(size_t(n_gdn + n_attn) * 512, 0);
                    int l = 0, e = 0;
                    uint64_t c = 0;
                    while (rf >> l >> e >> c) {
                        if (l >= 0 && l < n_gdn + n_attn && e >= 0 && e < 512)
                            cnt[size_t(l) * 512 + size_t(e)] = c;
                    }
                    gpu.set_route_counts(cnt.data(), cnt.size());
                }
            }
            cache_prep_s = gpu.prepare_decode_cache(false, host_miss);
        }
        prefill_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    }
    if (!logits.empty()) prompt_logits = logits;
    if (verbose) std::cout << "stats_after_prefill: " << gpu.stats() << "\n";
    if (host_miss) gpu.set_host_miss(true);
    if (admit_misses) gpu.set_admit_misses(true);

    if (!logits_out.empty() && !prompt_logits.empty()) {
        std::ofstream lf(logits_out, std::ios::binary);
        lf.write(reinterpret_cast<const char*>(prompt_logits.data()),
                 std::streamsize(prompt_logits.size() * sizeof(float)));
    }
    if (top_n > 0 && !logits.empty()) {
        auto ids = top_ids(logits, top_n);
        std::cout << "top_logits:";
        for (int i : ids) std::cout << " " << i << ":" << logits[size_t(i)];
        std::cout << "\n";
    }

    M5Cpu cpu;
    std::vector<float> cpu_logits;
    if (compare_cpu) {
        if (!cpu.init(&model, max_ctx, err)) {
            std::cerr << "cpu init failed: " << err << "\n";
            return 1;
        }
        cpu.reset();
        for (size_t i = 0; i < prompt.size(); ++i)
            cpu.forward_token(prompt[i], cpu_logits, true);
        compare_logits(prompt_logits, cpu_logits, "gpu", "cpu");
        std::cout.flush();
    }

    double decode_s = 0;
    uint64_t spec_drafts = 0, spec_accepted = 0, spec_forwards = 0, spec_rounds = 0;
    double spec_draft_s = 0.0, spec_verify_s = 0.0, spec_observe_s = 0.0;
    double spec_plain_s = 0.0;
    uint64_t spec_plain_fallbacks = 0;
    uint64_t spec_k_counts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t spec_conf_discarded = 0;
    uint64_t suf_prop = 0, suf_accepted = 0;
    std::ofstream logits_steps_f;
    if (!logits_steps.empty() && !prompt_logits.empty()) {
        logits_steps_f.open(logits_steps, std::ios::binary);
        logits_steps_f.write(reinterpret_cast<const char*>(prompt_logits.data()),
                             std::streamsize(prompt_logits.size() * sizeof(float)));
    }
    if (gen > 0 && use_mtp) {
        const auto td0 = std::chrono::steady_clock::now();
        auto argmax_of = [](const std::vector<float>& lg) -> uint32_t {
            return uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
        };
        if (logits.empty()) {
            std::cerr << "mtp: no prompt logits available\n";
            return 1;
        }
        uint32_t id_last = argmax_of(logits);
        int pos0 = int(prompt.size());
        if (gpu.position() != pos0) {
            std::cerr << "mtp: target position mismatch " << gpu.position() << " vs prompt "
                      << pos0 << "\n";
            return 1;
        }
        int emitted = 0;
        bool stop = false;
        std::vector<uint32_t> drafts, batch;
        std::vector<float> verify_h;
        std::vector<float> dummy_logits;
        const bool adaptive = (draft_policy == "adaptive");
        // Online cost/acceptance estimates for adaptive K (ms). Priors scale
        // with prompt context (8K anchor: verify M ~ 16+5.4*(M-1) ms; 60K
        // CPU-miss-bound: ~19+14*(M-1) ms); every measured round updates the
        // EMA in BOTH directions so a long low-hit context can fall back to
        // plain decode when verify wall cost exceeds the plain forward.
        // Long-context plain-only guard: at >=48K prompt tokens the verify
        // batch scales ~2x the wall cost of a single forward (hit rate <50%,
        // CPU-miss bound), so even 90% draft acceptance cannot beat plain
        // decode.  Skip all MTP work (draft, verify, observe) and run the
        // exact plain token loop; MTP never trails plain.
        bool mtp_plain_only = false;
        if (adaptive && prompt.size() >= 48000) {
            const char* lp = std::getenv("M5_MTP_LONG_PLAIN");
            if (!(lp && (std::strcmp(lp, "0") == 0 || std::strcmp(lp, "off") == 0))) {
                const double cx = std::min(1.0, double(prompt.size()) / 65000.0);
                const double p_hi = 0.85;
                const double plain_rate0 = 1.0 / (15.5 + 4.0 * cx + 0.15 + 0.03);
                const double rate1_hi =
                    (1.0 + p_hi) /
                    (15.5 + 4.0 * cx + (4.0 + 11.0 * cx) + 2.0 + 0.15 + 0.03);
                if (rate1_hi < plain_rate0 * 1.05) mtp_plain_only = true;
            }
        }
        if (mtp_plain_only) {
            // Exact plain decode (byte-identical greedy stream, no MTP work).
            while (emitted < gen && !stop) {
                generated.push_back(id_last);
                ++emitted;
                if (!ignore_eos && id_last == 2 && emitted < gen) break;
                if (emitted >= gen) break;
                gpu.forward_token(id_last, dummy_logits, false);
                const uint32_t next_tok = uint32_t(gpu.last_argmax());
                pos0 += 1;
                id_last = next_tok;
            }
            decode_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
        } else {
        // Stable min-updated cost table (matches final22 adaptive behavior
        // for <=4K prompts: essay/prose/code/edit/agent_short use K=2), with
        // an extra context slope for medium-long prompts (>4K) so verify cost
        // that scales with CPU-miss wall time lowers K / falls back to plain.
        const int mtp_head_actual = use_mtp ? mtp.info().draft_head : 0;
        const double ctx_pen = std::min(1.0, std::max(0.0, (double(prompt.size()) - 4096.0) /
                                                            55000.0));
        double est_v_ms[9] = {0.0,         20.8,               30.5,
                              38.2,        45.8,               53.5,
                              61.2,        68.9,               76.6};
        for (int m = 1; m <= 8; ++m)
            est_v_ms[m] += ctx_pen * 13.0 * double(m - 1);
        double est_d_ms = (mtp_head_actual == mtp::M5_MTP_DRAFT_HEAD_Q4_0) ? 1.72 : 2.60;
        double est_o_ms = 0.09;
        double p_acc = 7.2, p_tested = 10.0;  // prior acceptance ~0.72
        int adapt_iter = 0;
        int last_spec_iter = -1000000;
        // Domain-gated exact suffix/n-gram proposals chained with MTP.
        int mtp_suffix_max = 0;  // suffix proposals opt-in (--mtp-suffix N)
        if (mtp_suffix >= 0) mtp_suffix_max = mtp_suffix;
        int suffix_domain_mode = 3;  // 3=codeedit only, 2=codeedit+general, 1=all, 0=off
        if (const char* sd = std::getenv("M5_SUFFIX_DOMAIN")) {
            if (std::strcmp(sd, "0") == 0 || std::strcmp(sd, "off") == 0) suffix_domain_mode = 0;
            else if (std::strcmp(sd, "all") == 0 || std::strcmp(sd, "1") == 0) suffix_domain_mode = 1;
            else if (std::strcmp(sd, "codeedit_general") == 0) suffix_domain_mode = 2;
            else suffix_domain_mode = 3;
        }
        const int sel_dom = gpu.selected_hot_domain();
        bool suffix_on = mtp_suffix_max > 0 &&
                         (suffix_domain_mode == 1 ||
                          (suffix_domain_mode == 3 && sel_dom == 2) ||
                          (suffix_domain_mode == 2 && (sel_dom == 2 || sel_dom == 3)));
        M5SuffixDrafter sxd;
        sxd.set_window(131072);
        if (suffix_on) sxd.append_all(prompt.data(), prompt.size());
        double suf_rate = 0.75;
        int suf_tested = 0;
        auto choose_k = [&](int kcap) -> int {
            if (!adaptive) return kcap;
            const double p = std::min(0.98, std::max(0.01, p_acc / p_tested));
            const double plain_rate = 1.0 / (est_v_ms[1] + est_o_ms + 0.03);
            int best = 0;
            double best_rate = plain_rate;
            double pk = 1.0, tok = 1.0;
            for (int k = 1; k <= kcap; ++k) {
                pk *= p;
                tok += pk;
                const double cost =
                    est_v_ms[std::min(k + 1, 8)] + double(k) * est_d_ms + est_o_ms + 0.03;
                const double r = tok / cost;
                if (r > best_rate) { best_rate = r; best = k; }
            }
            if (best > 0 && best_rate < plain_rate * adaptive_margin) best = 0;
            return best;
        };
        // Buffered MTP observations for plain-fallback rounds: observe_target_batch
        // amortizes weights across up to 8 tokens and avoids per-token GPU
        // observe overhead while adaptive falls back to plain decode.
        std::vector<uint32_t> obs_toks;
        std::vector<float> obs_hids;
        int obs_start = 0;
        auto flush_obs = [&]() {
            const int cnt = int(obs_toks.size());
            if (cnt <= 0) return;
            const auto o0 = std::chrono::steady_clock::now();
            mtp.observe_target_batch(obs_toks.data(), obs_hids.data(), cnt, obs_start);
            mtp.accept_drafts(cnt - 1);
            const double o_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - o0).count();
            spec_observe_s += o_s;
            est_o_ms = std::min(est_o_ms, o_s * 1e3 / double(cnt));
            obs_start += cnt;
            obs_toks.clear();
            obs_hids.clear();
        };
        while (emitted < gen && !stop) {
            ++adapt_iter;
            // id_last is a target-greedy pending token; emit it first (matches
            // plain/ngram ordering and avoids drafting when EOS/budget stops).
            generated.push_back(id_last);
            if (suffix_on) sxd.append(id_last);
            ++emitted;
            if (!ignore_eos && id_last == 2 && emitted < gen) {
                stop = true;
                break;
            }
            if (emitted >= gen) break;
            const int cap = std::min(draft_tokens, ctx_cap - 1 - pos0);
            if (cap <= 0) {
                std::cerr << "mtp: context capacity exhausted at pos " << pos0 << "\n";
                return 1;
            }
            int k_choice = choose_k(cap);
            if (adaptive && k_choice == 0 && adaptive_probe > 0 &&
                adapt_iter - last_spec_iter >= adaptive_probe) {
                k_choice = 1;  // periodic exploration probe while falling back
            }
            // Suffix-only speculative round as a plain-fallback alternative.
            bool suffix_only = false;
            int nd = 0;
            uint32_t sprop[8];
            int nsp = 0;
            if (adaptive && k_choice == 0 && suffix_on && emitted < gen) {
                const int sxcap = std::min({mtp_suffix_max, 7, ctx_cap - 1 - pos0});
                nsp = sxcap > 0 ? sxd.propose(sxcap, sprop) : 0;
                if (nsp > 0) {
                    const double ps = std::min(0.98, std::max(0.01, suf_rate));
                    double tok = 1.0, pk = 1.0;
                    for (int i = 0; i < nsp; ++i) { pk *= ps; tok += pk; }
                    const double rate =
                        tok / (est_v_ms[std::min(1 + nsp, 8)] + est_o_ms + 0.03);
                    const double prate = 1.0 / (est_v_ms[1] + est_o_ms + 0.03);
                    if (rate > prate * adaptive_margin) {
                        suffix_only = true;
                        drafts.assign(sprop, sprop + nsp);
                        nd = nsp;
                        suf_prop += uint64_t(nsp);
                    }
                }
            }
            if (adaptive && k_choice == 0 && !suffix_only) {
                ++spec_rounds;
                ++spec_forwards;
                ++spec_plain_fallbacks;
                ++spec_k_counts[0];
                const auto p0t = std::chrono::steady_clock::now();
                gpu.forward_token(id_last, dummy_logits, false);
                const uint32_t next_tok = uint32_t(gpu.last_argmax());
                gpu.get_hidden(verify_h);
                const double pl_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - p0t).count();
                spec_plain_s += pl_s;
                est_v_ms[1] = std::min(est_v_ms[1], pl_s * 1e3);
                if (verify_h.size() < size_t(3072)) {
                    std::cerr << "mtp: bad plain-fallback hidden output\n";
                    return 1;
                }
                if (obs_toks.empty()) obs_start = pos0;
                obs_toks.push_back(id_last);
                obs_hids.insert(obs_hids.end(), verify_h.begin(),
                                verify_h.begin() + 3072);
                if (obs_toks.size() >= 8) flush_obs();
                pos0 += 1;
                id_last = next_tok;
                continue;
            }
            if (!obs_toks.empty()) flush_obs();
            last_spec_iter = adapt_iter;
            int nd_mtp = 0;
            if (!suffix_only) {
                ++spec_k_counts[k_choice];
                const auto d0 = std::chrono::steady_clock::now();
                const bool use_conf = (draft_p_min > 0.0 || draft_margin_min > 0.0);
                if (use_conf) {
                    mtp::M5MtpDraftOptions dop;
                    dop.n_max = k_choice;
                    dop.p_min = float(draft_p_min);
                    dop.margin_min = float(draft_margin_min);
                    nd = mtp.draft_ex(dop, id_last, pos0, drafts, nullptr, nullptr);
                } else {
                    nd = mtp.draft(id_last, pos0, k_choice, drafts, nullptr);
                }
                const double d_s =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count();
                spec_draft_s += d_s;
                if (nd > 0) est_d_ms = std::min(est_d_ms, d_s * 1e3 / double(nd));
                if (nd <= 0 && mtp_discard_verify) {
                    // Diagnostic policy: instead of a plain fallback forward,
                    // re-draft one unconditional token and verify M=2 (exact
                    // greedy tokens unchanged; cost/benefit measured separately).
                    const auto rv0 = std::chrono::steady_clock::now();
                    const int nd_one = mtp.draft(id_last, pos0, 1, drafts, nullptr);
                    const double rds =
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - rv0)
                            .count();
                    spec_draft_s += rds;
                    if (nd_one == 1 && int(drafts.size()) == 1) nd = 1;
                }
                if (nd <= 0) {
                    // Confidence gate discarded all drafts: do one plain target
                    // step for the pending token and keep MTP state aligned.
                    ++spec_conf_discarded;
                    ++spec_plain_fallbacks;
                    ++spec_k_counts[0];
                    ++spec_rounds;
                    ++spec_forwards;
                    const auto p0t = std::chrono::steady_clock::now();
                    gpu.forward_token(id_last, dummy_logits, false);
                    const uint32_t next_tok = uint32_t(gpu.last_argmax());
                    gpu.get_hidden(verify_h);
                    const double pl_s = std::chrono::duration<double>(
                                            std::chrono::steady_clock::now() - p0t).count();
                    spec_plain_s += pl_s;
                    est_v_ms[1] = std::min(est_v_ms[1], pl_s * 1e3);
                    if (verify_h.size() < size_t(3072)) {
                        std::cerr << "mtp: bad plain-fallback hidden output\n";
                        return 1;
                    }
                    if (obs_toks.empty()) obs_start = pos0;
                    obs_toks.push_back(id_last);
                    obs_hids.insert(obs_hids.end(), verify_h.begin(),
                                    verify_h.begin() + 3072);
                    if (obs_toks.size() >= 8) flush_obs();
                    pos0 += 1;
                    id_last = next_tok;
                    continue;
                }
                if (int(drafts.size()) != nd) {
                    std::cerr << "mtp: drafter returned bad draft count\n";
                    return 1;
                }
                nd_mtp = nd;
                // Domain-gated suffix/n-gram chaining: when the exact n-gram
                // continuation agrees with every MTP draft and extends beyond
                // them, append the extension (verified by the same target batch).
                if (suffix_on && emitted < gen) {
                    const int sxcap = std::min({mtp_suffix_max, 7, ctx_cap - 1 - pos0});
                    nsp = sxcap > 0 ? sxd.propose(sxcap, sprop) : 0;
                    if (nsp > nd) {
                        bool agree = true;
                        for (int i = 0; i < nd; ++i)
                            if (sprop[i] != drafts[size_t(i)]) { agree = false; break; }
                        if (agree) {
                            const int ne = std::min(nsp - nd, 7 - nd);
                            for (int i = 0; i < ne; ++i) drafts.push_back(sprop[nd + i]);
                            suf_prop += uint64_t(ne);
                        }
                    }
                }
            } else {
                ++spec_k_counts[std::min(nsp, 7)];
            }
            const int nd_total = int(drafts.size());
            batch.clear();
            batch.reserve(size_t(nd_total) + 1);
            batch.push_back(id_last);
            for (uint32_t d : drafts) batch.push_back(d);
            const auto v0 = std::chrono::steady_clock::now();
            gpu.forward_batch(batch, nullptr, true);
            const auto& am = gpu.batch_argmax();
            gpu.get_hidden(verify_h);
            const double v_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - v0).count();
            spec_verify_s += v_s;
            if (nd_total + 1 <= 8)
                est_v_ms[nd_total + 1] = std::min(est_v_ms[nd_total + 1], v_s * 1e3);
            if (int(am.size()) != nd_total + 1 ||
                verify_h.size() < size_t(nd_total + 1) * 3072) {
                std::cerr << "mtp: bad verify outputs from target\n";
                return 1;
            }
            ++spec_forwards;
            ++spec_rounds;
            int tested = 0, acc = 0;
            for (int r = 0; r < nd_total && emitted < gen; ++r) {
                ++tested;
                if (uint32_t(am[size_t(r)]) != drafts[size_t(r)]) break;
                ++acc;
                generated.push_back(drafts[size_t(r)]);
                if (suffix_on) sxd.append(drafts[size_t(r)]);
                ++emitted;
                if (!ignore_eos && drafts[size_t(r)] == 2 && emitted < gen) {
                    stop = true;
                    break;
                }
            }
            spec_drafts += uint64_t(tested);
            spec_accepted += uint64_t(acc);
            {
                const int mt_tested = std::min(tested, nd_mtp);
                const int mt_acc = std::min(acc, nd_mtp);
                if (adaptive && mt_tested > 0) {
                    p_acc = 0.98 * p_acc + double(mt_acc);
                    p_tested = 0.98 * p_tested + double(mt_tested);
                }
                const int sf_tested = tested - mt_tested;
                const int sf_acc = std::max(0, acc - mt_acc);
                if (sf_tested > 0) {
                    suf_rate = 0.7 * suf_rate + 0.3 * (double(sf_acc) / double(sf_tested));
                    suf_tested += sf_tested;
                    suf_accepted += sf_acc;
                }
            }
            const uint32_t bonus = uint32_t(am[size_t(acc)]);
            if (mtp_debug) {
                std::cerr << "MTP_ROUND round=" << spec_rounds << " pos0=" << pos0
                          << " id_last=" << id_last << " nd=" << nd_total << " tested=" << tested
                          << " acc=" << acc << " emitted=" << emitted
                          << " stop=" << (stop ? 1 : 0) << " bonus=" << bonus << " drafts=";
                for (int r = 0; r < nd_total; ++r)
                    std::cerr << (r ? "," : "") << drafts[size_t(r)];
                std::cerr << " verify=";
                for (int r = 0; r <= nd_total; ++r)
                    std::cerr << (r ? "," : "") << am[size_t(r)];
                std::cerr << "\n";
            }
            if (stop || emitted >= gen) break;
            const auto o0 = std::chrono::steady_clock::now();
            mtp.observe_target_batch(batch.data(), verify_h.data(), nd_total + 1, pos0);
            mtp.accept_drafts(acc);
            const double o_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - o0).count();
            spec_observe_s += o_s;
            est_o_ms = std::min(est_o_ms, o_s * 1e3);
            gpu.commit_speculative(1 + acc);
            pos0 += 1 + acc;
            id_last = bonus;
        }
        }  // !mtp_plain_only
        decode_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    } else if (gen > 0 && spec_ngram > 0) {
        const auto td0 = std::chrono::steady_clock::now();
        NgramDrafter drafter;
        drafter.window = spec_window;
        drafter.min_n = spec_min_n;
        std::vector<uint32_t> history = prompt;
        auto argmax_of = [](const std::vector<float>& lg) -> uint32_t {
            return uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
        };
        uint32_t next_tok = argmax_of(logits);
        int emitted = 0;
        bool stop = false;
        while (emitted < gen && !stop) {
            std::vector<uint32_t> drafts = drafter.propose(history, next_tok, spec_ngram);
            if (int(drafts.size()) > 7) drafts.resize(7);
            std::vector<uint32_t> batch;
            batch.reserve(drafts.size() + 1);
            batch.push_back(next_tok);
            for (uint32_t d : drafts) batch.push_back(d);
            gpu.forward_batch(batch, nullptr, true);
            ++spec_forwards;
            const auto& am = gpu.batch_argmax();
            // Emit pending token (always accepted: it was target's own greedy argmax).
            generated.push_back(next_tok);
            history.push_back(next_tok);
            ++emitted;
            if (!ignore_eos && next_tok == 2 && emitted < gen) {
                gpu.commit_speculative(1);
                stop = true;
                break;
            }
            if (emitted >= gen) {
                gpu.commit_speculative(1);
                break;
            }
            int r = 0;
            while (r < int(drafts.size()) && emitted < gen) {
                ++spec_drafts;
                if (uint32_t(am[size_t(r)]) != drafts[size_t(r)]) break;
                ++spec_accepted;
                generated.push_back(drafts[size_t(r)]);
                history.push_back(drafts[size_t(r)]);
                ++r;
                ++emitted;
                if (!ignore_eos && drafts[size_t(r - 1)] == 2 && emitted < gen) {
                    stop = true;
                    break;
                }
            }
            gpu.commit_speculative(1 + r);
            if (stop || emitted >= gen) break;
            next_tok = uint32_t(am[size_t(r)]);
        }
        decode_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    } else if (gen > 0) {
        const auto td0 = std::chrono::steady_clock::now();
        std::vector<float> cur = logits;
        int best = int(std::max_element(cur.begin(), cur.end()) - cur.begin());
        const bool need_full_logits = logits_steps_f.is_open() || compare_cpu_gen;
        for (int g = 0; g < gen; ++g) {
            generated.push_back(uint32_t(best));
            if (!ignore_eos && best == 2 && g + 1 < gen) break;
            if (g + 1 < gen) {
                gpu.forward_token(uint32_t(best), cur, need_full_logits);
                if (need_full_logits) {
                    best = int(std::max_element(cur.begin(), cur.end()) - cur.begin());
                    if (logits_steps_f.is_open())
                        logits_steps_f.write(reinterpret_cast<const char*>(cur.data()),
                                             std::streamsize(cur.size() * sizeof(float)));
                } else {
                    best = gpu.last_argmax();
                }
            }
        }
        decode_s =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();
    }
    if (gen > 0) {
        if (compare_cpu && compare_cpu_gen) {
            // Independent CPU greedy rollout on the same prompt for token comparison.
            std::vector<uint32_t> cpu_gen;
            cpu.reset();
            std::vector<float> cl;
            for (size_t i = 0; i < prompt.size(); ++i) cpu.forward_token(prompt[i], cl, true);
            for (int g = 0; g < gen; ++g) {
                int best = int(std::max_element(cl.begin(), cl.end()) - cl.begin());
                cpu_gen.push_back(uint32_t(best));
                if (best == 2 && g + 1 < gen) break;
                if (g + 1 < gen) cpu.forward_token(uint32_t(best), cl, true);
            }
            std::cout << "gpu_generated:";
            for (auto t : generated) std::cout << " " << t;
            std::cout << "\ncpu_generated:";
            for (auto t : cpu_gen) std::cout << " " << t;
            std::cout << "\n";
        }
    }

    const double prefill_tps = prefill_s > 0 ? double(prompt.size()) / prefill_s : 0.0;
    const double decode_tps = decode_s > 0 ? double(generated.size()) / decode_s : 0.0;
    std::cout << "prompt_tokens=" << prompt.size() << " gen_tokens=" << generated.size()
              << " prefill_s=" << prefill_s << " decode_s=" << decode_s
              << " prefill_tok_s=" << prefill_tps << " decode_tok_s=" << decode_tps
              << " cache_prep_s=" << cache_prep_s;
    if (!generated.empty()) {
        std::cout << " generated=";
        for (size_t i = 0; i < generated.size(); ++i)
            std::cout << (i ? "," : "") << generated[i];
    }
    std::cout << "\n";
    const auto& tm = gpu.timings();
    std::cout << "timings: mixer=" << tm.mixer_s << " ffn=" << tm.ffn_s
              << " expert_gpu=" << tm.expert_gpu_s << " expert_cpu=" << tm.expert_cpu_s
              << " head=" << tm.head_s << " total=" << tm.total_s << "\n";
    if (spec_ngram > 0 && !use_mtp) {
        std::cout << "spec: mode=ngram_d" << spec_ngram << " window=" << spec_window
                  << " forwards=" << spec_forwards << " drafts=" << spec_drafts
                  << " accepted=" << spec_accepted << " accept_rate="
                  << (spec_drafts ? double(spec_accepted) / double(spec_drafts) : 0.0)
                  << " tokens_per_forward="
                  << (spec_forwards ? double(generated.size()) / double(spec_forwards) : 0.0)
                  << "\n";
    }
    if (use_mtp) {
        std::cout << "spec: mode=mtp policy=" << draft_policy << " k=" << draft_tokens
                  << " rounds=" << spec_rounds << " forwards=" << spec_forwards
                  << " drafts=" << spec_drafts << " accepted=" << spec_accepted
                  << " accept_rate="
                  << (spec_drafts ? double(spec_accepted) / double(spec_drafts) : 0.0)
                  << " tokens_per_round="
                  << (spec_rounds ? double(generated.size()) / double(spec_rounds) : 0.0)
                  << " draft_s=" << spec_draft_s << " verify_s=" << spec_verify_s
                  << " observe_s=" << spec_observe_s
                  << " plain_s=" << spec_plain_s
                  << " plain_fallbacks=" << spec_plain_fallbacks
                  << " suffix_prop=" << suf_prop << " suffix_acc=" << suf_accepted
                  << " prefill_observe_s=" << mtp_observe_s << "\n";
    }
    if (verbose) std::cout << "gpu_stats: " << gpu.stats() << "\n";
    if (!json_path.empty()) {
        std::ofstream jf(json_path);
        jf << "{\n  \"load_s\": " << load_s << ",\n  \"init_s\": " << gpu_init_s
           << ",\n  \"prompt_tokens\": " << prompt.size()
           << ",\n  \"prefill_s\": " << prefill_s << ",\n  \"cache_prep_s\": " << cache_prep_s
           << ",\n  \"prefill_module\": " << (prefill_module ? "true" : "false")
           << ",\n  \"prefill_accurate\": " << (prefill_accurate ? "true" : "false")
           << ",\n  \"prefill_init_s\": " << pf_init_s
           << ",\n  \"prefill_import_s\": " << prefill_import_s
           << ",\n  \"decode_s\": " << decode_s
           << ",\n  \"generated\": [";
        for (size_t i = 0; i < generated.size(); ++i) jf << (i ? "," : "") << generated[i];
        jf << "],\n  \"prefill_tok_s\": " << prefill_tps
           << ",\n  \"decode_tok_s\": " << decode_tps
           << ",\n  \"gen_tokens\": " << generated.size()
           << ",\n  \"drafter\": \"" << drafter_mode << "\""
           << ",\n  \"mtp_init_s\": " << mtp_init_s
           << ",\n  \"expert_cache_gb\": " << cache_gb
           << ",\n  \"draft_tokens\": " << draft_tokens
           << ",\n  \"draft_policy\": \"" << draft_policy << "\""
           << ",\n  \"adaptive_margin\": " << adaptive_margin
           << ",\n  \"adaptive_probe\": " << adaptive_probe
           << ",\n  \"draft_p_min\": " << draft_p_min
           << ",\n  \"draft_margin_min\": " << draft_margin_min
           << ",\n  \"mtp_draft_head\": \""
           << (use_mtp ? mtp::mtp_draft_head_name(mtp.info().draft_head) : "n/a") << "\""
           << ",\n  \"spec_conf_discarded\": " << spec_conf_discarded
           << ",\n  \"kv_fp16\": " << (gpu.kv_is_fp16() ? "true" : "false")
           << ",\n  \"kv_mode\": \""
           << (gpu.kv_mode() == 2 ? "k8v4rot" : (gpu.kv_mode() == 1 ? "fp16" : "fp32"))
           << "\""
           << ",\n  \"spec_ngram\": " << spec_ngram
           << ",\n  \"spec_rounds\": " << spec_rounds
           << ",\n  \"spec_forwards\": " << spec_forwards
           << ",\n  \"spec_drafts\": " << spec_drafts
           << ",\n  \"spec_accepted\": " << spec_accepted
           << ",\n  \"spec_draft_s\": " << spec_draft_s
           << ",\n  \"spec_verify_s\": " << spec_verify_s
           << ",\n  \"spec_observe_s\": " << spec_observe_s
           << ",\n  \"spec_plain_s\": " << spec_plain_s
           << ",\n  \"spec_plain_fallbacks\": " << spec_plain_fallbacks
           << ",\n  \"spec_suffix_prop\": " << suf_prop
           << ",\n  \"spec_suffix_acc\": " << suf_accepted
           << ",\n  \"spec_k_counts\": [";
        for (int i = 0; i < 8; ++i) jf << (i ? "," : "") << spec_k_counts[i];
        jf << "]"
           << ",\n  \"prefill_observe_s\": " << mtp_observe_s
           << ",\n  \"vram_free_mib_after_init\": " << vram_free_mib_after_init
           << ",\n  \"vram_total_mib\": " << vram_total_mib
           << ",\n  \"vram_used_mib_after_init\": "
           << (vram_total_mib - vram_free_mib_after_init)
           << "\n}\n";
    }
    return selftest_rc ? 1 : 0;
}
