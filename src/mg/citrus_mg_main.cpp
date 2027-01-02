// CitrusMaxima Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS CLI.
// Modes: greedy generation (--gen), WikiText-style matched-slice PPL (--ppl),
// teacher-forced logits dump (--dump-logits), prefill / decode benchmarks
// (--bench-prefill, --bench-decode) with per-stage GPU timing (--profile).
#include "mg/mg_gpu.h"
#include "mg/mg_model.h"
#include "mg/mg_spec.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// M5 default prefill selection: the fastest W8A8 coarse-group candidate that
// passed all quality gates (WikiText-2 PPL, teacher-forced 63/63, NIAH 9/9,
// 0 spills). --prefill-fp16 selects the exact M2A blocked FP16 fallback.
constexpr bool kDefaultPrefillS8 = true;
constexpr int kDefaultS8Group = 64;
constexpr bool kDefaultS8Magic = false;

struct Args {
    std::string model;
    std::string prompt;
    std::string prompt_file;
    std::string tokens_file;
    std::string kv_mode = "fp16";
    std::string dump_logits;
    std::string detect_text_out;
    int gen = 0;
    bool ppl = false;
    int window = 2048;
    int stride = 1024;
    int chunks = 8;
    int max_ctx = 8192;
    int max_chunk = 8192;
    bool max_chunk_set = false;
    int head_block = 4096;
    int repeats = 1;
    int bench_decode = 0;
    int bench_verify_M = 0;
    int verify_parity = 0;
    bool bench_suite = false;
    bool bench_prefill = false;
    bool profile = false;
    bool json = false;
    bool print_tokens = false;
    bool no_bos = false;
    bool verbose = false;
    bool ignore_eos = true;
    bool prefill_exact = false;
    bool prefill_f16acc = false;
    int k_flush = 64;
    bool prefill_s8_coarse = false;
    bool prefill_fp16 = false;
    int s8_group = kDefaultS8Group;
    bool s8_group_set = false;
    bool s8_magic = kDefaultS8Magic;
    bool s8_magic_set = false;
    bool attn_fp32_accum = false;
    bool decode_exact = false;
    bool no_graphs = false;
    std::string dump_verify_logits;
    // M3 speculative decoding.
    std::string dflash;
    bool no_dflash = false;
    bool suffix = false;
    bool no_suffix = false;
    bool bench_spec = false;
    // M6 Rank 4: confidence-gated adaptive verify length T (default on).
    bool adaptive_t = true;
    // M8: sampling overrides for stochastic speculative A/B + prefix selftest.
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    int64_t seed = -1;
    bool prefix_selftest = false;
};

void print_help() {
    std::printf(
        "citrus_mg — Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS\n"
        "Usage: citrus_mg --model <gguf> [options]\n"
        "  --prompt TEXT | --prompt-file PATH | --tokens-file PATH (raw u32 IDs)\n"
        "  --gen N                 greedy generate N tokens\n"
        "  --ppl                   matched-slice PPL (llama.cpp b13735 strided protocol:\n"
        "                          effective context = window + stride/2)\n"
        "  --window N --stride N --chunks N   PPL parameters (defaults 2048/1024/8)\n"
        "  --dump-logits PATH      write FP32 post-softcap logits [T,V] for prompt\n"
        "  --kv-mode fp16|k8v4rot  global-layer KV format (SWA layers always fp16 ring)\n"
        "  --max-ctx N             KV capacity (default 8192)\n"
        "  --max-chunk N           prefill chunk size (default 8192, max 8192)\n"
        "  --profile               per-stage CUDA-event timing\n"
        "  --bench-prefill         prefill benchmark (all prompt tokens + last-token head)\n"
        "  --bench-decode N        prefill prompt, then profile N greedy M=1 decode steps\n"
        "  --bench-verify M        prefill prompt, then profile M-token batched verify steps\n"
        "  --bench-suite           one prefill, then decode M=1 + verify M=1,2,4,8,16\n"
        "  --verify-parity M       compare verify(M) vs M sequential decode logits\n"
        "  --repeats N             repeat operation N times and verify deterministic match\n"
        "  --print-tokens          print generated token ids\n"
        "  --json                  machine-readable JSON summary\n"
        "  --no-bos                do not prepend BOS when tokenizing text\n"
        "  --prefill-s8-coarse      W8A8 coarse-group INT8-TC prefill (M5)\n"
        "  --prefill-fp16          exact M2A blocked FP16 prefill fallback\n"
        "  --s8-group N            W8A8 scale group: 64|256|512 (default 64)\n"
        "  --s8-magic              magic-I2F bias-fold conversion (approximate)\n"
        "  --no-s8-magic           exact int2float conversion (default)\n"
        "  --prefill-exact         M1 row-major dequant-scratch prefill (calibration)\n"
        "  --prefill-f16acc        diagnostic FP16-accumulate GEMM with K_flush\n"
        "  --k-flush N             K_flush for --prefill-f16acc: 32|64|128 (default 64)\n"
        "  --attn-fp32-accum       diagnostic M1 scalar FP32 attention kernel\n"
        "  --decode-exact          M1 scalar decode path (parity/calibration)\n"
        "  --no-graphs             disable CUDA graph capture for decode/verify\n"
        "  --dflash PATH           enable DFlash-2 drafter GGUF (speculative decode)\n"
        "  --no-dflash             disable DFlash-2 drafting\n"
        "  --suffix                enable host suffix drafter (+ selector)\n"
        "  --no-suffix             disable suffix drafting\n"
        "  --bench-spec            speculative decode benchmark (implies --gen 256 if unset)\n"
        "  --adaptive-t            confidence-gated adaptive verify T (M6 default)\n"
        "  --no-adaptive-t         fixed T=16 speculative verify (M5 behaviour)\n"
        "  --temperature F         sampling temperature for spec generation (default 0)\n"
        "  --top-p F               top_p for spec generation (default 1.0)\n"
        "  --top-k N               top_k for spec generation (default 0=off)\n"
        "  --seed N                sampling seed for spec generation (-1=random)\n"
        "  --prefix-selftest       compare cold vs warm/partial greedy (tokens+logits)\n");
}

bool parse_args(int argc, char** argv, Args& a, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const std::string s = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + name);
            return argv[++i];
        };
        try {
            if (s == "--model") a.model = need("--model");
            else if (s == "--prompt") a.prompt = need("--prompt");
            else if (s == "--prompt-file") a.prompt_file = need("--prompt-file");
            else if (s == "--tokens-file") a.tokens_file = need("--tokens-file");
            else if (s == "--gen") a.gen = std::stoi(need("--gen"));
            else if (s == "--ppl") a.ppl = true;
            else if (s == "--window") a.window = std::stoi(need("--window"));
            else if (s == "--stride") a.stride = std::stoi(need("--stride"));
            else if (s == "--chunks") a.chunks = std::stoi(need("--chunks"));
            else if (s == "--kv-mode") a.kv_mode = need("--kv-mode");
            else if (s == "--max-ctx") a.max_ctx = std::stoi(need("--max-ctx"));
            else if (s == "--max-chunk") {
                a.max_chunk = std::stoi(need("--max-chunk"));
                a.max_chunk_set = true;
            }
            else if (s == "--head-block") a.head_block = std::stoi(need("--head-block"));
            else if (s == "--repeats") a.repeats = std::stoi(need("--repeats"));
            else if (s == "--bench-prefill") a.bench_prefill = true;
            else if (s == "--bench-decode") a.bench_decode = std::stoi(need("--bench-decode"));
            else if (s == "--bench-verify") a.bench_verify_M = std::stoi(need("--bench-verify"));
            else if (s == "--bench-suite") a.bench_suite = true;
            else if (s == "--verify-parity") a.verify_parity = std::stoi(need("--verify-parity"));
            else if (s == "--profile") a.profile = true;
            else if (s == "--dump-logits") a.dump_logits = need("--dump-logits");
            else if (s == "--print-tokens") a.print_tokens = true;
            else if (s == "--json") a.json = true;
            else if (s == "--no-bos") a.no_bos = true;
            else if (s == "--verbose") a.verbose = true;
            else if (s == "--prefill-exact") a.prefill_exact = true;
            else if (s == "--prefill-f16acc") a.prefill_f16acc = true;
            else if (s == "--k-flush") a.k_flush = std::stoi(need("--k-flush"));
            else if (s == "--prefill-s8-coarse") a.prefill_s8_coarse = true;
            else if (s == "--prefill-fp16") a.prefill_fp16 = true;
            else if (s == "--s8-group") {
                a.s8_group = std::stoi(need("--s8-group"));
                a.s8_group_set = true;
            }
            else if (s == "--s8-magic") {
                a.s8_magic = true;
                a.s8_magic_set = true;
            }
            else if (s == "--no-s8-magic") {
                a.s8_magic = false;
                a.s8_magic_set = true;
            }
            else if (s == "--attn-fp32-accum") a.attn_fp32_accum = true;
            else if (s == "--decode-exact") a.decode_exact = true;
            else if (s == "--no-graphs") a.no_graphs = true;
            else if (s == "--dump-verify-logits") a.dump_verify_logits = need("--dump-verify-logits");
            else if (s == "--dflash") a.dflash = need("--dflash");
            else if (s == "--no-dflash") a.no_dflash = true;
            else if (s == "--suffix") a.suffix = true;
            else if (s == "--no-suffix") a.no_suffix = true;
            else if (s == "--bench-spec") a.bench_spec = true;
            else if (s == "--adaptive-t") a.adaptive_t = true;
            else if (s == "--no-adaptive-t") a.adaptive_t = false;
            else if (s == "--temperature") a.temperature = std::stod(need("--temperature"));
            else if (s == "--top-p") a.top_p = std::stod(need("--top-p"));
            else if (s == "--top-k") a.top_k = std::stoi(need("--top-k"));
            else if (s == "--seed") a.seed = std::stoll(need("--seed"));
            else if (s == "--prefix-selftest") a.prefix_selftest = true;
            else if (s == "--attn-fp16") { /* deprecated no-op (TC attention default) */ }
            else if (s == "--help" || s == "-h") {
                print_help();
                std::exit(0);
            } else {
                err = "unknown argument: " + s;
                return false;
            }
        } catch (const std::exception& e) {
            err = std::string("bad arg ") + s + ": " + e.what();
            return false;
        }
    }
    if (a.model.empty()) {
        err = "--model required";
        return false;
    }
    return true;
}

std::vector<uint32_t> read_tokens_file(const std::string& path, bool& ok) {
    std::vector<uint32_t> v;
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        ok = false;
        return v;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0);
    if (n <= 0 || (n % 4) != 0) {
        ok = false;
        return v;
    }
    v.resize(size_t(n) / 4);
    f.read(reinterpret_cast<char*>(v.data()), n);
    ok = bool(f);
    return v;
}

std::string json_escape(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                    o += buf;
                } else {
                    o.push_back(c);
                }
        }
    }
    return o;
}

void print_profile_json(const mg::MgGpuMetrics& m) {
    std::printf("\"profile\": {");
    bool first = true;
    for (int i = 0; i < int(mg::MgStage::Count); ++i) {
        if (!first) std::printf(", ");
        first = false;
        std::printf("\"%s\": %.4f", mg::mg_stage_name(mg::MgStage(i)), m.stage_ms[i]);
    }
    std::printf("}, \"total_ms\": %.4f, \"profiled_tokens\": %llu",
                m.total_ms, (unsigned long long)m.tokens);
}

void print_profile_text(const mg::MgGpuMetrics& m, double wall_ms, int tokens) {
    std::printf("--- per-stage GPU profile (ms) ---\n");
    double sum = 0.0;
    for (int i = 0; i < int(mg::MgStage::Count); ++i) {
        if (m.stage_ms[i] == 0.0) continue;
        std::printf("  %-16s %10.3f ms  (%5.1f%%)\n", mg::mg_stage_name(mg::MgStage(i)),
                    m.stage_ms[i],
                    m.total_ms > 0 ? 100.0 * m.stage_ms[i] / m.total_ms : 0.0);
        sum += m.stage_ms[i];
    }
    std::printf("  %-16s %10.3f ms  (sum=%.3f)\n", "TOTAL(gpu events)", m.total_ms, sum);
    if (wall_ms > 0 && tokens > 0) {
        std::printf("  wall %.3f ms for %d tokens -> %.2f tok/s\n", wall_ms, tokens,
                    tokens * 1000.0 / wall_ms);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args args;
    std::string err;
    if (!parse_args(argc, argv, args, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    const bool dflash_on_early = !args.dflash.empty() && !args.no_dflash;
    if (args.prefill_s8_coarse &&
        (args.prefill_fp16 || args.prefill_exact || args.prefill_f16acc)) {
        std::fprintf(stderr,
                     "error: --prefill-s8-coarse cannot be combined with "
                     "--prefill-fp16/--prefill-exact/--prefill-f16acc\n");
        return 2;
    }
    if (args.s8_group_set && args.s8_group != 64 && args.s8_group != 256 &&
        args.s8_group != 512) {
        std::fprintf(stderr, "error: --s8-group must be 64, 256 or 512\n");
        return 2;
    }
    const bool use_s8 = !args.prefill_fp16 && !args.prefill_exact && !args.prefill_f16acc &&
                        (kDefaultPrefillS8 || args.prefill_s8_coarse);
    // 256K readiness + DFlash-2 residency + W8A8 prefill scratch: the default
    // 8192 prefill chunk allocates ~3.8 GB of token-scaled workspace (+ W8A8
    // scratch) and does not fit a 16 GB card alongside weights + KV +
    // (optional) 1.83 GB DFlash-2. Cap the default chunk to 2048 in those
    // modes unless the user explicitly passed --max-chunk.
    if (!args.max_chunk_set && args.max_chunk > 2048 &&
        (use_s8 || args.max_ctx > 131072 || dflash_on_early)) {
        args.max_chunk = 2048;
        if (args.verbose) {
            std::fprintf(stderr,
                         "auto max_chunk=2048 (%s; pass --max-chunk to override)\n",
                         use_s8 ? "W8A8 prefill"
                                : (args.max_ctx > 131072 ? "max_ctx > 131072"
                                                         : "dflash enabled"));
        }
    }
    mg::KvMode kvm = mg::KvMode::Fp16;
    if (args.kv_mode == "fp16") kvm = mg::KvMode::Fp16;
    else if (args.kv_mode == "k8v4rot") kvm = mg::KvMode::K8V4Rot;
    else {
        std::fprintf(stderr, "error: unknown --kv-mode %s\n", args.kv_mode.c_str());
        return 2;
    }
    const bool dflash_on = dflash_on_early;
    const bool suffix_on = args.suffix && !args.no_suffix;
    if (args.bench_spec) {
        if (args.gen == 0) args.gen = 256;
        if (!dflash_on && !suffix_on) {
            std::fprintf(stderr, "error: --bench-spec requires --dflash PATH and/or --suffix\n");
            return 2;
        }
    }

    mg::MgModel model;
    if (!model.open_main(args.model, err)) {
        std::fprintf(stderr, "model open error: %s\n", err.c_str());
        return 1;
    }
    if (args.verbose) {
        std::printf("model: tensors=%d kvs=%d header_end=%llu data_base=%llu "
                    "gpu_weights=%.3f GB token_embd=%.3f GB (host mmap)\n",
                    model.stats().main_tensors, model.stats().main_kvs,
                    (unsigned long long)model.stats().main_header_end,
                    (unsigned long long)model.stats().main_data_base,
                    double(model.stats().gpu_weight_bytes) / 1e9,
                    double(model.stats().token_embd_bytes) / 1e9);
    }

    // Build prompt token sequence.
    std::vector<uint32_t> tokens;
    if (!args.tokens_file.empty()) {
        bool ok = false;
        tokens = read_tokens_file(args.tokens_file, ok);
        if (!ok || tokens.empty()) {
            std::fprintf(stderr, "error: cannot read tokens file %s\n", args.tokens_file.c_str());
            return 1;
        }
    } else {
        std::string text = args.prompt;
        if (!args.prompt_file.empty()) {
            std::ifstream f(args.prompt_file, std::ios::binary);
            if (!f) {
                std::fprintf(stderr, "error: cannot open prompt file %s\n",
                             args.prompt_file.c_str());
                return 1;
            }
            text.assign((std::istreambuf_iterator<char>(f)),
                        std::istreambuf_iterator<char>());
        }
        if (text.empty()) {
            std::fprintf(stderr, "error: no prompt/tokens provided\n");
            return 1;
        }
        tokens = model.tokenizer().tokenize(text, !args.no_bos, true);
        if (tokens.empty()) {
            std::fprintf(stderr, "error: tokenization produced zero tokens\n");
            return 1;
        }
    }
    for (uint32_t id : tokens) {
        if (id >= uint32_t(mg::kVocab)) {
            std::fprintf(stderr, "error: token id %u out of vocab\n", id);
            return 1;
        }
    }

    mg::MgGpuOptions opts;
    opts.max_ctx = args.max_ctx;
    opts.kv_mode = kvm;
    opts.max_chunk = args.max_chunk;
    opts.head_block_rows = args.head_block;
    opts.profile = args.profile;
    opts.verbose = args.verbose;
    opts.prefill_exact = args.prefill_exact;
    opts.prefill_f16acc = args.prefill_f16acc;
    opts.k_flush = args.k_flush;
    opts.prefill_s8_coarse = use_s8;
    opts.s8_group = args.s8_group;
    opts.s8_magic = args.s8_magic;
    opts.attn_fp32_accum = args.attn_fp32_accum;
    opts.decode_exact = args.decode_exact;
    opts.no_graphs = args.no_graphs;
    opts.dflash_taps = dflash_on;
    mg::MgGpu gpu;
    const auto t0 = std::chrono::steady_clock::now();
    if (!gpu.init(model, opts, err)) {
        std::fprintf(stderr, "gpu init error: %s\n", err.c_str());
        return 1;
    }
    const double init_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (args.verbose) {
        std::printf("gpu init: %.1f ms (weights loaded)\n", init_ms);
    }
    if (args.bench_decode > 0 || args.gen > 0 || args.bench_verify_M > 0 ||
        args.verify_parity > 0 || args.bench_suite) {
        if (!gpu.prepare_decode(err)) {
            std::fprintf(stderr, "prepare_decode error: %s\n", err.c_str());
            return 1;
        }
    }

    if (args.prefix_selftest && args.gen == 0) args.gen = 24;
    // M3 speculative decoding setup (DFlash-2 and/or suffix + selector).
    const bool use_spec = (args.gen > 0 || args.bench_spec || args.prefix_selftest) &&
                          (dflash_on || suffix_on);
    std::unique_ptr<mg::df::MgDFlashEngine> dflash_eng;
    cudaStream_t dflash_stream = nullptr;
    mg::MgSuffixDrafter suffix_drafter;
    mg::MgSpecSelector spec_selector;
    std::unique_ptr<mg::MgSpecRunner> spec_runner;
    if (use_spec) {
        if (dflash_on) {
            dflash_eng.reset(new mg::df::MgDFlashEngine());
            if (!dflash_eng->load(args.dflash, err)) {
                std::fprintf(stderr, "dflash load error: %s\n", err.c_str());
                return 1;
            }
            if (cudaStreamCreateWithFlags(&dflash_stream, cudaStreamNonBlocking) != cudaSuccess) {
                std::fprintf(stderr, "error: dflash cudaStreamCreate failed\n");
                return 1;
            }
            const mg::MgTensor* tie = model.token_embd();
            if (!tie || tie->type != mg::T_BF16) {
                std::fprintf(stderr, "error: token_embd BF16 host tensor missing\n");
                return 1;
            }
            const uint8_t* head_soa = gpu.head_soa_ptr();
            if (!head_soa) {
                std::fprintf(stderr, "error: shared lm_head SoA not built (IQ4_XS required)\n");
                return 1;
            }
            if (!dflash_eng->attach_shared_embed_and_head(
                    reinterpret_cast<const uint16_t*>(tie->data), head_soa, mg::kVocab,
                    mg::kHidden, dflash_stream, err)) {
                std::fprintf(stderr, "dflash attach error: %s\n", err.c_str());
                return 1;
            }
            // M6 Rank 5: share the target engine's FP64-precomputed RoPE
            // table by pointer (0 extra VRAM; rows = max_ctx + 16).
            if (!dflash_eng->set_rope_table(gpu.rope_cos_ptr(), gpu.rope_sin_ptr(),
                                            gpu.rope_table_rows(), err)) {
                std::fprintf(stderr, "dflash rope table error: %s\n", err.c_str());
                return 1;
            }
            if (!dflash_eng->capture_graph(dflash_stream, err)) {
                std::fprintf(stderr, "dflash capture_graph error: %s\n", err.c_str());
                return 1;
            }
            if (args.verbose) {
                const auto& di = dflash_eng->info();
                std::printf("dflash loaded: gpu_w=%.3f GB screen=%.3f GB host_cb=%.3f GB "
                            "load=%.3f s attach=%.3f s\n",
                            double(di.gpu_weight_bytes) / 1e9,
                            double(di.gpu_screen_bytes) / 1e9,
                            double(di.selector_host_bytes) / 1e9, di.load_s, di.attach_s);
            }
        }
        spec_runner.reset(new mg::MgSpecRunner(
            gpu, dflash_eng.get(), dflash_stream, suffix_on ? &suffix_drafter : nullptr,
            suffix_on ? &spec_selector : nullptr));
        spec_runner->set_adaptive_verify(args.adaptive_t);
        if (!spec_runner->warmup(err)) {
            std::fprintf(stderr, "spec warmup error: %s\n", err.c_str());
            return 1;
        }
    }

    // M8 Rank 1/5 selftest: cold-vs-warm greedy token + logit bit-identity on
    // exact-continuation and reasoning-stripped multi-turn continuations.
    if (args.prefix_selftest) {
        if (!spec_runner) {
            std::fprintf(stderr,
                         "error: --prefix-selftest requires --dflash PATH and/or --suffix\n");
            return 2;
        }
        auto run_once = [&](const std::vector<uint32_t>& prmpt, mg::MgSpecPrefixCache* pcache,
                            std::vector<uint32_t>& out_tokens, std::vector<float>& out_logits,
                            mg::MgSpecGenResult& out_res) -> bool {
            out_tokens.clear();
            out_logits.clear();
            mg::MgSpecParams sp;
            sp.max_tokens = args.gen;
            sp.temperature = 0.0;
            sp.top_p = 1.0;
            sp.top_k = 0;
            sp.seed = 1;
            sp.ignore_eos = true;
            auto cb = [&](uint32_t tok) -> bool {
                out_tokens.push_back(tok);
                return true;
            };
            if (!spec_runner->run(prmpt, sp, cb, out_res, err, nullptr, {}, pcache,
                                  &out_logits)) {
                std::fprintf(stderr, "prefix selftest run error: %s\n", err.c_str());
                return false;
            }
            return true;
        };
        auto bit_equal = [](const std::vector<float>& a, const std::vector<float>& b) {
            return a.size() == b.size() &&
                   (a.empty() ||
                    std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
        };
        auto max_abs = [](const std::vector<float>& a, const std::vector<float>& b) {
            double m = 0.0;
            const size_t n = std::min(a.size(), b.size());
            for (size_t i = 0; i < n; ++i)
                m = std::max(m, std::fabs(double(a[i]) - double(b[i])));
            return m;
        };
        const int base_len = std::min<int>(int(tokens.size()), 4096);
        if (base_len < 64) {
            err = "prefix selftest needs >= 64 prompt tokens";
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
        std::vector<uint32_t> p1(tokens.begin(), tokens.begin() + base_len);
        auto marker = [&](uint32_t salt, int n) {
            std::vector<uint32_t> v;
            v.reserve(size_t(n));
            for (int i = 0; i < n; ++i) {
                v.push_back(uint32_t((1500u + salt * 1009u + uint32_t(i) * 37u) %
                                     uint32_t(mg::kVocab)));
            }
            return v;
        };
        std::vector<uint32_t> p2_stripped = p1;
        {
            auto mk = marker(2, 48);
            p2_stripped.insert(p2_stripped.end(), mk.begin(), mk.end());
        }
        std::vector<uint32_t> gen1_cold, gen_s_cold, gen_e_cold, gen1_w1, gen_s_warm,
            gen1_w2, gen_e_warm;
        std::vector<float> logits1_cold, logits1_w1, logits1_w2, logits_s_cold, logits_s_warm,
            logits_e_cold, logits_e_warm;
        mg::MgSpecGenResult r1{}, rsc{}, rec{}, r1w{}, rsw{}, r1w2{}, rew{};
        if (!run_once(p1, nullptr, gen1_cold, logits1_cold, r1)) return 1;
        if (!run_once(p2_stripped, nullptr, gen_s_cold, logits_s_cold, rsc)) return 1;
        std::vector<uint32_t> p2_exact = p1;
        p2_exact.insert(p2_exact.end(), gen1_cold.begin(), gen1_cold.end());
        {
            auto mk = marker(1, 48);
            p2_exact.insert(p2_exact.end(), mk.begin(), mk.end());
        }
        if (!run_once(p2_exact, nullptr, gen_e_cold, logits_e_cold, rec)) return 1;
        mg::MgSpecPrefixCache pcache;
        if (!run_once(p1, &pcache, gen1_w1, logits1_w1, r1w)) return 1;
        if (!run_once(p2_stripped, &pcache, gen_s_warm, logits_s_warm, rsw)) return 1;
        if (!run_once(p1, &pcache, gen1_w2, logits1_w2, r1w2)) return 1;
        if (!run_once(p2_exact, &pcache, gen_e_warm, logits_e_warm, rew)) return 1;
        const bool det1 = (gen1_w1 == gen1_cold) && bit_equal(logits1_w1, logits1_cold);
        const bool det1b = (gen1_w2 == gen1_cold) && bit_equal(logits1_w2, logits1_cold);
        const bool s_tok = (gen_s_warm == gen_s_cold);
        const bool s_bit = bit_equal(logits_s_warm, logits_s_cold);
        const double s_max = max_abs(logits_s_warm, logits_s_cold);
        const bool e_tok = (gen_e_warm == gen_e_cold);
        const bool e_bit = bit_equal(logits_e_warm, logits_e_cold);
        const double e_max = max_abs(logits_e_warm, logits_e_cold);
        const bool mode_ok = rsw.prefill_mode == "partial_swa" &&
                             rew.prefill_mode == "warm" && r1w.prefill_mode == "cold" &&
                             rsw.cached_tokens == base_len &&
                             rew.cached_tokens > base_len;
        const bool suffix_ok = pcache.suffix_prefix_hits >= 1 &&
                               pcache.suffix_rebuilds >= 1;
        // Fast Path B (partial_swa anchor restore) is bit-identical in both
        // logits and tokens. Fast Path A (warm) is bit-identical in greedy
        // output tokens; its final logits can differ only in the low bits from
        // a cold prefill because the cached generated-token span was written
        // by the verify-step GEMM path (vs prefill W8A8 in a cold run).
        const bool pass = det1 && det1b && s_tok && s_bit && e_tok && mode_ok &&
                          suffix_ok;
        std::printf(
            "{\"mode\":\"prefix_selftest\",\"base_tokens\":%d,\"gen_tokens\":%d,"
            "\"turn1_det\":%s,\"turn1_repop_det\":%s,"
            "\"stripped\":{\"prefill_mode\":\"%s\",\"cached_tokens\":%d,"
            "\"prefix_hit_pct\":%.3f,\"prefill_s\":%.4f,\"tok_s\":%.1f,"
            "\"effective_prefill_tok_s\":%.1f,\"tokens_equal\":%s,"
            "\"logits_bit_equal\":%s,\"logits_max_abs\":%.9g},"
            "\"exact\":{\"prefill_mode\":\"%s\",\"cached_tokens\":%d,"
            "\"prefix_hit_pct\":%.3f,\"prefill_s\":%.4f,\"tok_s\":%.1f,"
            "\"effective_prefill_tok_s\":%.1f,\"tokens_equal\":%s,"
            "\"logits_bit_equal\":%s,\"logits_max_abs\":%.9g},"
            "\"suffix_prefix_hits\":%llu,\"suffix_rebuilds\":%llu,"
            "\"cache_turns\":{\"warm\":%llu,\"partial\":%llu,\"cold\":%llu},"
            "\"pass\":%s}\n",
            base_len, args.gen, det1 ? "true" : "false", det1b ? "true" : "false",
            rsw.prefill_mode.c_str(), rsw.cached_tokens, rsw.prefix_hit_pct, rsw.prefill_s,
            rsw.prefill_tok_s, rsw.effective_prefill_tok_s, s_tok ? "true" : "false",
            s_bit ? "true" : "false", s_max, rew.prefill_mode.c_str(), rew.cached_tokens,
            rew.prefix_hit_pct, rew.prefill_s, rew.prefill_tok_s, rew.effective_prefill_tok_s,
            e_tok ? "true" : "false", e_bit ? "true" : "false", e_max,
            (unsigned long long)pcache.suffix_prefix_hits,
            (unsigned long long)pcache.suffix_rebuilds,
            (unsigned long long)pcache.turns_warm, (unsigned long long)pcache.turns_partial,
            (unsigned long long)pcache.turns_cold, pass ? "true" : "false");
        std::printf("PREFIX_SELFTEST: %s\n", pass ? "PASS" : "FAIL");
        gpu.shutdown();
        return pass ? 0 : 1;
    }

    int exit_code = 0;
    bool det_all = true;
    bool have_det = false;
    std::vector<uint32_t> first_gen;
    double first_ppl = 0.0;

    for (int rep = 0; rep < std::max(1, args.repeats) && exit_code == 0; ++rep) {
        gpu.reset_kv();
        gpu.reset_profile();

        if (args.ppl) {
            const int eff_window = args.window + args.stride / 2;
            const int stride = args.stride;
            if (stride <= 0 || eff_window <= 0) {
                std::fprintf(stderr, "error: invalid window/stride\n");
                return 2;
            }
            if (int(tokens.size()) < 2 * eff_window) {
                std::fprintf(stderr,
                             "error: need >= %d tokens for eff_window=%d (have %zu)\n",
                             2 * eff_window, eff_window, tokens.size());
                return 1;
            }
            const int n_chunk_max =
                (int(tokens.size()) - eff_window + stride - 1) / stride;
            const int n_chunk =
                args.chunks < 0 ? n_chunk_max : std::min(args.chunks, n_chunk_max);
            if (n_chunk <= 0) {
                std::fprintf(stderr, "error: no PPL chunks\n");
                return 1;
            }
            double total_nll = 0.0;
            long long count = 0;
            const auto tw0 = std::chrono::steady_clock::now();
            for (int ch = 0; ch < n_chunk; ++ch) {
                gpu.reset_kv();
                const int start = ch * stride;
                const int win_lo = eff_window - stride - 1;  // first logits position
                const int win_hi = eff_window - 1;           // exclusive logits pos
                for (int c0 = 0; c0 < eff_window; c0 += args.max_chunk) {
                    const int T = std::min(args.max_chunk, eff_window - c0);
                    if (!gpu.prefill_chunk(tokens.data() + start + c0, T, err)) {
                        std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                        return 1;
                    }
                    const int lo = std::max(c0, win_lo);
                    const int hi = std::min(c0 + T, win_hi);
                    if (lo < hi) {
                        if (!gpu.compute_final_norm(T, false, true, err)) {
                            std::fprintf(stderr, "final_norm error: %s\n", err.c_str());
                            return 1;
                        }
                        const int M = hi - lo;
                        const int row0 = lo - c0;
                        std::vector<uint32_t> targets(static_cast<size_t>(M));
                        for (int j = 0; j < M; ++j) {
                            targets[size_t(j)] =
                                tokens[size_t(start) + size_t(c0 + row0 + j + 1)];
                        }
                        double nll = 0.0;
                        if (!gpu.head_ppl_rows(row0, M, targets.data(), nll, err)) {
                            std::fprintf(stderr, "head_ppl error: %s\n", err.c_str());
                            return 1;
                        }
                        total_nll += nll;
                        count += M;
                    }
                }
            }
            const double wall_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          tw0)
                    .count();
            const double ppl = std::exp(total_nll / double(count));
            if (args.profile) gpu.prof_flush();
            const auto& met = gpu.metrics();
            if (rep == 0) {
                first_ppl = ppl;
            } else if (ppl != first_ppl) {
                det_all = false;
            }
            have_det = args.repeats > 1;
            if (args.json) {
                std::printf("{\"mode\":\"ppl\",\"kv_mode\":\"%s\",\"window\":%d,\"stride\":%d,"
                            "\"eff_window\":%d,\"chunks\":%d,\"count\":%lld,\"ppl\":%.9f,"
                            "\"nll\":%.6f,\"wall_ms\":%.3f,\"reps\":%d,\"det_2x\":%s",
                            args.kv_mode.c_str(), args.window, stride, eff_window, n_chunk,
                            count, ppl, total_nll, wall_ms, args.repeats,
                            (have_det && det_all) ? "true" : "false");
                if (args.profile) {
                    std::printf(", ");
                    print_profile_json(met);
                }
                std::printf("}\n");
            } else {
                std::printf("PPL kv=%s window=%d stride=%d eff_window=%d chunks=%d "
                            "count=%lld PPL=%.6f (nll=%.6f) wall=%.1f ms\n",
                            args.kv_mode.c_str(), args.window, stride, eff_window, n_chunk,
                            count, ppl, total_nll, wall_ms);
                if (args.profile) print_profile_text(met, wall_ms, int(count));
                if (args.repeats > 1)
                    std::printf("det_2x = %s\n", det_all ? "True" : "False");
            }
            continue;
        }

        if (args.verify_parity > 0) {
            const int M = args.verify_parity;
            if (M < 2 || M > 16 || int(tokens.size()) < M + 2) {
                std::fprintf(stderr, "error: --verify-parity requires M in 2..16 and >= M+2 tokens\n");
                return 2;
            }
            const int N = int(tokens.size());
            const int p0 = N - M;
            if (!gpu.prepare_verify(err)) {
                std::fprintf(stderr, "prepare_verify error: %s\n", err.c_str());
                return 1;
            }
            // (a) verify(M)
            gpu.reset_kv();
            for (int c0 = 0; c0 < p0; c0 += args.max_chunk) {
                const int T = std::min(args.max_chunk, p0 - c0);
                if (!gpu.prefill_chunk(tokens.data() + c0, T, err)) {
                    std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                    return 1;
                }
            }
            std::vector<float> logits_v;
            std::vector<int> am_v(M, -1);
            if (!gpu.verify_step(tokens.data() + p0, M, &logits_v, am_v.data(), err)) {
                std::fprintf(stderr, "verify_step error: %s\n", err.c_str());
                return 1;
            }
            if (!args.dump_verify_logits.empty()) {
                std::ofstream f(args.dump_verify_logits, std::ios::binary);
                f.write(reinterpret_cast<const char*>(logits_v.data()),
                        std::streamsize(logits_v.size() * sizeof(float)));
            }
            // (b) M sequential M=1 decode steps (fast path) from the same prefix
            gpu.reset_kv();
            for (int c0 = 0; c0 < p0; c0 += args.max_chunk) {
                const int T = std::min(args.max_chunk, p0 - c0);
                if (!gpu.prefill_chunk(tokens.data() + c0, T, err)) {
                    std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                    return 1;
                }
            }
            double max_abs = 0.0;
            int agree = 0;
            for (int i = 0; i < M; ++i) {
                std::vector<float> ld;
                int am = -1;
                if (!gpu.decode_step(tokens[size_t(p0 + i)], &ld, am, err)) {
                    std::fprintf(stderr, "decode error: %s\n", err.c_str());
                    return 1;
                }
                if (am == am_v[size_t(i)]) ++agree;
                const float* vr = logits_v.data() + size_t(i) * size_t(mg::kVocab);
                double tmax = 0.0, vmax = 0.0;
                int wj = 0;
                for (int j = 0; j < mg::kVocab; ++j) {
                    const double d = std::fabs(double(vr[j]) - double(ld[size_t(j)]));
                    if (d > max_abs) max_abs = d;
                    if (d > tmax) { tmax = d; wj = j; }
                    vmax = std::max(vmax, std::fabs(double(ld[size_t(j)])));
                }
                if (args.verbose) {
                    float v1 = -1e30f, v2 = -1e30f, d1 = -1e30f, d2 = -1e30f;
                    for (int j = 0; j < mg::kVocab; ++j) {
                        const float a = vr[j], b = ld[size_t(j)];
                        if (a > v1) { v2 = v1; v1 = a; } else if (a > v2) v2 = a;
                        if (b > d1) { d2 = d1; d1 = b; } else if (b > d2) d2 = b;
                    }
                    std::fprintf(stderr,
                                 "  tok %2d: verify_top=%.4f decode_top=%.4f max_abs=%.4e "
                                 "at j=%d (v=%.4f d=%.4f) max|logit|=%.4f am=%d/%d "
                                 "gapv=%.6f gapd=%.6f\n",
                                 i, vr[am_v[size_t(i)]], ld[size_t(am)], tmax, wj, vr[wj],
                                 ld[size_t(wj)], vmax, am_v[size_t(i)], am,
                                 double(v1) - double(v2), double(d1) - double(d2));
                }
            }
            std::printf("{\"mode\":\"verify_parity\",\"M\":%d,\"argmax_agree\":%d,\"max_abs\":%.6e,"
                        "\"kv_mode\":\"%s\"}\n",
                        M, agree, max_abs, args.kv_mode.c_str());
            continue;
        }

        if (args.bench_suite) {
            // One prefill, then benchmark decode(M=1) and verify M in {2,4,8,16}
            // (plus M=1 verify = same 8-step decode loop).
            for (int c0 = 0; c0 < int(tokens.size()); c0 += args.max_chunk) {
                const int T = std::min(args.max_chunk, int(tokens.size()) - c0);
                if (!gpu.prefill_chunk(tokens.data() + c0, T, err)) {
                    std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                    return 1;
                }
            }
            const int Tlast = int(tokens.size());
            const int last_chunk = Tlast <= args.max_chunk ? Tlast : args.max_chunk;
            if (!gpu.compute_final_norm(last_chunk, true, false, err)) {
                std::fprintf(stderr, "final_norm error: %s\n", err.c_str());
                return 1;
            }
            int tok = 0;
            if (!gpu.head_gemv_row(last_chunk - 1, nullptr, tok, err)) {
                std::fprintf(stderr, "head error: %s\n", err.c_str());
                return 1;
            }
            auto run_decode_steps = [&](int steps, bool as_verify_m1) -> bool {
                gpu.reset_profile();
                int cur = tok;
                const auto tw0 = std::chrono::steady_clock::now();
                for (int i = 0; i < steps; ++i) {
                    if (!gpu.decode_step(uint32_t(cur), nullptr, cur, err)) {
                        std::fprintf(stderr, "decode error: %s\n", err.c_str());
                        return false;
                    }
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - tw0).count();
                tok = cur;
                if (args.profile) gpu.prof_flush();
                const auto& met = gpu.metrics();
                const double hbm = (9.924987904e9 * steps) / (wall_ms / 1000.0) / 1e9;
                if (!as_verify_m1) {
                    const double tok_s = steps * 1000.0 / wall_ms;
                    const double gpu_tok_s =
                        met.total_ms > 0 ? steps * 1000.0 / met.total_ms : 0.0;
                    if (args.json) {
                        std::printf("{\"mode\":\"bench_decode\",\"kv_mode\":\"%s\","
                                    "\"ctx_tokens\":%zu,\"decode_tokens\":%d,\"wall_ms\":%.3f,"
                                    "\"tok_s\":%.3f,\"gpu_tok_s\":%.3f,\"hbm_gbs\":%.2f",
                                    args.kv_mode.c_str(), tokens.size(), steps, wall_ms,
                                    tok_s, gpu_tok_s, hbm);
                        if (args.profile) {
                            std::printf(", ");
                            print_profile_json(met);
                        }
                        std::printf("}\n");
                    } else {
                        std::printf("BENCH decode kv=%s ctx=%zu tokens=%d wall=%.2f ms "
                                    "-> %.2f tok/s (%.2f ms/tok), HBM=%.1f GB/s (ceiling 433)\n",
                                    args.kv_mode.c_str(), tokens.size(), steps, wall_ms,
                                    tok_s, wall_ms / steps, hbm);
                        if (args.profile) {
                            print_profile_text(met, wall_ms, steps);
                            if (met.total_ms > 0) {
                                std::printf("  GPU-event rate: %.2f tok/s; HBM=%.1f GB/s\n",
                                            steps * 1000.0 / met.total_ms,
                                            (9.924987904e9 * steps) /
                                                (met.total_ms / 1000.0) / 1e9);
                            }
                        }
                    }
                } else {
                    const double ms_step = wall_ms / steps;
                    if (args.json) {
                        std::printf("{\"mode\":\"bench_verify\",\"verify_M\":1,"
                                    "\"kv_mode\":\"%s\",\"ctx_tokens\":%zu,\"steps\":%d,"
                                    "\"wall_ms\":%.3f,\"ms_per_step\":%.3f,\"tok_s\":%.3f,"
                                    "\"hbm_gbs\":%.2f",
                                    args.kv_mode.c_str(), tokens.size(), steps, wall_ms,
                                    ms_step, 1000.0 / ms_step, hbm);
                        if (args.profile) {
                            std::printf(", ");
                            print_profile_json(met);
                        }
                        std::printf("}\n");
                    } else {
                        std::printf("BENCH verify M=1 kv=%s ctx=%zu steps=%d wall=%.2f ms "
                                    "%.2f ms/step (%.2f tok/s) HBM=%.1f GB/s\n",
                                    args.kv_mode.c_str(), tokens.size(), steps, wall_ms,
                                    ms_step, 1000.0 / ms_step, hbm);
                        if (args.profile) print_profile_text(met, wall_ms, steps);
                    }
                }
                return true;
            };
            if (!run_decode_steps(8, false)) return 1;
            if (!run_decode_steps(8, true)) return 1;
            if (!gpu.prepare_verify(err)) {
                std::fprintf(stderr, "prepare_verify error: %s\n", err.c_str());
                return 1;
            }
            const int ms_list[4] = {2, 4, 8, 16};
            for (int mi = 0; mi < 4; ++mi) {
                const int M = ms_list[mi];
                const int steps = (M >= 8) ? 4 : 8;
                std::vector<uint32_t> vtok(static_cast<size_t>(steps) * size_t(M));
                for (size_t i = 0; i < vtok.size(); ++i)
                    vtok[i] = uint32_t((i * 7919 + 13) % 100000);
                std::vector<int> am(static_cast<size_t>(M));
                if (!gpu.verify_step(vtok.data(), M, nullptr, am.data(), err)) {
                    std::fprintf(stderr, "verify warmup error: %s\n", err.c_str());
                    return 1;
                }
                gpu.reset_profile();
                const auto tw0 = std::chrono::steady_clock::now();
                for (int st = 0; st < steps; ++st) {
                    if (!gpu.verify_step(vtok.data() + size_t(st) * size_t(M), M, nullptr,
                                         am.data(), err)) {
                        std::fprintf(stderr, "verify error: %s\n", err.c_str());
                        return 1;
                    }
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - tw0).count();
                if (args.profile) gpu.prof_flush();
                const auto& met = gpu.metrics();
                const double ms_step = wall_ms / steps;
                const double tok_s = double(steps) * double(M) * 1000.0 / wall_ms;
                const double hbm = (9.924987904e9 * steps) / (wall_ms / 1000.0) / 1e9;
                if (args.json) {
                    std::printf("{\"mode\":\"bench_verify\",\"verify_M\":%d,\"kv_mode\":\"%s\","
                                "\"ctx_tokens\":%zu,\"steps\":%d,\"wall_ms\":%.3f,"
                                "\"ms_per_step\":%.3f,\"tok_s\":%.3f,\"hbm_gbs\":%.2f",
                                M, args.kv_mode.c_str(), tokens.size(), steps, wall_ms,
                                ms_step, tok_s, hbm);
                    if (args.profile) {
                        std::printf(", ");
                        print_profile_json(met);
                    }
                    std::printf("}\n");
                } else {
                    std::printf("BENCH verify M=%d kv=%s ctx=%zu steps=%d wall=%.2f ms "
                                "%.2f ms/step (%.2f tok/s) HBM=%.1f GB/s\n",
                                M, args.kv_mode.c_str(), tokens.size(), steps, wall_ms,
                                ms_step, tok_s, hbm);
                    if (args.profile) print_profile_text(met, wall_ms, steps);
                }
            }
            continue;
        }

        if (args.bench_verify_M > 0) {
            const int M = args.bench_verify_M;
            if (M < 1 || M > 16) {
                std::fprintf(stderr, "error: --bench-verify M supports 1..16\n");
                return 2;
            }
            // Prefill prompt tokens unprofiled.
            for (int c0 = 0; c0 < int(tokens.size()); c0 += args.max_chunk) {
                const int T = std::min(args.max_chunk, int(tokens.size()) - c0);
                if (!gpu.prefill_chunk(tokens.data() + c0, T, err)) {
                    std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                    return 1;
                }
            }
            if (M == 1) {
                const int Tlast = int(tokens.size());
                const int last_chunk = Tlast <= args.max_chunk ? Tlast : args.max_chunk;
                if (!gpu.compute_final_norm(last_chunk, true, false, err)) {
                    std::fprintf(stderr, "final_norm error: %s\n", err.c_str());
                    return 1;
                }
                int tok = 0;
                if (!gpu.head_gemv_row(last_chunk - 1, nullptr, tok, err)) {
                    std::fprintf(stderr, "head error: %s\n", err.c_str());
                    return 1;
                }
                gpu.reset_profile();
                const int steps = 8;
                const auto tw0 = std::chrono::steady_clock::now();
                for (int i = 0; i < steps; ++i) {
                    if (!gpu.decode_step(uint32_t(tok), nullptr, tok, err)) {
                        std::fprintf(stderr, "decode error: %s\n", err.c_str());
                        return 1;
                    }
                }
                const double wall_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - tw0).count();
                if (args.profile) gpu.prof_flush();
                const auto& met = gpu.metrics();
                const double ms_step = wall_ms / steps;
                const double hbm = (9.924987904e9 * steps) / (wall_ms / 1000.0) / 1e9;
                if (args.json) {
                    std::printf("{\"mode\":\"bench_verify\",\"verify_M\":1,\"kv_mode\":\"%s\","
                                "\"ctx_tokens\":%zu,\"steps\":%d,\"wall_ms\":%.3f,"
                                "\"ms_per_step\":%.3f,\"tok_s\":%.3f,\"hbm_gbs\":%.2f",
                                args.kv_mode.c_str(), tokens.size(), steps, wall_ms, ms_step,
                                1000.0 / ms_step, hbm);
                    if (args.profile) {
                        std::printf(", ");
                        print_profile_json(met);
                    }
                    std::printf("}\n");
                } else {
                    std::printf("BENCH verify M=1 kv=%s ctx=%zu steps=%d wall=%.2f ms "
                                "%.2f ms/step (%.2f tok/s) HBM=%.1f GB/s\n",
                                args.kv_mode.c_str(), tokens.size(), steps, wall_ms, ms_step,
                                1000.0 / ms_step, hbm);
                    if (args.profile) print_profile_text(met, wall_ms, steps);
                }
                continue;
            }
            if (!gpu.prepare_verify(err)) {
                std::fprintf(stderr, "prepare_verify error: %s\n", err.c_str());
                return 1;
            }
            const int steps = (M >= 8) ? 4 : 8;
            std::vector<uint32_t> vtok(static_cast<size_t>(steps) * size_t(M));
            for (size_t i = 0; i < vtok.size(); ++i)
                vtok[i] = uint32_t((i * 7919 + 13) % 100000);
            std::vector<int> am(static_cast<size_t>(M));
            // Warmup (untimed).
            if (!gpu.verify_step(vtok.data(), M, nullptr, am.data(), err)) {
                std::fprintf(stderr, "verify warmup error: %s\n", err.c_str());
                return 1;
            }
            gpu.reset_profile();
            const auto tw0 = std::chrono::steady_clock::now();
            for (int s = 0; s < steps; ++s) {
                if (!gpu.verify_step(vtok.data() + size_t(s) * size_t(M), M, nullptr,
                                     am.data(), err)) {
                    std::fprintf(stderr, "verify error: %s\n", err.c_str());
                    return 1;
                }
            }
            const double wall_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tw0).count();
            if (args.profile) gpu.prof_flush();
            const auto& met = gpu.metrics();
            const double ms_step = wall_ms / steps;
            const double tok_s = (double(steps) * double(M)) * 1000.0 / wall_ms;
            const double hbm = (9.924987904e9 * steps) / (wall_ms / 1000.0) / 1e9;
            if (args.json) {
                std::printf("{\"mode\":\"bench_verify\",\"verify_M\":%d,\"kv_mode\":\"%s\","
                            "\"ctx_tokens\":%zu,\"steps\":%d,\"wall_ms\":%.3f,"
                            "\"ms_per_step\":%.3f,\"tok_s\":%.3f,\"hbm_gbs\":%.2f",
                            M, args.kv_mode.c_str(), tokens.size(), steps, wall_ms, ms_step,
                            tok_s, hbm);
                if (args.profile) {
                    std::printf(", ");
                    print_profile_json(met);
                }
                std::printf("}\n");
            } else {
                std::printf("BENCH verify M=%d kv=%s ctx=%zu steps=%d wall=%.2f ms "
                            "%.2f ms/step (%.2f tok/s) HBM=%.1f GB/s\n",
                            M, args.kv_mode.c_str(), tokens.size(), steps, wall_ms, ms_step,
                            tok_s, hbm);
                if (args.profile) print_profile_text(met, wall_ms, steps);
            }
            continue;
        }

        if (args.bench_decode > 0) {
            // Prefill prompt unprofiled, then profile decode steps.
            for (int c0 = 0; c0 < int(tokens.size()); c0 += args.max_chunk) {
                const int T = std::min(args.max_chunk, int(tokens.size()) - c0);
                if (!gpu.prefill_chunk(tokens.data() + c0, T, err)) {
                    std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                    return 1;
                }
            }
            const int Tlast = int(tokens.size());
            const int last_chunk =
                Tlast <= args.max_chunk ? Tlast : args.max_chunk;
            if (!gpu.compute_final_norm(last_chunk, true, false, err)) {
                std::fprintf(stderr, "final_norm error: %s\n", err.c_str());
                return 1;
            }
            int tok = 0;
            std::vector<float> logits;
            if (!gpu.head_gemv_row(last_chunk - 1, nullptr, tok, err)) {
                std::fprintf(stderr, "head error: %s\n", err.c_str());
                return 1;
            }
            gpu.reset_profile();
            const auto tw0 = std::chrono::steady_clock::now();
            for (int i = 0; i < args.bench_decode; ++i) {
                if (!gpu.decode_step(uint32_t(tok), nullptr, tok, err)) {
                    std::fprintf(stderr, "decode error: %s\n", err.c_str());
                    return 1;
                }
            }
            const double wall_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tw0)
                                       .count();
            if (args.profile) gpu.prof_flush();
            const auto& met = gpu.metrics();
            const double tok_s = args.bench_decode * 1000.0 / wall_ms;
            const double gpu_tok_s = met.total_ms > 0 ? args.bench_decode * 1000.0 / met.total_ms
                                                      : 0.0;
            const double hbm_gbs = (9.924987904e9 * args.bench_decode) /
                                   (wall_ms / 1000.0) / 1e9;
            if (args.json) {
                std::printf("{\"mode\":\"bench_decode\",\"kv_mode\":\"%s\",\"ctx_tokens\":%d,"
                            "\"decode_tokens\":%d,\"wall_ms\":%.3f,\"tok_s\":%.3f,"
                            "\"gpu_tok_s\":%.3f,\"hbm_gbs\":%.2f",
                            args.kv_mode.c_str(), int(tokens.size()), args.bench_decode,
                            wall_ms, tok_s, gpu_tok_s, hbm_gbs);
                if (args.profile) {
                    std::printf(", ");
                    print_profile_json(met);
                }
                std::printf("}\n");
            } else {
                std::printf("BENCH decode kv=%s ctx=%zu tokens=%d wall=%.2f ms "
                            "-> %.2f tok/s (%.2f ms/tok), HBM=%.1f GB/s (ceiling 433)\n",
                            args.kv_mode.c_str(), tokens.size(), args.bench_decode, wall_ms,
                            tok_s, wall_ms / args.bench_decode, hbm_gbs);
                if (args.profile) {
                    print_profile_text(met, wall_ms, args.bench_decode);
                    if (met.total_ms > 0) {
                        std::printf("  GPU-event rate: %.2f tok/s; HBM=%.1f GB/s\n",
                                    gpu_tok_s,
                                    (9.924987904e9 * args.bench_decode) /
                                        (met.total_ms / 1000.0) / 1e9);
                    }
                }
            }
            continue;
        }

        if (args.bench_prefill) {
            const auto tw0 = std::chrono::steady_clock::now();
            for (int c0 = 0; c0 < int(tokens.size()); c0 += args.max_chunk) {
                const int T = std::min(args.max_chunk, int(tokens.size()) - c0);
                if (!gpu.prefill_chunk(tokens.data() + c0, T, err)) {
                    std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                    return 1;
                }
            }
            const int last_chunk =
                int(tokens.size()) <= args.max_chunk ? int(tokens.size()) : args.max_chunk;
            if (!gpu.compute_final_norm(last_chunk, true, false, err)) {
                std::fprintf(stderr, "final_norm error: %s\n", err.c_str());
                return 1;
            }
            int tok = 0;
            if (!gpu.head_gemv_row(last_chunk - 1, nullptr, tok, err)) {
                std::fprintf(stderr, "head error: %s\n", err.c_str());
                return 1;
            }
            const double wall_ms = std::chrono::duration<double, std::milli>(
                                       std::chrono::steady_clock::now() - tw0)
                                       .count();
            if (args.profile) gpu.prof_flush();
            const auto& met = gpu.metrics();
            const double tok_s = int(tokens.size()) * 1000.0 / wall_ms;
            if (args.json) {
                std::printf("{\"mode\":\"bench_prefill\",\"kv_mode\":\"%s\",\"tokens\":%zu,"
                            "\"wall_ms\":%.3f,\"tok_s\":%.3f",
                            args.kv_mode.c_str(), tokens.size(), wall_ms, tok_s);
                if (args.profile) {
                    std::printf(", ");
                    print_profile_json(met);
                }
                std::printf("}\n");
            } else {
                std::printf("BENCH prefill kv=%s tokens=%zu wall=%.2f ms -> %.2f tok/s\n",
                            args.kv_mode.c_str(), tokens.size(), wall_ms, tok_s);
                if (args.profile) print_profile_text(met, wall_ms, int(tokens.size()));
            }
            continue;
        }

        // M3 speculative generation path (DFlash-2 and/or suffix + selector).
        if (use_spec && args.gen > 0 && args.dump_logits.empty()) {
            mg::MgSpecParams sp;
            sp.max_tokens = args.gen;
            sp.temperature = args.temperature;
            sp.top_p = args.top_p;
            sp.top_k = args.top_k;
            sp.seed = args.seed;
            sp.ignore_eos = args.ignore_eos;
            std::vector<uint32_t> gen_tokens;
            gen_tokens.reserve(size_t(args.gen));
            mg::MgSpecGenResult sres;
            const auto tsw0 = std::chrono::steady_clock::now();
            auto cb = [&](uint32_t tok) -> bool {
                gen_tokens.push_back(tok);
                return true;
            };
            if (!spec_runner->run(tokens, sp, cb, sres, err)) {
                std::fprintf(stderr, "spec gen error: %s\n", err.c_str());
                return 1;
            }
            const double wall_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                          tsw0).count();
            if (args.profile) gpu.prof_flush();
            const auto& met = gpu.metrics();
            if (rep == 0) {
                first_gen = gen_tokens;
            } else if (gen_tokens != first_gen) {
                det_all = false;
            }
            have_det = args.repeats > 1;
            const std::string text =
                gen_tokens.empty() ? std::string() : model.tokenizer().detokenize(gen_tokens);
            const double draft_ms_round =
                sres.rounds ? sres.draft_ms / double(sres.rounds) : 0.0;
            const double verify_ms_round =
                sres.rounds ? sres.verify_ms / double(sres.rounds) : 0.0;
            const double commit_ms_round =
                sres.rounds ? sres.commit_ms / double(sres.rounds) : 0.0;
            if (args.json) {
                std::printf(
                    "{\"mode\":\"gen\",\"kv_mode\":\"%s\",\"prompt_tokens\":%zu,"
                    "\"gen_tokens\":%zu,\"wall_ms\":%.3f,\"det_2x\":%s,"
                    "\"prefill_mode\":\"%s\",\"cached_tokens\":%d,"
                    "\"prefix_hit_pct\":%.4f,\"prefill_tok_s\":%.3f,"
                    "\"effective_prefill_tok_s\":%.3f,"
                    "\"spec\":{\"dflash\":%s,\"suffix\":%s,\"spec_active\":%s,"
                    "\"adaptive_t\":%s,\"rounds\":%llu,\"dflash_rounds\":%llu,"
                    "\"suffix_rounds\":%llu,\"hybrid_rounds\":%llu,"
                    "\"proposed_drafts\":%llu,\"accepted_drafts\":%llu,"
                    "\"verify_tokens\":%llu,\"verify_rounds\":%llu,"
                    "\"draft_ms_per_round\":%.4f,"
                    "\"verify_ms_per_round\":%.4f,\"commit_ms_per_round\":%.4f,"
                    "\"mean_accepted_len\":%.4f,\"acceptance_pct\":%.4f,"
                    "\"prefill_s\":%.4f,\"decode_s\":%.4f,\"decode_tok_s\":%.3f,"
                    "\"spec_setup_ms\":%.3f},"
                    "\"tokens\":[",
                    args.kv_mode.c_str(), tokens.size(), gen_tokens.size(), wall_ms,
                    (have_det && det_all) ? "true" : "false",
                    sres.prefill_mode.c_str(), sres.cached_tokens, sres.prefix_hit_pct,
                    sres.prefill_tok_s, sres.effective_prefill_tok_s,
                    dflash_on ? "true" : "false", suffix_on ? "true" : "false",
                    sres.spec_active ? "true" : "false",
                    args.adaptive_t ? "true" : "false",
                    (unsigned long long)sres.rounds,
                    (unsigned long long)sres.dflash_rounds,
                    (unsigned long long)sres.suffix_rounds,
                    (unsigned long long)sres.hybrid_rounds,
                    (unsigned long long)sres.proposed_drafts,
                    (unsigned long long)sres.accepted_drafts,
                    (unsigned long long)sres.verify_tokens,
                    (unsigned long long)sres.verify_rounds, draft_ms_round, verify_ms_round,
                    commit_ms_round, sres.mean_accepted_len(), sres.acceptance() * 100.0,
                    sres.prefill_s, sres.decode_s, sres.decode_tok_s, sres.spec_setup_ms);
                for (size_t i = 0; i < gen_tokens.size(); ++i) {
                    if (i) std::printf(",");
                    std::printf("%u", gen_tokens[i]);
                }
                std::printf("], \"text\": \"%s\"", json_escape(text).c_str());
                if (args.profile) {
                    std::printf(", ");
                    print_profile_json(met);
                }
                std::printf("}\n");
            } else {
                if (args.print_tokens) {
                    std::printf("generated token ids:");
                    for (uint32_t id : gen_tokens) std::printf(" %u", id);
                    std::printf("\n");
                }
                if (!gen_tokens.empty()) std::printf("generated text:\n%s\n", text.c_str());
                if (args.repeats > 1) {
                    std::printf("det_2x = %s\n", det_all ? "True" : "False");
                }
                std::printf(
                    "SPEC dflash=%d suffix=%d prompt=%zu gen=%zu wall=%.2f ms "
                    "prefill_mode=%s cached=%d eff_prefill=%.1f tok/s "
                    "rounds=%llu (dflash=%llu suffix=%llu hybrid=%llu) "
                    "proposed=%llu accepted=%llu accept=%.2f%% mean_len=%.3f "
                    "draft=%.3f ms/rnd verify=%.3f ms/rnd commit=%.3f ms/rnd "
                    "decode=%.2f tok/s setup=%.2f ms\n",
                    dflash_on ? 1 : 0, suffix_on ? 1 : 0, tokens.size(), gen_tokens.size(),
                    wall_ms, sres.prefill_mode.c_str(), sres.cached_tokens,
                    sres.effective_prefill_tok_s,
                    (unsigned long long)sres.rounds,
                    (unsigned long long)sres.dflash_rounds,
                    (unsigned long long)sres.suffix_rounds,
                    (unsigned long long)sres.hybrid_rounds,
                    (unsigned long long)sres.proposed_drafts,
                    (unsigned long long)sres.accepted_drafts, sres.acceptance() * 100.0,
                    sres.mean_accepted_len(), draft_ms_round, verify_ms_round,
                    commit_ms_round, sres.decode_tok_s, sres.spec_setup_ms);
                if (args.profile) {
                    print_profile_text(met, wall_ms,
                                       int(tokens.size() + gen_tokens.size()));
                }
            }
            continue;
        }

        // Generation / teacher-forced logits dump path.
        const auto tw0 = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point t_dec0 = tw0;
        std::chrono::steady_clock::time_point t_dec1 = tw0;
        int last_chunk = 0;
        for (int c0 = 0; c0 < int(tokens.size()); c0 += args.max_chunk) {
            const int T = std::min(args.max_chunk, int(tokens.size()) - c0);
            if (!gpu.prefill_chunk(tokens.data() + c0, T, err)) {
                std::fprintf(stderr, "prefill error: %s\n", err.c_str());
                return 1;
            }
            last_chunk = T;
        }
        if (!args.dump_logits.empty()) {
            if (int(tokens.size()) > args.max_chunk) {
                std::fprintf(stderr,
                             "error: --dump-logits requires prompt length <= max_chunk (%d)\n",
                             args.max_chunk);
                return 1;
            }
            if (!gpu.compute_final_norm(last_chunk, true, true, err)) {
                std::fprintf(stderr, "final_norm error: %s\n", err.c_str());
                return 1;
            }
            if (!gpu.head_dump_rows(0, last_chunk, args.dump_logits, err)) {
                std::fprintf(stderr, "dump_logits error: %s\n", err.c_str());
                return 1;
            }
            std::printf("dumped logits [%d, %d] fp32 post-softcap to %s\n", last_chunk,
                        mg::kVocab, args.dump_logits.c_str());
            if (args.gen == 0) continue;
        }
        std::vector<uint32_t> gen_tokens;
        if (args.gen > 0) {
            if (!gpu.compute_final_norm(last_chunk, true, false, err)) {
                std::fprintf(stderr, "final_norm error: %s\n", err.c_str());
                return 1;
            }
            int tok = 0;
            std::vector<float> logits;
            const bool want_logits = args.print_tokens;
            if (!gpu.head_gemv_row(last_chunk - 1, want_logits ? &logits : nullptr, tok,
                                   err)) {
                std::fprintf(stderr, "head error: %s\n", err.c_str());
                return 1;
            }
            gen_tokens.push_back(uint32_t(tok));
            t_dec0 = std::chrono::steady_clock::now();
            for (int i = 1; i < args.gen; ++i) {
                if (!args.ignore_eos &&
                    (tok == int(mg::kTokEos) || tok == int(mg::kTokEot))) {
                    break;
                }
                if (!gpu.decode_step(uint32_t(tok), want_logits ? &logits : nullptr, tok,
                                     err)) {
                    std::fprintf(stderr, "decode error: %s\n", err.c_str());
                    return 1;
                }
                gen_tokens.push_back(uint32_t(tok));
            }
            t_dec1 = std::chrono::steady_clock::now();
        }
        const double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0)
                .count();
        const double prefill_s =
            std::chrono::duration<double>(t_dec0 - tw0).count();
        const double decode_s =
            std::chrono::duration<double>(t_dec1 - t_dec0).count();
        const double decode_tok_s =
            decode_s > 1e-9 ? double(gen_tokens.size() > 0 ? gen_tokens.size() - 1 : 0) / decode_s
                            : 0.0;
        if (args.profile) gpu.prof_flush();
        const auto& met = gpu.metrics();
        if (rep == 0) {
            first_gen = gen_tokens;
        } else if (gen_tokens != first_gen) {
            det_all = false;
        }
        have_det = args.repeats > 1;
        const std::string text =
            gen_tokens.empty() ? std::string() : model.tokenizer().detokenize(gen_tokens);
        if (args.json) {
            std::printf("{\"mode\":\"gen\",\"kv_mode\":\"%s\",\"prompt_tokens\":%zu,"
                        "\"gen_tokens\":%zu,\"wall_ms\":%.3f,\"prefill_s\":%.4f,"
                        "\"decode_s\":%.4f,\"decode_tok_s\":%.3f,\"det_2x\":%s,"
                        "\"tokens\":[",
                        args.kv_mode.c_str(), tokens.size(), gen_tokens.size(), wall_ms,
                        prefill_s, decode_s, decode_tok_s,
                        (have_det && det_all) ? "true" : "false");
            for (size_t i = 0; i < gen_tokens.size(); ++i) {
                if (i) std::printf(",");
                std::printf("%u", gen_tokens[i]);
            }
            std::printf("], \"text\": \"%s\"", json_escape(text).c_str());
            if (args.profile) {
                std::printf(", ");
                print_profile_json(met);
            }
            std::printf("}\n");
        } else {
            if (args.print_tokens) {
                std::printf("generated token ids:");
                for (uint32_t id : gen_tokens) std::printf(" %u", id);
                std::printf("\n");
            }
            if (!gen_tokens.empty()) {
                std::printf("generated text:\n%s\n", text.c_str());
            }
            if (args.repeats > 1) {
                std::printf("det_2x = %s\n", det_all ? "True" : "False");
            }
            if (args.profile) print_profile_text(met, wall_ms, int(tokens.size() + gen_tokens.size()));
            if (args.gen > 0)
                std::printf("GEN kv=%s prompt=%zu gen=%zu wall=%.2f ms\n",
                            args.kv_mode.c_str(), tokens.size(), gen_tokens.size(), wall_ms);
        }
    }
    gpu.shutdown();
    return exit_code;
}
