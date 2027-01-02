// CitrusMaxima P2b CLI: 40-layer end-to-end engine driver.
// Actions: --ppl (exact matched-span PPL), --gen N (greedy decode + 2x
// determinism), --bench-t8 (T=8 40-layer verification forward timing/profile).

#include "common/runtime_options.h"
#include "runtime/citrus_engine.h"
#include "server/tokenizer.h"
#include "vision/image_io.h"
#include "vision/multimodal.h"
#include "vision/vision_model.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace q4;

namespace {

std::string jnum(double v) {
    if (!std::isfinite(v)) return "null";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9g", v);
    return buf;
}

int read_int_file(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return -999;
    int v = -999;
    if (std::fscanf(f, "%d", &v) != 1) v = -999;
    std::fclose(f);
    return v;
}

std::string read_first_line(const char* path) {
    std::ifstream in(path);
    std::string line;
    if (in) std::getline(in, line);
    return line;
}

std::string cpu_model_name() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            if (pos != std::string::npos) {
                std::string v = line.substr(pos + 1);
                while (!v.empty() && v[0] == ' ') v.erase(v.begin());
                return v;
            }
        }
    }
    return "unknown";
}

bool load_tokens_file(const std::string& path, std::vector<uint32_t>& out, std::string& err) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        err = "cannot open tokens file: " + path;
        return false;
    }
    const std::streamoff sz = in.tellg();
    if (sz < 0 || (sz % 4) != 0) {
        err = "tokens file size must be a multiple of 4 bytes";
        return false;
    }
    in.seekg(0);
    out.resize(size_t(sz) / 4);
    if (!out.empty() && !in.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "failed reading tokens file";
        return false;
    }
    for (uint32_t t : out) {
        if (t >= uint32_t(Qwen4Config::kVocab)) {
            err = "token id out of range in tokens file";
            return false;
        }
    }
    return true;
}

bool parse_ids(const std::string& csv, std::vector<uint32_t>& out, std::string& err) {
    out.clear();
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        char* end = nullptr;
        const long v = std::strtol(item.c_str(), &end, 10);
        if (!end || *end != '\0' || v < 0 || v >= Qwen4Config::kVocab) {
            err = "invalid token id in --ids: " + item;
            return false;
        }
        out.push_back(uint32_t(v));
    }
    if (out.empty()) {
        err = "--ids produced no token ids";
        return false;
    }
    return true;
}

bool write_ids_file(const std::string& path, const std::vector<uint32_t>& ids, std::string& err) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        err = "cannot write ids file: " + path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(ids.data()), std::streamsize(ids.size() * 4));
    if (!out) {
        err = "failed writing ids file";
        return false;
    }
    return true;
}

std::string family_json(const FamilyTimes& t) {
    std::ostringstream o;
    const double tot = t.total_ms();
    auto pct = [&](double v) { return tot > 0 ? 100.0 * v / tot : 0.0; };
    o << "{\"ms\":{" << "\"embed\":" << jnum(t.embed_ms)
      << ",\"ple\":" << jnum(t.ple_ms)
      << ",\"hc\":" << jnum(t.hc_ms)
      << ",\"gdn\":" << jnum(t.gdn_ms)
      << ",\"qsa\":" << jnum(t.qsa_ms)
      << ",\"router_shared\":" << jnum(t.router_shared_ms)
      << ",\"moe\":" << jnum(t.moe_ms)
      << ",\"lm_head\":" << jnum(t.lm_head_ms)
      << "},\"pct\":{" << "\"embed\":" << jnum(pct(t.embed_ms))
      << ",\"ple\":" << jnum(pct(t.ple_ms))
      << ",\"hc\":" << jnum(pct(t.hc_ms))
      << ",\"gdn\":" << jnum(pct(t.gdn_ms))
      << ",\"qsa\":" << jnum(pct(t.qsa_ms))
      << ",\"router_shared\":" << jnum(pct(t.router_shared_ms))
      << ",\"moe\":" << jnum(pct(t.moe_ms))
      << ",\"lm_head\":" << jnum(pct(t.lm_head_ms))
      << "},\"total_ms\":" << jnum(tot)
      << ",\"steps\":" << t.steps << "}";
    return o.str();
}

std::string moe_stats_json(const MoeStats& m) {
    std::ostringstream o;
    o << "{\"routes\":" << m.routes << ",\"hot\":" << m.hot << ",\"cold\":" << m.cold
      << ",\"hit_rate_pct\":" << jnum(m.hit_pct()) << ",\"hot_pct\":" << jnum(m.hit_pct())
      << ",\"per_layer_hot_pct\":[";
    for (size_t i = 0; i < m.per_layer_routes.size(); ++i) {
        if (i) o << ",";
        const uint64_t r = m.per_layer_routes[i];
        o << jnum(r ? 100.0 * double(m.per_layer_hot[i]) / double(r) : 0.0);
    }
    o << "]}";
    return o.str();
}

std::string json_escape(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else if ((unsigned char)c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", (unsigned char)c);
            o += b;
        } else o.push_back(c);
    }
    return o;
}

bool file_exists_cli(const std::string& p) {
    std::ifstream f(p);
    return f.good();
}

// Tokenizer resolution for --prompt/--image: explicit path/dir, the model dir
// (EXL3 dir has tiktoken.model/tokenizer.json), $Q4_TOKENIZER, or the known
// Qwen4 tokenizer directories (identical vocabulary for GGUF Q3_K runs).
bool load_tokenizer_cli(const std::string& arg, const std::string& model_dir,
                        q4::server::Tokenizer& tok, std::string& err) {
    auto ends = [](const std::string& v, const char* suf) {
        const size_t n = std::strlen(suf);
        return v.size() >= n && v.compare(v.size() - n, n, suf) == 0;
    };
    auto try_path = [&](const std::string& p) -> bool {
        if (p.empty()) return false;
        std::string e;
        if (ends(p, ".json") || ends(p, ".model")) {
            const std::string base = ends(p, ".json") ? p.substr(0, p.size() - 5)
                                                      : p.substr(0, p.size() - 6);
            if (file_exists_cli(base + ".model")) {
                if (!tok.load_tiktoken_model(base + ".model", e)) return false;
            }
            if (file_exists_cli(base + ".json")) {
                if (!tok.load_tokenizer_json(base + ".json", e)) return false;
            }
            if (file_exists_cli(base + ".model") || file_exists_cli(base + ".json")) {
                err.clear();
                return true;
            }
            return false;
        }
        if (tok.load_from_model_dir(p, e)) {
            err.clear();
            return true;
        }
        return false;
    };
    if (try_path(arg)) return true;
    if (try_path(model_dir)) return true;
    const std::string env_tok = q4::get_env_string("tokenizer_path");
    if (!env_tok.empty() && try_path(env_tok)) return true;
    for (const char* cand : {"models/qwen4-exl3-4.17bpw",
                             "models/qwen4-exl3-4.17bpw",
                             "models/gsq-rco-q3-k"}) {
        if (try_path(cand)) return true;
    }
    err = "cannot locate Qwen4 tokenizer (pass --tokenizer <dir|tiktoken.model|tokenizer.json>)";
    return false;
}

void print_family_table(const char* title, const FamilyTimes& t) {
    const double tot = t.total_ms();
    auto row = [&](const char* name, double ms) {
        std::printf("  %-14s %8.3f ms  %6.2f%%\n", name, ms, tot > 0 ? 100.0 * ms / tot : 0.0);
    };
    std::printf("%s (steps=%lld, sum=%.3f ms):\n", title, (long long)t.steps, tot);
    row("embed", t.embed_ms);
    row("PLE", t.ple_ms);
    row("HC", t.hc_ms);
    row("GDN", t.gdn_ms);
    row("QSA", t.qsa_ms);
    row("router+shared", t.router_shared_ms);
    row("MoE hybrid", t.moe_ms);
    row("lm_head", t.lm_head_ms);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_dir =
        q4::get_env_string("model_dir", "models/qwen4-exl3-4.17bpw");
    std::string tokens_file, ids_str, out_ids, json_path, expert_profile_in, expert_profile_path;
    std::string kld_ref_path, batch_gen_path, batch_out_path;
    std::string hybrid_mode = "int8";
    std::string kv_mode = "k6v4rot";
    std::string drafter = "none", dflash2_dir;
    bool do_ppl = false, do_gen = false, do_t8 = false;
    int window = 2048, stride = 1024, chunks = 8;
    int gen_n = 0, repeats = 1, ppl_debug = 0;
    int rounds = 16, context_tokens = 256;
    int chunk = 2048, ple_threads = 0, hot_cap = 0, max_ctx = 8192;
    int tap_mode = 2;
    int suffix_min_match = 8;
    int mtp_steps = 2;
    int spec_tree = -1, spec_tokens = 0, spec_adaptive = -1;
    bool hot_cap_set = false;
    bool profile = false, cuda_graph = false, spec_debug = false;
    int dynamic_hot = 0;
    bool dynamic_hot_set = false;
    int elastic_kv = -1;
    std::vector<std::string> image_paths;
    std::string prompt_text, mmproj_path, tokenizer_arg, reasoning_effort = "high";
    bool prompt_mode = false;
    q4::SamplingParams sampling;
    bool sampling_non_greedy_flag = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = next();
        else if (a == "--tokens-file") tokens_file = next();
        else if (a == "--ids") ids_str = next();
        else if (a == "--hybrid-mode") hybrid_mode = next();
        else if (a == "--kv-mode") {
            kv_mode = next();
            if (kv_mode != "int8" && kv_mode != "q4rot" && kv_mode != "k8v4rot" &&
                kv_mode != "k6v4rot" && kv_mode != "k8v2rot" && kv_mode != "k6v2rot" &&
                kv_mode != "k6v3rot" && kv_mode != "k5v3rot") {
                std::fprintf(stderr,
                             "--kv-mode must be int8, q4rot, k8v4rot, k6v4rot, k8v2rot, k6v2rot, k6v3rot or k5v3rot\n");
                return 2;
            }
        }
        else if (a == "--drafter") drafter = next();
        else if (a == "--mtp-steps") {
            const std::string v = next();
            if (v != "1" && v != "2" && v != "3") {
                std::fprintf(stderr, "--mtp-steps must be 1, 2 or 3\n");
                return 2;
            }
            mtp_steps = std::atoi(v.c_str());
        }
        else if (a == "--dflash2-dir") dflash2_dir = next();
        else if (a == "--tap-mode") tap_mode = std::atoi(next().c_str());
        else if (a == "--suffix-min-match") suffix_min_match = std::atoi(next().c_str());
        else if (a == "--spec-tree") {
            const std::string v = next();
            if (v != "0" && v != "1") {
                std::fprintf(stderr, "--spec-tree must be 0 or 1\n");
                return 2;
            }
            spec_tree = std::atoi(v.c_str());
        }
        else if (a == "--spec-tokens") {
            const std::string v = next();
            if (v != "4" && v != "8" && v != "16") {
                std::fprintf(stderr, "--spec-tokens must be 4, 8 or 16\n");
                return 2;
            }
            spec_tokens = std::atoi(v.c_str());
        }
        else if (a == "--spec-adaptive") {
            const std::string v = next();
            if (v != "0" && v != "1") {
                std::fprintf(stderr, "--spec-adaptive must be 0 or 1\n");
                return 2;
            }
            spec_adaptive = std::atoi(v.c_str());
        }
        else if (a == "--spec-debug") spec_debug = true;
        else if (a == "--ppl") do_ppl = true;
        else if (a == "--window") window = std::atoi(next().c_str());
        else if (a == "--stride") stride = std::atoi(next().c_str());
        else if (a == "--chunks") chunks = std::atoi(next().c_str());
        else if (a == "--gen") { do_gen = true; gen_n = std::atoi(next().c_str()); }
        else if (a == "--repeats") repeats = std::atoi(next().c_str());
        else if (a == "--out-ids") out_ids = next();
        else if (a == "--bench-t8") do_t8 = true;
        else if (a == "--rounds") rounds = std::atoi(next().c_str());
        else if (a == "--context") context_tokens = std::atoi(next().c_str());
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--ple-threads") ple_threads = std::atoi(next().c_str());
        else if (a == "--hot-cap") {
            hot_cap = std::atoi(next().c_str());
            hot_cap_set = true;
        }
        else if (a == "--max-seq-len" || a == "--max-ctx") max_ctx = std::atoi(next().c_str());
        else if (a == "--profile") profile = true;
        else if (a == "--cuda-graph") cuda_graph = true;
        else if (a == "--dynamic-hot") {
            const std::string v = next();
            dynamic_hot = std::atoi(v.c_str());
            if ((v != "0" && v != "1") || (dynamic_hot != 0 && dynamic_hot != 1)) {
                std::fprintf(stderr, "--dynamic-hot must be 0 or 1\n");
                return 2;
            }
            dynamic_hot_set = true;
        }
        else if (a == "--image") image_paths.push_back(next());
        else if (a == "--prompt") { prompt_text = next(); prompt_mode = true; }
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--tokenizer") tokenizer_arg = next();
        else if (a == "--reasoning-effort") {
            reasoning_effort = next();
            if (reasoning_effort != "off" && reasoning_effort != "low" &&
                reasoning_effort != "high" && reasoning_effort != "xhigh") {
                std::fprintf(stderr, "--reasoning-effort must be off, low, high or xhigh\n");
                return 2;
            }
        }
        else if (a == "--elastic-kv") {
            const std::string v = next();
            elastic_kv = std::atoi(v.c_str());
            if ((v != "0" && v != "1") || (elastic_kv != 0 && elastic_kv != 1)) {
                std::fprintf(stderr, "--elastic-kv must be 0 or 1\n");
                return 2;
            }
        }
        else if (a == "--temperature") { sampling.temperature = std::atof(next().c_str()); sampling_non_greedy_flag = true; }
        else if (a == "--top-p") { sampling.top_p = std::atof(next().c_str()); sampling_non_greedy_flag = true; }
        else if (a == "--top-k") { sampling.top_k = std::atoi(next().c_str()); sampling_non_greedy_flag = true; }
        else if (a == "--presence-penalty") { sampling.presence_penalty = std::atof(next().c_str()); sampling_non_greedy_flag = true; }
        else if (a == "--frequency-penalty") { sampling.frequency_penalty = std::atof(next().c_str()); sampling_non_greedy_flag = true; }
        else if (a == "--repetition-penalty") { sampling.repetition_penalty = std::atof(next().c_str()); sampling_non_greedy_flag = true; }
        else if (a == "--seed") { sampling.seed = std::atoll(next().c_str()); sampling_non_greedy_flag = true; }
        else if (a == "--json") json_path = next();
        else if (a == "--kld-ref") kld_ref_path = next();
        else if (a == "--batch-gen") batch_gen_path = next();
        else if (a == "--batch-out") batch_out_path = next();
        else if (a == "--ppl-debug") ppl_debug = std::atoi(next().c_str());
        else if (a == "--save-expert-profile") expert_profile_path = next();
        else if (a == "--expert-profile") expert_profile_in = next();
        else if (a == "--help" || a == "-h") {
            std::printf("usage: citrus_cli --model <dir> (--ppl | --gen N | --bench-t8)\n"
                        "  --tokens-file <u32> | --ids <csv>\n"
                        "  --hybrid-mode int8|direct  --kv-mode int8|q4rot|k8v4rot|k6v4rot|k8v2rot|k6v2rot|k6v3rot|k5v3rot  --repeats R  --out-ids <u32>\n"
                        "  --drafter none|dflash2|dflash2+suffix|mtp  --mtp-steps 1..3 (default 2)  --dflash2-dir <dir>\n"
                        "  --tap-mode 0|1|2 (default 2)  --max-seq-len 1024..262144 (default 8192)\n"
                        "  --suffix-min-match N (default 8, P5B-2B indexed suffix + accept gate)\n"
                        "  --spec-tree 0|1 (default 1 when drafter != none; 0 = linear T=8 verify)\n"
                        "  --spec-tokens 4|8|16 (default 8 for spec-tree 0/1; 4/16 opt-in)\n"
                        "  --spec-adaptive 0|1 (default 1 with spec-tree 1 + T=8: deterministic online T=4/T=8; 0 locks fixed T)\n"
                        "  --hot-cap N (default auto: VRAM-planned max hot experts)\n"
                        "  --window 2048 --stride 1024 --chunks 8  --rounds 16 --context 256\n"
                        "  --chunk 1..4096 (default 2048) --ple-threads N (default auto: nproc-aware <=8) --profile --cuda-graph --json <path>\n"
                        "  --temperature F (<=0 greedy) --top-p F --top-k N --presence-penalty F\n"
                        "  --frequency-penalty F --repetition-penalty F --seed N\n"
                        "  --dynamic-hot 1|0 (default 1 for gen, 0 for static PPL)\n"
                        "  --elastic-kv 1|0 (default 1: elastic VMM KV + lendable tail; Q4_ELASTIC_KV=0 disables)\n"
                        "  --kld-ref <QKLD path> (--ppl reference top-K KLD diagnostics)\n"
                        "  --batch-gen <tsv> --batch-out <jsonl> (id<TAB>max_tokens<TAB>prompt.u32; model loaded once)\n"
                        "  --expert-profile <path>  --ppl-debug N  --save-expert-profile <path>\n"
                        "  --prompt <text> --image <path> (repeatable) --mmproj <path> --tokenizer <path>\n"
                        "  --reasoning-effort off|low|high|xhigh (default high; prompt/image chat mode)\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    if (!image_paths.empty()) prompt_mode = true;
    if (prompt_mode && !do_gen) {
        if (do_ppl || do_t8 || !batch_gen_path.empty()) {
            std::fprintf(stderr, "--prompt/--image go with --gen N\n");
            return 2;
        }
        do_gen = true;
        if (gen_n <= 0) gen_n = 64;
    }
    if (!do_ppl && !do_gen && !do_t8 && batch_gen_path.empty()) {
        std::fprintf(stderr, "no action selected (--ppl, --gen N, --bench-t8, or --batch-gen TSV)\n");
        return 2;
    }
    if (batch_gen_path.empty() != batch_out_path.empty()) {
        std::fprintf(stderr, "--batch-gen and --batch-out must be given together\n");
        return 2;
    }
    if (hot_cap_set && (hot_cap < 1 || hot_cap > 256)) {
        std::fprintf(stderr, "--hot-cap must be 1..256\n");
        return 2;
    }
    if (chunk < 1 || chunk > 4096) {
        std::fprintf(stderr, "--chunk must be 1..4096\n");
        return 2;
    }
    if (max_ctx < 1024 || max_ctx > 262144) {
        std::fprintf(stderr, "--max-seq-len must be 1024..262144\n");
        return 2;
    }
    if (!dynamic_hot_set) dynamic_hot = do_ppl ? 0 : 1;

    std::vector<uint32_t> tokens;
    std::string err;
    if (!tokens_file.empty()) {
        if (!load_tokens_file(tokens_file, tokens, err)) {
            std::fprintf(stderr, "tokens file error: %s\n", err.c_str());
            return 1;
        }
    }
    std::vector<uint32_t> ids;
    if (!ids_str.empty()) {
        if (!parse_ids(ids_str, ids, err)) {
            std::fprintf(stderr, "ids error: %s\n", err.c_str());
            return 1;
        }
    }

    EngineOptions opts;
    opts.model_dir = model_dir;
    opts.hybrid_mode = hybrid_mode;
    opts.kv_mode = kv_mode;
    opts.max_ctx_tokens = max_ctx;
    opts.prefill_chunk = chunk;
    opts.hot_cap = hot_cap;
    opts.ple_threads = ple_threads;
    opts.profile = profile;
    opts.cuda_graph = cuda_graph;
    opts.ppl_debug = ppl_debug;
    opts.kld_ref_path = kld_ref_path;
    opts.expert_profile = expert_profile_in;
    opts.drafter = drafter;
    opts.mtp_steps = mtp_steps;
    if (!dflash2_dir.empty()) opts.dflash2_dir = dflash2_dir;
    opts.tap_mode = tap_mode;
    opts.suffix_min_match = suffix_min_match;
    opts.spec_tree = spec_tree;
    opts.spec_tokens = spec_tokens;
    opts.spec_adaptive = spec_adaptive;
    opts.max_ctx_tokens = max_ctx;
    opts.hot_cap = hot_cap;
    opts.spec_debug = spec_debug;
    opts.dynamic_hot = (dynamic_hot != 0);
    opts.elastic_kv = elastic_kv;

    CitrusEngine engine;
    const auto t_init0 = std::chrono::steady_clock::now();
    if (!engine.init(opts, err)) {
        std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
        return 1;
    }
    const double init_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t_init0).count();
    const EngineInfo& info = engine.info();
    const int eff_hot_cap = engine.options().hot_cap;
    const int eff_spec_tree = engine.options().spec_tree;
    const int eff_spec_tokens = engine.options().spec_tokens;
    const int eff_spec_adaptive = engine.options().spec_adaptive;
    std::printf("CitrusMaxima P3a CLI: mode=%s kv_mode=%s chunk=%d profile=%d cuda_graph=%d expert_profile=%d drafter=%s tap_mode=%d spec_tree=%d spec_tokens=%d spec_adaptive=%d hot_cap=%d%s max_seq_len=%d dynamic_hot=%d elastic_kv=%d\n",
                hybrid_mode.c_str(), kv_mode.c_str(), chunk, profile ? 1 : 0, cuda_graph ? 1 : 0,
                info.expert_profile_loaded ? 1 : 0, drafter.c_str(), opts.tap_mode, eff_spec_tree,
                eff_spec_tokens, eff_spec_adaptive, eff_hot_cap,
                hot_cap_set ? " (explicit)" : " (auto)", opts.max_ctx_tokens, dynamic_hot,
                info.elastic_kv ? 1 : 0);
    std::printf("Load: schema=%.2fs wall=%.2fs tensors=%d hot=%d/%d/layer (%.2f%%) cold=%d/layer ctx=%d dense_spec=%s\n",
                info.schema_s, info.load_wall_s, info.total_tensors, info.hot_per_layer,
                Qwen4Config::kExperts,
                100.0 * double(info.hot_per_layer) / double(Qwen4Config::kExperts),
                info.cold_per_layer, info.ctx_tokens,
                info.dense_spec.empty() ? "4565" : info.dense_spec.c_str());
    std::printf("VRAM MiB: free_before=%.1f free_after_load=%.1f free_after_init=%.1f arenas=%.1f (hot=%.1f dense=%.1f kv=%.1f gdn_state=%.1f lm=%.1f)\n",
                double(info.free_before) / 1048576.0, double(info.free_after_load) / 1048576.0,
                double(info.free_after_init) / 1048576.0, double(info.arena_total) / 1048576.0,
                double(info.hot_arena) / 1048576.0, double(info.dense_arena) / 1048576.0,
                double(info.kv_arena) / 1048576.0, double(info.gdn_state) / 1048576.0,
                double(info.lm_arena) / 1048576.0);
    std::printf("Host: cold_int8=%.2f GiB pinned=%d RSS=%.2f GiB VmHWM=%.2f GiB init_wall=%.2fs\n",
                double(info.cold_host_bytes) / 1073741824.0, info.cold_pinned ? 1 : 0,
                double(info.rss_kb) / 1048576.0, double(info.hwm_kb) / 1048576.0, init_s);
    std::printf("Expert profile: loaded=%d path=%s\n", info.expert_profile_loaded ? 1 : 0,
                expert_profile_in.empty() ? "(none)" : expert_profile_in.c_str());
    if (info.elastic_kv) {
        std::printf("Elastic KV: enabled=1 initial_tokens=%d kv_init_mapped=%.1f MiB kv_full=%.1f MiB hot_floor=%d cold_cap=%d hot_mapped=%.1f MiB\n",
                    info.elastic_initial_tokens,
                    double(info.elastic_kv_initial_bytes) / 1048576.0,
                    double(info.elastic_kv_full_bytes) / 1048576.0,
                    info.elastic_hot_floor, info.elastic_cold_cap,
                    double(info.elastic_hot_mapped_bytes) / 1048576.0);
    }
    if (info.dflash2_loaded) {
        std::printf("DFlash2: loaded=1 load_s=%.3f vram=%.1f MiB host_pinned=%.1f MiB rollback=%.2f MiB\n",
                    info.dflash2_load_s, double(info.dflash2_vram_bytes) / 1048576.0,
                    double(info.dflash2_host_bytes) / 1048576.0,
                    double(info.spec_rollback_bytes) / 1048576.0);
    }
    if (info.mtp_loaded) {
        std::printf("MTP: loaded=1 steps=%d load_s=%.3f dense=%.2f MiB kv_mtp=%.2f MiB scratch=%.2f MiB engine_scratch=%.2f MiB host_int8=%.1f MiB\n",
                    info.mtp_steps, info.mtp_load_s,
                    double(info.mtp_dense_bytes) / 1048576.0,
                    double(info.mtp_kv_bytes) / 1048576.0,
                    double(info.mtp_scratch_bytes) / 1048576.0,
                    double(info.mtp_engine_scratch_bytes) / 1048576.0,
                    double(info.mtp_host_bytes) / 1048576.0);
    }
    if (cuda_graph) {
        std::printf("CUDA graph: requested=1 enabled=%d capture_ms=%.2f note=%s\n",
                    info.cuda_graph_enabled ? 1 : 0, info.graph_capture_ms,
                    info.cuda_graph_note.c_str());
    }
    std::fflush(stdout);

    std::ostringstream js;
    js << "{\n  \"engine\": \"CitrusMaxima\",\n  \"milestone\": \"P2c\",\n  \"action\": ";
    if (do_ppl) js << "\"ppl\"";
    else if (do_gen) js << "\"gen\"";
    else if (!batch_gen_path.empty()) js << "\"batch_gen\"";
    else js << "\"bench_t8\"";
    js << ",\n  \"environment\": {\n";
    char host[256] = {0};
    gethostname(host, sizeof(host) - 1);
    int dev = 0;
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, dev);
    int drv_ver = 0, rt_ver = 0;
    cudaDriverGetVersion(&drv_ver);
    cudaRuntimeGetVersion(&rt_ver);
    js << "    \"hostname\": \"" << host << "\",\n";
    js << "    \"cpu_model\": \"" << cpu_model_name() << "\",\n";
    js << "    \"cpu_no_turbo\": " << read_int_file("/sys/devices/system/cpu/intel_pstate/no_turbo") << ",\n";
    js << "    \"cpu_governor\": \"" << read_first_line("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") << "\",\n";
    js << "    \"gpu_name\": \"" << prop.name << "\",\n";
    js << "    \"gpu_sm\": \"sm_" << prop.major << prop.minor << "\",\n";
    js << "    \"gpu_sms\": " << prop.multiProcessorCount << ",\n";
    js << "    \"cuda_driver_version\": " << drv_ver << ",\n";
    js << "    \"cuda_runtime_version\": " << rt_ver << "\n";
    js << "  },\n  \"options\": {\"model_dir\":\"" << model_dir << "\",\"hybrid_mode\":\"" << hybrid_mode
       << "\",\"kv_mode\":\"" << kv_mode << "\",\"chunk\":" << chunk << ",\"profile\":" << (profile ? "true" : "false")
       << ",\"cuda_graph_requested\":" << (cuda_graph ? "true" : "false")
       << ",\"cuda_graph_enabled\":" << (info.cuda_graph_enabled ? "true" : "false")
       << ",\"cuda_graph_note\":\"" << info.cuda_graph_note << "\""
       << ",\"drafter\":\"" << drafter << "\",\"tap_mode\":" << opts.tap_mode
       << ",\"suffix_min_match\":" << opts.suffix_min_match
       << ",\"spec_tree\":" << eff_spec_tree << ",\"spec_tokens\":" << eff_spec_tokens
       << ",\"spec_adaptive\":" << eff_spec_adaptive
       << ",\"tree_pipeline\":" << (info.tree_pipeline ? "true" : "false")
       << ",\"max_seq_len\":" << opts.max_ctx_tokens << ",\"hot_cap\":" << eff_hot_cap
       << ",\"hot_cap_explicit\":" << (hot_cap_set ? "true" : "false")
       << ",\"dense_spec\":\"" << info.dense_spec << "\""
       << ",\"elastic_kv\":" << (info.elastic_kv ? "true" : "false")
       << ",\"elastic_initial_tokens\":" << info.elastic_initial_tokens
       << ",\"elastic_hot_floor\":" << info.elastic_hot_floor
       << ",\"elastic_cold_cap\":" << info.elastic_cold_cap
       << ",\"elastic_kv_initial_bytes\":" << info.elastic_kv_initial_bytes
       << ",\"elastic_kv_full_bytes\":" << info.elastic_kv_full_bytes
       << ",\"elastic_hot_mapped_bytes\":" << info.elastic_hot_mapped_bytes
       << ",\"dynamic_hot\":" << (dynamic_hot ? "true" : "false")
       << ",\"dynamic_hot_explicit\":" << (dynamic_hot_set ? "true" : "false")
       << ",\"elastic_kv\":" << (info.elastic_kv ? "true" : "false") << "},\n";
    js << "  \"load\": {\"schema_s\":" << jnum(info.schema_s) << ",\"wall_s\":" << jnum(info.load_wall_s)
       << ",\"init_wall_s\":" << jnum(init_s) << ",\"total_tensors\":" << info.total_tensors
       << ",\"hot_per_layer\":" << info.hot_per_layer << ",\"cold_per_layer\":" << info.cold_per_layer
       << ",\"ctx_tokens\":" << info.ctx_tokens << ",\"kv_mode\":\"" << info.kv_mode
       << "\",\"expert_profile_loaded\":"
       << (info.expert_profile_loaded ? "true" : "false")
       << ",\"cuda_graph_enabled\":" << (info.cuda_graph_enabled ? "true" : "false")
       << ",\"graph_capture_ms\":" << jnum(info.graph_capture_ms)
       << ",\"free_before\":" << info.free_before
       << ",\"free_after_load\":" << info.free_after_load << ",\"free_after_init\":" << info.free_after_init
       << ",\"total_vram\":" << info.total_vram << ",\"arena_total\":" << info.arena_total
       << ",\"dense_arena\":" << info.dense_arena << ",\"hot_arena\":" << info.hot_arena
       << ",\"kv_arena\":" << info.kv_arena << ",\"gdn_state\":" << info.gdn_state
       << ",\"lm_arena\":" << info.lm_arena << ",\"cold_host_bytes\":" << info.cold_host_bytes
       << ",\"cold_pinned\":" << (info.cold_pinned ? "true" : "false")
       << ",\"rss_kb\":" << info.rss_kb << ",\"hwm_kb\":" << info.hwm_kb
       << ",\"load_stats\":{\"plan_s\":" << jnum(info.load.plan_s)
       << ",\"alloc_s\":" << jnum(info.load.alloc_s)
       << ",\"dense_pack_s\":" << jnum(info.load.dense_pack_s)
       << ",\"dense_upload_s\":" << jnum(info.load.dense_upload_s)
       << ",\"lm_upload_s\":" << jnum(info.load.lm_upload_s)
       << ",\"hot_upload_s\":" << jnum(info.load.hot_upload_s)
       << ",\"cold_alloc_s\":" << jnum(info.load.cold_alloc_s)
       << ",\"cold_pack_s\":" << jnum(info.load.cold_pack_s) << "}"
       << ",\"dflash2_loaded\":" << (info.dflash2_loaded ? "true" : "false")
       << ",\"dflash2_load_s\":" << jnum(info.dflash2_load_s)
       << ",\"dflash2_vram_bytes\":" << info.dflash2_vram_bytes
       << ",\"dflash2_host_bytes\":" << info.dflash2_host_bytes
       << ",\"mtp_loaded\":" << (info.mtp_loaded ? "true" : "false")
       << ",\"mtp_steps\":" << info.mtp_steps
       << ",\"mtp_load_s\":" << jnum(info.mtp_load_s)
       << ",\"mtp_dense_bytes\":" << info.mtp_dense_bytes
       << ",\"mtp_kv_bytes\":" << info.mtp_kv_bytes
       << ",\"mtp_scratch_bytes\":" << info.mtp_scratch_bytes
       << ",\"mtp_engine_scratch_bytes\":" << info.mtp_engine_scratch_bytes
       << ",\"mtp_host_bytes\":" << info.mtp_host_bytes
       << ",\"spec_rollback_bytes\":" << info.spec_rollback_bytes
       << ",\"spec_tree\":" << info.spec_tree << ",\"spec_tokens\":" << info.spec_tokens
       << ",\"spec_adaptive\":" << info.spec_adaptive
       << ",\"tree_pipeline\":" << (info.tree_pipeline ? "true" : "false") << "},\n";

    int rc = 0;
    if (do_ppl) {
        if (tokens.empty()) {
            std::fprintf(stderr, "--ppl requires --tokens-file\n");
            return 1;
        }
        PplResult res;
        const auto t0 = std::chrono::steady_clock::now();
        if (!engine.run_ppl(tokens, window, stride, chunks, res, err)) {
            std::fprintf(stderr, "ppl failed: %s\n", err.c_str());
            return 1;
        }
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("PPL %.4f (mean NLL %.6f) over %d tokens (%zu chunks of %d, window=%d stride=%d) wall=%.1fs\n",
                    res.ppl, res.mean_nll, res.scored_total, res.chunks.size(), window, window,
                    stride, wall);
        std::printf("MoE hit rate: %.2f%% (%llu/%llu hot routes, cold %llu)\n", res.moe.hit_pct(),
                    (unsigned long long)res.moe.hot, (unsigned long long)res.moe.routes,
                    (unsigned long long)res.moe.cold);
        if (res.kld_ref) {
            std::printf("KLD-ref: mean_kld=%.8f p95_kld=%.6f p99_kld=%.6f max_kld=%.6f top1_match=%.2f%% (topk=%d n=%d)\n",
                        res.mean_kld, res.p95_kld, res.p99_kld, res.max_kld,
                        res.top1_match_pct, res.kld_topk, res.kld_scored);
        }
        for (size_t i = 0; i < res.dbg_pos.size(); ++i) {
            std::printf("  dbg[%zu] pos=%d target=%d argmax=%d nll=%.6f%s\n", i, res.dbg_pos[i],
                        int(res.dbg_target[i]), int(res.dbg_argmax[i]), double(res.dbg_nll[i]),
                        res.dbg_target[i] == res.dbg_argmax[i] ? " HIT" : "");
        }
        if (!expert_profile_path.empty()) {
            if (!engine.save_expert_freq(expert_profile_path, err)) {
                std::fprintf(stderr, "expert profile save failed: %s\n", err.c_str());
                return 1;
            }
            std::printf("Expert freq profile saved: %s (40x256 uint64 LE)\n",
                        expert_profile_path.c_str());
        }
        std::fflush(stdout);
        js << "  \"ppl\": {\"ppl\":" << jnum(res.ppl) << ",\"mean_nll\":" << jnum(res.mean_nll)
           << ",\"scored_tokens\":" << res.scored_total << ",\"wall_s\":" << jnum(wall)
           << ",\"window\":" << window << ",\"stride\":" << stride << ",\"chunks\":[";
        for (size_t i = 0; i < res.chunks.size(); ++i) {
            const auto& c = res.chunks[i];
            js << (i ? "," : "") << "{\"index\":" << c.index << ",\"scored\":" << c.scored
               << ",\"nll\":" << jnum(c.nll) << ",\"ppl\":" << jnum(c.ppl)
               << ",\"wall_s\":" << jnum(c.wall_s) << "}";
        }
        js << "],\"moe\":" << moe_stats_json(res.moe);
        if (res.kld_ref) {
            js << ",\"kld\":{\"mean_kld\":" << jnum(res.mean_kld)
               << ",\"p95_kld\":" << jnum(res.p95_kld)
               << ",\"p99_kld\":" << jnum(res.p99_kld)
               << ",\"max_kld\":" << jnum(res.max_kld)
               << ",\"top1_match_pct\":" << jnum(res.top1_match_pct)
               << ",\"top1_match_count\":" << res.top1_match_count
               << ",\"topk\":" << res.kld_topk
               << ",\"n_scored\":" << res.kld_scored << "}";
        }
        js << "}";
    } else if (do_gen) {
        std::vector<uint32_t> prompt = !ids.empty() ? ids : tokens;
        std::vector<q4::vision::PreparedVisionImage> prepared_images;
        q4::MultimodalInput mm;
        bool is_mm = false;
        q4::vision::VisionWeights vw;
        std::string vision_source;
        q4::server::Tokenizer tok;
        bool have_tok = false;
        std::string gen_text;
        if (prompt_mode || !image_paths.empty()) {
            if (!load_tokenizer_cli(tokenizer_arg, model_dir, tok, err)) {
                std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
                return 1;
            }
            have_tok = true;
            q4::server::Tokenizer::ChatMessage um;
            um.role = "user";
            for (size_t i = 0; i < image_paths.size(); ++i)
                um.content.push_back({"<|vision_start|><|image_pad|><|vision_end|>", true});
            std::string text = prompt_text;
            if (text.empty() && !image_paths.empty()) text = "Describe this image.";
            if (!text.empty()) um.content.push_back({text, false});
            q4::server::Tokenizer::ChatOptions co;
            co.add_generation_prompt = true;
            co.has_reasoning_effort = true;
            co.reasoning_effort = reasoning_effort;
            std::vector<q4::server::Tokenizer::ChatMessage> msgs{um};
            std::vector<uint32_t> chat_ids;
            if (!tok.build_chat_prompt(msgs, {}, co, chat_ids, err)) {
                std::fprintf(stderr, "chat prompt error: %s\n", err.c_str());
                return 1;
            }
            prompt = std::move(chat_ids);
            if (!image_paths.empty()) {
                if (!q4::vision::VisionWeights::load_auto(model_dir, mmproj_path, vw, err)) {
                    std::fprintf(stderr, "vision load failed: %s\n", err.c_str());
                    return 1;
                }
                vision_source = vw.source_path();
                double total_encode_ms = 0.0;
                q4::vision::VisionVramHooks vhooks;
                vhooks.ensure = [&engine](uint64_t needed, std::string& verr) -> bool {
                    return engine.ensure_vision_vram(needed, verr);
                };
                vhooks.release = [&engine](std::string& verr) -> bool {
                    return engine.release_vision_vram(verr);
                };
                for (const auto& ip : image_paths) {
                    q4::vision::PreparedVisionImage pi;
                    if (!q4::vision::encode_image_file(vw, ip, pi, err, &vhooks)) {
                        std::fprintf(stderr, "vision encode failed: %s\n", err.c_str());
                        return 1;
                    }
                    total_encode_ms += pi.encode_ms;
                    std::printf("VISION image=%s src=%dx%d resized=%dx%d grid=%dx%d tokens=%d "
                                "decode_ms=%.2f prep_ms=%.2f encode_ms=%.2f gpu_ms=%.2f "
                                "source=%s\n",
                                ip.c_str(), pi.src_width, pi.src_height, pi.width, pi.height,
                                pi.nx, pi.ny, pi.nx * pi.ny, pi.decode_ms, pi.prepare_ms,
                                pi.encode_ms, pi.gpu_ms, vw.source_path().c_str());
                    prepared_images.push_back(std::move(pi));
                }
                std::vector<uint32_t> expanded;
                if (!q4::vision::build_multimodal_prompt(prompt, prepared_images, expanded, mm,
                                                         err)) {
                    std::fprintf(stderr, "multimodal prompt error: %s\n", err.c_str());
                    return 1;
                }
                prompt = std::move(expanded);
                is_mm = true;
            }
        }
        if (prompt.empty()) {
            std::fprintf(stderr, "--gen requires --ids, --tokens-file, --prompt or --image\n");
            return 1;
        }
        GenResult res;
        const bool gen_ok = is_mm
                                ? engine.run_gen_mm(prompt, mm, gen_n, repeats, res, err, sampling)
                                : engine.run_gen(prompt, gen_n, repeats, res, err, sampling);
        if (!gen_ok) {
            std::fprintf(stderr, "gen failed: %s\n", err.c_str());
            return 1;
        }
        if (have_tok) {
            std::vector<uint32_t> txt_tokens;
            for (uint32_t t : res.tokens)
                if (t < uint32_t(Qwen4Config::kEosTokenId)) txt_tokens.push_back(t);
            gen_text = tok.decode(txt_tokens);
            std::printf("GEN_TEXT: %s\n", gen_text.c_str());
        }
        if (!out_ids.empty()) {
            if (!write_ids_file(out_ids, res.tokens, err)) {
                std::fprintf(stderr, "out-ids error: %s\n", err.c_str());
                return 1;
            }
        }
        std::printf("GEN prompt=%d gen=%d repeats=%d det_2x=%d first_diff=(rep %d idx %d)\n",
                    res.prompt_tokens, res.gen_tokens, res.repeats, res.det_2x ? 1 : 0,
                    res.first_diff_repeat, res.first_diff_index);
        std::printf("Prefill: %.3f s (%.1f tok/s), TTFT=%.3f s | Decode: %.3f ms/tok (%.2f tok/s) over %d steps (%.3f s)\n",
                    res.prefill_layers_s, res.prefill_tok_s, res.ttft_s, res.decode_ms_per_tok,
                    res.decode_tok_s, std::max(0, res.gen_tokens - 1), res.decode_s);
        if (res.sampling_calls > 0) {
            std::printf("Sampling: calls=%lld total=%.3f ms ms_per_call=%.3f\n",
                        (long long)res.sampling_calls, res.sampling_ms,
                        res.sampling_ms / double(res.sampling_calls));
        }
        std::printf("MoE hit rate: %.2f%% (%llu/%llu hot, cold %llu)\n", res.moe.hit_pct(),
                    (unsigned long long)res.moe.hot, (unsigned long long)res.moe.routes,
                    (unsigned long long)res.moe.cold);
        std::printf("Dynamic hot: enabled=%d dynamic_swaps_prefill=%llu dynamic_swaps_decode=%llu swap_ms=%.2f swap_ms_prefill=%.2f swap_ms_decode=%.2f hot_hit_rate=%.2f%% decode_hot_hit_rate=%.2f%% committed_hot_hit_rate=%.2f%% committed_tokens=%llu\n",
                    res.dynamic_enabled ? 1 : 0,
                    (unsigned long long)res.dynamic_swaps_prefill,
                    (unsigned long long)res.dynamic_swaps_decode, res.dynamic_swap_ms,
                    res.dynamic_swap_ms_prefill, res.dynamic_swap_ms_decode,
                    res.dynamic_hot_hit_rate, res.dynamic_decode_hot_hit_rate,
                    res.dynamic_committed_hot_hit_rate,
                    (unsigned long long)res.dynamic_committed_tokens);
        if (res.spec_active) {
            const double inv_r = res.spec_rounds > 0 ? 1.0 / double(res.spec_rounds) : 0.0;
            const double mean_acc = res.spec_rounds > 0
                                        ? double(res.spec_accepted_drafts) / double(res.spec_rounds)
                                        : 0.0;
            std::printf("Spec: rounds=%lld tokens=%lld mean_accept=%.3f suffix_rounds=%lld suffix_tokens=%lld hot=%.2f%% adaptive=%d t1_rounds=%lld t2_rounds=%lld t3_rounds=%lld t4_rounds=%lld t8_rounds=%lld\n",
                        (long long)res.spec_rounds, (long long)res.spec_produced_tokens, mean_acc,
                        (long long)res.spec_suffix_rounds, (long long)res.spec_suffix_tokens,
                        res.moe.hit_pct(), res.spec_adaptive,
                        (long long)res.spec_t1_rounds, (long long)res.spec_t2_rounds,
                        (long long)res.spec_t3_rounds, (long long)res.spec_t4_rounds,
                        (long long)res.spec_t8_rounds);
            std::printf("Spec ms: draft=%.3f (fwd=%.3f selector=%.3f gpu=%.3f) snap=%.3f verify=%.3f rollback=%.3f project=%.3f per-round totals; sums draft=%.2f verify=%.2f rollback=%.2f\n",
                        res.spec_draft_ms * inv_r, res.spec_draft_fwd_ms * inv_r,
                        res.spec_selector_ms * inv_r, res.spec_selector_gpu_ms * inv_r,
                        res.spec_snapshot_ms * inv_r, res.spec_verify_ms * inv_r,
                        res.spec_rollback_ms * inv_r, res.spec_project_ms * inv_r,
                        res.spec_draft_ms, res.spec_verify_ms, res.spec_rollback_ms);
            const double tr = res.spec_tree_rounds > 0 ? double(res.spec_tree_rounds) : 0.0;
            std::printf("Spec tree: spec_tree=%d spec_tokens=%d tree_rounds=%lld branch_rounds=%lld avg_nodes=%.2f avg_branch=%.2f suffix_chain_rounds=%lld suffix_chain_tokens=%lld\n",
                        res.spec_tree, res.spec_tokens, (long long)res.spec_tree_rounds,
                        (long long)res.spec_tree_branch_rounds,
                        tr > 0 ? double(res.spec_tree_nodes_sum) / tr : 0.0,
                        tr > 0 ? double(res.spec_tree_branch_sum) / tr : 0.0,
                        (long long)res.spec_suffix_rounds,
                        (long long)res.spec_suffix_tokens);
        }
        if (res.mtp_rounds > 0) {
            const double p1 = res.mtp_rounds > 0
                                  ? 100.0 * double(res.mtp_p1_hits) / double(res.mtp_rounds)
                                  : 0.0;
            const double apr = res.mtp_rounds > 0
                                   ? double(res.mtp_accepted_drafts) / double(res.mtp_rounds)
                                   : 0.0;
            std::printf("MTP decode: steps=%d rounds=%lld p1_hits=%lld p1_acc=%.2f%% acc_per_round=%.3f draft_ms=%.3f refresh_ms=%.3f verify_ms=%.3f (per round)\n",
                        res.mtp_steps, (long long)res.mtp_rounds,
                        (long long)res.mtp_p1_hits, p1, apr,
                        res.mtp_rounds > 0 ? res.mtp_draft_ms / double(res.mtp_rounds) : 0.0,
                        res.mtp_rounds > 0 ? res.mtp_refresh_ms / double(res.mtp_rounds) : 0.0,
                        res.mtp_rounds > 0 ? res.mtp_verify_ms / double(res.mtp_rounds) : 0.0);
        }
        if (res.profile_valid) {
            if (res.spec_active) {
                const char* lbl = res.spec_adaptive
                                      ? "T=4/T=8 adaptive spec verify profile (per round)"
                                      : (res.spec_tokens == 4
                                             ? "T=4 spec verify profile (per round)"
                                             : "T=8 spec verify profile (per round)");
                print_family_table(lbl, res.profile);
            } else {
                print_family_table("T=1 decode profile (per token)", res.profile);
            }
        }
        std::fflush(stdout);
        js << "  \"gen\": {\"prompt_tokens\":" << res.prompt_tokens << ",\"gen_tokens\":" << res.gen_tokens
           << ",\"repeats\":" << res.repeats << ",\"det_2x\":" << (res.det_2x ? "true" : "false")
           << ",\"first_diff_repeat\":" << res.first_diff_repeat
           << ",\"first_diff_index\":" << res.first_diff_index
           << ",\"prefill_layers_s\":" << jnum(res.prefill_layers_s)
           << ",\"prefill_tok_s\":" << jnum(res.prefill_tok_s)
           << ",\"ttft_s\":" << jnum(res.ttft_s)
           << ",\"decode_s\":" << jnum(res.decode_s)
           << ",\"decode_ms_per_tok\":" << jnum(res.decode_ms_per_tok)
           << ",\"decode_tok_s\":" << jnum(res.decode_tok_s)
           << ",\"tokens\":[";
        for (size_t i = 0; i < res.tokens.size(); ++i) js << (i ? "," : "") << res.tokens[i];
        js << "],\"moe\":" << moe_stats_json(res.moe);
        js << ",\"dynamic\":{\"enabled\":" << (res.dynamic_enabled ? "true" : "false")
           << ",\"dynamic_swaps_prefill\":" << res.dynamic_swaps_prefill
           << ",\"dynamic_swaps_decode\":" << res.dynamic_swaps_decode
           << ",\"swap_ms\":" << jnum(res.dynamic_swap_ms)
           << ",\"swap_ms_prefill\":" << jnum(res.dynamic_swap_ms_prefill)
           << ",\"swap_ms_decode\":" << jnum(res.dynamic_swap_ms_decode)
           << ",\"restore_ms\":" << jnum(res.dynamic_restore_ms)
           << ",\"committed_tokens\":" << res.dynamic_committed_tokens
           << ",\"hot_hit_rate\":" << jnum(res.dynamic_hot_hit_rate)
           << ",\"decode_hot_hit_rate\":" << jnum(res.dynamic_decode_hot_hit_rate)
           << ",\"committed_hot_hit_rate\":" << jnum(res.dynamic_committed_hot_hit_rate)
           << "}";
        if (res.spec_active) {
            const double tr = res.spec_tree_rounds > 0 ? double(res.spec_tree_rounds) : 0.0;
            js << ",\"spec\":{\"spec_tree\":" << res.spec_tree
               << ",\"spec_tokens\":" << res.spec_tokens
               << ",\"spec_adaptive\":" << res.spec_adaptive
               << ",\"t1_rounds\":" << res.spec_t1_rounds
               << ",\"t2_rounds\":" << res.spec_t2_rounds
               << ",\"t3_rounds\":" << res.spec_t3_rounds
               << ",\"t4_rounds\":" << res.spec_t4_rounds
               << ",\"t8_rounds\":" << res.spec_t8_rounds
               << ",\"rounds\":" << res.spec_rounds
               << ",\"accepted_drafts\":" << res.spec_accepted_drafts
               << ",\"produced_tokens\":" << res.spec_produced_tokens
               << ",\"mean_accept\":" << jnum(res.spec_rounds > 0 ? double(res.spec_accepted_drafts) / double(res.spec_rounds) : 0.0)
               << ",\"accept_hist\":[";
            for (size_t i = 0; i < res.spec_accept_hist.size(); ++i)
                js << (i ? "," : "") << res.spec_accept_hist[i];
            js << "],\"suffix_rounds\":" << res.spec_suffix_rounds
               << ",\"suffix_tokens\":" << res.spec_suffix_tokens
               << ",\"tree_rounds\":" << res.spec_tree_rounds
               << ",\"tree_branch_rounds\":" << res.spec_tree_branch_rounds
               << ",\"tree_avg_nodes\":" << jnum(tr > 0 ? double(res.spec_tree_nodes_sum) / tr : 0.0)
               << ",\"tree_avg_branch\":" << jnum(tr > 0 ? double(res.spec_tree_branch_sum) / tr : 0.0)
               << ",\"draft_ms\":" << jnum(res.spec_draft_ms)
               << ",\"draft_fwd_ms\":" << jnum(res.spec_draft_fwd_ms)
               << ",\"selector_ms\":" << jnum(res.spec_selector_ms)
               << ",\"selector_gpu_ms\":" << jnum(res.spec_selector_gpu_ms)
               << ",\"snapshot_ms\":" << jnum(res.spec_snapshot_ms)
               << ",\"verify_ms\":" << jnum(res.spec_verify_ms)
               << ",\"rollback_ms\":" << jnum(res.spec_rollback_ms)
               << ",\"project_ms\":" << jnum(res.spec_project_ms)
               << ",\"hot_hit_pct\":" << jnum(res.moe.hit_pct()) << "}";
        }
        if (res.mtp_rounds > 0) {
            js << ",\"mtp\":{\"steps\":" << res.mtp_steps
               << ",\"rounds\":" << res.mtp_rounds
               << ",\"p1_hits\":" << res.mtp_p1_hits
               << ",\"p1_acc\":" << jnum(res.mtp_rounds > 0 ? 100.0 * double(res.mtp_p1_hits) / double(res.mtp_rounds) : 0.0)
               << ",\"accepted_drafts\":" << res.mtp_accepted_drafts
               << ",\"acc_per_round\":" << jnum(res.mtp_rounds > 0 ? double(res.mtp_accepted_drafts) / double(res.mtp_rounds) : 0.0)
               << ",\"draft_ms\":" << jnum(res.mtp_draft_ms)
               << ",\"refresh_ms\":" << jnum(res.mtp_refresh_ms)
               << ",\"verify_ms\":" << jnum(res.mtp_verify_ms) << "}";
        }
        if (res.profile_valid) js << ",\"profile\":" << family_json(res.profile);
        if (is_mm) {
            js << ",\"vision\":{\"source\":\"" << json_escape(vision_source)
               << "\",\"images\":[";
            for (size_t i = 0; i < prepared_images.size(); ++i) {
                const auto& pi = prepared_images[i];
                js << (i ? "," : "") << "{\"path\":\""
                   << json_escape(image_paths[i]) << "\",\"src_width\":" << pi.src_width
                   << ",\"src_height\":" << pi.src_height << ",\"width\":" << pi.width
                   << ",\"height\":" << pi.height << ",\"nx\":" << pi.nx
                   << ",\"ny\":" << pi.ny << ",\"n_tokens\":" << pi.nx * pi.ny
                   << ",\"decode_ms\":" << jnum(pi.decode_ms)
                   << ",\"prepare_ms\":" << jnum(pi.prepare_ms)
                   << ",\"encode_ms\":" << jnum(pi.encode_ms)
                   << ",\"gpu_ms\":" << jnum(pi.gpu_ms) << "}";
            }
            js << "]}";
        }
        if (have_tok) js << ",\"gen_text\":\"" << json_escape(gen_text) << "\"";
        js << "}";
    } else if (!batch_gen_path.empty()) {
        std::ifstream tsv(batch_gen_path);
        if (!tsv) {
            std::fprintf(stderr, "cannot open --batch-gen: %s\n", batch_gen_path.c_str());
            return 1;
        }
        std::ofstream bout(batch_out_path, std::ios::trunc);
        if (!bout) {
            std::fprintf(stderr, "cannot open --batch-out: %s\n", batch_out_path.c_str());
            return 1;
        }
        std::string line;
        int entries = 0;
        while (std::getline(tsv, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' ||
                                     line.back() == ' ' || line.back() == '\t'))
                line.pop_back();
            if (line.empty()) continue;
            const size_t t1 = line.find('\t');
            const size_t t2 = t1 == std::string::npos ? std::string::npos : line.find('\t', t1 + 1);
            if (t1 == std::string::npos || t2 == std::string::npos) {
                std::fprintf(stderr, "--batch-gen line %d: expected id<TAB>max_tokens<TAB>prompt_u32_path\n",
                             entries + 1);
                return 1;
            }
            const std::string id = line.substr(0, t1);
            const int max_tokens = std::atoi(line.substr(t1 + 1, t2 - t1 - 1).c_str());
            const std::string prompt_path = line.substr(t2 + 1);
            if (id.empty() || max_tokens < 1 || prompt_path.empty()) {
                std::fprintf(stderr, "--batch-gen line %d: invalid id/max_tokens/path\n", entries + 1);
                return 1;
            }
            std::vector<uint32_t> prompt;
            if (!load_tokens_file(prompt_path, prompt, err)) {
                std::fprintf(stderr, "--batch-gen %s: %s\n", id.c_str(), err.c_str());
                return 1;
            }
            // run_gen resets KV/GDN/PLE state per call (same as the repeats loop).
            GenResult gr;
            if (!engine.run_gen(prompt, max_tokens, 1, gr, err, sampling)) {
                std::fprintf(stderr, "--batch-gen %s: gen failed: %s\n", id.c_str(), err.c_str());
                return 1;
            }
            std::string jid;
            for (char c : id) {
                if (c == '"' || c == '\\') { jid += '\\'; jid += c; }
                else if ((unsigned char)c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04x", (unsigned char)c);
                    jid += b;
                } else jid += c;
            }
            bout << "{\"id\":\"" << jid << "\",\"prompt_tokens\":" << gr.prompt_tokens
                 << ",\"gen_tokens\":" << gr.gen_tokens
                 << ",\"prefill_tok_s\":" << jnum(gr.prefill_tok_s)
                 << ",\"decode_tok_s\":" << jnum(gr.decode_tok_s)
                 << ",\"moe\":" << moe_stats_json(gr.moe) << ",\"tokens\":[";
            for (size_t i = 0; i < gr.tokens.size(); ++i) bout << (i ? "," : "") << gr.tokens[i];
            bout << "]}\n";
            bout.flush();
            if (!bout) {
                std::fprintf(stderr, "--batch-gen write failed: %s\n", batch_out_path.c_str());
                return 1;
            }
            ++entries;
            std::printf("BATCH[%d] id=%s prompt=%d gen=%d prefill_tok_s=%.2f decode_tok_s=%.2f\n",
                        entries, id.c_str(), gr.prompt_tokens, gr.gen_tokens, gr.prefill_tok_s,
                        gr.decode_tok_s);
            std::fflush(stdout);
        }
        std::printf("BATCH_SUMMARY entries=%d out=%s\n", entries, batch_out_path.c_str());
        std::fflush(stdout);
        js << "  \"batch_gen\": {\"entries\":" << entries << ",\"out\":\"" << batch_out_path << "\"}";
    } else if (do_t8) {
        std::vector<uint32_t> seq = !tokens.empty() ? tokens : ids;
        if (seq.size() < size_t(context_tokens) + 8) {
            std::fprintf(stderr, "--bench-t8 needs >= context+8 tokens (got %zu)\n", seq.size());
            return 1;
        }
        BenchT8Result res;
        if (!engine.run_bench_t8(seq, context_tokens, rounds, res, err)) {
            std::fprintf(stderr, "bench-t8 failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("BENCH T=8 ctx=%d rounds=%d: mean=%.3f ms min=%.3f p50=%.3f max=%.3f ms/round (%.3f ms/tok) context_prefill=%.3f s\n",
                    res.context_tokens, res.rounds, res.mean_ms, res.min_ms, res.p50_ms, res.max_ms,
                    res.ms_per_tok, res.context_prefill_s);
        std::printf("MoE hit rate: %.2f%% (%llu/%llu hot, cold %llu)\n", res.moe.hit_pct(),
                    (unsigned long long)res.moe.hot, (unsigned long long)res.moe.routes,
                    (unsigned long long)res.moe.cold);
        if (res.profile_valid) print_family_table("T=8 round profile (per round)", res.profile);
        std::fflush(stdout);
        js << "  \"bench_t8\": {\"context_tokens\":" << res.context_tokens << ",\"rounds\":" << res.rounds
           << ",\"context_prefill_s\":" << jnum(res.context_prefill_s)
           << ",\"mean_ms\":" << jnum(res.mean_ms) << ",\"min_ms\":" << jnum(res.min_ms)
           << ",\"p50_ms\":" << jnum(res.p50_ms) << ",\"max_ms\":" << jnum(res.max_ms)
           << ",\"ms_per_tok\":" << jnum(res.ms_per_tok)
           << ",\"moe\":" << moe_stats_json(res.moe);
        if (res.profile_valid) js << ",\"profile\":" << family_json(res.profile);
        js << "}";
    }
    js << "\n}\n";
    if (!json_path.empty()) {
        std::ofstream out(json_path);
        if (!out) {
            std::fprintf(stderr, "cannot write json: %s\n", json_path.c_str());
            rc = 1;
        } else {
            out << js.str();
            out.close();
            std::printf("JSON written: %s\n", json_path.c_str());
        }
    }
    engine.shutdown();
    return rc;
}
