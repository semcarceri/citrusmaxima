// Muse Glimmer 1.5 loader + all-15 quantizer + tokenizer validation test.
// Checks: main GGUF 731 tensors / 42 KV keys with 16-byte data alignment;
// DFlash GGUF 81 tensors / 44 KV keys and 1-indexed target_layers; CPU vs GPU
// dequantization across all 15 ggml types present in the main GGUF
// (max_abs < 1e-6, 0 NaN/Inf); optional oracle tokenizer parity against
// llama.cpp b13735 token files.
#include "mg/mg_model.h"
#include "mg/mg_quant.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace mg {
struct MgDequantCheck {
    double max_abs = 0.0;
    int nan_inf = 0;
    int elems = 0;
};
bool mg_gpu_dequant_check(const uint8_t* host_src, uint32_t type, int64_t elems,
                          MgDequantCheck& out, std::string& err);
}  // namespace mg

namespace {

int g_failures = 0;

void check(bool cond, const std::string& label) {
    std::printf("%s %s\n", cond ? "PASS" : "FAIL", label.c_str());
    if (!cond) ++g_failures;
}

std::vector<uint32_t> read_u32_file(const std::string& path) {
    std::vector<uint32_t> v;
    std::ifstream f(path, std::ios::binary);
    if (!f) return v;
    f.seekg(0, std::ios::end);
    const std::streamoff n = f.tellg();
    f.seekg(0);
    v.resize(size_t(n) / 4);
    f.read(reinterpret_cast<char*>(v.data()), n);
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_path;
    std::string dflash_path;
    std::string oracle_dir;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--dflash" && i + 1 < argc) dflash_path = argv[++i];
        else if (a == "--oracle-dir" && i + 1 < argc) oracle_dir = argv[++i];
        else {
            std::fprintf(stderr, "usage: %s --model <gguf> [--dflash <gguf>] [--oracle-dir dir]\n",
                         argv[0]);
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "error: --model required\n");
        return 2;
    }

    mg::MgModel model;
    std::string err;
    check(model.open_main(model_path, err), "open_main: " + err);
    if (g_failures) return 1;

    const auto& st = model.stats();
    std::printf("main: tensors=%d kvs=%d payload=%llu token_embd=%llu gpu_weights=%llu\n",
                st.main_tensors, st.main_kvs, (unsigned long long)st.main_payload_bytes,
                (unsigned long long)st.token_embd_bytes,
                (unsigned long long)st.gpu_weight_bytes);
    std::printf("main: header_end=%llu data_base=%llu (align=%u)\n",
                (unsigned long long)st.main_header_end,
                (unsigned long long)st.main_data_base, model.file().alignment());
    check(st.main_tensors == 731 && st.main_kvs == 42, "main 731 tensors / 42 KV keys");
    check(st.main_header_end == 13124088ull && st.main_data_base == 13124096ull,
          "main align16 data base (13,124,096)");
    check(st.main_payload_bytes == 12614650880ull, "main payload 12,614,650,880 B");
    check(st.token_embd_bytes == 2689662976ull, "token_embd host BF16 2,689,662,976 B");
    check(st.gpu_weight_bytes == 9924987904ull, "GPU main weights 9,924,987,904 B");

    // Expected type histogram from the blueprint (measured).
    struct TypeCount { uint32_t t; int n; };
    const TypeCount expected[] = {
        {mg::T_F32, 313}, {mg::T_Q8_0, 104}, {mg::T_Q2_K, 23}, {mg::T_Q3_K, 30},
        {mg::T_Q4_K, 4}, {mg::T_IQ2_XXS, 19}, {mg::T_IQ2_XS, 22}, {mg::T_IQ3_XXS, 61},
        {mg::T_IQ1_S, 11}, {mg::T_IQ3_S, 65}, {mg::T_IQ2_S, 48}, {mg::T_IQ4_XS, 9},
        {mg::T_IQ1_M, 13}, {mg::T_BF16, 1}, {mg::T_Q2_0, 8},
    };
    bool types_ok = true;
    for (const auto& e : expected) {
        auto it = st.main_type_counts.find(e.t);
        const int got = it == st.main_type_counts.end() ? 0 : it->second;
        if (got != e.n) {
            std::printf("FAIL type %s(%u): got %d expected %d\n", mg::type_name(e.t), e.t, got,
                        e.n);
            types_ok = false;
            ++g_failures;
        }
    }
    check(types_ok, "all 15 ggml types present with measured counts");

    // Norm audit.
    const auto& aud = model.norm_audit();
    std::printf("audit: q_norm mean=%.6f const=%d k_norm mean=%.6f const=%d "
                "output_norm mean=%.6f [%.4f, %.4f]\n",
                aud.q_norm_mean, int(aud.q_norm_const), aud.k_norm_mean,
                int(aud.k_norm_const), aud.output_norm_mean, aud.output_norm_min,
                aud.output_norm_max);
    std::printf("audit: attn_norm mean=%.5f ffn_norm mean=%.5f post_attn_norm mean=%.5f "
                "post_ffw_norm mean=%.5f\n",
                aud.attn_norm_mean, aud.ffn_norm_mean, aud.post_attn_norm_mean,
                aud.post_ffn_norm_mean);
    check(aud.q_norm_const && std::fabs(aud.q_norm_mean - 3.87f) < 1e-4f,
          "attn_q_norm constant 3.87 across all layers");
    check(aud.k_norm_const && std::fabs(aud.k_norm_mean - 1.0f) < 1e-4f,
          "attn_k_norm constant 1.0 across all layers");
    check(std::fabs(aud.attn_norm_mean - 1.12076f) < 5e-3f &&
              std::fabs(aud.output_norm_mean + 0.011208f) < 5e-3f,
          "centered (1+w) per-layer norms / direct w output_norm statistics");

    // Tokenizer metadata.
    const mg::MgTokenizer& tok = model.tokenizer();
    check(tok.loaded() && tok.vocab_size() == 202048, "tokenizer loaded 202,048 tokens");
    check(tok.bos_id() == 200000 && tok.eos_id() == 200001 && tok.eot_id() == 200008 &&
              tok.pad_id() == 200018,
          "special ids bos/eos/eot/pad");
    check(tok.is_special(200000) && tok.is_special(200022) && tok.is_special(200023) &&
              tok.is_special(200092),
          "control tokens include <|start|> <|message|> <|patch|>");
    check(tok.chat_template().size() == 17034, "chat_template 17,034 B");
    {
        const std::vector<uint32_t> ids = tok.tokenize("Hello, world!", true, true);
        const std::string back = tok.detokenize(ids, false, true);
        std::printf("tokenizer round-trip: ids=%zu text='%s'\n", ids.size(), back.c_str());
        check(!ids.empty() && ids[0] == 200000 && back == "Hello, world!",
              "tokenizer BOS + round-trip 'Hello, world!'");
    }

    // Oracle tokenizer parity (optional).
    if (!oracle_dir.empty()) {
        struct Case {
            const char* text;
            const char* toks;
        };
        const Case cases[] = {
            {"prose_slice.txt", "prose_slice.tokens.u32"},
            {"prose_4k.txt", "prose_4k.tokens.u32"},
            {"code_4k.txt", "code_4k.tokens.u32"},
            {"prompt64_prose.txt", "prompt64_prose.tokens.u32"},
        };
        for (const auto& c : cases) {
            std::ifstream tf(oracle_dir + "/" + c.text, std::ios::binary);
            if (!tf) continue;
            std::string text((std::istreambuf_iterator<char>(tf)),
                             std::istreambuf_iterator<char>());
            const auto want = read_u32_file(oracle_dir + "/" + c.toks);
            if (want.empty()) continue;
            {
                // llama-tokenize preserves trailing bytes as-is; prompt files
                // are raw text with no trailing newline issue.
                const auto got = tok.tokenize(text, true, true);
                size_t mismatch = got.size() == want.size() ? got.size() : 0;
                if (got.size() == want.size()) {
                    for (size_t i = 0; i < got.size(); ++i) {
                        if (got[i] != want[i]) {
                            mismatch = i;
                            break;
                        }
                    }
                }
                const bool ok = got.size() == want.size() && mismatch == want.size();
                std::printf("tokenizer %s: got=%zu want=%zu %s", c.text, got.size(),
                            want.size(),
                            ok ? "MATCH" : ("MISMATCH@" + std::to_string(mismatch)).c_str());
                if (!ok && mismatch < got.size() && mismatch < want.size()) {
                    std::printf(" got[%zu]=%u want=%u", mismatch, got[mismatch],
                                want[mismatch]);
                }
                std::printf("\n");
                check(ok, std::string("tokenizer parity ") + c.text);
            }
        }
    }

    // DFlash validation.
    if (!dflash_path.empty()) {
        check(model.open_dflash(dflash_path, err), "open_dflash: " + err);
        if (g_failures == 0) {
            const auto& dst = model.stats();
            std::printf("dflash: tensors=%d kvs=%d payload=%llu header_end=%llu "
                        "data_base=%llu\n",
                        dst.dflash_tensors, dst.dflash_kvs,
                        (unsigned long long)dst.dflash_payload_bytes,
                        (unsigned long long)dst.dflash_header_end,
                        (unsigned long long)dst.dflash_data_base);
            check(dst.dflash_tensors == 81 && dst.dflash_kvs == 44,
                  "dflash 81 tensors / 44 KV keys");
            check(dst.dflash_header_end == 13086715ull &&
                      dst.dflash_data_base == 13086720ull,
                  "dflash align16 data base (13,086,720)");
            check(dst.dflash_payload_bytes == 1870902272ull,
                  "dflash payload 1,870,902,272 B");
            auto dcount = [&](uint32_t tt) {
                auto it = dst.dflash_type_counts.find(tt);
                return it == dst.dflash_type_counts.end() ? 0 : it->second;
            };
            check(dcount(mg::T_Q4_K) == 36 && dcount(mg::T_BF16) == 13 &&
                      dcount(mg::T_F32) == 32,
                  "dflash type counts Q4_K=36 BF16=13 F32=32");
            const auto& dc = model.dflash_cfg();
            bool tl_ok = dc.target_layers_ok;
            std::printf("dflash target_layers 1-indexed=%d,%d,%d,%d,%d -> 0-indexed=%d,%d,%d,%d,%d\n",
                        dc.target_layers_from_gguf[0], dc.target_layers_from_gguf[1],
                        dc.target_layers_from_gguf[2], dc.target_layers_from_gguf[3],
                        dc.target_layers_from_gguf[4], dc.target_layers_zero[0],
                        dc.target_layers_zero[1], dc.target_layers_zero[2],
                        dc.target_layers_zero[3], dc.target_layers_zero[4]);
            check(tl_ok, "dflash target_layers 1-indexed -> [1,13,25,37,49]");
        }
    }

    // CPU vs GPU dequantization across all 15 types using real tensors.
    {
        struct Done { uint32_t type; };
        std::vector<uint32_t> tested_types;
        double overall_max = 0.0;
        int total_nan = 0;
        int total_tensors = 0;
        const auto& tensors = model.file().tensors();
        for (const auto& t : tensors) {
            bool already = false;
            for (uint32_t tt : tested_types) {
                if (tt == t.type) {
                    already = true;
                    break;
                }
            }
            if (already) continue;
            // Test first 8192 elements (multiple of every block size).
            const int64_t elems = int64_t(std::min<uint64_t>(t.elems(), 8192));
            const int64_t be = int64_t(mg::type_block_elems(t.type));
            const int64_t n = (elems / be) * be;
            if (n <= 0) continue;
            std::vector<float> cpu(static_cast<size_t>(n));
            mg::dequant_row(t.type, t.data, n, cpu.data());
            int cpu_bad = 0;
            for (float v : cpu) if (!std::isfinite(v)) ++cpu_bad;
            mg::MgDequantCheck gc;
            if (!mg::mg_gpu_dequant_check(t.data, t.type, n, gc, err)) {
                check(false, "gpu dequant: " + err);
                break;
            }
            std::printf("dequant %-8s(%2u) tensor=%-32s n=%lld max_abs=%.3e nan_inf=%d\n",
                        mg::type_name(t.type), t.type, t.name.c_str(), (long long)n,
                        gc.max_abs, gc.nan_inf + cpu_bad);
            check(gc.max_abs < 1e-6 && gc.nan_inf == 0 && cpu_bad == 0,
                  std::string("CPU/GPU dequant ") + mg::type_name(t.type));
            overall_max = std::max(overall_max, gc.max_abs);
            total_nan += gc.nan_inf + cpu_bad;
            ++total_tensors;
            tested_types.push_back(t.type);
        }
        std::printf("dequant coverage: %d types / 15, max_abs=%.3e, nan_inf=%d\n",
                    total_tensors, overall_max, total_nan);
        check(total_tensors == 15 && overall_max < 1e-6 && total_nan == 0,
              "all 15 ggml types CPU==GPU dequant exact");
    }

    std::printf("MG_LOADER_TEST: %s (failures=%d)\n", g_failures == 0 ? "PASS" : "FAIL",
                g_failures);
    return g_failures == 0 ? 0 : 1;
}
