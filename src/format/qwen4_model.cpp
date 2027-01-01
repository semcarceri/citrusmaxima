#include "format/qwen4_model.h"
#include "format/dense_pack_host.h"
#include "kernels/cuda/qsa.h"

#include "common/cpu_dispatch.h"

#include <immintrin.h>

#include "common/half.h"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <sstream>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>
#if defined(__linux__)
#include <sys/mman.h>
#endif

// Phase 8B (O1): defined by moe_gguf.cu (weak so citrus_host-only test targets
// that do not link moe_gguf.cu still link; GGUF models loaded there stay raw).
extern "C" uint32_t q4_moe_gguf_repack_hot_launch(
    uint8_t*, uint8_t*, uint8_t*, uint32_t, uint32_t, uint32_t, uint64_t, uint64_t,
    uint64_t, int, cudaStream_t) __attribute__((weak));

namespace q4 {
namespace {

bool expect_dtype(const TensorView& tv, const char* dt, std::string& err) {
    if (tv.dtype != dt) {
        err = tv.name + ": expected dtype " + dt + ", got " + tv.dtype;
        return false;
    }
    return true;
}

bool expect_shape(const TensorView& tv, std::initializer_list<int64_t> s, std::string& err) {
    if (tv.shape.size() != s.size()) {
        std::ostringstream o;
        o << tv.name << ": expected shape [";
        bool first = true;
        for (int64_t d : s) { o << (first ? "" : ",") << d; first = false; }
        o << "]";
        err = o.str();
        return false;
    }
    size_t i = 0;
    for (int64_t d : s) {
        if (tv.shape[i] != d) {
            std::ostringstream o;
            o << tv.name << ": shape mismatch at dim " << i << " expected " << d << " got " << tv.shape[i];
            err = o.str();
            return false;
        }
        ++i;
    }
    return true;
}

template <typename Lookup>
const TensorView* req_from(const Lookup& find, const std::string& name, std::string& err) {
    const TensorView* tv = find(name);
    if (!tv) {
        err = "missing tensor: " + name;
        return nullptr;
    }
    return tv;
}

const TensorView* req(const SafetensorsCollection& ck, const std::string& name, std::string& err) {
    return req_from([&](const std::string& n) { return ck.find(n); }, name, err);
}

template <typename Lookup>
bool load_exl3_mask_lk(const Lookup& find, const std::string& prefix,
                       int64_t exp_I, int64_t exp_O, uint32_t bits_mask, Exl3MatrixHost& m,
                       std::string& err) {
    const TensorView* tv_t = req_from(find, prefix + ".trellis", err);
    if (!tv_t) return false;
    const TensorView* tv_u = req_from(find, prefix + ".suh", err);
    if (!tv_u) return false;
    const TensorView* tv_v = req_from(find, prefix + ".svh", err);
    if (!tv_v) return false;
    const TensorView* tv_m = req_from(find, prefix + ".mul1", err);
    if (!tv_m) return false;
    if (!expect_dtype(*tv_t, "I16", err) || !expect_dtype(*tv_u, "F16", err) ||
        !expect_dtype(*tv_v, "F16", err) || !expect_dtype(*tv_m, "I32", err)) return false;
    if (tv_t->shape.size() != 3) {
        err = tv_t->name + ": trellis must be 3-D";
        return false;
    }
    const int64_t ti = tv_t->shape[0], to = tv_t->shape[1], tw = tv_t->shape[2];
    if (ti * 16 != exp_I || to * 16 != exp_O || tw % 16 != 0) {
        std::ostringstream o;
        o << tv_t->name << ": trellis shape [" << ti << "," << to << "," << tw
          << "] does not match expected I=" << exp_I << " O=" << exp_O
          << " (allowed bits mask 0x" << std::hex << bits_mask << std::dec << ")";
        err = o.str();
        return false;
    }
    const int bits = int(tw / 16);
    if (bits < 1 || bits > 8 || (bits_mask & (1u << bits)) == 0) {
        std::ostringstream o;
        o << tv_t->name << ": EXL3 rate K=" << bits << " not allowed (allowed bit mask 0x"
          << std::hex << bits_mask << std::dec << ")";
        err = o.str();
        return false;
    }
    if (!expect_shape(*tv_u, {exp_I}, err) || !expect_shape(*tv_v, {exp_O}, err)) return false;
    if (!(tv_m->shape.empty() || (tv_m->shape.size() == 1 && tv_m->shape[0] == 1))) {
        err = tv_m->name + ": mul1 marker must be scalar";
        return false;
    }
    int32_t marker = 0;
    std::memcpy(&marker, tv_m->data, 4);
    if (static_cast<uint32_t>(marker) != 0x83DCD12Du) {
        err = tv_m->name + ": unexpected mul1 marker (expected 0x83DCD12D)";
        return false;
    }
    // Some EXL3 shards (e.g. 4.00bpw-sc superbolt) carry an unpadded JSON header
    // whose length is odd, so every payload in the shard starts at an odd file
    // offset. Host reads are scalar/loadu and H2D copies are byte-granular, so
    // allow odd payloads (all x86 loads tolerate 2-byte-unaligned addresses).
    m.trellis = reinterpret_cast<const uint16_t*>(tv_t->data);
    m.suh = reinterpret_cast<const uint16_t*>(tv_u->data);
    m.svh = reinterpret_cast<const uint16_t*>(tv_v->data);
    m.I = int(exp_I);
    m.O = int(exp_O);
    m.bits = bits;
    m.tile_words = 16 * bits;
    m.tensor_offset = int64_t(tv_t->data_begin);
    m.shard_slot = tv_t->shard_index;
    return true;
}

template <typename Lookup>
bool load_exl3_general_lk(const Lookup& find, const std::string& prefix,
                          int64_t exp_I, int64_t exp_O, int exp_bits, Exl3MatrixHost& m,
                          std::string& err) {
    return load_exl3_mask_lk(find, prefix, exp_I, exp_O, 1u << exp_bits, m, err);
}

bool load_exl3_general(const SafetensorsCollection& ck, const std::string& prefix,
                       int64_t exp_I, int64_t exp_O, int exp_bits, Exl3MatrixHost& m,
                       std::string& err) {
    return load_exl3_general_lk([&](const std::string& n) { return ck.find(n); }, prefix, exp_I,
                                exp_O, exp_bits, m, err);
}

bool load_exl3_mask(const SafetensorsCollection& ck, const std::string& prefix,
                    int64_t exp_I, int64_t exp_O, uint32_t bits_mask, Exl3MatrixHost& m,
                    std::string& err) {
    return load_exl3_mask_lk([&](const std::string& n) { return ck.find(n); }, prefix, exp_I,
                             exp_O, bits_mask, m, err);
}

// Dense trunk projections (GDN qkv/z/out, QSA q/k/v/o/index_qk, shared expert
// gate/up/down): 4.17bpw stores them at K=8, 4.00bpw-sc at K=6. Accept both
// but require the whole model to be uniform (no mixed-rate mismatch).
bool load_dense_exl3(const SafetensorsCollection& ck, const std::string& prefix,
                     int64_t exp_I, int64_t exp_O, Exl3MatrixHost& m, int& dense_bits,
                     std::string& err) {
    if (!load_exl3_mask(ck, prefix, exp_I, exp_O, (1u << 6) | (1u << 8), m, err)) return false;
    if (dense_bits == 0) {
        dense_bits = m.bits;
    } else if (dense_bits != m.bits) {
        err = prefix + ": mixed dense EXL3 rate K=" + std::to_string(m.bits) +
              " (model dense_bits=" + std::to_string(dense_bits) + ")";
        return false;
    }
    return true;
}

template <typename Lookup>
bool load_hc_full_lk(const Lookup& find, const std::string& prefix, HcHost& hc,
                     bool require_inject, std::string& err) {
    const TensorView* down = req_from(find, prefix + "input_mix_weight_down.weight", err);
    if (!down) return false;
    const TensorView* up = req_from(find, prefix + "input_mix_weight_up.weight", err);
    if (!up) return false;
    const TensorView* norm = req_from(find, prefix + "hc_norm.weight", err);
    if (!norm) return false;
    if (!expect_dtype(*down, "F16", err) || !expect_dtype(*up, "F16", err) ||
        !expect_dtype(*norm, "F16", err)) return false;
    if (!expect_shape(*down, {Qwen4Config::kHcRank, Qwen4Config::kFullDim}, err)) return false;
    if (!expect_shape(*up, {Qwen4Config::kFullDim, Qwen4Config::kHcRank}, err)) return false;
    if (!expect_shape(*norm, {Qwen4Config::kFullDim}, err)) return false;
    hc.down = reinterpret_cast<const uint16_t*>(down->data);
    hc.up = reinterpret_cast<const uint16_t*>(up->data);
    hc.norm = reinterpret_cast<const uint16_t*>(norm->data);
    hc.R = Qwen4Config::kHcRank;
    hc.E = Qwen4Config::kHidden;
    hc.HC = Qwen4Config::kHc;
    if (require_inject) {
        const TensorView* inj = req_from(find, prefix + "block_inject_weight.weight", err);
        if (!inj) return false;
        if (!expect_dtype(*inj, "F16", err)) return false;
        if (!expect_shape(*inj, {Qwen4Config::kHc, Qwen4Config::kFullDim}, err)) return false;
        hc.inject = reinterpret_cast<const uint16_t*>(inj->data);
    } else {
        hc.inject = nullptr;
    }
    return true;
}

bool load_hc_full(const SafetensorsCollection& ck, const std::string& prefix, HcHost& hc,
                  bool require_inject, std::string& err) {
    return load_hc_full_lk([&](const std::string& n) { return ck.find(n); }, prefix, hc,
                           require_inject, err);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

const float* mul1_lut_f32() { return mul1_codebook_float().data(); }

void embed_decode_row(const EmbedHost& embed, int token, float* out) {
    if (embed.weight_bf16 != nullptr) {
        // 4.00bpw-sc: plain BF16 [vocab][2048] host-mmap row -> FP32 (exact).
        const uint16_t* src = embed.weight_bf16 + size_t(token) * Qwen4Config::kHidden;
        for (int i = 0; i < Qwen4Config::kHidden; ++i) out[i] = bf16_to_f32(src[i]);
        return;
    }
    const float* lut = mul1_lut_f32();
    const uint16_t* row = embed.trellis + size_t(token) * Qwen4Config::kEmbedWords;
    const float inv_sqrt = 1.0f / 16.0f;
    for (int g = 0; g < Qwen4Config::kEmbedGroups; ++g) {
        const uint16_t* blk = row + g * Qwen4Config::kEmbedWordsPerGroup;
        const float scale = half_to_float(blk[0]);
        const uint16_t* words = blk + 1;  // 96 words, 256 K=6 symbols LSB-first
        float* dst = out + g * Qwen4Config::kEmbedGroupDim;
        uint8_t syms[256];
        uint16_t states[256];
        for (int i = 0; i < 256; ++i) {
            const int bit = i * 6;
            const int w = bit >> 4;
            const int sh = bit & 15;
            const uint32_t w0 = words[w];
            const uint32_t w1 = words[w + 1 == 96 ? 0 : w + 1];
            const uint32_t win = w0 | (w1 << 16);
            syms[i] = uint8_t((win >> sh) & 63u);
        }
        for (int i = 0; i < 256; ++i) {
            const uint32_t sym = syms[i];
            const uint32_t st = (sym | (uint32_t(syms[(i + 255) & 255]) << 6) |
                                 (uint32_t(syms[(i + 254) & 255]) << 12)) & 0xFFFFu;
            states[i] = uint16_t(st);
        }
        for (int i = 0; i < 256; ++i) dst[i] = lut[states[i]] * scale;
        // Normalized 256-point Sylvester FWHT (auto-vectorized loops).
        for (int len = 1; len < 256; len <<= 1) {
            for (int i = 0; i < 256; i += len << 1) {
                for (int j = 0; j < len; ++j) {
                    const float a = dst[i + j];
                    const float b = dst[i + j + len];
                    dst[i + j] = a + b;
                    dst[i + j + len] = a - b;
                }
            }
        }
        const uint16_t* sg = embed.signs + g * 256;
        for (int i = 0; i < 256; ++i) {
            dst[i] = dst[i] * inv_sqrt * half_to_float(sg[i]);
        }
    }
}

void ngram_decode_row(const NgramHost& ngram, int64_t row, int head, float* out) {
    if (ngram.q8_rows != nullptr) {
        // GGUF shard 2: folded-bias Q8_0 row [128] (4 x 34-byte blocks); no
        // head_bias add because the per-head bias is already baked into rows.
        const uint8_t* src = ngram.q8_rows + size_t(row) * size_t(ngram.q8_row_bytes);
        gguf_dequant_row(GGUF_TYPE_Q8_0, src, Qwen4Config::kNgramDim, out);
        return;
    }
    const float* lut = mul1_lut_f32();
    const int64_t shard = row / Qwen4Config::kNgramShardRows;
    const int64_t local = row % Qwen4Config::kNgramShardRows;
    const uint16_t* rec = ngram.shard_rows[size_t(shard)] +
                          size_t(local) * Qwen4Config::kNgramRowWords;
    const float scale = half_to_float(rec[0]);
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(rec + 1);  // 128 symbols
    const uint16_t* bias = ngram.head_bias + size_t(head) * 128;
    uint32_t prev = bytes[127];
    for (int i = 0; i < 128; ++i) {
        const uint32_t cur = bytes[i];
        const uint32_t st = (prev << 8) | cur;
        out[i] = lut[st] * scale + half_to_float(bias[i]);
        prev = cur;
    }
}

namespace {

bool is_gguf_path(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::is_directory(fs::path(path), ec)) return false;
    if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) return true;
    return fs::is_regular_file(fs::path(path), ec);
}

GgufTensorHost gguf_host_of(const GgufTensorRef& t) {
    GgufTensorHost h;
    h.ggml_type = t.type;
    h.data = t.data;
    h.row_bytes = t.row_bytes;
    h.nbytes = t.nbytes;
    h.ne0 = int64_t(t.ne0());
    h.ne1 = int64_t(t.ne1());
    h.ne2 = int64_t(t.ne2());
    return h;
}

bool req_gg(const GgufFile& f, const std::string& name, std::unordered_set<std::string>& seen,
            GgufTensorHost& out, std::string& err) {
    const GgufTensorRef* t = f.find(name);
    if (!t) {
        err = "missing GGUF tensor: " + name;
        return false;
    }
    if (!seen.insert(name).second) {
        err = "duplicate GGUF tensor reference: " + name;
        return false;
    }
    out = gguf_host_of(*t);
    return true;
}

bool check_gg_2d(const GgufTensorHost& t, const std::string& name, uint32_t want_type,
                 int64_t want_i, int64_t want_o, std::string& err) {
    if (t.ggml_type != want_type) {
        err = name + ": type " + std::to_string(t.ggml_type) + " (" +
              gguf_type_name(t.ggml_type) + ") expected " + std::to_string(want_type) + " (" +
              gguf_type_name(want_type) + ")";
        return false;
    }
    if (t.ne0 != want_i || t.ne1 != want_o || t.ne2 != 1) {
        err = name + ": shape [" + std::to_string(t.ne0) + "," + std::to_string(t.ne1) + "," +
              std::to_string(t.ne2) + "] expected [" + std::to_string(want_i) + "," +
              std::to_string(want_o) + "]";
        return false;
    }
    return true;
}

bool check_gg_1d(const GgufTensorHost& t, const std::string& name, uint32_t want_type,
                 int64_t n, std::string& err) {
    return check_gg_2d(t, name, want_type, n, 1, err);
}

bool load_qwen4_gguf_schema(const std::string& path, Qwen4Model& out, std::string& err) {
    out.format = ModelFormat::GGUF;
    out.ckpt = SafetensorsCollection{};
    out.ngram_file.reset();
    out.embed = EmbedHost{};
    out.ple = PleHost{};
    out.ngram = NgramHost{};
    out.head_hc = HcHost{};
    out.layers.clear();
    out.experts.clear();
    out.n_gdn = 0;
    out.n_qsa = 0;
    out.dense_bits = 0;
    out.total_tensors = 0;
    out.gguf = GgufModelHost{};
    GgufModelHost& G = out.gguf;
    if (!G.file.open(path, err)) return false;
    const GgufFile& f = G.file;

    // ---- metadata validation ----
    {
        std::string arch;
        if (!f.get_string("general.architecture", arch)) {
            err = "GGUF missing general.architecture";
            return false;
        }
        if (arch != "qwen4exp") {
            err = "GGUF architecture '" + arch + "' != qwen4exp";
            return false;
        }
        auto req_u32 = [&](const char* key, uint64_t want) -> bool {
            uint64_t v = 0;
            if (!f.get_u64(key, v)) {
                err = std::string("GGUF missing KV ") + key;
                return false;
            }
            if (v != want) {
                err = std::string("GGUF KV ") + key + "=" + std::to_string(v) + " expected " +
                      std::to_string(want);
                return false;
            }
            return true;
        };
        if (!req_u32("qwen4exp.embedding_length", Qwen4Config::kHidden)) return false;
        if (!req_u32("qwen4exp.block_count", Qwen4Config::kLayers + 1)) return false;
        if (!req_u32("qwen4exp.expert_count", Qwen4Config::kExperts)) return false;
        if (!req_u32("qwen4exp.expert_used_count", Qwen4Config::kTopK)) return false;
        if (!req_u32("qwen4exp.attention.head_count", Qwen4Config::kHeads)) return false;
        if (!req_u32("qwen4exp.attention.head_count_kv", Qwen4Config::kKvHeads)) return false;
        if (!req_u32("qwen4exp.attention.key_length", Qwen4Config::kHeadDim)) return false;
        if (!req_u32("qwen4exp.attention.value_length", Qwen4Config::kHeadDim)) return false;
        if (!req_u32("qwen4exp.expert_feed_forward_length", Qwen4Config::kMoeInter)) return false;
        if (!req_u32("qwen4exp.expert_shared_feed_forward_length",
                     Qwen4Config::kSharedInter)) return false;
        if (!req_u32("qwen4exp.ssm.conv_kernel", Qwen4Config::kGdnConvK)) return false;
        if (!req_u32("qwen4exp.ssm.state_size", Qwen4Config::kGdnDim)) return false;
        if (!req_u32("qwen4exp.ssm.inner_size", Qwen4Config::kGdnValueDim)) return false;
        if (!req_u32("qwen4exp.hyper_connection.count", Qwen4Config::kHc)) return false;
        if (!req_u32("qwen4exp.hyper_connection.low_rank", Qwen4Config::kHcRank)) return false;
        if (!req_u32("qwen4exp.attention.indexer.head_count",
                     Qwen4Config::kIndexerHeads)) return false;
        if (!req_u32("qwen4exp.attention.indexer.key_length", Qwen4Config::kIndexerDim))
            return false;
        if (!req_u32("qwen4exp.attention.indexer.top_k",
                     Qwen4Config::kIndexerBudget)) return false;
        if (!req_u32("qwen4exp.ple.ngram_size", Qwen4Config::kNgramSize)) return false;
        if (!req_u32("qwen4exp.ple.heads_per_ngram", Qwen4Config::kHeadsPerNgram))
            return false;
        if (!req_u32("qwen4exp.ple.conv_kernel", Qwen4Config::kPleConvK)) return false;
        if (!req_u32("qwen4exp.embedding_length_per_layer_input",
                     Qwen4Config::kNgramDim)) return false;
        if (!req_u32("qwen4exp.ple.eos_token_id", uint64_t(Qwen4Config::kEosTokenId)))
            return false;
    }
    {
        std::vector<int64_t> arr;
        if (!f.get_i64_array("qwen4exp.ple.head_offsets", arr) ||
            arr.size() < size_t(Qwen4Config::kNgramHeads)) {
            err = "GGUF qwen4exp.ple.head_offsets invalid";
            return false;
        }
        G.head_offsets.assign(arr.begin(), arr.begin() + Qwen4Config::kNgramHeads);
        if (!f.get_i64_array("qwen4exp.ple.head_vocab_sizes", arr) ||
            arr.size() < size_t(Qwen4Config::kNgramHeads)) {
            err = "GGUF qwen4exp.ple.head_vocab_sizes invalid";
            return false;
        }
        G.head_vocab_sizes.assign(arr.begin(), arr.begin() + Qwen4Config::kNgramHeads);
        if (!f.get_i64_array("qwen4exp.ple.layer_multipliers", arr) || arr.size() < 3) {
            err = "GGUF qwen4exp.ple.layer_multipliers invalid";
            return false;
        }
        G.layer_multipliers.assign(arr.begin(), arr.begin() + 3);
        out.ngram.head_offsets = G.head_offsets.data();
        out.ngram.head_vocab_sizes = G.head_vocab_sizes.data();
        out.ngram.layer_multipliers = G.layer_multipliers.data();
    }

    std::unordered_set<std::string> seen;
    seen.reserve(f.tensors().size() * 2);

    // ---- embedding (BF16 [248320][2048]) ----
    {
        if (!req_gg(f, "token_embd.weight", seen, G.embed, err)) return false;
        if (!check_gg_2d(G.embed, "token_embd.weight", GGUF_TYPE_BF16, Qwen4Config::kHidden,
                         Qwen4Config::kVocab, err))
            return false;
        out.embed.weight_bf16 = reinterpret_cast<const uint16_t*>(G.embed.data);
        out.embed.trellis = nullptr;
        out.embed.signs = nullptr;
    }

    // ---- lm_head (Q6_K [248320][2048]) ----
    {
        GgufTensorHost t;
        if (!req_gg(f, "output.weight", seen, t, err)) return false;
        if (!check_gg_2d(t, "output.weight", GGUF_TYPE_Q6_K, Qwen4Config::kHidden,
                         Qwen4Config::kVocab, err))
            return false;
        G.lm_head.ggml_type = t.ggml_type;
        G.lm_head.raw = t.data;
        G.lm_head.bytes = t.nbytes;
        G.lm_head.row_bytes = t.row_bytes;
        G.lm_head.I = int(t.ne0);
        G.lm_head.O = int(t.ne1);
    }

    // ---- head HC (BF16 down/up, F32 norm gamma) ----
    {
        if (!req_gg(f, "output_hc_down.weight", seen, G.head_hc.down_inject, err)) return false;
        if (!check_gg_2d(G.head_hc.down_inject, "output_hc_down.weight", GGUF_TYPE_BF16,
                         Qwen4Config::kFullDim, Qwen4Config::kHcRank, err))
            return false;
        if (!req_gg(f, "output_hc_up.weight", seen, G.head_hc.up, err)) return false;
        if (!check_gg_2d(G.head_hc.up, "output_hc_up.weight", GGUF_TYPE_BF16,
                         Qwen4Config::kHcRank, Qwen4Config::kFullDim, err))
            return false;
        if (!req_gg(f, "output_hc_norm.weight", seen, G.head_hc.norm, err)) return false;
        if (!check_gg_1d(G.head_hc.norm, "output_hc_norm.weight", GGUF_TYPE_F32,
                         Qwen4Config::kFullDim, err))
            return false;
    }

    // ---- PLE tensors (BF16 weights, F32 gamma norms) ----
    {
        if (!req_gg(f, "blk.1.ple_key.weight", seen, G.ple_key, err)) return false;
        if (!check_gg_2d(G.ple_key, "blk.1.ple_key.weight", GGUF_TYPE_BF16,
                         Qwen4Config::kHidden, Qwen4Config::kFullDim, err))
            return false;
        if (!req_gg(f, "blk.1.ple_value.weight", seen, G.ple_value, err)) return false;
        if (!check_gg_2d(G.ple_value, "blk.1.ple_value.weight", GGUF_TYPE_BF16,
                         Qwen4Config::kHidden, Qwen4Config::kHidden, err))
            return false;
        if (!req_gg(f, "blk.1.ple_conv1d.weight", seen, G.ple_conv1d, err)) return false;
        if (!check_gg_2d(G.ple_conv1d, "blk.1.ple_conv1d.weight", GGUF_TYPE_BF16,
                         Qwen4Config::kPleConvK, Qwen4Config::kFullDim, err))
            return false;
        if (!req_gg(f, "blk.1.ple_norm_key.weight", seen, G.ple_norm_key, err)) return false;
        if (!check_gg_1d(G.ple_norm_key, "blk.1.ple_norm_key.weight", GGUF_TYPE_F32,
                         Qwen4Config::kFullDim, err))
            return false;
        if (!req_gg(f, "blk.1.ple_norm_query.weight", seen, G.ple_norm_query, err)) return false;
        if (!check_gg_1d(G.ple_norm_query, "blk.1.ple_norm_query.weight", GGUF_TYPE_F32,
                         Qwen4Config::kFullDim, err))
            return false;
        if (!req_gg(f, "blk.1.ple_norm_conv.weight", seen, G.ple_norm_conv, err)) return false;
        if (!check_gg_1d(G.ple_norm_conv, "blk.1.ple_norm_conv.weight", GGUF_TYPE_F32,
                         Qwen4Config::kFullDim, err))
            return false;

        auto dequant_rows_to_f16 = [&](const GgufTensorHost& t, int O, int I,
                                       std::vector<uint16_t>& dst) {
            dst.resize(size_t(O) * size_t(I));
            std::vector<float> tmp(static_cast<size_t>(I));
            for (int o = 0; o < O; ++o) {
                gguf_dequant_row(t.ggml_type, t.data + uint64_t(o) * t.row_bytes, I, tmp.data());
                uint16_t* d = dst.data() + size_t(o) * size_t(I);
                for (int i = 0; i < I; ++i) d[i] = float_to_half_bits(tmp[i]);
            }
        };
        dequant_rows_to_f16(G.ple_key, Qwen4Config::kFullDim, Qwen4Config::kHidden,
                            G.ple_key_f16);
        dequant_rows_to_f16(G.ple_value, Qwen4Config::kHidden, Qwen4Config::kHidden,
                            G.ple_value_f16);
        dequant_rows_to_f16(G.ple_conv1d, Qwen4Config::kFullDim, Qwen4Config::kPleConvK,
                            G.ple_conv_f16);
        auto dequant_norm_raw_bf16 = [&](const GgufTensorHost& t, int n,
                                         std::vector<uint16_t>& dst) {
            std::vector<float> tmp(static_cast<size_t>(n));
            gguf_dequant_row(t.ggml_type, t.data, n, tmp.data());
            dst.resize(size_t(n));
            for (int i = 0; i < n; ++i) dst[size_t(i)] = gguf_float_to_bf16_bits(tmp[size_t(i)] - 1.0f);
        };
        dequant_norm_raw_bf16(G.ple_norm_key, Qwen4Config::kFullDim, G.ple_norm_key_raw);
        dequant_norm_raw_bf16(G.ple_norm_query, Qwen4Config::kFullDim, G.ple_norm_query_raw);
        dequant_norm_raw_bf16(G.ple_norm_conv, Qwen4Config::kFullDim, G.ple_norm_conv_raw);
        out.ple.key_proj = G.ple_key_f16.data();
        out.ple.value_proj = G.ple_value_f16.data();
        out.ple.conv1d = G.ple_conv_f16.data();
        out.ple.norm_key = G.ple_norm_key_raw.data();
        out.ple.norm_query = G.ple_norm_query_raw.data();
        out.ple.norm_conv = G.ple_norm_conv_raw.data();
        out.ple.layer_index = Qwen4Config::kPleLayer;
    }

    // ---- ngram rows (shard 2 Q8_0 folded-bias table [160003584][128]) ----
    {
        if (!req_gg(f, "per_layer_token_embd.weight", seen, G.ngram_rows, err)) return false;
        if (!check_gg_2d(G.ngram_rows, "per_layer_token_embd.weight", GGUF_TYPE_Q8_0,
                         Qwen4Config::kNgramDim, Qwen4Config::kNgramRows, err))
            return false;
        out.ngram.head_bias = nullptr;
        out.ngram.shard_rows.clear();
        out.ngram.q8_rows = G.ngram_rows.data;
        out.ngram.q8_row_bytes = int64_t(G.ngram_rows.row_bytes);
        out.ngram.q8_rows_total = G.ngram_rows.ne1;
    }

    // ---- 40 trunk layers ----
    G.layers.resize(Qwen4Config::kLayers);
    out.layers.resize(Qwen4Config::kLayers);
    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        GgufLayerHost& HL = G.layers[il];
        Qwen4LayerHost& EL = out.layers[il];
        EL = Qwen4LayerHost{};
        EL.index = il;
        const std::string lp = "blk." + std::to_string(il) + ".";
        const bool has_gdn = f.find(lp + "attn_qkv_gate.weight") != nullptr;
        const bool has_qsa = f.find(lp + "attn_q.weight") != nullptr;
        if (has_gdn == has_qsa) {
            err = lp + ": layer must be exactly one of GDN/QSA";
            return false;
        }
        HL.is_gdn = has_gdn;
        EL.is_gdn = has_gdn;
        if (has_gdn) {
            ++out.n_gdn;
            GgufGdnLayerHost& h = HL.gdn;
            if (!req_gg(f, lp + "attn_qkv_gate.weight", seen, h.qkv_gate, err)) return false;
            if (!check_gg_2d(h.qkv_gate, lp + "attn_qkv_gate.weight", GGUF_TYPE_Q8_0,
                             Qwen4Config::kHidden, Qwen4Config::kGdnConvDim + Qwen4Config::kGdnValueDim,
                             err))
                return false;
            if (!req_gg(f, lp + "ssm_out.weight", seen, h.out, err)) return false;
            if (!check_gg_2d(h.out, lp + "ssm_out.weight", GGUF_TYPE_Q8_0,
                             Qwen4Config::kGdnValueDim, Qwen4Config::kHidden, err))
                return false;
            if (!req_gg(f, lp + "ssm_beta_alpha.weight", seen, h.beta_alpha, err)) return false;
            if (!check_gg_2d(h.beta_alpha, lp + "ssm_beta_alpha.weight", GGUF_TYPE_BF16,
                             Qwen4Config::kHidden, 2 * Qwen4Config::kGdnHeadsV, err))
                return false;
            if (!req_gg(f, lp + "ssm_conv1d.weight", seen, h.conv1d, err)) return false;
            if (!check_gg_2d(h.conv1d, lp + "ssm_conv1d.weight", GGUF_TYPE_F32,
                             Qwen4Config::kGdnConvK, Qwen4Config::kGdnConvDim, err))
                return false;
            if (!req_gg(f, lp + "ssm_a", seen, h.ssm_a, err)) return false;
            if (!check_gg_1d(h.ssm_a, lp + "ssm_a", GGUF_TYPE_F32, Qwen4Config::kGdnHeadsV, err))
                return false;
            if (!req_gg(f, lp + "ssm_dt.bias", seen, h.ssm_dt, err)) return false;
            if (!check_gg_1d(h.ssm_dt, lp + "ssm_dt.bias", GGUF_TYPE_F32,
                             Qwen4Config::kGdnHeadsV, err))
                return false;
            if (!req_gg(f, lp + "ssm_norm.weight", seen, h.ssm_norm, err)) return false;
            if (!check_gg_1d(h.ssm_norm, lp + "ssm_norm.weight", GGUF_TYPE_F32,
                             Qwen4Config::kGdnDim, err))
                return false;
        } else {
            ++out.n_qsa;
            GgufQsaLayerHost& h = HL.qsa;
            if (!req_gg(f, lp + "attn_q.weight", seen, h.q, err)) return false;
            if (!check_gg_2d(h.q, lp + "attn_q.weight", GGUF_TYPE_Q8_0, Qwen4Config::kHidden,
                             Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim, err))
                return false;
            if (!req_gg(f, lp + "attn_k.weight", seen, h.k, err)) return false;
            if (!check_gg_2d(h.k, lp + "attn_k.weight", GGUF_TYPE_BF16, Qwen4Config::kHidden,
                             Qwen4Config::kKvHeads * Qwen4Config::kHeadDim, err))
                return false;
            if (!req_gg(f, lp + "attn_v.weight", seen, h.v, err)) return false;
            if (!check_gg_2d(h.v, lp + "attn_v.weight", GGUF_TYPE_BF16, Qwen4Config::kHidden,
                             Qwen4Config::kKvHeads * Qwen4Config::kHeadDim, err))
                return false;
            if (!req_gg(f, lp + "attn_output.weight", seen, h.o, err)) return false;
            if (!check_gg_2d(h.o, lp + "attn_output.weight", GGUF_TYPE_Q8_0,
                             Qwen4Config::kHeads * Qwen4Config::kHeadDim, Qwen4Config::kHidden,
                             err))
                return false;
            if (!req_gg(f, lp + "indexer.q_proj.weight", seen, h.indexer_q, err)) return false;
            if (!check_gg_2d(h.indexer_q, lp + "indexer.q_proj.weight", GGUF_TYPE_BF16,
                             Qwen4Config::kHidden,
                             Qwen4Config::kIndexerHeads * Qwen4Config::kIndexerDim, err))
                return false;
            if (!req_gg(f, lp + "indexer.k_proj.weight", seen, h.indexer_k, err)) return false;
            if (!check_gg_2d(h.indexer_k, lp + "indexer.k_proj.weight", GGUF_TYPE_BF16,
                             Qwen4Config::kHidden, Qwen4Config::kIndexerDim, err))
                return false;
            if (!req_gg(f, lp + "attn_q_norm.weight", seen, h.q_norm, err)) return false;
            if (!check_gg_1d(h.q_norm, lp + "attn_q_norm.weight", GGUF_TYPE_F32,
                             Qwen4Config::kHeadDim, err))
                return false;
            if (!req_gg(f, lp + "attn_k_norm.weight", seen, h.k_norm, err)) return false;
            if (!check_gg_1d(h.k_norm, lp + "attn_k_norm.weight", GGUF_TYPE_F32,
                             Qwen4Config::kHeadDim, err))
                return false;
            if (!req_gg(f, lp + "indexer.q_norm.weight", seen, h.iq_norm, err)) return false;
            if (!check_gg_1d(h.iq_norm, lp + "indexer.q_norm.weight", GGUF_TYPE_F32,
                             Qwen4Config::kIndexerDim, err))
                return false;
            if (!req_gg(f, lp + "indexer.k_norm.weight", seen, h.ik_norm, err)) return false;
            if (!check_gg_1d(h.ik_norm, lp + "indexer.k_norm.weight", GGUF_TYPE_F32,
                             Qwen4Config::kIndexerDim, err))
                return false;
        }

        // HC mixers
        auto load_hc = [&](GgufHcLayerHost& h, const char* tag) -> bool {
            const std::string p = lp + tag;
            if (!req_gg(f, p + "_down_inject.weight", seen, h.down_inject, err)) return false;
            if (!check_gg_2d(h.down_inject, p + "_down_inject.weight", GGUF_TYPE_Q8_0,
                             Qwen4Config::kFullDim, Qwen4Config::kHcRank + Qwen4Config::kHc,
                             err))
                return false;
            if (!req_gg(f, p + "_up.weight", seen, h.up, err)) return false;
            if (!check_gg_2d(h.up, p + "_up.weight", GGUF_TYPE_Q8_0, Qwen4Config::kHcRank,
                             Qwen4Config::kFullDim, err))
                return false;
            if (!req_gg(f, p + "_norm.weight", seen, h.norm, err)) return false;
            if (!check_gg_1d(h.norm, p + "_norm.weight", GGUF_TYPE_F32, Qwen4Config::kFullDim,
                             err))
                return false;
            return true;
        };
        if (!load_hc(HL.hc_attn, "hc_attn")) return false;
        if (!load_hc(HL.hc_mlp, "hc_ffn")) return false;

        // Shared expert
        {
            GgufSharedHost& s = HL.shared;
            if (!req_gg(f, lp + "ffn_gate_shexp.weight", seen, s.gate, err)) return false;
            if (!check_gg_2d(s.gate, lp + "ffn_gate_shexp.weight", GGUF_TYPE_Q8_0,
                             Qwen4Config::kHidden, Qwen4Config::kSharedInter, err))
                return false;
            if (!req_gg(f, lp + "ffn_up_shexp.weight", seen, s.up, err)) return false;
            if (!check_gg_2d(s.up, lp + "ffn_up_shexp.weight", GGUF_TYPE_Q8_0,
                             Qwen4Config::kHidden, Qwen4Config::kSharedInter, err))
                return false;
            if (!req_gg(f, lp + "ffn_down_shexp.weight", seen, s.down, err)) return false;
            if (!check_gg_2d(s.down, lp + "ffn_down_shexp.weight", GGUF_TYPE_Q8_0,
                             Qwen4Config::kSharedInter, Qwen4Config::kHidden, err))
                return false;
            if (!req_gg(f, lp + "ffn_gate_inp_shexp.weight", seen, s.gate_weight, err))
                return false;
            if (!check_gg_1d(s.gate_weight, lp + "ffn_gate_inp_shexp.weight", GGUF_TYPE_F32,
                             Qwen4Config::kHidden, err))
                return false;
        }
        // Router
        {
            if (!req_gg(f, lp + "ffn_gate_inp.weight", seen, HL.router, err)) return false;
            if (!check_gg_2d(HL.router, lp + "ffn_gate_inp.weight", GGUF_TYPE_F32,
                             Qwen4Config::kHidden, Qwen4Config::kExperts, err))
                return false;
        }
        // Routed experts (3-D: [ne0, ne1, ne2=256])
        {
            auto load_exps = [&](const char* suffix, GgufExpertGroupHost& dst, int64_t want_i,
                                 int64_t want_o) -> bool {
                GgufTensorHost t;
                const std::string name = lp + suffix;
                if (!req_gg(f, name, seen, t, err)) return false;
                switch (t.ggml_type) {
                    case GGUF_TYPE_Q2_K:
                    case GGUF_TYPE_Q3_K:
                    case GGUF_TYPE_Q4_K:
                    case GGUF_TYPE_Q5_K:
                    case GGUF_TYPE_Q6_K:
                    case GGUF_TYPE_Q2_0:
                        break;
                    default:
                        err = name + ": unsupported expert quant type " +
                              std::to_string(t.ggml_type);
                        return false;
                }
                const uint64_t n_exp = uint64_t(t.ne2);
                if (t.ne0 != want_i || t.ne1 != want_o || n_exp != Qwen4Config::kExperts) {
                    err = name + ": shape [" + std::to_string(t.ne0) + "," +
                          std::to_string(t.ne1) + "," + std::to_string(t.ne2) +
                          "] expected [" + std::to_string(want_i) + "," + std::to_string(want_o) +
                          ",256]";
                    return false;
                }
                if (t.row_bytes != 0 && t.ne1 != 0 &&
                    t.row_bytes > UINT64_MAX / uint64_t(t.ne1)) {
                    err = name + ": expert stride overflow";
                    return false;
                }
                dst.ggml_type = t.ggml_type;
                dst.expert_stride_bytes = t.row_bytes * uint64_t(t.ne1);
                dst.raw_ptr = t.data;
                dst.n_experts = int(n_exp);
                return true;
            };
            if (!load_exps("ffn_gate_exps.weight", HL.gate_exps, Qwen4Config::kHidden,
                           Qwen4Config::kMoeInter))
                return false;
            if (!load_exps("ffn_up_exps.weight", HL.up_exps, Qwen4Config::kHidden,
                           Qwen4Config::kMoeInter))
                return false;
            if (!load_exps("ffn_down_exps.weight", HL.down_exps, Qwen4Config::kMoeInter,
                           Qwen4Config::kHidden))
                return false;
        }
    }
    if (out.n_gdn != 30 || out.n_qsa != 10) {
        err = "expected 30 GDN + 10 QSA layers, got " + std::to_string(out.n_gdn) + " + " +
              std::to_string(out.n_qsa);
        return false;
    }
    // Validate that every non-MTP tensor was mapped (blk.40.* is the MTP layer
    // sidecar carried inside the GGUF; trunk P7A intentionally leaves it out).
    uint64_t unconsumed = 0;
    for (const auto& t : f.tensors()) {
        if (seen.find(t.name) != seen.end()) continue;
        if (t.name.rfind("blk.40.", 0) == 0) {
            ++unconsumed;
            continue;
        }
        err = "unexpected/unmapped GGUF tensor: " + t.name;
        return false;
    }
    G.consumed_tensors = seen.size();
    G.unmapped_tensors = unconsumed;
    out.total_tensors = f.tensors().size();
    return true;
}

}  // namespace

bool load_qwen4_schema(const std::string& model_dir, Qwen4Model& out, std::string& err) {
    if (is_gguf_path(model_dir)) return load_qwen4_gguf_schema(model_dir, out, err);
    out.format = ModelFormat::EXL3;
    out.layers.clear();
    out.experts.clear();
    out.n_gdn = 0;
    out.n_qsa = 0;
    out.dense_bits = 0;
    out.embed = EmbedHost{};
    out.total_tensors = 0;
    if (!out.ckpt.open_dir(model_dir, err)) return false;

    // ---- ngram file (separate mmap not covered by model-*.safetensors) ----
    out.ngram_file = std::make_unique<SafetensorsFile>();
    if (!out.ngram_file->open(model_dir + "/ngram_embedding.safetensors", 0, err)) return false;
    {
        const auto& tvs = out.ngram_file->tensors();
        const std::string np = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
        const TensorView* bias = nullptr;
        const TensorView* hoff = nullptr;
        const TensorView* hvsz = nullptr;
        const TensorView* lmul = nullptr;
        std::vector<const TensorView*> shards(Qwen4Config::kNgramShards, nullptr);
        for (const auto& tv : tvs) {
            if (tv.name == np + "head_bias") bias = &tv;
            else if (tv.name == np + "head_offsets") hoff = &tv;
            else if (tv.name == np + "head_vocab_sizes") hvsz = &tv;
            else if (tv.name == np + "layer_multipliers") lmul = &tv;
            else if (tv.name.rfind(np + "shard_", 0) == 0) {
                const size_t p0 = np.size() + 6;
                const size_t p1 = tv.name.find(".trellis", p0);
                if (p1 == std::string::npos) continue;
                const int idx = std::stoi(tv.name.substr(p0, p1 - p0));
                if (idx >= 0 && idx < Qwen4Config::kNgramShards) shards[idx] = &tv;
            }
        }
        if (!bias || !hoff || !hvsz || !lmul) {
            err = "ngram_embedding.safetensors missing metadata tensors";
            return false;
        }
        if (!expect_dtype(*bias, "F16", err) ||
            !expect_shape(*bias, {Qwen4Config::kNgramHeads, Qwen4Config::kNgramDim}, err)) return false;
        if (!expect_dtype(*hoff, "I64", err) || !expect_shape(*hoff, {Qwen4Config::kNgramHeads}, err)) return false;
        if (!expect_dtype(*hvsz, "I64", err) || !expect_shape(*hvsz, {Qwen4Config::kNgramHeads}, err)) return false;
        if (!expect_dtype(*lmul, "I64", err)) return false;  // at least ngram_size entries
        if (lmul->shape.size() != 1 || lmul->shape[0] < Qwen4Config::kNgramSize) {
            err = "layer_multipliers too short";
            return false;
        }
        out.ngram.head_bias = reinterpret_cast<const uint16_t*>(bias->data);
        out.ngram.head_offsets = reinterpret_cast<const int64_t*>(hoff->data);
        out.ngram.head_vocab_sizes = reinterpret_cast<const int64_t*>(hvsz->data);
        out.ngram.layer_multipliers = reinterpret_cast<const int64_t*>(lmul->data);
        out.ngram.shard_rows.resize(Qwen4Config::kNgramShards);
        for (int s = 0; s < Qwen4Config::kNgramShards; ++s) {
            if (!shards[s]) {
                err = "ngram_embedding.safetensors missing shard_" + std::to_string(s) + ".trellis";
                return false;
            }
            if (!expect_dtype(*shards[s], "I16", err)) return false;
            if (!expect_shape(*shards[s], {Qwen4Config::kNgramShardRows, Qwen4Config::kNgramRowWords}, err))
                return false;
            out.ngram.shard_rows[s] = reinterpret_cast<const uint16_t*>(shards[s]->data);
        }
    }

    const std::string lm = "model.language_model.";
    // ---- embedding ----
    {
        // 4.00bpw-sc stores plain BF16 [vocab][2048] (host mmap, 0 MiB VRAM);
        // 4.17bpw stores the EXL3 K=6 ring codec (trellis + signs).
        const TensorView* wt = out.ckpt.find(lm + "embed_tokens.weight");
        if (wt) {
            if (!expect_dtype(*wt, "BF16", err)) return false;
            if (!expect_shape(*wt, {Qwen4Config::kVocab, Qwen4Config::kHidden}, err)) return false;
            out.embed.weight_bf16 = reinterpret_cast<const uint16_t*>(wt->data);
            out.embed.trellis = nullptr;
            out.embed.signs = nullptr;
        } else {
            const TensorView* tr = req(out.ckpt, lm + "embed_tokens.trellis", err);
            if (!tr) return false;
            const TensorView* sg = req(out.ckpt, lm + "embed_tokens.signs", err);
            if (!sg) return false;
            if (!expect_dtype(*tr, "I16", err) || !expect_dtype(*sg, "F16", err)) return false;
            if (!expect_shape(*tr, {Qwen4Config::kVocab, Qwen4Config::kEmbedWords}, err)) return false;
            if (!expect_shape(*sg, {Qwen4Config::kEmbedGroups, Qwen4Config::kEmbedGroupDim}, err))
                return false;
            out.embed.trellis = reinterpret_cast<const uint16_t*>(tr->data);
            out.embed.signs = reinterpret_cast<const uint16_t*>(sg->data);
        }
    }

    // ---- lm_head (native EXL3 K=5 on 4.17bpw | K=6 on 4.00bpw-sc) ----
    if (!load_exl3_mask(out.ckpt, "lm_head", Qwen4Config::kHidden, Qwen4Config::kVocab,
                        (1u << 5) | (1u << 6), out.lm_head, err)) return false;

    // ---- head HC mixer (no inject) ----
    if (!load_hc_full(out.ckpt, lm + "hyper_connection_mixer.", out.head_hc, false, err)) return false;

    // ---- Layer-1 PLE weights ----
    {
        const std::string pp = lm + "layers.1.ple.";
        const TensorView* key = req(out.ckpt, pp + "key_proj.weight", err);
        if (!key) return false;
        const TensorView* val = req(out.ckpt, pp + "value_proj.weight", err);
        if (!val) return false;
        const TensorView* conv = req(out.ckpt, pp + "conv1d.weight", err);
        if (!conv) return false;
        const TensorView* nk = req(out.ckpt, pp + "norm_key.weight", err);
        if (!nk) return false;
        const TensorView* nq = req(out.ckpt, pp + "norm_query.weight", err);
        if (!nq) return false;
        const TensorView* nc = req(out.ckpt, pp + "norm_conv.weight", err);
        if (!nc) return false;
        if (!expect_dtype(*key, "F16", err) || !expect_dtype(*val, "F16", err) ||
            !expect_dtype(*conv, "F16", err) || !expect_dtype(*nk, "BF16", err) ||
            !expect_dtype(*nq, "BF16", err) || !expect_dtype(*nc, "BF16", err)) return false;
        if (!expect_shape(*key, {Qwen4Config::kFullDim, Qwen4Config::kHidden}, err)) return false;
        if (!expect_shape(*val, {Qwen4Config::kHidden, Qwen4Config::kHidden}, err)) return false;
        if (!expect_shape(*conv, {Qwen4Config::kFullDim, 1, Qwen4Config::kPleConvK}, err)) return false;
        if (!expect_shape(*nk, {Qwen4Config::kFullDim}, err) ||
            !expect_shape(*nq, {Qwen4Config::kFullDim}, err) ||
            !expect_shape(*nc, {Qwen4Config::kFullDim}, err)) return false;
        out.ple.key_proj = reinterpret_cast<const uint16_t*>(key->data);
        out.ple.value_proj = reinterpret_cast<const uint16_t*>(val->data);
        out.ple.conv1d = reinterpret_cast<const uint16_t*>(conv->data);
        out.ple.norm_key = reinterpret_cast<const uint16_t*>(nk->data);
        out.ple.norm_query = reinterpret_cast<const uint16_t*>(nq->data);
        out.ple.norm_conv = reinterpret_cast<const uint16_t*>(nc->data);
    }

    // ---- 40 trunk layers ----
    out.layers.resize(Qwen4Config::kLayers);
    out.experts.resize(size_t(Qwen4Config::kLayers) * Qwen4Config::kExperts);
    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        Qwen4LayerHost& L = out.layers[il];
        L.index = il;
        const std::string lp = lm + "layers." + std::to_string(il) + ".";
        const bool has_gdn = out.ckpt.find(lp + "linear_attn.in_proj_qkv.trellis") != nullptr;
        const bool has_qsa = out.ckpt.find(lp + "self_attn.q_proj.trellis") != nullptr;
        if (has_gdn == has_qsa) {
            err = lp + ": layer must be exactly one of linear_attn/self_attn";
            return false;
        }
        L.is_gdn = has_gdn;
        if (has_gdn) {
            ++out.n_gdn;
            GdnLayerHost& g = L.gdn;
            if (!load_dense_exl3(out.ckpt, lp + "linear_attn.in_proj_qkv",
                                 Qwen4Config::kHidden, Qwen4Config::kGdnConvDim, g.in_proj_qkv,
                                 out.dense_bits, err))
                return false;
            if (!load_dense_exl3(out.ckpt, lp + "linear_attn.in_proj_z",
                                 Qwen4Config::kHidden, Qwen4Config::kGdnValueDim, g.in_proj_z,
                                 out.dense_bits, err))
                return false;
            if (!load_dense_exl3(out.ckpt, lp + "linear_attn.out_proj",
                                 Qwen4Config::kGdnValueDim, Qwen4Config::kHidden, g.out_proj,
                                 out.dense_bits, err))
                return false;
            const TensorView* conv = req(out.ckpt, lp + "linear_attn.conv1d.weight", err);
            if (!conv) return false;
            const TensorView* alog = req(out.ckpt, lp + "linear_attn.A_log", err);
            if (!alog) return false;
            const TensorView* dtb = req(out.ckpt, lp + "linear_attn.dt_bias", err);
            if (!dtb) return false;
            const TensorView* ia = req(out.ckpt, lp + "linear_attn.in_proj_a.weight", err);
            if (!ia) return false;
            const TensorView* ib = req(out.ckpt, lp + "linear_attn.in_proj_b.weight", err);
            if (!ib) return false;
            const TensorView* nm = req(out.ckpt, lp + "linear_attn.norm.weight", err);
            if (!nm) return false;
            if (!expect_dtype(*conv, "BF16", err) || !expect_dtype(*alog, "BF16", err) ||
                !expect_dtype(*dtb, "BF16", err) || !expect_dtype(*ia, "F16", err) ||
                !expect_dtype(*ib, "F16", err) || !expect_dtype(*nm, "BF16", err)) return false;
            if (!expect_shape(*conv, {Qwen4Config::kGdnConvDim, 1, Qwen4Config::kGdnConvK}, err)) return false;
            if (!expect_shape(*alog, {Qwen4Config::kGdnHeadsV}, err) ||
                !expect_shape(*dtb, {Qwen4Config::kGdnHeadsV}, err)) return false;
            if (!expect_shape(*ia, {Qwen4Config::kGdnHeadsV, Qwen4Config::kHidden}, err) ||
                !expect_shape(*ib, {Qwen4Config::kGdnHeadsV, Qwen4Config::kHidden}, err)) return false;
            if (!expect_shape(*nm, {Qwen4Config::kGdnDim}, err)) return false;
            g.conv1d = reinterpret_cast<const uint16_t*>(conv->data);
            g.A_log = reinterpret_cast<const uint16_t*>(alog->data);
            g.dt_bias = reinterpret_cast<const uint16_t*>(dtb->data);
            g.in_proj_a = reinterpret_cast<const uint16_t*>(ia->data);
            g.in_proj_b = reinterpret_cast<const uint16_t*>(ib->data);
            g.norm = reinterpret_cast<const uint16_t*>(nm->data);
        } else {
            ++out.n_qsa;
            QsaLayerHost& q = L.qsa;
            if (!load_dense_exl3(out.ckpt, lp + "self_attn.q_proj",
                                 Qwen4Config::kHidden, Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim,
                                 q.q_proj, out.dense_bits, err)) return false;
            if (!load_dense_exl3(out.ckpt, lp + "self_attn.k_proj",
                                 Qwen4Config::kHidden, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim,
                                 q.k_proj, out.dense_bits, err)) return false;
            if (!load_dense_exl3(out.ckpt, lp + "self_attn.v_proj",
                                 Qwen4Config::kHidden, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim,
                                 q.v_proj, out.dense_bits, err)) return false;
            if (!load_dense_exl3(out.ckpt, lp + "self_attn.o_proj",
                                 Qwen4Config::kHeads * Qwen4Config::kHeadDim, Qwen4Config::kHidden,
                                 q.o_proj, out.dense_bits, err)) return false;
            if (!load_dense_exl3(out.ckpt, lp + "self_attn.indexer.index_qk_proj",
                                 Qwen4Config::kHidden,
                                 (Qwen4Config::kIndexerHeads + 1) * Qwen4Config::kIndexerDim,
                                 q.index_qk_proj, out.dense_bits, err)) return false;
            const TensorView* qn = req(out.ckpt, lp + "self_attn.q_norm.weight", err);
            if (!qn) return false;
            const TensorView* kn = req(out.ckpt, lp + "self_attn.k_norm.weight", err);
            if (!kn) return false;
            const TensorView* iq = req(out.ckpt, lp + "self_attn.indexer.q_layernorm.weight", err);
            if (!iq) return false;
            const TensorView* ik = req(out.ckpt, lp + "self_attn.indexer.k_layernorm.weight", err);
            if (!ik) return false;
            if (!expect_dtype(*qn, "BF16", err) || !expect_dtype(*kn, "BF16", err) ||
                !expect_dtype(*iq, "BF16", err) || !expect_dtype(*ik, "BF16", err)) return false;
            if (!expect_shape(*qn, {Qwen4Config::kHeadDim}, err) ||
                !expect_shape(*kn, {Qwen4Config::kHeadDim}, err)) return false;
            if (!expect_shape(*iq, {Qwen4Config::kIndexerDim}, err) ||
                !expect_shape(*ik, {Qwen4Config::kIndexerDim}, err)) return false;
            q.q_norm = reinterpret_cast<const uint16_t*>(qn->data);
            q.k_norm = reinterpret_cast<const uint16_t*>(kn->data);
            q.iq_norm = reinterpret_cast<const uint16_t*>(iq->data);
            q.ik_norm = reinterpret_cast<const uint16_t*>(ik->data);
        }

        // HC mixers
        if (!load_hc_full(out.ckpt, lp + "attn_hyper_connection.", L.hc_attn, true, err)) return false;
        if (!load_hc_full(out.ckpt, lp + "mlp_hyper_connection.", L.hc_mlp, true, err)) return false;

        // Router
        {
            const TensorView* r = req(out.ckpt, lp + "mlp.gate.weight", err);
            if (!r) return false;
            if (!expect_dtype(*r, "F16", err)) return false;
            if (!expect_shape(*r, {Qwen4Config::kExperts, Qwen4Config::kHidden}, err)) return false;
            L.router = reinterpret_cast<const uint16_t*>(r->data);
        }

        // Shared expert
        {
            SharedHost& s = L.shared;
            if (!load_dense_exl3(out.ckpt, lp + "mlp.shared_expert.gate_proj",
                                 Qwen4Config::kHidden, Qwen4Config::kSharedInter, s.gate_proj,
                                 out.dense_bits, err))
                return false;
            if (!load_dense_exl3(out.ckpt, lp + "mlp.shared_expert.up_proj",
                                 Qwen4Config::kHidden, Qwen4Config::kSharedInter, s.up_proj,
                                 out.dense_bits, err))
                return false;
            if (!load_dense_exl3(out.ckpt, lp + "mlp.shared_expert.down_proj",
                                 Qwen4Config::kSharedInter, Qwen4Config::kHidden, s.down_proj,
                                 out.dense_bits, err))
                return false;
            const TensorView* gw = req(out.ckpt, lp + "mlp.shared_expert_gate.weight", err);
            if (!gw) return false;
            if (!expect_dtype(*gw, "F16", err)) return false;
            if (!expect_shape(*gw, {1, Qwen4Config::kHidden}, err)) return false;
            s.gate_weight = reinterpret_cast<const uint16_t*>(gw->data);
        }

        // Routed experts (256 per layer, K=4)
        L.expert_base = il * Qwen4Config::kExperts;
        for (int e = 0; e < Qwen4Config::kExperts; ++e) {
            ExpertHost& ex = out.experts[size_t(L.expert_base + e)];
            ex.expert_id = e;
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            if (!load_exl3_general(out.ckpt, ep + "gate_proj", Qwen4Config::kHidden,
                                   Qwen4Config::kMoeInter, 4, ex.gate, err)) return false;
            if (!load_exl3_general(out.ckpt, ep + "up_proj", Qwen4Config::kHidden,
                                   Qwen4Config::kMoeInter, 4, ex.up, err)) return false;
            if (!load_exl3_general(out.ckpt, ep + "down_proj", Qwen4Config::kMoeInter,
                                   Qwen4Config::kHidden, 4, ex.down, err)) return false;
        }
    }
    if (out.n_gdn != 30 || out.n_qsa != 10) {
        err = "expected 30 GDN + 10 QSA layers, got " + std::to_string(out.n_gdn) + " + " +
              std::to_string(out.n_qsa);
        return false;
    }
    out.total_tensors = out.ckpt.tensor_count() + out.ngram_file->tensors().size();
    return true;
}

bool open_qwen4_model(const std::string& path, Qwen4Model& out, std::string& err) {
    return load_qwen4_schema(path, out, err);
}

bool load_mtp_schema(const std::string& model_dir, MtpModel& out, std::string& err) {
    out = MtpModel{};
    out.file = std::make_unique<SafetensorsFile>();
    const std::string path = model_dir + "/mtp4.safetensors";
    if (!out.file->open(path, 0, err)) return false;
    constexpr size_t kExpectedTensors = 3131;
    // mtp4.safetensors has a 353,359-byte (unpadded) JSON header, so every
    // tensor payload begins at an odd absolute file offset. Realign the whole
    // data section once into an owned 16B-aligned buffer (all relative offsets
    // are multiples of 4) so uint16/uint32/AVX views are properly aligned.
    const auto& file_tvs = out.file->tensors();
    bool need_realign = false;
    for (const auto& tv : file_tvs) {
        if ((tv.data_begin & 1ull) != 0) {
            need_realign = true;
            break;
        }
    }
    std::vector<TensorView> local_tvs;
    const std::vector<TensorView>* tvs_ptr = &file_tvs;
    if (need_realign) {
        uint64_t min_begin = UINT64_MAX, max_end = 0;
        const uint8_t* src_min = nullptr;
        for (const auto& tv : file_tvs) {
            if (tv.data_begin < min_begin) {
                min_begin = tv.data_begin;
                src_min = tv.data;
            }
            if (tv.data_end > max_end) max_end = tv.data_end;
        }
        if (!src_min || max_end < min_begin) {
            err = "mtp4.safetensors: invalid payload bounds";
            return false;
        }
        const size_t len = size_t(max_end - min_begin);
        out.aligned_data = std::make_unique<uint8_t[]>(len);
        std::memcpy(out.aligned_data.get(), src_min, len);
        local_tvs.reserve(file_tvs.size());
        for (const auto& tv : file_tvs) {
            TensorView c = tv;
            c.data = out.aligned_data.get() + (tv.data_begin - min_begin);
            c.data_begin = uint64_t(c.data - out.aligned_data.get());
            c.data_end = c.data_begin + (tv.data_end - tv.data_begin);
            local_tvs.push_back(std::move(c));
        }
        out.file.reset();
        tvs_ptr = &local_tvs;
    }
    const auto& tvs = *tvs_ptr;
    if (tvs.size() != kExpectedTensors) {
        err = "mtp4.safetensors: expected 3131 tensors, got " + std::to_string(tvs.size());
        return false;
    }
    std::unordered_map<std::string_view, const TensorView*> index;
    index.reserve(tvs.size() * 2);
    for (const auto& tv : tvs) index.emplace(std::string_view(tv.name), &tv);
    std::unordered_set<std::string> seen;
    seen.reserve(tvs.size() * 2);
    auto find = [&](const std::string& name) -> const TensorView* {
        auto it = index.find(std::string_view(name));
        if (it == index.end()) return nullptr;
        seen.insert(name);
        return it->second;
    };
    auto load_norm = [&](const std::string& name, const char* dt, int64_t n,
                         const uint16_t*& dst) -> bool {
        const TensorView* tv = req_from(find, name, err);
        if (!tv) return false;
        if (!expect_dtype(*tv, dt, err)) return false;
        if (!expect_shape(*tv, {n}, err)) return false;
        dst = reinterpret_cast<const uint16_t*>(tv->data);
        return true;
    };

    // Input projection norms + K=6 EXL3 fc_embedding / fc_hidden.
    if (!load_norm("mtp.pre_fc_norm_embedding.weight", "BF16", Qwen4Config::kHidden,
                   out.pre_fc_norm_embedding)) return false;
    if (!load_norm("mtp.pre_fc_norm_hidden.weight", "F16", Qwen4Config::kFullDim,
                   out.pre_fc_norm_hidden)) return false;
    if (!load_exl3_general_lk(find, "mtp.fc_embedding", Qwen4Config::kHidden, Qwen4Config::kHidden,
                              6, out.fc_embedding, err)) return false;
    if (!load_exl3_general_lk(find, "mtp.fc_hidden", Qwen4Config::kHidden, Qwen4Config::kHidden, 6,
                              out.fc_hidden, err)) return false;

    // Layer 0: exact QSA + attn/mlp HC + shared expert + router + 256 routed experts.
    const std::string lp = "mtp.layers.0.";
    MtpLayerHost& L = out.layer0;
    QsaLayerHost& q = L.qsa;
    if (!load_exl3_general_lk(find, lp + "self_attn.q_proj", Qwen4Config::kHidden,
                              Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim, 8, q.q_proj, err))
        return false;
    if (!load_exl3_general_lk(find, lp + "self_attn.k_proj", Qwen4Config::kHidden,
                              Qwen4Config::kKvHeads * Qwen4Config::kHeadDim, 8, q.k_proj, err))
        return false;
    if (!load_exl3_general_lk(find, lp + "self_attn.v_proj", Qwen4Config::kHidden,
                              Qwen4Config::kKvHeads * Qwen4Config::kHeadDim, 8, q.v_proj, err))
        return false;
    if (!load_exl3_general_lk(find, lp + "self_attn.o_proj",
                              Qwen4Config::kHeads * Qwen4Config::kHeadDim, Qwen4Config::kHidden, 8,
                              q.o_proj, err)) return false;
    if (!load_exl3_general_lk(find, lp + "self_attn.indexer.index_qk_proj", Qwen4Config::kHidden,
                              (Qwen4Config::kIndexerHeads + 1) * Qwen4Config::kIndexerDim, 8,
                              q.index_qk_proj, err)) return false;
    if (!load_norm(lp + "self_attn.q_norm.weight", "BF16", Qwen4Config::kHeadDim, q.q_norm))
        return false;
    if (!load_norm(lp + "self_attn.k_norm.weight", "BF16", Qwen4Config::kHeadDim, q.k_norm))
        return false;
    if (!load_norm(lp + "self_attn.indexer.q_layernorm.weight", "BF16", Qwen4Config::kIndexerDim,
                   q.iq_norm)) return false;
    if (!load_norm(lp + "self_attn.indexer.k_layernorm.weight", "BF16", Qwen4Config::kIndexerDim,
                   q.ik_norm)) return false;

    if (!load_hc_full_lk(find, lp + "attn_hyper_connection.", L.hc_attn, true, err)) return false;
    if (!load_hc_full_lk(find, lp + "mlp_hyper_connection.", L.hc_mlp, true, err)) return false;

    {
        const TensorView* r = req_from(find, lp + "mlp.gate.weight", err);
        if (!r) return false;
        if (!expect_dtype(*r, "F16", err)) return false;
        if (!expect_shape(*r, {Qwen4Config::kExperts, Qwen4Config::kHidden}, err)) return false;
        L.router = reinterpret_cast<const uint16_t*>(r->data);
    }
    {
        SharedHost& s = L.shared;
        if (!load_exl3_general_lk(find, lp + "mlp.shared_expert.gate_proj",
                                  Qwen4Config::kHidden, Qwen4Config::kSharedInter, 8,
                                  s.gate_proj, err)) return false;
        if (!load_exl3_general_lk(find, lp + "mlp.shared_expert.up_proj", Qwen4Config::kHidden,
                                  Qwen4Config::kSharedInter, 8, s.up_proj, err)) return false;
        if (!load_exl3_general_lk(find, lp + "mlp.shared_expert.down_proj",
                                  Qwen4Config::kSharedInter, Qwen4Config::kHidden, 8,
                                  s.down_proj, err)) return false;
        const TensorView* gw = req_from(find, lp + "mlp.shared_expert_gate.weight", err);
        if (!gw) return false;
        if (!expect_dtype(*gw, "F16", err)) return false;
        if (!expect_shape(*gw, {1, Qwen4Config::kHidden}, err)) return false;
        s.gate_weight = reinterpret_cast<const uint16_t*>(gw->data);
    }
    L.expert_base = 0;
    out.experts.assign(Qwen4Config::kExperts, ExpertHost{});
    for (int e = 0; e < Qwen4Config::kExperts; ++e) {
        ExpertHost& ex = out.experts[size_t(e)];
        ex.expert_id = e;
        const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
        if (!load_exl3_general_lk(find, ep + "gate_proj", Qwen4Config::kHidden,
                                  Qwen4Config::kMoeInter, 4, ex.gate, err)) return false;
        if (!load_exl3_general_lk(find, ep + "up_proj", Qwen4Config::kHidden,
                                  Qwen4Config::kMoeInter, 4, ex.up, err)) return false;
        if (!load_exl3_general_lk(find, ep + "down_proj", Qwen4Config::kMoeInter,
                                  Qwen4Config::kHidden, 4, ex.down, err)) return false;
    }

    // Head HC mixer: mtp.hyper_connection_mixer (hc_norm, down, up; no inject).
    if (!load_hc_full_lk(find, "mtp.hyper_connection_mixer.", out.head_hc, false, err))
        return false;

    if (seen.size() != tvs.size()) {
        err = "mtp4.safetensors: " + std::to_string(tvs.size() - seen.size()) +
              " unexpected/unconsumed tensors";
        return false;
    }
    out.total_tensors = tvs.size();
    return true;
}

}  // namespace q4

// ===========================================================================
// GPU loader (16-thread host pack + upload)
// ===========================================================================
#include "kernels/cpu/cold_expert_avx512.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <mutex>
#include <thread>
#include <type_traits>

namespace q4 {
namespace {

#define Q4_CUDA_TRY(expr)                                                                  \
    do {                                                                                   \
        cudaError_t q4_err__ = (expr);                                                     \
        if (q4_err__ != cudaSuccess)                                                       \
            throw std::runtime_error(std::string(#expr " failed: ") + cudaGetErrorString(q4_err__)); \
    } while (0)

// Quadrant/loop-tiled f16 transposes used when packing HC weights to the arena.
// dst [H=8192][R=256] = src [R][H]^T (input_mix_weight_down).
void transpose_hc_down(uint16_t* dst, const uint16_t* src) {
    constexpr int R = Qwen4Config::kHcRank;      // 256
    constexpr int H = Qwen4Config::kFullDim;     // 8192
    constexpr int TB = 32;
    alignas(32) uint16_t tile[TB * TB];
    alignas(32) uint16_t tr[TB * TB];
    for (int j0 = 0; j0 < H; j0 += TB) {
        for (int r0 = 0; r0 < R; r0 += TB) {
            for (int r = 0; r < TB; ++r)
                std::memcpy(&tile[r * TB], &src[size_t(r0 + r) * H + size_t(j0)], TB * 2);
            dense_pack_transpose32x32_u16_host(tr, tile);
            for (int j = 0; j < TB; ++j)
                std::memcpy(dst + size_t(j0 + j) * R + size_t(r0), &tr[j * TB], TB * 2);
        }
    }
}

// dst [R=256][H=8192] = src [H][R]^T (input_mix_weight_up).
void transpose_hc_up(uint16_t* dst, const uint16_t* src) {
    constexpr int R = Qwen4Config::kHcRank;      // 256
    constexpr int H = Qwen4Config::kFullDim;     // 8192
    constexpr int TB = 32;
    alignas(32) uint16_t tile[TB * TB];
    alignas(32) uint16_t tr[TB * TB];
    for (int j0 = 0; j0 < H; j0 += TB) {
        for (int r0 = 0; r0 < R; r0 += TB) {
            for (int j = 0; j < TB; ++j)
                std::memcpy(&tile[j * TB], &src[size_t(j0 + j) * R + size_t(r0)], TB * 2);
            dense_pack_transpose32x32_u16_host(tr, tile);
            for (int r = 0; r < TB; ++r)
                std::memcpy(dst + size_t(r0 + r) * H + size_t(j0), &tr[r * TB], TB * 2);
        }
    }
}

static const int32_t* exl3_off_tbl() {
    static int32_t o[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (int p = 0; p < 256; ++p) {
            const int t = p >> 3, j = p & 7;
            const int rm = 2 * (t & 3) + (j & 1) + 8 * ((j >> 1) & 1);
            const int cm = (t >> 2) + 8 * ((j >> 2) & 1);
            o[p] = cm * 128 + rm;
        }
    });
    return o;
}

// ===========================================================================
// Phase 8F: ISA-dispatched dense packer + Phase 8B/P8A O7 AVX-512 fast path.
// Baseline build flags (AVX2+FMA+F16C) compile the O7 AVX-512 kernels under a
// GCC target pragma and select them at runtime (cpu_isa(); Q4_CPU_ISA override).
// The AVX2/scalar fallback below is byte-identical (verified by
// citrus_portability_test digests across avx512/avx2/scalar).
// ===========================================================================
#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")
void dense_pack_fwht128_avx512(float* v) {
    alignas(64) static const int32_t kX1[16] = {1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14};
    alignas(64) static const int32_t kX2[16] = {2, 3, 0, 1, 6, 7, 4, 5, 10, 11, 8, 9, 14, 15, 12, 13};
    alignas(64) static const int32_t kX4[16] = {4, 5, 6, 7, 0, 1, 2, 3, 12, 13, 14, 15, 8, 9, 10, 11};
    alignas(64) static const int32_t kX8[16] = {8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7};
    const __m512i idx[4] = {_mm512_load_si512(kX1), _mm512_load_si512(kX2),
                            _mm512_load_si512(kX4), _mm512_load_si512(kX8)};
    const __mmask16 masks[4] = {__mmask16(0xAAAA), __mmask16(0xCCCC), __mmask16(0xF0F0),
                                __mmask16(0xFF00)};
    __m512 z[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) z[k] = _mm512_loadu_ps(v + 16 * k);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            const __m512 p = _mm512_permutexvar_ps(idx[st], z[k]);
            z[k] = _mm512_mask_blend_ps(masks[st], _mm512_add_ps(z[k], p), _mm512_sub_ps(p, z[k]));
        }
    }
#pragma unroll
    for (int b = 0; b < 3; ++b) {
        const int step = 1 << b;
#pragma unroll
        for (int base = 0; base < 8; base += 2 * step) {
#pragma unroll
            for (int i = 0; i < step; ++i) {
                const __m512 a = z[base + i];
                const __m512 c = z[base + i + step];
                z[base + i] = _mm512_add_ps(a, c);
                z[base + i + step] = _mm512_sub_ps(a, c);
            }
        }
    }
    const __m512 scale = _mm512_set1_ps(0.08838834764831845f);
#pragma unroll
    for (int k = 0; k < 8; ++k) _mm512_storeu_ps(v + 16 * k, _mm512_mul_ps(z[k], scale));
}

// ------------------------------------------------------------ transpose ----
static inline void transpose16x16_avx512(const __m512 r[16], __m512 o[16]) {
    __m512 t[16], u[16];
#pragma unroll
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
#pragma unroll
    for (int i = 0; i < 16; i += 4) {
        u[i] = _mm512_shuffle_ps(t[i], t[i + 2], 0x44);
        u[i + 1] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0x44);
        u[i + 2] = _mm512_shuffle_ps(t[i], t[i + 2], 0xEE);
        u[i + 3] = _mm512_shuffle_ps(t[i + 1], t[i + 3], 0xEE);
    }
    // u[rg*4 + j] lane L holds rows rg*4..rg*4+3 at column 4L + kcol(j)
    // with j={0,1,2,3} -> kcol={0,2,1,3}.
    static constexpr int kcol[4] = {0, 2, 1, 3};
    static const int32_t sel1[4][16] = {
        {0, 1, 2, 3, 16, 17, 18, 19, 0, 1, 2, 3, 16, 17, 18, 19},
        {4, 5, 6, 7, 20, 21, 22, 23, 4, 5, 6, 7, 20, 21, 22, 23},
        {8, 9, 10, 11, 24, 25, 26, 27, 8, 9, 10, 11, 24, 25, 26, 27},
        {12, 13, 14, 15, 28, 29, 30, 31, 12, 13, 14, 15, 28, 29, 30, 31},
    };
    static const int32_t sel2[16] = {0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23};
    const __m512i sel2v = _mm512_loadu_si512(sel2);
#pragma unroll
    for (int L = 0; L < 4; ++L) {
        const __m512i s1 = _mm512_loadu_si512(sel1[L]);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            __m512 p = _mm512_permutex2var_ps(u[j], s1, u[4 + j]);
            __m512 q = _mm512_permutex2var_ps(u[8 + j], s1, u[12 + j]);
            o[4 * L + kcol[j]] = _mm512_permutex2var_ps(p, sel2v, q);
        }
    }
}

static inline void transpose128_f32_avx512(const float* src, float* dst) {
    for (int rb = 0; rb < 8; ++rb) {
        for (int cb = 0; cb < 8; ++cb) {
            __m512 r[16], o[16];
#pragma unroll
            for (int i = 0; i < 16; ++i)
                r[i] = _mm512_loadu_ps(src + (rb * 16 + i) * 128 + cb * 16);
            transpose16x16_avx512(r, o);
#pragma unroll
            for (int j = 0; j < 16; ++j)
                _mm512_storeu_ps(dst + (cb * 16 + j) * 128 + rb * 16, o[j]);
        }
    }
}

// -------------------------------------------------------------- quant32 ----
static inline uint16_t f32_to_f16_hw(float f) {
    return uint16_t(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}
static inline float f16_to_f32_hw(uint16_t h) { return _cvtsh_ss(h); }

static inline uint16_t quant32_f32_avx512(const float* v, float fdiv, int qlim, int8_t* qout) {
    __m512 v0 = _mm512_loadu_ps(v);
    __m512 v1 = _mm512_loadu_ps(v + 16);
    const __m512i absmask = _mm512_set1_epi32(0x7fffffff);
    __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), absmask));
    __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), absmask));
    float bmax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
    const uint16_t scb = f32_to_f16_hw(bmax / fdiv);
    const float sc = f16_to_f32_hw(scb);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    const __m512 vinv = _mm512_set1_ps(inv);
    __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv));
    __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv));
    const __m512i lo = _mm512_set1_epi32(-qlim);
    const __m512i hi = _mm512_set1_epi32(qlim);
    q0 = _mm512_min_epi32(_mm512_max_epi32(q0, lo), hi);
    q1 = _mm512_min_epi32(_mm512_max_epi32(q1, lo), hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qout), _mm512_cvtepi32_epi8(q0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qout + 16), _mm512_cvtepi32_epi8(q1));
    return scb;
}

static inline uint16_t quant32_f16_avx512(const uint16_t* p, float fdiv, int qlim,
                                          int8_t* qout) {
    __m256i h0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m256i h1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + 16));
    __m512 v0 = _mm512_cvtph_ps(h0);
    __m512 v1 = _mm512_cvtph_ps(h1);
    const __m512i absmask = _mm512_set1_epi32(0x7fffffff);
    __m512 a0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v0), absmask));
    __m512 a1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v1), absmask));
    float bmax = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
    const uint16_t scb = f32_to_f16_hw(bmax / fdiv);
    const float sc = f16_to_f32_hw(scb);
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    const __m512 vinv = _mm512_set1_ps(inv);
    __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, vinv));
    __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, vinv));
    const __m512i lo = _mm512_set1_epi32(-qlim);
    const __m512i hi = _mm512_set1_epi32(qlim);
    q0 = _mm512_min_epi32(_mm512_max_epi32(q0, lo), hi);
    q1 = _mm512_min_epi32(_mm512_max_epi32(q1, lo), hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qout), _mm512_cvtepi32_epi8(q0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(qout + 16), _mm512_cvtepi32_epi8(q1));
    return scb;
}

static inline void decode_k8_tile_avx512(const uint16_t* tile, float* A, int out_base, int in_base) {
    alignas(64) uint8_t Bp[272];
    const __m128i shuf128 = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    const __m512i shuf = _mm512_broadcast_i32x4(shuf128);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        __m512i raw = _mm512_loadu_si512(tile + c * 32);
        _mm512_storeu_si512(Bp + 1 + c * 64, _mm512_shuffle_epi8(raw, shuf));
    }
    Bp[0] = Bp[256];
    const float* lut = mul1_lut_f32();
    const int32_t* ot = exl3_off_tbl();
    float* Ab = A + out_base * 128 + in_base;
#pragma unroll 4
    for (int p = 0; p < 256; ++p) {
        const uint32_t st = (uint32_t(Bp[p]) << 8) | uint32_t(Bp[p + 1]);
        Ab[ot[p]] = lut[st];
    }
}

static inline void decode_k6_tile_avx512(const uint16_t* tile, float* A, int out_base, int in_base,
                                  const int* k6_w0, const int* k6_w1, const int* k6_sh) {
    const float* lut = mul1_lut_f32();
    const int32_t* ot = exl3_off_tbl();
    uint32_t w[48];
    for (int q = 0; q < 48; ++q)
        w[q] = uint32_t(tile[2 * q]) | (uint32_t(tile[2 * q + 1]) << 16);
    float* Ab = A + out_base * 128 + in_base;
#pragma unroll 4
    for (int p = 0; p < 256; ++p) {
        const uint64_t ab = (uint64_t(w[k6_w0[p]]) << 32) | uint64_t(w[k6_w1[p]]);
        const uint32_t st = uint32_t((ab >> k6_sh[p]) & 0xFFFFu);
        Ab[ot[p]] = lut[st];
    }
}

// --------------------------------------------------- sub8 block packing ----
static inline void pack_sub8_block_avx512(const float* M, int ob, int ib, int I, DenseQuant quant,
                                   uint8_t* dst_w, uint16_t* dst_sc, uint8_t* dst_hi) {
    const int nb = I / 32;
    const int qlim = quant == Q4 ? 7 : (quant == Q5 ? 15 : 31);
    const float fdiv = float(qlim);
    uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
    uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst_sc);
    uint16_t* hi16 = reinterpret_cast<uint16_t*>(dst_hi);
    uint32_t* hi32 = reinterpret_cast<uint32_t*>(dst_hi);
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    const __m256i m03 = _mm256_set1_epi8(3);
    const __m256i perm8 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const __m256i w04 = _mm256_set1_epi16(0x0401);
    const __m256i w16 = _mm256_set1_epi32(0x00100001);
    const __m128i shuf = _mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15);
    alignas(32) int8_t qv[16][32];
    for (int og = 0; og < 8; ++og) {
        const int tile = ob * 8 + og;
        for (int b = 0; b < 4; ++b) {
            const int kb = ib * 4 + b;
            uint16_t scb[16];
            // Two-pass batching: compute all 16 block maxes (independent), then
            // scales, then quantize with precomputed inverses -> hides the
            // reduction/div/cvt latency chain across rows.
            float bmax[16];
            for (int r = 0; r < 16; ++r) {
                const float* rowp = M + (og * 16 + r) * 128 + b * 32;
                __m512 v0 = _mm512_loadu_ps(rowp);
                __m512 v1 = _mm512_loadu_ps(rowp + 16);
                const __m512i absmask = _mm512_set1_epi32(0x7fffffff);
                __m512 a0 = _mm512_castsi512_ps(
                    _mm512_and_si512(_mm512_castps_si512(v0), absmask));
                __m512 a1 = _mm512_castsi512_ps(
                    _mm512_and_si512(_mm512_castps_si512(v1), absmask));
                bmax[r] = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
            }
            float invs[16];
            for (int r = 0; r < 16; ++r) {
                scb[r] = f32_to_f16_hw(bmax[r] / fdiv);
                const float sc = f16_to_f32_hw(scb[r]);
                invs[r] = sc > 0.0f ? 1.0f / sc : 0.0f;
            }
            const __m512i lo = _mm512_set1_epi32(-qlim);
            const __m512i hi = _mm512_set1_epi32(qlim);
            for (int r = 0; r < 16; ++r) {
                const float* rowp = M + (og * 16 + r) * 128 + b * 32;
                const __m512 vinv = _mm512_set1_ps(invs[r]);
                __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(rowp), vinv));
                __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(rowp + 16), vinv));
                q0 = _mm512_min_epi32(_mm512_max_epi32(q0, lo), hi);
                q1 = _mm512_min_epi32(_mm512_max_epi32(q1, lo), hi);
                _mm_store_si128(reinterpret_cast<__m128i*>(qv[r]), _mm512_cvtepi32_epi8(q0));
                _mm_store_si128(reinterpret_cast<__m128i*>(qv[r] + 16),
                                _mm512_cvtepi32_epi8(q1));
            }
            const size_t key = size_t(tile) * size_t(nb) + size_t(kb);
            for (int g = 0; g < 8; ++g) {
                __m256i q0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qv[g]));
                __m256i q1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(qv[g + 8]));
                __m256i comb = _mm256_or_si256(
                    _mm256_and_si256(q0, mask0f),
                    _mm256_slli_epi16(_mm256_and_si256(q1, mask0f), 4));
                __m256i pk = _mm256_permutevar8x32_epi32(comb, perm8);
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(wp32 + (key * 32 + size_t(g * 4)) * 2), pk);
                const uint32_t scv = uint32_t(scb[g]) | (uint32_t(scb[g + 8]) << 16);
                std::memcpy(sc16 + (key * 8 + size_t(g)) * 2, &scv, 4);
                if (quant == Q5) {
                    const uint32_t mg = uint32_t(_mm256_movemask_epi8(q0));
                    const uint32_t m8 = uint32_t(_mm256_movemask_epi8(q1));
                    uint64_t h64 = 0;
                    for (int t = 0; t < 4; ++t) {
                        const uint32_t h = ((mg >> (4 * t)) & 0xFu)
                                         | (((m8 >> (4 * t)) & 0xFu) << 4)
                                         | (((mg >> (16 + 4 * t)) & 0xFu) << 8)
                                         | (((m8 >> (16 + 4 * t)) & 0xFu) << 12);
                        h64 |= uint64_t(h) << (16 * t);
                    }
                    std::memcpy(hi16 + key * 32 + size_t(g * 4), &h64, 8);
                } else if (quant == Q6) {
                    __m256i c0 = _mm256_and_si256(_mm256_srli_epi16(q0, 4), m03);
                    __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(q1, 4), m03);
                    __m256i r0 = _mm256_madd_epi16(_mm256_maddubs_epi16(c0, w04), w16);
                    __m256i r1 = _mm256_madd_epi16(_mm256_maddubs_epi16(c1, w04), w16);
                    __m128i A8 = _mm256_cvtepi32_epi8(r0);
                    __m128i B8 = _mm256_cvtepi32_epi8(r1);
                    __m128i AB = _mm_unpacklo_epi8(A8, B8);
                    __m128i hbytes = _mm_shuffle_epi8(AB, shuf);
                    std::memcpy(hi32 + key * 32 + size_t(g * 4), &hbytes, 16);
                }
            }
        }
    }
}

static inline void pack_q8_block_avx512(const float* M, int ob, int ib, int I, uint8_t* dst_w,
                                 uint16_t* dst_sc) {
    const int nb = I / 32;
    uint8_t* wb = dst_w;
    uint16_t* sc16 = dst_sc;
    alignas(32) int8_t qv[16][32];
    for (int og = 0; og < 8; ++og) {
        const int tile = ob * 8 + og;
        for (int b = 0; b < 4; ++b) {
            const int kb = ib * 4 + b;
            uint16_t scb[16];
            float bmax[16];
            for (int r = 0; r < 16; ++r) {
                const float* rowp = M + (og * 16 + r) * 128 + b * 32;
                __m512 v0 = _mm512_loadu_ps(rowp);
                __m512 v1 = _mm512_loadu_ps(rowp + 16);
                const __m512i absmask = _mm512_set1_epi32(0x7fffffff);
                __m512 a0 = _mm512_castsi512_ps(
                    _mm512_and_si512(_mm512_castps_si512(v0), absmask));
                __m512 a1 = _mm512_castsi512_ps(
                    _mm512_and_si512(_mm512_castps_si512(v1), absmask));
                bmax[r] = _mm512_reduce_max_ps(_mm512_max_ps(a0, a1));
            }
            float invs[16];
            for (int r = 0; r < 16; ++r) {
                scb[r] = f32_to_f16_hw(bmax[r] / 127.0f);
                const float sc = f16_to_f32_hw(scb[r]);
                invs[r] = sc > 0.0f ? 1.0f / sc : 0.0f;
            }
            const __m512i lo = _mm512_set1_epi32(-127);
            const __m512i hi = _mm512_set1_epi32(127);
            for (int r = 0; r < 16; ++r) {
                const float* rowp = M + (og * 16 + r) * 128 + b * 32;
                const __m512 vinv = _mm512_set1_ps(invs[r]);
                __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(rowp), vinv));
                __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(rowp + 16), vinv));
                q0 = _mm512_min_epi32(_mm512_max_epi32(q0, lo), hi);
                q1 = _mm512_min_epi32(_mm512_max_epi32(q1, lo), hi);
                _mm_store_si128(reinterpret_cast<__m128i*>(qv[r]), _mm512_cvtepi32_epi8(q0));
                _mm_store_si128(reinterpret_cast<__m128i*>(qv[r] + 16),
                                _mm512_cvtepi32_epi8(q1));
            }
            const size_t key = size_t(tile) * size_t(nb) + size_t(kb);
            for (int g = 0; g < 8; ++g) {
                const __m128i q0 = _mm_load_si128(reinterpret_cast<const __m128i*>(qv[g]));
                const __m128i q0h = _mm_load_si128(reinterpret_cast<const __m128i*>(qv[g] + 16));
                const __m128i q1 = _mm_load_si128(reinterpret_cast<const __m128i*>(qv[8 + g]));
                const __m128i q1h = _mm_load_si128(reinterpret_cast<const __m128i*>(qv[8 + g] + 16));
                const __m128i t0 = _mm_unpacklo_epi32(q0, q1);
                const __m128i t1 = _mm_unpackhi_epi32(q0, q1);
                const __m128i t2 = _mm_unpacklo_epi32(q0h, q1h);
                const __m128i t3 = _mm_unpackhi_epi32(q0h, q1h);
                const __m128i c0 = _mm_unpacklo_epi64(t0, t2);
                const __m128i c1 = _mm_unpackhi_epi64(t0, t2);
                const __m128i c2 = _mm_unpacklo_epi64(t1, t3);
                const __m128i c3 = _mm_unpackhi_epi64(t1, t3);
                uint8_t* out = wb + (key * 32 + size_t(g * 4)) * 16;
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out), c0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 16), c1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 32), c2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(out + 48), c3);
                const uint32_t scv = uint32_t(scb[g]) | (uint32_t(scb[g + 8]) << 16);
                std::memcpy(sc16 + (key * 8 + size_t(g)) * 2, &scv, 4);
            }
        }
    }
}

static void reconstruct_exl3_matrix_avx512(const Exl3MatrixHost& m, bool to_q8, uint8_t* dst,
                                    uint8_t* dst_wres = nullptr,
                                    uint16_t* dst_rscale = nullptr,
                                    uint16_t* dst_sc_override = nullptr,
                                    DenseQuant quant = Q8, uint8_t* dst_hi = nullptr) {
    (void)dst_wres;
    (void)dst_rscale;
    const int I = m.I, O = m.O;
    const int TO = O / 16;
    static int k6_w0[256], k6_w1[256], k6_sh[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (int p = 0; p < 256; ++p) {
            const int W = 48;
            const int b1 = (p + 1) * 6 + 256 * 6;
            const int q1 = (b1 - 1) >> 5;
            const int q0 = (b1 - 16) >> 5;
            k6_w1[p] = q1 % W;
            k6_w0[p] = q0 % W;
            k6_sh[p] = (q1 + 1) * 32 - b1;
        }
    });
    if (m.bits != 6 && m.bits != 8) {
        throw std::runtime_error("reconstruct_exl3_matrix: unsupported dense EXL3 bits=" +
                                 std::to_string(m.bits));
    }
    std::vector<float> abuf(128 * 128), tbuf(128 * 128), mbuf(128 * 128);
    float* A = abuf.data();
    float* T = tbuf.data();
    float* M = mbuf.data();
    // Precompute the per-column/per-row scale vectors once (hardware F16C).
    std::vector<float> suh_all(static_cast<size_t>(I)), svh_all(static_cast<size_t>(O));
    for (int i = 0; i < I; i += 16) {
        __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.suh + i));
        _mm512_storeu_ps(suh_all.data() + i, _mm512_cvtph_ps(h));
    }
    for (int o = 0; o < O; o += 16) {
        __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(m.svh + o));
        _mm512_storeu_ps(svh_all.data() + o, _mm512_cvtph_ps(h));
    }
    uint8_t* dst_w = dst;
    const bool sub8 = quant != Q8;
    uint16_t* dst_sc = dst_sc_override
                           ? dst_sc_override
                           : reinterpret_cast<uint16_t*>(dst + size_t(O) * I / (sub8 ? 2u : 1u));
    uint16_t* dst_h = reinterpret_cast<uint16_t*>(dst);
    for (int ob = 0; ob < O / 128; ++ob) {
        const float* svh_f32 = svh_all.data() + size_t(ob) * 128;
        for (int ib = 0; ib < I / 128; ++ib) {
            const float* suh_f32 = suh_all.data() + size_t(ib) * 128;
            // Decode 8x8 tiles (128 out x 128 in) into A[out][in].
            for (int ot = 0; ot < 8; ++ot) {
                const int tb = ob * 8 + ot;
                for (int it = 0; it < 8; ++it) {
                    const int ta = ib * 8 + it;
                    const uint16_t* tile =
                        m.trellis + (size_t(ta) * TO + tb) * size_t(m.tile_words);
                    if (m.bits == 8) {
                        decode_k8_tile_avx512(tile, A, ot * 16, it * 16);
                    } else {
                        decode_k6_tile_avx512(tile, A, ot * 16, it * 16, k6_w0, k6_w1, k6_sh);
                    }
                }
            }
            // Right transform H_I and suh: per output row.
            for (int o = 0; o < 128; ++o) {
                float* row = A + o * 128;
                dense_pack_fwht128_avx512(row);
                for (int i = 0; i < 128; i += 16) {
                    __m512 v = _mm512_loadu_ps(row + i);
                    __m512 s = _mm512_loadu_ps(suh_f32 + i);
                    _mm512_storeu_ps(row + i, _mm512_mul_ps(v, s));
                }
            }
            // Transpose to T[in][out].
            transpose128_f32_avx512(A, T);
            // Left transform H_O and svh: per input row of T.
            for (int i = 0; i < 128; ++i) {
                float* row = T + i * 128;
                dense_pack_fwht128_avx512(row);
                for (int o = 0; o < 128; o += 16) {
                    __m512 v = _mm512_loadu_ps(row + o);
                    __m512 s = _mm512_loadu_ps(svh_f32 + o);
                    _mm512_storeu_ps(row + o, _mm512_mul_ps(v, s));
                }
            }
            // Transpose back to M[out][in].
            transpose128_f32_avx512(T, M);
            if (to_q8 && sub8) {
                pack_sub8_block_avx512(M, ob, ib, I, quant, dst_w, dst_sc, dst_hi);
            } else if (to_q8) {
                pack_q8_block_avx512(M, ob, ib, I, dst_w, dst_sc);
            } else {
                for (int o = 0; o < 128; ++o) {
                    const int orow = ob * 128 + o;
                    uint16_t* hrow = dst_h + size_t(orow) * I + ib * 128;
                    const float* row = M + o * 128;
                    for (int i = 0; i < 128; i += 16) {
                        __m512 v = _mm512_loadu_ps(row + i);
                        __m256i h =
                            _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                        _mm256_storeu_si256(reinterpret_cast<__m256i*>(hrow + i), h);
                    }
                }
            }
        }
    }
}

static void quantize_f16_rows_avx512(const uint16_t* src, int o0, int o1, int I, int8_t* dst_w,
                              uint16_t* dst_sc, bool packed) {
    const int nb = I / 32;
    uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
    alignas(32) int8_t qbuf[32];
    for (int o = o0; o < o1; ++o) {
        const uint16_t* srow = src + size_t(o) * I;
        int8_t* wrow = packed ? nullptr : dst_w + size_t(o) * I;
        uint16_t* scrow = packed ? nullptr : dst_sc + size_t(o) * nb;
        const int tile = o >> 4;
        const int rin = o & 15;
        const int g = rin & 7;
        const int half = rin >> 3;
        for (int b = 0; b < nb; ++b) {
            const uint16_t scb = quant32_f16_avx512(srow + b * 32, 127.0f, 127, qbuf);
            if (packed) {
                const size_t key = size_t(tile) * size_t(nb) + size_t(b);
                const uint32_t* words = reinterpret_cast<const uint32_t*>(qbuf);
                for (int t = 0; t < 4; ++t) {
                    const int lane = g * 4 + t;
                    uint32_t* u4 = wp32 + (key * 32 + size_t(lane)) * 4;
                    u4[half] = words[t];
                    u4[2 + half] = words[t + 4];
                }
                dst_sc[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
            } else {
                scrow[b] = scb;
                std::memcpy(wrow + b * 32, qbuf, 32);
            }
        }
    }
}

#pragma GCC pop_options

// ---- AVX2 / scalar dense-pack primitives (Phase 8F portability) ----
void dense_pack_fwht128_avx2(float* v) {
    alignas(32) static const int32_t kX1[8] = {1, 0, 3, 2, 5, 4, 7, 6};
    alignas(32) static const int32_t kX2[8] = {2, 3, 0, 1, 6, 7, 4, 5};
    alignas(32) static const int32_t kX4[8] = {4, 5, 6, 7, 0, 1, 2, 3};
    const __m256i i1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kX1));
    const __m256i i2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kX2));
    const __m256i i4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(kX4));
    const __m256 m1 = _mm256_castsi256_ps(
        _mm256_setr_epi32(0, INT32_MIN, 0, INT32_MIN, 0, INT32_MIN, 0, INT32_MIN));
    const __m256 m2 = _mm256_castsi256_ps(
        _mm256_setr_epi32(0, 0, INT32_MIN, INT32_MIN, 0, 0, INT32_MIN, INT32_MIN));
    const __m256 m4 = _mm256_castsi256_ps(
        _mm256_setr_epi32(0, 0, 0, 0, INT32_MIN, INT32_MIN, INT32_MIN, INT32_MIN));
    for (int k = 0; k < 128; k += 8) {
        __m256 z = _mm256_loadu_ps(v + k);
        __m256 p = _mm256_permutevar8x32_ps(z, i1);
        z = _mm256_blendv_ps(_mm256_add_ps(z, p), _mm256_sub_ps(p, z), m1);
        p = _mm256_permutevar8x32_ps(z, i2);
        z = _mm256_blendv_ps(_mm256_add_ps(z, p), _mm256_sub_ps(p, z), m2);
        p = _mm256_permutevar8x32_ps(z, i4);
        z = _mm256_blendv_ps(_mm256_add_ps(z, p), _mm256_sub_ps(p, z), m4);
        _mm256_storeu_ps(v + k, z);
    }
    for (int len = 8; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += 2 * len) {
            for (int j = 0; j < len; j += 8) {
                const __m256 a = _mm256_loadu_ps(v + i + j);
                const __m256 b = _mm256_loadu_ps(v + i + j + len);
                _mm256_storeu_ps(v + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(v + i + j + len, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 scale = _mm256_set1_ps(0.08838834764831845f);
    for (int k = 0; k < 128; k += 8)
        _mm256_storeu_ps(v + k, _mm256_mul_ps(_mm256_loadu_ps(v + k), scale));
}

void dense_pack_fwht128_scalar(float* v) {
    for (int len = 1; len < 128; len <<= 1) {
        for (int i = 0; i < 128; i += len << 1) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j];
                const float b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    constexpr float s = 0.08838834764831845f;
    for (int i = 0; i < 128; ++i) v[i] *= s;
}

// Reconstruct one EXL3 matrix blockwise (128x128 output/input blocks).
// Supports the two checkpoint dense rates: K=8 (4.17bpw) and K=6 (4.00bpw-sc).
// Produces either Q8 (per-row int8 + fp16 scale/32) or FP16 row-major [O][I].
// When dst_wres/dst_rscale are non-null the Q8 path also packs a signed 4-bit
// per-32-block weight residual (decoded by q8_gemv_kernel<RES=true>).
// P5B-3B-1: dst_sc_override lets a matrix be reconstructed into a view of a
// larger contiguous packed weight buffer (GDN qkvz: qkv at tile offset 0, z at
// tile offset 8192/16, scales packed together in one [O0+O1][I/32] array).
static void reconstruct_exl3_matrix_scalar(const Exl3MatrixHost& m, bool to_q8, uint8_t* dst,
                             uint8_t* dst_wres = nullptr, uint16_t* dst_rscale = nullptr,
                             uint16_t* dst_sc_override = nullptr, DenseQuant quant = Q8,
                             uint8_t* dst_hi = nullptr) {
    (void)dst_wres;
    (void)dst_rscale;
    const int I = m.I, O = m.O;
    const int TI = I / 16, TO = O / 16;
    const float* lut = mul1_lut_f32();
    static int rmap[256], cmap[256];
    static int k6_w0[256], k6_w1[256], k6_sh[256];
    static std::once_flag once;
    std::call_once(once, [] {
        for (int p = 0; p < 256; ++p) {
            const int t = p >> 3, j = p & 7;
            rmap[p] = 2 * (t & 3) + (j & 1) + 8 * ((j >> 1) & 1);
            cmap[p] = (t >> 2) + 8 * ((j >> 2) & 1);
            // EXL3 circular trellis 16-bit state window (MSB-first u32 words)
            // for K=6 (48 u32 words per 16x16 tile, one wrap added).
            const int W = 48;
            const int b1 = (p + 1) * 6 + 256 * 6;
            const int q1 = (b1 - 1) >> 5;
            const int q0 = (b1 - 16) >> 5;
            k6_w1[p] = q1 % W;
            k6_w0[p] = q0 % W;
            k6_sh[p] = (q1 + 1) * 32 - b1;
        }
    });
    if (m.bits != 6 && m.bits != 8) {
        throw std::runtime_error("reconstruct_exl3_matrix: unsupported dense EXL3 bits=" +
                                 std::to_string(m.bits));
    }
    std::vector<float> abuf(128 * 128), tbuf(128 * 128);
    float* A = abuf.data();
    float* T = tbuf.data();
    uint8_t* dst_w = dst;
    // P5B-4: sub-8-bit modes pack rows*cols/2 lo4 weight bytes before the
    // scale table; Q8_0 packs rows*cols. dst_sc_override (GDN qkvz) always
    // supplies the exact scale base regardless of packing.
    const bool sub8 = quant != Q8;
    uint16_t* dst_sc = dst_sc_override
                           ? dst_sc_override
                           : reinterpret_cast<uint16_t*>(dst + size_t(O) * I / (sub8 ? 2u : 1u));
    uint16_t* dst_h = reinterpret_cast<uint16_t*>(dst);
    for (int ob = 0; ob < O / 128; ++ob) {
        for (int ib = 0; ib < I / 128; ++ib) {
            // Decode 8x8 tiles (128 out x 128 in) into A[out_local][in_local].
            for (int ot = 0; ot < 8; ++ot) {
                const int tb = ob * 8 + ot;
                for (int it = 0; it < 8; ++it) {
                    const int ta = ib * 8 + it;
                    const uint16_t* tile =
                        m.trellis + (size_t(ta) * TO + tb) * size_t(m.tile_words);
                    const int out_base = ot * 16;
                    const int in_base = it * 16;
                    if (m.bits == 8) {
                        uint8_t B[256];
                        for (int q = 0; q < 64; ++q) {
                            uint32_t w = uint32_t(tile[2 * q]) | (uint32_t(tile[2 * q + 1]) << 16);
                            w = __builtin_bswap32(w);
                            std::memcpy(B + 4 * q, &w, 4);
                        }
                        uint8_t prev = B[255];
                        for (int p = 0; p < 256; ++p) {
                            const uint8_t cur = B[p];
                            const uint32_t st = (uint32_t(prev) << 8) | cur;
                            prev = cur;
                            A[(out_base + cmap[p]) * 128 + (in_base + rmap[p])] = lut[st];
                        }
                    } else {  // K=6 (4.00bpw-sc)
                        uint32_t w[48];
                        for (int q = 0; q < 48; ++q)
                            w[q] = uint32_t(tile[2 * q]) | (uint32_t(tile[2 * q + 1]) << 16);
                        for (int p = 0; p < 256; ++p) {
                            const uint64_t ab =
                                (uint64_t(w[k6_w0[p]]) << 32) | uint64_t(w[k6_w1[p]]);
                            const uint32_t st = uint32_t((ab >> k6_sh[p]) & 0xFFFFu);
                            A[(out_base + cmap[p]) * 128 + (in_base + rmap[p])] = lut[st];
                        }
                    }
                }
            }
            // Right transform H_I and suh: per output row.
            alignas(64) float suh_f[128];
            dense_pack_f16_to_f32_host(m.suh + ib * 128, suh_f, 128);
            for (int o = 0; o < 128; ++o) {
                float* row = A + o * 128;
                dense_pack_fwht128_host(row);
                for (int i = 0; i < 128; ++i) row[i] *= suh_f[i];
            }
            // Transpose to T[in][out].
            for (int o = 0; o < 128; ++o) {
                const float* row = A + o * 128;
                for (int i = 0; i < 128; ++i) T[i * 128 + o] = row[i];
            }
            // Left transform H_O and svh: per input column stored as T row.
            alignas(64) float svh_f[128];
            dense_pack_f16_to_f32_host(m.svh + ob * 128, svh_f, 128);
            for (int i = 0; i < 128; ++i) {
                float* row = T + i * 128;
                dense_pack_fwht128_host(row);
                for (int o = 0; o < 128; ++o) row[o] *= svh_f[o];
            }
            // Write out: M[o][i] = T[i][o].
            if (to_q8 && sub8) {
                // P5B-4: packed sub-8-bit dense weights (same m16n8k32 tile
                // layout as Q8_0): lo4 uint2 per lane (p0,p1; each byte =
                // low nibble row g | high nibble row g+8) plus a separate
                // coalesced high-bit plane for Q5 (uint16: 1 sign bit/value)
                // or Q6 (uint32: 2 high bits/value), and the identical
                // half2 [tile][nb][8] f16 scale table. Scales: Q4 max/7,
                // Q5 max/15, Q6 max/31; signed two's-complement clamp.
                const int nb = I / 32;
                const int qlim = quant == Q4 ? 7 : (quant == Q5 ? 15 : 31);
                const float fdiv = float(qlim);
                uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
                uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst_sc);
                uint16_t* hi16 = reinterpret_cast<uint16_t*>(dst_hi);
                uint32_t* hi32 = reinterpret_cast<uint32_t*>(dst_hi);
                for (int og = 0; og < 8; ++og) {
                    int8_t qv[16][128];
                    for (int r = 0; r < 16; ++r) {
                        const int o = og * 16 + r;
                        const int orow = ob * 128 + o;
                        float vals[128];
                        for (int i = 0; i < 128; ++i) vals[i] = T[i * 128 + o];
                        const int tile = orow >> 4;
                        const int rin = orow & 15;
                        const int g = rin & 7;
                        const int half = rin >> 3;
                        for (int b = 0; b < 4; ++b) {
                            float bmax = 0.0f;
                            for (int k = 0; k < 32; ++k)
                                bmax = std::max(bmax, std::fabs(vals[b * 32 + k]));
                            const uint16_t scb = float_to_half_bits(bmax / fdiv);
                            const float sc = half_to_float(scb);
                            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
                            for (int k = 0; k < 32; ++k) {
                                long qi = std::lrintf(vals[b * 32 + k] * inv);
                                if (qi > qlim) qi = qlim;
                                if (qi < -qlim) qi = -qlim;
                                qv[r][b * 32 + k] = int8_t(qi);
                            }
                            const int kb = ib * 4 + b;
                            const size_t key = size_t(tile) * size_t(nb) + size_t(kb);
                            sc16[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
                        }
                    }
                    for (int b = 0; b < 4; ++b) {
                        const int kb = ib * 4 + b;
                        const int tile = ob * 8 + og;
                        const size_t key = size_t(tile) * size_t(nb) + size_t(kb);
                        for (int g = 0; g < 8; ++g) {
                            for (int t = 0; t < 4; ++t) {
                                const int lane = g * 4 + t;
                                const size_t idx = key * 32 + size_t(lane);
                                uint32_t* u2 = wp32 + idx * 2;
                                const int k0 = b * 32 + t * 4;
                                const int k1 = k0 + 16;
                                uint32_t p0 = 0, p1 = 0;
                                for (int j = 0; j < 4; ++j) {
                                    p0 |= (uint32_t(uint8_t(qv[g][k0 + j]) & 0xFu) |
                                           (uint32_t(uint8_t(qv[g + 8][k0 + j]) & 0xFu) << 4)) << (8 * j);
                                    p1 |= (uint32_t(uint8_t(qv[g][k1 + j]) & 0xFu) |
                                           (uint32_t(uint8_t(qv[g + 8][k1 + j]) & 0xFu) << 4)) << (8 * j);
                                }
                                u2[0] = p0;
                                u2[1] = p1;
                                if (quant == Q5) {
                                    uint32_t h = 0;
                                    for (int j = 0; j < 4; ++j) {
                                        if (qv[g][k0 + j] < 0) h |= 1u << j;
                                        if (qv[g + 8][k0 + j] < 0) h |= 1u << (4 + j);
                                        if (qv[g][k1 + j] < 0) h |= 1u << (8 + j);
                                        if (qv[g + 8][k1 + j] < 0) h |= 1u << (12 + j);
                                    }
                                    hi16[idx] = uint16_t(h);
                                } else if (quant == Q6) {
                                    uint32_t h = 0;
                                    for (int j = 0; j < 4; ++j) {
                                        const uint32_t h0j = (uint32_t(uint8_t(qv[g][k0 + j])) >> 4) & 3u;
                                        const uint32_t h1j = (uint32_t(uint8_t(qv[g + 8][k0 + j])) >> 4) & 3u;
                                        const uint32_t h2j = (uint32_t(uint8_t(qv[g][k1 + j])) >> 4) & 3u;
                                        const uint32_t h3j = (uint32_t(uint8_t(qv[g + 8][k1 + j])) >> 4) & 3u;
                                        h |= (h0j << (2 * j)) | (h1j << (8 + 2 * j)) |
                                             (h2j << (16 + 2 * j)) | (h3j << (24 + 2 * j));
                                    }
                                    hi32[idx] = h;
                                }
                            }
                        }
                    }
                }
            } else if (to_q8) {
                // Repacked mma.sync.m16n8k32.s8 fragment layout:
                //   w[tile16][nb][lane] uint4 = {a0,a1,a2,a3}, scale half2
                //   [tile16][nb][g] = {row g, row g+8}. See dense_ops.cu.
                const int nb = I / 32;
                uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
                uint16_t* sc16 = reinterpret_cast<uint16_t*>(dst_sc);
                for (int o = 0; o < 128; ++o) {
                    const int orow = ob * 128 + o;
                    float vals[128];
                    for (int i = 0; i < 128; ++i) vals[i] = T[i * 128 + o];
                    const int tile = orow >> 4;
                    const int rin = orow & 15;
                    const int g = rin & 7;
                    const int half = rin >> 3;
                    for (int b = 0; b < 4; ++b) {
                        float bmax = 0.0f;
                        for (int k = 0; k < 32; ++k)
                            bmax = std::max(bmax, std::fabs(vals[b * 32 + k]));
                        const uint16_t scb = float_to_half_bits(bmax / 127.0f);
                        const float sc = half_to_float(scb);
                        const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
                        uint32_t words[8];
                        for (int w = 0; w < 8; ++w) {
                            uint32_t v = 0;
                            for (int j = 0; j < 4; ++j) {
                                long qi = std::lrintf(vals[b * 32 + w * 4 + j] * inv);
                                if (qi > 127) qi = 127;
                                if (qi < -127) qi = -127;
                                v |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
                            }
                            words[w] = v;
                        }
                        const int kb = ib * 4 + b;
                        const size_t key = size_t(tile) * size_t(nb) + size_t(kb);
                        for (int t = 0; t < 4; ++t) {
                            const int lane = g * 4 + t;
                            uint32_t* u4 = wp32 + (key * 32 + size_t(lane)) * 4;
                            u4[half] = words[t];
                            u4[2 + half] = words[t + 4];
                        }
                        sc16[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
                    }
                }
            } else {
                alignas(64) float vals[128];
                for (int o = 0; o < 128; ++o) {
                    const int orow = ob * 128 + o;
                    uint16_t* hrow = dst_h + size_t(orow) * I + ib * 128;
                    for (int i = 0; i < 128; ++i) vals[i] = T[i * 128 + o];
                    dense_pack_f32_to_f16_host(vals, hrow, 128);
                }
            }
        }
    }
}

static void quantize_f16_rows_scalar(const uint16_t* src, int o0, int o1, int I,
                                     int8_t* dst_w, uint16_t* dst_sc, bool packed) {
    const int nb = I / 32;
    std::vector<float> rowbuf(static_cast<size_t>(I));
    for (int o = o0; o < o1; ++o) {
        const uint16_t* srow = src + size_t(o) * I;
        dense_pack_f16_to_f32_host(srow, rowbuf.data(), I);
        int8_t* wrow = packed ? nullptr : dst_w + size_t(o) * I;
        uint16_t* scrow = packed ? nullptr : dst_sc + size_t(o) * nb;
        const int tile = o >> 4;
        const int rin = o & 15;
        const int g = rin & 7;
        const int half = rin >> 3;
        for (int b = 0; b < nb; ++b) {
            const float* vals = rowbuf.data() + b * 32;
            float bmax = 0.0f;
            for (int k = 0; k < 32; ++k)
                bmax = std::max(bmax, std::fabs(vals[k]));
            const uint16_t scb = float_to_half_bits(bmax / 127.0f);
            const float sc = half_to_float(scb);
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            uint32_t words[8];
            for (int w = 0; w < 8; ++w) {
                uint32_t v = 0;
                for (int j = 0; j < 4; ++j) {
                    long qi = std::lrintf(vals[w * 4 + j] * inv);
                    if (qi > 127) qi = 127;
                    if (qi < -127) qi = -127;
                    v |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
                }
                words[w] = v;
            }
            if (packed) {
                uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
                const size_t key = size_t(tile) * size_t(nb) + size_t(b);
                for (int t = 0; t < 4; ++t) {
                    const int lane = g * 4 + t;
                    uint32_t* u4 = wp32 + (key * 32 + size_t(lane)) * 4;
                    u4[half] = words[t];
                    u4[2 + half] = words[t + 4];
                }
                dst_sc[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
            } else {
                scrow[b] = scb;
                for (int w = 0; w < 8; ++w) {
                    int8_t* dst = wrow + b * 32 + w * 4;
                    dst[0] = int8_t(words[w] & 0xff);
                    dst[1] = int8_t((words[w] >> 8) & 0xff);
                    dst[2] = int8_t((words[w] >> 16) & 0xff);
                    dst[3] = int8_t(words[w] >> 24);
                }
            }
        }
    }
}


// ---- dispatchers: AVX-512 (O7) on capable hosts, else scalar/AVX2 fallback ----
static void reconstruct_exl3_matrix(const Exl3MatrixHost& m, bool to_q8, uint8_t* dst,
                                    uint8_t* dst_wres = nullptr,
                                    uint16_t* dst_rscale = nullptr,
                                    uint16_t* dst_sc_override = nullptr,
                                    DenseQuant quant = Q8, uint8_t* dst_hi = nullptr) {
    if (cpu_isa() >= CpuIsa::kAvx512) {
        reconstruct_exl3_matrix_avx512(m, to_q8, dst, dst_wres, dst_rscale, dst_sc_override,
                                       quant, dst_hi);
    } else {
        reconstruct_exl3_matrix_scalar(m, to_q8, dst, dst_wres, dst_rscale, dst_sc_override,
                                       quant, dst_hi);
    }
}

static void quantize_f16_rows(const uint16_t* src, int o0, int o1, int I, int8_t* dst_w,
                              uint16_t* dst_sc, bool packed) {
    if (cpu_isa() >= CpuIsa::kAvx512)
        quantize_f16_rows_avx512(src, o0, o1, I, dst_w, dst_sc, packed);
    else
        quantize_f16_rows_scalar(src, o0, o1, I, dst_w, dst_sc, packed);
}

static void quantize_f16_matrix_to_q8(const uint16_t* src, int O, int I, int8_t* dst_w,
                                      uint16_t* dst_sc, bool packed) {
    quantize_f16_rows(src, 0, O, I, dst_w, dst_sc, packed);
}

struct Arena {
    uint8_t* base = nullptr;
    size_t cap = 0, pos = 0;
    uint8_t* alloc(size_t bytes, size_t align = 16) {
        size_t p = (pos + align - 1) & ~(align - 1);
        if (p + bytes > cap) throw std::runtime_error("arena overflow");
        uint8_t* r = base + p;
        pos = p + bytes;
        return r;
    }
};

void parallel_for(int n, int nthreads, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    std::atomic<int> next{0};
    nthreads = std::max(1, std::min(nthreads, n));
    std::vector<std::thread> th;
    th.reserve(nthreads);
    for (int t = 0; t < nthreads; ++t) {
        th.emplace_back([&] {
            for (;;) {
                int i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) return;
                fn(i);
            }
        });
    }
    for (auto& x : th) x.join();
}

}  // namespace

void dense_pack_fwht128_host(float* v) {
    const CpuIsa isa = cpu_isa();
    if (isa >= CpuIsa::kAvx512) dense_pack_fwht128_avx512(v);
    else if (isa >= CpuIsa::kAvx2) dense_pack_fwht128_avx2(v);
    else dense_pack_fwht128_scalar(v);
}

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni,avx2,fma,f16c")
void dense_pack_f16_to_f32_avx512(const uint16_t* src, float* dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        _mm512_storeu_ps(dst + i, _mm512_cvtph_ps(h));
    }
    for (; i < n; ++i) dst[i] = half_to_float(src[i]);
}
void dense_pack_f32_to_f16_avx512(const float* src, uint16_t* dst, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256i h = _mm512_cvtps_ph(_mm512_loadu_ps(src + i),
                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), h);
    }
    for (; i < n; ++i) dst[i] = float_to_half_bits(src[i]);
}
#pragma GCC pop_options

void dense_pack_f16_to_f32_host(const uint16_t* src, float* dst, int n) {
    const CpuIsa isa = cpu_isa();
    if (isa >= CpuIsa::kAvx2) {
        // F16C (AVX2 path + AVX-512 path share the same exact per-element conversion;
        // the AVX-512 variant widens to 16 elements per iteration).
        if (isa >= CpuIsa::kAvx512) {
            dense_pack_f16_to_f32_avx512(src, dst, n);
            return;
        }
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
            _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
        }
        for (; i < n; ++i) dst[i] = half_to_float(src[i]);
        return;
    }
    for (int i = 0; i < n; ++i) dst[i] = half_to_float(src[i]);
}

void dense_pack_f32_to_f16_host(const float* src, uint16_t* dst, int n) {
    const CpuIsa isa = cpu_isa();
    if (isa >= CpuIsa::kAvx2) {
        if (isa >= CpuIsa::kAvx512) {
            dense_pack_f32_to_f16_avx512(src, dst, n);
            return;
        }
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m128i h = _mm256_cvtps_ph(_mm256_loadu_ps(src + i),
                                              _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), h);
        }
        for (; i < n; ++i) dst[i] = float_to_half_bits(src[i]);
        return;
    }
    for (int i = 0; i < n; ++i) dst[i] = float_to_half_bits(src[i]);
}

void dense_pack_transpose32x32_u16_host(uint16_t* dst, const uint16_t* src) {
    if (cpu_isa() < CpuIsa::kAvx2) {
        for (int r = 0; r < 32; ++r)
            for (int c = 0; c < 32; ++c) dst[c * 32 + r] = src[r * 32 + c];
        return;
    }
    // AVX2 8x8 uint16 block transpose (16 blocks cover the 32x32 tile).
    for (int br = 0; br < 4; ++br) {
        for (int bc = 0; bc < 4; ++bc) {
            __m128i r[8];
            for (int k = 0; k < 8; ++k)
                r[k] = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(src + (br * 8 + k) * 32 + bc * 8));
            const __m128i a0 = _mm_unpacklo_epi16(r[0], r[1]);
            const __m128i a1 = _mm_unpackhi_epi16(r[0], r[1]);
            const __m128i a2 = _mm_unpacklo_epi16(r[2], r[3]);
            const __m128i a3 = _mm_unpackhi_epi16(r[2], r[3]);
            const __m128i a4 = _mm_unpacklo_epi16(r[4], r[5]);
            const __m128i a5 = _mm_unpackhi_epi16(r[4], r[5]);
            const __m128i a6 = _mm_unpacklo_epi16(r[6], r[7]);
            const __m128i a7 = _mm_unpackhi_epi16(r[6], r[7]);
            const __m128i b0 = _mm_unpacklo_epi32(a0, a2);
            const __m128i b1 = _mm_unpackhi_epi32(a0, a2);
            const __m128i b2 = _mm_unpacklo_epi32(a1, a3);
            const __m128i b3 = _mm_unpackhi_epi32(a1, a3);
            const __m128i b4 = _mm_unpacklo_epi32(a4, a6);
            const __m128i b5 = _mm_unpackhi_epi32(a4, a6);
            const __m128i b6 = _mm_unpacklo_epi32(a5, a7);
            const __m128i b7 = _mm_unpackhi_epi32(a5, a7);
            const __m128i c[8] = {
                _mm_unpacklo_epi64(b0, b4), _mm_unpackhi_epi64(b0, b4),
                _mm_unpacklo_epi64(b1, b5), _mm_unpackhi_epi64(b1, b5),
                _mm_unpacklo_epi64(b2, b6), _mm_unpackhi_epi64(b2, b6),
                _mm_unpacklo_epi64(b3, b7), _mm_unpackhi_epi64(b3, b7)};
            for (int k = 0; k < 8; ++k)
                _mm_storeu_si128(
                    reinterpret_cast<__m128i*>(dst + (bc * 8 + k) * 32 + br * 8), c[k]);
        }
    }
}

void quantize_f16_matrix_to_q8_host(const uint16_t* src, int O, int I, int8_t* dst_w,
                                    uint16_t* dst_sc, bool packed) {
    quantize_f16_matrix_to_q8(src, O, I, dst_w, dst_sc, packed);
}

void dense_pack_exl3_matrix_q8_host(const Exl3MatrixHost& m, uint8_t* dst) {
    reconstruct_exl3_matrix(m, true, dst, nullptr, nullptr, nullptr, Q8, nullptr);
}

void free_qwen4_gpu(Qwen4Gpu& gpu) {
    if (gpu.elastic) {
        gpu.elastic.reset();
    }
    if (gpu.dense_arena) cudaFree(gpu.dense_arena);
    if (gpu.lm_head_arena) cudaFree(gpu.lm_head_arena);
    if (gpu.kv_arena) cudaFree(gpu.kv_arena);
    if (gpu.gdn_state_arena) cudaFree(gpu.gdn_state_arena);
    if (gpu.hot_arena) cudaFree(gpu.hot_arena);
    if (gpu.hot_aux_arena) cudaFree(gpu.hot_aux_arena);
    if (gpu.page_table_owned && gpu.page_table) cudaFree(gpu.page_table);
    if (gpu.cold_mmap && gpu.cold_mmap_base) {
#if defined(__linux__)
        munmap(gpu.cold_mmap_base, gpu.cold_mmap_bytes);
#endif
    }
    if (gpu.hot_slot_map) cudaFree(gpu.hot_slot_map);
    if (gpu.cold_slot_map) cudaFree(gpu.cold_slot_map);
    if (gpu.cold_w && !gpu.cold_mmap) {
        if (gpu.cold_registered) {
            // P5C-2B: posix_memalign + cudaHostRegister ownership.
            cudaHostUnregister(gpu.cold_w);
            std::free(gpu.cold_w);
        } else if (gpu.cold_pinned) {
            cudaFreeHost(gpu.cold_w);
        } else {
            std::free(gpu.cold_w);
        }
    }
    if (gpu.cold_fp16 && !gpu.cold_mmap) {
        if (gpu.cold_registered) {
            // Phase 7B-2d2: GGUF FP16 pool uses the same ownership chain.
            cudaHostUnregister(gpu.cold_fp16);
            std::free(gpu.cold_fp16);
        } else if (gpu.cold_pinned) {
            cudaFreeHost(gpu.cold_fp16);
        } else {
            std::free(gpu.cold_fp16);
        }
    }
    gpu = Qwen4Gpu{};
}

namespace {

// ---- Phase 7A: GGUF dense weight packing helpers (mirror EXL3 pack layout) ----

inline int gdn_v_inv_head(int ex_head) {
    // Canonical (HF/EXL3) head index -> GGUF head index.
    return (ex_head & 1) ? (16 + (ex_head >> 1)) : (ex_head >> 1);
}

struct GgufRowIdentity {
    int operator()(int o) const { return o; }
};
struct GgufColIdentity {
    int operator()(int c) const { return c; }
};
struct GgufColGdnOut {
    // Canonical EXL3 out_proj input columns (32 v-heads of 128) -> GGUF cols.
    int operator()(int c) const {
        const int h = c >> 7, r = c & 127;
        return gdn_v_inv_head(h) * 128 + r;
    }
};
struct GgufRowGdnQkv {
    int base;  // 0 = combined q/k/v/z (12288 rows); 8192 = z-only (4096 rows)
    int operator()(int o) const {
        if (base == 0) {
            if (o < 4096) return o;
            if (o < 8192) {
                const int h = (o - 4096) >> 7, r = (o - 4096) & 127;
                return 4096 + gdn_v_inv_head(h) * 128 + r;
            }
            const int h = (o - 8192) >> 7, r = (o - 8192) & 127;
            return 8192 + gdn_v_inv_head(h) * 128 + r;
        }
        const int h = o >> 7, r = o & 127;
        return 8192 + gdn_v_inv_head(h) * 128 + r;
    }
};
struct GgufRowOffset {
    int offset;
    int operator()(int o) const { return o + offset; }
};

template <typename RowMap, typename ColMap>
void gguf_dequant_mapped_row(const GgufTensorHost& m, int o, RowMap row_map, ColMap col_map,
                             float* tmp, float* vals) {
    const int I = int(m.ne0);
    const int go = row_map(o);
    const uint8_t* src = m.data + uint64_t(uint32_t(go)) * m.row_bytes;
    if constexpr (std::is_same_v<ColMap, GgufColIdentity>) {
        (void)tmp;
        gguf_dequant_row(m.ggml_type, src, I, vals);
    } else {
        gguf_dequant_row(m.ggml_type, src, I, tmp);
        for (int c = 0; c < I; ++c) vals[c] = tmp[col_map(c)];
    }
}

// Packs a GGUF dense matrix [O rows][I cols] into the packed m16n8k32 dense
// layout used by dense_ops.cu (Q8/Q4/Q5/Q6), byte-identical in layout and
// quantization math to reconstruct_exl3_matrix()'s write path.
template <typename RowMap, typename ColMap>
void pack_gguf_dense(const GgufTensorHost& m, int O, int I, DenseQuant q, uint8_t* dst_w,
                     uint16_t* dst_sc, uint8_t* dst_hi, RowMap row_map, ColMap col_map) {
    if (int(m.ne0) != I || int(m.ne1) < O)
        throw std::runtime_error("pack_gguf_dense: shape mismatch");
    const int nb = I / 32;
    std::vector<float> tmp(static_cast<size_t>(I)), vals(static_cast<size_t>(I));
    if (q == Q8) {
        uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
        uint16_t* sc16 = dst_sc;
        for (int o = 0; o < O; ++o) {
            gguf_dequant_mapped_row(m, o, row_map, col_map, tmp.data(), vals.data());
            const int tile = o >> 4;
            const int rin = o & 15;
            const int g = rin & 7;
            const int half = rin >> 3;
            for (int b = 0; b < nb; ++b) {
                const float* v = vals.data() + size_t(b) * 32;
                float bmax = 0.0f;
                for (int k = 0; k < 32; ++k) bmax = std::max(bmax, std::fabs(v[k]));
                const uint16_t scb = float_to_half_bits(bmax / 127.0f);
                const float sc = half_to_float(scb);
                const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
                uint32_t words[8];
                for (int w = 0; w < 8; ++w) {
                    uint32_t x = 0;
                    for (int j = 0; j < 4; ++j) {
                        long qi = std::lrintf(v[w * 4 + j] * inv);
                        if (qi > 127) qi = 127;
                        if (qi < -127) qi = -127;
                        x |= uint32_t(uint8_t(int8_t(qi))) << (8 * j);
                    }
                    words[w] = x;
                }
                const size_t key = size_t(tile) * size_t(nb) + size_t(b);
                for (int t = 0; t < 4; ++t) {
                    const int lane = g * 4 + t;
                    uint32_t* u4 = wp32 + (key * 32 + size_t(lane)) * 4;
                    u4[half] = words[t];
                    u4[2 + half] = words[t + 4];
                }
                sc16[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
            }
        }
        return;
    }
    const int qlim = q == Q4 ? 7 : (q == Q5 ? 15 : 31);
    const float fdiv = float(qlim);
    uint32_t* wp32 = reinterpret_cast<uint32_t*>(dst_w);
    uint16_t* sc16 = dst_sc;
    uint16_t* hi16 = reinterpret_cast<uint16_t*>(dst_hi);
    uint32_t* hi32 = reinterpret_cast<uint32_t*>(dst_hi);
    std::vector<int8_t> qv(static_cast<size_t>(16) * static_cast<size_t>(I));
    std::vector<float> tvals(static_cast<size_t>(16) * static_cast<size_t>(I));
    for (int tile = 0; tile < O / 16; ++tile) {
        for (int r = 0; r < 16; ++r) {
            gguf_dequant_mapped_row(m, tile * 16 + r, row_map, col_map, tmp.data(),
                                    tvals.data() + size_t(r) * size_t(I));
        }
        for (int r = 0; r < 16; ++r) {
            const float* row = tvals.data() + size_t(r) * size_t(I);
            int8_t* qrow = qv.data() + size_t(r) * size_t(I);
            const int g = r & 7;
            const int half = r >> 3;
            for (int b = 0; b < nb; ++b) {
                const float* vb = row + size_t(b) * 32;
                float bmax = 0.0f;
                for (int k = 0; k < 32; ++k) bmax = std::max(bmax, std::fabs(vb[k]));
                const uint16_t scb = float_to_half_bits(bmax / fdiv);
                const float sc = half_to_float(scb);
                const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
                for (int k = 0; k < 32; ++k) {
                    long qi = std::lrintf(vb[k] * inv);
                    if (qi > qlim) qi = qlim;
                    if (qi < -qlim) qi = -qlim;
                    qrow[size_t(b) * 32 + size_t(k)] = int8_t(qi);
                }
                const size_t key = size_t(tile) * size_t(nb) + size_t(b);
                sc16[(key * 8 + size_t(g)) * 2 + size_t(half)] = scb;
            }
        }
        for (int b = 0; b < nb; ++b) {
            const size_t key = size_t(tile) * size_t(nb) + size_t(b);
            for (int g = 0; g < 8; ++g) {
                const int8_t* r0 = qv.data() + size_t(g) * size_t(I);
                const int8_t* r1 = qv.data() + size_t(g + 8) * size_t(I);
                for (int t = 0; t < 4; ++t) {
                    const int lane = g * 4 + t;
                    const size_t idx = key * 32 + size_t(lane);
                    uint32_t* u2 = wp32 + idx * 2;
                    const int k0 = b * 32 + t * 4;
                    const int k1 = k0 + 16;
                    uint32_t p0 = 0, p1 = 0;
                    for (int j = 0; j < 4; ++j) {
                        p0 |= (uint32_t(uint8_t(r0[k0 + j]) & 0xFu) |
                               (uint32_t(uint8_t(r1[k0 + j]) & 0xFu) << 4))
                              << (8 * j);
                        p1 |= (uint32_t(uint8_t(r0[k1 + j]) & 0xFu) |
                               (uint32_t(uint8_t(r1[k1 + j]) & 0xFu) << 4))
                              << (8 * j);
                    }
                    u2[0] = p0;
                    u2[1] = p1;
                    if (q == Q5) {
                        uint32_t h = 0;
                        for (int j = 0; j < 4; ++j) {
                            if (r0[k0 + j] < 0) h |= 1u << j;
                            if (r1[k0 + j] < 0) h |= 1u << (4 + j);
                            if (r0[k1 + j] < 0) h |= 1u << (8 + j);
                            if (r1[k1 + j] < 0) h |= 1u << (12 + j);
                        }
                        hi16[idx] = uint16_t(h);
                    } else if (q == Q6) {
                        uint32_t h = 0;
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t h0j = (uint32_t(uint8_t(r0[k0 + j])) >> 4) & 3u;
                            const uint32_t h1j = (uint32_t(uint8_t(r1[k0 + j])) >> 4) & 3u;
                            const uint32_t h2j = (uint32_t(uint8_t(r0[k1 + j])) >> 4) & 3u;
                            const uint32_t h3j = (uint32_t(uint8_t(r1[k1 + j])) >> 4) & 3u;
                            h |= (h0j << (2 * j)) | (h1j << (8 + 2 * j)) |
                                 (h2j << (16 + 2 * j)) | (h3j << (24 + 2 * j));
                        }
                        hi32[idx] = h;
                    }
                }
            }
        }
    }
}

// Row-major Q8 packer (HC block inject: O=4, I=8192, packed=false).
template <typename RowMap>
void pack_gguf_q8_rowmajor(const GgufTensorHost& m, int O, int I, int8_t* dst_w,
                           uint16_t* dst_sc, RowMap row_map) {
    if (int(m.ne0) != I || int(m.ne1) < O)
        throw std::runtime_error("pack_gguf_q8_rowmajor: shape mismatch");
    const int nb = I / 32;
    std::vector<float> vals(static_cast<size_t>(I));
    for (int o = 0; o < O; ++o) {
        const int go = row_map(o);
        gguf_dequant_row(m.ggml_type, m.data + uint64_t(uint32_t(go)) * m.row_bytes, I,
                         vals.data());
        int8_t* wrow = dst_w + size_t(o) * size_t(I);
        uint16_t* scrow = dst_sc + size_t(o) * size_t(nb);
        for (int b = 0; b < nb; ++b) {
            const float* vb = vals.data() + size_t(b) * 32;
            float bmax = 0.0f;
            for (int k = 0; k < 32; ++k) bmax = std::max(bmax, std::fabs(vb[k]));
            const uint16_t scb = float_to_half_bits(bmax / 127.0f);
            const float sc = half_to_float(scb);
            const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
            scrow[b] = scb;
            for (int k = 0; k < 32; ++k) {
                long qi = std::lrintf(vb[k] * inv);
                if (qi > 127) qi = 127;
                if (qi < -127) qi = -127;
                wrow[size_t(b) * 32 + size_t(k)] = int8_t(qi);
            }
        }
    }
}

}  // namespace

// ---- Phase 8E O2: elastic VMM helpers ----
namespace {

#if defined(__linux__)
struct LazyHostArena {
    void* base = nullptr;
    size_t map_bytes = 0;
    void* aligned = nullptr;
};
// Virtual-allocation-only host arena (MAP_NORESERVE): pages materialize on
// first write (lazy cold packing), so reserving generous cold capacity costs
// zero physical RAM and zero load time until experts are actually evicted.
bool lazy_host_arena_alloc(uint64_t bytes, size_t align, LazyHostArena& out,
                           std::string& err) {
    out = LazyHostArena{};
    if (bytes == 0) return true;
    if (align < (size_t(2) << 20)) align = size_t(2) << 20;
    const size_t map_bytes = size_t(bytes) + align;
    void* p = mmap(nullptr, map_bytes, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (p == MAP_FAILED) {
        err = "lazy_host_arena_alloc: mmap failed for " + std::to_string(bytes) + " bytes";
        return false;
    }
    const uintptr_t a = (reinterpret_cast<uintptr_t>(p) + align - 1) & ~uintptr_t(align - 1);
#if defined(MADV_HUGEPAGE)
    (void)madvise(reinterpret_cast<void*>(a), size_t(bytes), MADV_HUGEPAGE);
#endif
    out.base = p;
    out.map_bytes = map_bytes;
    out.aligned = reinterpret_cast<void*>(a);
    return true;
}
#endif

void setup_elastic_model(Qwen4Gpu& gpu, const VramPlan& plan,
                         const std::vector<uint16_t>& place_order,
                         const std::vector<uint64_t>& strides, int hot, int cold_init,
                         std::string& err) {
    if (!plan.elastic_kv) return;
    ElasticKvConfig ec;
    ec.kv_mode = plan.kv_mode;
    ec.max_ctx_tokens = plan.ctx_tokens;
    ec.initial_tokens = plan.elastic_initial_tokens;
    ec.kv_page_size = 128;
    ec.n_qsa_layers = 10;
    ec.headroom_bytes = 64ull << 20;
    ec.device = 0;
    gpu.elastic = std::make_unique<ElasticKvAllocator>();
    if (!gpu.elastic->init(ec, err))
        throw std::runtime_error("elastic_kv init: " + err);
    ElasticExpertConfig xc;
    xc.n_layers = Qwen4Config::kLayers;
    xc.n_hot = hot;
    xc.hot_floor = plan.elastic_hot_floor;
    xc.cold_cap = plan.elastic_cold_cap;
    xc.cold_init = cold_init;
    xc.strides = strides;
    xc.base_hot_ids.resize(size_t(Qwen4Config::kLayers) * size_t(hot));
    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        const uint16_t* ord = place_order.data() + size_t(il) * 256;
        for (int s = 0; s < hot; ++s)
            xc.base_hot_ids[size_t(il) * size_t(hot) + size_t(s)] = int16_t(ord[s]);
    }
    if (!gpu.elastic->configure_experts(xc, err))
        throw std::runtime_error("elastic_kv configure_experts: " + err);
    gpu.kv_elastic = true;
}

// Elastic KV carve: per-QSA-layer array pointers through the VMM allocator
// plus a separate identity page table.
void bind_elastic_kv_layers(Qwen4Gpu& gpu, int pages, std::string& err) {
    int qsa_idx = 0;
    for (int il = 0; il < Qwen4Config::kLayers; ++il) {
        Qwen4LayerGpu& G = gpu.layers[size_t(il)];
        if (G.is_gdn) continue;
        G.qsa.slot = qsa_idx;
        ElasticKvLayerPools pools;
        if (!gpu.elastic->alloc_kv_layer(pools, err))
            throw std::runtime_error("elastic_kv alloc_kv_layer: " + err);
        G.qsa.k_pool = pools.k_pool;
        G.qsa.k_scale = pools.k_scale;
        G.qsa.v_pool = pools.v_pool;
        G.qsa.v_scale = pools.v_scale;
        G.qsa.idx_pool = pools.idx_pool;
        G.qsa.idx_scale = pools.idx_scale;
        G.qsa.idx_ring = pools.idx_ring;
        G.qsa.idx_ring_sc = pools.idx_ring_sc;
        ++qsa_idx;
    }
    const size_t pt_bytes = size_t(10) * size_t(pages) * 4ull;
    int32_t* pt_dev = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&pt_dev), pt_bytes) != cudaSuccess)
        throw std::runtime_error("elastic_kv: page table cudaMalloc failed");
    gpu.page_table = pt_dev;
    gpu.page_table_owned = true;
    std::vector<int32_t> pt(size_t(10) * size_t(pages));
    for (int l = 0; l < 10; ++l)
        for (int pg = 0; pg < pages; ++pg) pt[size_t(l) * size_t(pages) + size_t(pg)] = pg;
    cudaError_t e = cudaMemcpy(gpu.page_table, pt.data(), pt_bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("elastic_kv page table copy: ") +
                                 cudaGetErrorString(e));
}

}  // namespace

bool load_qwen4_gpu_gguf(const Qwen4Model& model, const VramPlanConfig& cfg_in, Qwen4Gpu& gpu,
                         Qwen4LoadStats* stats_out, std::string& err) {
    using clk = std::chrono::steady_clock;
    const auto t_all0 = clk::now();
    Qwen4LoadStats st;
    gpu = Qwen4Gpu{};
    const GgufModelHost& GM = model.gguf;
    const DenseQuant gdn_qkvz_q = cfg_in.gdn_qkvz_quant;
    const DenseQuant gdn_out_q = cfg_in.gdn_out_quant;
    const DenseQuant qsa_qkv_q = cfg_in.qsa_qkv_quant;
    const DenseQuant qsa_o_q = cfg_in.qsa_o_quant;
    try {
        cudaDeviceSynchronize();
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess)
            throw std::runtime_error("cudaMemGetInfo failed");
        st.mem_free_before = free_b;
        st.mem_total = total_b;
        VramPlanConfig cfg = cfg_in;
        if (cfg.usable_vram_bytes == 0) cfg.usable_vram_bytes = free_b;
        cfg.gguf_format = true;
        cfg.gguf_lm_head_bytes = GM.lm_head.bytes;
        cfg.embed_bf16 = true;
        gpu.is_gguf = true;
        uint64_t gguf_strides[Qwen4Config::kLayers][3];
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            gguf_strides[il][0] = GM.layers[il].gate_exps.expert_stride_bytes;
            gguf_strides[il][1] = GM.layers[il].up_exps.expert_stride_bytes;
            gguf_strides[il][2] = GM.layers[il].down_exps.expert_stride_bytes;
            if (gguf_strides[il][0] == 0 || gguf_strides[il][1] == 0 || gguf_strides[il][2] == 0)
                throw std::runtime_error("GGUF layer " + std::to_string(il) +
                                         " missing expert strides");
        }
        cfg.gguf_expert_strides = gguf_strides;
        const auto t_plan0 = clk::now();
        VramPlan plan = plan_vram(cfg);
        st.plan_s = std::chrono::duration<double>(clk::now() - t_plan0).count();
        gpu.plan = plan;
        const uint64_t dense_bytes = plan.dense_total_bytes;
        const int hot = plan.hot_per_layer;
        const int cold = plan.cold_per_layer;
        const int cold_stride = plan.elastic_kv ? plan.elastic_cold_cap : cold;
        const int pages = plan.kv_pages_per_layer;

        // ---------------- per-layer expert placement order ----------------
        std::vector<uint16_t> place_order(static_cast<size_t>(Qwen4Config::kLayers) * 256);
        std::vector<int16_t> hot_map(static_cast<size_t>(Qwen4Config::kLayers) * 256, int16_t(-1));
        std::vector<int16_t> cold_map(static_cast<size_t>(Qwen4Config::kLayers) * 256, int16_t(-1));
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            uint16_t* ord = place_order.data() + size_t(il) * 256;
            for (int e = 0; e < 256; ++e) ord[e] = uint16_t(e);
            if (cfg.expert_freq_profile) {
                const uint64_t* freq = cfg.expert_freq_profile + size_t(il) * 256;
                std::sort(ord, ord + 256, [&](uint16_t a, uint16_t b) {
                    if (freq[a] != freq[b]) return freq[a] > freq[b];
                    return a < b;
                });
            }
            for (int s = 0; s < hot && s < 256; ++s) hot_map[size_t(il) * 256 + ord[s]] = int16_t(s);
            for (int s = 0; s < cold && hot + s < 256; ++s)
                cold_map[size_t(il) * 256 + ord[hot + s]] = int16_t(s);
        }
        gpu.hot_slot_map_host = hot_map;
        gpu.cold_slot_map_host = cold_map;
        if (plan.elastic_kv) {
            std::vector<uint64_t> estrides(size_t(Qwen4Config::kLayers) * 3);
            for (int il = 0; il < Qwen4Config::kLayers; ++il)
                for (int m = 0; m < 3; ++m) estrides[size_t(il) * 3 + m] = gguf_strides[il][m];
            setup_elastic_model(gpu, plan, place_order, estrides, hot, cold, err);
        }
        {
            Q4_CUDA_TRY(cudaMalloc(&gpu.hot_slot_map, hot_map.size() * sizeof(int16_t)));
            Q4_CUDA_TRY(cudaMalloc(&gpu.cold_slot_map, cold_map.size() * sizeof(int16_t)));
            Q4_CUDA_TRY(cudaMemcpy(gpu.hot_slot_map, hot_map.data(),
                                   hot_map.size() * sizeof(int16_t), cudaMemcpyHostToDevice));
            Q4_CUDA_TRY(cudaMemcpy(gpu.cold_slot_map, cold_map.data(),
                                   cold_map.size() * sizeof(int16_t), cudaMemcpyHostToDevice));
        }

        // ---------------- allocate device arenas ----------------
        const auto t_alloc0 = clk::now();
        auto cuda_alloc = [&](uint64_t bytes, uint8_t** ptr, const char* what) {
            if (bytes == 0) { *ptr = nullptr; return; }
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), size_t(bytes));
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cudaMalloc ") + what + ": " +
                                         cudaGetErrorString(e));
        };
        cuda_alloc(dense_bytes, &gpu.dense_arena, "dense_arena");
        cuda_alloc(plan.lm_head_bytes, &gpu.lm_head_arena, "lm_head_arena");
        if (!plan.elastic_kv) {
            cuda_alloc(plan.kv_cache_bytes, &gpu.kv_arena, "kv_arena");
            cuda_alloc(plan.hot_experts_bytes, &gpu.hot_arena, "hot_arena");
        }
        cuda_alloc(plan.gdn_state_bytes, &gpu.gdn_state_arena, "gdn_state_arena");
        st.alloc_s = std::chrono::duration<double>(clk::now() - t_alloc0).count();

        // ---------------- dense host layout + fill tasks ----------------
        std::unique_ptr<uint8_t[]> dense_host(new uint8_t[size_t(dense_bytes)]);
        size_t dense_pos = 0;
        auto dalloc = [&](size_t bytes, size_t align = 16) -> uint8_t* {
            size_t p = (dense_pos + align - 1) & ~(align - 1);
            if (p + bytes > dense_bytes) throw std::runtime_error("dense host arena overflow");
            uint8_t* r = dense_host.get() + p;
            dense_pos = p + bytes;
            return r;
        };
        std::vector<std::pair<void**, uint8_t*>> relocs;
        std::vector<std::function<void()>> tasks;
        auto rel = [&](void** slot, void* hp) {
            relocs.emplace_back(slot, reinterpret_cast<uint8_t*>(hp));
        };
        auto bind = [&](auto*& field, size_t bytes) -> uint8_t* {
            uint8_t* hp = dalloc(bytes);
            field = reinterpret_cast<std::remove_reference_t<decltype(field)>>(hp);
            rel(reinterpret_cast<void**>(&field), hp);
            return hp;
        };
        struct Q8HostPtrs {
            int8_t* w = nullptr;
            uint16_t* sc = nullptr;
            uint8_t* hi = nullptr;
        };
        auto q8_layout = [&](Q8MatrixGpu& q, int O, int I, DenseQuant quant = Q8) -> Q8HostPtrs {
            q.O = O; q.I = I;
            q.packed = true;
            q.quant = quant;
            q.wres = nullptr;
            q.rscale = nullptr;
            Q8HostPtrs hp;
            {
                uint8_t* p = dalloc(size_t(O) * I / (quant == Q8 ? 1u : 2u));
                hp.w = reinterpret_cast<int8_t*>(p);
                q.w = hp.w;
                rel(reinterpret_cast<void**>(&q.w), p);
                uint8_t* ps = dalloc(size_t(O) * (I / 32) * 2);
                hp.sc = reinterpret_cast<uint16_t*>(ps);
                q.scale = hp.sc;
                rel(reinterpret_cast<void**>(&q.scale), ps);
                q.hi = nullptr;
                if (quant == Q5 || quant == Q6) {
                    const size_t hbytes = quant == Q5 ? size_t(O) * size_t(I / 8)
                                                      : size_t(O) * size_t(I / 4);
                    uint8_t* ph = dalloc(hbytes);
                    q.hi = ph;
                    rel(reinterpret_cast<void**>(&q.hi), ph);
                }
                hp.hi = q.hi;
            }
            return hp;
        };
        gpu.layers.resize(Qwen4Config::kLayers);

        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            const GgufLayerHost& HL = GM.layers[il];
            Qwen4LayerGpu& G = gpu.layers[il];
            G.is_gdn = HL.is_gdn;
            if (HL.is_gdn) {
                const GgufGdnLayerHost& H = HL.gdn;
                GdnLayerGpu& D = G.gdn;
                auto wz = q8_layout(D.qkvz, Qwen4Config::kGdnConvDim + Qwen4Config::kGdnValueDim,
                                    Qwen4Config::kHidden, gdn_qkvz_q);
                auto w3 = q8_layout(D.out, Qwen4Config::kHidden, Qwen4Config::kGdnValueDim,
                                    gdn_out_q);
                uint8_t* qkvz_w = reinterpret_cast<uint8_t*>(wz.w);
                uint16_t* qkvz_sc = wz.sc;
                uint8_t* qkvz_hi = wz.hi;
                uint8_t* z_w = qkvz_w + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                            (gdn_qkvz_q == Q8 ? 1u : 2u);
                uint16_t* z_sc =
                    qkvz_sc + size_t(Qwen4Config::kGdnConvDim) * (Qwen4Config::kHidden / 32);
                const bool qkvz_hi_plane = gdn_qkvz_q == Q5 || gdn_qkvz_q == Q6;
                uint8_t* z_hi =
                    qkvz_hi_plane ? qkvz_hi + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                                (gdn_qkvz_q == Q5 ? 8u : 4u)
                                  : nullptr;
                const GgufTensorHost* mqkv = &H.qkv_gate;
                const GgufTensorHost* mout = &H.out;
                tasks.push_back([=] {
                    pack_gguf_dense(*mqkv, Qwen4Config::kGdnConvDim + Qwen4Config::kGdnValueDim,
                                    Qwen4Config::kHidden, gdn_qkvz_q, qkvz_w, qkvz_sc, qkvz_hi,
                                    GgufRowGdnQkv{0}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*mqkv, Qwen4Config::kGdnValueDim, Qwen4Config::kHidden,
                                    gdn_qkvz_q, z_w, z_sc, z_hi, GgufRowGdnQkv{8192},
                                    GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*mout, Qwen4Config::kHidden, Qwen4Config::kGdnValueDim,
                                    gdn_out_q, reinterpret_cast<uint8_t*>(w3.w), w3.sc, w3.hi,
                                    GgufRowIdentity{}, GgufColGdnOut{});
                });
                uint16_t* ia_hp = reinterpret_cast<uint16_t*>(bind(D.in_a, 32ull * 2048ull * 2ull));
                uint16_t* ib_hp = reinterpret_cast<uint16_t*>(bind(D.in_b, 32ull * 2048ull * 2ull));
                const GgufTensorHost* mba = &H.beta_alpha;
                tasks.push_back([=] {
                    std::vector<float> f(2048);
                    for (int i = 0; i < 32; ++i) {
                        const int g = gdn_v_inv_head(i);
                        gguf_dequant_row(mba->ggml_type,
                                         mba->data + uint64_t(g) * mba->row_bytes, 2048, f.data());
                        uint16_t* db = ib_hp + size_t(i) * 2048;
                        for (int k = 0; k < 2048; ++k) db[k] = float_to_half_bits(f[k]);
                        gguf_dequant_row(mba->ggml_type,
                                         mba->data + uint64_t(32 + g) * mba->row_bytes, 2048,
                                         f.data());
                        uint16_t* da = ia_hp + size_t(i) * 2048;
                        for (int k = 0; k < 2048; ++k) da[k] = float_to_half_bits(f[k]);
                    }
                });
                float* conv_hp =
                    reinterpret_cast<float*>(bind(D.conv, uint64_t(Qwen4Config::kGdnConvDim) * 4 * 4));
                const GgufTensorHost* mconv = &H.conv1d;
                tasks.push_back([=] {
                    float f[4];
                    for (int c = 0; c < Qwen4Config::kGdnConvDim; ++c) {
                        int gc = c;
                        if (c >= 4096) {
                            const int h = (c - 4096) >> 7;
                            const int r = (c - 4096) & 127;
                            gc = 4096 + gdn_v_inv_head(h) * 128 + r;
                        }
                        gguf_dequant_row(mconv->ggml_type,
                                         mconv->data + uint64_t(gc) * mconv->row_bytes, 4, f);
                        for (int t = 0; t < 4; ++t) conv_hp[size_t(c) * 4 + t] = f[t];
                    }
                });
                float* A_hp = reinterpret_cast<float*>(bind(D.A, 32 * 4));
                float* dt_hp = reinterpret_cast<float*>(bind(D.dt, 32 * 4));
                float* norm_hp = reinterpret_cast<float*>(bind(D.norm, 128 * 4));
                const GgufTensorHost* ma = &H.ssm_a;
                const GgufTensorHost* mdt = &H.ssm_dt;
                const GgufTensorHost* mnm = &H.ssm_norm;
                tasks.push_back([=] {
                    float fa[32], fd[32];
                    gguf_dequant_row(ma->ggml_type, ma->data, 32, fa);
                    gguf_dequant_row(mdt->ggml_type, mdt->data, 32, fd);
                    for (int i = 0; i < 32; ++i) {
                        const int g = gdn_v_inv_head(i);
                        A_hp[i] = fa[g];
                        dt_hp[i] = fd[g];
                    }
                    gguf_dequant_row(mnm->ggml_type, mnm->data, 128, norm_hp);
                });
            } else {
                const GgufQsaLayerHost& H = HL.qsa;
                QsaLayerGpu& Q = G.qsa;
                auto wq = q8_layout(Q.q, Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim,
                                    Qwen4Config::kHidden, qsa_qkv_q);
                auto wk = q8_layout(Q.k, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim,
                                    Qwen4Config::kHidden, qsa_qkv_q);
                auto wv = q8_layout(Q.v, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim,
                                    Qwen4Config::kHidden, qsa_qkv_q);
                auto wo = q8_layout(Q.o, Qwen4Config::kHidden,
                                    Qwen4Config::kHeads * Qwen4Config::kHeadDim, qsa_o_q);
                const GgufTensorHost* mq = &H.q;
                const GgufTensorHost* mk = &H.k;
                const GgufTensorHost* mv = &H.v;
                const GgufTensorHost* mo = &H.o;
                tasks.push_back([=] {
                    pack_gguf_dense(*mq, Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim,
                                    Qwen4Config::kHidden, qsa_qkv_q,
                                    reinterpret_cast<uint8_t*>(wq.w), wq.sc, wq.hi,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*mk, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim,
                                    Qwen4Config::kHidden, qsa_qkv_q,
                                    reinterpret_cast<uint8_t*>(wk.w), wk.sc, wk.hi,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*mv, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim,
                                    Qwen4Config::kHidden, qsa_qkv_q,
                                    reinterpret_cast<uint8_t*>(wv.w), wv.sc, wv.hi,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*mo, Qwen4Config::kHidden,
                                    Qwen4Config::kHeads * Qwen4Config::kHeadDim, qsa_o_q,
                                    reinterpret_cast<uint8_t*>(wo.w), wo.sc, wo.hi,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                uint16_t* idx_hp =
                    reinterpret_cast<uint16_t*>(bind(Q.index_qk, 640ull * 2048ull * 2ull));
                const GgufTensorHost* miq = &H.indexer_q;
                const GgufTensorHost* mik = &H.indexer_k;
                tasks.push_back([=] {
                    std::vector<float> f(2048);
                    for (int o = 0; o < 512; ++o) {
                        gguf_dequant_row(miq->ggml_type,
                                         miq->data + uint64_t(o) * miq->row_bytes, 2048, f.data());
                        uint16_t* dst = idx_hp + size_t(o) * 2048;
                        for (int k = 0; k < 2048; ++k) dst[k] = float_to_half_bits(f[k]);
                    }
                    for (int o = 0; o < 128; ++o) {
                        gguf_dequant_row(mik->ggml_type,
                                         mik->data + uint64_t(o) * mik->row_bytes, 2048, f.data());
                        uint16_t* dst = idx_hp + size_t(512 + o) * 2048;
                        for (int k = 0; k < 2048; ++k) dst[k] = float_to_half_bits(f[k]);
                    }
                });
                auto make_gamma_f32 = [&](float*& field, int n, const GgufTensorHost* src) {
                    float* hp = reinterpret_cast<float*>(bind(field, size_t(n) * 4));
                    tasks.push_back([=] {
                        gguf_dequant_row(src->ggml_type, src->data, n, hp);
                    });
                };
                make_gamma_f32(Q.q_norm_g, 256, &H.q_norm);
                make_gamma_f32(Q.k_norm_g, 256, &H.k_norm);
                make_gamma_f32(Q.iq_norm_g, 128, &H.iq_norm);
                make_gamma_f32(Q.ik_norm_g, 128, &H.ik_norm);
            }
            // Shared expert (packed Q8_0 mma layout, same as EXL3).
            {
                const GgufSharedHost& H = HL.shared;
                SharedGpu& S = G.shared;
                auto wg = q8_layout(S.gate, Qwen4Config::kSharedInter, Qwen4Config::kHidden);
                auto wu = q8_layout(S.up, Qwen4Config::kSharedInter, Qwen4Config::kHidden);
                auto wd = q8_layout(S.down, Qwen4Config::kHidden, Qwen4Config::kSharedInter);
                const GgufTensorHost* mg = &H.gate;
                const GgufTensorHost* mu = &H.up;
                const GgufTensorHost* md = &H.down;
                tasks.push_back([=] {
                    pack_gguf_dense(*mg, Qwen4Config::kSharedInter, Qwen4Config::kHidden, Q8,
                                    reinterpret_cast<uint8_t*>(wg.w), wg.sc, nullptr,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*mu, Qwen4Config::kSharedInter, Qwen4Config::kHidden, Q8,
                                    reinterpret_cast<uint8_t*>(wu.w), wu.sc, nullptr,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*md, Qwen4Config::kHidden, Qwen4Config::kSharedInter, Q8,
                                    reinterpret_cast<uint8_t*>(wd.w), wd.sc, nullptr,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
            }
            // HC mixers (packed Q8 down/up, row-major Q8 inject, raw f16 norm).
            auto load_hc_gpu_gguf = [&](HcGpu& D, const GgufHcLayerHost& H) {
                auto wd = q8_layout(D.down, Qwen4Config::kHcRank, Qwen4Config::kFullDim);
                auto wu = q8_layout(D.up, Qwen4Config::kFullDim, Qwen4Config::kHcRank);
                uint16_t* nm = reinterpret_cast<uint16_t*>(bind(D.norm, 8192ull * 2));
                const GgufTensorHost* mdi = &H.down_inject;
                const GgufTensorHost* mup = &H.up;
                const GgufTensorHost* mnm = &H.norm;
                tasks.push_back([=] {
                    pack_gguf_dense(*mdi, Qwen4Config::kHcRank, Qwen4Config::kFullDim, Q8,
                                    reinterpret_cast<uint8_t*>(wd.w), wd.sc, nullptr,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    pack_gguf_dense(*mup, Qwen4Config::kFullDim, Qwen4Config::kHcRank, Q8,
                                    reinterpret_cast<uint8_t*>(wu.w), wu.sc, nullptr,
                                    GgufRowIdentity{}, GgufColIdentity{});
                });
                tasks.push_back([=] {
                    std::vector<float> g(8192);
                    gguf_dequant_row(mnm->ggml_type, mnm->data, 8192, g.data());
                    for (int k = 0; k < 8192; ++k) nm[k] = float_to_half_bits(g[k] - 1.0f);
                });
                auto wi = q8_layout(D.inject, Qwen4Config::kHc, Qwen4Config::kFullDim);
                D.inject.packed = false;
                tasks.push_back([=] {
                    pack_gguf_q8_rowmajor(*mdi, Qwen4Config::kHc, Qwen4Config::kFullDim, wi.w,
                                          wi.sc, GgufRowOffset{int(Qwen4Config::kHcRank)});
                });
            };
            load_hc_gpu_gguf(G.hc_attn, HL.hc_attn);
            load_hc_gpu_gguf(G.hc_mlp, HL.hc_mlp);
            // Router + shared-expert scalar gate [257][2048] F16.
            uint16_t* rg_hp = reinterpret_cast<uint16_t*>(dalloc(257ull * 2048ull * 2));
            G.router = rg_hp;
            rel(reinterpret_cast<void**>(&G.router), rg_hp);
            G.shared.gate_weight = rg_hp + 256ull * 2048ull;
            rel(reinterpret_cast<void**>(&G.shared.gate_weight), rg_hp + 256ull * 2048ull);
            const GgufTensorHost* mr = &HL.router;
            const GgufTensorHost* mgw = &HL.shared.gate_weight;
            tasks.push_back([=] {
                std::vector<float> r(2048);
                for (int o = 0; o < 256; ++o) {
                    gguf_dequant_row(mr->ggml_type, mr->data + uint64_t(o) * mr->row_bytes, 2048,
                                     r.data());
                    uint16_t* dst = rg_hp + size_t(o) * 2048;
                    for (int k = 0; k < 2048; ++k) dst[k] = float_to_half_bits(r[k]);
                }
                gguf_dequant_row(mgw->ggml_type, mgw->data, 2048, r.data());
                for (int k = 0; k < 2048; ++k) rg_hp[256ull * 2048ull + k] = float_to_half_bits(r[k]);
            });
        }
        // Head HC mixer
        {
            HcGpu& D = gpu.head_hc;
            const GgufHcLayerHost& H = GM.head_hc;
            auto wd = q8_layout(D.down, Qwen4Config::kHcRank, Qwen4Config::kFullDim);
            auto wu = q8_layout(D.up, Qwen4Config::kFullDim, Qwen4Config::kHcRank);
            uint16_t* nm = reinterpret_cast<uint16_t*>(bind(D.norm, 8192ull * 2));
            const GgufTensorHost* md = &H.down_inject;
            const GgufTensorHost* mu = &H.up;
            const GgufTensorHost* mn = &H.norm;
            tasks.push_back([=] {
                pack_gguf_dense(*md, Qwen4Config::kHcRank, Qwen4Config::kFullDim, Q8,
                                reinterpret_cast<uint8_t*>(wd.w), wd.sc, nullptr,
                                GgufRowIdentity{}, GgufColIdentity{});
            });
            tasks.push_back([=] {
                pack_gguf_dense(*mu, Qwen4Config::kFullDim, Qwen4Config::kHcRank, Q8,
                                reinterpret_cast<uint8_t*>(wu.w), wu.sc, nullptr,
                                GgufRowIdentity{}, GgufColIdentity{});
            });
            tasks.push_back([=] {
                std::vector<float> g(8192);
                gguf_dequant_row(mn->ggml_type, mn->data, 8192, g.data());
                for (int k = 0; k < 8192; ++k) nm[k] = float_to_half_bits(g[k] - 1.0f);
            });
        }
        // PLE weights mirrored on VRAM (canonical HF/EXL3-order host copies).
        {
            auto wkp = q8_layout(gpu.ple_key, Qwen4Config::kFullDim, Qwen4Config::kHidden);
            auto wvp = q8_layout(gpu.ple_value, Qwen4Config::kHidden, Qwen4Config::kHidden);
            const uint16_t* src_key = model.ple.key_proj;
            const uint16_t* src_val = model.ple.value_proj;
            // P8A O7: split the two large PLE matrices into 8/4 row-chunk

            // tasks so the 16-thread pool keeps all cores busy (chunks are

            // 16-row-tile aligned; bit-identical to one-shot packing).

            {

                const int key_chunks = 8, val_chunks = 4;

                for (int ci = 0; ci < key_chunks; ++ci) {

                    const int o0 = (ci * Qwen4Config::kFullDim) / key_chunks;

                    const int o1 = ((ci + 1) * Qwen4Config::kFullDim) / key_chunks;

                    tasks.push_back([=] {

                        quantize_f16_rows(src_key, o0, o1, Qwen4Config::kHidden, wkp.w, wkp.sc,

                                          true);

                    });

                }

                for (int ci = 0; ci < val_chunks; ++ci) {

                    const int o0 = (ci * Qwen4Config::kHidden) / val_chunks;

                    const int o1 = ((ci + 1) * Qwen4Config::kHidden) / val_chunks;

                    tasks.push_back([=] {

                        quantize_f16_rows(src_val, o0, o1, Qwen4Config::kHidden, wvp.w, wvp.sc,

                                          true);

                    });

                }

            }
            uint16_t* conv_hp =
                reinterpret_cast<uint16_t*>(bind(gpu.ple_conv, 8192ull * 4 * 2));
            const uint16_t* conv_src = model.ple.conv1d;
            tasks.push_back([=] {
                std::memcpy(conv_hp, conv_src, 8192ull * 4 * 2);
            });
            auto make_norm = [&](float*& field, const uint16_t* src) {
                float* hp = reinterpret_cast<float*>(bind(field, 8192ull * 4));
                tasks.push_back([=] {
                    for (int k = 0; k < 8192; ++k) hp[k] = 1.0f + bf16_to_f32(src[k]);
                });
            };
            make_norm(gpu.ple_norm_key, model.ple.norm_key);
            make_norm(gpu.ple_norm_query, model.ple.norm_query);
            make_norm(gpu.ple_norm_conv, model.ple.norm_conv);
        }
        if (dense_pos != dense_bytes) {
            throw std::runtime_error("dense layout size mismatch: used " +
                                     std::to_string(dense_pos) + " planned " +
                                     std::to_string(dense_bytes));
        }
        const auto t_pack0 = clk::now();
        int nthreads = std::min(16, std::max(1, int(std::thread::hardware_concurrency())));
        {
            std::atomic<int> next{0};
            std::vector<std::thread> th;
            th.reserve(nthreads);
            for (int t = 0; t < nthreads; ++t) {
                th.emplace_back([&] {
                    for (;;) {
                        int i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= int(tasks.size())) return;
                        tasks[size_t(i)]();
                    }
                });
            }
            for (auto& x : th) x.join();
        }
        st.dense_pack_s = std::chrono::duration<double>(clk::now() - t_pack0).count();

        const auto t_up0 = clk::now();
        {
            cudaError_t e = cudaMemcpy(gpu.dense_arena, dense_host.get(), size_t(dense_bytes),
                                       cudaMemcpyHostToDevice);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("dense cudaMemcpy: ") +
                                         cudaGetErrorString(e));
        }
        for (auto& [slot, hp] : relocs) {
            *slot = gpu.dense_arena + (hp - dense_host.get());
        }
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            Qwen4LayerGpu& G = gpu.layers[il];
            if (!G.is_gdn) continue;
            GdnLayerGpu& D = G.gdn;
            D.qkv = D.qkvz;
            D.qkv.O = Qwen4Config::kGdnConvDim;
            D.z = D.qkvz;
            D.z.O = Qwen4Config::kGdnValueDim;
            D.z.w = D.qkvz.w + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                    (D.qkvz.quant == Q8 ? 1u : 2u);
            D.z.scale = D.qkvz.scale +
                        size_t(Qwen4Config::kGdnConvDim) * (Qwen4Config::kHidden / 32);
            D.z.hi = (D.qkvz.hi && (D.qkvz.quant == Q5 || D.qkvz.quant == Q6))
                         ? D.qkvz.hi + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                            (D.qkvz.quant == Q5 ? 8u : 4u)
                         : nullptr;
        }
        dense_host.reset();
        st.dense_upload_s = std::chrono::duration<double>(clk::now() - t_up0).count();

        // ---------------- lm_head raw Q6_K to VRAM ----------------
        const auto t_lm0 = clk::now();
        {
            const GgufLmHeadHost& m = GM.lm_head;
            if (m.bytes != size_t(plan.lm_head_bytes))
                throw std::runtime_error("GGUF lm_head arena size mismatch: bytes=" +
                                         std::to_string(m.bytes) + " planned=" +
                                         std::to_string(plan.lm_head_bytes));
            cudaError_t e = cudaMemcpy(gpu.lm_head_arena, m.raw, size_t(m.bytes),
                                       cudaMemcpyHostToDevice);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("GGUF lm_head cudaMemcpy: ") +
                                         cudaGetErrorString(e));
            gpu.gguf_lm_head.raw = gpu.lm_head_arena;
            gpu.gguf_lm_head.ggml_type = m.ggml_type;
            gpu.gguf_lm_head.bytes = m.bytes;
            gpu.gguf_lm_head.row_bytes = m.row_bytes;
            gpu.gguf_lm_head.I = m.I;
            gpu.gguf_lm_head.O = m.O;
            // Phase 7B: expose the raw Q6_K lm_head through Exl3Gpu so the
            // dense_ops lm_head launchers dispatch on lm.is_gguf.
            gpu.lm_head = Exl3Gpu{};
            gpu.lm_head.is_gguf = true;
            gpu.lm_head.gguf_raw = gpu.lm_head_arena;
            gpu.lm_head.gguf_type = m.ggml_type;
            gpu.lm_head.gguf_row_bytes = m.row_bytes;
            gpu.lm_head.I = m.I;
            gpu.lm_head.O = m.O;
            gpu.lm_head.bits = 6;
        }
        st.lm_upload_s = std::chrono::duration<double>(clk::now() - t_lm0).count();

        // ---------------- KV cache arena + identity page tables ----------------
        if (plan.elastic_kv) {
            bind_elastic_kv_layers(gpu, pages, err);
        } else {
            Arena a{gpu.kv_arena, size_t(plan.kv_cache_bytes), 0};
            int qsa_idx = 0;
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& G = gpu.layers[il];
                if (G.is_gdn) continue;
                G.qsa.slot = qsa_idx;
                const size_t k_bytes = size_t(pages) * 128ull * qsa_kv_k_bytes(plan.kv_mode);
                const size_t v_bytes = size_t(pages) * 128ull * qsa_kv_v_bytes(plan.kv_mode);
                const size_t k_sc_bytes = size_t(pages) * 128ull * 16ull * 2ull;
                const size_t pool_slots = size_t(plan.ctx_tokens) / 4ull + 2ull;
                const size_t i_key_bytes =
                    pool_slots * size_t(qsa_kv_idx_pool_key_bytes(plan.kv_mode));
                const size_t i_sc_bytes = pool_slots * 8ull;
                const size_t ring_key_bytes =
                    size_t(kQsaRawRing) * size_t(qsa_kv_idx_raw_bytes(plan.kv_mode));
                G.qsa.k_pool = reinterpret_cast<int8_t*>(a.alloc(k_bytes));
                G.qsa.k_scale = reinterpret_cast<uint16_t*>(a.alloc(k_sc_bytes));
                G.qsa.v_pool = reinterpret_cast<int8_t*>(a.alloc(v_bytes));
                G.qsa.v_scale = reinterpret_cast<uint16_t*>(a.alloc(k_sc_bytes));
                G.qsa.idx_pool = reinterpret_cast<int8_t*>(a.alloc(i_key_bytes));
                G.qsa.idx_scale = reinterpret_cast<uint16_t*>(a.alloc(i_sc_bytes));
                G.qsa.idx_ring = reinterpret_cast<int8_t*>(a.alloc(ring_key_bytes));
                G.qsa.idx_ring_sc =
                    reinterpret_cast<uint16_t*>(a.alloc(size_t(kQsaRawRing) * 8ull));
                ++qsa_idx;
            }
            const size_t pt_bytes = size_t(10) * size_t(pages) * 4ull;
            gpu.page_table = reinterpret_cast<int32_t*>(a.alloc(pt_bytes, 4));
            std::vector<int32_t> pt(static_cast<size_t>(10) * static_cast<size_t>(pages));
            for (int l = 0; l < 10; ++l)
                for (int pg = 0; pg < pages; ++pg) pt[size_t(l) * pages + pg] = pg;
            cudaError_t e = cudaMemcpy(gpu.page_table, pt.data(), pt_bytes,
                                       cudaMemcpyHostToDevice);
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("page table copy: ") +
                                         cudaGetErrorString(e));
            if (a.pos != size_t(plan.kv_cache_bytes))
                throw std::runtime_error("kv arena size mismatch");
        }

        // ---------------- GDN persistent state ----------------
        {
            if (cudaMemset(gpu.gdn_state_arena, 0, size_t(plan.gdn_state_bytes)) != cudaSuccess)
                throw std::runtime_error("gdn state memset failed");
            Arena a{gpu.gdn_state_arena, size_t(plan.gdn_state_bytes), 0};
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& G = gpu.layers[il];
                if (!G.is_gdn) continue;
                G.gdn.rec_state = reinterpret_cast<float*>(
                    a.alloc(size_t(Qwen4Config::kGdnHeadsV) * Qwen4Config::kGdnDim *
                            Qwen4Config::kGdnDim * 4));
                G.gdn.conv_state = reinterpret_cast<float*>(
                    a.alloc(size_t(3) * Qwen4Config::kGdnConvDim * 4));
            }
            if (a.pos != size_t(plan.gdn_state_bytes))
                throw std::runtime_error("gdn state arena size mismatch");
        }

        // ---------------- hot GGUF expert arena layout + raw upload ----------------
        {
            Arena a{gpu.hot_arena, size_t(plan.hot_experts_bytes), 0};
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                const GgufLayerHost& HL = GM.layers[il];
                Qwen4LayerGpu& G = gpu.layers[il];
                GgufMoeGpu& M = G.gguf_moe;
                M.gate_type = HL.gate_exps.ggml_type;
                M.up_type = HL.up_exps.ggml_type;
                M.down_type = HL.down_exps.ggml_type;
                M.gate_stride = HL.gate_exps.expert_stride_bytes;
                M.up_stride = HL.up_exps.expert_stride_bytes;
                M.down_stride = HL.down_exps.expert_stride_bytes;
                M.n_hot = hot;
                if (plan.elastic_kv) {
                    void* pg = nullptr;
                    void* pu = nullptr;
                    void* pd = nullptr;
                    if (!gpu.elastic->alloc_expert_array(&pg, il, 0, err))
                        throw std::runtime_error("elastic_kv alloc_expert_array: " + err);
                    if (!gpu.elastic->alloc_expert_array(&pu, il, 1, err))
                        throw std::runtime_error("elastic_kv alloc_expert_array: " + err);
                    if (!gpu.elastic->alloc_expert_array(&pd, il, 2, err))
                        throw std::runtime_error("elastic_kv alloc_expert_array: " + err);
                    M.gate = reinterpret_cast<uint8_t*>(pg);
                    M.up = reinterpret_cast<uint8_t*>(pu);
                    M.down = reinterpret_cast<uint8_t*>(pd);
                } else {
                    M.gate = a.alloc(size_t(hot) * size_t(M.gate_stride), 256);
                    M.up = a.alloc(size_t(hot) * size_t(M.up_stride), 256);
                    M.down = a.alloc(size_t(hot) * size_t(M.down_stride), 256);
                }
                G.hot_count = hot;
                G.cold_base = il * cold_stride;
                G.cold_count = cold;
                const uint16_t* ord = place_order.data() + size_t(il) * 256;
                M.hot_ids.resize(size_t(hot));
                for (int e = 0; e < hot; ++e) M.hot_ids[size_t(e)] = int(ord[e]);
                M.cold_ids.resize(size_t(cold));
                for (int s = 0; s < cold; ++s) M.cold_ids[size_t(s)] = int(ord[hot + s]);
                M.cold_gate = HL.gate_exps;
                M.cold_up = HL.up_exps;
                M.cold_down = HL.down_exps;
            }
            if (!plan.elastic_kv && a.pos != size_t(plan.hot_experts_bytes))
                throw std::runtime_error("GGUF hot arena size mismatch: used " +
                                         std::to_string(a.pos) + " planned " +
                                         std::to_string(plan.hot_experts_bytes));
            const auto t_hot0 = clk::now();
            if (hot > 0) {
                cudaStream_t stream = nullptr;
                cudaStreamCreate(&stream);
                for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                    Qwen4LayerGpu& G = gpu.layers[il];
                    GgufMoeGpu& M = G.gguf_moe;
                    const GgufLayerHost& HL = GM.layers[il];
                    const uint16_t* ord = place_order.data() + size_t(il) * 256;
                    bool contiguous = true;
                    for (int e = 0; e < hot; ++e)
                        if (ord[e] != e) { contiguous = false; break; }
                    auto upload = [&](uint8_t* dst, const GgufExpertGroupHost& src,
                                      uint64_t stride) {
                        if (contiguous) {
                            cudaError_t ce = cudaMemcpyAsync(dst, src.raw_ptr,
                                                             size_t(hot) * size_t(stride),
                                                             cudaMemcpyHostToDevice, stream);
                            if (ce != cudaSuccess)
                                throw std::runtime_error(std::string("GGUF hot copy: ") +
                                                         cudaGetErrorString(ce));
                            return;
                        }
                        for (int e = 0; e < hot; ++e) {
                            const size_t id = ord[e];
                            cudaError_t ce = cudaMemcpyAsync(
                                dst + size_t(e) * size_t(stride),
                                src.raw_ptr + id * size_t(stride), size_t(stride),
                                cudaMemcpyHostToDevice, stream);
                            if (ce != cudaSuccess)
                                throw std::runtime_error(std::string("GGUF hot copy: ") +
                                                         cudaGetErrorString(ce));
                        }
                    };
                    upload(M.gate, HL.gate_exps, M.gate_stride);
                    upload(M.up, HL.up_exps, M.up_stride);
                    upload(M.down, HL.down_exps, M.down_stride);
                    // Phase 8B (O1): in-place L32 repack of the hot expert blocks
                    // on the same stream (weak symbol: targets that do not link
                    // moe_gguf.cu keep the raw layout and legacy kernel path).
                    if (q4_moe_gguf_repack_hot_launch) {
                        M.repack_mask = q4_moe_gguf_repack_hot_launch(
                            M.gate, M.up, M.down, M.gate_type, M.up_type, M.down_type,
                            M.gate_stride, M.up_stride, M.down_stride, hot, stream);
                    } else {
                        M.repack_mask = 0;
                    }
                }
                cudaError_t hs = cudaStreamSynchronize(stream);
                if (hs != cudaSuccess)
                    throw std::runtime_error(std::string("GGUF hot stream sync: ") +
                                             cudaGetErrorString(hs));
                cudaStreamDestroy(stream);
            }
            st.hot_upload_s = std::chrono::duration<double>(clk::now() - t_hot0).count();
            st.hot_experts_uploaded = uint64_t(hot) * 40ull;
        }

        // ---------------- GGUF cold experts: host pinned FP16 ----------------
        // Phase 7B-2d2: cold GGUF experts are dequantized directly to
        // row-major FP16 (gate/up [512][2048], down [2048][512]) in a 2 MiB
        // THP-backed pinned host arena consumed by the AVX-512 FP16 cold
        // engine (no H*W*H INT8 quantization). When cold == 0 (all 256 experts
        // resident, 8K/64K/128K ctx) skip cleanly: zero pool bytes. The legacy
        // INT8 pool pointers stay null for GGUF.
        if (plan.elastic_kv) {
            // Phase 8E O2: lazy virtual FP16 cold pool (MAP_NORESERVE): only
            // capacity is reserved at load; pages + packing materialize when
            // tail hot slots are actually evicted past ~180K-210K tokens.
            const int cold_cap = plan.elastic_cold_cap;
            if (cold_cap > 0) {
                const auto t_ca0 = clk::now();
                const uint64_t pool_slots = uint64_t(40) * uint64_t(cold_cap);
                const size_t total_bytes = size_t(pool_slots) * kFp16ExpertBytes;
#if defined(__linux__)
                LazyHostArena la;
                if (!lazy_host_arena_alloc(total_bytes, size_t(2) << 20, la, err))
                    throw std::runtime_error("GGUF elastic cold pool: " + err);
                gpu.cold_mmap = true;
                gpu.cold_mmap_base = la.base;
                gpu.cold_mmap_bytes = la.map_bytes;
                gpu.cold_pinned = false;
                gpu.cold_registered = false;
                gpu.cold_bytes = total_bytes;
                gpu.cold_w = nullptr;
                gpu.cold_fp16 = reinterpret_cast<uint16_t*>(la.aligned);
#else
                throw std::runtime_error("GGUF elastic cold pool: unsupported platform");
#endif
                st.cold_alloc_s = std::chrono::duration<double>(clk::now() - t_ca0).count();
                const auto t_cp0 = clk::now();
                if (cold > 0) {
                    parallel_for(40 * cold, nthreads, [&](int idx) {
                        const int il = idx / cold;
                        const int ci = idx % cold;
                        const uint16_t* ord = place_order.data() + size_t(il) * 256;
                        const int e = ord[hot + ci];
                        const GgufLayerHost& HL = GM.layers[il];
                        const size_t pool = size_t(il) * size_t(cold_cap) + size_t(ci);
                        cold_pack_expert_fp16(
                            HL.gate_exps.ggml_type, HL.up_exps.ggml_type,
                            HL.down_exps.ggml_type,
                            HL.gate_exps.raw_ptr + size_t(e) * size_t(HL.gate_exps.expert_stride_bytes),
                            HL.up_exps.raw_ptr + size_t(e) * size_t(HL.up_exps.expert_stride_bytes),
                            HL.down_exps.raw_ptr + size_t(e) * size_t(HL.down_exps.expert_stride_bytes),
                            gpu.cold_fp16 + pool * size_t(kFp16ExpertElems));
                    });
                }
                st.cold_pack_s = std::chrono::duration<double>(clk::now() - t_cp0).count();
                st.cold_experts_packed = uint64_t(cold) * 40ull;
            } else {
                st.cold_alloc_s = 0.0;
                st.cold_pack_s = 0.0;
                st.cold_experts_packed = 0;
            }
        } else if (cold > 0) {
            const auto t_ca0 = clk::now();
            const uint64_t cold_total = uint64_t(cold) * 40ull;
            const size_t elems_per = size_t(kFp16ExpertElems);
            const size_t total_bytes = size_t(cold_total) * kFp16ExpertBytes;
            void* raw = nullptr;
            bool pinned = false;
            bool registered = false;
            // 2 MiB-aligned THP-backed host memory + CUDA pin (same as EXL3).
            if (posix_memalign(&raw, size_t(2) << 20, total_bytes) != 0) raw = nullptr;
            if (raw) {
#if defined(MADV_HUGEPAGE)
                if (madvise(raw, total_bytes, MADV_HUGEPAGE) != 0) {
                    // Best-effort; fall through to registration.
                }
#endif
                cudaError_t re = cudaHostRegister(raw, total_bytes, cudaHostRegisterDefault);
                if (re == cudaSuccess) {
                    pinned = true;
                    registered = true;
                } else {
                    cudaGetLastError();
                    std::free(raw);
                    raw = nullptr;
                }
            }
            if (!raw) {
                cudaError_t he = cudaHostAlloc(&raw, total_bytes, cudaHostAllocPortable);
                if (he == cudaSuccess) {
                    pinned = true;
                } else {
                    cudaGetLastError();
                    if (posix_memalign(&raw, 64, total_bytes) != 0)
                        throw std::runtime_error("GGUF cold FP16 host allocation failed");
                }
            }
            gpu.cold_pinned = pinned;
            gpu.cold_registered = registered;
            gpu.cold_bytes = total_bytes;
            gpu.cold_w = nullptr;
            gpu.cold_fp16 = reinterpret_cast<uint16_t*>(raw);
            st.cold_alloc_s = std::chrono::duration<double>(clk::now() - t_ca0).count();
            const auto t_cp0 = clk::now();
            parallel_for(int(cold_total), nthreads, [&](int slot) {
                const int il = slot / cold;
                const int ci = slot % cold;
                const int e = place_order[size_t(il) * 256 + size_t(hot + ci)];
                const GgufLayerHost& HL = GM.layers[il];
                cold_pack_expert_fp16(
                    HL.gate_exps.ggml_type, HL.up_exps.ggml_type, HL.down_exps.ggml_type,
                    HL.gate_exps.raw_ptr + size_t(e) * size_t(HL.gate_exps.expert_stride_bytes),
                    HL.up_exps.raw_ptr + size_t(e) * size_t(HL.up_exps.expert_stride_bytes),
                    HL.down_exps.raw_ptr + size_t(e) * size_t(HL.down_exps.expert_stride_bytes),
                    gpu.cold_fp16 + size_t(slot) * elems_per);
            });
            st.cold_pack_s = std::chrono::duration<double>(clk::now() - t_cp0).count();
            st.cold_experts_packed = cold_total;
        } else {
            st.cold_alloc_s = 0.0;
            st.cold_pack_s = 0.0;
            st.cold_experts_packed = 0;
        }

        cudaDeviceSynchronize();
        size_t free_after = 0, total_after = 0;
        cudaMemGetInfo(&free_after, &total_after);
        st.mem_free_after = free_after;
        st.total_s = std::chrono::duration<double>(clk::now() - t_all0).count();
        if (stats_out) *stats_out = st;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        free_qwen4_gpu(gpu);
        return false;
    }
}

bool load_qwen4_gpu(const Qwen4Model& model, const VramPlanConfig& cfg_in, Qwen4Gpu& gpu,
                    Qwen4LoadStats* stats_out, std::string& err) {
    if (model.format == ModelFormat::GGUF)
        return load_qwen4_gpu_gguf(model, cfg_in, gpu, stats_out, err);
    using clk = std::chrono::steady_clock;
    const auto t_all0 = clk::now();
    Qwen4LoadStats st;
    gpu = Qwen4Gpu{};
    const DenseQuant gdn_qkvz_q = cfg_in.gdn_qkvz_quant;
    const DenseQuant gdn_out_q = cfg_in.gdn_out_quant;
    const DenseQuant qsa_qkv_q = cfg_in.qsa_qkv_quant;
    const DenseQuant qsa_o_q = cfg_in.qsa_o_quant;
    try {
        cudaDeviceSynchronize();
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) throw std::runtime_error("cudaMemGetInfo failed");
        st.mem_free_before = free_b;
        st.mem_total = total_b;
        VramPlanConfig cfg = cfg_in;
        if (cfg.usable_vram_bytes == 0) cfg.usable_vram_bytes = free_b;
        // Model-derived planner fields: the checkpoint schema is authoritative
        // (4.17bpw: embed EXL3 367.5 MiB host / lm_head K=5 303.6 MiB;
        // 4.00bpw-sc: embed BF16 970 MiB host / lm_head K=6 364.2 MiB).
        cfg.lm_head_bits = model.lm_head.bits;
        cfg.embed_bf16 = (model.embed.weight_bf16 != nullptr);
        const auto t_plan0 = clk::now();
        VramPlan plan = plan_vram(cfg);
        st.plan_s = std::chrono::duration<double>(clk::now() - t_plan0).count();
        gpu.plan = plan;
        const uint64_t dense_bytes = plan.dense_total_bytes;
        const int hot = plan.hot_per_layer;
        const int cold = plan.cold_per_layer;
        const int cold_stride = plan.elastic_kv ? plan.elastic_cold_cap : cold;
        const int pages = plan.kv_pages_per_layer;

        // ---------------- per-layer expert placement order ----------------
        // Default (no profile): hot slots 0..hot-1 = experts 0..hot-1, cold
        // slots 0..cold-1 = experts hot..255. With a [40][256] uint64 router
        // histogram, sort descending frequency (ties by lower expert id) and
        // put the top `hot` into VRAM slots 0..hot-1, the rest into cold slots.
        std::vector<uint16_t> place_order(static_cast<size_t>(Qwen4Config::kLayers) * 256);
        std::vector<int16_t> hot_map(static_cast<size_t>(Qwen4Config::kLayers) * 256, int16_t(-1));
        std::vector<int16_t> cold_map(static_cast<size_t>(Qwen4Config::kLayers) * 256, int16_t(-1));
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            uint16_t* ord = place_order.data() + size_t(il) * 256;
            for (int e = 0; e < 256; ++e) ord[e] = uint16_t(e);
            if (cfg.expert_freq_profile) {
                const uint64_t* freq = cfg.expert_freq_profile + size_t(il) * 256;
                std::sort(ord, ord + 256, [&](uint16_t a, uint16_t b) {
                    if (freq[a] != freq[b]) return freq[a] > freq[b];
                    return a < b;
                });
            }
            for (int s = 0; s < hot && s < 256; ++s) hot_map[size_t(il) * 256 + ord[s]] = int16_t(s);
            for (int s = 0; s < cold && hot + s < 256; ++s)
                cold_map[size_t(il) * 256 + ord[hot + s]] = int16_t(s);
        }
        gpu.hot_slot_map_host = hot_map;
        gpu.cold_slot_map_host = cold_map;
        if (plan.elastic_kv) {
            // EXL3 lendable expert arrays are the 3 trellis matrices at
            // 512 KiB/expert (suh/svh stay in a regular aux arena).
            std::vector<uint64_t> estrides(size_t(Qwen4Config::kLayers) * 3, 512ull * 1024ull);
            setup_elastic_model(gpu, plan, place_order, estrides, hot, cold, err);
        }
        {
            Q4_CUDA_TRY(cudaMalloc(&gpu.hot_slot_map, hot_map.size() * sizeof(int16_t)));
            Q4_CUDA_TRY(cudaMalloc(&gpu.cold_slot_map, cold_map.size() * sizeof(int16_t)));
            Q4_CUDA_TRY(cudaMemcpy(gpu.hot_slot_map, hot_map.data(), hot_map.size() * sizeof(int16_t),
                                   cudaMemcpyHostToDevice));
            Q4_CUDA_TRY(cudaMemcpy(gpu.cold_slot_map, cold_map.data(), cold_map.size() * sizeof(int16_t),
                                   cudaMemcpyHostToDevice));
        }

        // ---------------- allocate device arenas ----------------
        const auto t_alloc0 = clk::now();
        auto cuda_alloc = [&](uint64_t bytes, uint8_t** ptr, const char* what) {
            if (bytes == 0) { *ptr = nullptr; return; }
            cudaError_t e = cudaMalloc(reinterpret_cast<void**>(ptr), size_t(bytes));
            if (e != cudaSuccess)
                throw std::runtime_error(std::string("cudaMalloc ") + what + ": " + cudaGetErrorString(e));
        };
        cuda_alloc(dense_bytes, &gpu.dense_arena, "dense_arena");
        cuda_alloc(plan.lm_head_bytes, &gpu.lm_head_arena, "lm_head_arena");
        if (!plan.elastic_kv) {
            cuda_alloc(plan.kv_cache_bytes, &gpu.kv_arena, "kv_arena");
            cuda_alloc(plan.hot_experts_bytes, &gpu.hot_arena, "hot_arena");
        } else {
            const uint64_t aux_bytes = uint64_t(Qwen4Config::kLayers) * uint64_t(hot) * 15360ull;
            cuda_alloc(aux_bytes, &gpu.hot_aux_arena, "hot_aux_arena");
        }
        cuda_alloc(plan.gdn_state_bytes, &gpu.gdn_state_arena, "gdn_state_arena");
        st.alloc_s = std::chrono::duration<double>(clk::now() - t_alloc0).count();

        // ---------------- dense host layout + fill tasks ----------------
        std::unique_ptr<uint8_t[]> dense_host(new uint8_t[size_t(dense_bytes)]);
        size_t dense_pos = 0;
        auto dalloc = [&](size_t bytes, size_t align = 16) -> uint8_t* {
            size_t p = (dense_pos + align - 1) & ~(align - 1);
            if (p + bytes > dense_bytes) throw std::runtime_error("dense host arena overflow");
            uint8_t* r = dense_host.get() + p;
            dense_pos = p + bytes;
            return r;
        };
        std::vector<std::pair<void**, uint8_t*>> relocs;
        std::vector<std::function<void()>> tasks;
        auto rel = [&](void** slot, void* hp) {
            relocs.emplace_back(slot, reinterpret_cast<uint8_t*>(hp));
        };
        auto bind = [&](auto*& field, size_t bytes) -> uint8_t* {
            uint8_t* hp = dalloc(bytes);
            field = reinterpret_cast<std::remove_reference_t<decltype(field)>>(hp);
            rel(reinterpret_cast<void**>(&field), hp);
            return hp;
        };
        struct Q8HostPtrs {
            int8_t* w = nullptr;
            uint16_t* sc = nullptr;
            uint8_t* hi = nullptr;
        };
        auto q8_layout = [&](Q8MatrixGpu& q, int O, int I, DenseQuant quant = Q8) -> Q8HostPtrs {
            q.O = O; q.I = I;
            q.packed = true;
            q.quant = quant;
            q.wres = nullptr;
            q.rscale = nullptr;
            Q8HostPtrs hp;
            {
                // P5B-4: packed sub-8-bit weights occupy half the lo4 weight
                // bytes; the scale table follows immediately and the coalesced
                // hi plane (Q5/Q6) comes last, so dst_sc = dst + O*I/(Q8?1:2).
                uint8_t* p = dalloc(size_t(O) * I / (quant == Q8 ? 1u : 2u));
                hp.w = reinterpret_cast<int8_t*>(p);
                q.w = hp.w;
                rel(reinterpret_cast<void**>(&q.w), p);
                uint8_t* ps = dalloc(size_t(O) * (I / 32) * 2);
                hp.sc = reinterpret_cast<uint16_t*>(ps);
                q.scale = hp.sc;
                rel(reinterpret_cast<void**>(&q.scale), ps);
                q.hi = nullptr;
                if (quant == Q5 || quant == Q6) {
                    const size_t hbytes = quant == Q5 ? size_t(O) * size_t(I / 8)
                                                      : size_t(O) * size_t(I / 4);
                    uint8_t* ph = dalloc(hbytes);
                    q.hi = ph;
                    rel(reinterpret_cast<void**>(&q.hi), ph);
                }
                hp.hi = q.hi;
            }
            return hp;
        };
        auto f16_layout = [&](F16MatrixGpu& q, int O, int I) -> uint16_t* {
            q.O = O; q.I = I;
            uint8_t* p = dalloc(size_t(O) * size_t(I) * 2ull);
            q.w = reinterpret_cast<uint16_t*>(p);
            rel(reinterpret_cast<void**>(&q.w), p);
            return q.w;
        };
        gpu.layers.resize(Qwen4Config::kLayers);

        // GDN / QSA / shared / HC / router for all 40 layers
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            const Qwen4LayerHost& L = model.layers[il];
            Qwen4LayerGpu& G = gpu.layers[il];
            G.is_gdn = L.is_gdn;
            if (L.is_gdn) {
                const GdnLayerHost& H = L.gdn;
                GdnLayerGpu& D = G.gdn;
                // P5B-3B-1: qkv [8192,2048] and z [4096,2048] share one
                // contiguous [12288,2048] packed allocation (weights then
                // scales; identical byte total to two separate matrices) so a
                // single fused GEMM launch computes both.
                // P5B-4: dense quantization selection per group (Q8/Q4/Q5/Q6).
                auto wz = q8_layout(D.qkvz, Qwen4Config::kGdnConvDim + Qwen4Config::kGdnValueDim,
                                    Qwen4Config::kHidden, gdn_qkvz_q);
                auto w3 = q8_layout(D.out, Qwen4Config::kHidden, Qwen4Config::kGdnValueDim, gdn_out_q);
                uint8_t* qkvz_w = reinterpret_cast<uint8_t*>(wz.w);
                uint16_t* qkvz_sc = wz.sc;
                uint8_t* qkvz_hi = wz.hi;
                uint8_t* z_w = qkvz_w + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                            (gdn_qkvz_q == Q8 ? 1u : 2u);
                uint16_t* z_sc =
                    qkvz_sc + size_t(Qwen4Config::kGdnConvDim) * (Qwen4Config::kHidden / 32);
                const bool qkvz_hi_plane = gdn_qkvz_q == Q5 || gdn_qkvz_q == Q6;
                uint8_t* z_hi =
                    qkvz_hi_plane ? qkvz_hi + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                                (gdn_qkvz_q == Q5 ? 8u : 4u)
                                  : nullptr;
                const Exl3MatrixHost* m1 = &H.in_proj_qkv;
                const Exl3MatrixHost* m2 = &H.in_proj_z;
                const Exl3MatrixHost* m3 = &H.out_proj;
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*m1, true, qkvz_w, nullptr, nullptr, qkvz_sc, gdn_qkvz_q,
                                        qkvz_hi);
                });
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*m2, true, z_w, nullptr, nullptr, z_sc, gdn_qkvz_q, z_hi);
                });
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*m3, true, reinterpret_cast<uint8_t*>(w3.w), nullptr,
                                        nullptr, nullptr, gdn_out_q, w3.hi);
                });
                uint16_t* ia_hp = reinterpret_cast<uint16_t*>(bind(D.in_a, 32ull * 2048ull * 2ull));
                uint16_t* ib_hp = reinterpret_cast<uint16_t*>(bind(D.in_b, 32ull * 2048ull * 2ull));
                const uint16_t* src_ia = H.in_proj_a; const uint16_t* src_ib = H.in_proj_b;
                tasks.push_back([=] { std::memcpy(ia_hp, src_ia, 32ull * 2048ull * 2ull); });
                tasks.push_back([=] { std::memcpy(ib_hp, src_ib, 32ull * 2048ull * 2ull); });
                float* conv_hp = reinterpret_cast<float*>(bind(D.conv, uint64_t(Qwen4Config::kGdnConvDim) * 4 * 4));
                const uint16_t* src_conv = H.conv1d;
                tasks.push_back([=] {
                    for (int k = 0; k < Qwen4Config::kGdnConvDim * 4; ++k)
                        conv_hp[k] = bf16_to_f32(src_conv[k]);
                });
                float* A_hp = reinterpret_cast<float*>(bind(D.A, 32 * 4));
                const uint16_t* src_alog = H.A_log;
                tasks.push_back([=] {
                    for (int k = 0; k < 32; ++k) A_hp[k] = -std::exp(bf16_to_f32(src_alog[k]));
                });
                float* dt_hp = reinterpret_cast<float*>(bind(D.dt, 32 * 4));
                const uint16_t* src_dt = H.dt_bias;
                tasks.push_back([=] {
                    for (int k = 0; k < 32; ++k) dt_hp[k] = bf16_to_f32(src_dt[k]);
                });
                float* norm_hp = reinterpret_cast<float*>(bind(D.norm, 128 * 4));
                const uint16_t* src_norm = H.norm;
                tasks.push_back([=] {
                    for (int k = 0; k < 128; ++k) norm_hp[k] = bf16_to_f32(src_norm[k]);
                });
            } else {
                const QsaLayerHost& H = L.qsa;
                QsaLayerGpu& Q = G.qsa;
                // P5B-4: dense quantization selection (QSA q/k/v vs o).
                auto wq = q8_layout(Q.q, Qwen4Config::kHeads * 2 * Qwen4Config::kHeadDim, Qwen4Config::kHidden, qsa_qkv_q);
                auto wk = q8_layout(Q.k, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim, Qwen4Config::kHidden, qsa_qkv_q);
                auto wv = q8_layout(Q.v, Qwen4Config::kKvHeads * Qwen4Config::kHeadDim, Qwen4Config::kHidden, qsa_qkv_q);
                auto wo = q8_layout(Q.o, Qwen4Config::kHidden, Qwen4Config::kHeads * Qwen4Config::kHeadDim, qsa_o_q);
                const Exl3MatrixHost* mq = &H.q_proj;
                const Exl3MatrixHost* mk = &H.k_proj;
                const Exl3MatrixHost* mv = &H.v_proj;
                const Exl3MatrixHost* mo = &H.o_proj;
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*mq, true, reinterpret_cast<uint8_t*>(wq.w), nullptr,
                                        nullptr, nullptr, qsa_qkv_q, wq.hi);
                });
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*mk, true, reinterpret_cast<uint8_t*>(wk.w), nullptr,
                                        nullptr, nullptr, qsa_qkv_q, wk.hi);
                });
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*mv, true, reinterpret_cast<uint8_t*>(wv.w), nullptr,
                                        nullptr, nullptr, qsa_qkv_q, wv.hi);
                });
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*mo, true, reinterpret_cast<uint8_t*>(wo.w), nullptr,
                                        nullptr, nullptr, qsa_o_q, wo.hi);
                });
                uint16_t* idx_hp = reinterpret_cast<uint16_t*>(bind(Q.index_qk, 640ull * 2048ull * 2ull));
                const Exl3MatrixHost* mi = &H.index_qk_proj;
                tasks.push_back([=] { reconstruct_exl3_matrix(*mi, false, reinterpret_cast<uint8_t*>(idx_hp)); });
                auto make_gamma_add1 = [&](float*& field, int n, const uint16_t* src) {
                    float* hp = reinterpret_cast<float*>(bind(field, size_t(n) * 4));
                    tasks.push_back([=] {
                        for (int k = 0; k < n; ++k) hp[k] = 1.0f + bf16_to_f32(src[k]);
                    });
                };
                make_gamma_add1(Q.q_norm_g, 256, H.q_norm);
                make_gamma_add1(Q.k_norm_g, 256, H.k_norm);
                make_gamma_add1(Q.iq_norm_g, 128, H.iq_norm);
                make_gamma_add1(Q.ik_norm_g, 128, H.ik_norm);
            }
            // Shared expert (locked packed Q8_0 mma layout).
            {
                const SharedHost& H = L.shared;
                SharedGpu& S = G.shared;
                const Exl3MatrixHost* mg = &H.gate_proj;
                const Exl3MatrixHost* mu = &H.up_proj;
                const Exl3MatrixHost* md = &H.down_proj;
                auto wg = q8_layout(S.gate, Qwen4Config::kSharedInter, Qwen4Config::kHidden);
                auto wu = q8_layout(S.up, Qwen4Config::kSharedInter, Qwen4Config::kHidden);
                auto wd = q8_layout(S.down, Qwen4Config::kHidden, Qwen4Config::kSharedInter);
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*mg, true, reinterpret_cast<uint8_t*>(wg.w), nullptr,
                                        nullptr, wg.sc);
                });
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*mu, true, reinterpret_cast<uint8_t*>(wu.w), nullptr,
                                        nullptr, wu.sc);
                });
                tasks.push_back([=] {
                    reconstruct_exl3_matrix(*md, true, reinterpret_cast<uint8_t*>(wd.w), nullptr,
                                        nullptr, wd.sc);
                });
                // shared_expert_gate row is stored as row 256 of the combined
                // [257][2048] router+gate matrix allocated below.
            }
            // HC mixers: FP16 -> packed Q8_0 (down/up mma, inject row-major Q8_0).
            auto load_hc_gpu = [&](HcGpu& D, const HcHost& H, bool has_inject) {
                auto wd = q8_layout(D.down, Qwen4Config::kHcRank, Qwen4Config::kFullDim);
                auto wu = q8_layout(D.up, Qwen4Config::kFullDim, Qwen4Config::kHcRank);
                uint16_t* nm = reinterpret_cast<uint16_t*>(bind(D.norm, 8192ull * 2));
                const uint16_t* sd = H.down; const uint16_t* su = H.up; const uint16_t* sn = H.norm;
                tasks.push_back([=] {
                    quantize_f16_matrix_to_q8(sd, Qwen4Config::kHcRank, Qwen4Config::kFullDim,
                                              wd.w, wd.sc, true);
                });
                tasks.push_back([=] {
                    quantize_f16_matrix_to_q8(su, Qwen4Config::kFullDim, Qwen4Config::kHcRank,
                                              wu.w, wu.sc, true);
                });
                tasks.push_back([=] { std::memcpy(nm, sn, 8192ull * 2); });
                if (has_inject) {
                    auto wi = q8_layout(D.inject, Qwen4Config::kHc, Qwen4Config::kFullDim);
                    D.inject.packed = false;  // O=4: row-major Q8 read by HC inject blocks
                    const uint16_t* si = H.inject;
                    tasks.push_back([=] {
                        quantize_f16_matrix_to_q8(si, Qwen4Config::kHc, Qwen4Config::kFullDim,
                                                  wi.w, wi.sc, false);
                    });
                }
            };
            load_hc_gpu(G.hc_attn, L.hc_attn, true);
            load_hc_gpu(G.hc_mlp, L.hc_mlp, true);
            // Router + shared-expert scalar gate: one contiguous [257][2048] F16
            // matrix (row 256 = shared_expert_gate.weight). Size equals the old
            // separate router [256][2048] + gate_weight [2048] allocations.
            uint16_t* rg_hp = reinterpret_cast<uint16_t*>(dalloc(257ull * 2048ull * 2));
            G.router = rg_hp;
            rel(reinterpret_cast<void**>(&G.router), rg_hp);
            G.shared.gate_weight = rg_hp + 256ull * 2048ull;
            rel(reinterpret_cast<void**>(&G.shared.gate_weight),
                rg_hp + 256ull * 2048ull);
            const uint16_t* r_src = L.router;
            const uint16_t* gw_src = L.shared.gate_weight;
            tasks.push_back([=] {
                std::memcpy(rg_hp, r_src, 256ull * 2048ull * 2);
                std::memcpy(rg_hp + 256ull * 2048ull, gw_src, 2048ull * 2);
            });
        }
        // Head HC mixer (packed Q8_0 down/up, no inject)
        {
            HcGpu& D = gpu.head_hc;
            const HcHost& H = model.head_hc;
            auto wd = q8_layout(D.down, Qwen4Config::kHcRank, Qwen4Config::kFullDim);
            auto wu = q8_layout(D.up, Qwen4Config::kFullDim, Qwen4Config::kHcRank);
            uint16_t* nm = reinterpret_cast<uint16_t*>(bind(D.norm, 8192ull * 2));
            const uint16_t* sd = H.down; const uint16_t* su = H.up; const uint16_t* sn = H.norm;
            tasks.push_back([=] {
                quantize_f16_matrix_to_q8(sd, Qwen4Config::kHcRank, Qwen4Config::kFullDim,
                                          wd.w, wd.sc, true);
            });
            tasks.push_back([=] {
                quantize_f16_matrix_to_q8(su, Qwen4Config::kFullDim, Qwen4Config::kHcRank,
                                          wu.w, wu.sc, true);
            });
            tasks.push_back([=] { std::memcpy(nm, sn, 8192ull * 2); });
        }
        // PLE weights mirrored on VRAM
        {
            auto wkp = q8_layout(gpu.ple_key, Qwen4Config::kFullDim, Qwen4Config::kHidden);
            auto wvp = q8_layout(gpu.ple_value, Qwen4Config::kHidden, Qwen4Config::kHidden);
            const uint16_t* src_key = model.ple.key_proj;
            const uint16_t* src_val = model.ple.value_proj;
            // P8A O7: split the two large PLE matrices into 8/4 row-chunk

            // tasks so the 16-thread pool keeps all cores busy (chunks are

            // 16-row-tile aligned; bit-identical to one-shot packing).

            {

                const int key_chunks = 8, val_chunks = 4;

                for (int ci = 0; ci < key_chunks; ++ci) {

                    const int o0 = (ci * Qwen4Config::kFullDim) / key_chunks;

                    const int o1 = ((ci + 1) * Qwen4Config::kFullDim) / key_chunks;

                    tasks.push_back([=] {

                        quantize_f16_rows(src_key, o0, o1, Qwen4Config::kHidden, wkp.w, wkp.sc,

                                          true);

                    });

                }

                for (int ci = 0; ci < val_chunks; ++ci) {

                    const int o0 = (ci * Qwen4Config::kHidden) / val_chunks;

                    const int o1 = ((ci + 1) * Qwen4Config::kHidden) / val_chunks;

                    tasks.push_back([=] {

                        quantize_f16_rows(src_val, o0, o1, Qwen4Config::kHidden, wvp.w, wvp.sc,

                                          true);

                    });

                }

            }
            uint16_t* conv_hp = reinterpret_cast<uint16_t*>(bind(gpu.ple_conv, 8192ull * 4 * 2));
            const uint16_t* conv_src = model.ple.conv1d;
            tasks.push_back([=] { std::memcpy(conv_hp, conv_src, 8192ull * 4 * 2); });
            auto make_norm = [&](float*& field, const uint16_t* src) {
                float* hp = reinterpret_cast<float*>(bind(field, 8192ull * 4));
                tasks.push_back([=] {
                    for (int k = 0; k < 8192; ++k) hp[k] = 1.0f + bf16_to_f32(src[k]);
                });
            };
            make_norm(gpu.ple_norm_key, model.ple.norm_key);
            make_norm(gpu.ple_norm_query, model.ple.norm_query);
            make_norm(gpu.ple_norm_conv, model.ple.norm_conv);
        }
        if (dense_pos != dense_bytes) {
            throw std::runtime_error("dense layout size mismatch: used " + std::to_string(dense_pos) +
                                     " planned " + std::to_string(dense_bytes));
        }
        // Run fill tasks on 16 threads.
        const auto t_pack0 = clk::now();
        int nthreads = std::min(16, std::max(1, int(std::thread::hardware_concurrency())));
        {
            std::atomic<int> next{0};
            std::vector<std::thread> th;
            th.reserve(nthreads);
            for (int t = 0; t < nthreads; ++t) {
                th.emplace_back([&] {
                    for (;;) {
                        int i = next.fetch_add(1, std::memory_order_relaxed);
                        if (i >= int(tasks.size())) return;
                        tasks[size_t(i)]();
                    }
                });
            }
            for (auto& x : th) x.join();
        }
        st.dense_pack_s = std::chrono::duration<double>(clk::now() - t_pack0).count();

        // Upload dense host buffer to VRAM and relocate pointers.
        const auto t_up0 = clk::now();
        {
            cudaError_t e = cudaMemcpy(gpu.dense_arena, dense_host.get(), size_t(dense_bytes),
                                       cudaMemcpyHostToDevice);
            if (e != cudaSuccess) throw std::runtime_error(std::string("dense cudaMemcpy: ") + cudaGetErrorString(e));
        }
        for (auto& [slot, hp] : relocs) {
            *slot = gpu.dense_arena + (hp - dense_host.get());
        }
        // P5B-3B-1: GDN qkv/z are sub-views of the single contiguous qkvz
        // packed allocation (qkv = first 8192 output rows, z = last 4096).
        for (int il = 0; il < Qwen4Config::kLayers; ++il) {
            Qwen4LayerGpu& G = gpu.layers[il];
            if (!G.is_gdn) continue;
            GdnLayerGpu& D = G.gdn;
            D.qkv = D.qkvz;
            D.qkv.O = Qwen4Config::kGdnConvDim;
            D.z = D.qkvz;
            D.z.O = Qwen4Config::kGdnValueDim;
            D.z.w = D.qkvz.w + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                    (D.qkvz.quant == Q8 ? 1u : 2u);
            D.z.scale = D.qkvz.scale +
                        size_t(Qwen4Config::kGdnConvDim) * (Qwen4Config::kHidden / 32);
            D.z.hi = (D.qkvz.hi && (D.qkvz.quant == Q5 || D.qkvz.quant == Q6))
                         ? D.qkvz.hi + size_t(Qwen4Config::kGdnConvDim) * Qwen4Config::kHidden /
                                           (D.qkvz.quant == Q5 ? 8u : 4u)
                         : nullptr;
        }
        dense_host.reset();
        st.dense_upload_s = std::chrono::duration<double>(clk::now() - t_up0).count();

        // ---------------- lm_head native EXL3 (K=5 or K=6) to VRAM ----------------
        const auto t_lm0 = clk::now();
        {
            const Exl3MatrixHost& m = model.lm_head;
            const size_t tr_bytes = m.trellis_bytes();
            const size_t suh_bytes = size_t(m.I) * 2;
            const size_t svh_bytes = size_t(m.O) * 2;
            if (tr_bytes + suh_bytes + svh_bytes != size_t(plan.lm_head_bytes))
                throw std::runtime_error("lm_head arena size mismatch: bytes=" +
                                         std::to_string(tr_bytes + suh_bytes + svh_bytes) +
                                         " planned=" + std::to_string(plan.lm_head_bytes));
            uint8_t* p = gpu.lm_head_arena;
            gpu.lm_head.trellis = reinterpret_cast<uint32_t*>(p);
            gpu.lm_head.suh = reinterpret_cast<uint16_t*>(p + tr_bytes);
            gpu.lm_head.svh = reinterpret_cast<uint16_t*>(p + tr_bytes + suh_bytes);
            gpu.lm_head.I = m.I; gpu.lm_head.O = m.O; gpu.lm_head.bits = m.bits;
            auto cp = [&](void* dst, const void* src, size_t bytes) {
                cudaError_t e = cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice);
                if (e != cudaSuccess) throw std::runtime_error(std::string("lm cudaMemcpy: ") + cudaGetErrorString(e));
            };
            cp(gpu.lm_head.trellis, m.trellis, tr_bytes);
            cp(gpu.lm_head.suh, m.suh, suh_bytes);
            cp(gpu.lm_head.svh, m.svh, svh_bytes);
        }
        st.lm_upload_s = std::chrono::duration<double>(clk::now() - t_lm0).count();

        // ---------------- KV cache arena + identity page tables ----------------
        if (plan.elastic_kv) {
            bind_elastic_kv_layers(gpu, pages, err);
        } else {
            Arena a{gpu.kv_arena, size_t(plan.kv_cache_bytes), 0};
            int qsa_idx = 0;
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& G = gpu.layers[il];
                if (G.is_gdn) continue;
                G.qsa.slot = qsa_idx;
                // Phase 7C-5B: compact pooled indexer cache (idx_pool/idx_scale
                // [max_pools]) + per-layer raw ring; K/V stay paged per-cell.
                const size_t k_bytes = size_t(pages) * 128ull * qsa_kv_k_bytes(plan.kv_mode);
                const size_t v_bytes = size_t(pages) * 128ull * qsa_kv_v_bytes(plan.kv_mode);
                const size_t k_sc_bytes = size_t(pages) * 128ull * 16ull * 2ull;
                const size_t pool_slots = size_t(plan.ctx_tokens) / 4ull + 2ull;
                const size_t i_key_bytes =
                    pool_slots * size_t(qsa_kv_idx_pool_key_bytes(plan.kv_mode));
                const size_t i_sc_bytes = pool_slots * 8ull;
                const size_t ring_key_bytes =
                    size_t(kQsaRawRing) * size_t(qsa_kv_idx_raw_bytes(plan.kv_mode));
                G.qsa.k_pool = reinterpret_cast<int8_t*>(a.alloc(k_bytes));
                G.qsa.k_scale = reinterpret_cast<uint16_t*>(a.alloc(k_sc_bytes));
                G.qsa.v_pool = reinterpret_cast<int8_t*>(a.alloc(v_bytes));
                G.qsa.v_scale = reinterpret_cast<uint16_t*>(a.alloc(k_sc_bytes));
                G.qsa.idx_pool = reinterpret_cast<int8_t*>(a.alloc(i_key_bytes));
                G.qsa.idx_scale = reinterpret_cast<uint16_t*>(a.alloc(i_sc_bytes));
                G.qsa.idx_ring = reinterpret_cast<int8_t*>(a.alloc(ring_key_bytes));
                G.qsa.idx_ring_sc =
                    reinterpret_cast<uint16_t*>(a.alloc(size_t(kQsaRawRing) * 8ull));
                ++qsa_idx;
            }
            const size_t pt_bytes = size_t(10) * size_t(pages) * 4ull;
            gpu.page_table = reinterpret_cast<int32_t*>(a.alloc(pt_bytes, 4));
            std::vector<int32_t> pt(static_cast<size_t>(10) * static_cast<size_t>(pages));
            for (int l = 0; l < 10; ++l)
                for (int pg = 0; pg < pages; ++pg) pt[size_t(l) * pages + pg] = pg;
            cudaError_t e = cudaMemcpy(gpu.page_table, pt.data(), pt_bytes, cudaMemcpyHostToDevice);
            if (e != cudaSuccess) throw std::runtime_error(std::string("page table copy: ") + cudaGetErrorString(e));
            if (a.pos != size_t(plan.kv_cache_bytes))
                throw std::runtime_error("kv arena size mismatch");
        }

        // ---------------- GDN persistent state ----------------
        {
            if (cudaMemset(gpu.gdn_state_arena, 0, size_t(plan.gdn_state_bytes)) != cudaSuccess)
                throw std::runtime_error("gdn state memset failed");
            Arena a{gpu.gdn_state_arena, size_t(plan.gdn_state_bytes), 0};
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& G = gpu.layers[il];
                if (!G.is_gdn) continue;
                G.gdn.rec_state = reinterpret_cast<float*>(a.alloc(size_t(Qwen4Config::kGdnHeadsV) *
                                                                   Qwen4Config::kGdnDim * Qwen4Config::kGdnDim * 4));
                G.gdn.conv_state = reinterpret_cast<float*>(a.alloc(size_t(3) * Qwen4Config::kGdnConvDim * 4));
            }
            if (a.pos != size_t(plan.gdn_state_bytes))
                throw std::runtime_error("gdn state arena size mismatch");
        }

        // ---------------- hot expert arena layout + upload ----------------
        {
            const uint64_t aux_bytes = uint64_t(Qwen4Config::kLayers) * uint64_t(hot) * 15360ull;
            Arena a{plan.elastic_kv ? gpu.hot_aux_arena : gpu.hot_arena,
                    size_t(plan.elastic_kv ? aux_bytes : plan.hot_experts_bytes), 0};
            const size_t tr_per_layer = size_t(hot) * 131072ull * 4ull;
            const size_t suh_gu = size_t(hot) * 2048ull * 2ull;  // gate/up suh
            const size_t svh_gu = size_t(hot) * 512ull * 2ull;
            const size_t suh_d = size_t(hot) * 512ull * 2ull;
            const size_t svh_d = size_t(hot) * 2048ull * 2ull;
            (void)tr_per_layer;
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& G = gpu.layers[il];
                GpuMoeWeights& w = G.hot_moe;
                w.n_experts = hot;
                w.expert_ids.resize(hot);
                const uint16_t* ord = place_order.data() + size_t(il) * 256;
                for (int e = 0; e < hot; ++e) w.expert_ids[e] = ord[e];
                if (plan.elastic_kv) {
                    void* p0 = nullptr;
                    void* p1 = nullptr;
                    void* p2 = nullptr;
                    if (!gpu.elastic->alloc_expert_array(&p0, il, 0, err))
                        throw std::runtime_error("elastic_kv alloc_expert_array: " + err);
                    if (!gpu.elastic->alloc_expert_array(&p1, il, 1, err))
                        throw std::runtime_error("elastic_kv alloc_expert_array: " + err);
                    if (!gpu.elastic->alloc_expert_array(&p2, il, 2, err))
                        throw std::runtime_error("elastic_kv alloc_expert_array: " + err);
                    w.gate_trellis = reinterpret_cast<uint32_t*>(p0);
                    w.up_trellis = reinterpret_cast<uint32_t*>(p1);
                    w.down_trellis = reinterpret_cast<uint32_t*>(p2);
                } else {
                    w.gate_trellis = reinterpret_cast<uint32_t*>(a.alloc(tr_per_layer, 256));
                    w.up_trellis = reinterpret_cast<uint32_t*>(a.alloc(tr_per_layer, 256));
                    w.down_trellis = reinterpret_cast<uint32_t*>(a.alloc(tr_per_layer, 256));
                }
                w.gate_suh = reinterpret_cast<__half*>(a.alloc(suh_gu, 256));
                w.gate_svh = reinterpret_cast<__half*>(a.alloc(svh_gu, 256));
                w.up_suh = reinterpret_cast<__half*>(a.alloc(suh_gu, 256));
                w.up_svh = reinterpret_cast<__half*>(a.alloc(svh_gu, 256));
                w.down_suh = reinterpret_cast<__half*>(a.alloc(suh_d, 256));
                w.down_svh = reinterpret_cast<__half*>(a.alloc(svh_d, 256));
                G.hot_count = hot;
                G.cold_base = il * cold_stride;
                G.cold_count = cold;
            }
            if (plan.elastic_kv) {
                if (a.pos != size_t(aux_bytes)) throw std::runtime_error("hot aux arena size mismatch");
            } else if (a.pos != size_t(plan.hot_experts_bytes)) {
                throw std::runtime_error("hot arena size mismatch");
            }
            const auto t_hot0 = clk::now();
            cudaStream_t stream = nullptr;
            cudaStreamCreate(&stream);
            for (int il = 0; il < Qwen4Config::kLayers; ++il) {
                Qwen4LayerGpu& G = gpu.layers[il];
                GpuMoeWeights& w = G.hot_moe;
                const int base = model.layers[il].expert_base;
                const uint16_t* ord = place_order.data() + size_t(il) * 256;
                for (int e = 0; e < hot; ++e) {
                    const ExpertHost& ex = model.experts[size_t(base + ord[e])];
                    auto cp = [&](void* dst, const void* src, size_t bytes) {
                        cudaError_t ce = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, stream);
                        if (ce != cudaSuccess) throw std::runtime_error(std::string("hot expert copy: ") + cudaGetErrorString(ce));
                    };
                    cp(w.gate_trellis + size_t(e) * 131072, ex.gate.trellis, 524288);
                    cp(w.up_trellis + size_t(e) * 131072, ex.up.trellis, 524288);
                    cp(w.down_trellis + size_t(e) * 131072, ex.down.trellis, 524288);
                    cp(w.gate_suh + size_t(e) * 2048, ex.gate.suh, 4096);
                    cp(w.gate_svh + size_t(e) * 512, ex.gate.svh, 1024);
                    cp(w.up_suh + size_t(e) * 2048, ex.up.suh, 4096);
                    cp(w.up_svh + size_t(e) * 512, ex.up.svh, 1024);
                    cp(w.down_suh + size_t(e) * 512, ex.down.suh, 1024);
                    cp(w.down_svh + size_t(e) * 2048, ex.down.svh, 4096);
                }
            }
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
            st.hot_upload_s = std::chrono::duration<double>(clk::now() - t_hot0).count();
            st.hot_experts_uploaded = uint64_t(hot) * 40ull;
        }

        // ---------------- cold experts: host pinned INT8-VNNI ----------------
        if (plan.elastic_kv) {
            // Phase 8E O2: lazy MAP_NORESERVE cold pool sized for the full
            // lendable cold capacity; only the initial cold experts are packed
            // at load (evicted tail experts are packed on demand).
            const int cold_cap = plan.elastic_cold_cap;
            const uint64_t pool_slots = uint64_t(Qwen4Config::kLayers) * uint64_t(cold_cap);
            if (pool_slots > 0) {
                const auto t_ca0 = clk::now();
                const size_t w_per = kInt8WeightBytesPerExpert;
                const size_t meta_per = size_t(kInt8MetaEntriesPerExpert);
                const size_t total_bytes = size_t(pool_slots) * kInt8ExpertBytes;
#if defined(__linux__)
                LazyHostArena la;
                if (!lazy_host_arena_alloc(total_bytes, size_t(2) << 20, la, err))
                    throw std::runtime_error("EXL3 elastic cold pool: " + err);
                gpu.cold_mmap = true;
                gpu.cold_mmap_base = la.base;
                gpu.cold_mmap_bytes = la.map_bytes;
                gpu.cold_pinned = false;
                gpu.cold_registered = false;
                gpu.cold_bytes = total_bytes;
                uint8_t* base = reinterpret_cast<uint8_t*>(la.aligned);
                gpu.cold_w = reinterpret_cast<int8_t*>(base);
                gpu.cold_scales = reinterpret_cast<uint16_t*>(base + size_t(pool_slots) * w_per);
                gpu.cold_rowsums = reinterpret_cast<int16_t*>(
                    base + size_t(pool_slots) * w_per + size_t(pool_slots) * meta_per * 2);
#else
                throw std::runtime_error("EXL3 elastic cold pool: unsupported platform");
#endif
                st.cold_alloc_s = std::chrono::duration<double>(clk::now() - t_ca0).count();
                const auto t_cp0 = clk::now();
                if (cold > 0) {
                    parallel_for(int(uint64_t(40) * uint64_t(cold)), nthreads, [&](int idx) {
                        const int il = idx / cold;
                        const int ci = idx % cold;
                        const uint16_t* ord = place_order.data() + size_t(il) * 256;
                        const int e = ord[hot + ci];
                        const ExpertHost& ex =
                            model.experts[size_t(model.layers[il].expert_base + e)];
                        const size_t pool = size_t(il) * size_t(cold_cap) + size_t(ci);
                        cold_pack_expert_int8(ex, gpu.cold_w + pool * w_per,
                                              gpu.cold_scales + pool * meta_per,
                                              gpu.cold_rowsums + pool * meta_per);
                    });
                }
                st.cold_pack_s = std::chrono::duration<double>(clk::now() - t_cp0).count();
                st.cold_experts_packed = uint64_t(cold) * 40ull;
            } else {
                st.cold_alloc_s = 0.0;
                st.cold_pack_s = 0.0;
                st.cold_experts_packed = 0;
            }
        } else {
            const auto t_ca0 = clk::now();
            const uint64_t cold_total = uint64_t(cold) * 40ull;
            const size_t w_per = kInt8WeightBytesPerExpert;
            const size_t meta_per = size_t(kInt8MetaEntriesPerExpert);
            const size_t total_bytes = size_t(cold_total) * kInt8ExpertBytes;
            void* raw = nullptr;
            bool pinned = false;
            bool registered = false;
            // P5C-2B: 2 MiB-aligned THP-backed host memory + CUDA pin, so the
            // cold-INT8 expert pool (random AVX-512 row gather) hits huge-page
            // TLB entries instead of 4 KiB pages. Fallback: cudaHostAlloc.
            if (posix_memalign(&raw, size_t(2) << 20, total_bytes) != 0) raw = nullptr;
            if (raw) {
#if defined(MADV_HUGEPAGE)
                if (madvise(raw, total_bytes, MADV_HUGEPAGE) != 0) {
                    // Best-effort; fall through to registration.
                }
#endif
                cudaError_t re = cudaHostRegister(raw, total_bytes, cudaHostRegisterDefault);
                if (re == cudaSuccess) {
                    pinned = true;
                    registered = true;
                } else {
                    cudaGetLastError();
                    std::free(raw);
                    raw = nullptr;
                }
            }
            if (!raw) {
                cudaError_t he = cudaHostAlloc(&raw, total_bytes, cudaHostAllocPortable);
                if (he == cudaSuccess) {
                    pinned = true;
                } else {
                    cudaGetLastError();
                    if (posix_memalign(&raw, 64, total_bytes) != 0)
                        throw std::runtime_error("cold host allocation failed");
                }
            }
            gpu.cold_pinned = pinned;
            gpu.cold_registered = registered;
            gpu.cold_bytes = total_bytes;
            gpu.cold_w = reinterpret_cast<int8_t*>(raw);
            gpu.cold_scales = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(raw) + size_t(cold_total) * w_per);
            gpu.cold_rowsums = reinterpret_cast<int16_t*>(reinterpret_cast<uint8_t*>(raw) +
                                                          size_t(cold_total) * w_per +
                                                          size_t(cold_total) * meta_per * 2);
            st.cold_alloc_s = std::chrono::duration<double>(clk::now() - t_ca0).count();
            const auto t_cp0 = clk::now();
            parallel_for(int(cold_total), nthreads, [&](int slot) {
                const int il = slot / cold;
                const int ci = slot % cold;
                const int e = place_order[size_t(il) * 256 + size_t(hot + ci)];
                const ExpertHost& ex = model.experts[size_t(model.layers[il].expert_base + e)];
                cold_pack_expert_int8(ex, gpu.cold_w + size_t(slot) * w_per,
                                      gpu.cold_scales + size_t(slot) * meta_per,
                                      gpu.cold_rowsums + size_t(slot) * meta_per);
            });
            st.cold_pack_s = std::chrono::duration<double>(clk::now() - t_cp0).count();
            st.cold_experts_packed = cold_total;
        }

        cudaDeviceSynchronize();
        size_t free_after = 0, total_after = 0;
        cudaMemGetInfo(&free_after, &total_after);
        st.mem_free_after = free_after;
        st.total_s = std::chrono::duration<double>(clk::now() - t_all0).count();
        if (stats_out) *stats_out = st;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        free_qwen4_gpu(gpu);
        return false;
    }
}

// W5A: EXL3 PLE n-gram shard mapping helpers. The 128 shard_*.trellis tensors
// live contiguously inside ngram_embedding.safetensors; compute the page-
// rounded mapped span covering them for madvise/prefetch.
static bool qwen4_ngram_span(const Qwen4Model& model, uintptr_t& lo, uintptr_t& hi) {
    if (!model.ngram_file || model.ngram.shard_rows.empty()) return false;
    if (model.ngram.shard_rows.size() != size_t(Qwen4Config::kNgramShards)) return false;
    const size_t shard_bytes = size_t(Qwen4Config::kNgramShardRows) *
                               size_t(Qwen4Config::kNgramRowWords) * sizeof(uint16_t);
    uintptr_t l = ~uintptr_t(0), h = 0;
    for (const uint16_t* p : model.ngram.shard_rows) {
        if (!p) return false;
        const uintptr_t a = reinterpret_cast<uintptr_t>(p);
        if (a < l) l = a;
        if (a + shard_bytes > h) h = a + shard_bytes;
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    const uintptr_t pm = uintptr_t(ps > 0 ? ps : 4096) - 1;
    l &= ~pm;
    h = (h + pm) & ~pm;
    const uintptr_t ml = reinterpret_cast<uintptr_t>(model.ngram_file->mapping());
    const uintptr_t mh = ml + model.ngram_file->mapping_size();
    if (l < ml) l = ml;
    if (h > mh) h = mh;
    if (h <= l) return false;
    lo = l;
    hi = h;
    return true;
}

bool advise_qwen4_ngram_mapping(const Qwen4Model& model, bool willneed) {
#if defined(__linux__)
    uintptr_t lo = 0, hi = 0;
    if (!qwen4_ngram_span(model, lo, hi)) return false;
    const size_t len = size_t(hi - lo);
    void* addr = reinterpret_cast<void*>(lo);
#ifdef MADV_NOHUGEPAGE
    (void)::madvise(addr, len, MADV_NOHUGEPAGE);
#endif
    return ::madvise(addr, len, willneed ? MADV_WILLNEED : MADV_RANDOM) == 0;
#else
    (void)model;
    (void)willneed;
    return false;
#endif
}

bool lock_qwen4_ngram_mapping(const Qwen4Model& model, size_t& locked_bytes,
                              std::string& err) {
    locked_bytes = 0;
#if defined(__linux__)
    uintptr_t lo = 0, hi = 0;
    if (!qwen4_ngram_span(model, lo, hi)) {
        err = "mlock: no ngram shard mapping";
        return false;
    }
    const size_t len = size_t(hi - lo);
    if (::mlock(reinterpret_cast<void*>(lo), len) != 0) {
        err = std::string("mlock failed: ") + std::strerror(errno);
        return false;
    }
    locked_bytes = len;
    return true;
#else
    (void)model;
    err = "mlock: unsupported platform";
    return false;
#endif
}

NgramPrefetchResult prefetch_qwen4_ngram(const Qwen4Model& model, int nthreads,
                                         size_t chunk_bytes, bool skip_if_resident) {
    NgramPrefetchResult r;
#if defined(__linux__)
    uintptr_t lo = 0, hi = 0;
    if (!qwen4_ngram_span(model, lo, hi)) {
        r.err = "prefetch: no ngram shard mapping";
        return r;
    }
    const int fd = model.ngram_file->fd();
    if (fd < 0) {
        r.err = "prefetch: invalid fd";
        return r;
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) {
        r.err = "prefetch: invalid page size";
        return r;
    }
    const size_t page = size_t(ps);
    const size_t span = size_t(hi - lo);
    const size_t npages = span / page;
    r.bytes = span;
    if (skip_if_resident && npages > 0) {
        std::vector<uint8_t> vec(npages);
        if (::mincore(reinterpret_cast<void*>(lo), span, vec.data()) == 0) {
            size_t res = 0;
            for (size_t i = 0; i < npages; ++i) res += (vec[i] & 1u) ? 1u : 0u;
            r.resident_bytes = res * page;
            r.resident_frac = double(res) / double(npages);
            if (res * size_t(1000) >= npages * size_t(999)) {
                r.ok = true;
                r.skipped = true;
                return r;
            }
        }
    }
    const size_t off =
        size_t(lo - reinterpret_cast<uintptr_t>(model.ngram_file->mapping()));
    int nthr = nthreads < 1 ? 1 : nthreads;
    if (nthr > 16) nthr = 16;
    const size_t chunk =
        chunk_bytes < (size_t(64) << 10) ? (size_t(64) << 10) : chunk_bytes;
    std::atomic<bool> failed{false};
    std::atomic<int> fail_errno{0};
    auto work = [&](int tid) {
        std::vector<uint8_t> buf(chunk);
        const size_t lo_b = (span * size_t(tid)) / size_t(nthr);
        const size_t hi_b = (span * size_t(tid + 1)) / size_t(nthr);
        for (size_t p = lo_b; p < hi_b; p += chunk) {
            if (failed.load(std::memory_order_relaxed)) break;
            const size_t n = std::min(chunk, hi_b - p);
            size_t got = 0;
            while (got < n) {
                const ssize_t rd =
                    ::pread(fd, buf.data() + got, n - got, off_t(off + p + got));
                if (rd <= 0) {
                    if (rd < 0) fail_errno.store(errno, std::memory_order_relaxed);
                    failed.store(true, std::memory_order_relaxed);
                    break;
                }
                got += size_t(rd);
            }
        }
    };
    if (nthr == 1) {
        work(0);
    } else {
        std::vector<std::thread> th;
        th.reserve(size_t(nthr - 1));
        for (int i = 1; i < nthr; ++i) th.emplace_back(work, i);
        work(0);
        for (auto& x : th) x.join();
    }
    if (failed.load()) {
        const int en = fail_errno.load();
        r.err = std::string("prefetch: pread failed") +
                (en ? std::string(": ") + std::strerror(en) : std::string());
        return r;
    }
    r.ok = true;
#else
    (void)model;
    (void)nthreads;
    (void)chunk_bytes;
    (void)skip_if_resident;
    r.err = "prefetch: unsupported platform";
#endif
    return r;
}

}  // namespace q4
