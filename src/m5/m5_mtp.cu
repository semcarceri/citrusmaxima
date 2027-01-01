// Mistral 5 Nano (NemoChonk) MTP MXFP4 sidecar drafter: CUDA implementation.
// New standalone implementation (does not modify m5_gpu.* / m5_cuda_quant.cuh).
// See m5_mtp.h for the API contract and experiments/mistral5/MTP.md.
#include "m5/m5_mtp.h"

#include "m5/m5_mtp_quant.h"
#include "m5/m5_quant.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <initializer_list>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace m5 {
namespace mtp {

namespace {

constexpr int kH = 3072;
constexpr int kQHeads = 16;
constexpr int kHeadDim = 256;
constexpr int kQDim = kQHeads * kHeadDim;  // 4096
constexpr int kKVDim = 2 * kHeadDim;       // 512 interleaved [k|v]
constexpr int kIdxHeads = 4;
constexpr int kIdxDim = 128;
constexpr int kIdxTopK = 2048;
constexpr int kExperts = 512;
constexpr int kTopK = 10;
constexpr int kLatent = 768;
constexpr int kExpertHidden = 4096;
constexpr int kAttnSplits = 8;
constexpr int kAttnPartStride = kHeadDim + 2;  // 258
constexpr int kBatch = 32;
constexpr int kArgmaxBlocks = 256;

// GD draft CUDA graph rollout gate: default ON after alternating paired A/B
// (exact parity; saves host D2H/partial-sort/H2D indexer top-k for nctx>2048
// and ~0.7% draft step at shorter contexts).  M5_CUDA_GRAPH_GD=0 or master
// M5_CUDA_GRAPH=0/off/g0 disables; master M5_CUDA_GRAPH=1/gd also enables G0.
bool cuda_graph_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("M5_CUDA_GRAPH_GD");
        if (e && *e)
            return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0;
        const char* m = std::getenv("M5_CUDA_GRAPH");
        if (m && *m) {
            if (!std::strcmp(m, "0") || !std::strcmp(m, "off") ||
                !std::strcmp(m, "g0"))
                return false;
            return true;
        }
        return true;
    }();
    return on;
}

#define MTP_CUDA_CHECK(expr)                                                          \
    do {                                                                              \
        cudaError_t err_ = (expr);                                                    \
        if (err_ != cudaSuccess) {                                                    \
            throw std::runtime_error(std::string(#expr " failed: ") +                  \
                                     cudaGetErrorString(err_));                       \
        }                                                                             \
    } while (0)

// ---------------------------------------------------------------------------
// Minimal self-contained GGUF v3 parser + validator for the MTP sidecar
// ---------------------------------------------------------------------------
struct MtpTensorRef {
    std::string name;
    uint32_t type = 0;
    std::vector<uint64_t> dims;
    uint64_t offset = 0;
    uint64_t nbytes = 0;
    uint64_t row_bytes = 0;
    int64_t ne0() const { return dims.empty() ? 0 : int64_t(dims[0]); }
    int64_t ne1() const { return dims.size() > 1 ? int64_t(dims[1]) : 1; }
    int64_t ne2() const { return dims.size() > 2 ? int64_t(dims[2]) : 1; }
};

struct MtpFile {
    std::string path;
    int fd = -1;
    uint8_t* map = nullptr;
    size_t size = 0;
    uint64_t data_start = 0;
    uint64_t alignment = 32;
    std::unordered_map<std::string, MtpTensorRef> tensors;
    uint64_t n_tensors = 0;

    std::string arch;
    int64_t block_count = -1;
    int64_t nextn_layers = -1;
    int64_t embedding_length = -1;
    int64_t vocab_size = -1;
    int64_t expert_count = -1;
    int64_t expert_used_count = -1;
    int64_t expert_shared_count = -1;
    int64_t moe_latent = -1;
    int64_t head_count = -1;
    int64_t key_length = -1;
    int64_t idx_head_count = -1;
    int64_t idx_key_length = -1;
    int64_t idx_top_k = -1;
    int64_t expert_gating_func = -1;
    int64_t expert_weights_norm = -1;
    double rms_eps = 0.0;
    double norm_eps = 0.0;
    double routed_scale = 0.0;
    std::string router_bias_space;
    std::vector<int64_t> ffn_len;
    std::vector<int64_t> expert_ffn_len;
    std::vector<int64_t> kv_heads;

    ~MtpFile() { close(); }
    void close() {
        if (map && map != MAP_FAILED) munmap(map, size);
        map = nullptr;
        if (fd >= 0) ::close(fd);
        fd = -1;
        size = 0;
        tensors.clear();
    }
    const MtpTensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const uint8_t* data(const MtpTensorRef& t) const { return map + data_start + t.offset; }
};

struct Cursor {
    const uint8_t* p = nullptr;
    const uint8_t* end = nullptr;
    bool ok = true;
    std::string err;

    bool need(size_t n) {
        if (!ok) return false;
        if (size_t(end - p) < n) {
            ok = false;
            err = "truncated GGUF header";
            return false;
        }
        return true;
    }
    template <typename T>
    T rd() {
        T v{};
        if (!need(sizeof(T))) return v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    uint8_t u8() { return rd<uint8_t>(); }
    uint32_t u32() { return rd<uint32_t>(); }
    uint64_t u64() { return rd<uint64_t>(); }
    std::string str() {
        const uint64_t n = u64();
        if (!ok || n > (1ull << 26) || !need(size_t(n))) {
            if (ok) { ok = false; err = "bad GGUF string"; }
            return {};
        }
        std::string s(reinterpret_cast<const char*>(p), size_t(n));
        p += n;
        return s;
    }
    void skip(uint64_t n) {
        if (!ok) return;
        if (n > uint64_t(end - p)) { ok = false; err = "truncated GGUF skip"; return; }
        p += n;
    }
};

size_t gguf_scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

void skip_array(Cursor& c, uint32_t elem_type, uint64_t n) {
    if (elem_type == 8) {
        for (uint64_t i = 0; i < n && c.ok; ++i) {
            uint64_t len = c.u64();
            c.skip(len);
        }
    } else {
        size_t es = gguf_scalar_size(elem_type);
        if (!es) {
            c.ok = false;
            c.err = "unsupported GGUF array element type";
            return;
        }
        c.skip(n * es);
    }
}

void skip_kv_value(Cursor& c, uint32_t t) {
    if (t == 8) {
        uint64_t n = c.u64();
        c.skip(n);
    } else if (t == 9) {
        uint32_t et = c.u32();
        uint64_t n = c.u64();
        skip_array(c, et, n);
    } else {
        size_t sz = gguf_scalar_size(t);
        if (!sz) {
            c.ok = false;
            c.err = "unsupported GGUF KV type";
            return;
        }
        c.skip(sz);
    }
}

bool read_int_array(Cursor& c, uint32_t t, std::vector<int64_t>& out) {
    if (t != 9) { skip_kv_value(c, t); return false; }
    uint32_t et = c.u32();
    uint64_t n = c.u64();
    out.clear();
    if (et == 4) {  // U32
        out.resize(size_t(n));
        for (uint64_t i = 0; i < n && c.ok; ++i) out[size_t(i)] = int64_t(c.u32());
        return true;
    }
    if (et == 5) {  // I32
        out.resize(size_t(n));
        for (uint64_t i = 0; i < n && c.ok; ++i) out[size_t(i)] = int64_t(int32_t(c.u32()));
        return true;
    }
    if (et == 11) {  // I64
        out.resize(size_t(n));
        for (uint64_t i = 0; i < n && c.ok; ++i) out[size_t(i)] = int64_t(c.u64());
        return true;
    }
    skip_array(c, et, n);
    return false;
}


bool read_scalar_i64(Cursor& c, uint32_t t, int64_t& out) {
    switch (t) {
        case 0: out = c.u8(); return true;
        case 1: out = int8_t(c.u8()); return true;
        case 2: out = c.rd<uint16_t>(); return true;
        case 3: out = int16_t(c.rd<uint16_t>()); return true;
        case 4: out = int64_t(c.u32()); return true;
        case 5: out = int64_t(int32_t(c.u32())); return true;
        case 7: out = int64_t(c.u8()); return true;
        case 10: out = int64_t(c.u64()); return true;
        case 11: out = int64_t(c.u64()); return true;
        default: skip_kv_value(c, t); return false;
    }
}

uint64_t type_block_elems_mtp(uint32_t t) {
    switch (t) {
        case 0: return 1;   // F32
        case 1: return 1;   // F16
        case 8: return 32;  // Q8_0
        case 30: return 1;  // BF16
        case T_MXFP4: return 32;
        default: return 0;
    }
}
uint64_t type_block_bytes_mtp(uint32_t t) {
    switch (t) {
        case 0: return 4;
        case 1: return 2;
        case 8: return 34;
        case 30: return 2;
        case T_MXFP4: return 17;
        default: return 0;
    }
}

bool parse_gguf_mtp(const std::string& path, MtpFile& f, std::string& err) {
    f.path = path;
    f.fd = ::open(path.c_str(), O_RDONLY);
    if (f.fd < 0) { err = "cannot open " + path; return false; }
    struct stat st{};
    if (fstat(f.fd, &st) != 0) { err = "fstat failed"; return false; }
    f.size = size_t(st.st_size);
    f.map = reinterpret_cast<uint8_t*>(mmap(nullptr, f.size, PROT_READ, MAP_PRIVATE, f.fd, 0));
    if (f.map == MAP_FAILED) { f.map = nullptr; err = "mmap failed"; return false; }
    try {
        Cursor c{f.map, f.map + f.size};
        char magic[4];
        if (!c.need(4)) throw std::runtime_error(c.err);
        std::memcpy(magic, c.p, 4); c.p += 4;
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("not a GGUF file");
        const uint32_t ver = c.u32();
        if (ver != 3) throw std::runtime_error("unsupported GGUF version " + std::to_string(ver));
        const uint64_t nt = c.u64();
        const uint64_t nkv = c.u64();
        if (!c.ok) throw std::runtime_error(c.err);

        for (uint64_t i = 0; i < nkv; ++i) {
            const std::string key = c.str();
            const uint32_t t = c.u32();
            if (!c.ok) throw std::runtime_error(c.err);
            if (key == "general.architecture" && t == 8) f.arch = c.str();
            else if (key == "general.alignment") {
                int64_t v = 0;
                if (read_scalar_i64(c, t, v) && v > 0) f.alignment = uint64_t(v);
            } else if (key == "nemochonk.block_count") read_scalar_i64(c, t, f.block_count);
            else if (key == "nemochonk.nextn_predict_layers") read_scalar_i64(c, t, f.nextn_layers);
            else if (key == "nemochonk.embedding_length") read_scalar_i64(c, t, f.embedding_length);
            else if (key == "nemochonk.vocab_size") read_scalar_i64(c, t, f.vocab_size);
            else if (key == "nemochonk.expert_count") read_scalar_i64(c, t, f.expert_count);
            else if (key == "nemochonk.expert_used_count") read_scalar_i64(c, t, f.expert_used_count);
            else if (key == "nemochonk.expert_shared_count") read_scalar_i64(c, t, f.expert_shared_count);
            else if (key == "nemochonk.moe_latent_size") read_scalar_i64(c, t, f.moe_latent);
            else if (key == "nemochonk.attention.head_count") read_scalar_i64(c, t, f.head_count);
            else if (key == "nemochonk.attention.key_length") read_scalar_i64(c, t, f.key_length);
            else if (key == "nemochonk.attention.indexer.head_count") read_scalar_i64(c, t, f.idx_head_count);
            else if (key == "nemochonk.attention.indexer.key_length") read_scalar_i64(c, t, f.idx_key_length);
            else if (key == "nemochonk.attention.indexer.top_k") read_scalar_i64(c, t, f.idx_top_k);
            else if (key == "nemochonk.expert_gating_func") read_scalar_i64(c, t, f.expert_gating_func);
            else if (key == "nemochonk.expert_weights_norm") read_scalar_i64(c, t, f.expert_weights_norm);
            else if (key == "nemochonk.expert_weights_scale" && (t == 6 || t == 12)) {
                if (t == 6) { float v = c.rd<float>(); f.routed_scale = v; }
                else f.routed_scale = c.rd<double>();
            } else if (key == "nemochonk.attention.layer_norm_rms_epsilon" && (t == 6 || t == 12)) {
                if (t == 6) { float v = c.rd<float>(); f.rms_eps = v; }
                else f.rms_eps = c.rd<double>();
            } else if (key == "nemochonk.attention.layer_norm_epsilon" && (t == 6 || t == 12)) {
                if (t == 6) { float v = c.rd<float>(); f.norm_eps = v; }
                else f.norm_eps = c.rd<double>();
            } else if (key == "nemochonk.router_bias_space" && t == 8) f.router_bias_space = c.str();
            else if (key == "nemochonk.feed_forward_length") read_int_array(c, t, f.ffn_len);
            else if (key == "nemochonk.expert_feed_forward_length") read_int_array(c, t, f.expert_ffn_len);
            else if (key == "nemochonk.attention.head_count_kv") read_int_array(c, t, f.kv_heads);
            else {
                // tokenizer.* and anything else: skip cheaply
                skip_kv_value(c, t);
            }
            if (!c.ok) throw std::runtime_error(c.err);
        }

        f.n_tensors = nt;
        f.tensors.reserve(size_t(nt));
        for (uint64_t i = 0; i < nt; ++i) {
            MtpTensorRef t;
            t.name = c.str();
            const uint32_t nd = c.u32();
            if (nd == 0 || nd > 4) throw std::runtime_error("bad tensor ndims");
            t.dims.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.dims[d] = c.u64();
            t.type = c.u32();
            t.offset = c.u64();
            if (!c.ok) throw std::runtime_error(c.err);
            const uint64_t be = type_block_elems_mtp(t.type);
            const uint64_t bb = type_block_bytes_mtp(t.type);
            if (!be || !bb) throw std::runtime_error("tensor " + t.name + ": unsupported type " +
                                                     std::to_string(t.type));
            if (t.dims[0] % be) throw std::runtime_error("tensor " + t.name + ": ne0 not block-aligned");
            t.row_bytes = (t.dims[0] / be) * bb;
            uint64_t rows = 1;
            for (size_t d = 1; d < t.dims.size(); ++d) rows *= t.dims[d];
            t.nbytes = t.row_bytes * rows;
            f.tensors.emplace(t.name, std::move(t));
        }
        const uint64_t header_bytes = uint64_t(c.p - f.map);
        const uint64_t align = f.alignment ? f.alignment : 32;
        f.data_start = (header_bytes + align - 1) / align * align;
        if (f.data_start > f.size) throw std::runtime_error("GGUF data start past EOF");
        for (const auto& kv : f.tensors) {
            const auto& t = kv.second;
            if (t.offset > f.size - f.data_start ||
                t.nbytes > f.size - f.data_start - t.offset) {
                throw std::runtime_error("tensor " + t.name + " out of file bounds");
            }
            if (t.nbytes != 0 && t.nbytes < t.row_bytes) {
                throw std::runtime_error("tensor " + t.name + " bad size");
            }
        }
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        f.close();
        return false;
    }
}

void require_tensor(const MtpFile& f, const std::string& name, uint32_t type,
                    int ndims, std::initializer_list<int64_t> shape) {
    const auto* t = f.find(name);
    if (!t) throw std::runtime_error("missing MTP tensor " + name);
    if (t->type != type) {
        throw std::runtime_error("MTP tensor " + name + " type " + std::to_string(t->type) +
                                 " expected " + std::to_string(type));
    }
    if (int(t->dims.size()) != ndims) {
        throw std::runtime_error("MTP tensor " + name + " ndims mismatch");
    }
    int i = 0;
    for (int64_t d : shape) {
        if (int64_t(t->dims[size_t(i)]) != d) {
            throw std::runtime_error("MTP tensor " + name + " dim[" + std::to_string(i) +
                                     "] = " + std::to_string(t->dims[size_t(i)]) +
                                     " expected " + std::to_string(d));
        }
        ++i;
    }
    if (t->row_bytes * (t->dims.size() > 1 ? t->dims[1] : 1) *
            (t->dims.size() > 2 ? t->dims[2] : 1) != t->nbytes) {
        throw std::runtime_error("MTP tensor " + name + " nbytes mismatch");
    }
}

void validate_mtp_file(const MtpFile& f, M5MtpInfo& info) {
    if (f.arch != "nemochonk") throw std::runtime_error("MTP: wrong architecture '" + f.arch + "'");
    if (f.block_count != 41) throw std::runtime_error("MTP: block_count != 41");
    if (f.nextn_layers != 1) throw std::runtime_error("MTP: nextn_predict_layers != 1");
    if (f.embedding_length != kH) throw std::runtime_error("MTP: embedding_length != 3072");
    if (f.vocab_size != 262144) throw std::runtime_error("MTP: vocab_size != 262144");
    if (f.expert_count != kExperts) throw std::runtime_error("MTP: expert_count != 512");
    if (f.expert_used_count != kTopK) throw std::runtime_error("MTP: expert_used_count != 10");
    if (f.expert_shared_count != 1) throw std::runtime_error("MTP: expert_shared_count != 1");
    if (f.moe_latent != kLatent) throw std::runtime_error("MTP: moe_latent_size != 768");
    if (f.head_count != kQHeads) throw std::runtime_error("MTP: head_count != 16");
    if (f.key_length != kHeadDim) throw std::runtime_error("MTP: key_length != 256");
    if (f.idx_head_count != kIdxHeads) throw std::runtime_error("MTP: indexer.head_count != 4");
    if (f.idx_key_length != kIdxDim) throw std::runtime_error("MTP: indexer.key_length != 128");
    if (f.idx_top_k != kIdxTopK) throw std::runtime_error("MTP: indexer.top_k != 2048");
    if (f.expert_gating_func != 2) throw std::runtime_error("MTP: expert_gating_func != sigmoid(2)");
    if (f.expert_weights_norm != 1) throw std::runtime_error("MTP: expert_weights_norm != true");
    if (f.router_bias_space != "score") throw std::runtime_error("MTP: router_bias_space != score");
    if (std::fabs(f.rms_eps - 1e-5) > 1e-7) throw std::runtime_error("MTP: rms eps mismatch");
    if (std::fabs(f.norm_eps - 1e-6) > 1e-8) throw std::runtime_error("MTP: norm eps mismatch");
    if (std::fabs(f.routed_scale - 3.16) > 1e-4) throw std::runtime_error("MTP: routed scale mismatch");
    auto check_layer_arr = [&](const std::vector<int64_t>& v, int64_t want40) {
        if (v.empty()) return;
        if (v.size() != 41) throw std::runtime_error("MTP: layer metadata array size != 41");
        if (v[40] != want40) throw std::runtime_error("MTP: block 40 layer metadata mismatch");
    };
    check_layer_arr(f.ffn_len, 0);
    check_layer_arr(f.expert_ffn_len, kExpertHidden);
    check_layer_arr(f.kv_heads, 1);

    // Required 29 tensors of the MXFP4 sidecar.
    require_tensor(f, "token_embd.weight", 8, 2, {kH, 262144});
    require_tensor(f, "output.weight", 8, 2, {kH, 262144});
    require_tensor(f, "blk.40.attn_norm.weight", 0, 1, {kH});
    require_tensor(f, "blk.40.ffn_norm.weight", 0, 1, {kH});
    require_tensor(f, "blk.40.ffn_pre_exp_norm.weight", 0, 1, {kH});
    require_tensor(f, "blk.40.ffn_routed_norm.weight", 0, 1, {kLatent});
    require_tensor(f, "blk.40.exp_probs_b.bias", 0, 1, {kExperts});
    require_tensor(f, "blk.40.ffn_gate_inp.weight", 0, 2, {kH, kExperts});
    require_tensor(f, "blk.40.ffn_latent_down.weight", 8, 2, {kH, kLatent});
    require_tensor(f, "blk.40.ffn_latent_up.weight", 8, 2, {kLatent, kH});
    require_tensor(f, "blk.40.ffn_up_shexp.weight", 8, 2, {kH, kExpertHidden});
    require_tensor(f, "blk.40.ffn_down_shexp.weight", 8, 2, {kExpertHidden, kH});
    require_tensor(f, "blk.40.ffn_up_exps.weight", T_MXFP4, 3, {kLatent, kExpertHidden, kExperts});
    require_tensor(f, "blk.40.ffn_down_exps.weight", T_MXFP4, 3, {kExpertHidden, kLatent, kExperts});
    require_tensor(f, "blk.40.attn_q.weight", 8, 2, {kH, kQDim});
    require_tensor(f, "blk.40.attn_k.weight", 8, 2, {kH, kHeadDim});
    require_tensor(f, "blk.40.attn_v.weight", 8, 2, {kH, kHeadDim});
    require_tensor(f, "blk.40.attn_output.weight", 8, 2, {kQDim, kH});
    require_tensor(f, "blk.40.indexer.attn_q_b.weight", 8, 2, {kH, kIdxHeads * kIdxDim});
    require_tensor(f, "blk.40.indexer.attn_k.weight", 8, 2, {kH, kIdxDim});
    require_tensor(f, "blk.40.indexer.proj.weight", 0, 2, {kH, kIdxHeads});
    require_tensor(f, "blk.40.indexer.q_norm.weight", 0, 1, {kH});
    require_tensor(f, "blk.40.indexer.q_norm.bias", 0, 1, {kH});
    require_tensor(f, "blk.40.indexer.k_norm.weight", 0, 1, {kIdxDim});
    require_tensor(f, "blk.40.indexer.k_norm.bias", 0, 1, {kIdxDim});
    require_tensor(f, "blk.40.nextn.eh_proj.weight", 8, 2, {2 * kH, kH});
    require_tensor(f, "blk.40.nextn.enorm.weight", 0, 1, {kH});
    require_tensor(f, "blk.40.nextn.hnorm.weight", 0, 1, {kH});
    require_tensor(f, "blk.40.nextn.shared_head_norm.weight", 0, 1, {kH});

    info.hidden = kH;
    info.vocab = 262144;
    info.n_experts = kExperts;
    info.top_k = kTopK;
    info.latent = kLatent;
    info.expert_hidden = kExpertHidden;
    info.q_heads = kQHeads;
    info.head_dim = kHeadDim;
    info.idx_heads = kIdxHeads;
    info.idx_dim = kIdxDim;
    info.idx_topk = kIdxTopK;
    info.rms_eps = float(f.rms_eps);
    info.norm_eps = float(f.norm_eps);
    info.routed_scale = float(f.routed_scale);
    info.n_tensors = int(f.n_tensors);
    info.file_bytes = uint64_t(f.size);
    uint64_t exps = f.find("blk.40.ffn_up_exps.weight")->nbytes +
                    f.find("blk.40.ffn_down_exps.weight")->nbytes;
    info.vram_experts_bytes = exps;
    uint64_t other = 0;
    for (const auto& kv : f.tensors) {
        if (kv.first == "token_embd.weight") continue;
        if (kv.first == "blk.40.ffn_up_exps.weight" ||
            kv.first == "blk.40.ffn_down_exps.weight") continue;
        other += kv.second.nbytes;
    }
    info.vram_other_bytes = other;
}

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------
__device__ __forceinline__ float warp_sum_f(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ double block_sum_d(double v, double* sh) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    v = warp_sum_d(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        double t = 0.0;
        const int nw = int(blockDim.x >> 5);
        for (int w = 0; w < nw; ++w) t += sh[w];
        sh[0] = t;
    }
    __syncthreads();
    return sh[0];
}

__device__ __forceinline__ float fp16_ld_mtp(const uint8_t* p) {
    uint16_t u;
    memcpy(&u, p, 2);
    return __half2float(__ushort_as_half(u));
}

__device__ __forceinline__ float clamp_relu2_f(float x) {
    float c = 16.0f * tanhf(x / 16.0f);
    if (c < 0.0f) c = 0.0f;
    return c * c;
}

__device__ __forceinline__ float e8m0_half_dev(uint8_t e) {
    const uint32_t bits = (e < 2) ? (0x00200000u << e) : (uint32_t(e - 1) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float mxfp4_val(uint32_t n) {
    // kvalues_mxfp4 = {0,1,2,3,4,6,8,12, 0,-1,-2,-3,-4,-6,-8,-12}
    // magnitudes packed 4 bits each: 0xC8643210 >> (4*(n&7)).
    const uint32_t mag = (0xC8643210u >> ((n & 7u) * 4u)) & 0xFu;
    const float v = float(mag);
    return (n & 8u) ? -v : v;
}

__global__ void __launch_bounds__(256) rmsnorm_kernel(const float* __restrict__ x,
                                                      const float* __restrict__ w, int N,
                                                      float eps, float* __restrict__ y) {
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) rmsnorm_batch_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w, int M, int N, float eps,
    float* __restrict__ y_b) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    float* y = y_b + size_t(t) * N;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) rmsnorm_pair_kernel(
    const float* __restrict__ x0, const float* __restrict__ w0,
    const float* __restrict__ x1, const float* __restrict__ w1, int N, float eps,
    float* __restrict__ y0, float* __restrict__ y1) {
    const int sel = blockIdx.x;
    const float* x = sel ? x1 : x0;
    const float* w = sel ? w1 : w0;
    float* y = sel ? y1 : y0;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

__global__ void __launch_bounds__(256) layernorm_kernel(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    int N, float eps, float* __restrict__ y) {
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256) y[i] = (sx[i] - meanf) * inv * w[i] + b[i];
}

__global__ void __launch_bounds__(256) layernorm_batch_kernel(
    const float* __restrict__ x_b, const float* __restrict__ w, const float* __restrict__ b,
    int M, int N, float eps, float* __restrict__ y_b) {
    const int t = blockIdx.x;
    if (t >= M) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    const float* x = x_b + size_t(t) * N;
    float* y = y_b + size_t(t) * N;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256) y[i] = (sx[i] - meanf) * inv * w[i] + b[i];
}

__global__ void __launch_bounds__(256) concat2_batch_kernel(
    const float* __restrict__ a_b, const float* __restrict__ b_b, int M, int N,
    float* __restrict__ out_b) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * 2 * N) return;
    const int t = idx / (2 * N);
    const int j = idx - t * 2 * N;
    out_b[idx] = (j < N) ? a_b[t * N + j] : b_b[t * N + (j - N)];
}

// Q8_0 GEMV for 1..8 tokens (weight read once). x is token-major [TT, K],
// y is token-major [TT, N]. M = active tokens (<= TT).
template <int TT, bool ACT>
__global__ void __launch_bounds__(256) q8_0_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, int M, float alpha, float beta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    const int64_t nb = K / 32;
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* p = wr + b * 34;
        const float d = fp16_ld_mtp(p);
        const float wq = d * float(int8_t(p[2 + lane]));
        const float* xb = x + b * 32 + lane;
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < M) acc[t] = fmaf(wq, xb[int64_t(t) * K], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= M) continue;
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0) {
            if (ACT) a = clamp_relu2_f(a);
            float v = alpha * a;
            if (beta != 0.f) v += beta * y[int64_t(t) * N + row];
            y[int64_t(t) * N + row] = v;
        }
    }
}

// Repacked Q8_0 GEMV: scales separated from aligned 32-byte quant blocks
// (scale half[nb], qs uint8[K] per row). 8 lanes per 32-elem block, each lane
// 4 contiguous int8 weights + float4 x. Used for all Q8 matrices and the
// exact Q8 draft head.
template <bool ACT>
__global__ void __launch_bounds__(256) q8_0_repacked_gemv_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ x, float* __restrict__ y,
    float alpha, float beta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    const int g = lane >> 3;   // 0..3: block within warp iteration
    const int sub = lane & 7;  // 0..7: 4 weights within 32-elem block
    float acc = 0.f;
    for (int64_t b = g; b < nb; b += 4) {
        const int64_t off = b * 32 + 4 * sub;
        uint32_t q4;
        memcpy(&q4, wq + off, 4);
        const float4 xv = *reinterpret_cast<const float4*>(x + off);
        const float d = __half2float(__ushort_as_half(ws[b]));
        const float q0 = float(int8_t(q4 & 0xFFu));
        const float q1 = float(int8_t((q4 >> 8) & 0xFFu));
        const float q2 = float(int8_t((q4 >> 16) & 0xFFu));
        const float q3 = float(int8_t((q4 >> 24) & 0xFFu));
        float s = q0 * xv.x;
        s = fmaf(q1, xv.y, s);
        s = fmaf(q2, xv.z, s);
        s = fmaf(q3, xv.w, s);
        acc = fmaf(d, s, acc);
    }
    float a = acc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) {
        if (ACT) a = clamp_relu2_f(a);
        float v = alpha * a;
        if (beta != 0.f) v += beta * y[row];
        y[row] = v;
    }
}

// Batched repacked Q8_0 GEMV for observe_target_batch (TT tokens, weight read once).
template <int TT, bool ACT>
__global__ void __launch_bounds__(256) q8_0_repacked_batch_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ x, float* __restrict__ y,
    int M, float alpha, float beta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    const int g = lane >> 3;
    const int sub = lane & 7;
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int64_t b = g; b < nb; b += 4) {
        const int64_t off = b * 32 + 4 * sub;
        uint32_t q4;
        memcpy(&q4, wq + off, 4);
        const float d = __half2float(__ushort_as_half(ws[b]));
        const float q0 = float(int8_t(q4 & 0xFFu));
        const float q1 = float(int8_t((q4 >> 8) & 0xFFu));
        const float q2 = float(int8_t((q4 >> 16) & 0xFFu));
        const float q3 = float(int8_t((q4 >> 24) & 0xFFu));
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < M) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + off);
                float s = q0 * xv.x;
                s = fmaf(q1, xv.y, s);
                s = fmaf(q2, xv.z, s);
                s = fmaf(q3, xv.w, s);
                acc[t] = fmaf(d, s, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= M) continue;
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0) {
            if (ACT) a = clamp_relu2_f(a);
            float v = alpha * a;
            if (beta != 0.f) v += beta * y[int64_t(t) * N + row];
            y[int64_t(t) * N + row] = v;
        }
    }
}

__device__ __forceinline__ float q8_repacked_dot_lane(
    const uint8_t* __restrict__ wq, const uint16_t* __restrict__ ws, int64_t nb,
    const float* __restrict__ x, int lane) {
    const int g = lane >> 3;
    const int sub = lane & 7;
    float acc = 0.f;
    for (int64_t b = g; b < nb; b += 4) {
        const int64_t off = b * 32 + 4 * sub;
        uint32_t q4;
        memcpy(&q4, wq + off, 4);
        const float4 xv = *reinterpret_cast<const float4*>(x + off);
        const float d = __half2float(__ushort_as_half(ws[b]));
        const float q0 = float(int8_t(q4 & 0xFFu));
        const float q1 = float(int8_t((q4 >> 8) & 0xFFu));
        const float q2 = float(int8_t((q4 >> 16) & 0xFFu));
        const float q3 = float(int8_t((q4 >> 24) & 0xFFu));
        float s = q0 * xv.x;
        s = fmaf(q1, xv.y, s);
        s = fmaf(q2, xv.z, s);
        s = fmaf(q3, xv.w, s);
        acc = fmaf(d, s, acc);
    }
    return acc;
}

// Fused epilogue repacked Q8 GEMV: NUMADD=1 -> y = add1 + dot ;
// NUMADD=2 -> y = (add1 + add2) + dot (matches add_kernel / add3_kernel).
template <int NUMADD>
__global__ void __launch_bounds__(256) q8_0_repacked_add_gemv_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ x, float* __restrict__ y,
    const float* __restrict__ add1, const float* __restrict__ add2) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    float a = q8_repacked_dot_lane(wq, ws, nb, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) {
        if constexpr (NUMADD == 1) {
            y[row] = add1[row] + a;
        } else {
            y[row] = (add1[row] + add2[row]) + a;
        }
    }
}

// Repacked eh_proj GEMV reading concat(x0[0..Khalf), x1[0..Khalf)) without a
// materialized concat buffer.
__global__ void __launch_bounds__(256) q8_0_repacked_split_gemv_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, int64_t Khalf, const float* __restrict__ x0,
    const float* __restrict__ x1, float* __restrict__ y) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    const int g = lane >> 3;
    const int sub = lane & 7;
    float acc = 0.f;
    for (int64_t b = g; b < nb; b += 4) {
        const int64_t base = b * 32;
        const bool second = base >= Khalf;
        const float* x = second ? x1 : x0;
        const int64_t xoff = (second ? (base - Khalf) : base) + 4 * sub;
        uint32_t q4;
        memcpy(&q4, wq + base + 4 * sub, 4);
        const float4 xv = *reinterpret_cast<const float4*>(x + xoff);
        const float d = __half2float(__ushort_as_half(ws[b]));
        const float q0 = float(int8_t(q4 & 0xFFu));
        const float q1 = float(int8_t((q4 >> 8) & 0xFFu));
        const float q2 = float(int8_t((q4 >> 16) & 0xFFu));
        const float q3 = float(int8_t((q4 >> 24) & 0xFFu));
        float s = q0 * xv.x;
        s = fmaf(q1, xv.y, s);
        s = fmaf(q2, xv.z, s);
        s = fmaf(q3, xv.w, s);
        acc = fmaf(d, s, acc);
    }
    float a = acc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) y[row] = a;
}

struct Q8Group4 {
    const uint8_t* qs[4];
    const uint16_t* scales[4];
    int64_t K[4];
    int64_t N[4];
    int64_t off[4];
    float* y[4];
};

// 4 same-input Q8 matrices (q/k/v/indexer-k) in one launch.
__global__ void __launch_bounds__(256) q8_0_repacked_group4_kernel(
    Q8Group4 g, int64_t total_rows, const float* __restrict__ x) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row_g = int64_t(blockIdx.x) * 8 + warp;
    if (row_g >= total_rows) return;
    int p = 0;
    while (p < 3 && row_g >= g.off[p] + g.N[p]) ++p;
    const int64_t row = row_g - g.off[p];
    const int64_t nb = g.K[p] / 32;
    const uint8_t* wq = g.qs[p] + uint64_t(row) * uint64_t(g.K[p]);
    const uint16_t* ws = g.scales[p] + uint64_t(row) * uint64_t(nb);
    float a = q8_repacked_dot_lane(wq, ws, nb, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) g.y[p][row] = a;
}

// Q4_0 draft head GEMV (separated scale half[nb] + 16 nibble bytes/block).
// 4 lanes per 32-elem block, 8 blocks/warp/iteration; nibbles decode as
// (q - 8) * d, 4-byte aligned q loads and two float4 x loads per lane.
__global__ void __launch_bounds__(256) q4_0_head_gemv_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ x, float* __restrict__ y,
    float alpha, float beta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K / 2);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    const int g = lane >> 2;   // 0..7: block within warp iteration
    const int sub = lane & 3;  // 0..3: 4 bytes = 8 weights per lane
    float acc = 0.f;
    for (int64_t b = g; b < nb; b += 8) {
        uint32_t q4;
        memcpy(&q4, wq + b * 16 + 4 * sub, 4);
        const float d = __half2float(__ushort_as_half(ws[b]));
        const float4 xlo = *reinterpret_cast<const float4*>(x + b * 32 + 4 * sub);
        const float4 xhi = *reinterpret_cast<const float4*>(x + b * 32 + 16 + 4 * sub);
        const float v0l = float(int(q4 & 0xFu) - 8);
        const float v0h = float(int((q4 >> 4) & 0xFu) - 8);
        const float v1l = float(int((q4 >> 8) & 0xFu) - 8);
        const float v1h = float(int((q4 >> 12) & 0xFu) - 8);
        const float v2l = float(int((q4 >> 16) & 0xFu) - 8);
        const float v2h = float(int((q4 >> 20) & 0xFu) - 8);
        const float v3l = float(int((q4 >> 24) & 0xFu) - 8);
        const float v3h = float(int((q4 >> 28) & 0xFu) - 8);
        float dot = v0l * xlo.x;
        dot = fmaf(v1l, xlo.y, dot);
        dot = fmaf(v2l, xlo.z, dot);
        dot = fmaf(v3l, xlo.w, dot);
        dot = fmaf(v0h, xhi.x, dot);
        dot = fmaf(v1h, xhi.y, dot);
        dot = fmaf(v2h, xhi.z, dot);
        dot = fmaf(v3h, xhi.w, dot);
        acc = fmaf(d, dot, acc);
    }
    float a = acc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) {
        float v = alpha * a;
        if (beta != 0.f) v += beta * y[row];
        y[row] = v;
    }
}

// Q4_0 draft-head GEMV processing R rows per warp: x is loaded once per
// 32-element block and reused across R rows (cuts L1 x traffic/instructions).
template <int R>
__global__ void __launch_bounds__(256) q4_0_head_gemv_r_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ x, float* __restrict__ y,
    float alpha, float beta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row0 = (int64_t(blockIdx.x) * 8 + warp) * R;
    if (row0 >= N) return;
    const int64_t nb = K / 32;
    const int g = lane >> 2;
    const int sub = lane & 3;
    const uint8_t* wq[R];
    const uint16_t* ws[R];
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.f;
        if (row0 + r < N) {
            wq[r] = qs + uint64_t(row0 + r) * uint64_t(K / 2);
            ws[r] = scales + uint64_t(row0 + r) * uint64_t(nb);
        } else {
            wq[r] = nullptr;
            ws[r] = nullptr;
        }
    }
    for (int64_t b = g; b < nb; b += 8) {
        const float4 xlo = *reinterpret_cast<const float4*>(x + b * 32 + 4 * sub);
        const float4 xhi = *reinterpret_cast<const float4*>(x + b * 32 + 16 + 4 * sub);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (wq[r] == nullptr) continue;
            uint32_t q4;
            memcpy(&q4, wq[r] + b * 16 + 4 * sub, 4);
            const float d = __half2float(__ushort_as_half(ws[r][b]));
            const float v0l = float(int(q4 & 0xFu) - 8);
            const float v0h = float(int((q4 >> 4) & 0xFu) - 8);
            const float v1l = float(int((q4 >> 8) & 0xFu) - 8);
            const float v1h = float(int((q4 >> 12) & 0xFu) - 8);
            const float v2l = float(int((q4 >> 16) & 0xFu) - 8);
            const float v2h = float(int((q4 >> 20) & 0xFu) - 8);
            const float v3l = float(int((q4 >> 24) & 0xFu) - 8);
            const float v3h = float(int((q4 >> 28) & 0xFu) - 8);
            float dot = v0l * xlo.x;
            dot = fmaf(v1l, xlo.y, dot);
            dot = fmaf(v2l, xlo.z, dot);
            dot = fmaf(v3l, xlo.w, dot);
            dot = fmaf(v0h, xhi.x, dot);
            dot = fmaf(v1h, xhi.y, dot);
            dot = fmaf(v2h, xhi.z, dot);
            dot = fmaf(v3h, xhi.w, dot);
            acc[r] = fmaf(d, dot, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (wq[r] == nullptr) continue;
        float a = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0) {
            const int64_t row = row0 + r;
            float v = alpha * a;
            if (beta != 0.f) v += beta * y[row];
            y[row] = v;
        }
    }
}

// Derive Q4_0 repacked head blocks from a contiguous chunk of raw Q8_0 blocks
// (standard Q4_0 quantization of decoded Q8_0 weights). Chunk holds `chunk_blocks`
// 34-byte Q8 blocks = chunk_rows*nb blocks; output rows start at row_base.
__global__ void __launch_bounds__(32) q4_0_from_q8_kernel(
    const uint8_t* __restrict__ raw, int64_t nb, int64_t row_base,
    uint8_t* __restrict__ qs_out, uint16_t* __restrict__ scales_out) {
    const int64_t blk = blockIdx.x;
    const int64_t local_row = blk / nb;
    const int64_t b = blk - local_row * nb;
    const uint8_t* p = raw + blk * 34;
    const int lane = threadIdx.x;  // 0..31
    const float d8 = fp16_ld_mtp(p);
    const float xv = d8 * float(int8_t(p[2 + lane]));
    float amax = fabsf(xv);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    // Deterministic tie-break matching quantize_row_q4_0_ref: first element
    // (lowest index) with the maximum absolute value supplies the signed max.
    const uint32_t max_mask = __ballot_sync(0xffffffffu, fabsf(xv) == amax);
    const float maxv = __shfl_sync(0xffffffffu, xv, __ffs(int(max_mask)) - 1);
    const float d = maxv / -8.0f;
    const float id = d != 0.f ? 1.0f / d : 0.0f;
    const int64_t out_row = row_base + local_row;
    if (lane < 16) {
        const float xl = d8 * float(int8_t(p[2 + lane]));
        const float xh = d8 * float(int8_t(p[2 + 16 + lane]));
        int q0 = int(xl * id + 8.5f);
        int q1 = int(xh * id + 8.5f);
        if (q0 < 0) q0 = 0;
        if (q0 > 15) q0 = 15;
        if (q1 < 0) q1 = 0;
        if (q1 > 15) q1 = 15;
        uint8_t* dst = qs_out + (out_row * nb + b) * 16;
        dst[lane] = uint8_t(q0 | (q1 << 4));
        if (lane == 0) {
            const __half h = __float2half(d);
            scales_out[out_row * nb + b] = __half_as_ushort(h);
        }
    }
}

// F32 GEMV for 1..8 tokens (K multiple of 4, matrices 16-byte aligned).
template <int TT>
__global__ void __launch_bounds__(256) f32_gemv_kernel(
    const float* __restrict__ W, int64_t K, int64_t N, const float* __restrict__ x,
    float* __restrict__ y, int M, float alpha) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const float* wr = W + uint64_t(row) * uint64_t(K);
    float acc[TT];
#pragma unroll
    for (int t = 0; t < TT; ++t) acc[t] = 0.f;
    for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
        const float4 w = *reinterpret_cast<const float4*>(wr + i);
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < M) {
                const float4 xv = *reinterpret_cast<const float4*>(x + int64_t(t) * K + i);
                acc[t] = fmaf(w.x, xv.x, acc[t]);
                acc[t] = fmaf(w.y, xv.y, acc[t]);
                acc[t] = fmaf(w.z, xv.z, acc[t]);
                acc[t] = fmaf(w.w, xv.w, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t >= M) continue;
        float a = acc[t];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0) y[int64_t(t) * N + row] = alpha * a;
    }
}

// MXFP4 GEMV: warp per row; each lane decodes 8 elements of one 32-elem block
// (4 lanes per block => 8 blocks per warp iteration, coalesced 16-byte qs).
template <bool ACT>
__global__ void __launch_bounds__(256) mxfp4_gemv_kernel(
    const uint8_t* __restrict__ W, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y, float alpha, float beta) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = W + uint64_t(row) * row_bytes;
    const int64_t nb = K / 32;
    const int g = lane >> 2;   // block group 0..7
    const int sub = lane & 3;  // 4 lanes per 32-element block
    float acc = 0.f;
    for (int64_t b = g; b < nb; b += 8) {
        const uint8_t* p = wr + b * 17;
        const float d = e8m0_half_dev(p[0]);
        const uint8_t* qs = p + 1 + 4 * sub;
        const float4 xlo = *reinterpret_cast<const float4*>(x + b * 32 + 4 * sub);
        const float4 xhi = *reinterpret_cast<const float4*>(x + b * 32 + 16 + 4 * sub);
        const uint32_t q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
        float dot = 0.f;
        dot = fmaf(mxfp4_val(q0 & 15u), xlo.x, dot);
        dot = fmaf(mxfp4_val(q0 >> 4), xhi.x, dot);
        dot = fmaf(mxfp4_val(q1 & 15u), xlo.y, dot);
        dot = fmaf(mxfp4_val(q1 >> 4), xhi.y, dot);
        dot = fmaf(mxfp4_val(q2 & 15u), xlo.z, dot);
        dot = fmaf(mxfp4_val(q2 >> 4), xhi.z, dot);
        dot = fmaf(mxfp4_val(q3 & 15u), xlo.w, dot);
        dot = fmaf(mxfp4_val(q3 >> 4), xhi.w, dot);
        acc = fmaf(d, dot, acc);
    }
    float a = acc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) {
        if (ACT) a = clamp_relu2_f(a);
        float v = alpha * a;
        if (beta != 0.f) v += beta * y[row];
        y[row] = v;
    }
}

__device__ __forceinline__ float mxfp4_row_dot_lane(const uint8_t* __restrict__ wr,
                                                     int64_t nb, const float* __restrict__ x,
                                                     int lane) {
    const int g = lane >> 2;
    const int sub = lane & 3;
    float acc = 0.f;
    for (int64_t b = g; b < nb; b += 8) {
        const uint8_t* p = wr + b * 17;
        const float d = e8m0_half_dev(p[0]);
        const uint8_t* qs = p + 1 + 4 * sub;
        const float4 xlo = *reinterpret_cast<const float4*>(x + b * 32 + 4 * sub);
        const float4 xhi = *reinterpret_cast<const float4*>(x + b * 32 + 16 + 4 * sub);
        const uint32_t q0 = qs[0], q1 = qs[1], q2 = qs[2], q3 = qs[3];
        float dot = 0.f;
        dot = fmaf(mxfp4_val(q0 & 15u), xlo.x, dot);
        dot = fmaf(mxfp4_val(q0 >> 4), xhi.x, dot);
        dot = fmaf(mxfp4_val(q1 & 15u), xlo.y, dot);
        dot = fmaf(mxfp4_val(q1 >> 4), xhi.y, dot);
        dot = fmaf(mxfp4_val(q2 & 15u), xlo.z, dot);
        dot = fmaf(mxfp4_val(q2 >> 4), xhi.z, dot);
        dot = fmaf(mxfp4_val(q3 & 15u), xlo.w, dot);
        dot = fmaf(mxfp4_val(q3 >> 4), xhi.w, dot);
        acc = fmaf(d, dot, acc);
    }
    return acc;
}

struct ExpertList {
    const uint8_t* up[kTopK];
    const uint8_t* down[kTopK];
    float w[kTopK];
};

// Fused top-10 expert up (grid (N/8, 10)) and down (grid (N/8, 10)) plus
// weighted reduction in top-k order: 3 launches instead of 20.
__global__ void __launch_bounds__(256) moe_expert_up_kernel(
    ExpertList e, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y_batch) {
    const int k = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = e.up[k] + uint64_t(row) * row_bytes;
    float a = mxfp4_row_dot_lane(wr, K / 32, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) y_batch[size_t(k) * size_t(N) + size_t(row)] = clamp_relu2_f(a);
}

__global__ void __launch_bounds__(256) moe_expert_down_kernel(
    ExpertList e, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ eup_batch, float* __restrict__ edown_batch) {
    const int k = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr = e.down[k] + uint64_t(row) * row_bytes;
    const float* x = eup_batch + size_t(k) * size_t(K);
    float a = mxfp4_row_dot_lane(wr, K / 32, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) edown_batch[size_t(k) * size_t(N) + size_t(row)] = e.w[k] * a;
}

__global__ void __launch_bounds__(256) moe_expert_reduce_kernel(
    const float* __restrict__ edown_batch, float* __restrict__ y, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) s += edown_batch[size_t(k) * size_t(N) + size_t(i)];
    y[i] = s;
}

__global__ void __launch_bounds__(32) mxfp4_dequant_kernel(
    const uint8_t* __restrict__ src, int64_t nblocks, float* __restrict__ dst) {
    const int64_t b = blockIdx.x;
    if (b >= nblocks) return;
    const int lane = threadIdx.x;  // 0..31
    const uint8_t* p = src + b * 17;
    const float d = e8m0_half_dev(p[0]);
    const uint8_t* qs = p + 1;
    const uint32_t nib = (lane < 16) ? (qs[lane] & 0x0Fu) : (qs[lane - 16] >> 4);
    dst[b * 32 + lane] = float(mxfp4_val(nib)) * d;
}

// Q8_0 drafter KV/indexer storage (output-lossless: drafts are always verified
// by the target model; only proposal acceptance can change).
//   kv row  (544 B): fp16 scales[16] (K blocks 0..7, V blocks 8..15) then
//                    int8 codes[512] (K 256 then V 256), 32-weight blocks.
//   idx row (136 B): fp16 scales[4] then int8 codes[128].
constexpr int kMtqKvScales = 32;   // 16 * 2 B
constexpr int kMtqKvCodes = 512;
constexpr int kMtqKvRow = kMtqKvScales + kMtqKvCodes;  // 544
constexpr int kMtqIdxScales = 8;   // 4 * 2 B
constexpr int kMtqIdxCodes = 128;
constexpr int kMtqIdxRow = kMtqIdxScales + kMtqIdxCodes;  // 136

__device__ __forceinline__ void mtp_q8_quant_warp(float x, uint8_t* scale_ptr,
                                                  int8_t* code_ptr, int lane) {
    float a = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const float inv = (a > 0.f) ? (127.0f / a) : 0.f;
    int q = __float2int_rn(x * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    if (lane == 0) {
        const __half h = __float2half_rn(a / 127.0f);
        *reinterpret_cast<uint16_t*>(scale_ptr) = __half_as_ushort(h);
    }
    code_ptr[lane] = int8_t(q);
}

__device__ __forceinline__ void mtp_s8x4_to_f4(uint32_t w, float* v) {
    w ^= 0x80808080u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t bits = __byte_perm(w, 0x4B000000u, 0x7440u + j);
        v[j] = __uint_as_float(bits) - 8388736.0f;
    }
}

__device__ __forceinline__ void mtp_append_quant_rows(
    uint8_t* __restrict__ kv, uint8_t* __restrict__ idx_cache, int pos,
    const float* __restrict__ k_row, const float* __restrict__ v_row,
    const float* __restrict__ idx_row) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint8_t* krow = kv + size_t(pos) * kMtqKvRow;
    if (warp < 8) {
        const int b = warp;
        mtp_q8_quant_warp(k_row[b * 32 + lane], krow + 2 * b,
                          reinterpret_cast<int8_t*>(krow + kMtqKvScales + b * 32), lane);
        mtp_q8_quant_warp(v_row[b * 32 + lane], krow + 16 + 2 * b,
                          reinterpret_cast<int8_t*>(krow + kMtqKvScales + 256 + b * 32),
                          lane);
    }
    if (warp < 4) {
        const int b = warp;
        uint8_t* irow = idx_cache + size_t(pos) * kMtqIdxRow;
        mtp_q8_quant_warp(idx_row[b * 32 + lane], irow + 2 * b,
                          reinterpret_cast<int8_t*>(irow + kMtqIdxScales + b * 32), lane);
    }
}

__global__ void __launch_bounds__(256) append_kv_batch_kernel(
    uint8_t* __restrict__ kv, uint8_t* __restrict__ idx_cache, int pos0, int M,
    const float* __restrict__ k_b, const float* __restrict__ v_b,
    const float* __restrict__ idxk_b) {
    const int t = blockIdx.x;
    if (t >= M) return;
    mtp_append_quant_rows(kv, idx_cache, pos0 + t, k_b + size_t(t) * kHeadDim,
                          v_b + size_t(t) * kHeadDim, idxk_b + size_t(t) * kIdxDim);
}

__global__ void __launch_bounds__(256) append_kv1_kernel(
    uint8_t* __restrict__ kv, uint8_t* __restrict__ idx_cache, int pos,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ idxk) {
    mtp_append_quant_rows(kv, idx_cache, pos, k, v, idxk);
}

__global__ void __launch_bounds__(128) idx_score_kernel(
    const uint8_t* __restrict__ idx_cache, const float* __restrict__ qi,
    const float* __restrict__ iw, float* __restrict__ scores, int base) {
    const int j = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // head 0..3
    const int lane = tid & 31;
    const float* qh = qi + warp * kIdxDim;
    const uint8_t* row = idx_cache + size_t(base + j) * kMtqIdxRow;
    const int d0 = lane * 4;
    const int blk = lane >> 3;            // 32-dim block (8 lanes per block)
    const int blk_off = (lane & 7) * 4;   // offset within 32 int8 codes
    const float kscale =
        __half2float(*reinterpret_cast<const __half*>(row + 2 * blk));
    const uint32_t code = *reinterpret_cast<const uint32_t*>(
        row + kMtqIdxScales + blk * 32 + blk_off);
    float kv4[4];
    mtp_s8x4_to_f4(code, kv4);
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) acc = fmaf(qh[d0 + k], kv4[k], acc);
    acc = warp_sum_f(acc * kscale);
    __shared__ float sh[kIdxHeads];
    if (lane == 0) sh[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.f;
#pragma unroll
        for (int h = 0; h < kIdxHeads; ++h) {
            if (sh[h] > 0.f) s += iw[h] * sh[h];
        }
        scores[j] = s;
    }
}

__global__ void __launch_bounds__(32) attn_split_kernel(
    const uint8_t* __restrict__ kv, const int32_t* __restrict__ sel, int nsel,
    const float* __restrict__ q, float* __restrict__ part, int S, int base) {
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    constexpr float scale = 1.0f / 16.0f;  // 1/sqrt(256)
    const int blk = lane >> 2;  // 8 lanes per 32-dim block (4 dims/lane-block)
    for (int jj = j0; jj < j1; ++jj) {
        const int key = sel ? sel[jj] : (base + jj);
        const uint8_t* row = kv + size_t(key) * kMtqKvRow;
        const float kscale = __half2float(*reinterpret_cast<const __half*>(row + 2 * blk));
        const uint2 kc = *reinterpret_cast<const uint2*>(row + kMtqKvScales + lane * 8);
        float k0[4], k1[4];
        mtp_s8x4_to_f4(kc.x, k0);
        mtp_s8x4_to_f4(kc.y, k1);
        float dot = qv[0] * k0[0] + qv[1] * k0[1] + qv[2] * k0[2] + qv[3] * k0[3] +
                    qv[4] * k1[0] + qv[5] * k1[1] + qv[6] * k1[2] + qv[7] * k1[3];
        dot = warp_sum_f(dot * kscale);
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float corr = expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * corr + w;
        m = new_m;
        const float vscale = __half2float(*reinterpret_cast<const __half*>(row + 16 + 2 * blk));
        const uint2 vc =
            *reinterpret_cast<const uint2*>(row + kMtqKvScales + 256 + lane * 8);
        float v0[4], v1[4];
        mtp_s8x4_to_f4(vc.x, v0);
        mtp_s8x4_to_f4(vc.y, v1);
        acc[0] = acc[0] * corr + w * (v0[0] * vscale);
        acc[1] = acc[1] * corr + w * (v0[1] * vscale);
        acc[2] = acc[2] * corr + w * (v0[2] * vscale);
        acc[3] = acc[3] * corr + w * (v0[3] * vscale);
        acc[4] = acc[4] * corr + w * (v1[0] * vscale);
        acc[5] = acc[5] * corr + w * (v1[1] * vscale);
        acc[6] = acc[6] * corr + w * (v1[2] * vscale);
        acc[7] = acc[7] * corr + w * (v1[3] * vscale);
    }
    float* pout = part + (size_t(h) * S + s) * kAttnPartStride;
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m;
        pout[kHeadDim + 1] = l;
    }
}

__global__ void __launch_bounds__(256) attn_combine_kernel(
    const float* __restrict__ part, int S, float* __restrict__ out) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    const float* base = part + size_t(h) * S * kAttnPartStride;
    float mmax = -1e30f;
    for (int s = 0; s < S; ++s) {
        const float m = base[s * kAttnPartStride + kHeadDim];
        if (m > mmax) mmax = m;
    }
    float ltot = 0.f, acc = 0.f;
    for (int s = 0; s < S; ++s) {
        const float w = expf(base[s * kAttnPartStride + kHeadDim] - mmax);
        ltot += w * base[s * kAttnPartStride + kHeadDim + 1];
        acc += w * base[s * kAttnPartStride + d];
    }
    out[h * kHeadDim + d] = acc / ltot;
}

__global__ void __launch_bounds__(32) scale_kernel(float* __restrict__ v, int n, float s) {
    const int i = threadIdx.x;
    if (i < n) v[i] *= s;
}

struct ConfOut {
    float prob;
    float margin;
    float top1;
    int32_t idx;
};

__device__ __forceinline__ void combine_top2(float& a1, int& ai, float& a2,
                                             float b1, int bi, float b2) {
    if (b1 > a1 || (b1 == a1 && bi < ai)) {
        const float loser = a1;
        a1 = b1;
        ai = bi;
        a2 = fmaxf(loser, b2);
    } else {
        a2 = fmaxf(a2, b1);
    }
}

// Top-1 probability over the full vocab + top1-top2 margin + argmax (tie lower
// id). Two-stage: 256 blocks scan contiguous ranges, then one block merges the
// per-block online-softmax (m,l), top-1 and top-2 values.
__global__ void __launch_bounds__(256) conf_part_kernel(
    const float* __restrict__ logits, int V, float* __restrict__ part_m,
    float* __restrict__ part_l, float* __restrict__ part_t1,
    float* __restrict__ part_t2, int32_t* __restrict__ part_i) {
    const int b = blockIdx.x;
    const int per = (V + kArgmaxBlocks - 1) / kArgmaxBlocks;
    const int lo = b * per;
    const int hi = min(V, lo + per);
    const int tid = threadIdx.x;
    float t1 = -CUDART_INF_F;
    float t2 = -CUDART_INF_F;
    int i1 = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += 256) {
        const float v = logits[i];
        if (v > t1 || (v == t1 && i < i1)) {
            t2 = fmaxf(t2, t1);
            t1 = v;
            i1 = i;
        } else if (v > t2) {
            t2 = v;
        }
    }
    float tsum = 0.f;
    for (int i = lo + tid; i < hi; i += 256) tsum += expf(logits[i] - t1);
    float m = t1, l = tsum, a1 = t1, a2 = t2;
    int ai = i1;
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float ol = __shfl_xor_sync(0xffffffffu, l, off);
        const float oa1 = __shfl_xor_sync(0xffffffffu, a1, off);
        const float oa2 = __shfl_xor_sync(0xffffffffu, a2, off);
        const int oi = __shfl_xor_sync(0xffffffffu, ai, off);
        const float nm = fmaxf(m, om);
        l = l * expf(m - nm) + ol * expf(om - nm);
        m = nm;
        combine_top2(a1, ai, a2, oa1, oi, oa2);
    }
    __shared__ float sm[8], sl[8], st1[8], st2[8];
    __shared__ int si[8];
    if (lane == 0) {
        sm[warp] = m; sl[warp] = l; st1[warp] = a1; st2[warp] = a2; si[warp] = ai;
    }
    __syncthreads();
    if (tid == 0) {
        float mm = sm[0], ll = sl[0], b1 = st1[0], b2 = st2[0];
        int bi = si[0];
        for (int w = 1; w < 8; ++w) {
            const float nm = fmaxf(mm, sm[w]);
            ll = ll * expf(mm - nm) + sl[w] * expf(sm[w] - nm);
            mm = nm;
            combine_top2(b1, bi, b2, st1[w], si[w], st2[w]);
        }
        part_m[b] = mm;
        part_l[b] = ll;
        part_t1[b] = b1;
        part_t2[b] = b2;
        part_i[b] = bi;
    }
}

__global__ void __launch_bounds__(256) conf_merge_kernel(
    const float* __restrict__ part_m, const float* __restrict__ part_l,
    const float* __restrict__ part_t1, const float* __restrict__ part_t2,
    const int32_t* __restrict__ part_i, int nblocks, ConfOut* __restrict__ out) {
    const int tid = threadIdx.x;
    float m = -CUDART_INF_F, l = 0.f, a1 = -CUDART_INF_F, a2 = -CUDART_INF_F;
    int ai = 0x7fffffff;
    if (tid < nblocks) {
        m = part_m[tid];
        l = part_l[tid];
        a1 = part_t1[tid];
        a2 = part_t2[tid];
        ai = part_i[tid];
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float ol = __shfl_xor_sync(0xffffffffu, l, off);
        const float oa1 = __shfl_xor_sync(0xffffffffu, a1, off);
        const float oa2 = __shfl_xor_sync(0xffffffffu, a2, off);
        const int oi = __shfl_xor_sync(0xffffffffu, ai, off);
        const float nm = fmaxf(m, om);
        l = l * expf(m - nm) + ol * expf(om - nm);
        m = nm;
        combine_top2(a1, ai, a2, oa1, oi, oa2);
    }
    __shared__ float sm[8], sl[8], st1[8], st2[8];
    __shared__ int si[8];
    if (lane == 0) {
        sm[warp] = m; sl[warp] = l; st1[warp] = a1; st2[warp] = a2; si[warp] = ai;
    }
    __syncthreads();
    if (tid == 0) {
        float mm = sm[0], ll = sl[0], b1 = st1[0], b2 = st2[0];
        int bi = si[0];
        for (int w = 1; w < 8; ++w) {
            const float nm = fmaxf(mm, sm[w]);
            ll = ll * expf(mm - nm) + sl[w] * expf(sm[w] - nm);
            mm = nm;
            combine_top2(b1, bi, b2, st1[w], si[w], st2[w]);
        }
        ConfOut o;
        o.prob = expf(b1 - mm) / ll;
        o.margin = b1 - b2;
        o.top1 = b1;
        o.idx = bi;
        out[0] = o;
    }
}

__global__ void __launch_bounds__(256) argmax_part_kernel(
    const float* __restrict__ logits, int V, float* __restrict__ part_val,
    int32_t* __restrict__ part_idx) {
    const int b = blockIdx.x;
    const int per = (V + kArgmaxBlocks - 1) / kArgmaxBlocks;
    const int lo = b * per;
    const int hi = min(V, lo + per);
    float best = -CUDART_INF_F;
    int bi = 0x7fffffff;
    for (int i = lo + int(threadIdx.x); i < hi; i += int(blockDim.x)) {
        const float v = logits[i];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = best; si[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = -CUDART_INF_F;
        int bidx = 0x7fffffff;
        const int nw = int(blockDim.x >> 5);
        for (int w = 0; w < nw; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bidx)) { bv = sv[w]; bidx = si[w]; }
        }
        part_val[b] = bv;
        part_idx[b] = bidx;
    }
}

__global__ void __launch_bounds__(256) argmax_merge_kernel(
    const float* __restrict__ part_val, const int32_t* __restrict__ part_idx,
    int nblocks, int32_t* __restrict__ out) {
    float best = -CUDART_INF_F;
    int bi = 0x7fffffff;
    for (int i = int(threadIdx.x); i < nblocks; i += int(blockDim.x)) {
        const float v = part_val[i];
        const int idx = part_idx[i];
        if (v > best || (v == best && idx < bi)) { best = v; bi = idx; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, off);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    if (lane == 0) { sv[warp] = best; si[warp] = bi; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bv = -CUDART_INF_F;
        int bidx = 0x7fffffff;
        const int nw = int(blockDim.x >> 5);
        for (int w = 0; w < nw; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bidx)) { bv = sv[w]; bidx = si[w]; }
        }
        out[0] = bidx;
    }
}

// ---------------------------------------------------------------------------
// Graph-safe (GD) draft kernels: dynamic pos/nctx/flip via a device-visible
// mapped-pinned param struct, no per-step H2D, GPU router top-10 and GPU
// deterministic indexer top-k.  Arithmetic is identical to the eager
// kernels above (bit-exact).
// ---------------------------------------------------------------------------
struct MtpStepParams {
    int pos;
    int nctx;    // local attended/indexed key count (pos + 1 - base)
    int use_sel;
    int nsel;
    int flip;
    int seq;
    int base;    // absolute position of local key 0 (MTP tail window start)
};

__device__ __forceinline__ int mtp_step_ld(const int* p) {
    // Reads from the device-resident step params (first graph node copies
    // the mapped-pinned host struct into device memory once per replay).
    return *p;
}

__global__ void copy_step_params_kernel(MtpStepParams* __restrict__ dst,
                                        const MtpStepParams* __restrict__ src) {
    if (threadIdx.x != 0) return;
    dst->pos = *reinterpret_cast<const volatile int*>(&src->pos);
    dst->nctx = *reinterpret_cast<const volatile int*>(&src->nctx);
    dst->use_sel = *reinterpret_cast<const volatile int*>(&src->use_sel);
    dst->nsel = *reinterpret_cast<const volatile int*>(&src->nsel);
    dst->flip = *reinterpret_cast<const volatile int*>(&src->flip);
    dst->seq = *reinterpret_cast<const volatile int*>(&src->seq);
    dst->base = *reinterpret_cast<const volatile int*>(&src->base);
}

// Bit-exact port of glibc 2.39 expf (sysdeps/ieee754/flt-32/e_expf.c with
// e_exp2f_data.c tables) using strict double rounding so device results match
// host `std::exp(float)` bit-for-bit (CUDA expf differs by up to 2 ulp).
__device__ __constant__ uint64_t kGlibcExpTab[32] = {
    0x3ff0000000000000ull, 0x3fefd9b0d3158574ull, 0x3fefb5586cf9890full,
    0x3fef9301d0125b51ull, 0x3fef72b83c7d517bull, 0x3fef54873168b9aaull,
    0x3fef387a6e756238ull, 0x3fef1e9df51fdee1ull, 0x3fef06fe0a31b715ull,
    0x3feef1a7373aa9cbull, 0x3feedea64c123422ull, 0x3feece086061892dull,
    0x3feebfdad5362a27ull, 0x3feeb42b569d4f82ull, 0x3feeab07dd485429ull,
    0x3feea47eb03a5585ull, 0x3feea09e667f3bcdull, 0x3fee9f75e8ec5f74ull,
    0x3feea11473eb0187ull, 0x3feea589994cce13ull, 0x3feeace5422aa0dbull,
    0x3feeb737b0cdc5e5ull, 0x3feec49182a3f090ull, 0x3feed503b23e255dull,
    0x3feee89f995ad3adull, 0x3feeff76f2fb5e47ull, 0x3fef199bdd85529cull,
    0x3fef3720dcef9069ull, 0x3fef5818dcfba487ull, 0x3fef7c97337b9b5full,
    0x3fefa4afa2a490daull, 0x3fefd0765b6e4540ull,
};

__device__ __forceinline__ float mtp_expf_glibc(float x) {
    const double InvLn2N = 0x1.71547652b82fep+5;
    const double SHIFT = 0x1.8p+52;
    const double C0 = 0x1.c6af84b912394p-20;
    const double C1 = 0x1.ebfce50fac4f3p-13;
    const double C2 = 0x1.62e42ff0c52d6p-6;
    const uint32_t ix = __float_as_uint(x);
    const uint32_t abstop = (ix >> 20) & 0x7ffu;
    if (abstop >= (__float_as_uint(88.0f) >> 20)) {
        if (ix == __float_as_uint(-CUDART_INF_F)) return 0.0f;
        if (abstop >= (__float_as_uint(CUDART_INF_F) >> 20)) return x + x;
        if (x > 0x1.62e42ep6f) return CUDART_INF_F;
        if (x < -0x1.9fe368p6f) return 0.0f;
    }
    const double xd = (double)x;
    const double z = __dmul_rn(InvLn2N, xd);
    double kd = __dadd_rn(z, SHIFT);
    const uint64_t ki = __double_as_longlong(kd);
    kd = __dsub_rn(kd, SHIFT);
    const double r = __dsub_rn(z, kd);
    const uint64_t t = kGlibcExpTab[ki & 31u] + (ki << 47);
    const double s = __longlong_as_double(t);
    const double zc = __dadd_rn(__dmul_rn(C0, r), C1);
    const double r2 = __dmul_rn(r, r);
    double y = __dadd_rn(__dmul_rn(C2, r), 1.0);
    y = __dadd_rn(__dmul_rn(zc, r2), y);
    y = __dmul_rn(y, s);
    return (float)y;
}

// Device sigmoid matching host `1.0f / (1.0f + std::exp(-x))` bit-exactly.
__device__ __forceinline__ float mtp_sigmoid_dev(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, mtp_expf_glibc(-x)));
}

// Q8_0 embedding row from a mapped-pinned host buffer (0 H2D per step).
__global__ void __launch_bounds__(256) emb_q8_mapped_kernel(
    const uint8_t* __restrict__ q8row, float* __restrict__ dst) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= kH) return;
    const int b = i >> 5;
    const int j = i & 31;
    const uint8_t* blk = q8row + size_t(b) * 34;
    const float d = __half2float(__ushort_as_half(
        *reinterpret_cast<const uint16_t*>(blk)));
    const int8_t q = reinterpret_cast<const int8_t*>(blk + 2)[j];
    dst[i] = d * float(q);
}

// rmsnorm_pair_kernel with dynamic prev_hidden buffer selection (hbuf[flip]).
__global__ void __launch_bounds__(256) rmsnorm_pair_flip_kernel(
    const float* __restrict__ x0, const float* __restrict__ w0,
    const float* __restrict__ w1, int N, float eps, float* __restrict__ y0,
    float* __restrict__ y1, const float* __restrict__ hbuf0,
    const float* __restrict__ hbuf1, const MtpStepParams* __restrict__ sp) {
    const int sel = blockIdx.x;
    const int flip = mtp_step_ld(&sp->flip);
    const float* x = sel ? (flip ? hbuf1 : hbuf0) : x0;
    const float* w = sel ? w1 : w0;
    float* y = sel ? y1 : y0;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

// append_kv1_kernel with dynamic pos.
__global__ void __launch_bounds__(256) append_kv1_pos_kernel(
    uint8_t* __restrict__ kv, uint8_t* __restrict__ idx_cache,
    const MtpStepParams* __restrict__ sp, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ idxk) {
    mtp_append_quant_rows(kv, idx_cache, mtp_step_ld(&sp->pos), k, v, idxk);
}

// Guarded indexer-q path kernels: no-op when nctx <= kIdxTopK.
__global__ void __launch_bounds__(256) layernorm_guard_kernel(
    const float* __restrict__ x, const float* __restrict__ w,
    const float* __restrict__ b, int N, float eps, float* __restrict__ y,
    const MtpStepParams* __restrict__ sp) {
    if (!mtp_step_ld(&sp->use_sel)) return;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double sum = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        sum += double(v);
    }
    const double total = block_sum_d(sum, shd);
    const double mean = total / double(N);
    __syncthreads();
    double var = 0.0;
    for (int i = tid; i < N; i += 256) {
        const double d = double(sx[i]) - mean;
        var += d * d;
    }
    const double vtot = block_sum_d(var, shd);
    const float inv = 1.0f / sqrtf(float(vtot / double(N)) + eps);
    const float meanf = float(mean);
    for (int i = tid; i < N; i += 256) y[i] = (sx[i] - meanf) * inv * w[i] + b[i];
}

__global__ void __launch_bounds__(256) q8_gemv_guard_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ x, float* __restrict__ y,
    const MtpStepParams* __restrict__ sp) {
    if (!mtp_step_ld(&sp->use_sel)) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    float a = q8_repacked_dot_lane(wq, ws, nb, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) y[row] = a;
}

__global__ void __launch_bounds__(256) f32_gemv_guard_kernel(
    const float* __restrict__ W, int64_t K, int64_t N, const float* __restrict__ x,
    float* __restrict__ y, const MtpStepParams* __restrict__ sp) {
    if (!mtp_step_ld(&sp->use_sel)) return;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const float* wr = W + uint64_t(row) * uint64_t(K);
    float acc = 0.f;
    for (int64_t i = int64_t(lane) * 4; i < K; i += 128) {
        const float4 w = *reinterpret_cast<const float4*>(wr + i);
        const float4 xv = *reinterpret_cast<const float4*>(x + i);
        acc = fmaf(w.x, xv.x, acc);
        acc = fmaf(w.y, xv.y, acc);
        acc = fmaf(w.z, xv.z, acc);
        acc = fmaf(w.w, xv.w, acc);
    }
    float a = acc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) y[row] = a;  // alpha = 1.f
}

__global__ void __launch_bounds__(32) scale_guard_kernel(
    float* __restrict__ v, int n, float s, const MtpStepParams* __restrict__ sp) {
    if (!mtp_step_ld(&sp->use_sel)) return;
    const int i = threadIdx.x;
    if (i < n) v[i] *= s;
}

// Fixed-grid strided idx_score (bit-identical math to idx_score_kernel).
constexpr int kIdxScoreBlocks = 384;
__global__ void __launch_bounds__(128) idx_score_dyn_kernel(
    const uint8_t* __restrict__ idx_cache, const float* __restrict__ qi,
    const float* __restrict__ iw, float* __restrict__ scores,
    const MtpStepParams* __restrict__ sp) {
    if (!mtp_step_ld(&sp->use_sel)) return;
    const int nctx = mtp_step_ld(&sp->nctx);
    const int base = mtp_step_ld(&sp->base);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;  // head 0..3
    const int lane = tid & 31;
    const float* qh = qi + warp * kIdxDim;
    const int d0 = lane * 4;
    const int blk = lane >> 3;
    const int blk_off = (lane & 7) * 4;
    __shared__ float sh[kIdxHeads];
    for (int j = blockIdx.x; j < nctx; j += gridDim.x) {
        const uint8_t* row = idx_cache + size_t(base + j) * kMtqIdxRow;
        const float kscale =
            __half2float(*reinterpret_cast<const __half*>(row + 2 * blk));
        const uint32_t code = *reinterpret_cast<const uint32_t*>(
            row + kMtqIdxScales + blk * 32 + blk_off);
        float kv4[4];
        mtp_s8x4_to_f4(code, kv4);
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) acc = fmaf(qh[d0 + k], kv4[k], acc);
        acc = warp_sum_f(acc * kscale);
        if (lane == 0) sh[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            float s = 0.f;
#pragma unroll
            for (int h = 0; h < kIdxHeads; ++h) {
                if (sh[h] > 0.f) s += iw[h] * sh[h];
            }
            scores[j] = s;
        }
        __syncthreads();
    }
}

// Deterministic exact top-k over scores[0..nctx) matching the host
// partial_sort(score desc, index asc) + ascending index sort (same key
// packing as fast::attn radix top-k).  Guarded: no-op when !use_sel.
__device__ __forceinline__ uint64_t mtp_idx_key(float f, int idx) {
    uint32_t b = __float_as_uint(f);
    if ((b & 0x7fffffffu) == 0) b = 0u;
    const uint32_t k = b ^ ((b & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    return (uint64_t(k) << 32) | uint64_t(0xffffffffu - uint32_t(idx));
}

__global__ void __launch_bounds__(256) topk_single_dyn_kernel(
    const float* __restrict__ scores, int k, int32_t* __restrict__ out_idx,
    const MtpStepParams* __restrict__ sp) {
    if (!mtp_step_ld(&sp->use_sel)) return;
    const int n = mtp_step_ld(&sp->nctx);
    const int base = mtp_step_ld(&sp->base);
    extern __shared__ int32_t smem_s[];
    uint32_t* hist = reinterpret_cast<uint32_t*>(smem_s);
    int32_t* sh_idx = smem_s + 256;
    __shared__ uint32_t sel_count;
    __shared__ uint64_t sh_prefix, sh_remaining;
    const int tid = threadIdx.x;
    if (tid == 0) { sh_prefix = 0; sh_remaining = uint64_t(k); }
    __syncthreads();
    for (int shift = 56; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0;
        __syncthreads();
        const uint64_t prefix = sh_prefix;
        for (int j = tid; j < n; j += blockDim.x) {
            const uint64_t key = mtp_idx_key(scores[j], j);
            const bool match = (shift == 56) || ((key >> (shift + 8)) == (prefix >> (shift + 8)));
            if (match) atomicAdd(&hist[uint32_t((key >> shift) & 0xFFu)], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint64_t cum = 0;
            const uint64_t remaining = sh_remaining;
            for (int b = 255; b >= 0; --b) {
                const uint64_t c = hist[b];
                if (cum + c >= remaining) {
                    sh_prefix = prefix | (uint64_t(b) << shift);
                    sh_remaining = remaining - cum;
                    break;
                }
                cum += c;
            }
        }
        __syncthreads();
    }
    const uint64_t cut_key = sh_prefix;
    if (tid == 0) sel_count = 0;
    __syncthreads();
    for (int j = tid; j < n; j += blockDim.x) {
        const uint64_t key = mtp_idx_key(scores[j], j);
        if (key >= cut_key) {
            const uint32_t pos = atomicAdd(&sel_count, 1u);
            out_idx[pos] = base + j;
        }
    }
    __syncthreads();
    for (int i = tid; i < k; i += blockDim.x) sh_idx[i] = out_idx[i];
    __syncthreads();
    for (int size = 2; size <= k; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            for (int i = tid; i < k; i += blockDim.x) {
                const int ixj = i ^ stride;
                if (ixj > i) {
                    const bool asc = ((i & size) == 0);
                    const int a = sh_idx[i], b = sh_idx[ixj];
                    if ((a > b) == asc) { sh_idx[i] = b; sh_idx[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < k; i += blockDim.x) out_idx[i] = sh_idx[i];
}

// attn_split_kernel with dynamic nsel and sel-mode flag.
__global__ void __launch_bounds__(32) attn_split_dyn_kernel(
    const uint8_t* __restrict__ kv, const int32_t* __restrict__ sel,
    const float* __restrict__ q, float* __restrict__ part, int S,
    const MtpStepParams* __restrict__ sp) {
    const int nsel = mtp_step_ld(&sp->nsel);
    const int use_sel = mtp_step_ld(&sp->use_sel);
    const int base = mtp_step_ld(&sp->base);
    const int h = blockIdx.x / S;
    const int s = blockIdx.x % S;
    const int lane = threadIdx.x;
    const int chunk = (nsel + S - 1) / S;
    const int j0 = s * chunk;
    const int j1 = min(nsel, j0 + chunk);
    const int d0 = lane * 8;
    float qv[8];
    const float* qh = q + h * kHeadDim;
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = qh[d0 + i];
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.f;
    float m = -1e30f;
    float l = 0.f;
    constexpr float scale = 1.0f / 16.0f;
    const int blk = lane >> 2;
    for (int jj = j0; jj < j1; ++jj) {
        const int key = use_sel ? sel[jj] : (base + jj);
        const uint8_t* row = kv + size_t(key) * kMtqKvRow;
        const float kscale = __half2float(*reinterpret_cast<const __half*>(row + 2 * blk));
        const uint2 kc = *reinterpret_cast<const uint2*>(row + kMtqKvScales + lane * 8);
        float k0[4], k1[4];
        mtp_s8x4_to_f4(kc.x, k0);
        mtp_s8x4_to_f4(kc.y, k1);
        float dot = qv[0] * k0[0] + qv[1] * k0[1] + qv[2] * k0[2] + qv[3] * k0[3] +
                    qv[4] * k1[0] + qv[5] * k1[1] + qv[6] * k1[2] + qv[7] * k1[3];
        dot = warp_sum_f(dot * kscale);
        const float score = dot * scale;
        const float new_m = fmaxf(m, score);
        const float corr = expf(m - new_m);
        const float w = expf(score - new_m);
        l = l * corr + w;
        m = new_m;
        const float vscale = __half2float(*reinterpret_cast<const __half*>(row + 16 + 2 * blk));
        const uint2 vc =
            *reinterpret_cast<const uint2*>(row + kMtqKvScales + 256 + lane * 8);
        float v0[4], v1[4];
        mtp_s8x4_to_f4(vc.x, v0);
        mtp_s8x4_to_f4(vc.y, v1);
        acc[0] = acc[0] * corr + w * (v0[0] * vscale);
        acc[1] = acc[1] * corr + w * (v0[1] * vscale);
        acc[2] = acc[2] * corr + w * (v0[2] * vscale);
        acc[3] = acc[3] * corr + w * (v0[3] * vscale);
        acc[4] = acc[4] * corr + w * (v1[0] * vscale);
        acc[5] = acc[5] * corr + w * (v1[1] * vscale);
        acc[6] = acc[6] * corr + w * (v1[2] * vscale);
        acc[7] = acc[7] * corr + w * (v1[3] * vscale);
    }
    float* pout = part + (size_t(h) * S + s) * kAttnPartStride;
#pragma unroll
    for (int i = 0; i < 8; ++i) pout[d0 + i] = acc[i];
    if (lane == 0) {
        pout[kHeadDim] = m;
        pout[kHeadDim + 1] = l;
    }
}

// Exact GPU router top-10 (0 D2H): sigmoid + bias selection with tie-break
// lower id, normalized weights in top-k order.
__global__ void __launch_bounds__(512) mtp_router_top10_kernel(
    const float* __restrict__ glog, const float* __restrict__ bias,
    int32_t* __restrict__ ids, float* __restrict__ wts, float routed_scale) {
    __shared__ float ssig[512];
    __shared__ float sval[512];
    __shared__ float sv[16];
    __shared__ int si[16];
    __shared__ int chosen[10];
    const int t = threadIdx.x;
    const float sig = mtp_sigmoid_dev(glog[t]);
    ssig[t] = sig;
    sval[t] = sig + bias[t];
    const int lane = t & 31;
    const int warp = t >> 5;
    for (int k = 0; k < 10; ++k) {
        float bv = sval[t];
        int bi = t;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            sv[warp] = bv;
            si[warp] = bi;
        }
        __syncthreads();
        if (t == 0) {
            float best = sv[0];
            int bidx = si[0];
            for (int w = 1; w < 16; ++w) {
                if (sv[w] > best || (sv[w] == best && si[w] < bidx)) {
                    best = sv[w];
                    bidx = si[w];
                }
            }
            chosen[k] = bidx;
            sval[bidx] = -CUDART_INF_F;
        }
        __syncthreads();
    }
    if (t == 0) {
        float wsum = 0.f;
        float ws[10];
        for (int k = 0; k < 10; ++k) {
            ws[k] = ssig[chosen[k]];
            wsum += ws[k];
        }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        for (int k = 0; k < 10; ++k) {
            ids[k] = chosen[k];
            wts[k] = ws[k] / wsum * routed_scale;
        }
    }
}

// Draft expert up/down reading top-10 ids/weights from device buffers.
__global__ void __launch_bounds__(256) moe_expert_up_ids_kernel(
    const uint8_t* __restrict__ up_base, uint64_t expert_bytes,
    const int32_t* __restrict__ ids, int64_t K, int64_t N, uint64_t row_bytes,
    const float* __restrict__ x, float* __restrict__ y_batch) {
    const int k = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr =
        up_base + uint64_t(ids[k]) * expert_bytes + uint64_t(row) * row_bytes;
    float a = mxfp4_row_dot_lane(wr, K / 32, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) y_batch[size_t(k) * size_t(N) + size_t(row)] = clamp_relu2_f(a);
}

__global__ void __launch_bounds__(256) moe_expert_down_ids_kernel(
    const uint8_t* __restrict__ down_base, uint64_t expert_bytes,
    const int32_t* __restrict__ ids, const float* __restrict__ wts, int64_t K,
    int64_t N, uint64_t row_bytes, const float* __restrict__ eup_batch,
    float* __restrict__ edown_batch) {
    const int k = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const uint8_t* wr =
        down_base + uint64_t(ids[k]) * expert_bytes + uint64_t(row) * row_bytes;
    const float* x = eup_batch + size_t(k) * size_t(K);
    float a = mxfp4_row_dot_lane(wr, K / 32, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0)
        edown_batch[size_t(k) * size_t(N) + size_t(row)] = wts[k] * a;
}

// Final shared_head_norm writing into hout = flip ? hbuf0 : hbuf1.
__global__ void __launch_bounds__(256) rmsnorm_flip_kernel(
    const float* __restrict__ x, const float* __restrict__ w, int N, float eps,
    float* __restrict__ hbuf0, float* __restrict__ hbuf1,
    const MtpStepParams* __restrict__ sp) {
    const int flip = mtp_step_ld(&sp->flip);
    float* y = flip ? hbuf0 : hbuf1;
    __shared__ float sx[kH];
    __shared__ double shd[8];
    const int tid = threadIdx.x;
    double ss = 0.0;
    for (int i = tid; i < N; i += 256) {
        const float v = x[i];
        sx[i] = v;
        ss += double(v) * double(v);
    }
    const double total = block_sum_d(ss, shd);
    const float inv = 1.0f / sqrtf(float(total / double(N)) + eps);
    for (int i = tid; i < N; i += 256) y[i] = sx[i] * inv * w[i];
}

// Draft head kernels with dynamic input buffer selection (hbuf[1-flip]).
__global__ void __launch_bounds__(256) q4_0_head_gemv_dyn_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ hbuf0,
    const float* __restrict__ hbuf1, const MtpStepParams* __restrict__ sp,
    float* __restrict__ y) {
    const int flip = mtp_step_ld(&sp->flip);
    const float* x = flip ? hbuf0 : hbuf1;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K / 2);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    const int g = lane >> 2;
    const int sub = lane & 3;
    float acc = 0.f;
    for (int64_t b = g; b < nb; b += 8) {
        uint32_t q4;
        memcpy(&q4, wq + b * 16 + 4 * sub, 4);
        const float d = __half2float(__ushort_as_half(ws[b]));
        const float4 xlo = *reinterpret_cast<const float4*>(x + b * 32 + 4 * sub);
        const float4 xhi = *reinterpret_cast<const float4*>(x + b * 32 + 16 + 4 * sub);
        const float v0l = float(int(q4 & 0xFu) - 8);
        const float v0h = float(int((q4 >> 4) & 0xFu) - 8);
        const float v1l = float(int((q4 >> 8) & 0xFu) - 8);
        const float v1h = float(int((q4 >> 12) & 0xFu) - 8);
        const float v2l = float(int((q4 >> 16) & 0xFu) - 8);
        const float v2h = float(int((q4 >> 20) & 0xFu) - 8);
        const float v3l = float(int((q4 >> 24) & 0xFu) - 8);
        const float v3h = float(int((q4 >> 28) & 0xFu) - 8);
        float dot = v0l * xlo.x;
        dot = fmaf(v1l, xlo.y, dot);
        dot = fmaf(v2l, xlo.z, dot);
        dot = fmaf(v3l, xlo.w, dot);
        dot = fmaf(v0h, xhi.x, dot);
        dot = fmaf(v1h, xhi.y, dot);
        dot = fmaf(v2h, xhi.z, dot);
        dot = fmaf(v3h, xhi.w, dot);
        acc = fmaf(d, dot, acc);
    }
    float a = acc;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) y[row] = a;
}

__global__ void __launch_bounds__(256) q8_0_head_gemv_dyn_kernel(
    const uint8_t* __restrict__ qs, const uint16_t* __restrict__ scales,
    int64_t K, int64_t N, const float* __restrict__ hbuf0,
    const float* __restrict__ hbuf1, const MtpStepParams* __restrict__ sp,
    float* __restrict__ y) {
    const int flip = mtp_step_ld(&sp->flip);
    const float* x = flip ? hbuf0 : hbuf1;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int64_t row = int64_t(blockIdx.x) * 8 + warp;
    if (row >= N) return;
    const int64_t nb = K / 32;
    const uint8_t* wq = qs + uint64_t(row) * uint64_t(K);
    const uint16_t* ws = scales + uint64_t(row) * uint64_t(nb);
    float a = q8_repacked_dot_lane(wq, ws, nb, x, lane);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
    if (lane == 0) y[row] = a;
}

// Publish results to mapped-pinned host memory and ring the doorbell.
__global__ void __launch_bounds__(32) mtp_publish_conf_kernel(
    const ConfOut* __restrict__ src, ConfOut* __restrict__ pin_out,
    int* __restrict__ pin_flag, const MtpStepParams* __restrict__ sp) {
    if (threadIdx.x == 0) {
        *pin_out = *src;
        __threadfence_system();
        *reinterpret_cast<volatile int*>(pin_flag) = mtp_step_ld(&sp->seq);
    }
}

__global__ void __launch_bounds__(32) mtp_publish_argmax_kernel(
    const int32_t* __restrict__ src, int32_t* __restrict__ pin_out,
    int* __restrict__ pin_flag, const MtpStepParams* __restrict__ sp) {
    if (threadIdx.x == 0) {
        *pin_out = *src;
        __threadfence_system();
        *reinterpret_cast<volatile int*>(pin_flag) = mtp_step_ld(&sp->seq);
    }
}

// ---------------------------------------------------------------------------
// Host helpers
// ---------------------------------------------------------------------------
void decode_q8_0_host(const uint8_t* src, int64_t n, float* dst) {
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; ++b, src += 34, dst += 32) {
        const float d = fp16_to_f32(ld_u16(src));
        const int8_t* q = reinterpret_cast<const int8_t*>(src + 2);
#if defined(__AVX2__)
        const __m256 dv = _mm256_set1_ps(d);
        for (int i = 0; i < 32; i += 8) {
            const __m128i b8 =
                _mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i));
            const __m256i q32 = _mm256_cvtepi8_epi32(b8);
            const __m256 qf = _mm256_cvtepi32_ps(q32);
            _mm256_storeu_ps(dst + i, _mm256_mul_ps(dv, qf));
        }
#else
        for (int i = 0; i < 32; ++i) dst[i] = d * float(q[i]);
#endif
    }
}

}  // namespace

// ---------------------------------------------------------------------------
// Drafter implementation
// ---------------------------------------------------------------------------
struct DevTensor {
    uint8_t* d = nullptr;        // raw upload (F32 / MXFP4)
    uint8_t* qs = nullptr;       // repacked Q8_0 qs (uint8[N*K])
    uint16_t* scales = nullptr;  // repacked Q8_0 scales (half[N*K/32])
    const uint8_t* host = nullptr;
    uint32_t type = 0;
    int64_t K = 0, N = 1, E = 1;
    uint64_t row_bytes = 0;
    uint64_t expert_bytes = 0;
    uint64_t nbytes = 0;
};

struct M5MtpDrafter::Impl {
    M5MtpOptions opts;
    M5MtpInfo info;
    MtpFile file;
    bool inited = false;

    std::vector<void*> device_allocs;

    // Device tensors
    DevTensor eh_proj, attn_q, attn_k, attn_v, attn_out;
    DevTensor idx_q_b, idx_k, idx_proj;
    DevTensor up_shexp, down_shexp, latent_down, latent_up, gate_inp;
    DevTensor up_exps, down_exps;
    uint8_t* d_output_qs = nullptr;       // selected head qs (Q8: N*K, Q4: N*K/2)
    uint16_t* d_output_scales = nullptr;  // selected head scales (N*nb)
    int head_kind = 0;                    // 0 = Q8_0, 1 = Q4_0
    float *d_enorm = nullptr, *d_hnorm = nullptr, *d_attn_norm = nullptr,
          *d_ffn_norm = nullptr, *d_pre_exp_norm = nullptr, *d_routed_norm = nullptr,
          *d_shared_head_norm = nullptr;
    float *d_idx_kn_w = nullptr, *d_idx_kn_b = nullptr, *d_idx_qn_w = nullptr,
          *d_idx_qn_b = nullptr, *d_bias = nullptr;
    const float* bias_host = nullptr;
    const uint8_t* emb_host = nullptr;
    uint64_t emb_row_bytes = 0;

    // Persistent state
    int max_ctx = 0;
    int valid_end = 0;  // exclusive: highest position written contiguously
    int window_start = 0;  // absolute position of attended-key window start
    std::vector<float> pending_h;
    std::vector<float> verify_h;
    int verify_rows = 0;
    int verify_pos_start = 0;
    int draft_pos = 0;
    int last_steps = 0;

    // KV/index caches (Q8_0 storage: 544 B and 136 B per token).
    uint8_t* d_kv = nullptr;
    uint8_t* d_idx_cache = nullptr;

    // Single-token scratch
    float *d_hin = nullptr, *d_hout = nullptr;
    float *d_emb = nullptr, *d_e = nullptr, *d_hn = nullptr, *d_cat = nullptr;
    float *d_x = nullptr, *d_r = nullptr, *d_q = nullptr, *d_k = nullptr, *d_v = nullptr;
    float *d_kraw = nullptr, *d_idxk = nullptr, *d_qn = nullptr, *d_qi = nullptr,
          *d_iw = nullptr;
    float *d_attn_out = nullptr, *d_attn_part = nullptr, *d_proj = nullptr;
    float *d_resid = nullptr, *d_cur_ffn = nullptr, *d_routed_in = nullptr;
    float *d_shared_hid = nullptr, *d_shared = nullptr, *d_glog = nullptr;
    float *d_latent_in = nullptr, *d_latent_acc = nullptr, *d_eup = nullptr,
          *d_eup_batch = nullptr, *d_edown_batch = nullptr,
          *d_routed = nullptr, *d_resid2 = nullptr;
    float *d_logits = nullptr;
    float *d_scores = nullptr;
    float *d_part_val = nullptr;
    int32_t *d_sel = nullptr, *d_part_idx = nullptr, *d_argmax = nullptr;
    float *d_cf_pm = nullptr, *d_cf_pl = nullptr, *d_cf_pt1 = nullptr,
          *d_cf_pt2 = nullptr;
    int32_t* d_cf_pi = nullptr;
    ConfOut* d_conf = nullptr;

    // Batched observe scratch (kBatch tokens)
    float *b_emb = nullptr, *b_hprev = nullptr, *b_e = nullptr, *b_hn = nullptr,
          *b_cat = nullptr, *b_x = nullptr, *b_r = nullptr, *b_k = nullptr,
          *b_v = nullptr, *b_kraw = nullptr, *b_idxk = nullptr;

    // Host scratch
    std::vector<float> host_emb_row;
    float* pin_emb_b = nullptr;
    float* pin_hprev_b = nullptr;
    std::vector<float> host_scores;
    std::vector<std::pair<float, int>> host_idx_keys, host_router_keys;
    std::vector<int32_t> host_sel;
    std::vector<int> host_ids;
    std::vector<float> host_wts;
    float* pin_glog = nullptr;
    float* pin_emb = nullptr;
    cudaEvent_t ev_router = nullptr;

    // ---- GD CUDA graph state (zero-handshake draft step) ----
    bool graph_enabled = false;
    bool graph_built_conf = false;
    bool graph_built_argmax = false;
    cudaGraphExec_t gd_exec_conf = nullptr;
    cudaGraphExec_t gd_exec_argmax = nullptr;
    cudaStream_t gd_capture_stream = nullptr;
    uint8_t* pin_emb_q8_h = nullptr;  // mapped pinned Q8_0 embedding row (host)
    uint8_t* d_emb_q8 = nullptr;      // device-visible mapped pointer
    MtpStepParams* h_step = nullptr;  // mapped pinned step params (host)
    MtpStepParams* d_step = nullptr;  // device-visible mapped pointer
    MtpStepParams* d_step_dev = nullptr;  // device-resident copy
    float* d_hbuf0 = nullptr;
    float* d_hbuf1 = nullptr;
    float* pin_pending_h = nullptr;   // pinned staging for pending_h
    int32_t* d_rt_ids = nullptr;
    float* d_rt_wts = nullptr;
    ConfOut* pin_conf = nullptr;
    ConfOut* d_pin_conf = nullptr;
    int32_t* pin_am = nullptr;
    int32_t* d_pin_am = nullptr;
    int* pin_flag = nullptr;
    int* d_pin_flag = nullptr;
    int gd_seq = 0;

    // State for explicit forward_one
    std::vector<float> host_tmp;
    std::vector<float> host_logits_tmp;
    int debug_step_count = 0;

    // Optional stage profiler (M5_MTP_PROFILE=1)
    bool prof_enabled = false;
    std::vector<cudaEvent_t> prof_ev;
    std::vector<const char*> prof_tags;
    int prof_n = 0;
    void prof_mark(const char* tag) {
        if (!prof_enabled || prof_n >= int(prof_ev.size())) return;
        MTP_CUDA_CHECK(cudaEventRecord(prof_ev[size_t(prof_n)], 0));
        prof_tags[size_t(prof_n)] = tag;
        ++prof_n;
    }
    void prof_print(const char* label) {
        if (!prof_enabled || prof_n < 2) { prof_n = 0; return; }
        cudaDeviceSynchronize();
        double total = 0.0;
        for (int i = 1; i < prof_n; ++i) {
            float ms = 0.f;
            cudaEventElapsedTime(&ms, prof_ev[size_t(i - 1)], prof_ev[size_t(i)]);
            total += ms;
            std::printf("MTP_PROFILE %s %-12s %7.3f ms\n", label, prof_tags[size_t(i)], ms);
        }
        std::printf("MTP_PROFILE %s %-12s %7.3f ms\n", label, "TOTAL", total);
        prof_n = 0;
    }

    void alloc_dev(void** p, size_t bytes) {
        if (bytes == 0) bytes = 4;
        MTP_CUDA_CHECK(cudaMalloc(p, bytes));
        device_allocs.push_back(*p);
    }
    template <typename T>
    T* alloc_arr(size_t n) {
        void* p = nullptr;
        alloc_dev(&p, n * sizeof(T));
        return reinterpret_cast<T*>(p);
    }
    template <typename T>
    T* alloc_mapped(size_t n, T** dptr) {
        void* hp = nullptr;
        const size_t bytes = (n * sizeof(T)) < 4 ? 4 : n * sizeof(T);
        MTP_CUDA_CHECK(cudaHostAlloc(&hp, bytes, cudaHostAllocMapped));
        void* dp = nullptr;
        MTP_CUDA_CHECK(cudaHostGetDevicePointer(&dp, hp, 0));
        *dptr = reinterpret_cast<T*>(dp);
        return reinterpret_cast<T*>(hp);
    }
    int ld_pin_flag() const {
        return *reinterpret_cast<const volatile int*>(pin_flag);
    }

    // Capture the full single-token draft step into one CUDA graph.
    void gd_capture_body(cudaStream_t s, bool need_conf) {
        const float eps = info.rms_eps;
        const float neps = info.norm_eps;
        copy_step_params_kernel<<<1, 32, 0, s>>>(d_step_dev, d_step);
        emb_q8_mapped_kernel<<<(kH + 255) / 256, 256, 0, s>>>(d_emb_q8, d_emb);
        rmsnorm_pair_flip_kernel<<<2, 256, 0, s>>>(d_emb, d_enorm, d_hnorm, kH, eps,
                                                   d_e, d_hn, d_hbuf0, d_hbuf1, d_step_dev);
        q8_0_repacked_split_gemv_kernel<<<int((eh_proj.N + 7) / 8), 256, 0, s>>>(
            eh_proj.qs, eh_proj.scales, eh_proj.K, eh_proj.N, kH, d_e, d_hn, d_x);
        rmsnorm_kernel<<<1, 256, 0, s>>>(d_x, d_attn_norm, kH, eps, d_r);
        {
            Q8Group4 g{};
            g.qs[0] = attn_q.qs; g.scales[0] = attn_q.scales; g.K[0] = attn_q.K;
            g.N[0] = attn_q.N; g.off[0] = 0; g.y[0] = d_q;
            g.qs[1] = attn_k.qs; g.scales[1] = attn_k.scales; g.K[1] = attn_k.K;
            g.N[1] = attn_k.N; g.off[1] = g.off[0] + g.N[0]; g.y[1] = d_k;
            g.qs[2] = attn_v.qs; g.scales[2] = attn_v.scales; g.K[2] = attn_v.K;
            g.N[2] = attn_v.N; g.off[2] = g.off[1] + g.N[1]; g.y[2] = d_v;
            g.qs[3] = idx_k.qs; g.scales[3] = idx_k.scales; g.K[3] = idx_k.K;
            g.N[3] = idx_k.N; g.off[3] = g.off[2] + g.N[2]; g.y[3] = d_kraw;
            const int64_t total = g.off[3] + g.N[3];
            q8_0_repacked_group4_kernel<<<int((total + 7) / 8), 256, 0, s>>>(g, total, d_r);
        }
        layernorm_kernel<<<1, 256, 0, s>>>(d_kraw, d_idx_kn_w, d_idx_kn_b, kIdxDim, neps,
                                           d_idxk);
        append_kv1_pos_kernel<<<1, 256, 0, s>>>(d_kv, d_idx_cache, d_step_dev, d_k, d_v,
                                                d_idxk);
        layernorm_guard_kernel<<<1, 256, 0, s>>>(d_r, d_idx_qn_w, d_idx_qn_b, kH, neps,
                                                 d_qn, d_step_dev);
        q8_gemv_guard_kernel<<<int((idx_q_b.N + 7) / 8), 256, 0, s>>>(
            idx_q_b.qs, idx_q_b.scales, idx_q_b.K, idx_q_b.N, d_qn, d_qi, d_step_dev);
        f32_gemv_guard_kernel<<<int((idx_proj.N + 7) / 8), 256, 0, s>>>(
            reinterpret_cast<const float*>(idx_proj.d), idx_proj.K, idx_proj.N, d_r,
            d_iw, d_step_dev);
        const float wscale = 1.0f / std::sqrt(float(kIdxDim * kIdxHeads));
        scale_guard_kernel<<<1, 32, 0, s>>>(d_iw, kIdxHeads, wscale, d_step_dev);
        idx_score_dyn_kernel<<<kIdxScoreBlocks, 128, 0, s>>>(d_idx_cache, d_qi, d_iw,
                                                             d_scores, d_step_dev);
        const size_t smem = size_t(256 + kIdxTopK) * sizeof(int32_t);
        topk_single_dyn_kernel<<<1, 256, smem, s>>>(d_scores, kIdxTopK, d_sel, d_step_dev);
        attn_split_dyn_kernel<<<kQHeads * kAttnSplits, 32, 0, s>>>(
            d_kv, d_sel, d_q, d_attn_part, kAttnSplits, d_step_dev);
        attn_combine_kernel<<<kQHeads, 256, 0, s>>>(d_attn_part, kAttnSplits, d_attn_out);
        q8_0_repacked_add_gemv_kernel<1><<<int((attn_out.N + 7) / 8), 256, 0, s>>>(
            attn_out.qs, attn_out.scales, attn_out.K, attn_out.N, d_attn_out, d_resid,
            d_x, nullptr);
        rmsnorm_pair_kernel<<<2, 256, 0, s>>>(d_resid, d_ffn_norm, d_x, d_pre_exp_norm,
                                              kH, eps, d_cur_ffn, d_routed_in);
        f32_gemv_kernel<1><<<int((gate_inp.N + 7) / 8), 256, 0, s>>>(
            reinterpret_cast<const float*>(gate_inp.d), gate_inp.K, gate_inp.N,
            d_routed_in, d_glog, 1, 1.0f);
        q8_0_repacked_gemv_kernel<false><<<int((latent_down.N + 7) / 8), 256, 0, s>>>(
            latent_down.qs, latent_down.scales, latent_down.K, latent_down.N,
            d_routed_in, d_latent_in, 1.f, 0.f);
        q8_0_repacked_gemv_kernel<true><<<int((up_shexp.N + 7) / 8), 256, 0, s>>>(
            up_shexp.qs, up_shexp.scales, up_shexp.K, up_shexp.N, d_cur_ffn,
            d_shared_hid, 1.f, 0.f);
        q8_0_repacked_gemv_kernel<false><<<int((down_shexp.N + 7) / 8), 256, 0, s>>>(
            down_shexp.qs, down_shexp.scales, down_shexp.K, down_shexp.N, d_shared_hid,
            d_shared, 1.f, 0.f);
        mtp_router_top10_kernel<<<1, 512, 0, s>>>(d_glog, d_bias, d_rt_ids, d_rt_wts,
                                                  info.routed_scale);
        moe_expert_up_ids_kernel<<<dim3((kExpertHidden + 7) / 8, kTopK), 256, 0, s>>>(
            up_exps.d, up_exps.expert_bytes, d_rt_ids, kLatent, kExpertHidden,
            up_exps.row_bytes, d_latent_in, d_eup_batch);
        moe_expert_down_ids_kernel<<<dim3((kLatent + 7) / 8, kTopK), 256, 0, s>>>(
            down_exps.d, down_exps.expert_bytes, d_rt_ids, d_rt_wts, kExpertHidden,
            kLatent, down_exps.row_bytes, d_eup_batch, d_edown_batch);
        moe_expert_reduce_kernel<<<(kLatent + 255) / 256, 256, 0, s>>>(
            d_edown_batch, d_latent_acc, kLatent);
        rmsnorm_kernel<<<1, 256, 0, s>>>(d_latent_acc, d_routed_norm, kLatent, eps,
                                         d_latent_acc);
        q8_0_repacked_add_gemv_kernel<2><<<int((latent_up.N + 7) / 8), 256, 0, s>>>(
            latent_up.qs, latent_up.scales, latent_up.K, latent_up.N, d_latent_acc,
            d_resid2, d_resid, d_shared);
        rmsnorm_flip_kernel<<<1, 256, 0, s>>>(d_resid2, d_shared_head_norm, kH, eps,
                                              d_hbuf0, d_hbuf1, d_step_dev);
        if (head_kind == M5_MTP_DRAFT_HEAD_Q4_0) {
            q4_0_head_gemv_dyn_kernel<<<int((262144 + 7) / 8), 256, 0, s>>>(
                d_output_qs, d_output_scales, kH, 262144, d_hbuf0, d_hbuf1, d_step_dev,
                d_logits);
        } else {
            q8_0_head_gemv_dyn_kernel<<<int((262144 + 7) / 8), 256, 0, s>>>(
                d_output_qs, d_output_scales, kH, 262144, d_hbuf0, d_hbuf1, d_step_dev,
                d_logits);
        }
        if (need_conf) {
            conf_part_kernel<<<kArgmaxBlocks, 256, 0, s>>>(d_logits, info.vocab, d_cf_pm,
                                                           d_cf_pl, d_cf_pt1, d_cf_pt2,
                                                           d_cf_pi);
            conf_merge_kernel<<<1, 256, 0, s>>>(d_cf_pm, d_cf_pl, d_cf_pt1, d_cf_pt2,
                                                d_cf_pi, kArgmaxBlocks, d_conf);
            mtp_publish_conf_kernel<<<1, 32, 0, s>>>(d_conf, d_pin_conf, d_pin_flag,
                                                     d_step_dev);
        } else {
            argmax_part_kernel<<<kArgmaxBlocks, 256, 0, s>>>(d_logits, info.vocab,
                                                             d_part_val, d_part_idx);
            argmax_merge_kernel<<<1, 256, 0, s>>>(d_part_val, d_part_idx, kArgmaxBlocks,
                                                  d_argmax);
            mtp_publish_argmax_kernel<<<1, 32, 0, s>>>(d_argmax, d_pin_am, d_pin_flag,
                                                       d_step_dev);
        }
    }

    void gd_build_graph(bool need_conf) {
        if (!graph_enabled) return;
        if (need_conf ? graph_built_conf : graph_built_argmax) return;
        MTP_CUDA_CHECK(cudaGetLastError());
        MTP_CUDA_CHECK(cudaStreamBeginCapture(gd_capture_stream,
                                              cudaStreamCaptureModeThreadLocal));
        gd_capture_body(gd_capture_stream, need_conf);
        cudaGraph_t graph = nullptr;
        MTP_CUDA_CHECK(cudaStreamEndCapture(gd_capture_stream, &graph));
        cudaGraphExec_t exec = nullptr;
        MTP_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
        MTP_CUDA_CHECK(cudaGraphDestroy(graph));
        if (need_conf) {
            gd_exec_conf = exec;
            graph_built_conf = true;
        } else {
            gd_exec_argmax = exec;
            graph_built_argmax = true;
        }
    }

    // Launch one captured draft step; waits on the mapped-pinned doorbell.
    void gd_launch_step(int pos, int flip, uint32_t tok, bool need_conf,
                        ConfOut* out_conf, int32_t* out_am) {
        const bool dbg = std::getenv("M5_GD_DEBUG") != nullptr;
        const auto tentry = std::chrono::steady_clock::now();
        if (tok >= uint32_t(info.vocab)) throw std::runtime_error("MTP: token id out of range");
        std::memcpy(pin_emb_q8_h, emb_host + size_t(tok) * emb_row_bytes,
                    size_t(emb_row_bytes));
        const int nctx = pos + 1 - window_start;
        if (nctx <= 0) throw std::runtime_error("MTP: draft position before window start");
        const int use_sel = (nctx > kIdxTopK) ? 1 : 0;
        h_step->pos = pos;
        h_step->nctx = nctx;
        h_step->use_sel = use_sel;
        h_step->nsel = use_sel ? kIdxTopK : nctx;
        h_step->base = window_start;
        h_step->flip = flip & 1;
        const int seq = ++gd_seq;
        h_step->seq = seq;
        std::atomic_thread_fence(std::memory_order_release);
        cudaGraphExec_t ex = need_conf ? gd_exec_conf : gd_exec_argmax;
        const auto td0 = std::chrono::steady_clock::now();
        MTP_CUDA_CHECK(cudaGraphLaunch(ex, 0));
        const auto td1 = std::chrono::steady_clock::now();
        volatile int* flag = reinterpret_cast<volatile int*>(pin_flag);
        const auto t0 = td1;
        uint64_t spins = 0;
        while (*flag != seq) {
#if defined(__x86_64__) || defined(__i386__)
            asm volatile("pause" ::: "memory");
#endif
            if ((++spins & 0x3FFFFu) == 0) {
                const double dt =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
                        .count();
                if (dt > 10.0) {
                    const cudaError_t ce = cudaStreamSynchronize(0);
                    throw std::runtime_error("MTP graph step timeout/error: " +
                                             std::string(cudaGetErrorString(ce)));
                }
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        if (need_conf) *out_conf = *pin_conf;
        else *out_am = *pin_am;
        if (dbg) {
            const auto td2 = std::chrono::steady_clock::now();
            std::fprintf(stderr,
                         "GD_STEP pos=%d prep_ms=%.4f launch_ms=%.4f wait_ms=%.4f "
                         "tot_ms=%.4f\n",
                         pos,
                         std::chrono::duration<double, std::milli>(td0 - tentry).count(),
                         std::chrono::duration<double, std::milli>(td1 - td0).count(),
                         std::chrono::duration<double, std::milli>(td2 - t0).count(),
                         std::chrono::duration<double, std::milli>(td2 - tentry).count());
        }
    }

    DevTensor upload_tensor(const std::string& name, uint32_t type, int ndims,
                            std::initializer_list<int64_t> dims) {
        const MtpTensorRef* t = file.find(name);
        if (!t) throw std::runtime_error("MTP init: missing tensor " + name);
        DevTensor dt;
        dt.host = file.data(*t);
        dt.type = t->type;
        dt.K = t->ne0();
        dt.N = t->ne1();
        dt.E = t->ne2();
        dt.row_bytes = t->row_bytes;
        dt.expert_bytes = (ndims == 3) ? t->row_bytes * uint64_t(t->ne1()) : t->nbytes;
        dt.nbytes = t->nbytes;
        void* p = nullptr;
        MTP_CUDA_CHECK(cudaMalloc(&p, size_t(dt.nbytes)));
        device_allocs.push_back(p);
        dt.d = reinterpret_cast<uint8_t*>(p);
        MTP_CUDA_CHECK(cudaMemcpy(dt.d, dt.host, size_t(dt.nbytes), cudaMemcpyHostToDevice));
        (void)type;
        (void)dims;
        return dt;
    }

    float* upload_f32_vec(const std::string& name, int64_t n) {
        const MtpTensorRef* t = file.find(name);
        if (!t) throw std::runtime_error("MTP init: missing tensor " + name);
        if (t->type != 0 || t->ne0() != n) throw std::runtime_error("MTP init: bad f32 tensor " + name);
        float* p = alloc_arr<float>(size_t(n));
        MTP_CUDA_CHECK(cudaMemcpy(p, file.data(*t), size_t(n) * 4, cudaMemcpyHostToDevice));
        return p;
    }

    // Upload any sidecar Q8_0 matrix in the separated scales/qs layout used by
    // the vectorized GEMV kernels. Weight bytes are unchanged (K*N + K*N/16).
    DevTensor upload_q8_repacked(const std::string& name, int64_t K, int64_t N) {
        const MtpTensorRef* t = file.find(name);
        if (!t) throw std::runtime_error("MTP init: missing tensor " + name);
        if (t->type != 8 || t->ne0() != K || t->ne1() != N) {
            throw std::runtime_error("MTP init: bad Q8 tensor " + name);
        }
        const int64_t nb = K / 32;
        const uint64_t src_rb = t->row_bytes;
        if (src_rb != uint64_t(nb) * 34) {
            throw std::runtime_error("MTP init: unexpected Q8 layout " + name);
        }
        const uint8_t* src = file.data(*t);
        uint8_t* host_qs = reinterpret_cast<uint8_t*>(std::malloc(size_t(N) * size_t(K)));
        uint16_t* host_sc = reinterpret_cast<uint16_t*>(std::malloc(size_t(N) * size_t(nb) * 2));
        if (!host_qs || !host_sc) {
            std::free(host_qs);
            std::free(host_sc);
            throw std::runtime_error("MTP init: Q8 repack host alloc failed");
        }
        for (int64_t r = 0; r < N; ++r) {
            const uint8_t* sr = src + uint64_t(r) * src_rb;
            uint8_t* dq = host_qs + size_t(r) * size_t(K);
            uint16_t* ds = host_sc + size_t(r) * size_t(nb);
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = sr + size_t(b) * 34;
                uint16_t h;
                std::memcpy(&h, blk, 2);
                ds[b] = h;
                std::memcpy(dq + size_t(b) * 32, blk + 2, 32);
            }
        }
        DevTensor dt;
        dt.host = src;
        dt.type = 8;
        dt.K = K;
        dt.N = N;
        dt.E = 1;
        dt.row_bytes = t->row_bytes;
        dt.nbytes = t->nbytes;
        void* pq = nullptr;
        void* ps = nullptr;
        alloc_dev(&pq, size_t(N) * size_t(K));
        alloc_dev(&ps, size_t(N) * size_t(nb) * 2);
        dt.qs = reinterpret_cast<uint8_t*>(pq);
        dt.scales = reinterpret_cast<uint16_t*>(ps);
        MTP_CUDA_CHECK(cudaMemcpy(dt.qs, host_qs, size_t(N) * size_t(K),
                                  cudaMemcpyHostToDevice));
        MTP_CUDA_CHECK(cudaMemcpy(dt.scales, host_sc, size_t(N) * size_t(nb) * 2,
                                  cudaMemcpyHostToDevice));
        std::free(host_qs);
        std::free(host_sc);
        return dt;
    }

    void upload_output_q8() {
        const MtpTensorRef* t = file.find("output.weight");
        if (!t) throw std::runtime_error("MTP init: missing output.weight");
        if (t->ne0() != kH || t->ne1() != 262144) {
            throw std::runtime_error("MTP init: unexpected output.weight shape");
        }
        DevTensor dt = upload_q8_repacked("output.weight", kH, 262144);
        d_output_qs = dt.qs;
        d_output_scales = dt.scales;
        head_kind = M5_MTP_DRAFT_HEAD_Q8_0;
    }

    // Derive a Q4_0 draft head from the sidecar Q8_0 output.weight at load.
    // Chunked H2D staging + GPU quantizer keeps peak temporary VRAM small and
    // init fast (~0.2 s vs ~0.5 s host repack); the Q8 head buffer is not
    // allocated, saving 384 MiB VRAM.
    void upload_output_q4() {
        const MtpTensorRef* t = file.find("output.weight");
        if (!t) throw std::runtime_error("MTP init: missing output.weight");
        const int64_t N = t->ne1();
        const int64_t K = t->ne0();
        const int64_t nb = K / 32;
        const uint64_t src_rb = t->row_bytes;
        if (t->type != 8 || K != kH || N != 262144 || src_rb != uint64_t(nb) * 34) {
            throw std::runtime_error("MTP init: unexpected output.weight layout");
        }
        const uint8_t* src = file.data(*t);
        void* pq = nullptr;
        void* ps = nullptr;
        alloc_dev(&pq, size_t(N) * size_t(K / 2));
        alloc_dev(&ps, size_t(N) * size_t(nb) * 2);
        d_output_qs = reinterpret_cast<uint8_t*>(pq);
        d_output_scales = reinterpret_cast<uint16_t*>(ps);
        const int64_t chunk_rows = 8192;
        const size_t stage_bytes = size_t(chunk_rows) * size_t(src_rb);
        uint8_t* stage = nullptr;
        MTP_CUDA_CHECK(cudaMalloc(&stage, stage_bytes));
        try {
            for (int64_t row0 = 0; row0 < N; row0 += chunk_rows) {
                const int64_t rows = std::min(chunk_rows, N - row0);
                MTP_CUDA_CHECK(cudaMemcpy(stage, src + uint64_t(row0) * src_rb,
                                          size_t(rows) * size_t(src_rb),
                                          cudaMemcpyHostToDevice));
                const int64_t nblocks = rows * nb;
                q4_0_from_q8_kernel<<<int(nblocks), 32>>>(stage, nb, row0, d_output_qs,
                                                           d_output_scales);
            }
            MTP_CUDA_CHECK(cudaDeviceSynchronize());
        } catch (...) {
            cudaFree(stage);
            throw;
        }
        MTP_CUDA_CHECK(cudaFree(stage));
        head_kind = M5_MTP_DRAFT_HEAD_Q4_0;
    }

    void q8_repacked_head(const float* x, float* y) {
        const int blocks = int((262144 + 7) / 8);
        if (head_kind == M5_MTP_DRAFT_HEAD_Q4_0) {
            q4_0_head_gemv_kernel<<<blocks, 256>>>(d_output_qs, d_output_scales, kH, 262144, x,
                                                   y, 1.f, 0.f);
        } else {
            q8_0_repacked_gemv_kernel<false><<<blocks, 256>>>(d_output_qs, d_output_scales, kH,
                                                              262144, x, y, 1.f, 0.f);
        }
    }

    template <int TT, bool ACT>
    void q8_gemv(const DevTensor& m, const float* x, float* y, int M, float alpha = 1.f,
                 float beta = 0.f) {
        const int blocks = int((m.N + 7) / 8);
        if (TT == 1) {
            q8_0_repacked_gemv_kernel<ACT><<<blocks, 256>>>(m.qs, m.scales, m.K, m.N, x, y,
                                                            alpha, beta);
        } else {
            q8_0_repacked_batch_kernel<TT, ACT><<<blocks, 256>>>(m.qs, m.scales, m.K, m.N, x, y,
                                                                 M, alpha, beta);
        }
    }
    void q8_gemv_auto(const DevTensor& m, const float* x, float* y, int M, bool act = false) {
        auto dispatch = [&](auto act_const) {
            constexpr bool A = decltype(act_const)::value;
            if (M <= 1) q8_gemv<1, A>(m, x, y, M);
            else if (M <= 2) q8_gemv<2, A>(m, x, y, M);
            else if (M <= 4) q8_gemv<4, A>(m, x, y, M);
            else if (M <= 8) q8_gemv<8, A>(m, x, y, M);
            else if (M <= 16) q8_gemv<16, A>(m, x, y, M);
            else q8_gemv<32, A>(m, x, y, M);
        };
        if (act) dispatch(std::true_type{});
        else dispatch(std::false_type{});
    }
    void f32_gemv(const DevTensor& m, const float* x, float* y, float alpha = 1.f) {
        const int blocks = int((m.N + 7) / 8);
        f32_gemv_kernel<1><<<blocks, 256>>>(reinterpret_cast<const float*>(m.d), m.K, m.N, x, y, 1,
                                            alpha);
    }
    void mxfp4_gemv(bool act, const uint8_t* W, int64_t K, int64_t N, uint64_t row_bytes,
                    const float* x, float* y, float alpha, float beta) {
        const int blocks = int((N + 7) / 8);
        if (act) mxfp4_gemv_kernel<true><<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
        else mxfp4_gemv_kernel<false><<<blocks, 256>>>(W, K, N, row_bytes, x, y, alpha, beta);
    }

    void check_pos_append(int pos0, int n) const {
        if (pos0 < 0 || pos0 > valid_end) {
            throw std::runtime_error("MTP: non-contiguous position write (pos0=" +
                                     std::to_string(pos0) + ", valid_end=" +
                                     std::to_string(valid_end) + ")");
        }
        if (pos0 + n > max_ctx) throw std::runtime_error("MTP: context overflow");
    }

    void maybe_debug_dump() {
        const char* prefix = std::getenv("M5_MTP_DEBUG_PREFIX");
        if (!prefix) return;
        const char* step_env = std::getenv("M5_MTP_DEBUG_STEP");
        const int want = step_env ? std::atoi(step_env) : 0;
        if (debug_step_count != want) { ++debug_step_count; return; }
        ++debug_step_count;
        MTP_CUDA_CHECK(cudaDeviceSynchronize());
        auto dump = [&](const char* name, const float* d, size_t n) {
            std::vector<float> h(n);
            MTP_CUDA_CHECK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost));
            std::string path = std::string(prefix) + "_" + name + ".f32";
            std::ofstream f(path, std::ios::binary);
            f.write(reinterpret_cast<const char*>(h.data()), std::streamsize(n * 4));
        };
        dump("hin", d_hin, kH);
        dump("emb", d_emb, kH);
        dump("e", d_e, kH);
        dump("hn", d_hn, kH);
        dump("cat", d_cat, 2 * kH);
        dump("x", d_x, kH);
        dump("r", d_r, kH);
        dump("q", d_q, kQDim);
        dump("k", d_k, kHeadDim);
        dump("v", d_v, kHeadDim);
        dump("idxk", d_idxk, kIdxDim);
        dump("attn_out", d_attn_out, kQDim);
        dump("proj", d_proj, kH);
        dump("resid", d_resid, kH);
        dump("cur_ffn", d_cur_ffn, kH);
        dump("routed_in", d_routed_in, kH);
        dump("glog", d_glog, kExperts);
        dump("latent_in", d_latent_in, kLatent);
        dump("shared_hid", d_shared_hid, kExpertHidden);
        dump("shared", d_shared, kH);
        dump("latent_acc", d_latent_acc, kLatent);
        dump("routed", d_routed, kH);
        dump("resid2", d_resid2, kH);
        dump("hout", d_hout, kH);
        dump("logits", d_logits, size_t(info.vocab));
    }

    // Full single-token block-40 + shared_head_norm + output head. Reads
    // prev_hidden from d_hin, writes h_out into d_hout and logits into
    // d_logits; KV/indexer appended at pos. Output extraction is separate so
    // callers can choose argmax-only, confidence, or full-logits readback.
    void run_forward_dev(uint32_t token_id, int pos) {
        if (token_id >= uint32_t(info.vocab)) throw std::runtime_error("MTP: token id out of range");
        const float eps = info.rms_eps;
        const float neps = info.norm_eps;
        prof_n = 0;
        prof_mark("start");

        // Embedding row (Q8_0 host decode) -> pinned staging -> d_emb.
        // Prior step extraction synchronizes the stream, so pinned reuse is safe.
        decode_q8_0_host(emb_host + size_t(token_id) * emb_row_bytes, kH, pin_emb);
        MTP_CUDA_CHECK(cudaMemcpyAsync(d_emb, pin_emb, kH * 4, cudaMemcpyHostToDevice, 0));

        rmsnorm_pair_kernel<<<2, 256>>>(d_emb, d_enorm, d_hin, d_hnorm, kH, eps, d_e, d_hn);
        {
            const int blocks = int((eh_proj.N + 7) / 8);
            q8_0_repacked_split_gemv_kernel<<<blocks, 256>>>(
                eh_proj.qs, eh_proj.scales, eh_proj.K, eh_proj.N, kH, d_e, d_hn, d_x);
        }
        prof_mark("embed_eh");
        rmsnorm_kernel<<<1, 256>>>(d_x, d_attn_norm, kH, eps, d_r);

        {
            Q8Group4 g{};
            g.qs[0] = attn_q.qs; g.scales[0] = attn_q.scales; g.K[0] = attn_q.K;
            g.N[0] = attn_q.N; g.off[0] = 0; g.y[0] = d_q;
            g.qs[1] = attn_k.qs; g.scales[1] = attn_k.scales; g.K[1] = attn_k.K;
            g.N[1] = attn_k.N; g.off[1] = g.off[0] + g.N[0]; g.y[1] = d_k;
            g.qs[2] = attn_v.qs; g.scales[2] = attn_v.scales; g.K[2] = attn_v.K;
            g.N[2] = attn_v.N; g.off[2] = g.off[1] + g.N[1]; g.y[2] = d_v;
            g.qs[3] = idx_k.qs; g.scales[3] = idx_k.scales; g.K[3] = idx_k.K;
            g.N[3] = idx_k.N; g.off[3] = g.off[2] + g.N[2]; g.y[3] = d_kraw;
            const int64_t total = g.off[3] + g.N[3];
            q8_0_repacked_group4_kernel<<<int((total + 7) / 8), 256>>>(g, total, d_r);
        }
        layernorm_kernel<<<1, 256>>>(d_kraw, d_idx_kn_w, d_idx_kn_b, kIdxDim, neps, d_idxk);
        append_kv1_kernel<<<1, 256>>>(d_kv, d_idx_cache, pos, d_k, d_v, d_idxk);

        prof_mark("attn_pre");
        const int base_key = window_start;
        const int nctx = pos + 1 - base_key;
        if (nctx <= 0) throw std::runtime_error("MTP: draft position before window start");
        int nsel = nctx;
        const int32_t* sel = nullptr;
        if (nctx > kIdxTopK) {
            layernorm_kernel<<<1, 256>>>(d_r, d_idx_qn_w, d_idx_qn_b, kH, neps, d_qn);
            q8_gemv<1, false>(idx_q_b, d_qn, d_qi, 1);
            f32_gemv(idx_proj, d_r, d_iw);
            scale_kernel<<<1, 32>>>(d_iw, kIdxHeads, 1.0f / std::sqrt(float(kIdxDim * kIdxHeads)));
            idx_score_kernel<<<nctx, 128>>>(d_idx_cache, d_qi, d_iw, d_scores, base_key);
            host_scores.resize(size_t(nctx));
            MTP_CUDA_CHECK(cudaMemcpy(host_scores.data(), d_scores, size_t(nctx) * 4,
                                      cudaMemcpyDeviceToHost));
            host_idx_keys.resize(size_t(nctx));
            for (int j = 0; j < nctx; ++j)
                host_idx_keys[size_t(j)] = {host_scores[size_t(j)], base_key + j};
            auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            std::partial_sort(host_idx_keys.begin(), host_idx_keys.begin() + kIdxTopK,
                              host_idx_keys.end(), cmp);
            host_sel.resize(kIdxTopK);
            for (int i = 0; i < kIdxTopK; ++i) host_sel[size_t(i)] = host_idx_keys[size_t(i)].second;
            std::sort(host_sel.begin(), host_sel.end());
            MTP_CUDA_CHECK(cudaMemcpy(d_sel, host_sel.data(), kIdxTopK * 4, cudaMemcpyHostToDevice));
            sel = d_sel;
            nsel = kIdxTopK;
        }
        attn_split_kernel<<<kQHeads * kAttnSplits, 32>>>(d_kv, sel, nsel, d_q, d_attn_part,
                                                         kAttnSplits, base_key);
        attn_combine_kernel<<<kQHeads, 256>>>(d_attn_part, kAttnSplits, d_attn_out);
        prof_mark("attn_core");
        {
            const int blocks = int((attn_out.N + 7) / 8);
            q8_0_repacked_add_gemv_kernel<1><<<blocks, 256>>>(
                attn_out.qs, attn_out.scales, attn_out.K, attn_out.N, d_attn_out, d_resid,
                d_x, nullptr);
        }

        prof_mark("attn_out");
        rmsnorm_pair_kernel<<<2, 256>>>(d_resid, d_ffn_norm, d_x, d_pre_exp_norm, kH, eps,
                                        d_cur_ffn, d_routed_in);

        // Router (gate_inp + latent_down) first, async D2H of 512 logits,
        // shared expert kernels overlap the copy; then host top-10.
        f32_gemv(gate_inp, d_routed_in, d_glog);
        q8_gemv<1, false>(latent_down, d_routed_in, d_latent_in, 1);
        MTP_CUDA_CHECK(cudaMemcpyAsync(pin_glog, d_glog, kExperts * 4, cudaMemcpyDeviceToHost, 0));
        MTP_CUDA_CHECK(cudaEventRecord(ev_router, 0));
        q8_gemv<1, true>(up_shexp, d_cur_ffn, d_shared_hid, 1);
        q8_gemv<1, false>(down_shexp, d_shared_hid, d_shared, 1);
        prof_mark("ffn_pre");
        MTP_CUDA_CHECK(cudaEventSynchronize(ev_router));

        {
            auto& rk = host_router_keys;
            rk.resize(kExperts);
            for (int e = 0; e < kExperts; ++e) {
                const float sig = 1.0f / (1.0f + std::exp(-pin_glog[e]));
                rk[size_t(e)] = {sig + bias_host[e], e};
            }
            auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            std::partial_sort(rk.begin(), rk.begin() + kTopK, rk.end(), cmp);
            float wsum = 0.f;
            for (int k = 0; k < kTopK; ++k) {
                const int e = rk[size_t(k)].second;
                host_ids[size_t(k)] = e;
                const float w = 1.0f / (1.0f + std::exp(-pin_glog[e]));
                host_wts[size_t(k)] = w;
                wsum += w;
            }
            if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
            for (int k = 0; k < kTopK; ++k)
                host_wts[size_t(k)] = host_wts[size_t(k)] / wsum * info.routed_scale;
        }

        prof_mark("router");
        {
            ExpertList el{};
            for (int k = 0; k < kTopK; ++k) {
                const int e = host_ids[size_t(k)];
                el.up[k] = up_exps.d + size_t(e) * up_exps.expert_bytes;
                el.down[k] = down_exps.d + size_t(e) * down_exps.expert_bytes;
                el.w[k] = host_wts[size_t(k)];
            }
            const dim3 up_grid((kExpertHidden + 7) / 8, kTopK);
            moe_expert_up_kernel<<<up_grid, 256>>>(el, kLatent, kExpertHidden,
                                                    up_exps.row_bytes, d_latent_in, d_eup_batch);
            const dim3 down_grid((kLatent + 7) / 8, kTopK);
            moe_expert_down_kernel<<<down_grid, 256>>>(el, kExpertHidden, kLatent,
                                                        down_exps.row_bytes, d_eup_batch,
                                                        d_edown_batch);
            moe_expert_reduce_kernel<<<(kLatent + 255) / 256, 256>>>(d_edown_batch,
                                                                     d_latent_acc, kLatent);
        }
        prof_mark("experts");
        rmsnorm_kernel<<<1, 256>>>(d_latent_acc, d_routed_norm, kLatent, eps, d_latent_acc);
        {
            const int blocks = int((latent_up.N + 7) / 8);
            q8_0_repacked_add_gemv_kernel<2><<<blocks, 256>>>(
                latent_up.qs, latent_up.scales, latent_up.K, latent_up.N, d_latent_acc, d_resid2,
                d_resid, d_shared);
        }
        rmsnorm_kernel<<<1, 256>>>(d_resid2, d_shared_head_norm, kH, eps, d_hout);
        prof_mark("routed");
        q8_repacked_head(d_hout, d_logits);
        prof_mark("head");
        maybe_debug_dump();
    }

    void extract_argmax(int32_t* argmax_out) {
        argmax_part_kernel<<<kArgmaxBlocks, 256>>>(d_logits, info.vocab, d_part_val, d_part_idx);
        argmax_merge_kernel<<<1, 256>>>(d_part_val, d_part_idx, kArgmaxBlocks, d_argmax);
        if (argmax_out) {
            MTP_CUDA_CHECK(cudaMemcpy(argmax_out, d_argmax, 4, cudaMemcpyDeviceToHost));
        }
    }

    void extract_conf(ConfOut* out) {
        conf_part_kernel<<<kArgmaxBlocks, 256>>>(d_logits, info.vocab, d_cf_pm, d_cf_pl,
                                                 d_cf_pt1, d_cf_pt2, d_cf_pi);
        conf_merge_kernel<<<1, 256>>>(d_cf_pm, d_cf_pl, d_cf_pt1, d_cf_pt2, d_cf_pi,
                                      kArgmaxBlocks, d_conf);
        MTP_CUDA_CHECK(cudaMemcpy(out, d_conf, sizeof(ConfOut), cudaMemcpyDeviceToHost));
    }

    void copy_logits_to(float* dst) {
        MTP_CUDA_CHECK(cudaMemcpy(dst, d_logits, size_t(info.vocab) * 4,
                                  cudaMemcpyDeviceToHost));
    }

    static int32_t host_argmax(const float* lg, int V) {
        float best = lg[0];
        int bi = 0;
        for (int v = 1; v < V; ++v) {
            if (lg[v] > best) { best = lg[v]; bi = v; }
        }
        return bi;
    }

    void finish_step_prof() {
        prof_mark("argmax");
        prof_print("step");
    }

    void observe_batch(const uint32_t* tokens, const float* target_hidden, int n_tokens,
                       int pos_start, const float* emb_rows = nullptr,
                       const uint8_t* emb_override = nullptr) {
        if (n_tokens <= 0) return;
        check_pos_append(pos_start, n_tokens);
        const float eps = info.rms_eps;
        const float neps = info.norm_eps;
        for (int c0 = 0; c0 < n_tokens; c0 += kBatch) {
            const int m = std::min(kBatch, n_tokens - c0);
            for (int t = 0; t < m; ++t) {
                const int idx = c0 + t;
                float* edst = pin_emb_b + size_t(t) * kH;
                if (emb_override && emb_override[idx]) {
                    if (!emb_rows)
                        throw std::runtime_error("MTP observe: missing mm embedding rows");
                    std::memcpy(edst, emb_rows + size_t(idx) * kH, kH * 4);
                } else {
                    const uint32_t tok = tokens[idx];
                    if (tok >= uint32_t(info.vocab))
                        throw std::runtime_error("MTP observe: bad token");
                    decode_q8_0_host(emb_host + size_t(tok) * emb_row_bytes, kH, edst);
                }
                const float* hp = (idx == 0) ? pending_h.data()
                                             : target_hidden + size_t(idx - 1) * kH;
                std::memcpy(pin_hprev_b + size_t(t) * kH, hp, kH * 4);
            }
            MTP_CUDA_CHECK(cudaMemcpy(b_emb, pin_emb_b, size_t(m) * kH * 4,
                                      cudaMemcpyHostToDevice));
            MTP_CUDA_CHECK(cudaMemcpy(b_hprev, pin_hprev_b, size_t(m) * kH * 4,
                                      cudaMemcpyHostToDevice));
            rmsnorm_batch_kernel<<<m, 256>>>(b_emb, d_enorm, m, kH, eps, b_e);
            rmsnorm_batch_kernel<<<m, 256>>>(b_hprev, d_hnorm, m, kH, eps, b_hn);
            concat2_batch_kernel<<<(m * 2 * kH + 255) / 256, 256>>>(b_e, b_hn, m, kH, b_cat);
            q8_gemv_auto(eh_proj, b_cat, b_x, m, false);
            rmsnorm_batch_kernel<<<m, 256>>>(b_x, d_attn_norm, m, kH, eps, b_r);
            q8_gemv_auto(attn_k, b_r, b_k, m, false);
            q8_gemv_auto(attn_v, b_r, b_v, m, false);
            q8_gemv_auto(idx_k, b_r, b_kraw, m, false);
            layernorm_batch_kernel<<<m, 256>>>(b_kraw, d_idx_kn_w, d_idx_kn_b, m, kIdxDim, neps,
                                               b_idxk);
            append_kv_batch_kernel<<<m, 256>>>(d_kv, d_idx_cache, pos_start + c0, m, b_k, b_v,
                                               b_idxk);
        }
        pending_h.assign(target_hidden + size_t(n_tokens - 1) * kH,
                         target_hidden + size_t(n_tokens) * kH);
        if (n_tokens <= 1024) {
            verify_h.assign(target_hidden, target_hidden + size_t(n_tokens) * kH);
            verify_rows = n_tokens;
        } else {
            verify_h.clear();
            verify_rows = 0;
        }
        verify_pos_start = pos_start;
        draft_pos = pos_start + n_tokens;
        valid_end = std::max(valid_end, pos_start + n_tokens);
    }

    void init(const std::string& path, const M5MtpOptions& o, std::string& err) {
        opts = o;
        max_ctx = std::max(1, o.max_ctx);
        try {
            if (!parse_gguf_mtp(path, file, err)) return;
            validate_mtp_file(file, info);
        } catch (const std::exception& e) {
            err = e.what();
            return;
        }
        try {
            emb_host = file.data(*file.find("token_embd.weight"));
            emb_row_bytes = file.find("token_embd.weight")->row_bytes;
            bias_host = reinterpret_cast<const float*>(file.data(*file.find("blk.40.exp_probs_b.bias")));

            d_enorm = upload_f32_vec("blk.40.nextn.enorm.weight", kH);
            d_hnorm = upload_f32_vec("blk.40.nextn.hnorm.weight", kH);
            d_attn_norm = upload_f32_vec("blk.40.attn_norm.weight", kH);
            d_ffn_norm = upload_f32_vec("blk.40.ffn_norm.weight", kH);
            d_pre_exp_norm = upload_f32_vec("blk.40.ffn_pre_exp_norm.weight", kH);
            d_routed_norm = upload_f32_vec("blk.40.ffn_routed_norm.weight", kLatent);
            d_shared_head_norm = upload_f32_vec("blk.40.nextn.shared_head_norm.weight", kH);
            d_idx_qn_w = upload_f32_vec("blk.40.indexer.q_norm.weight", kH);
            d_idx_qn_b = upload_f32_vec("blk.40.indexer.q_norm.bias", kH);
            d_idx_kn_w = upload_f32_vec("blk.40.indexer.k_norm.weight", kIdxDim);
            d_idx_kn_b = upload_f32_vec("blk.40.indexer.k_norm.bias", kIdxDim);
            d_bias = upload_f32_vec("blk.40.exp_probs_b.bias", kExperts);

            // Draft head selection: explicit option > M5_MTP_DRAFT_HEAD env > Q8_0.
            int head = o.draft_head;
            if (head == -1) head = M5_MTP_DRAFT_HEAD_Q8_0;
            if (o.draft_head < 0) {
                const char* env_head = std::getenv("M5_MTP_DRAFT_HEAD");
                if (env_head && env_head[0]) {
                    const int parsed = mtp_draft_head_from_name(env_head);
                    if (parsed < 0) throw std::runtime_error(std::string("MTP: invalid M5_MTP_DRAFT_HEAD=") + env_head);
                    head = parsed;
                }
            }
            if (head != M5_MTP_DRAFT_HEAD_Q8_0 && head != M5_MTP_DRAFT_HEAD_Q4_0) {
                throw std::runtime_error("MTP: invalid draft_head option " + std::to_string(head));
            }
            info.draft_head = head;

            eh_proj = upload_q8_repacked("blk.40.nextn.eh_proj.weight", 2 * kH, kH);
            attn_q = upload_q8_repacked("blk.40.attn_q.weight", kH, kQDim);
            attn_k = upload_q8_repacked("blk.40.attn_k.weight", kH, kHeadDim);
            attn_v = upload_q8_repacked("blk.40.attn_v.weight", kH, kHeadDim);
            attn_out = upload_q8_repacked("blk.40.attn_output.weight", kQDim, kH);
            idx_q_b = upload_q8_repacked("blk.40.indexer.attn_q_b.weight", kH, kIdxHeads * kIdxDim);
            idx_k = upload_q8_repacked("blk.40.indexer.attn_k.weight", kH, kIdxDim);
            idx_proj = upload_tensor("blk.40.indexer.proj.weight", 0, 2, {kH, kIdxHeads});
            up_shexp = upload_q8_repacked("blk.40.ffn_up_shexp.weight", kH, kExpertHidden);
            down_shexp = upload_q8_repacked("blk.40.ffn_down_shexp.weight", kExpertHidden, kH);
            latent_down = upload_q8_repacked("blk.40.ffn_latent_down.weight", kH, kLatent);
            latent_up = upload_q8_repacked("blk.40.ffn_latent_up.weight", kLatent, kH);
            gate_inp = upload_tensor("blk.40.ffn_gate_inp.weight", 0, 2, {kH, kExperts});
            up_exps = upload_tensor("blk.40.ffn_up_exps.weight", T_MXFP4, 3,
                                    {kLatent, kExpertHidden, kExperts});
            down_exps = upload_tensor("blk.40.ffn_down_exps.weight", T_MXFP4, 3,
                                      {kExpertHidden, kLatent, kExperts});
            if (head == M5_MTP_DRAFT_HEAD_Q4_0) upload_output_q4();
            else upload_output_q8();
            {
                // Report actual device weight footprint: validated non-expert
                // payload minus raw Q8 output plus selected head (emb stays host).
                const uint64_t out_b = file.find("output.weight")->nbytes;
                const uint64_t head_b = head == M5_MTP_DRAFT_HEAD_Q4_0
                    ? uint64_t(262144) * (uint64_t(kH) / 2 + uint64_t(kH / 32) * 2)
                    : out_b;
                info.vram_experts_bytes = up_exps.nbytes + down_exps.nbytes;
                info.vram_head_bytes = head_b;
                info.vram_other_bytes = info.vram_other_bytes - out_b + head_b;
            }

            // Persistent caches (Q8_0 drafter KV/indexer).
            d_kv = alloc_arr<uint8_t>(size_t(max_ctx) * kMtqKvRow);
            d_idx_cache = alloc_arr<uint8_t>(size_t(max_ctx) * kMtqIdxRow);

            // Single-token scratch.
            d_hin = alloc_arr<float>(kH);
            d_hout = alloc_arr<float>(kH);
            d_emb = alloc_arr<float>(kH);
            d_e = alloc_arr<float>(kH);
            d_hn = alloc_arr<float>(kH);
            d_cat = alloc_arr<float>(2 * kH);
            d_x = alloc_arr<float>(kH);
            d_r = alloc_arr<float>(kH);
            d_q = alloc_arr<float>(kQDim);
            d_k = alloc_arr<float>(kHeadDim);
            d_v = alloc_arr<float>(kHeadDim);
            d_kraw = alloc_arr<float>(kIdxDim);
            d_idxk = alloc_arr<float>(kIdxDim);
            d_qn = alloc_arr<float>(kH);
            d_qi = alloc_arr<float>(kIdxHeads * kIdxDim);
            d_iw = alloc_arr<float>(kIdxHeads);
            d_attn_out = alloc_arr<float>(kQDim);
            d_attn_part = alloc_arr<float>(size_t(kQHeads) * kAttnSplits * kAttnPartStride);
            d_proj = alloc_arr<float>(kH);
            d_resid = alloc_arr<float>(kH);
            d_cur_ffn = alloc_arr<float>(kH);
            d_routed_in = alloc_arr<float>(kH);
            d_shared_hid = alloc_arr<float>(kExpertHidden);
            d_shared = alloc_arr<float>(kH);
            d_glog = alloc_arr<float>(kExperts);
            d_latent_in = alloc_arr<float>(kLatent);
            d_latent_acc = alloc_arr<float>(kLatent);
            d_eup = alloc_arr<float>(kExpertHidden);
            d_eup_batch = alloc_arr<float>(size_t(kTopK) * kExpertHidden);
            d_edown_batch = alloc_arr<float>(size_t(kTopK) * kLatent);
            d_routed = alloc_arr<float>(kH);
            d_resid2 = alloc_arr<float>(kH);
            d_logits = alloc_arr<float>(size_t(info.vocab));
            d_scores = alloc_arr<float>(size_t(max_ctx));
            d_part_val = alloc_arr<float>(kArgmaxBlocks);
            d_part_idx = alloc_arr<int32_t>(kArgmaxBlocks);
            d_sel = alloc_arr<int32_t>(kIdxTopK);
            d_argmax = alloc_arr<int32_t>(1);
            d_cf_pm = alloc_arr<float>(kArgmaxBlocks);
            d_cf_pl = alloc_arr<float>(kArgmaxBlocks);
            d_cf_pt1 = alloc_arr<float>(kArgmaxBlocks);
            d_cf_pt2 = alloc_arr<float>(kArgmaxBlocks);
            d_cf_pi = alloc_arr<int32_t>(kArgmaxBlocks);
            d_conf = alloc_arr<ConfOut>(1);

            // Batched observe scratch.
            b_emb = alloc_arr<float>(size_t(kBatch) * kH);
            b_hprev = alloc_arr<float>(size_t(kBatch) * kH);
            b_e = alloc_arr<float>(size_t(kBatch) * kH);
            b_hn = alloc_arr<float>(size_t(kBatch) * kH);
            b_cat = alloc_arr<float>(size_t(kBatch) * 2 * kH);
            b_x = alloc_arr<float>(size_t(kBatch) * kH);
            b_r = alloc_arr<float>(size_t(kBatch) * kH);
            b_k = alloc_arr<float>(size_t(kBatch) * kHeadDim);
            b_v = alloc_arr<float>(size_t(kBatch) * kHeadDim);
            b_kraw = alloc_arr<float>(size_t(kBatch) * kIdxDim);
            b_idxk = alloc_arr<float>(size_t(kBatch) * kIdxDim);

            host_emb_row.assign(kH, 0.f);
            host_scores.assign(size_t(max_ctx), 0.f);
            host_idx_keys.resize(size_t(max_ctx));
            host_router_keys.resize(kExperts);
            host_sel.assign(kIdxTopK, 0);
            host_ids.assign(kTopK, 0);
            host_wts.assign(kTopK, 0.f);
            host_tmp.assign(kH, 0.f);
            host_logits_tmp.assign(size_t(info.vocab), 0.f);
            MTP_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_glog),
                                          sizeof(float) * kExperts));
            MTP_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_emb),
                                          sizeof(float) * kH));
            MTP_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_emb_b),
                                          sizeof(float) * kBatch * kH));
            MTP_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_hprev_b),
                                          sizeof(float) * kBatch * kH));
            MTP_CUDA_CHECK(cudaEventCreateWithFlags(&ev_router, cudaEventDisableTiming));
            graph_enabled = cuda_graph_enabled();
            if (graph_enabled) {
                pin_emb_q8_h = alloc_mapped<uint8_t>(size_t(emb_row_bytes), &d_emb_q8);
                h_step = alloc_mapped<MtpStepParams>(1, &d_step);
                std::memset(h_step, 0, sizeof(MtpStepParams));
                d_step_dev = alloc_arr<MtpStepParams>(1);
                d_hbuf0 = alloc_arr<float>(kH);
                d_hbuf1 = alloc_arr<float>(kH);
                MTP_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&pin_pending_h),
                                              sizeof(float) * kH));
                d_rt_ids = alloc_arr<int32_t>(kTopK);
                d_rt_wts = alloc_arr<float>(kTopK);
                pin_conf = alloc_mapped<ConfOut>(1, &d_pin_conf);
                pin_am = alloc_mapped<int32_t>(1, &d_pin_am);
                pin_flag = alloc_mapped<int>(1, &d_pin_flag);
                *pin_flag = 0;
                MTP_CUDA_CHECK(cudaStreamCreateWithFlags(&gd_capture_stream,
                                                         cudaStreamNonBlocking));
            }
            prof_enabled = std::getenv("M5_MTP_PROFILE") != nullptr;
            if (prof_enabled) {
                prof_ev.resize(32);
                prof_tags.resize(32, "");
                for (auto& ev : prof_ev) MTP_CUDA_CHECK(cudaEventCreate(&ev));
            }
            pending_h.assign(kH, 0.f);
            verify_h.clear();
            if (graph_enabled) {
                // Capture both GD extraction variants at init so the first
                // timed draft call pays no capture/instantiate latency.
                MTP_CUDA_CHECK(cudaDeviceSynchronize());
                const auto tg0 = std::chrono::steady_clock::now();
                gd_build_graph(true);
                gd_build_graph(false);
                if (std::getenv("M5_GD_DEBUG"))
                    std::fprintf(stderr, "GD_INIT_BUILD ms=%.3f\n",
                                 std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - tg0)
                                     .count());
            }
        } catch (const std::exception& e) {
            err = e.what();
            return;
        }
        inited = true;
    }

    ~Impl() {
        if (gd_exec_conf) cudaGraphExecDestroy(gd_exec_conf);
        if (gd_exec_argmax) cudaGraphExecDestroy(gd_exec_argmax);
        if (gd_capture_stream) cudaStreamDestroy(gd_capture_stream);
        if (pin_glog) cudaFreeHost(pin_glog);
        if (pin_emb) cudaFreeHost(pin_emb);
        if (pin_emb_b) cudaFreeHost(pin_emb_b);
        if (pin_hprev_b) cudaFreeHost(pin_hprev_b);
        if (pin_emb_q8_h) cudaFreeHost(pin_emb_q8_h);
        if (pin_pending_h) cudaFreeHost(pin_pending_h);
        if (h_step) cudaFreeHost(h_step);
        if (pin_conf) cudaFreeHost(pin_conf);
        if (pin_am) cudaFreeHost(pin_am);
        if (pin_flag) cudaFreeHost(pin_flag);
        if (ev_router) cudaEventDestroy(ev_router);
        for (auto& ev : prof_ev) if (ev) cudaEventDestroy(ev);
        for (void* p : device_allocs) {
            if (p) cudaFree(p);
        }
    }
};

// ---------------------------------------------------------------------------
// Public API wrappers
// ---------------------------------------------------------------------------
M5MtpDrafter::M5MtpDrafter() : impl_(new Impl()) {}
M5MtpDrafter::~M5MtpDrafter() = default;

bool M5MtpDrafter::init(const std::string& model_path, const M5MtpOptions& opts, std::string& err) {
    impl_->init(model_path, opts, err);
    return impl_->inited;
}

const M5MtpInfo& M5MtpDrafter::info() const { return impl_->info; }

void M5MtpDrafter::reset() {
    auto& I = *impl_;
    I.pending_h.assign(kH, 0.f);
    I.verify_h.clear();
    I.verify_rows = 0;
    I.verify_pos_start = 0;
    I.draft_pos = 0;
    I.valid_end = 0;
    I.window_start = 0;
    I.last_steps = 0;
}

void M5MtpDrafter::begin_window(int start) {
    auto& I = *impl_;
    if (start < 0) start = 0;
    I.window_start = start;
    I.valid_end = start;
    I.draft_pos = start;
    I.verify_h.clear();
    I.verify_rows = 0;
    I.verify_pos_start = start;
}

void M5MtpDrafter::observe_target_batch(const uint32_t* tokens, const float* target_hidden,
                                        int n_tokens, int pos_start) {
    impl_->observe_batch(tokens, target_hidden, n_tokens, pos_start, nullptr, nullptr);
}

void M5MtpDrafter::observe_target_batch_mm(const uint32_t* tokens,
                                           const float* target_hidden, int n_tokens,
                                           int pos_start, const float* emb_rows,
                                           const uint8_t* emb_override) {
    impl_->observe_batch(tokens, target_hidden, n_tokens, pos_start, emb_rows,
                         emb_override);
}

int M5MtpDrafter::draft(uint32_t id_last, int pos0, int n_max, std::vector<uint32_t>& out_tokens,
                        std::vector<float>* out_logits) {
    M5MtpDraftOptions opts;
    opts.n_max = n_max;
    return draft_ex(opts, id_last, pos0, out_tokens, nullptr, out_logits);
}

int M5MtpDrafter::draft_ex(const M5MtpDraftOptions& opts, uint32_t id_last, int pos0,
                           std::vector<uint32_t>& out_tokens,
                           std::vector<M5MtpDraftStep>* out_steps,
                           std::vector<float>* out_logits) {
    auto& I = *impl_;
    if (!I.inited) throw std::runtime_error("M5MtpDrafter not initialized");
    out_tokens.clear();
    if (out_steps) out_steps->clear();
    const int n_max = opts.n_max;
    if (out_logits) {
        out_logits->clear();
        if (n_max > 0) out_logits->reserve(size_t(n_max) * size_t(I.info.vocab));
    }
    if (n_max <= 0) return 0;
    I.check_pos_append(pos0, n_max);
    uint32_t tok = id_last;
    const bool want_logits = out_logits != nullptr;
    const bool need_conf = (opts.p_min > 0.f) || (opts.margin_min > 0.f) || (out_steps != nullptr);
    const bool use_graph = I.graph_enabled && !want_logits;
    const bool gd_dbg = std::getenv("M5_GD_DEBUG") != nullptr;
    const auto gd_t0 = std::chrono::steady_clock::now();
    double gd_build_ms = 0, gd_pend_ms = 0;
    if (use_graph) {
        // Copy pending_h once into d_hbuf0 (pinned staging, async on stream 0
        // before the first graph launch; not part of the per-step graph).
        std::memcpy(I.pin_pending_h, I.pending_h.data(), kH * 4);
        MTP_CUDA_CHECK(cudaMemcpyAsync(I.d_hbuf0, I.pin_pending_h, kH * 4,
                                       cudaMemcpyHostToDevice, 0));
        const auto gd_b0 = std::chrono::steady_clock::now();
        I.gd_build_graph(need_conf);
        if (gd_dbg)
            gd_build_ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - gd_b0)
                              .count();
        gd_pend_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - gd_t0)
                         .count();
    } else {
        MTP_CUDA_CHECK(cudaMemcpy(I.d_hin, I.pending_h.data(), kH * 4,
                                  cudaMemcpyHostToDevice));
    }
    if (n_max > 0) out_tokens.reserve(size_t(n_max));
    if (out_steps) out_steps->reserve(size_t(n_max));
    int steps_run = 0;
    int flip = 0;
    for (int i = 0; i < n_max; ++i) {
        ConfOut so{};
        if (use_graph) {
            int32_t am = 0;
            I.gd_launch_step(pos0 + i, flip, tok, need_conf, &so, &am);
            if (!need_conf) so.idx = am;
        } else {
            I.run_forward_dev(tok, pos0 + i);
            if (need_conf) {
                I.extract_conf(&so);
                if (want_logits) I.copy_logits_to(I.host_logits_tmp.data());
            } else if (want_logits) {
                I.copy_logits_to(I.host_logits_tmp.data());
                so.idx = Impl::host_argmax(I.host_logits_tmp.data(), I.info.vocab);
            } else {
                int32_t am = 0;
                I.extract_argmax(&am);
                so.idx = am;
            }
        }
        ++steps_run;
        bool pass = true;
        if (opts.p_min > 0.f && !(so.prob >= opts.p_min)) pass = false;
        if (opts.margin_min > 0.f && !(so.margin >= opts.margin_min)) pass = false;
        if (!pass) {
            if (!use_graph) I.finish_step_prof();
            break;  // discard low-confidence token; p_min gating semantics
        }
        out_tokens.push_back(uint32_t(so.idx));
        if (out_steps) {
            M5MtpDraftStep st;
            st.token = uint32_t(so.idx);
            st.prob = so.prob;
            st.margin = so.margin;
            st.top1_logit = so.top1;
            out_steps->push_back(st);
        }
        if (want_logits) {
            const size_t old = out_logits->size();
            out_logits->resize(old + size_t(I.info.vocab));
            std::memcpy(out_logits->data() + old, I.host_logits_tmp.data(),
                        size_t(I.info.vocab) * 4);
        }
        if (use_graph) {
            flip ^= 1;
        } else {
            I.finish_step_prof();
            std::swap(I.d_hin, I.d_hout);
        }
        tok = uint32_t(so.idx);
    }
    if (use_graph && gd_dbg)
        std::fprintf(stderr, "GD_DRAFT pos0=%d steps=%d build_ms=%.3f pend_ms=%.3f total_ms=%.3f\n",
                     pos0, steps_run, gd_build_ms, gd_pend_ms,
                     std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - gd_t0)
                         .count());
    I.draft_pos = pos0 + steps_run;
    I.last_steps = steps_run;
    I.valid_end = std::max(I.valid_end, pos0 + steps_run);
    return int(out_tokens.size());
}

void M5MtpDrafter::forward_one(uint32_t token_id, const float* prev_hidden, int pos,
                               int32_t* argmax_out, std::vector<float>* logits_out,
                               float* hidden_out) {
    auto& I = *impl_;
    if (!I.inited) throw std::runtime_error("M5MtpDrafter not initialized");
    I.check_pos_append(pos, 1);
    MTP_CUDA_CHECK(cudaMemcpy(I.d_hin, prev_hidden, kH * 4, cudaMemcpyHostToDevice));
    I.run_forward_dev(token_id, pos);
    if (logits_out) {
        const size_t old = logits_out->size();
        logits_out->resize(old + size_t(I.info.vocab));
        I.copy_logits_to(logits_out->data() + old);
        if (argmax_out) *argmax_out = Impl::host_argmax(logits_out->data() + old, I.info.vocab);
    } else {
        I.extract_argmax(argmax_out);
    }
    if (hidden_out) {
        MTP_CUDA_CHECK(cudaMemcpy(hidden_out, I.d_hout, kH * 4, cudaMemcpyDeviceToHost));
    }
    I.finish_step_prof();
    I.draft_pos = pos + 1;
    I.last_steps = 1;
    I.valid_end = std::max(I.valid_end, pos + 1);
}

void M5MtpDrafter::accept_drafts(int n_accepted) {
    auto& I = *impl_;
    if (I.verify_rows <= 0) throw std::runtime_error("MTP accept_drafts: no verify rows");
    int idx = n_accepted;
    if (idx < 0) idx = 0;
    if (idx >= I.verify_rows) idx = I.verify_rows - 1;
    std::memcpy(I.pending_h.data(), I.verify_h.data() + size_t(idx) * kH, kH * 4);
    I.draft_pos = I.verify_pos_start + idx + 1;
}

void M5MtpDrafter::set_pending_h(const float* h) {
    std::memcpy(impl_->pending_h.data(), h, kH * 4);
}

const float* M5MtpDrafter::pending_h() const { return impl_->pending_h.data(); }
int M5MtpDrafter::draft_pos() const { return impl_->draft_pos; }
int M5MtpDrafter::last_draft_steps() const { return impl_->last_steps; }

void M5MtpDrafter::rollback_to(int pos) {
    auto& I = *impl_;
    if (pos < 0) pos = 0;
    if (pos > I.valid_end) I.valid_end = pos;
    I.draft_pos = pos;
}

void M5MtpDrafter::get_state(State& s) const {
    const auto& I = *impl_;
    s.pending_h = I.pending_h;
    s.verify_h = I.verify_h;
    s.verify_rows = I.verify_rows;
    s.verify_pos_start = I.verify_pos_start;
    s.draft_pos = I.draft_pos;
    s.valid_end = I.valid_end;
    s.window_start = I.window_start;
}

void M5MtpDrafter::set_state(const State& s) {
    auto& I = *impl_;
    if (int(s.pending_h.size()) != kH) throw std::runtime_error("MTP set_state: bad pending_h size");
    I.pending_h = s.pending_h;
    I.verify_h = s.verify_h;
    I.verify_rows = s.verify_rows;
    I.verify_pos_start = s.verify_pos_start;
    I.draft_pos = s.draft_pos;
    I.valid_end = s.valid_end;
    I.window_start = s.window_start;
    // verify rows live at positions < draft_pos; caches will be overwritten
    // before being attended after rollback.
}

// ---------------------------------------------------------------------------
// MXFP4/GPU self-test (real sidecar rows)
// ---------------------------------------------------------------------------
int m5_mtp_selftest(const std::string& model_path, std::string& report) {
    char buf[512];
    int fails = 0;
    report.clear();
    MtpFile f;
    std::string err;
    if (!parse_gguf_mtp(model_path, f, err)) {
        report = "m5_mtp_selftest: parse failed: " + err + "\n";
        return 1;
    }
    try {
        const MtpTensorRef* up = f.find("blk.40.ffn_up_exps.weight");
        const MtpTensorRef* down = f.find("blk.40.ffn_down_exps.weight");
        const MtpTensorRef* out = f.find("output.weight");
        if (!up || !down || !out) throw std::runtime_error("missing tensors");

        // 1. Dequant bit-exactness on real MXFP4 rows (up: K=768 row 0 of expert 0;
        // down: K=4096 row 17 of expert 123).
        {
            const int64_t K = 768;
            const uint8_t* src = f.data(*up) + 0;
            std::vector<float> ref(static_cast<size_t>(K)), got(static_cast<size_t>(K));
            dequant_row_mxfp4(src, K, ref.data());
            uint8_t* dsrc = nullptr;
            float* ddst = nullptr;
            MTP_CUDA_CHECK(cudaMalloc(&dsrc, mxfp4_row_bytes(K)));
            MTP_CUDA_CHECK(cudaMalloc(&ddst, size_t(K) * 4));
            MTP_CUDA_CHECK(cudaMemcpy(dsrc, src, mxfp4_row_bytes(K), cudaMemcpyHostToDevice));
            mxfp4_dequant_kernel<<<K / 32, 32>>>(dsrc, K / 32, ddst);
            MTP_CUDA_CHECK(cudaMemcpy(got.data(), ddst, size_t(K) * 4, cudaMemcpyDeviceToHost));
            cudaFree(dsrc);
            cudaFree(ddst);
            double maxd = 0.0;
            for (int64_t i = 0; i < K; ++i) maxd = std::max(maxd, double(std::fabs(ref[size_t(i)] - got[size_t(i)])));
            std::snprintf(buf, sizeof(buf), "selftest mxfp4 gpu dequant up[e0,r0] max_abs=%.9g\n", maxd);
            report += buf;
            if (maxd != 0.0) ++fails;
        }
        // 2. GPU MXFP4 GEMV vs CPU reference on real rows (up N=64 rows expert 7;
        // down N=32 rows expert 123).
        auto check_gemv = [&](const char* tag, const uint8_t* w, int64_t K, int64_t N,
                              uint64_t rb) {
            std::vector<float> x(static_cast<size_t>(K));
            for (int64_t i = 0; i < K; ++i)
                x[size_t(i)] = std::sin(0.013f * float(i) + 0.7f) * 1.3f;
            std::vector<float> yref(static_cast<size_t>(N)), ygot(static_cast<size_t>(N));
            matvec_ref_mxfp4(w, K, N, x.data(), yref.data());
            uint8_t* dw = nullptr;
            float *dx = nullptr, *dy = nullptr;
            MTP_CUDA_CHECK(cudaMalloc(&dw, size_t(rb) * size_t(N)));
            MTP_CUDA_CHECK(cudaMalloc(&dx, size_t(K) * 4));
            MTP_CUDA_CHECK(cudaMalloc(&dy, size_t(N) * 4));
            MTP_CUDA_CHECK(cudaMemcpy(dw, w, size_t(rb) * size_t(N), cudaMemcpyHostToDevice));
            MTP_CUDA_CHECK(cudaMemcpy(dx, x.data(), size_t(K) * 4, cudaMemcpyHostToDevice));
            const int blocks = int((N + 7) / 8);
            mxfp4_gemv_kernel<false><<<blocks, 256>>>(dw, K, N, rb, dx, dy, 1.f, 0.f);
            MTP_CUDA_CHECK(cudaMemcpy(ygot.data(), dy, size_t(N) * 4, cudaMemcpyDeviceToHost));
            cudaFree(dw);
            cudaFree(dx);
            cudaFree(dy);
            double maxd = 0.0, rms = 0.0, maxv = 0.0;
            for (int64_t i = 0; i < N; ++i) {
                const double d = std::fabs(double(yref[size_t(i)]) - double(ygot[size_t(i)]));
                maxd = std::max(maxd, d);
                rms += d * d;
                maxv = std::max(maxv, std::fabs(double(yref[size_t(i)])));
            }
            rms = std::sqrt(rms / double(N));
            std::snprintf(buf, sizeof(buf), "selftest mxfp4 gemv %s K=%lld N=%lld max_abs=%.6g rms=%.6g max_val=%.6g\n",
                          tag, (long long)K, (long long)N, maxd, rms, maxv);
            report += buf;
            if (maxd > 1e-4 * std::max(1.0, maxv)) ++fails;
        };
        {
            const uint64_t rb = up->row_bytes;
            const uint64_t eb = up->row_bytes * uint64_t(up->ne1());
            const uint8_t* w = f.data(*up) + 7 * eb;  // expert 7 rows 0..63
            check_gemv("up_exps[e7]", w, 768, 64, rb);
        }
        {
            const uint64_t rb = down->row_bytes;
            const uint64_t eb = down->row_bytes * uint64_t(down->ne1());
            const uint8_t* w = f.data(*down) + 123 * eb;  // expert 123 rows 0..31
            check_gemv("down_exps[e123]", w, 4096, 32, rb);
        }
        // 2b. RMSNorm kernel vs CPU formula (N=3072 and N=768).
        for (int Nn : {3072, 768}) {
            std::vector<float> x(static_cast<size_t>(Nn)), w(static_cast<size_t>(Nn)),
                ref(static_cast<size_t>(Nn)), got(static_cast<size_t>(Nn));
            for (int i = 0; i < Nn; ++i) {
                x[size_t(i)] = std::sin(0.017f * float(i) + 0.3f) * 1.7f;
                w[size_t(i)] = 0.5f + 0.5f * std::cos(0.011f * float(i));
            }
            double ss = 0.0;
            for (int i = 0; i < Nn; ++i) ss += double(x[size_t(i)]) * double(x[size_t(i)]);
            const float inv = 1.0f / std::sqrt(float(ss / double(Nn)) + 1e-5f);
            for (int i = 0; i < Nn; ++i) ref[size_t(i)] = x[size_t(i)] * inv * w[size_t(i)];
            float *dx = nullptr, *dw = nullptr, *dy = nullptr;
            MTP_CUDA_CHECK(cudaMalloc(&dx, size_t(Nn) * 4));
            MTP_CUDA_CHECK(cudaMalloc(&dw, size_t(Nn) * 4));
            MTP_CUDA_CHECK(cudaMalloc(&dy, size_t(Nn) * 4));
            MTP_CUDA_CHECK(cudaMemcpy(dx, x.data(), size_t(Nn) * 4, cudaMemcpyHostToDevice));
            MTP_CUDA_CHECK(cudaMemcpy(dw, w.data(), size_t(Nn) * 4, cudaMemcpyHostToDevice));
            rmsnorm_kernel<<<1, 256>>>(dx, dw, Nn, 1e-5f, dy);
            MTP_CUDA_CHECK(cudaMemcpy(got.data(), dy, size_t(Nn) * 4, cudaMemcpyDeviceToHost));
            cudaFree(dx); cudaFree(dw); cudaFree(dy);
            double md = 0.0;
            for (int i = 0; i < Nn; ++i)
                md = std::max(md, double(std::fabs(ref[size_t(i)] - got[size_t(i)])));
            std::snprintf(buf, sizeof(buf), "selftest rmsnorm N=%d max_abs=%.6g\n", Nn, md);
            report += buf;
            if (md > 1e-5) ++fails;
        }
        // 2c. argmax kernels vs host argmax on 262144 logits (tie lower index).
        {
            const int V = 262144;
            std::vector<float> lg(static_cast<size_t>(V));
            for (int i = 0; i < V; ++i) lg[size_t(i)] = std::sin(0.00037f * float(i)) * 7.f;
            int want = 0;
            float best = lg[0];
            for (int i = 1; i < V; ++i) if (lg[size_t(i)] > best) { best = lg[size_t(i)]; want = i; }
            float *dl = nullptr, *pv = nullptr;
            int32_t *pi = nullptr, *am = nullptr;
            MTP_CUDA_CHECK(cudaMalloc(&dl, size_t(V) * 4));
            MTP_CUDA_CHECK(cudaMalloc(&pv, kArgmaxBlocks * 4));
            MTP_CUDA_CHECK(cudaMalloc(&pi, kArgmaxBlocks * 4));
            MTP_CUDA_CHECK(cudaMalloc(&am, 4));
            MTP_CUDA_CHECK(cudaMemcpy(dl, lg.data(), size_t(V) * 4, cudaMemcpyHostToDevice));
            argmax_part_kernel<<<kArgmaxBlocks, 256>>>(dl, V, pv, pi);
            argmax_merge_kernel<<<1, 256>>>(pv, pi, kArgmaxBlocks, am);
            int got = -1;
            MTP_CUDA_CHECK(cudaMemcpy(&got, am, 4, cudaMemcpyDeviceToHost));
            cudaFree(dl); cudaFree(pv); cudaFree(pi); cudaFree(am);
            std::snprintf(buf, sizeof(buf), "selftest argmax V=%d want=%d got=%d\n", V, want, got);
            report += buf;
            if (want != got) ++fails;
        }
        // 2d. confidence kernels vs host softmax (prob / margin / argmax).
        {
            const int V = 262144;
            std::vector<float> lg(static_cast<size_t>(V));
            for (int i = 0; i < V; ++i)
                lg[size_t(i)] = std::sin(0.00053f * float(i)) * 5.f +
                                ((i % 9973 == 17) ? 4.5f : 0.f) +
                                ((i % 7919 == 3) ? 4.4f : 0.f);
            int am = 0;
            float top1 = lg[0];
            for (int i = 1; i < V; ++i) if (lg[size_t(i)] > top1) { top1 = lg[size_t(i)]; am = i; }
            double sum = 0.0;
            float top2 = -3.402823466e38f;
            for (int i = 0; i < V; ++i) {
                const float v = lg[size_t(i)];
                sum += std::exp(double(v) - double(top1));
                if (i != am && v > top2) top2 = v;
            }
            const float p_ref = float(1.0 / sum);
            const float margin_ref = top1 - top2;
            float *dl = nullptr, *pm = nullptr, *pl = nullptr, *pt1 = nullptr, *pt2 = nullptr;
            int32_t* pi = nullptr;
            ConfOut* dc = nullptr;
            MTP_CUDA_CHECK(cudaMalloc(&dl, size_t(V) * 4));
            MTP_CUDA_CHECK(cudaMalloc(&pm, kArgmaxBlocks * 4));
            MTP_CUDA_CHECK(cudaMalloc(&pl, kArgmaxBlocks * 4));
            MTP_CUDA_CHECK(cudaMalloc(&pt1, kArgmaxBlocks * 4));
            MTP_CUDA_CHECK(cudaMalloc(&pt2, kArgmaxBlocks * 4));
            MTP_CUDA_CHECK(cudaMalloc(&pi, kArgmaxBlocks * 4));
            MTP_CUDA_CHECK(cudaMalloc(&dc, sizeof(ConfOut)));
            MTP_CUDA_CHECK(cudaMemcpy(dl, lg.data(), size_t(V) * 4, cudaMemcpyHostToDevice));
            conf_part_kernel<<<kArgmaxBlocks, 256>>>(dl, V, pm, pl, pt1, pt2, pi);
            conf_merge_kernel<<<1, 256>>>(pm, pl, pt1, pt2, pi, kArgmaxBlocks, dc);
            ConfOut got{};
            MTP_CUDA_CHECK(cudaMemcpy(&got, dc, sizeof(ConfOut), cudaMemcpyDeviceToHost));
            cudaFree(dl); cudaFree(pm); cudaFree(pl); cudaFree(pt1); cudaFree(pt2);
            cudaFree(pi); cudaFree(dc);
            const double perr = std::fabs(double(got.prob) - double(p_ref));
            const double merr = std::fabs(double(got.margin) - double(margin_ref));
            std::snprintf(buf, sizeof(buf),
                          "selftest conf V=%d idx=%d/%d prob=%.7g/%.7g margin=%.5g/%.5g err=%.3g/%.3g\n",
                          V, got.idx, am, got.prob, p_ref, got.margin, margin_ref, perr, merr);
            report += buf;
            if (got.idx != am || perr > 2e-5 || merr > 2e-3) ++fails;
        }
        // 3. Q8_0 GPU GEMV vs CPU reference on output head rows 0..63.
        {
            const int64_t K = 3072, N = 64;
            const uint8_t* w = f.data(*out);
            const uint64_t rb = out->row_bytes;
            std::vector<float> x(static_cast<size_t>(K)), ref(static_cast<size_t>(N)), got(static_cast<size_t>(N));
            for (int64_t i = 0; i < K; ++i)
                x[size_t(i)] = std::cos(0.011f * float(i) + 0.2f) * 1.1f;
            for (int64_t r = 0; r < N; ++r) {
                std::vector<float> wrow(static_cast<size_t>(K));
                decode_q8_0_host(w + size_t(r) * rb, K, wrow.data());
                double acc = 0.0;
                for (int64_t i = 0; i < K; ++i) acc += double(wrow[size_t(i)]) * x[size_t(i)];
                ref[size_t(r)] = float(acc);
            }
            uint8_t* dw = nullptr;
            float *dx = nullptr, *dy = nullptr;
            MTP_CUDA_CHECK(cudaMalloc(&dw, size_t(rb) * N));
            MTP_CUDA_CHECK(cudaMalloc(&dx, size_t(K) * 4));
            MTP_CUDA_CHECK(cudaMalloc(&dy, size_t(N) * 4));
            MTP_CUDA_CHECK(cudaMemcpy(dw, w, size_t(rb) * N, cudaMemcpyHostToDevice));
            MTP_CUDA_CHECK(cudaMemcpy(dx, x.data(), size_t(K) * 4, cudaMemcpyHostToDevice));
            q8_0_gemv_kernel<1, false><<<(N + 7) / 8, 256>>>(dw, K, N, rb, dx, dy, 1, 1.f, 0.f);
            MTP_CUDA_CHECK(cudaMemcpy(got.data(), dy, size_t(N) * 4, cudaMemcpyDeviceToHost));
            cudaFree(dw); cudaFree(dx); cudaFree(dy);
            double maxd = 0.0;
            for (int64_t r = 0; r < N; ++r) maxd = std::max(maxd, double(std::fabs(ref[size_t(r)] - got[size_t(r)])));
            std::snprintf(buf, sizeof(buf), "selftest q8_0 gemv output[0..63] max_abs=%.6g\n", maxd);
            report += buf;
            if (maxd > 1e-3) ++fails;

            // Repacked output-head kernel on rows 0..63.
            {
                const int64_t nbt = K / 32;
                std::vector<uint8_t> hqs(static_cast<size_t>(N) * static_cast<size_t>(K));
                std::vector<uint16_t> hsc(static_cast<size_t>(N) * static_cast<size_t>(nbt));
                for (int64_t r = 0; r < N; ++r) {
                    const uint8_t* sr = w + size_t(r) * rb;
                    for (int64_t b = 0; b < nbt; ++b) {
                        uint16_t h;
                        std::memcpy(&h, sr + size_t(b) * 34, 2);
                        hsc[size_t(r) * size_t(nbt) + size_t(b)] = h;
                        std::memcpy(&hqs[size_t(r) * size_t(K) + size_t(b) * 32],
                                    sr + size_t(b) * 34 + 2, 32);
                    }
                }
                uint8_t* dq = nullptr;
                uint16_t* ds = nullptr;
                MTP_CUDA_CHECK(cudaMalloc(&dq, hqs.size()));
                MTP_CUDA_CHECK(cudaMalloc(&ds, hsc.size() * 2));
                MTP_CUDA_CHECK(cudaMemcpy(dq, hqs.data(), hqs.size(), cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMemcpy(ds, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMalloc(&dx, size_t(K) * 4));
                MTP_CUDA_CHECK(cudaMalloc(&dy, size_t(N) * 4));
                MTP_CUDA_CHECK(cudaMemcpy(dx, x.data(), size_t(K) * 4, cudaMemcpyHostToDevice));
                q8_0_repacked_gemv_kernel<false><<<(N + 7) / 8, 256>>>(dq, ds, K, N, dx, dy, 1.f, 0.f);
                MTP_CUDA_CHECK(cudaMemcpy(got.data(), dy, size_t(N) * 4, cudaMemcpyDeviceToHost));
                cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(dy);
                double maxd2 = 0.0;
                for (int64_t r = 0; r < N; ++r)
                    maxd2 = std::max(maxd2, double(std::fabs(ref[size_t(r)] - got[size_t(r)])));
                std::snprintf(buf, sizeof(buf), "selftest q8_0 repacked head[0..63] max_abs=%.6g\n",
                              maxd2);
                report += buf;
                if (maxd2 > 1e-3) ++fails;
            }

            // Q4_0 draft head derived from real output rows (N=64): CPU
            // quantize (standard Q4_0 formula) + dequant-dot vs GPU head kernel.
            {
                const int64_t nbt = K / 32;
                std::vector<uint8_t> hqs(static_cast<size_t>(N) * static_cast<size_t>(K / 2));
                std::vector<uint16_t> hsc(static_cast<size_t>(N) * static_cast<size_t>(nbt));
                std::vector<float> ref4(static_cast<size_t>(N), 0.f);
                float blockx[32], blockq[32];
                for (int64_t r = 0; r < N; ++r) {
                    const uint8_t* sr = w + size_t(r) * rb;
                    double acc = 0.0;
                    for (int64_t b = 0; b < nbt; ++b) {
                        const uint8_t* blk = sr + size_t(b) * 34;
                        const float d8 = fp16_to_f32(ld_u16(blk));
                        const int8_t* q8 = reinterpret_cast<const int8_t*>(blk + 2);
                        for (int j = 0; j < 32; ++j) blockx[j] = d8 * float(q8[j]);
                        uint8_t* dst = &hqs[size_t(r) * size_t(K / 2) + size_t(b) * 16];
                        const uint16_t db = quantize_q4_0_block(blockx, dst);
                        hsc[size_t(r) * size_t(nbt) + size_t(b)] = db;
                        dequant_q4_0_block(db, dst, blockq);
                        for (int j = 0; j < 32; ++j)
                            acc += double(blockq[j]) * double(x[size_t(b * 32 + j)]);
                    }
                    ref4[size_t(r)] = float(acc);
                }
                uint8_t* dq = nullptr;
                uint16_t* ds = nullptr;
                MTP_CUDA_CHECK(cudaMalloc(&dq, hqs.size()));
                MTP_CUDA_CHECK(cudaMalloc(&ds, hsc.size() * 2));
                MTP_CUDA_CHECK(cudaMemcpy(dq, hqs.data(), hqs.size(), cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMemcpy(ds, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMalloc(&dx, size_t(K) * 4));
                MTP_CUDA_CHECK(cudaMalloc(&dy, size_t(N) * 4));
                MTP_CUDA_CHECK(cudaMemcpy(dx, x.data(), size_t(K) * 4, cudaMemcpyHostToDevice));
                q4_0_head_gemv_kernel<<<(N + 7) / 8, 256>>>(dq, ds, K, N, dx, dy, 1.f, 0.f);
                MTP_CUDA_CHECK(cudaMemcpy(got.data(), dy, size_t(N) * 4, cudaMemcpyDeviceToHost));
                cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(dy);
                double maxd4 = 0.0;
                for (int64_t r = 0; r < N; ++r)
                    maxd4 = std::max(maxd4, double(std::fabs(ref4[size_t(r)] - got[size_t(r)])));
                std::snprintf(buf, sizeof(buf), "selftest q4_0 head rows[0..63] max_abs=%.6g\n", maxd4);
                report += buf;
                if (maxd4 > 1e-3) ++fails;

                // Multi-row (R=4) Q4_0 head kernel on same rows.
                MTP_CUDA_CHECK(cudaMalloc(&dq, hqs.size()));
                MTP_CUDA_CHECK(cudaMalloc(&ds, hsc.size() * 2));
                MTP_CUDA_CHECK(cudaMemcpy(dq, hqs.data(), hqs.size(), cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMemcpy(ds, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMalloc(&dx, size_t(K) * 4));
                MTP_CUDA_CHECK(cudaMalloc(&dy, size_t(N) * 4));
                MTP_CUDA_CHECK(cudaMemcpy(dx, x.data(), size_t(K) * 4, cudaMemcpyHostToDevice));
                {
                    constexpr int R = 4;
                    const int blocks_r = int((N + 8 * R - 1) / (8 * R));
                    q4_0_head_gemv_r_kernel<R><<<blocks_r, 256>>>(dq, ds, K, N, dx, dy, 1.f, 0.f);
                }
                MTP_CUDA_CHECK(cudaMemcpy(got.data(), dy, size_t(N) * 4, cudaMemcpyDeviceToHost));
                cudaFree(dq); cudaFree(ds); cudaFree(dx); cudaFree(dy);
                double maxd4r = 0.0;
                for (int64_t r = 0; r < N; ++r)
                    maxd4r = std::max(maxd4r, double(std::fabs(ref4[size_t(r)] - got[size_t(r)])));
                std::snprintf(buf, sizeof(buf), "selftest q4_0 head R4 rows[0..63] max_abs=%.6g\n", maxd4r);
                report += buf;
                if (maxd4r > 1e-3) ++fails;
            }

            // GPU Q4_0 quantization from raw Q8 vs host quantizer on 8 real rows.
            {
                const int64_t Nq = 8, nbt = K / 32;
                const uint64_t raw_bytes = size_t(Nq) * size_t(rb);
                uint8_t* draw = nullptr;
                uint8_t* dqs = nullptr;
                uint16_t* dsc = nullptr;
                MTP_CUDA_CHECK(cudaMalloc(&draw, raw_bytes));
                MTP_CUDA_CHECK(cudaMalloc(&dqs, size_t(Nq) * size_t(K / 2)));
                MTP_CUDA_CHECK(cudaMalloc(&dsc, size_t(Nq) * size_t(nbt) * 2));
                MTP_CUDA_CHECK(cudaMemcpy(draw, w, raw_bytes, cudaMemcpyHostToDevice));
                q4_0_from_q8_kernel<<<int(Nq * nbt), 32>>>(draw, nbt, 0, dqs, dsc);
                std::vector<uint8_t> gqs(size_t(Nq) * size_t(K / 2));
                std::vector<uint16_t> gsc(size_t(Nq) * size_t(nbt));
                MTP_CUDA_CHECK(cudaMemcpy(gqs.data(), dqs, gqs.size(), cudaMemcpyDeviceToHost));
                MTP_CUDA_CHECK(cudaMemcpy(gsc.data(), dsc, gsc.size() * 2, cudaMemcpyDeviceToHost));
                cudaFree(draw); cudaFree(dqs); cudaFree(dsc);
                double maxv = 0.0;
                float bx[32];
                for (int64_t r = 0; r < Nq; ++r) {
                    const uint8_t* sr = w + size_t(r) * rb;
                    for (int64_t b = 0; b < nbt; ++b) {
                        const uint8_t* blk = sr + size_t(b) * 34;
                        const float d8 = fp16_to_f32(ld_u16(blk));
                        const int8_t* q8 = reinterpret_cast<const int8_t*>(blk + 2);
                        for (int j = 0; j < 32; ++j) bx[j] = d8 * float(q8[j]);
                        uint8_t hq[16];
                        const uint16_t hd = quantize_q4_0_block(bx, hq);
                        const uint8_t* gq = &gqs[size_t(r) * size_t(K / 2) + size_t(b) * 16];
                        const uint16_t gd = gsc[size_t(r) * size_t(nbt) + size_t(b)];
                        float hd_f[32], gd_f[32];
                        dequant_q4_0_block(hd, hq, hd_f);
                        dequant_q4_0_block(gd, gq, gd_f);
                        for (int j = 0; j < 32; ++j) {
                            maxv = std::max(maxv, double(std::fabs(hd_f[j] - gd_f[j])));
                        }
                    }
                }
                std::snprintf(buf, sizeof(buf),
                              "selftest q4_0 gpu_quant_vs_host 8 rows max_abs=%.6g\n", maxv);
                report += buf;
                if (maxv > 2e-2) ++fails;
            }

            // Repacked batched Q8 kernel on real eh_proj rows (M=3, K=6144).
            {
                const MtpTensorRef* eh = f.find("blk.40.nextn.eh_proj.weight");
                const int64_t Ke = 6144, Ne = 16, M = 3, nbe = Ke / 32;
                const uint64_t rbe = eh->row_bytes;
                std::vector<uint8_t> hqs(size_t(Ne) * size_t(Ke));
                std::vector<uint16_t> hsc(size_t(Ne) * size_t(nbe));
                for (int64_t r = 0; r < Ne; ++r) {
                    const uint8_t* sr = f.data(*eh) + size_t(r) * rbe;
                    for (int64_t b = 0; b < nbe; ++b) {
                        uint16_t h;
                        std::memcpy(&h, sr + size_t(b) * 34, 2);
                        hsc[size_t(r) * size_t(nbe) + size_t(b)] = h;
                        std::memcpy(&hqs[size_t(r) * size_t(Ke) + size_t(b) * 32],
                                    sr + size_t(b) * 34 + 2, 32);
                    }
                }
                std::vector<float> xb(size_t(M) * size_t(Ke)), yb(size_t(M) * size_t(Ne));
                for (int t = 0; t < M; ++t)
                    for (int64_t i = 0; i < Ke; ++i)
                        xb[size_t(t) * size_t(Ke) + size_t(i)] =
                            std::sin(0.007f * float(i) + 0.4f * float(t)) * 1.2f;
                std::vector<float> yref(size_t(M) * size_t(Ne), 0.f);
                for (int t = 0; t < M; ++t) {
                    for (int64_t r = 0; r < Ne; ++r) {
                        const uint8_t* sr = f.data(*eh) + size_t(r) * rbe;
                        double acc = 0.0;
                        float bq[32];
                        for (int64_t b = 0; b < nbe; ++b) {
                            const uint8_t* blk = sr + size_t(b) * 34;
                            const float d8 = fp16_to_f32(ld_u16(blk));
                            const int8_t* q8 = reinterpret_cast<const int8_t*>(blk + 2);
                            for (int j = 0; j < 32; ++j) bq[j] = d8 * float(q8[j]);
                            for (int j = 0; j < 32; ++j)
                                acc += double(bq[j]) * xb[size_t(t) * size_t(Ke) + size_t(b * 32 + j)];
                        }
                        yref[size_t(t) * size_t(Ne) + size_t(r)] = float(acc);
                    }
                }
                uint8_t* dq = nullptr;
                uint16_t* ds = nullptr;
                float *dxb = nullptr, *dyb = nullptr;
                MTP_CUDA_CHECK(cudaMalloc(&dq, hqs.size()));
                MTP_CUDA_CHECK(cudaMalloc(&ds, hsc.size() * 2));
                MTP_CUDA_CHECK(cudaMalloc(&dxb, xb.size() * 4));
                MTP_CUDA_CHECK(cudaMalloc(&dyb, yb.size() * 4));
                MTP_CUDA_CHECK(cudaMemcpy(dq, hqs.data(), hqs.size(), cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMemcpy(ds, hsc.data(), hsc.size() * 2, cudaMemcpyHostToDevice));
                MTP_CUDA_CHECK(cudaMemcpy(dxb, xb.data(), xb.size() * 4, cudaMemcpyHostToDevice));
                q8_0_repacked_batch_kernel<4, false><<<(Ne + 7) / 8, 256>>>(dq, ds, Ke, Ne, dxb, dyb,
                                                                           M, 1.f, 0.f);
                MTP_CUDA_CHECK(cudaMemcpy(yb.data(), dyb, yb.size() * 4, cudaMemcpyDeviceToHost));
                cudaFree(dq); cudaFree(ds); cudaFree(dxb); cudaFree(dyb);
                double maxdb = 0.0;
                for (size_t i = 0; i < yb.size(); ++i)
                    maxdb = std::max(maxdb, double(std::fabs(yref[i] - yb[i])));
                std::snprintf(buf, sizeof(buf), "selftest q8_0 repacked batch K=6144 M=3 max_abs=%.6g\n",
                              maxdb);
                report += buf;
                if (maxdb > 1e-3) ++fails;
            }
        }
    } catch (const std::exception& e) {
        report += std::string("m5_mtp_selftest exception: ") + e.what() + "\n";
        ++fails;
    }
    return fails;
}

int M5MtpDrafter::selftest(std::string& report) const {
    return impl_->inited ? m5_mtp_selftest(impl_->file.path, report) : 1;
}

}  // namespace mtp
}  // namespace m5
