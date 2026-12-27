// Phase 8V: dual-format Qwen4 vision tower weight loader (mmproj GGUF + EXL3).
#include "vision/vision_model.h"

#include "common/half.h"
#include "format/dense_pack_host.h"
#include "format/gguf_loader.h"
#include "format/safetensors.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace q4::vision {

namespace {

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

float f16_to_f32(uint16_t h) { return q4::half_to_float(h); }

uint16_t rd_ptr_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

float bf16_bits_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ---------------------------------------------------------------------------
// EXL3 K=6 (vision_bits = 6) matrix decode: full dense weight
//   M = diag(svh) * H_O * W_hat * H_I * diag(suh)      (FP32, normalized H128)
// same arithmetic as reconstruct_exl3_matrix in qwen4_model.cpp.
// ---------------------------------------------------------------------------

struct Exl3Tables {
    int rmap[256], cmap[256], w0[256], w1[256], sh[256];
    const float* lut = nullptr;
};

const Exl3Tables& exl3_tables() {
    static const Exl3Tables t = [] {
        Exl3Tables t{};
        t.lut = q4::mul1_codebook_float().data();
        for (int p = 0; p < 256; ++p) {
            const int ti = p >> 3, j = p & 7;
            t.rmap[p] = 2 * (ti & 3) + (j & 1) + 8 * ((j >> 1) & 1);
            t.cmap[p] = (ti >> 2) + 8 * ((j >> 2) & 1);
            const int W = 48;
            const int b1 = (p + 1) * 6 + 256 * 6;
            const int q1 = (b1 - 1) >> 5;
            const int q0 = (b1 - 16) >> 5;
            t.w1[p] = q1 % W;
            t.w0[p] = q0 % W;
            t.sh[p] = (q1 + 1) * 32 - b1;
        }
        return t;
    }();
    return t;
}

// trellis: uint16 words [I/16][O/16][96]; suh [I] f16 bits; svh [O] f16 bits.
void decode_exl3_k6(const uint8_t* trellis, const uint16_t* suh, const uint16_t* svh,
                    int O, int I, float* out) {
    if ((O % 128) != 0 || (I % 128) != 0) throw std::runtime_error("EXL3 vision matrix dims not /128");
    const Exl3Tables& tb = exl3_tables();
    const int TO = O / 16;
    const int ob_n = O / 128, ib_n = I / 128;
    const int nblocks = ob_n * ib_n;
    std::vector<float> suh_f(size_t(I), 0.0f);
    std::vector<float> svh_f(size_t(O), 0.0f);
    for (int i = 0; i < I; ++i) suh_f[size_t(i)] = f16_to_f32(suh[i]);
    for (int o = 0; o < O; ++o) svh_f[size_t(o)] = f16_to_f32(svh[o]);

    auto run_block = [&](int blk, std::vector<float>& A, std::vector<float>& T) {
        const int ob = blk / ib_n;
        const int ib = blk % ib_n;
        for (int ot = 0; ot < 8; ++ot) {
            const int tb_idx = ob * 8 + ot;
            for (int it = 0; it < 8; ++it) {
                const int ta = ib * 8 + it;
                const uint8_t* tile = trellis + (size_t(ta) * TO + tb_idx) * 96 * 2;
                uint32_t w[48];
                for (int q = 0; q < 48; ++q) {
                    w[q] = uint32_t(rd_ptr_u16(tile + 4 * q)) |
                           (uint32_t(rd_ptr_u16(tile + 4 * q + 2)) << 16);
                }
                const int out_base = ot * 16, in_base = it * 16;
                for (int p = 0; p < 256; ++p) {
                    const uint64_t ab = (uint64_t(w[tb.w0[p]]) << 32) | uint64_t(w[tb.w1[p]]);
                    const uint32_t st = uint32_t((ab >> tb.sh[p]) & 0xFFFFu);
                    A[(out_base + tb.cmap[p]) * 128 + (in_base + tb.rmap[p])] = tb.lut[st];
                }
            }
        }
        const float* suhf = suh_f.data() + ib * 128;
        for (int o = 0; o < 128; ++o) {
            float* row = A.data() + o * 128;
            q4::dense_pack_fwht128_host(row);
            for (int i = 0; i < 128; ++i) row[i] *= suhf[i];
        }
        for (int o = 0; o < 128; ++o) {
            const float* row = A.data() + o * 128;
            for (int i = 0; i < 128; ++i) T[i * 128 + o] = row[i];
        }
        const float* svhf = svh_f.data() + ob * 128;
        for (int i = 0; i < 128; ++i) {
            float* row = T.data() + i * 128;
            q4::dense_pack_fwht128_host(row);
            const int o_base = ob * 128;
            const int i_col = ib * 128 + i;
            for (int o = 0; o < 128; ++o) {
                out[size_t(o_base + o) * I + i_col] = row[o] * svhf[o];
            }
        }
    };

    const unsigned hw = std::thread::hardware_concurrency();
    const int nthreads = std::max(1, std::min<int>(int(hw ? hw : 4), 12));
    if (nthreads <= 1 || nblocks < 4) {
        std::vector<float> A(128 * 128), T(128 * 128);
        for (int b = 0; b < nblocks; ++b) run_block(b, A, T);
        return;
    }
    std::atomic<int> next{0};
    std::vector<std::thread> pool;
    pool.reserve(size_t(nthreads));
    for (int ti = 0; ti < nthreads; ++ti) {
        pool.emplace_back([&]() {
            std::vector<float> A(128 * 128), T(128 * 128);
            for (;;) {
                const int b = next.fetch_add(1);
                if (b >= nblocks) break;
                run_block(b, A, T);
            }
        });
    }
    for (auto& th : pool) th.join();
}

// ---------------------------------------------------------------------------
// Shared impl
// ---------------------------------------------------------------------------

struct TensorRefExl3 {
    const uint8_t* trellis = nullptr;
    const uint16_t* suh = nullptr;
    const uint16_t* svh = nullptr;
    int O = 0, I = 0;
};

}  // namespace

struct VisionWeights::Impl {
    VisionGeometry geom;
    Source source = Source::None;
    std::string source_path;

    // GGUF
    std::unique_ptr<GgufFile> gguf;
    // EXL3
    std::unique_ptr<SafetensorsCollection> st;
    mutable std::mutex mu;

    // Owned small vectors (both loaders use owned FP32 copies).
    std::vector<float> patch_w;    // [E][3*ps*ps]
    std::vector<float> patch_b;    // [E]
    std::vector<float> pos_embed;  // [pos_count][E]
    std::vector<std::array<std::vector<float>, 2>> ln1, ln2;  // w,b per layer
    std::vector<std::array<std::vector<float>, 2>> norm;      // per layer (norm1=0 norm2=1) flattened
    std::vector<float> qkv_b_all;   // L * 3E
    std::vector<float> o_b_all;     // L * E
    std::vector<float> fc1_b_all;   // L * F
    std::vector<float> fc2_b_all;   // L * E
    std::vector<float> post_ln_w, post_ln_b;
    std::vector<float> mm_fc1_b, mm_fc2_b;
    std::vector<float> owned_mats;  // GGUF F16/F32-quant decoded matrices
    std::vector<size_t> owned_off;

    // Direct GGUF matrix pointers (bf16 or f32 into mmap) or decoded F32.
    std::vector<HostMatrix> qkv_m, o_m, fc1_m, fc2_m;
    HostMatrix mm_fc1_m, mm_fc2_m;

    // EXL3 tensor refs (mgmt of lazily decoded host cache).
    std::vector<TensorRefExl3> ex_q, ex_k, ex_v, ex_o, ex_fc1, ex_fc2;
    TensorRefExl3 ex_mm1, ex_mm2;
    std::vector<std::unique_ptr<float[]>> ex_cache;
    std::vector<size_t> ex_cache_bytes;

    float* alloc_owned(size_t n) {
        const size_t off = owned_mats.size();
        owned_mats.resize(off + n);
        owned_off.push_back(off);
        return owned_mats.data() + off;
    }
    float* alloc_ex(size_t n) {
        float* p = new float[n];
        ex_cache.emplace_back(p);
        ex_cache_bytes.push_back(n * sizeof(float));
        return p;
    }

    // ---- GGUF helpers ----
    const GgufTensorRef* gt(const std::string& name, std::string& err) const {
        const GgufTensorRef* t = gguf->find(name);
        if (!t) err = "mmproj: missing tensor " + name;
        return t;
    }
    bool gvec_f32(const std::string& name, int n, std::vector<float>& dst, std::string& err) {
        const GgufTensorRef* t = gt(name, err);
        if (!t) return false;
        if (t->numel() != uint64_t(n)) {
            err = fmt("mmproj: tensor %s has %llu elements, expected %d", name.c_str(),
                      (unsigned long long)t->numel(), n);
            return false;
        }
        dst.resize(size_t(n));
        if (t->type == GGUF_TYPE_F32) {
            std::memcpy(dst.data(), t->data, size_t(n) * sizeof(float));
            return true;
        }
        try {
            q4::gguf_dequant_row(t->type, t->data, n, dst.data());
        } catch (const std::exception& e) {
            err = fmt("mmproj: %s: %s", name.c_str(), e.what());
            return false;
        }
        return true;
    }
    // Loads a 2D [O][I] matrix into `out`: BF16 raw stays zero-copy in mmap;
    // F16/F32/other decode into an owned FP32 buffer.
    bool gmat(const std::string& name, int O, int I, HostMatrix& out, std::string& err) {
        const GgufTensorRef* t = gt(name, err);
        if (!t) return false;
        if (t->dims.size() != 2 || t->dims[0] != uint64_t(I) || t->dims[1] != uint64_t(O)) {
            err = fmt("mmproj: tensor %s shape mismatch (want [O=%d, I=%d])", name.c_str(), O, I);
            return false;
        }
        out = HostMatrix{};
        out.O = O;
        out.I = I;
        if (t->type == GGUF_TYPE_BF16) {
            out.bf16 = reinterpret_cast<const uint16_t*>(t->data);
            return true;
        }
        float* buf = alloc_owned(size_t(O) * size_t(I));
        if (t->type == GGUF_TYPE_F32) {
            std::memcpy(buf, t->data, size_t(O) * size_t(I) * sizeof(float));
        } else {
            try {
                for (int o = 0; o < O; ++o) {
                    q4::gguf_dequant_row(t->type, t->data + uint64_t(o) * t->row_bytes, I,
                                         buf + size_t(o) * size_t(I));
                }
            } catch (const std::exception& e) {
                err = fmt("mmproj: %s: %s", name.c_str(), e.what());
                return false;
            }
        }
        out.f32 = buf;
        return true;
    }

    // ---- EXL3 helpers ----
    bool ex_matrix(const std::string& prefix, TensorRefExl3& out, int& O_out, int& I_out,
                   std::string& err) const {
        const std::string tn = prefix + ".trellis";
        const TensorView* tr = st->find(tn);
        if (!tr) {
            err = "EXL3 vision: missing tensor " + tn;
            return false;
        }
        const TensorView* su = st->find(prefix + ".suh");
        const TensorView* sv = st->find(prefix + ".svh");
        if (!su || !sv) {
            err = "EXL3 vision: missing suh/svh for " + prefix;
            return false;
        }
        if (tr->shape.size() != 3 || tr->shape[2] != 96) {
            err = "EXL3 vision: unexpected trellis shape for " + prefix;
            return false;
        }
        const int I = int(tr->shape[0]) * 16;
        const int O = int(tr->shape[1]) * 16;
        O_out = O;
        I_out = I;
        if (su->shape.size() != 1 || su->shape[0] != I || sv->shape.size() != 1 ||
            sv->shape[0] != O) {
            err = "EXL3 vision: suh/svh shape mismatch for " + prefix;
            return false;
        }
        out.trellis = tr->data;
        out.suh = reinterpret_cast<const uint16_t*>(su->data);
        out.svh = reinterpret_cast<const uint16_t*>(sv->data);
        out.O = O;
        out.I = I;
        return true;
    }

    bool ex_vec_f16(const std::string& name, int n, std::vector<float>& dst, std::string& err) const {
        const TensorView* t = st->find(name);
        if (!t) {
            err = "EXL3 vision: missing tensor " + name;
            return false;
        }
        if (t->shape.size() != 1 || t->shape[0] != n) {
            err = fmt("EXL3 vision: %s shape mismatch", name.c_str());
            return false;
        }
        dst.resize(size_t(n));
        if (t->dtype == "F16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data);
            for (int i = 0; i < n; ++i) dst[size_t(i)] = f16_to_f32(src[i]);
        } else if (t->dtype == "BF16") {
            const uint16_t* src = reinterpret_cast<const uint16_t*>(t->data);
            for (int i = 0; i < n; ++i) dst[size_t(i)] = bf16_bits_to_f32(src[i]);
        } else if (t->dtype == "F32") {
            std::memcpy(dst.data(), t->data, size_t(n) * sizeof(float));
        } else {
            err = fmt("EXL3 vision: %s unsupported dtype %s", name.c_str(), t->dtype.c_str());
            return false;
        }
        return true;
    }
};

VisionWeights::VisionWeights() : impl_(std::make_unique<Impl>()) {}
VisionWeights::~VisionWeights() = default;
VisionWeights::VisionWeights(VisionWeights&&) noexcept = default;
VisionWeights& VisionWeights::operator=(VisionWeights&&) noexcept = default;

const VisionGeometry& VisionWeights::geom() const { return impl_->geom; }
VisionWeights::Source VisionWeights::source() const { return impl_->source; }
const std::string& VisionWeights::source_path() const { return impl_->source_path; }
const float* VisionWeights::patch_w() const { return impl_->patch_w.data(); }
const float* VisionWeights::patch_b() const { return impl_->patch_b.data(); }
const float* VisionWeights::pos_embed() const { return impl_->pos_embed.data(); }

size_t VisionWeights::host_cache_bytes() const {
    size_t b = impl_->owned_mats.size() * sizeof(float) + impl_->patch_w.size() * sizeof(float) +
               impl_->pos_embed.size() * sizeof(float);
    for (size_t v : impl_->ex_cache_bytes) b += v;
    return b;
}

// ---------------------------------------------------------------------------
// GGUF mmproj loader
// ---------------------------------------------------------------------------

bool VisionWeights::load_mmproj(const std::string& path, VisionWeights& out, std::string& err) {
    auto impl = std::make_unique<Impl>();
    impl->source = Source::MmprojGGUF;
    impl->source_path = path;
    impl->gguf = std::make_unique<GgufFile>();
    if (!impl->gguf->open(path, err)) {
        err = "mmproj open failed: " + err;
        return false;
    }
    GgufFile& f = *impl->gguf;
    std::string arch;
    if (f.get_string("general.architecture", arch) && arch != "clip") {
        err = "mmproj: general.architecture is not clip";
        return false;
    }
    uint64_t has_vision = 0;
    if (!f.get_u64("clip.has_vision_encoder", has_vision) || !has_vision) {
        err = "mmproj: clip.has_vision_encoder is not true";
        return false;
    }
    std::string proj;
    if (!f.get_string("clip.projector_type", proj) || proj != "qwen3vl_merger") {
        err = "mmproj: projector is not qwen3vl_merger";
        return false;
    }
    auto need_u = [&](const char* key, uint64_t want) -> bool {
        uint64_t v = 0;
        if (!f.get_u64(key, v)) {
            err = std::string("mmproj: missing key ") + key;
            return false;
        }
        if (v != want) {
            err = fmt("mmproj: key %s = %llu, expected %llu", key, (unsigned long long)v,
                      (unsigned long long)want);
            return false;
        }
        return true;
    };
    const VisionGeometry& g = impl->geom;
    if (!need_u("clip.vision.embedding_length", g.hidden_size) ||
        !need_u("clip.vision.attention.head_count", g.num_heads) ||
        !need_u("clip.vision.feed_forward_length", g.intermediate_size) ||
        !need_u("clip.vision.block_count", g.depth) ||
        !need_u("clip.vision.projection_dim", g.out_hidden) ||
        !need_u("clip.vision.patch_size", g.patch_size) ||
        !need_u("clip.vision.spatial_merge_size", g.spatial_merge) ||
        !need_u("clip.vision.image_size", 768)) {
        return false;
    }
    double eps = 0.0;
    if (!f.get_f64("clip.vision.attention.layer_norm_epsilon", eps) ||
        std::fabs(eps - 1e-6) > 1e-12) {
        err = "mmproj: unexpected layernorm epsilon";
        return false;
    }
    std::vector<int64_t> deepstack;
    if (f.get_i64_array("clip.vision.is_deepstack_layers", deepstack)) {
        for (int64_t v : deepstack) {
            if (v != 0) {
                err = "mmproj: deepstack vision layers are not supported by Qwen4";
                return false;
            }
        }
    }
    std::vector<double> mean, stdv;
    // image_mean/std may be float or double arrays; parse as f64 via KV bytes.
    uint64_t nmean = 0;
    (void)nmean;

    const int E = g.hidden_size, L = g.depth, F = g.intermediate_size;
    const int K = g.in_channels * g.patch_size * g.patch_size;  // 768
    const int M4E = 4 * E;

    // ---- patch embedding: two temporal Conv2D slices combined ----
    const GgufTensorRef* pw0 = impl->gt("v.patch_embd.weight", err);
    if (!pw0) return false;
    const GgufTensorRef* pw1 = impl->gt("v.patch_embd.weight.1", err);
    if (!pw1) return false;
    auto load_patch_slice = [&](const GgufTensorRef* t, std::vector<float>& dst) -> bool {
        if (t->numel() != uint64_t(E) * uint64_t(K)) {
            err = "mmproj: v.patch_embd shape mismatch";
            return false;
        }
        dst.resize(size_t(E) * size_t(K));
        const uint64_t stride = q4::gguf_row_bytes(t->type, K);
        if (stride == 0) {
            err = "mmproj: patch_embd unsupported type";
            return false;
        }
        for (int e = 0; e < E; ++e) {
            try {
                q4::gguf_dequant_row(t->type, t->data + uint64_t(e) * stride, K,
                                     dst.data() + size_t(e) * size_t(K));
            } catch (const std::exception& ex) {
                err = std::string("mmproj: patch_embd: ") + ex.what();
                return false;
            }
        }
        return true;
    };
    std::vector<float> p0, p1;
    if (!load_patch_slice(pw0, p0) || !load_patch_slice(pw1, p1)) return false;
    impl->patch_w.resize(size_t(E) * size_t(K));
    for (size_t i = 0; i < impl->patch_w.size(); ++i) impl->patch_w[i] = p0[i] + p1[i];
    if (!impl->gvec_f32("v.patch_embd.bias", E, impl->patch_b, err)) return false;

    // ---- position embeddings (F32 in the BF16 mmproj) ----
    {
        const GgufTensorRef* t = impl->gt("v.position_embd.weight", err);
        if (!t) return false;
        if (t->numel() != uint64_t(g.pos_count) * uint64_t(E)) {
            err = "mmproj: position_embd shape mismatch";
            return false;
        }
        impl->pos_embed.resize(size_t(g.pos_count) * size_t(E));
        if (t->type == GGUF_TYPE_F32) {
            std::memcpy(impl->pos_embed.data(), t->data, impl->pos_embed.size() * sizeof(float));
        } else {
            for (int r = 0; r < g.pos_count; ++r) {
                try {
                    q4::gguf_dequant_row(t->type, t->data + uint64_t(r) * t->row_bytes, E,
                                         impl->pos_embed.data() + size_t(r) * size_t(E));
                } catch (const std::exception& ex) {
                    err = std::string("mmproj: position_embd: ") + ex.what();
                    return false;
                }
            }
        }
    }

    // ---- per-block vectors ----
    const int n_b = L;
    std::vector<std::vector<float>> ln1_w(n_b), ln1_b(n_b), ln2_w(n_b), ln2_b(n_b);
    std::vector<std::vector<float>> qkv_b(n_b), o_b(n_b), fc1_b(n_b), fc2_b(n_b);
    impl->qkv_m.resize(n_b);
    impl->o_m.resize(n_b);
    impl->fc1_m.resize(n_b);
    impl->fc2_m.resize(n_b);
    for (int il = 0; il < L; ++il) {
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!impl->gvec_f32(p + "ln1.weight", E, ln1_w[il], err) ||
            !impl->gvec_f32(p + "ln1.bias", E, ln1_b[il], err) ||
            !impl->gvec_f32(p + "ln2.weight", E, ln2_w[il], err) ||
            !impl->gvec_f32(p + "ln2.bias", E, ln2_b[il], err) ||
            !impl->gvec_f32(p + "attn_qkv.bias", 3 * E, qkv_b[il], err) ||
            !impl->gvec_f32(p + "attn_out.bias", E, o_b[il], err) ||
            !impl->gvec_f32(p + "ffn_up.bias", F, fc1_b[il], err) ||
            !impl->gvec_f32(p + "ffn_down.bias", E, fc2_b[il], err) ||
            !impl->gmat(p + "attn_qkv.weight", 3 * E, E, impl->qkv_m[il], err) ||
            !impl->gmat(p + "attn_out.weight", E, E, impl->o_m[il], err) ||
            !impl->gmat(p + "ffn_up.weight", F, E, impl->fc1_m[il], err) ||
            !impl->gmat(p + "ffn_down.weight", E, F, impl->fc2_m[il], err)) {
            return false;
        }
    }
    // Pack vectors contiguously.
    impl->ln1.resize(size_t(L));
    impl->ln2.resize(size_t(L));
    impl->qkv_b_all.resize(size_t(L) * size_t(3 * E));
    impl->o_b_all.resize(size_t(L) * size_t(E));
    impl->fc1_b_all.resize(size_t(L) * size_t(F));
    impl->fc2_b_all.resize(size_t(L) * size_t(E));
    for (int il = 0; il < L; ++il) {
        impl->ln1[size_t(il)][0] = std::move(ln1_w[il]);
        impl->ln1[size_t(il)][1] = std::move(ln1_b[il]);
        impl->ln2[size_t(il)][0] = std::move(ln2_w[il]);
        impl->ln2[size_t(il)][1] = std::move(ln2_b[il]);
        std::memcpy(impl->qkv_b_all.data() + size_t(il) * size_t(3 * E), qkv_b[il].data(),
                    size_t(3 * E) * sizeof(float));
        std::memcpy(impl->o_b_all.data() + size_t(il) * size_t(E), o_b[il].data(),
                    size_t(E) * sizeof(float));
        std::memcpy(impl->fc1_b_all.data() + size_t(il) * size_t(F), fc1_b[il].data(),
                    size_t(F) * sizeof(float));
        std::memcpy(impl->fc2_b_all.data() + size_t(il) * size_t(E), fc2_b[il].data(),
                    size_t(E) * sizeof(float));
    }

    // ---- post-LN + merger ----
    if (!impl->gvec_f32("v.post_ln.weight", E, impl->post_ln_w, err) ||
        !impl->gvec_f32("v.post_ln.bias", E, impl->post_ln_b, err) ||
        !impl->gvec_f32("mm.0.bias", M4E, impl->mm_fc1_b, err) ||
        !impl->gvec_f32("mm.2.bias", g.out_hidden, impl->mm_fc2_b, err) ||
        !impl->gmat("mm.0.weight", M4E, M4E, impl->mm_fc1_m, err) ||
        !impl->gmat("mm.2.weight", g.out_hidden, M4E, impl->mm_fc2_m, err)) {
        return false;
    }
    out.impl_ = std::move(impl);
    return true;
}

// ---------------------------------------------------------------------------
// EXL3 safetensors loader
// ---------------------------------------------------------------------------

bool VisionWeights::load_exl3(const std::string& model_dir, VisionWeights& out,
                              std::string& err) {
    auto impl = std::make_unique<Impl>();
    impl->source = Source::Exl3Safetensors;
    impl->source_path = model_dir;
    impl->st = std::make_unique<SafetensorsCollection>();
    if (!impl->st->open_dir(model_dir, err)) {
        err = "EXL3 vision: " + err;
        return false;
    }
    const VisionGeometry& g = impl->geom;
    const int E = g.hidden_size, L = g.depth, F = g.intermediate_size;
    const int K = g.in_channels * g.patch_size * g.patch_size;
    const int M4E = 4 * E;

    // Presence check.
    if (!impl->st->find("model.visual.pos_embed.weight")) {
        err = "EXL3 vision: model.visual.* tensors not found in " + model_dir;
        return false;
    }

    // ---- patch embedding: [E, 3, 2, ps, ps] F16 -> combined [E][K] ----
    {
        const TensorView* t = impl->st->find("model.visual.patch_embed.proj.weight");
        if (!t || t->shape.size() != 5 || t->shape[0] != E || t->shape[1] != 3 ||
            t->shape[2] != 2 || t->shape[3] != g.patch_size || t->shape[4] != g.patch_size ||
            t->dtype != "F16") {
            err = "EXL3 vision: patch_embed.proj.weight missing or unexpected shape";
            return false;
        }
        const uint16_t* w = reinterpret_cast<const uint16_t*>(t->data);
        impl->patch_w.assign(size_t(E) * size_t(K), 0.0f);
        const int ps = g.patch_size;
        for (int e = 0; e < E; ++e) {
            for (int c = 0; c < 3; ++c) {
                for (int kh = 0; kh < ps; ++kh) {
                    for (int kw = 0; kw < ps; ++kw) {
                        const size_t i0 = ((((size_t(e) * 3 + size_t(c)) * 2 + 0) * ps + kh) * ps + kw);
                        const size_t i1 = ((((size_t(e) * 3 + size_t(c)) * 2 + 1) * ps + kh) * ps + kw);
                        impl->patch_w[size_t(e) * size_t(K) +
                                      (size_t(c) * ps + size_t(kh)) * size_t(ps) + size_t(kw)] =
                            f16_to_f32(w[i0]) + f16_to_f32(w[i1]);
                    }
                }
            }
        }
        if (!impl->ex_vec_f16("model.visual.patch_embed.proj.bias", E, impl->patch_b, err))
            return false;
    }
    // ---- position embeddings BF16 [pos_count][E] -> FP32 ----
    {
        const TensorView* t = impl->st->find("model.visual.pos_embed.weight");
        if (!t || t->shape.size() != 2 || t->shape[0] != g.pos_count || t->shape[1] != E) {
            err = "EXL3 vision: pos_embed.weight unexpected shape";
            return false;
        }
        impl->pos_embed.resize(size_t(g.pos_count) * size_t(E));
        const uint16_t* w = reinterpret_cast<const uint16_t*>(t->data);
        if (t->dtype == "BF16") {
            for (size_t i = 0; i < impl->pos_embed.size(); ++i)
                impl->pos_embed[i] = bf16_bits_to_f32(w[i]);
        } else if (t->dtype == "F16") {
            for (size_t i = 0; i < impl->pos_embed.size(); ++i)
                impl->pos_embed[i] = f16_to_f32(w[i]);
        } else if (t->dtype == "F32") {
            std::memcpy(impl->pos_embed.data(), t->data, impl->pos_embed.size() * sizeof(float));
        } else {
            err = "EXL3 vision: pos_embed dtype unsupported";
            return false;
        }
    }

    // ---- per-block vectors + EXL3 refs ----
    std::vector<std::vector<float>> ln1_w(L), ln1_b(L), ln2_w(L), ln2_b(L);
    std::vector<std::vector<float>> qkv_b(L), o_b(L), fc1_b(L), fc2_b(L);
    impl->ex_q.resize(L);
    impl->ex_k.resize(L);
    impl->ex_v.resize(L);
    impl->ex_o.resize(L);
    impl->ex_fc1.resize(L);
    impl->ex_fc2.resize(L);
    impl->qkv_m.resize(L);
    impl->o_m.resize(L);
    impl->fc1_m.resize(L);
    impl->fc2_m.resize(L);
    for (int il = 0; il < L; ++il) {
        const std::string p = "model.visual.blocks." + std::to_string(il) + ".";
        int o = 0, i = 0;
        if (!impl->ex_vec_f16(p + "norm1.weight", E, ln1_w[il], err) ||
            !impl->ex_vec_f16(p + "norm1.bias", E, ln1_b[il], err) ||
            !impl->ex_vec_f16(p + "norm2.weight", E, ln2_w[il], err) ||
            !impl->ex_vec_f16(p + "norm2.bias", E, ln2_b[il], err) ||
            !impl->ex_vec_f16(p + "attn.q_proj.bias", E, qkv_b[il], err)) {
            return false;
        }
        std::vector<float> kb, vb;
        if (!impl->ex_vec_f16(p + "attn.k_proj.bias", E, kb, err) ||
            !impl->ex_vec_f16(p + "attn.v_proj.bias", E, vb, err))
            return false;
        qkv_b[il].insert(qkv_b[il].end(), kb.begin(), kb.end());
        qkv_b[il].insert(qkv_b[il].end(), vb.begin(), vb.end());
        if (!impl->ex_vec_f16(p + "attn.proj.bias", E, o_b[il], err) ||
            !impl->ex_vec_f16(p + "mlp.linear_fc2.bias", E, fc2_b[il], err) ||
            !impl->ex_matrix(p + "attn.q_proj", impl->ex_q[il], o, i, err))
            return false;
        {
            std::vector<float> fc1_full;
            if (!impl->ex_vec_f16(p + "mlp.linear_fc1.bias", 4352, fc1_full, err))
                return false;
            fc1_b[il].assign(fc1_full.begin(), fc1_full.begin() + F);
        }
        if (o != E || i != E) {
            err = "EXL3 vision: q_proj shape mismatch";
            return false;
        }
        if (!impl->ex_matrix(p + "attn.k_proj", impl->ex_k[il], o, i, err) || o != E || i != E ||
            !impl->ex_matrix(p + "attn.v_proj", impl->ex_v[il], o, i, err) || o != E || i != E ||
            !impl->ex_matrix(p + "attn.proj", impl->ex_o[il], o, i, err) || o != E || i != E)
            return false;
        if (!impl->ex_matrix(p + "mlp.linear_fc1", impl->ex_fc1[il], o, i, err))
            return false;
        if (o != 4352 || i != E) {
            err = fmt("EXL3 vision: fc1 expected 4352x1152, got %dx%d", o, i);
            return false;
        }
        // Verify the 48 padded output rows are dead (svh=0, bias=0).
        {
            const uint16_t* svh = impl->ex_fc1[il].svh;
            for (int r = F; r < 4352; ++r) {
                if (svh[r] != 0) {
                    err = fmt("EXL3 vision: fc1 block %d padded svh[%d] nonzero", il, r);
                    return false;
                }
            }
            // bias vector loaded only F entries; verify tail zero directly from tensor.
            const TensorView* tb = impl->st->find(p + "mlp.linear_fc1.bias");
            if (!tb || tb->shape[0] != 4352) {
                err = "EXL3 vision: fc1.bias shape mismatch";
                return false;
            }
            const uint16_t* bb = reinterpret_cast<const uint16_t*>(tb->data);
            for (int r = F; r < 4352; ++r) {
                if (f16_to_f32(bb[r]) != 0.0f) {
                    err = fmt("EXL3 vision: fc1 block %d padded bias[%d] nonzero", il, r);
                    return false;
                }
            }
        }
        if (!impl->ex_matrix(p + "mlp.linear_fc2", impl->ex_fc2[il], o, i, err))
            return false;
        if (o != E || i != 4352) {
            err = fmt("EXL3 vision: fc2 expected 1152x4352, got %dx%d", o, i);
            return false;
        }
    }
    impl->ln1.resize(size_t(L));
    impl->ln2.resize(size_t(L));
    impl->qkv_b_all.resize(size_t(L) * size_t(3 * E));
    impl->o_b_all.resize(size_t(L) * size_t(E));
    impl->fc1_b_all.resize(size_t(L) * size_t(F));
    impl->fc2_b_all.resize(size_t(L) * size_t(E));
    for (int il = 0; il < L; ++il) {
        impl->ln1[size_t(il)][0] = std::move(ln1_w[il]);
        impl->ln1[size_t(il)][1] = std::move(ln1_b[il]);
        impl->ln2[size_t(il)][0] = std::move(ln2_w[il]);
        impl->ln2[size_t(il)][1] = std::move(ln2_b[il]);
        std::memcpy(impl->qkv_b_all.data() + size_t(il) * size_t(3 * E), qkv_b[il].data(),
                    size_t(3 * E) * sizeof(float));
        std::memcpy(impl->o_b_all.data() + size_t(il) * size_t(E), o_b[il].data(),
                    size_t(E) * sizeof(float));
        std::memcpy(impl->fc1_b_all.data() + size_t(il) * size_t(F), fc1_b[il].data(),
                    size_t(F) * sizeof(float));
        std::memcpy(impl->fc2_b_all.data() + size_t(il) * size_t(E), fc2_b[il].data(),
                    size_t(E) * sizeof(float));
    }

    // ---- post-LN + merger ----
    if (!impl->ex_vec_f16("model.visual.merger.norm.weight", E, impl->post_ln_w, err) ||
        !impl->ex_vec_f16("model.visual.merger.norm.bias", E, impl->post_ln_b, err) ||
        !impl->ex_vec_f16("model.visual.merger.linear_fc1.bias", M4E, impl->mm_fc1_b, err) ||
        !impl->ex_vec_f16("model.visual.merger.linear_fc2.bias", g.out_hidden, impl->mm_fc2_b,
                          err))
        return false;
    int o = 0, i = 0;
    if (!impl->ex_matrix("model.visual.merger.linear_fc1", impl->ex_mm1, o, i, err) ||
        o != M4E || i != M4E) {
        err = "EXL3 vision: merger fc1 shape mismatch";
        return false;
    }
    if (!impl->ex_matrix("model.visual.merger.linear_fc2", impl->ex_mm2, o, i, err) ||
        o != g.out_hidden || i != M4E) {
        err = "EXL3 vision: merger fc2 shape mismatch";
        return false;
    }
    out.impl_ = std::move(impl);
    return true;
}

// ---------------------------------------------------------------------------
// Auto resolution
// ---------------------------------------------------------------------------

bool VisionWeights::load_auto(const std::string& model_arg, const std::string& mmproj_arg,
                              VisionWeights& out, std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!mmproj_arg.empty()) {
        if (!fs::exists(mmproj_arg, ec)) {
            err = "--mmproj path does not exist: " + mmproj_arg;
            return false;
        }
        return load_mmproj(mmproj_arg, out, err);
    }
    auto find_mmproj_in = [&](const std::string& dir) -> std::string {
        std::vector<std::string> cands;
        fs::directory_iterator it(dir, ec), end;
        if (ec) return {};
        for (; it != end; it.increment(ec)) {
            if (ec) break;
            if (!it->is_regular_file(ec)) continue;
            const std::string fn = it->path().filename().string();
            if (fn.rfind("mmproj", 0) == 0 && fn.size() > 5 &&
                fn.compare(fn.size() - 5, 5, ".gguf") == 0) {
                cands.push_back(it->path().string());
            }
        }
        std::sort(cands.begin(), cands.end());
        // Prefer explicit BF16/F16 lossless names, then anything.
        for (const auto& c : cands) {
            const std::string fn = fs::path(c).filename().string();
            if (fn.find("BF16") != std::string::npos || fn.find("F16") != std::string::npos)
                return c;
        }
        return cands.empty() ? std::string() : cands.front();
    };
    if (!model_arg.empty()) {
        if (fs::is_regular_file(model_arg, ec)) {
            // GGUF model file: look beside it for mmproj*.gguf.
            const std::string dir = fs::path(model_arg).parent_path().string();
            const std::string mp = find_mmproj_in(dir);
            if (!mp.empty()) return load_mmproj(mp, out, err);
            err = "no mmproj*.gguf found beside " + model_arg + " (pass --mmproj)";
            return false;
        }
        if (fs::is_directory(model_arg, ec)) {
            // EXL3 model directory with model.visual.* tensors?
            bool has_visual = false;
            for (const auto& ent : fs::directory_iterator(model_arg, ec)) {
                if (ec) break;
                const std::string fn = ent.path().filename().string();
                if (fn.rfind("model-", 0) == 0 && fn.size() > 12 &&
                    fn.compare(fn.size() - 12, 12, ".safetensors") == 0) {
                    has_visual = true;
                    break;
                }
            }
            if (has_visual) {
                // Use the EXL3 visual weights when the model dir contains them;
                // otherwise fall back to a co-located mmproj.
                std::string e2;
                if (load_exl3(model_arg, out, e2)) return true;
                const std::string mp = find_mmproj_in(model_arg);
                if (!mp.empty()) return load_mmproj(mp, out, err);
                err = e2;
                return false;
            }
            const std::string mp = find_mmproj_in(model_arg);
            if (!mp.empty()) return load_mmproj(mp, out, err);
            err = "no vision weights found in directory " + model_arg;
            return false;
        }
    }
    err = "cannot resolve vision weights (pass --mmproj or an EXL3 model dir)";
    return false;
}

// ---------------------------------------------------------------------------
// Per-layer / merger access
// ---------------------------------------------------------------------------

bool VisionWeights::layer(int il, VisionLayerWeights& out, std::string& err) const {
    Impl& m = *impl_;
    const int L = m.geom.depth;
    if (il < 0 || il >= L) {
        err = "vision layer index out of range";
        return false;
    }
    const int E = m.geom.hidden_size, F = m.geom.intermediate_size;
    out = VisionLayerWeights{};
    out.ln1_w = m.ln1[size_t(il)][0].data();
    out.ln1_b = m.ln1[size_t(il)][1].data();
    out.ln2_w = m.ln2[size_t(il)][0].data();
    out.ln2_b = m.ln2[size_t(il)][1].data();
    out.qkv_b = m.qkv_b_all.data() + size_t(il) * size_t(3 * E);
    out.o_b = m.o_b_all.data() + size_t(il) * size_t(E);
    out.fc1_b = m.fc1_b_all.data() + size_t(il) * size_t(F);
    out.fc2_b = m.fc2_b_all.data() + size_t(il) * size_t(E);
    if (m.source == Source::MmprojGGUF) {
        out.qkv = m.qkv_m[size_t(il)];
        out.o = m.o_m[size_t(il)];
        out.fc1 = m.fc1_m[size_t(il)];
        out.fc2 = m.fc2_m[size_t(il)];
        return true;
    }
    // EXL3: lazily decode + cache all four matrices for this block (persisted
    // into qkv_m/o_m/fc1_m/fc2_m so later encodes reuse them).
    std::lock_guard<std::mutex> lk(m.mu);
    HostMatrix& mq = m.qkv_m[size_t(il)];
    HostMatrix& mo = m.o_m[size_t(il)];
    HostMatrix& mf1 = m.fc1_m[size_t(il)];
    HostMatrix& mf2 = m.fc2_m[size_t(il)];
    try {
        if (!mq.f32) {
            float* buf = m.alloc_ex(size_t(3 * E) * size_t(E));
            decode_exl3_k6(m.ex_q[size_t(il)].trellis, m.ex_q[size_t(il)].suh,
                           m.ex_q[size_t(il)].svh, E, E, buf);
            decode_exl3_k6(m.ex_k[size_t(il)].trellis, m.ex_k[size_t(il)].suh,
                           m.ex_k[size_t(il)].svh, E, E, buf + size_t(E) * E);
            decode_exl3_k6(m.ex_v[size_t(il)].trellis, m.ex_v[size_t(il)].suh,
                           m.ex_v[size_t(il)].svh, E, E, buf + size_t(2 * E) * E);
            mq.f32 = buf;
            mq.O = 3 * E;
            mq.I = E;
        }
        if (!mo.f32) {
            float* buf = m.alloc_ex(size_t(E) * size_t(E));
            decode_exl3_k6(m.ex_o[size_t(il)].trellis, m.ex_o[size_t(il)].suh,
                           m.ex_o[size_t(il)].svh, E, E, buf);
            mo.f32 = buf;
            mo.O = E;
            mo.I = E;
        }
        if (!mf1.f32) {
            // [4352][E] -> drop the 48 zero-padded rows (svh/bias verified 0).
            std::unique_ptr<float[]> full(new float[size_t(4352) * size_t(E)]);
            decode_exl3_k6(m.ex_fc1[size_t(il)].trellis, m.ex_fc1[size_t(il)].suh,
                           m.ex_fc1[size_t(il)].svh, 4352, E, full.get());
            float* buf = m.alloc_ex(size_t(F) * size_t(E));
            std::memcpy(buf, full.get(), size_t(F) * size_t(E) * sizeof(float));
            mf1.f32 = buf;
            mf1.O = F;
            mf1.I = E;
        }
        if (!mf2.f32) {
            // [E][4352] -> keep the first F=4304 input columns (padded fc1
            // outputs are exactly zero, so the dropped columns contribute 0).
            std::unique_ptr<float[]> full(new float[size_t(E) * 4352]);
            decode_exl3_k6(m.ex_fc2[size_t(il)].trellis, m.ex_fc2[size_t(il)].suh,
                           m.ex_fc2[size_t(il)].svh, E, 4352, full.get());
            float* buf = m.alloc_ex(size_t(E) * size_t(F));
            for (int o = 0; o < E; ++o)
                std::memcpy(buf + size_t(o) * F, full.get() + size_t(o) * 4352,
                            size_t(F) * sizeof(float));
            mf2.f32 = buf;
            mf2.O = E;
            mf2.I = F;
        }
    } catch (const std::exception& e) {
        err = std::string("EXL3 vision decode: ") + e.what();
        return false;
    }
    out.qkv = mq;
    out.o = mo;
    out.fc1 = mf1;
    out.fc2 = mf2;
    return true;
}

bool VisionWeights::merger(VisionMergerWeights& out, std::string& err) const {
    Impl& m = *impl_;
    out = VisionMergerWeights{};
    out.norm_w = m.post_ln_w.data();
    out.norm_b = m.post_ln_b.data();
    out.fc1_b = m.mm_fc1_b.data();
    out.fc2_b = m.mm_fc2_b.data();
    if (m.source == Source::MmprojGGUF) {
        out.fc1 = m.mm_fc1_m;
        out.fc2 = m.mm_fc2_m;
        return true;
    }
    std::lock_guard<std::mutex> lk(m.mu);
    try {
        if (!m.mm_fc1_m.f32) {
            float* buf = m.alloc_ex(size_t(m.ex_mm1.O) * size_t(m.ex_mm1.I));
            decode_exl3_k6(m.ex_mm1.trellis, m.ex_mm1.suh, m.ex_mm1.svh, m.ex_mm1.O,
                           m.ex_mm1.I, buf);
            m.mm_fc1_m.f32 = buf;
            m.mm_fc1_m.O = m.ex_mm1.O;
            m.mm_fc1_m.I = m.ex_mm1.I;
        }
        if (!m.mm_fc2_m.f32) {
            float* buf = m.alloc_ex(size_t(m.ex_mm2.O) * size_t(m.ex_mm2.I));
            decode_exl3_k6(m.ex_mm2.trellis, m.ex_mm2.suh, m.ex_mm2.svh, m.ex_mm2.O,
                           m.ex_mm2.I, buf);
            m.mm_fc2_m.f32 = buf;
            m.mm_fc2_m.O = m.ex_mm2.O;
            m.mm_fc2_m.I = m.ex_mm2.I;
        }
    } catch (const std::exception& e) {
        err = std::string("EXL3 vision decode: ") + e.what();
        return false;
    }
    out.fc1 = m.mm_fc1_m;
    out.fc2 = m.mm_fc2_m;
    return true;
}

}  // namespace q4::vision
