#include "mg/mg_model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace mg {

namespace {

const char* kMainKvKeys[42] = {
    "general.architecture", "general.type", "general.sampling.top_k",
    "general.sampling.top_p", "general.sampling.temp", "general.size_label",
    "general.license", "general.tags", "muse-glimmer.block_count",
    "muse-glimmer.context_length", "muse-glimmer.embedding_length",
    "muse-glimmer.feed_forward_length", "muse-glimmer.attention.head_count",
    "muse-glimmer.attention.head_count_kv", "muse-glimmer.rope.freq_base",
    "muse-glimmer.attention.layer_norm_rms_epsilon", "muse-glimmer.attention.key_length",
    "muse-glimmer.attention.value_length", "muse-glimmer.final_logit_softcapping",
    "muse-glimmer.logit_scale", "muse-glimmer.attention.sliding_window",
    "muse-glimmer.attention.sliding_window_pattern", "tokenizer.ggml.model",
    "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_sep_token", "tokenizer.chat_template", "tokenizer.ggml.eot_token_id",
    "quantize.imatrix.file", "quantize.imatrix.dataset", "quantize.imatrix.entries_count",
    "quantize.imatrix.chunks_count", "general.quantization_version", "general.name",
    "general.basename", "general.file_type",
};

const char* kDflashKvKeys[44] = {
    "general.architecture", "general.type", "general.name", "general.size_label",
    "general.license", "general.base_model.count", "general.base_model.0.name",
    "general.base_model.0.organization", "general.base_model.0.repo_url", "general.tags",
    "dflash.block_count", "dflash.context_length", "dflash.embedding_length",
    "dflash.feed_forward_length", "dflash.attention.head_count",
    "dflash.attention.head_count_kv", "dflash.attention.causal", "dflash.rope.freq_base",
    "dflash.attention.layer_norm_rms_epsilon", "dflash.attention.key_length",
    "dflash.attention.value_length", "dflash.block_size", "dflash.conv_kernel_size",
    "dflash.conv_group_size", "dflash.selector_rank", "dflash.selector_top_k",
    "dflash.target_layers", "dflash.attention.sliding_window",
    "dflash.attention.sliding_window_pattern", "tokenizer.ggml.model",
    "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
    "tokenizer.ggml.merges", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
    "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_sep_token", "tokenizer.chat_template", "tokenizer.ggml.eot_token_id",
    "tokenizer.ggml.mask_token_id", "general.quantization_version", "general.file_type",
};

bool dims_eq(const MgTensor* t, std::initializer_list<uint64_t> dims) {
    if (t->dims.size() < dims.size()) return false;
    size_t i = 0;
    for (uint64_t d : dims) {
        if (t->dims[i] != d) return false;
        ++i;
    }
    // Remaining dims must be 1 (GGUF files pad 2D tensors with ,1,1).
    for (; i < t->dims.size(); ++i) {
        if (t->dims[i] != 1) return false;
    }
    return true;
}

const MgTensor* require(const MgGgufFile& f, const std::string& name,
                        std::initializer_list<uint64_t> dims, uint32_t want_type,
                        bool any_type, std::string& err) {
    const MgTensor* t = f.find(name);
    if (!t) {
        err = "missing tensor: " + name;
        return nullptr;
    }
    if (!any_type && t->type != want_type) {
        err = "tensor " + name + " type " + type_name(t->type) + " != expected " +
              type_name(want_type);
        return nullptr;
    }
    if (!dims_eq(t, dims)) {
        std::string ds;
        for (size_t i = 0; i < t->dims.size(); ++i) {
            if (i) ds += ",";
            ds += std::to_string(t->dims[i]);
        }
        err = "tensor " + name + " dims [" + ds + "] mismatch";
        return nullptr;
    }
    return t;
}

void audit_norm_array(const MgTensor* t, float& mean, float& mn, float& mx,
                      bool* constant, std::string& err) {
    if (!t || t->type != T_F32 || t->data == nullptr) {
        err = "norm tensor not F32";
        return;
    }
    const uint64_t n = t->ne0();
    const float* p = reinterpret_cast<const float*>(t->data);
    double sum = 0;
    mn = mx = p[0];
    bool const_ok = true;
    for (uint64_t i = 0; i < n; ++i) {
        const float v = p[i];
        sum += v;
        mn = std::min(mn, v);
        mx = std::max(mx, v);
        if (v != p[0]) const_ok = false;
    }
    mean = float(sum / double(n));
    if (constant) *constant = const_ok;
}

}  // namespace

MgModel::MgModel() = default;

bool MgModel::open_main(const std::string& path, std::string& err) {
    try {
        if (!file_.open(path, err)) return false;
        if (file_.declared_tensor_count() != kMainTensorCount) {
            err = "main GGUF tensor count mismatch";
            return false;
        }
        if (file_.declared_kv_count() != kMainKvCount) {
            err = "main GGUF KV count mismatch";
            return false;
        }
        if (file_.alignment() != 16 || (file_.data_base() % 16) != 0) {
            err = "main GGUF data alignment is not 16 bytes";
            return false;
        }
        // Check all expected KV keys exist.
        for (const char* k : kMainKvKeys) {
            if (!file_.has_kv(k)) {
                err = std::string("missing KV key: ") + k;
                return false;
            }
        }
        if (!validate_main(err)) return false;
        if (!tokenizer_.load_from_gguf(file_, err)) return false;
        compute_audit();
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    return true;
}

bool MgModel::validate_main(std::string& err) {
    auto& c = cfg_;
    uint64_t u = 0;
    if (file_.architecture() != "muse-glimmer") {
        err = "main architecture is not muse-glimmer: " + file_.architecture();
        return false;
    }
    auto req_u = [&](const char* k) -> int64_t {
        uint64_t v = 0;
        if (!file_.get_u64(k, v)) throw std::runtime_error(std::string("bad KV ") + k);
        return int64_t(v);
    };
    auto req_f = [&](const char* k) -> double {
        double v = 0;
        if (!file_.get_f64(k, v)) throw std::runtime_error(std::string("bad KV ") + k);
        return v;
    };
    c.layers = int(req_u("muse-glimmer.block_count"));
    c.hidden = int(req_u("muse-glimmer.embedding_length"));
    c.ffn = int(req_u("muse-glimmer.feed_forward_length"));
    c.q_heads = int(req_u("muse-glimmer.attention.head_count"));
    c.kv_heads = int(req_u("muse-glimmer.attention.head_count_kv"));
    c.head_dim = int(req_u("muse-glimmer.attention.key_length"));
    const int vlen = int(req_u("muse-glimmer.attention.value_length"));
    const int ctx = int(req_u("muse-glimmer.context_length"));
    c.swa_window = int(req_u("muse-glimmer.attention.sliding_window"));
    c.eps_pre = float(req_f("muse-glimmer.attention.layer_norm_rms_epsilon"));
    c.rope_theta = float(req_f("muse-glimmer.rope.freq_base"));
    c.logit_scale = float(req_f("muse-glimmer.logit_scale"));
    c.softcap = float(req_f("muse-glimmer.final_logit_softcapping"));
    if (c.layers != kLayers || c.hidden != kHidden || c.ffn != kFfn ||
        c.q_heads != kQHeads || c.kv_heads != kKVHeads || c.head_dim != kHeadDim ||
        vlen != kHeadDim || c.swa_window != kSwaWindow || ctx != 1048576) {
        err = "main GGUF hyperparameters do not match Muse Glimmer 1.5";
        return false;
    }
    if (std::fabs(c.eps_pre - kEpsPre) > 1e-8f ||
        std::fabs(c.rope_theta - kRopeTheta) > 1e-2f ||
        std::fabs(c.logit_scale - kLogitScale) > 1e-6f ||
        std::fabs(c.softcap - kLogitSoftcap) > 1e-4f) {
        err = "main GGUF scalar hyperparameters mismatch";
        return false;
    }
    std::vector<uint8_t> swa;
    if (!file_.get_bool_array("muse-glimmer.attention.sliding_window_pattern", swa) ||
        swa.size() != kLayers) {
        err = "bad sliding_window_pattern";
        return false;
    }
    for (int l = 0; l < kLayers; ++l) {
        c.sliding[l] = swa[size_t(l)] != 0;
        if (c.sliding[l] != kSlidingWindowPattern[l]) {
            err = "sliding_window_pattern value mismatch";
            return false;
        }
    }
    const int kVDim = kKVHeads * kHeadDim;
    const int qDim = kQHeads * kHeadDim;

    output_ = require(file_, "output.weight", {uint64_t(kHidden), uint64_t(kVocab)}, 0,
                      true, err);
    if (!output_) return false;
    c.vocab = int(output_->ne1());
    if (c.vocab != kVocab) {
        err = "output.weight vocab dims mismatch";
        return false;
    }
    output_norm_ = require(file_, "output_norm.weight", {uint64_t(kHidden)}, T_F32, false, err);
    if (!output_norm_) return false;
    token_embd_ = require(file_, "token_embd.weight", {uint64_t(kHidden), uint64_t(kVocab)},
                          T_BF16, false, err);
    if (!token_embd_) return false;

    layers_.clear();
    layers_.resize(kLayers);
    int matched = 3;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        auto& lt = layers_[l];
        lt.swa = c.sliding[l];
        lt.attn_norm = require(file_, p + "attn_norm.weight", {uint64_t(kHidden)}, T_F32,
                               false, err);
        lt.attn_q = require(file_, p + "attn_q.weight",
                            {uint64_t(kHidden), uint64_t(qDim)}, 0, true, err);
        lt.attn_k = require(file_, p + "attn_k.weight",
                            {uint64_t(kHidden), uint64_t(kVDim)}, 0, true, err);
        lt.attn_v = require(file_, p + "attn_v.weight",
                            {uint64_t(kHidden), uint64_t(kVDim)}, 0, true, err);
        lt.attn_gate = require(file_, p + "attn_gate.weight",
                               {uint64_t(kHidden), uint64_t(qDim)}, 0, true, err);
        lt.attn_q_norm = require(file_, p + "attn_q_norm.weight", {uint64_t(kHeadDim)},
                                 T_F32, false, err);
        lt.attn_k_norm = require(file_, p + "attn_k_norm.weight", {uint64_t(kHeadDim)},
                                 T_F32, false, err);
        lt.attn_output = require(file_, p + "attn_output.weight",
                                 {uint64_t(qDim), uint64_t(kHidden)}, 0, true, err);
        lt.post_attn_norm = require(file_, p + "post_attention_norm.weight",
                                    {uint64_t(kHidden)}, T_F32, false, err);
        lt.ffn_norm = require(file_, p + "ffn_norm.weight", {uint64_t(kHidden)}, T_F32,
                              false, err);
        lt.ffn_gate = require(file_, p + "ffn_gate.weight",
                              {uint64_t(kHidden), uint64_t(kFfn)}, 0, true, err);
        lt.ffn_up = require(file_, p + "ffn_up.weight",
                            {uint64_t(kHidden), uint64_t(kFfn)}, 0, true, err);
        lt.ffn_down = require(file_, p + "ffn_down.weight",
                              {uint64_t(kFfn), uint64_t(kHidden)}, 0, true, err);
        lt.post_ffn_norm = require(file_, p + "post_ffw_norm.weight",
                                   {uint64_t(kHidden)}, T_F32, false, err);
        const MgTensor* all[] = {lt.attn_norm, lt.attn_q, lt.attn_k, lt.attn_v,
                                 lt.attn_gate, lt.attn_q_norm, lt.attn_k_norm,
                                 lt.attn_output, lt.post_attn_norm, lt.ffn_norm,
                                 lt.ffn_gate, lt.ffn_up, lt.ffn_down, lt.post_ffn_norm};
        for (const MgTensor* t : all) {
            if (!t) {
                if (err.empty()) err = p + " missing tensor";
                return false;
            }
            ++matched;
        }
    }
    if (matched != kMainTensorCount || int(file_.tensors().size()) != kMainTensorCount) {
        err = "main tensor inventory mismatch";
        return false;
    }
    MgStats st;
    st.main_tensors = int(file_.tensors().size());
    st.main_kvs = int(file_.kvs().size());
    st.main_header_end = file_.header_end();
    st.main_data_base = file_.data_base();
    for (const auto& t : file_.tensors()) {
        st.main_payload_bytes += t.nbytes;
        st.main_type_counts[t.type]++;
        if (t.name == "token_embd.weight") st.token_embd_bytes = t.nbytes;
    }
    st.gpu_weight_bytes = st.main_payload_bytes - st.token_embd_bytes;
    stats_ = st;
    return true;
}

void MgModel::compute_audit() {
    NormAudit a;
    std::string e;
    bool q_const = false, k_const = false;
    if (!layers_.empty()) {
        audit_norm_array(layers_[0].attn_q_norm, a.q_norm_mean, a.q_norm_min, a.q_norm_max,
                         &q_const, e);
        audit_norm_array(layers_[0].attn_k_norm, a.k_norm_mean, a.k_norm_min, a.k_norm_max,
                         &k_const, e);
        // Check all 52 q/k norm tensors are identical constants.
        a.q_norm_const = q_const;
        a.k_norm_const = k_const;
        for (int l = 0; l < kLayers; ++l) {
            float mean, mn, mx;
            bool cc = false;
            audit_norm_array(layers_[l].attn_q_norm, mean, mn, mx, &cc, e);
            if (!cc || std::fabs(mean - kQkScale) > 1e-4f) a.q_norm_const = false;
            audit_norm_array(layers_[l].attn_k_norm, mean, mn, mx, &cc, e);
            if (!cc || std::fabs(mean - 1.0f) > 1e-4f) a.k_norm_const = false;
        }
    }
    audit_norm_array(output_norm_, a.output_norm_mean, a.output_norm_min,
                     a.output_norm_max, nullptr, e);
    // Mean of per-layer centered norm weights.
    double sa = 0, sf = 0, spa = 0, spf = 0;
    for (int l = 0; l < int(layers_.size()); ++l) {
        float mean, mn, mx;
        audit_norm_array(layers_[l].attn_norm, mean, mn, mx, nullptr, e);
        sa += mean;
        audit_norm_array(layers_[l].ffn_norm, mean, mn, mx, nullptr, e);
        sf += mean;
        audit_norm_array(layers_[l].post_attn_norm, mean, mn, mx, nullptr, e);
        spa += mean;
        audit_norm_array(layers_[l].post_ffn_norm, mean, mn, mx, nullptr, e);
        spf += mean;
    }
    if (!layers_.empty()) {
        a.attn_norm_mean = float(sa / layers_.size());
        a.ffn_norm_mean = float(sf / layers_.size());
        a.post_attn_norm_mean = float(spa / layers_.size());
        a.post_ffn_norm_mean = float(spf / layers_.size());
    }
    a.available = true;
    audit_ = a;
}

bool MgModel::open_dflash(const std::string& path, std::string& err) {
    try {
        if (!dflash_file_.open(path, err)) return false;
        if (dflash_file_.declared_tensor_count() != dflash::kTensorCount ||
            dflash_file_.declared_kv_count() != dflash::kKvCount) {
            err = "dflash GGUF count mismatch";
            return false;
        }
        if (dflash_file_.alignment() != 16 || (dflash_file_.data_base() % 16) != 0) {
            err = "dflash GGUF data alignment is not 16 bytes";
            return false;
        }
        for (const char* k : kDflashKvKeys) {
            if (!dflash_file_.has_kv(k)) {
                err = std::string("dflash missing KV key: ") + k;
                return false;
            }
        }
        if (!validate_dflash(err)) return false;
        MgStats& st = stats_;
        st.dflash_tensors = int(dflash_file_.tensors().size());
        st.dflash_kvs = int(dflash_file_.kvs().size());
        st.dflash_header_end = dflash_file_.header_end();
        st.dflash_data_base = dflash_file_.data_base();
        st.dflash_payload_bytes = 0;
        st.dflash_type_counts.clear();
        for (const auto& t : dflash_file_.tensors()) {
            st.dflash_payload_bytes += t.nbytes;
            st.dflash_type_counts[t.type]++;
        }
        has_dflash_ = true;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool MgModel::validate_dflash(std::string& err) {
    auto& c = dc_;
    auto req_u = [&](const char* k) -> int64_t {
        uint64_t v = 0;
        if (!dflash_file_.get_u64(k, v)) throw std::runtime_error(std::string("bad KV ") + k);
        return int64_t(v);
    };
    auto req_f = [&](const char* k) -> double {
        double v = 0;
        if (!dflash_file_.get_f64(k, v)) throw std::runtime_error(std::string("bad KV ") + k);
        return v;
    };
    if (dflash_file_.architecture() != "dflash") {
        err = "dflash architecture mismatch: " + dflash_file_.architecture();
        return false;
    }
    c.layers = int(req_u("dflash.block_count"));
    c.hidden = int(req_u("dflash.embedding_length"));
    c.ffn = int(req_u("dflash.feed_forward_length"));
    c.q_heads = int(req_u("dflash.attention.head_count"));
    c.kv_heads = int(req_u("dflash.attention.head_count_kv"));
    c.head_dim = int(req_u("dflash.attention.key_length"));
    c.block_size = int(req_u("dflash.block_size"));
    c.conv_kernel = int(req_u("dflash.conv_kernel_size"));
    c.conv_group = int(req_u("dflash.conv_group_size"));
    c.selector_rank = int(req_u("dflash.selector_rank"));
    c.selector_top_k = int(req_u("dflash.selector_top_k"));
    c.swa_window = int(req_u("dflash.attention.sliding_window"));
    c.eps = float(req_f("dflash.attention.layer_norm_rms_epsilon"));
    c.rope_theta = float(req_f("dflash.rope.freq_base"));
    bool causal = true;
    dflash_file_.get_bool("dflash.attention.causal", causal);
    c.causal = causal;
    if (c.layers != dflash::kLayers || c.hidden != kHidden || c.ffn != kFfn ||
        c.q_heads != dflash::kQHeads || c.kv_heads != dflash::kKVHeads ||
        c.head_dim != dflash::kHeadDim || c.block_size != dflash::kBlockSize ||
        c.conv_kernel != dflash::kConvKernel || c.conv_group != dflash::kConvGroup ||
        c.selector_rank != dflash::kSelectorRank ||
        c.selector_top_k != dflash::kSelectorTopK || c.swa_window != dflash::kSwaWindow ||
        std::fabs(c.eps - kEpsPre) > 1e-8f ||
        std::fabs(c.rope_theta - kRopeTheta) > 1e-2f || c.causal) {
        err = "dflash hyperparameters mismatch";
        return false;
    }
    std::vector<int64_t> tls;
    if (!dflash_file_.get_i64_array("dflash.target_layers", tls) ||
        tls.size() != dflash::kLayers) {
        err = "dflash.target_layers missing/wrong size";
        return false;
    }
    c.target_layers_ok = true;
    for (int i = 0; i < dflash::kLayers; ++i) {
        c.target_layers_from_gguf[i] = int(tls[size_t(i)]);
        c.target_layers_zero[i] = int(tls[size_t(i)]) - 1;
        if (c.target_layers_from_gguf[i] != dflash::kTargetLayers1Based[i] ||
            c.target_layers_zero[i] != dflash::kTargetLayers[i] ||
            c.target_layers_zero[i] < 0 || c.target_layers_zero[i] >= kLayers) {
            c.target_layers_ok = false;
        }
    }
    if (!c.target_layers_ok) {
        err = "dflash.target_layers mismatch (expected 1-indexed [2,14,26,38,50])";
        return false;
    }
    std::vector<uint8_t> swa;
    if (!dflash_file_.get_bool_array("dflash.attention.sliding_window_pattern", swa) ||
        swa.size() != dflash::kLayers) {
        err = "dflash sliding_window_pattern bad";
        return false;
    }
    for (uint8_t v : swa) {
        if (!v) {
            err = "dflash sliding_window_pattern must be all true";
            return false;
        }
    }
    uint64_t mask = 0;
    if (!dflash_file_.get_u64("tokenizer.ggml.mask_token_id", mask) ||
        int(mask) != dflash::kMaskToken) {
        err = "dflash mask_token_id mismatch";
        return false;
    }

    int matched = 0;
    auto req = [&](const std::string& name, std::initializer_list<uint64_t> dims,
                   uint32_t type) -> bool {
        const MgTensor* t = require(dflash_file_, name, dims, type, false, err);
        if (!t) return false;
        ++matched;
        return true;
    };
    if (!req("enc.output_norm.weight", {uint64_t(kHidden), 1, 1}, T_F32)) return false;
    if (!req("fc.weight", {uint64_t(dflash::kFcOut), uint64_t(kHidden), 1, 1}, T_Q4_K))
        return false;
    if (!req("output_norm.weight", {uint64_t(kHidden), 1, 1}, T_F32)) return false;
    if (!req("selector_hidden.weight", {uint64_t(kHidden), 256, 1, 1}, T_BF16)) return false;
    if (!req("selector_predecessor.weight", {256, uint64_t(kVocab), 1, 1}, T_BF16))
        return false;
    if (!req("selector_successor.weight", {256, uint64_t(kVocab), 1, 1}, T_BF16))
        return false;
    for (int l = 0; l < dflash::kLayers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!req(p + "attn_conv_base", {uint64_t(kHidden), 2, 2, 1}, T_F32)) return false;
        if (!req(p + "attn_conv_proj.weight", {uint64_t(kHidden), 1664, 1, 1}, T_BF16))
            return false;
        if (!req(p + "attn_k.weight", {uint64_t(kHidden), 1024, 1, 1}, T_Q4_K))
            return false;
        if (!req(p + "attn_k_norm.weight", {128, 1, 1}, T_F32)) return false;
        if (!req(p + "attn_norm.weight", {uint64_t(kHidden), 1, 1}, T_F32)) return false;
        if (!req(p + "attn_output.weight", {4096, uint64_t(kHidden), 1, 1}, T_Q4_K))
            return false;
        if (!req(p + "attn_q.weight", {uint64_t(kHidden), 4096, 1, 1}, T_Q4_K))
            return false;
        if (!req(p + "attn_q_norm.weight", {128, 1, 1}, T_F32)) return false;
        if (!req(p + "attn_v.weight", {uint64_t(kHidden), 1024, 1, 1}, T_Q4_K))
            return false;
        if (!req(p + "ffn_conv_base", {uint64_t(kHidden), 2, 2, 1}, T_F32)) return false;
        if (!req(p + "ffn_conv_proj.weight", {uint64_t(kHidden), 1664, 1, 1}, T_BF16))
            return false;
        if (!req(p + "ffn_down.weight", {uint64_t(kFfn), uint64_t(kHidden), 1, 1}, T_Q4_K))
            return false;
        if (!req(p + "ffn_gate.weight", {uint64_t(kHidden), uint64_t(kFfn), 1, 1}, T_Q4_K))
            return false;
        if (!req(p + "ffn_norm.weight", {uint64_t(kHidden), 1, 1}, T_F32)) return false;
        if (!req(p + "ffn_up.weight", {uint64_t(kHidden), uint64_t(kFfn), 1, 1}, T_Q4_K))
            return false;
    }
    if (matched != dflash::kTensorCount) {
        err = "dflash tensor inventory mismatch";
        return false;
    }
    return true;
}

}  // namespace mg
