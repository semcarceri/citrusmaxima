// Muse Glimmer 1.5 30B unified backend implementation (v1.2 Phase 2B).
//
// Wraps the isolated MG CUDA engine (MgGpu / MgDFlashEngine / suffix drafter /
// MgVisionEncoder / MgSpecPrefixCache) behind q4::server::IGenerationBackend
// and provides the MG chat protocol adapter so src/mg/mg_server.cpp can serve
// through the shared q4::HttpServer + q4::CitrusServer layer.

#include "mg/mg_backend.h"

#include "mg/mg_dflash.h"
#include "mg/mg_gpu.h"
#include "mg/mg_model.h"
#include "mg/mg_spec.h"
#include "mg/mg_suffix.h"
#include "mg/mg_vision.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <vector>

namespace mg {

using q4::server::Json;

namespace {

using Clock = std::chrono::steady_clock;

double now_s() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

uint32_t argmax_logits(const std::vector<float>& logits) {
    uint32_t best = 0;
    float bv = -1e38f;
    for (size_t i = 0; i < logits.size(); ++i) {
        const float v = logits[i];
        if (v > bv) {
            bv = v;
            best = uint32_t(i);
        }
    }
    return best;
}

uint32_t sample_logits(const std::vector<float>& logits, double temperature, double top_p,
                       int top_k, uint64_t seed) {
    if (temperature <= 1e-6 || logits.empty()) return argmax_logits(logits);
    const int V = int(logits.size());
    int k = top_k > 0 ? std::min(top_k, V) : V;
    std::vector<int> idx(static_cast<size_t>(V));
    for (int i = 0; i < V; ++i) idx[size_t(i)] = i;
    if (k < V) {
        std::nth_element(idx.begin(), idx.begin() + k, idx.end(),
                         [&](int a, int b) { return logits[size_t(a)] > logits[size_t(b)]; });
        idx.resize(size_t(k));
    }
    float mx = -1e38f;
    for (int id : idx) mx = std::max(mx, logits[size_t(id)]);
    std::vector<double> probs(idx.size());
    double sum = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        probs[i] = std::exp((double(logits[size_t(idx[i])]) - double(mx)) / temperature);
        sum += probs[i];
    }
    if (!(sum > 0.0)) return argmax_logits(logits);
    for (double& p : probs) p /= sum;
    if (top_p > 0.0 && top_p < 1.0) {
        std::vector<size_t> order(idx.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return probs[a] > probs[b]; });
        double acc = 0.0;
        size_t keep = 0;
        for (size_t oi : order) {
            acc += probs[oi];
            keep++;
            if (acc >= top_p) break;
        }
        keep = std::max<size_t>(1, keep);
        std::vector<double> p2;
        std::vector<int> id2;
        for (size_t j = 0; j < keep; ++j) {
            const size_t oi = order[j];
            p2.push_back(probs[oi]);
            id2.push_back(idx[oi]);
        }
        double s2 = 0.0;
        for (double p : p2) s2 += p;
        std::mt19937_64 rng(seed ? seed : (uint64_t)now_s());
        std::uniform_real_distribution<double> u(0.0, s2);
        const double r = u(rng);
        double acc2 = 0.0;
        for (size_t j = 0; j < p2.size(); ++j) {
            acc2 += p2[j];
            if (r <= acc2 || j + 1 == p2.size()) return uint32_t(id2[j]);
        }
    }
    std::mt19937_64 rng(seed ? seed : (uint64_t)now_s());
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double r = u(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc || i + 1 == probs.size()) return uint32_t(idx[i]);
    }
    return argmax_logits(logits);
}

struct MgGenParams {
    int max_tokens = 256;
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    int64_t seed = -1;
    bool ignore_eos = false;
    std::vector<uint32_t> stop_ids;
};

struct MgGenResult {
    bool cancelled = false;
    bool stopped_eos = false;
    bool hit_length = false;
    bool stop_hit = false;
    int emitted = 0;
    double prefill_s = 0.0;
    double ttft_s = 0.0;
    double decode_s = 0.0;
    double decode_tok_s = 0.0;
    int stop_token = -1;
    bool spec_active = false;
    uint64_t spec_rounds = 0;
    uint64_t spec_dflash_rounds = 0;
    uint64_t spec_suffix_rounds = 0;
    uint64_t spec_hybrid_rounds = 0;
    uint64_t spec_proposed = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_verify_tokens = 0;
    double spec_accept_rate = 0.0;
    double spec_mean_accepted_len = 0.0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;
    int cached_tokens = 0;
    double prefix_hit_pct = 0.0;
    std::string prefill_mode = "cold";
    double prefill_tok_s = 0.0;
    double effective_prefill_tok_s = 0.0;
};

bool collect_image_refs_mg(const Json& messages, std::vector<std::string>& refs,
                           std::string& err) {
    refs.clear();
    if (!messages.is_array()) return true;
    for (const auto& mj : messages.arr) {
        if (!mj.is_object()) continue;
        const Json* c = mj.find("content");
        if (!c || !c->is_array()) continue;
        for (const auto& part : c->arr) {
            if (!part.is_object()) continue;
            const std::string tp = part.get_string("type");
            if (tp != "image" && tp != "input_image" && tp != "image_url") continue;
            std::string ref;
            if (const Json* iu = part.find("image_url")) {
                if (iu->is_string()) ref = iu->s;
                else if (iu->is_object()) {
                    ref = iu->get_string("url");
                    if (ref.empty()) ref = iu->get_string("image_url");
                }
            }
            if (ref.empty()) {
                if (const Json* im = part.find("image")) {
                    if (im->is_string()) ref = im->s;
                    else if (im->is_object()) {
                        ref = im->get_string("url");
                        if (ref.empty()) {
                            if (const Json* iu2 = im->find("image_url")) {
                                if (iu2->is_string()) ref = iu2->s;
                                else if (iu2->is_object()) ref = iu2->get_string("url");
                            }
                        }
                    }
                }
            }
            if (ref.empty()) ref = part.get_string("url");
            if (ref.empty()) {
                err = "image content part missing url (expected data: URI or base64)";
                return false;
            }
            refs.push_back(std::move(ref));
        }
    }
    return true;
}

// Streaming response parser for Muse Glimmer's assistant block protocol
// (`assistant to=self` reasoning + visible content + <atem:function_calls>).
class MgChatStreamParser final : public q4::server::IChatStreamParser {
public:
    void feed_text(std::string_view text,
                   std::vector<q4::server::Tokenizer::StreamDelta>& out) override {
        const srv::MgAssistantParser::Delta d = parser_.feed(text);
        if (!d.reasoning.empty() || !d.content.empty()) {
            q4::server::Tokenizer::StreamDelta sd;
            sd.reasoning = d.reasoning;
            sd.content = d.content;
            out.push_back(std::move(sd));
        }
    }
    void finish(std::vector<q4::server::Tokenizer::StreamDelta>& out) override {
        const srv::MgAssistantParser::Delta d = parser_.finish();
        q4::server::Tokenizer::StreamDelta sd;
        sd.reasoning = d.reasoning;
        sd.content = d.content;
        for (const auto& c : parser_.tool_calls()) {
            q4::server::Tokenizer::ToolCallResult tc;
            tc.id = c.id;
            tc.name = c.name;
            tc.arguments = c.arguments;
            tc.arguments_json = q4::server::dump_json(c.arguments);
            sd.tool_calls.push_back(std::move(tc));
        }
        if (!sd.reasoning.empty() || !sd.content.empty() || !sd.tool_calls.empty()) {
            out.push_back(std::move(sd));
        }
    }
    bool in_reasoning() const override { return false; }
    bool malformed_tool_call() const override { return false; }
    bool incomplete_tool_call() const override { return false; }

private:
    srv::MgAssistantParser parser_;
};

class MgChatProtocolImpl final : public q4::server::IChatProtocol {
public:
    MgChatProtocolImpl() = default;
    void configure(const MgTokenizer* tok, const MgBackendOptions& opts) {
        tok_ = tok;
        opts_ = opts;
    }

    bool extract_reasoning_effort(const Json& body, std::string& out_effort,
                                  bool& out_present, std::string& err) const override {
        out_effort.clear();
        out_present = false;
        const Json* re = body.find("reasoning_effort");
        if (!re) re = body.find("reasoningEffort");
        if (!re) {
            const Json* rj = body.find("reasoning");
            if (rj && rj->is_object()) re = rj->find("effort");
        }
        if (!re || re->is_null()) return true;
        if (!re->is_string()) {
            err = "reasoning_effort must be a string";
            return false;
        }
        out_effort = re->s;
        out_present = true;
        err.clear();
        return true;
    }

    bool build_chat_prompt(const Json& body, const Json& messages,
                           const std::string& normalized_effort,
                           std::vector<uint32_t>& out_prompt,
                           std::vector<std::string>& out_image_refs,
                           bool& out_thinking_on, std::string& err) const override {
        if (!tok_) {
            err = "tokenizer not initialized";
            return false;
        }
        std::vector<std::string> refs;
        if (!collect_image_refs_mg(messages, refs, err)) return false;
        srv::MgRenderOptions ro;
        ro.reasoning_effort = normalized_effort;
        ro.cutoff_date = opts_.cutoff_date;
        ro.current_date = opts_.current_date;
        ro.add_generation_prompt = true;
        const Json* tools = body.find("tools");
        if (tools && tools->is_array()) ro.tools = tools;
        const Json* rf = body.find("response_format");
        if (rf && rf->is_object()) ro.response_format = rf;
        std::string prompt_text;
        if (!srv::render_chat(messages, ro, prompt_text, err)) return false;
        out_prompt = tok_->tokenize(prompt_text, false, true);
        if (out_prompt.empty()) {
            err = "rendered prompt tokenized to empty sequence";
            return false;
        }
        out_image_refs = std::move(refs);
        out_thinking_on = true;
        err.clear();
        return true;
    }

    bool encode_completion_prompt(const Json& prompt_json,
                                  std::vector<uint32_t>& out_ids,
                                  std::string& err) const override {
        out_ids.clear();
        if (!tok_) {
            err = "tokenizer not initialized";
            return false;
        }
        if (prompt_json.is_string()) {
            out_ids = tok_->tokenize(prompt_json.s, true, true);
            err.clear();
            return true;
        }
        if (prompt_json.is_array()) {
            if (prompt_json.arr.empty()) {
                err = "prompt array is empty";
                return false;
            }
            bool all_int = true, all_str = true;
            for (const Json& item : prompt_json.arr) {
                if (!item.is_int()) all_int = false;
                if (!item.is_string()) all_str = false;
            }
            if (all_int) {
                const int vocab = int(tok_->vocab_size());
                for (const Json& item : prompt_json.arr) {
                    const int64_t id = item.as_int(-1);
                    if (id < 0 || id >= vocab) {
                        err = "prompt token id out of range";
                        return false;
                    }
                    out_ids.push_back(uint32_t(id));
                }
                err.clear();
                return true;
            }
            if (all_str && prompt_json.arr.size() == 1) {
                out_ids = tok_->tokenize(prompt_json.arr[0].s, true, true);
                err.clear();
                return true;
            }
            err = "only a single string prompt or one token-id array is supported";
            return false;
        }
        err = "prompt must be a string or array";
        return false;
    }

    std::string token_bytes(uint32_t id) const override {
        return tok_ ? tok_->token_bytes(id) : std::string();
    }
    std::string completion_token_bytes(uint32_t id) const override {
        if (!tok_ || tok_->is_special(id)) return std::string();
        return tok_->token_bytes(id);
    }
    std::unique_ptr<q4::server::IChatStreamParser> make_stream_parser(
        bool thinking_on) const override {
        (void)thinking_on;
        return std::make_unique<MgChatStreamParser>();
    }
    bool supports_tool_choice() const override { return false; }
    bool preserve_tool_call_ids() const override { return true; }
    int count_reasoning_tokens(const std::string& text, int fallback) const override {
        (void)fallback;
        return int(std::count(text.begin(), text.end(), ' '));
    }

private:
    const MgTokenizer* tok_ = nullptr;
    MgBackendOptions opts_;
};

struct MgVisionPayload {
    std::vector<vision::MkVisionEncodeResult> encs;
    std::vector<MgVisionSpan> spans;
};

Json vision_cache_json(const vision::MkVisionCacheStats& vs, bool include_max) {
    Json vc = Json::object();
    vc.set("hits", Json::integer(int64_t(vs.hits)));
    vc.set("misses", Json::integer(int64_t(vs.misses)));
    vc.set("evictions", Json::integer(int64_t(vs.evictions)));
    vc.set("entries", Json::integer(int64_t(vs.entries)));
    vc.set("bytes", Json::integer(int64_t(vs.bytes)));
    if (include_max) {
        vc.set("max_entries", Json::integer(int64_t(vs.max_entries)));
        vc.set("max_bytes", Json::integer(int64_t(vs.max_bytes)));
    }
    return vc;
}

}  // namespace

struct MgGenerationBackend::Impl {
    explicit Impl(MgBackendOptions opts) : opts_(std::move(opts)) {
        protocol_.configure(nullptr, opts_);
    }

    bool init(std::string& err) {
        if (opts_.model_path.empty()) {
            err = "--model PATH is required";
            return false;
        }
        if (!model_.open_main(opts_.model_path, err)) return false;
        bool want_dflash = false;
        if (opts_.dflash) {
            if (opts_.dflash_model.empty()) {
                err = "--dflash requires --dflash-model PATH";
                return false;
            }
            std::ifstream f(opts_.dflash_model, std::ios::binary);
            if (!f.good()) {
                err = "DFlash-2 drafter not found: " + opts_.dflash_model;
                return false;
            }
            want_dflash = true;
        }
        const bool want_suffix =
            !opts_.no_suffix && (want_dflash || opts_.suffix_explicit);
        MgGpuOptions go;
        go.max_ctx = opts_.max_ctx;
        go.kv_mode = opts_.kv_mode == "k8v4rot" ? KvMode::K8V4Rot : KvMode::Fp16;
        go.max_chunk = std::min(2048, opts_.max_ctx);
        go.head_block_rows = 4096;
        go.profile = false;
        go.verbose = opts_.verbose;
        go.no_graphs = opts_.no_graphs;
        go.dflash_taps = want_dflash;
        go.prefill_s8_coarse = opts_.prefill_s8_coarse && !opts_.prefill_fp16;
        go.s8_group = opts_.s8_group;
        go.s8_magic = opts_.s8_magic;
        if (!gpu_.init(model_, go, err)) return false;
        if (!gpu_.prepare_decode(err)) {
            std::fprintf(stderr, "[mg-server] prepare_decode warning: %s\n", err.c_str());
            err.clear();
        }
        const MgTokenizer& tk = model_.tokenizer();
        if (tk.chat_template().size() < 1000) {
            std::fprintf(stderr, "[mg-server] warning: chat template missing/short in GGUF\n");
        }
        if (want_dflash) {
            if (cudaStreamCreateWithFlags(&dflash_stream_, cudaStreamNonBlocking) !=
                cudaSuccess) {
                err = "DFlash-2 cudaStreamCreate failed";
                return false;
            }
            dflash_.reset(new df::MgDFlashEngine());
            if (!dflash_->load(opts_.dflash_model, err)) {
                err = "DFlash-2 load failed: " + err;
                return false;
            }
            const MgTensor* tie = model_.token_embd();
            if (!tie || tie->type != T_BF16) {
                err = "token_embd BF16 host tensor missing";
                return false;
            }
            const uint8_t* head_soa = gpu_.head_soa_ptr();
            if (!head_soa) {
                err = "shared lm_head SoA not built (IQ4_XS required)";
                return false;
            }
            if (!dflash_->attach_shared_embed_and_head(
                    reinterpret_cast<const uint16_t*>(tie->data), head_soa, kVocab,
                    kHidden, dflash_stream_, err)) {
                err = "DFlash-2 attach failed: " + err;
                return false;
            }
            if (!dflash_->set_rope_table(gpu_.rope_cos_ptr(), gpu_.rope_sin_ptr(),
                                         gpu_.rope_table_rows(), err)) {
                err = "DFlash-2 rope table failed: " + err;
                return false;
            }
            if (!dflash_->capture_graph(dflash_stream_, err)) {
                err = "DFlash-2 capture_graph failed: " + err;
                return false;
            }
            dflash_loaded_ = true;
        }
        const bool spec_on = dflash_loaded_ || want_suffix;
        if (spec_on) {
            spec_runner_.reset(new MgSpecRunner(
                gpu_, dflash_loaded_ ? dflash_.get() : nullptr, dflash_stream_,
                want_suffix ? &suffix_ : nullptr, want_suffix ? &selector_ : nullptr));
            spec_runner_->set_adaptive_verify(opts_.adaptive_t);
            if (!spec_runner_->warmup(err)) {
                err = "spec warmup failed: " + err;
                return false;
            }
        }
        suffix_enabled_ = want_suffix;
        dflash_configured_ = want_dflash;
        if (!opts_.no_vision && !opts_.mmproj.empty()) {
            if (opts_.vision_resident) {
                std::fprintf(stderr,
                             "[mg-server] note: --vision-resident is not implemented in M4; "
                             "using dynamic host-mmap vision (0 MiB idle VRAM)\n");
            }
            vision_.reset(new vision::MgVisionEncoder());
            vision::MkVisionOptions vo;
            vo.verbose = opts_.verbose;
            if (!vision_->load(opts_.mmproj, vo, err)) {
                vision_.reset();
                err = "vision load failed: " + err;
                return false;
            }
            if (!opts_.no_module_warmup) {
                vision::mg_vision_cuda_warmup();
                if (cudaGetLastError() != cudaSuccess) {
                    err = "vision: cuda module warmup failed";
                    vision_.reset();
                    return false;
                }
            }
        }
        std::fprintf(stderr, "[mg-server] drafter: %s (dflash_loaded=%d suffix=%d spec=%d)\n",
                     drafter_label().c_str(), dflash_loaded_ ? 1 : 0, suffix_enabled_ ? 1 : 0,
                     spec_runner_ ? 1 : 0);
        if (dflash_loaded_) {
            const df::MgDFlashInfo di = dflash_->info();
            std::fprintf(stderr,
                         "[mg-server] dflash-2: gpu_w=%.3f GB screen=%.3f GB host_cb=%.3f GB "
                         "load=%.2fs attach=%.2fs\n",
                         double(di.gpu_weight_bytes) / 1e9,
                         double(di.gpu_screen_bytes) / 1e9,
                         double(di.selector_host_bytes) / 1e9, di.load_s, di.attach_s);
        }
        protocol_.configure(&model_.tokenizer(), opts_);
        {
            std::lock_guard<std::mutex> lk(telemetry_mu_);
            vision_cache_snapshot_ =
                vision_ ? vision_->cache_stats() : vision::MkVisionCacheStats{};
        }
        initialized_ = true;
        err.clear();
        return true;
    }

    void shutdown() {
        initialized_ = false;
    }

    bool ready() const { return initialized_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return std::min(2048, opts_.max_ctx); }
    int kv_used_tokens() const {
        return std::min(opts_.max_ctx, gpu_.position());
    }
    bool vision_ready() const { return vision_ && vision_->ready(); }
    bool dflash_configured() const { return dflash_configured_; }
    bool dflash_loaded() const { return dflash_loaded_; }
    bool suffix_enabled() const { return suffix_enabled_; }
    bool spec_active() const { return spec_runner_ != nullptr; }
    bool adaptive_t() const {
        return spec_runner_ != nullptr && spec_runner_->adaptive_verify();
    }
    std::string drafter_label() const {
        if (dflash_loaded_ && suffix_enabled_) return "dflash2+suffix";
        if (dflash_loaded_) return "dflash2";
        if (suffix_enabled_) return "suffix";
        return "none";
    }
    std::string prefill_label() const {
        if (!(opts_.prefill_s8_coarse && !opts_.prefill_fp16)) return "fp16";
        char buf[48];
        std::snprintf(buf, sizeof(buf), "w8a8-g%d%s", opts_.s8_group,
                      opts_.s8_magic ? "-magic" : "-exact");
        return std::string(buf);
    }
    void snapshot_vision_cache() {
        if (!vision_) return;
        const vision::MkVisionCacheStats vs = vision_->cache_stats();
        std::lock_guard<std::mutex> lk(telemetry_mu_);
        vision_cache_snapshot_ = vs;
    }
    vision::MkVisionCacheStats vision_cache_stats() const {
        std::lock_guard<std::mutex> lk(telemetry_mu_);
        return vision_cache_snapshot_;
    }

    bool prepare_multimodal(const q4::server::GenRequest& req,
                            q4::server::MultimodalPrep& out, std::string& err) {
        out = q4::server::MultimodalPrep{};
        const size_t n_img = req.image_refs.size();
        if (n_img == 0) {
            out.expanded_tokens = req.prompt_tokens;
            out.prefix_key = req.prompt_tokens;
            err.clear();
            return true;
        }
        if (!vision_ready()) {
            err = "image input requires --mmproj <path> (dynamic vision disabled on this server)";
            return false;
        }
        auto payload = std::make_shared<MgVisionPayload>();
        payload->encs.reserve(n_img);
        const double tv0 = now_s();
        size_t hit_count = 0;
        int merged_total = 0;
        vision::MgVisionEncoder* encp = vision_.get();
        for (size_t i = 0; i < n_img; ++i) {
            vision::MkVisionEncodeResult enc;
            std::string verr;
            const double te0 = now_s();
            if (!encp || !encp->encode_image_ref(req.image_refs[i], enc, verr,
                                                 opts_.image_root)) {
                err = "image encode (" + std::to_string(i) + "): " +
                      (verr.empty() ? "failed" : verr);
                return false;
            }
            const double ems = (now_s() - te0) * 1000.0;
            if (enc.cache_hit) ++hit_count;
            merged_total += enc.n_merged;
            std::fprintf(stderr,
                         "[mg-server] vision image=%zu/%zu grid=%dx%d n_merged=%d "
                         "cache=%s encode_ms=%.1f total_ms=%.1f\n",
                         i + 1, n_img, enc.grid_w, enc.grid_h, enc.n_merged,
                         enc.cache_hit ? "HIT" : "MISS", ems, enc.total_ms);
            std::fflush(stderr);
            payload->encs.push_back(std::move(enc));
        }
        std::vector<int> patch_pos;
        for (size_t i = 0; i < req.prompt_tokens.size(); ++i) {
            if (req.prompt_tokens[i] == kTokPatch) patch_pos.push_back(int(i));
        }
        if (patch_pos.size() != payload->encs.size()) {
            err = "image prompt expansion: <|patch|> placeholder count (" +
                  std::to_string(patch_pos.size()) + ") does not match image parts (" +
                  std::to_string(payload->encs.size()) + ")";
            return false;
        }
        std::vector<uint32_t> expanded;
        expanded.reserve(req.prompt_tokens.size() + size_t(merged_total));
        payload->spans.reserve(payload->encs.size());
        size_t img_idx = 0;
        for (uint32_t tok : req.prompt_tokens) {
            if (tok == kTokPatch) {
                const vision::MkVisionEncodeResult& enc = payload->encs[img_idx++];
                const int n = enc.n_merged;
                if (n <= 0 ||
                    enc.embedding.rows.size() !=
                        size_t(n) * size_t(vision::kProjection)) {
                    err = "vision embedding shape mismatch";
                    return false;
                }
                MgVisionSpan sp;
                sp.start = int(expanded.size());
                sp.count = n;
                sp.rows = enc.embedding.rows.data();
                payload->spans.push_back(sp);
                expanded.insert(expanded.end(), size_t(n), kTokPatch);
            } else {
                expanded.push_back(tok);
            }
        }
        if (expanded.size() >= size_t(opts_.max_ctx)) {
            err = "prompt exceeds max_ctx after image expansion (" +
                  std::to_string(expanded.size()) + " >= " +
                  std::to_string(opts_.max_ctx) + ")";
            return false;
        }
        out.expanded_tokens = std::move(expanded);
        out.prefix_key = out.expanded_tokens;
        out.image_count = int(n_img);
        out.image_tokens = merged_total;
        out.vision_s = now_s() - tv0;
        out.vision_all_hit = (hit_count == n_img);
        out.vision_cache_hit = out.vision_all_hit;
        out.payload = payload;
        snapshot_vision_cache();
        std::fprintf(stderr,
                     "[mg-server] vision request: images=%zu cache_hits=%zu "
                     "vision_tokens=%d prompt_tokens=%zu encode_wall_ms=%.1f\n",
                     n_img, hit_count, merged_total, out.expanded_tokens.size(),
                     out.vision_s * 1000.0);
        std::fflush(stderr);
        err.clear();
        return true;
    }

    bool generate(const q4::server::GenRequest& req,
                  const q4::server::GenCallbacks& cb,
                  q4::server::GenerationMetrics& out, std::string& err) {
        if (!initialized_) {
            err = "engine not initialized";
            return false;
        }
        if (!req.image_refs.empty() && req.multimodal == nullptr) {
            err = "multimodal preparation missing";
            return false;
        }
        const MgVisionPayload* vp = nullptr;
        std::vector<uint32_t> local_prompt;
        if (req.multimodal != nullptr) {
            local_prompt = req.multimodal->expanded_tokens;
            vp = static_cast<const MgVisionPayload*>(req.multimodal->payload.get());
        } else {
            local_prompt = req.prompt_tokens;
        }
        if (local_prompt.empty()) {
            err = "empty prompt";
            return false;
        }
        const int P = int(local_prompt.size());
        if (P >= opts_.max_ctx) {
            err = "prompt exceeds max_ctx";
            return false;
        }
        MgGenParams gp;
        gp.max_tokens = req.max_tokens;
        gp.temperature = req.temperature;
        gp.top_p = req.top_p;
        gp.top_k = req.top_k;
        gp.seed = req.seed;
        gp.ignore_eos = req.ignore_eos;
        gp.stop_ids = req.stop_token_ids;

        bool client_cancel = false;
        auto engine_cb = [&](uint32_t tok) -> bool {
            if (cb.is_cancelled && cb.is_cancelled()) {
                client_cancel = true;
                return false;
            }
            if (cb.on_token && !cb.on_token(tok, 0)) {
                if (cb.is_cancelled && cb.is_cancelled()) client_cancel = true;
                return false;
            }
            if (cb.on_round_flush) cb.on_round_flush();
            return true;
        };
        auto progress_cb = [&](const q4::server::GenLiveProgress& lp) {
            if (cb.on_progress) cb.on_progress(lp);
        };
        int last_progress_emitted = 0;
        const std::vector<MgVisionSpan>* spans =
            (vp && !vp->spans.empty()) ? &vp->spans : nullptr;

        MgGenResult res;
        bool run_ok = true;
        if (spec_runner_) {
            MgSpecParams sp;
            sp.max_tokens = gp.max_tokens;
            sp.temperature = gp.temperature;
            sp.top_p = gp.top_p;
            sp.top_k = gp.top_k;
            sp.seed = gp.seed;
            sp.ignore_eos = gp.ignore_eos;
            sp.stop_ids = gp.stop_ids;
            MgSpecGenResult sr;
            MgSpecLiveProgressFn progress;
            if (cb.on_progress) {
                progress = [&](const MgSpecLiveProgress& lp) {
                    q4::server::GenLiveProgress p;
                    p.prompt_done = lp.prefill_done;
                    p.prompt_total = lp.prefill_total;
                    p.cached_tokens = lp.cached_tokens;
                    p.prefill_elapsed_s = lp.prefill_elapsed_s;
                    p.prefill_complete = lp.prefill_complete;
                    p.emitted = lp.emitted;
                    p.spec_rounds = lp.rounds;
                    p.spec_proposed = lp.proposed;
                    p.spec_accepted = lp.accepted;
                    progress_cb(p);
                    if (p.emitted > last_progress_emitted) {
                        last_progress_emitted = p.emitted;
                        if (cb.on_round_flush) cb.on_round_flush();
                    }
                };
            }
            if (!spec_runner_->run(local_prompt, sp, engine_cb, sr, err, spans, progress,
                                   &prefix_cache_)) {
                return false;
            }
            res.cancelled = sr.cancelled;
            res.stopped_eos = sr.stopped_eos;
            res.hit_length = sr.hit_length;
            res.stop_hit = sr.stop_hit;
            res.emitted = sr.emitted;
            res.prefill_s = sr.prefill_s;
            res.ttft_s = sr.ttft_s;
            res.decode_s = sr.decode_s;
            res.decode_tok_s = sr.decode_tok_s;
            res.stop_token = sr.stop_token;
            res.spec_active = sr.spec_active;
            res.spec_rounds = sr.rounds;
            res.spec_dflash_rounds = sr.dflash_rounds;
            res.spec_suffix_rounds = sr.suffix_rounds;
            res.spec_hybrid_rounds = sr.hybrid_rounds;
            res.spec_proposed = sr.proposed_drafts;
            res.spec_accepted = sr.accepted_drafts;
            res.spec_verify_tokens = sr.verify_tokens;
            res.spec_accept_rate = sr.acceptance();
            res.spec_mean_accepted_len = sr.mean_accepted_len();
            res.spec_draft_ms = sr.draft_ms;
            res.spec_verify_ms = sr.verify_ms;
            res.spec_commit_ms = sr.commit_ms;
            res.cached_tokens = sr.cached_tokens;
            res.prefix_hit_pct = sr.prefix_hit_pct;
            res.prefill_mode = sr.prefill_mode;
            res.prefill_tok_s = sr.prefill_tok_s;
            res.effective_prefill_tok_s = sr.effective_prefill_tok_s;
        } else {
            const auto t0 = Clock::now();
            auto prefill_progress = [&](const MgPrefillProgress& pp) {
                if (!cb.on_progress) return;
                q4::server::GenLiveProgress p;
                p.prompt_done = pp.done;
                p.prompt_total = pp.total;
                p.cached_tokens = 0;
                p.prefill_elapsed_s = pp.elapsed_s;
                p.prefill_complete = false;
                p.emitted = res.emitted;
                progress_cb(p);
            };
            gpu_.reset_kv();
            int last_T = 0;
            if (!mg_gpu_prefill_prompt(gpu_, local_prompt.data(), P,
                                       spans ? spans->data() : nullptr,
                                       spans ? int(spans->size()) : 0, last_T, err,
                                       prefill_progress)) {
                return false;
            }
            if (!gpu_.compute_final_norm(last_T, true, false, err)) return false;
            std::vector<float> logits;
            int argmax = 0;
            if (!gpu_.head_gemv_row(last_T - 1, &logits, argmax, err)) return false;
            const double prefill_s =
                std::chrono::duration<double>(Clock::now() - t0).count();
            res.prefill_s = prefill_s;
            res.ttft_s = prefill_s;
            res.cached_tokens = 0;
            res.prefix_hit_pct = 0.0;
            res.prefill_mode = "cold";
            res.prefill_tok_s = prefill_s > 1e-9 ? double(P) / prefill_s : 0.0;
            res.effective_prefill_tok_s = res.prefill_tok_s;
            if (cb.on_progress) {
                q4::server::GenLiveProgress p;
                p.prompt_done = P;
                p.prompt_total = P;
                p.cached_tokens = 0;
                p.prefill_elapsed_s = prefill_s;
                p.prefill_complete = true;
                p.emitted = res.emitted;
                progress_cb(p);
            }
            const auto td0 = Clock::now();
            const int max_tokens = std::max(1, gp.max_tokens);
            const MgTokenizer& tk = model_.tokenizer();
            const uint32_t eos = tk.eos_id();
            const uint32_t eot = tk.eot_id();
            for (int step = 0; step < max_tokens; ++step) {
                uint32_t tok = 0;
                if (gp.temperature <= 1e-6) {
                    tok = uint32_t(argmax);
                } else {
                    const uint64_t seed =
                        gp.seed >= 0
                            ? uint64_t(gp.seed) + uint64_t(step) * 6364136223846793005ull
                            : 0;
                    tok = sample_logits(logits, gp.temperature, gp.top_p, gp.top_k, seed);
                }
                bool is_stop = false;
                if (!gp.ignore_eos && (tok == eos || tok == eot)) is_stop = true;
                for (uint32_t sid : gp.stop_ids) {
                    if (tok == sid) is_stop = true;
                }
                if (is_stop) {
                    res.stopped_eos = (tok == eos || tok == eot);
                    res.stop_token = int(tok);
                    res.hit_length = false;
                    break;
                }
                if (!engine_cb(tok)) {
                    res.cancelled = true;
                    res.emitted++;
                    break;
                }
                res.emitted++;
                if (step + 1 >= max_tokens) {
                    res.hit_length = true;
                    break;
                }
                if (gpu_.position() + 1 > opts_.max_ctx) {
                    res.hit_length = true;
                    break;
                }
                if (!gpu_.decode_step(tok, &logits, argmax, err)) return false;
            }
            const double dec_s =
                std::chrono::duration<double>(Clock::now() - td0).count();
            res.decode_s = dec_s;
            res.decode_tok_s =
                dec_s > 1e-6 ? double(std::max(0, res.emitted - 1)) / dec_s : 0.0;
        }
        (void)run_ok;
        // Distinguish normal stop-string callback termination from an actual
        // client-disconnect cancellation.
        if (res.cancelled && !client_cancel) res.cancelled = false;
        if (spec_runner_) {
            prefix_hits_.store(prefix_cache_.turns_warm + prefix_cache_.turns_partial,
                               std::memory_order_relaxed);
            prefix_misses_.store(prefix_cache_.turns_cold, std::memory_order_relaxed);
            prompt_ends_used_.store(prefix_cache_.anchor_valid ? 1 : 0,
                                    std::memory_order_relaxed);
        }
        snapshot_vision_cache();

        out = q4::server::GenerationMetrics{};
        out.prompt_tokens = P;
        out.gen_tokens = res.emitted;
        out.prefill_s = res.prefill_s;
        out.prefill_tok_s = res.prefill_tok_s;
        out.ttft_s = res.ttft_s;
        out.decode_s = res.decode_s;
        out.decode_tok_s = res.decode_tok_s;
        out.decode_ms_per_tok =
            res.emitted > 0 ? res.decode_s * 1000.0 / double(std::max(1, res.emitted)) : 0.0;
        out.spec_active = res.spec_active;
        out.spec_accept_rate = res.spec_accept_rate;
        out.prefix_hit = res.cached_tokens > 0;
        out.prefix_hit_tokens = res.cached_tokens;
        out.cached_tokens = res.cached_tokens;
        out.prefix_hit_pct = res.prefix_hit_pct;
        out.prefill_mode = res.prefill_mode.empty() ? "cold" : res.prefill_mode;
        out.effective_prefill_tok_s = res.effective_prefill_tok_s;
        out.stopped_on_eos = res.stopped_eos;
        out.hit_max_tokens = res.hit_length;
        out.cancelled = res.cancelled;
        out.spec_rounds = res.spec_rounds;
        out.spec_dflash_rounds = res.spec_dflash_rounds;
        out.spec_suffix_rounds = res.spec_suffix_rounds;
        out.spec_hybrid_rounds = res.spec_hybrid_rounds;
        out.spec_proposed = res.spec_proposed;
        out.spec_accepted = res.spec_accepted;
        out.spec_verify_tokens = res.spec_verify_tokens;
        out.spec_mean_accepted_len = res.spec_mean_accepted_len;
        out.spec_draft_ms = res.spec_draft_ms;
        out.spec_verify_ms = res.spec_verify_ms;
        out.spec_commit_ms = res.spec_commit_ms;
        if (req.multimodal != nullptr) {
            out.vision_s = req.multimodal->vision_s;
            out.vision_cache_hit = req.multimodal->vision_cache_hit;
            out.vision_tokens = req.multimodal->image_tokens;
        }
        if (client_cancel || res.cancelled) {
            out.cancelled = true;
            err = "cancelled";
            return false;
        }
        err.clear();
        return true;
    }

    MgBackendOptions opts_;
    MgModel model_;
    MgGpu gpu_;
    std::unique_ptr<df::MgDFlashEngine> dflash_;
    cudaStream_t dflash_stream_ = nullptr;
    MgSuffixDrafter suffix_;
    MgSpecSelector selector_;
    MgSpecPrefixCache prefix_cache_;
    std::unique_ptr<MgSpecRunner> spec_runner_;
    std::unique_ptr<vision::MgVisionEncoder> vision_;
    MgChatProtocolImpl protocol_;
    bool initialized_ = false;
    bool dflash_configured_ = false;
    bool dflash_loaded_ = false;
    bool suffix_enabled_ = false;
    mutable std::mutex telemetry_mu_;
    vision::MkVisionCacheStats vision_cache_snapshot_;
    std::atomic<int> prompt_ends_used_{0};
    std::atomic<uint64_t> prefix_hits_{0};
    std::atomic<uint64_t> prefix_misses_{0};
};

MgGenerationBackend::MgGenerationBackend(MgBackendOptions opts)
    : impl_(std::make_unique<Impl>(std::move(opts))) {}

MgGenerationBackend::~MgGenerationBackend() = default;

bool MgGenerationBackend::init(std::string& err) { return impl_->init(err); }

bool MgGenerationBackend::is_ready(std::string* err) const {
    if (!impl_->ready()) {
        if (err) *err = "engine not initialized";
        return false;
    }
    return true;
}

void MgGenerationBackend::reset_sequence() {
    impl_->prefix_cache_.invalidate_all();
    impl_->prompt_ends_used_.store(0, std::memory_order_relaxed);
    impl_->prefix_hits_.store(0, std::memory_order_relaxed);
    impl_->prefix_misses_.store(0, std::memory_order_relaxed);
}

std::string MgGenerationBackend::model_name() const { return impl_->opts_.display_model; }
int MgGenerationBackend::max_seq_len() const { return impl_->opts_.max_ctx; }
int MgGenerationBackend::vocab_size() const { return kVocab; }
std::string MgGenerationBackend::drafter_label() const { return impl_->drafter_label(); }

q4::server::BackendCapabilities MgGenerationBackend::capabilities() const {
    q4::server::BackendCapabilities caps;
    caps.family_id = "muse_glimmer";
    caps.is_moe = false;
    caps.supports_prefix_cache = false;
    caps.supports_session_snapshots = false;
    caps.supports_vision = !impl_->opts_.no_vision && !impl_->opts_.mmproj.empty();
    caps.drafter_label = impl_->drafter_label();
    caps.config_hash = impl_->opts_.config_hash;
    caps.server_version = "0.1.0-m8";
    caps.reports_prefix_stats = true;
    return caps;
}

q4::server::BackendStatsSnapshot MgGenerationBackend::stats_snapshot() const {
    q4::server::BackendStatsSnapshot snap;
    snap.is_moe = false;
    snap.hot_experts = 0;
    snap.total_experts = 0;
    snap.prompt_ends_used = impl_->prompt_ends_used_.load(std::memory_order_relaxed);
    snap.prompt_ends_max = 1;
    snap.prefix_hits = impl_->prefix_hits_.load(std::memory_order_relaxed);
    snap.prefix_misses = impl_->prefix_misses_.load(std::memory_order_relaxed);
    return snap;
}

const q4::server::ChatDialect& MgGenerationBackend::chat_dialect() const {
    return q4::server::muse_glimmer_chat_dialect();
}

const q4::server::IChatProtocol* MgGenerationBackend::chat_protocol() const {
    return &impl_->protocol_;
}

std::string MgGenerationBackend::engine_label() const { return "mg"; }
std::string MgGenerationBackend::server_version() const { return "0.1.0-m8"; }

q4::server::Json MgGenerationBackend::health_extra() const {
    Json j = Json::object();
    j.set("engine", Json::str("mg"));
    j.set("model", Json::str(impl_->opts_.served_model));
    j.set("max_ctx", Json::integer(impl_->opts_.max_ctx));
    j.set("kv_mode", Json::str(impl_->opts_.kv_mode));
    j.set("dflash_configured", Json::boolean(impl_->dflash_configured()));
    j.set("dflash_loaded", Json::boolean(impl_->dflash_loaded()));
    j.set("suffix_enabled", Json::boolean(impl_->suffix_enabled()));
    j.set("spec_active", Json::boolean(impl_->spec_active()));
    j.set("adaptive_t", Json::boolean(impl_->adaptive_t()));
    j.set("drafter", Json::str(impl_->drafter_label()));
    j.set("prefill", Json::str(impl_->prefill_label()));
    const bool vision_on = impl_->vision_ready();
    j.set("vision", Json::boolean(vision_on));
    j.set("vision_mode", Json::str(vision_on ? "dynamic" : "disabled"));
    j.set("vision_cache",
          vision_cache_json(impl_->vision_cache_stats(), false));
    j.set("version", Json::str("0.1.0-m8"));
    return j;
}

q4::server::Json MgGenerationBackend::stats_extra() const {
    Json j = Json::object();
    j.set("model_path", Json::str(impl_->opts_.model_path));
    j.set("prefill", Json::str(impl_->prefill_label()));
    const bool vision_on = impl_->vision_ready();
    j.set("vision", Json::boolean(vision_on));
    j.set("vision_mode", Json::str(vision_on ? "dynamic" : "disabled"));
    {
        Json dr = Json::object();
        dr.set("label", Json::str(impl_->drafter_label()));
        dr.set("dflash_loaded", Json::boolean(impl_->dflash_loaded()));
        dr.set("suffix_enabled", Json::boolean(impl_->suffix_enabled()));
        j.set("drafter", std::move(dr));
    }
    {
        Json sp = Json::object();
        sp.set("active", Json::boolean(impl_->spec_active()));
        sp.set("configured_dflash", Json::boolean(impl_->dflash_loaded()));
        sp.set("configured_suffix", Json::boolean(impl_->suffix_enabled()));
        sp.set("adaptive_t", Json::boolean(impl_->adaptive_t()));
        j.set("spec", std::move(sp));
    }
    return j;
}

bool MgGenerationBackend::prepare_multimodal(const q4::server::GenRequest& req,
                                             q4::server::MultimodalPrep& out,
                                             std::string& err) {
    return impl_->prepare_multimodal(req, out, err);
}

bool MgGenerationBackend::requires_auth(std::string_view path) const {
    // Preserve Muse Glimmer 1.5 live contract: monitoring/model-list endpoints
    // remain public; generation routes require the key.
    const bool public_path =
        path == "/health" || path == "/stats" || path == "/v1/stats" ||
        path == "/metrics" || path == "/v1/models";
    return !public_path;
}

q4::server::VisionCacheStats MgGenerationBackend::vision_cache_stats() const {
    const vision::MkVisionCacheStats vs = impl_->vision_cache_stats();
    q4::server::VisionCacheStats out;
    out.hits = vs.hits;
    out.misses = vs.misses;
    out.evictions = vs.evictions;
    out.entries = vs.entries;
    out.bytes = vs.bytes;
    out.max_entries = vs.max_entries;
    out.max_bytes = vs.max_bytes;
    return out;
}

bool MgGenerationBackend::generate(const q4::server::GenRequest& req,
                                   const q4::server::GenCallbacks& cb,
                                   q4::server::GenerationMetrics& out, std::string& err) {
    return impl_->generate(req, cb, out, err);
}

bool MgGenerationBackend::is_client_error(const std::string& err) const {
    return err.rfind("image input requires", 0) == 0 ||
           err.rfind("image encode (", 0) == 0 ||
           err.rfind("image prompt expansion:", 0) == 0 ||
           err.rfind("vision embedding shape mismatch", 0) == 0 ||
           err.rfind("prompt exceeds max_ctx after image expansion", 0) == 0;
}

std::string MgGenerationBackend::client_error_type(const std::string& err) const {
    if (err.rfind("image input requires", 0) == 0) return "unsupported_content";
    return "invalid_request_error";
}

}  // namespace mg
