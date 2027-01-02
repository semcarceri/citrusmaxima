// CitrusMaxima OpenAI-compatible serving binary entry point.
//
// Usage (Phase 11 wiring):
//   citrus_server --host 0.0.0.0 --port 8088
//     --model models/qwen4-exl3-4.17bpw --drafter dflash2+suffix
//     --max-seq-len 131072 --kv-mode k6v4rot --prefix-anchors 8
//
// Built with -DCITRUS_ENABLE_CUDA_ENGINE=1 it drives q4::CitrusEngine via
// run_gen (and, once Phase 11 adds the streaming/snapshot hooks documented in
// SERVER_WIREUP.md, -DCITRUS_ENGINE_HAS_STREAM_API=1 adds token streaming and
// O8 prefix-anchor restore/capture).
// Without the CUDA macro it still compiles host-only; only --demo-echo works
// (explicit wire-format smoke, never a substitute for real inference).

#include "common/http_security.h"
#include "common/runtime_options.h"
#include "server/http_server.h"
#include "server/tokenizer.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#ifdef CITRUS_ENABLE_CUDA_ENGINE
#include "runtime/citrus_engine.h"
#include "server/sha256.h"
#include "vision/multimodal.h"
#include "vision/vision_model.h"
#include <cuda_runtime.h>
#endif

using namespace q4::server;

namespace {

std::atomic<HttpServer*> g_signal_server{nullptr};

void handle_signal(int) {
    HttpServer* s = g_signal_server.load();
    if (s) s->wake_from_signal();
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool file_exists(const std::string& p) {
    std::ifstream f(p);
    return f.good();
}

bool load_tokenizer_from_path(const std::string& path, Tokenizer& tok, std::string& err) {
    if (path.empty()) {
        err = "empty tokenizer path";
        return false;
    }
    // Path without .model/.json extension: treat as model directory.
    if (!ends_with(path, ".model") && !ends_with(path, ".json")) {
        std::string e;
        if (tok.load_from_model_dir(path, e)) return true;
        err = e;
        return false;
    }
    if (ends_with(path, ".json")) {
        const std::string sibling = path.substr(0, path.size() - 5) + ".model";
        std::string e;
        if (file_exists(sibling)) {
            if (!tok.load_tiktoken_model(sibling, e)) {
                err = e;
                return false;
            }
        }
        if (!tok.load_tokenizer_json(path, e)) {
            err = e;
            return false;
        }
        err.clear();
        return true;
    }
    std::string e;
    if (!tok.load_tiktoken_model(path, e)) {
        err = e;
        return false;
    }
    // Optional sibling tokenizer.json provides added_tokens (built-in table is
    // already installed otherwise; loading verifies JSON contract).
    const std::string sibling_json = path.substr(0, path.size() - 6) + ".json";
    if (file_exists(sibling_json)) {
        (void)tok.load_tokenizer_json(sibling_json, e);
    }
    err.clear();
    return true;
}

bool resolve_tokenizer(const std::string& cli_tokenizer, const std::string& model_dir,
                       std::string& chosen, Tokenizer& tok, std::string& err) {
    if (!cli_tokenizer.empty()) {
        chosen = cli_tokenizer;
        return load_tokenizer_from_path(cli_tokenizer, tok, err);
    }
    if (!model_dir.empty()) {
        const std::string d = model_dir + "/tiktoken.model";
        const std::string j = model_dir + "/tokenizer.json";
        if (file_exists(d) || file_exists(j)) {
            chosen = model_dir;
            return tok.load_from_model_dir(model_dir, err);
        }
        // GGUF checkpoint file path: probe its parent directory.
        const size_t slash = model_dir.find_last_of('/');
        if (slash != std::string::npos && file_exists(model_dir)) {
            const std::string parent = model_dir.substr(0, slash);
            if (file_exists(parent + "/tiktoken.model") ||
                file_exists(parent + "/tokenizer.json")) {
                chosen = parent;
                return tok.load_from_model_dir(parent, err);
            }
        }
    }
    const std::string env = q4::get_env_string("tokenizer_path");
    if (!env.empty()) {
        chosen = env;
        return load_tokenizer_from_path(env, tok, err);
    }
    for (const char* cand : {"bench/tiktoken.model", "../bench/tiktoken.model",
                             "models/qwen4-exl3-4.17bpw/tiktoken.model",
                             "models/gsq-rco-q3-k/tiktoken.model"}) {
        if (file_exists(cand)) {
            chosen = cand;
            return load_tokenizer_from_path(cand, tok, err);
        }
    }
    err = "cannot locate tiktoken.model or tokenizer.json (pass --tokenizer)";
    return false;
}

// ---------------------------------------------------------------------------
// Explicit wire-format demo backend (never used unless --demo-echo is given)
// ---------------------------------------------------------------------------
class DemoEchoBackend final : public IGenerationBackend {
public:
    std::string config_hash;
    explicit DemoEchoBackend(const Tokenizer& tok) : tok_(tok) {
        const std::string reply = "CitrusMaxima server demo reply.";
        reply_ids_ = tok_.encode_segment(reply, false);
    }
    bool is_ready(std::string* = nullptr) const override { return true; }
    std::string model_name() const override { return "qwen4-35b-a3b-demo"; }
    int max_seq_len() const override { return 8192; }
    int vocab_size() const override { return tok_.vocab_size(); }
    int hot_experts() const override { return 256; }
    int total_experts() const override { return 256; }
    std::string drafter_label() const override { return "demo"; }
    BackendCapabilities capabilities() const override {
        BackendCapabilities caps;
        caps.family_id = "qwen4";
        caps.is_moe = true;
        caps.supports_prefix_cache = false;
        caps.supports_session_snapshots = false;
        caps.supports_vision = false;
        caps.drafter_label = "demo";
        caps.config_hash = config_hash;
        return caps;
    }
    bool generate(const GenRequest& req, const GenCallbacks& cb, GenerationMetrics& out,
                  std::string& err) override {
        const auto t0 = std::chrono::steady_clock::now();
        out.prompt_tokens = int(req.prompt_tokens.size());
        const int n = std::min(req.max_tokens, int(reply_ids_.size()));
        bool first = true;
        for (int i = 0; i < n; ++i) {
            if (first) {
                first = false;
                out.ttft_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                out.prefill_s = out.ttft_s;
                out.prefill_tok_s = out.prefill_s > 0 ? double(out.prompt_tokens) / out.prefill_s : 0.0;
            }
            if (!cb.on_token(reply_ids_[size_t(i)], i)) {
                ++out.gen_tokens;
                break;
            }
            ++out.gen_tokens;
        }
        out.decode_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        out.decode_s = std::max(0.0, out.decode_s - out.ttft_s);
        out.decode_tok_s = out.decode_s > 0 ? double(std::max(0, out.gen_tokens - 1)) / out.decode_s : 0.0;
        err.clear();
        return true;
    }

private:
    const Tokenizer& tok_;
    std::vector<uint32_t> reply_ids_;
};

#ifdef CITRUS_ENABLE_CUDA_ENGINE
// ---------------------------------------------------------------------------
// CitrusEngine backend adapter (Phase 11)
// ---------------------------------------------------------------------------
class CitrusEngineBackend final : public IGenerationBackend {
public:
    CitrusEngineBackend() = default;
    ~CitrusEngineBackend() override { engine_.shutdown(); }

    // Optional local-image root (empty = local image paths refused).
    std::string image_root;
    std::string config_hash;

    bool init(const q4::EngineOptions& opts, const std::string& mmproj, std::string& err) {
        opts_ = opts;
        mmproj_path_ = mmproj;
        if (!engine_.init(opts, err)) return false;
        ready_ = true;
        err.clear();
        return true;
    }

    bool is_ready(std::string* err = nullptr) const override {
        if (!ready_) {
            if (err) *err = "engine not initialized";
            return false;
        }
        return true;
    }
    void reset_sequence() override {
        if (ready_) engine_.reset_sequence();
    }
    std::string model_name() const override { return "Qwen4-35B-A3B"; }
    int max_seq_len() const override {
        return ready_ ? engine_.options().max_ctx_tokens : opts_.max_ctx_tokens;
    }
    int vocab_size() const override { return q4::Qwen4Config::kVocab; }
    int hot_experts() const override {
        return ready_ ? engine_.info().hot_per_layer : 0;
    }
    int total_experts() const override { return q4::Qwen4Config::kExperts; }
    std::string drafter_label() const override {
        if (opts_.drafter == "none") return "none";
        if (opts_.drafter == "mtp") return "Native Qwen4 MTP";
        if (opts_.drafter == "dflash2") return "DFlash2";
        if (opts_.drafter == "dflash2+suffix") return "Tree-DFlash2 + suffix";
        return opts_.drafter;
    }
    BackendCapabilities capabilities() const override {
        BackendCapabilities caps;
        caps.family_id = "qwen4";
        caps.is_moe = true;
        caps.supports_prefix_cache = true;
        caps.supports_session_snapshots = false;
        caps.supports_vision = !mmproj_path_.empty();
        caps.drafter_label = drafter_label();
        caps.config_hash = config_hash;
        return caps;
    }

#if defined(CITRUS_ENGINE_HAS_PREFIX_SNAPSHOT)
    IPrefixStateBackend* prefix_state() override { return &prefix_bridge_; }
#endif
    int prefix_anchor_alignment() const override {
        if (!ready_) return 1;
        const int a = engine_.prefix_anchor_alignment();
        return a > 0 ? a : 1;
    }

    bool is_client_error(const std::string& err) const override {
        // Vision image decode / reference resolution failures are caused by
        // the client-supplied image payload; map them to HTTP 400.
        constexpr std::string_view kPrefix = "vision encode: ";
        if (err.rfind(kPrefix, 0) != 0) return false;
        const std::string_view v = std::string_view(err).substr(kPrefix.size());
        for (std::string_view p :
             {"image decode failed:", "image decode:", "image: empty buffer",
              "cannot open image", "empty image file", "cannot read image",
              "base64:", "image reference is empty", "invalid image reference",
              "invalid image path", "data URI ",
              "http(s) image_url is not supported", "cannot resolve image reference",
              "local image paths are disabled",
              "image path outside allowed --image-root",
              "image file not accessible under --image-root",
              "image path is not a regular file", "image root is not accessible"}) {
            if (v.rfind(p, 0) == 0) return true;
        }
        return false;
    }

    struct VisionCacheEntry {
        std::shared_ptr<const q4::vision::PreparedVisionImage> img;
        uint64_t bytes = 0;
        uint64_t stamp = 0;
    };

    struct MmPayload {
        q4::MultimodalInput mm;
        std::vector<std::string> image_hashes;  // per image span (64-hex sha256)
    };

    static constexpr size_t kVisionCacheMaxEntries = 16;
    static constexpr uint64_t kVisionCacheMaxBytes = 256ull << 20;

    VisionCacheStats vision_cache_stats() const override {
        VisionCacheStats st;
        st.hits = vision_cache_hits_;
        st.misses = vision_cache_misses_;
        st.evictions = vision_cache_evictions_;
        st.entries = vision_cache_.size();
        st.bytes = vision_cache_bytes_;
        st.max_entries = kVisionCacheMaxEntries;
        st.max_bytes = kVisionCacheMaxBytes;
        return st;
    }

    // Bounded content-hash vision embedding cache: key = SHA-256(raw image
    // bytes || mmproj source path || resize/geometry caps). Identical images
    // across requests reuse the encoded embeddings (~0 ms vs ~1.5 s encode).
    bool prepare_multimodal(const GenRequest& req, MultimodalPrep& out,
                            std::string& err) override {
        out = MultimodalPrep{};
        if (req.image_refs.empty()) {
            out.vision_cache_hit = false;
            err.clear();
            return true;
        }
        // Resolve/validate every image reference BEFORE loading vision weights:
        // disabled local paths / containment failures fail fast with a sanitized
        // client error and never trigger weight loading.
        std::vector<std::vector<uint8_t>> raw_refs;
        raw_refs.reserve(req.image_refs.size());
        for (const auto& ref : req.image_refs) {
            std::vector<uint8_t> raw;
            std::string rerr;
            if (!q4::vision::resolve_image_ref_bytes(ref, raw, rerr, image_root)) {
                err = "vision encode: " + rerr;
                return false;
            }
            raw_refs.push_back(std::move(raw));
        }
        if (!vision_loaded_) {
            std::string verr;
            if (!q4::vision::VisionWeights::load_auto(opts_.model_dir, mmproj_path_, vision_,
                                                      verr)) {
                err = "vision weights: " + verr;
                return false;
            }
            vision_loaded_ = true;
        }
        const auto t_prep = std::chrono::steady_clock::now();
        q4::vision::VisionVramHooks vhooks;
        vhooks.ensure = [this](uint64_t needed, std::string& verr) -> bool {
            return engine_.ensure_vision_vram(needed, verr);
        };
        vhooks.release = [this](std::string& verr) -> bool {
            return engine_.release_vision_vram(verr);
        };
        std::vector<std::shared_ptr<const q4::vision::PreparedVisionImage>> held;
        std::vector<const q4::vision::PreparedVisionImage*> ptrs;
        std::vector<std::string> hashes;
        held.reserve(req.image_refs.size());
        ptrs.reserve(req.image_refs.size());
        hashes.reserve(req.image_refs.size());
        bool all_hit = true;
        int total_tokens = 0;
        for (const auto& raw : raw_refs) {
            std::string rerr;
            const std::string key = vision_cache_key(raw);
            const std::string key_short = key.substr(0, 16);
            auto it = vision_cache_.find(key);
            if (it != vision_cache_.end()) {
                it->second.stamp = ++vision_cache_stamp_;
                ++vision_cache_hits_;
                const auto& pi = *it->second.img;
                std::printf("[vision] cache=HIT key=%s src=%dx%d resized=%dx%d grid=%dx%d "
                            "tokens=%d saved_encode_ms=%.1f\n",
                            key_short.c_str(), pi.src_width, pi.src_height, pi.width,
                            pi.height, pi.nx, pi.ny, pi.nx * pi.ny,
                            pi.encode_ms + pi.decode_ms + pi.prepare_ms);
                std::fflush(stdout);
                held.push_back(it->second.img);
                ptrs.push_back(it->second.img.get());
                hashes.push_back(key);
                total_tokens += pi.nx * pi.ny;
            } else {
                all_hit = false;
                ++vision_cache_misses_;
                const auto td0 = std::chrono::steady_clock::now();
                q4::vision::rgb_image img;
                if (!q4::vision::decode_image_memory(raw.data(), raw.size(), img, rerr)) {
                    err = "vision encode: " + rerr;
                    return false;
                }
                const double dec_ms =
                    std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - td0)
                        .count();
                auto pi = std::make_shared<q4::vision::PreparedVisionImage>();
                if (!q4::vision::encode_rgb_image(vision_, img, *pi, rerr, &vhooks)) {
                    err = "vision encode: " + rerr;
                    return false;
                }
                pi->decode_ms = dec_ms;
                std::printf("[vision] cache=MISS key=%s src=%dx%d resized=%dx%d grid=%dx%d "
                            "tokens=%d decode_ms=%.1f prep_ms=%.1f encode_ms=%.1f "
                            "gpu_ms=%.1f peak=%.1fMiB\n",
                            key_short.c_str(), pi->src_width, pi->src_height, pi->width,
                            pi->height, pi->nx, pi->ny, pi->nx * pi->ny, pi->decode_ms,
                            pi->prepare_ms, pi->encode_ms, pi->gpu_ms,
                            double(pi->peak_alloc_bytes) / 1048576.0);
                std::fflush(stdout);
                vision_cache_put(key, pi, uint64_t(pi->embd.size()) * sizeof(float));
                held.push_back(pi);
                ptrs.push_back(pi.get());
                hashes.push_back(key);
                total_tokens += pi->nx * pi->ny;
            }
        }
        auto payload = std::make_shared<MmPayload>();
        payload->image_hashes = hashes;
        std::string verr;
        if (!q4::vision::build_multimodal_prompt_ptrs(req.prompt_tokens, ptrs,
                                                      out.expanded_tokens, payload->mm,
                                                      verr)) {
            err = verr;
            return false;
        }
        // Deterministic prefix-anchor key: text tokens keep their id; each image
        // span becomes a hash-derived sentinel sequence (>= 2^31) unique to the
        // image content so different images never collide at the same position
        // while identical conversation history matches byte-for-byte.
        out.prefix_key = out.expanded_tokens;
        for (size_t ii = 0; ii < payload->mm.images.size(); ++ii) {
            const q4::MmImageSpan& span = payload->mm.images[ii];
            const std::string& hx = payload->image_hashes[ii];
            uint32_t hw[8] = {};
            for (int w = 0; w < 8; ++w) {
                uint32_t v = 0;
                for (int k = 0; k < 4; ++k) {
                    auto hv = [](char c) -> uint32_t {
                        return (c >= '0' && c <= '9') ? uint32_t(c - '0')
                             : (c >= 'a' && c <= 'f') ? uint32_t(c - 'a' + 10)
                                                      : 0u;
                    };
                    v = (v << 4) | hv(hx[size_t(w * 8 + k)]);
                }
                hw[w] = v;
            }
            for (int k = 0; k < span.n_tokens; ++k) {
                uint32_t x = hw[0] ^ (uint32_t(k + 1) * 0x9E3779B9u);
                x ^= (hw[1] + 0x7F4A7C15u + (x << 6) + (x >> 2));
                x ^= hw[size_t(2 + (k & 3))];
                x *= 0x85EBCA6Bu;
                x ^= x >> 13;
                x *= 0xC2B2AE35u;
                x ^= x >> 16;
                out.prefix_key[size_t(span.token_start + k)] = 0x80000000u | x;
            }
        }
        out.image_count = int(ptrs.size());
        out.image_tokens = total_tokens;
        out.vision_s = std::chrono::duration<double>(
                           std::chrono::steady_clock::now() - t_prep)
                           .count();
        out.vision_cache_hit = all_hit;
        out.vision_all_hit = all_hit;
        out.payload = payload;
        err.clear();
        return true;
    }

    bool generate(const GenRequest& req, const GenCallbacks& cb, GenerationMetrics& out,
                  std::string& err) override {
        if (!ready_) {
            err = "engine not initialized";
            return false;
        }
        // Phase 8V + shared decode: multimodal requests use the same streaming
        // path (DFlash2/suffix, CUDA graphs, prefix anchors, live on_token) with
        // the expanded prompt and M-RoPE decode offset.
        if (req.multimodal != nullptr) {
            const MultimodalPrep& prep = *req.multimodal;
            const MmPayload* payload =
                static_cast<const MmPayload*>(prep.payload.get());
            if (payload == nullptr) {
                err = "multimodal payload missing";
                return false;
            }
            if (int(prep.expanded_tokens.size()) + req.max_tokens >
                engine_.options().max_ctx_tokens) {
                err = "multimodal prompt (" + std::to_string(prep.expanded_tokens.size()) +
                      " tokens) + max_tokens exceeds context";
                return false;
            }
            q4::SamplingParams sp;
            sp.temperature = req.temperature;
            sp.top_p = req.top_p;
            sp.top_k = req.top_k;
            sp.presence_penalty = req.presence_penalty;
            sp.frequency_penalty = req.frequency_penalty;
            sp.repetition_penalty = req.repetition_penalty;
            sp.seed = req.seed;
            sp.ignore_eos = req.ignore_eos;
            q4::GenResult res;
            q4::GenStreamCallbacks scb;
            scb.on_token = [&](uint32_t token_id, int index) -> bool {
                return cb.on_token ? cb.on_token(token_id, index) : true;
            };
            scb.on_prefill_checkpoint = [&](size_t pos) -> bool {
                return cb.on_anchor_checkpoint ? cb.on_anchor_checkpoint(pos) : true;
            };
            scb.is_cancelled = [&]() -> bool {
                return cb.is_cancelled ? cb.is_cancelled() : false;
            };
            scb.on_round_flush = [&]() {
                if (cb.on_round_flush) cb.on_round_flush();
            };
            if (!engine_.run_gen_stream_mm(prep.expanded_tokens, payload->mm, req.max_tokens,
                                           req.resume_prefix_len, req.capture_positions, scb,
                                           res, err, sp)) {
                out.cancelled = res.cancelled;
                if (res.cancelled && err.empty()) err = "cancelled";
                return false;
            }
            fill_metrics(res, req.max_tokens, out, req.ignore_eos);
            out.prefix_hit = req.resume_prefix_len > 0;
            out.prefix_hit_tokens = int(req.resume_prefix_len);
            out.vision_s = prep.vision_s;
            out.vision_cache_hit = prep.vision_cache_hit;
            out.vision_tokens = prep.image_tokens;
            err.clear();
            return true;
        }
        if (!req.image_refs.empty()) {
            // Direct backend callers without prepare_multimodal: prepare here.
            MultimodalPrep prep;
            if (!prepare_multimodal(req, prep, err)) return false;
            GenRequest r2 = req;
            r2.multimodal = &prep;
            return generate(r2, cb, out, err);
        }
        q4::SamplingParams sp;
        sp.temperature = req.temperature;
        sp.top_p = req.top_p;
        sp.top_k = req.top_k;
        sp.presence_penalty = req.presence_penalty;
        sp.frequency_penalty = req.frequency_penalty;
        sp.repetition_penalty = req.repetition_penalty;
        sp.seed = req.seed;
        sp.ignore_eos = req.ignore_eos;
#if defined(CITRUS_ENGINE_HAS_STREAM_API)
        q4::GenResult res;
        q4::GenStreamCallbacks scb;
        scb.on_token = [&](uint32_t token_id, int index) -> bool {
            const bool keep = cb.on_token ? cb.on_token(token_id, index) : true;
            return keep;
        };
        scb.on_prefill_checkpoint = [&](size_t pos) -> bool {
            return cb.on_anchor_checkpoint ? cb.on_anchor_checkpoint(pos) : true;
        };
        scb.is_cancelled = [&]() -> bool {
            return cb.is_cancelled ? cb.is_cancelled() : false;
        };
        scb.on_round_flush = [&]() {
            if (cb.on_round_flush) cb.on_round_flush();
        };
        if (!engine_.run_gen_stream(req.prompt_tokens, req.max_tokens, req.resume_prefix_len,
                                    req.capture_positions, scb, res, err, sp)) {
            out.cancelled = res.cancelled;
            if (res.cancelled && err.empty()) err = "cancelled";
            return false;
        }
#else
        // Baseline (existing CitrusEngine::run_gen API): full greedy generation
        // first, then token callbacks in order. Tokens/TTFT become streamed only
        // after Phase 11 wires run_gen_stream (see SERVER_WIREUP.md).
        q4::GenResult res;
        if (!engine_.run_gen(req.prompt_tokens, req.max_tokens, 1, res, err, sp)) return false;
        if (cb.on_token) {
            for (size_t i = 0; i < res.tokens.size(); ++i) {
                if (!cb.on_token(res.tokens[i], int(i))) break;
            }
        }
#endif
        fill_metrics(res, req.max_tokens, out, req.ignore_eos);
        out.prefix_hit = req.resume_prefix_len > 0;
        out.prefix_hit_tokens = int(req.resume_prefix_len);
        err.clear();
        return true;
    }

private:
    std::string vision_cache_key(const std::vector<uint8_t>& raw) const {
        q4::server::Sha256 h;
        static const char kTag[] = "citrus-vision-embed-v1";
        h.update(kTag, sizeof(kTag));
        const std::string& sp = vision_.source_path();
        const uint64_t sp_len = sp.size();
        h.update(&sp_len, sizeof(sp_len));
        h.update(sp.data(), sp.size());
        const q4::vision::VisionGeometry& g = vision_.geom();
        const int32_t geo[12] = {g.patch_size,      g.spatial_merge, g.temporal_patch,
                                 g.in_channels,     g.hidden_size,   g.depth,
                                 g.pos_count,       g.out_hidden,    g.min_pixels,
                                 g.max_pixels,      g.patch_size * g.spatial_merge, 0};
        h.update(geo, sizeof(geo));
        const uint64_t raw_len = raw.size();
        h.update(&raw_len, sizeof(raw_len));
        h.update(raw.data(), raw.size());
        return q4::server::Sha256::hex(h.finish());
    }

    void vision_cache_put(const std::string& key,
                          std::shared_ptr<const q4::vision::PreparedVisionImage> img,
                          uint64_t bytes) {
        auto it = vision_cache_.find(key);
        if (it != vision_cache_.end()) {
            vision_cache_bytes_ -= it->second.bytes;
            it->second.img = std::move(img);
            it->second.bytes = bytes;
            it->second.stamp = ++vision_cache_stamp_;
            vision_cache_bytes_ += bytes;
        } else {
            VisionCacheEntry e;
            e.img = std::move(img);
            e.bytes = bytes;
            e.stamp = ++vision_cache_stamp_;
            vision_cache_.emplace(key, std::move(e));
            vision_cache_bytes_ += bytes;
        }
        while (vision_cache_.size() > 1 &&
               (vision_cache_.size() > kVisionCacheMaxEntries ||
                vision_cache_bytes_ > kVisionCacheMaxBytes)) {
            auto victim = vision_cache_.begin();
            for (auto i = vision_cache_.begin(); i != vision_cache_.end(); ++i) {
                if (i->second.stamp < victim->second.stamp) victim = i;
            }
            vision_cache_bytes_ -= victim->second.bytes;
            vision_cache_.erase(victim);
            ++vision_cache_evictions_;
        }
    }

    void fill_metrics(const q4::GenResult& res, int max_tokens, GenerationMetrics& out,
                      bool ignore_eos = false) const {
        out.prompt_tokens = res.prompt_tokens;
        out.gen_tokens = res.gen_tokens;
        out.prefill_s = res.prefill_layers_s;
        out.prefill_tok_s = res.prefill_tok_s;
        out.ttft_s = res.ttft_s;
        out.decode_s = res.decode_s;
        out.decode_tok_s = res.decode_tok_s;
        out.decode_ms_per_tok = res.decode_ms_per_tok;
        out.prefix_hit = false;
        out.prefix_hit_tokens = 0;
        if (res.spec_active) {
            out.spec_active = true;
            const int per_round = res.spec_tokens > 0 ? res.spec_tokens : 8;
            const double denom = double(std::max<int64_t>(1, res.spec_rounds)) * double(per_round);
            out.spec_accept_rate =
                res.spec_rounds > 0 ? std::min(1.0, double(res.spec_accepted_drafts) / denom) : 0.0;
        } else if (res.mtp_rounds > 0) {
            out.spec_active = true;
            const int per_round = res.mtp_steps > 0 ? res.mtp_steps : 1;
            const double denom = double(std::max<int64_t>(1, res.mtp_rounds)) * double(per_round);
            out.spec_accept_rate =
                std::min(1.0, double(res.mtp_accepted_drafts) / std::max(1.0, denom));
        }
        out.stopped_on_eos = !ignore_eos && !res.tokens.empty() &&
                             (res.tokens.back() == uint32_t(q4::Qwen4Config::kEosTokenId) ||
                              res.tokens.back() == 248046u);
        out.hit_max_tokens = !out.stopped_on_eos && res.gen_tokens >= max_tokens;
    }

#if defined(CITRUS_ENGINE_HAS_PREFIX_SNAPSHOT)
    class PrefixBridge final : public IPrefixStateBackend {
    public:
        explicit PrefixBridge(CitrusEngineBackend* owner) : owner_(owner) {}
        size_t required_state_bytes() const override {
            return owner_->engine_.prefix_state_bytes();
        }
        bool snapshot_state(void* dst, size_t bytes, const PrefixStateMeta& meta,
                            std::string& err) override {
            return owner_->engine_.snapshot_prefix_state(dst, bytes, meta.prefix_tokens,
                                                         meta.generation, meta.flags, err);
        }
        bool restore_state(const void* src, size_t bytes, const PrefixStateMeta& meta,
                           std::string& err) override {
            return owner_->engine_.restore_prefix_state(src, bytes, meta.prefix_tokens,
                                                        meta.generation, meta.flags, err);
        }

    private:
        CitrusEngineBackend* owner_;
    };
#endif

    q4::CitrusEngine engine_;
    q4::EngineOptions opts_;
    std::string mmproj_path_;
    q4::vision::VisionWeights vision_;  // lazy: loaded on first image request
    bool vision_loaded_ = false;
    std::unordered_map<std::string, VisionCacheEntry> vision_cache_;
    uint64_t vision_cache_bytes_ = 0;
    uint64_t vision_cache_stamp_ = 0;
    uint64_t vision_cache_hits_ = 0;
    uint64_t vision_cache_misses_ = 0;
    uint64_t vision_cache_evictions_ = 0;
    bool ready_ = false;
#if defined(CITRUS_ENGINE_HAS_PREFIX_SNAPSHOT)
    PrefixBridge prefix_bridge_{this};
#endif
};
#endif  // CITRUS_ENABLE_CUDA_ENGINE

void print_usage() {
    std::printf(
        "usage: citrus_server [options]\n"
        "  --host <addr>              listen address (default 127.0.0.1; 0.0.0.0 for LAN)\n"
        "  --port <n>                 listen port (default 8088)\n"
        "  --model <dir>              model directory (default $Q4_MODEL_DIR or\n"
        "                             models/qwen4-exl3-4.17bpw)\n"
        "  --tokenizer <path>         tiktoken.model / tokenizer.json / dir\n"
        "  --served-model-name <id>   OpenAI model id (default qwen4-35b-a3b)\n"
        "  --drafter none|dflash2|dflash2+suffix|mtp\n"
        "  --mmproj <path>            vision projector (auto: EXL3 model.visual.* or mmproj*.gguf)\n"
        "  --mtp-steps 1..3 --dflash2-dir <dir> --tap-mode 0|1|2\n"
        "  --suffix-min-match N --spec-tree 0|1 --spec-tokens 4|8|16 --spec-adaptive 0|1\n"
        "  --max-seq-len N            context capacity (default 8192)\n"
        "  --kv-mode <mode>           k6v4rot (default) | int8 | q4rot | ...\n"
        "  --hybrid-mode int8|direct  --expert-profile <path> --chunk 1..4096\n"
        "  --prefix-anchors N         O8 host prefix anchors (default 8, 0 disables)\n"
        "  --anchor-stride N          periodic anchor stride tokens (default 2048)\n"
        "  --default-max-tokens N     default max_tokens (default 512)\n"
        "  --default-temperature F    default temperature when omitted (default 0.6; 0 = greedy)\n"
        "  --default-top-p F          default top_p when omitted (default 0.95)\n"
        "  --default-top-k N          default top_k when omitted (default 20; 0 disables)\n"
        "  --default-presence-penalty F  default presence_penalty (default 0.0)\n"
        "  --default-frequency-penalty F default frequency_penalty (default 0.0)\n"
        "  --default-repetition-penalty F default repetition_penalty (default 1.0)\n"
        "  --reasoning-effort off|low|high|xhigh (default high)\n"
        "  --stats-poll-ms N          GPU/system poll interval (default 500)\n"
        "  --no-system-stats          disable nvidia-smi/proc polling\n"
        "  --api-key KEY              require Authorization: Bearer KEY for /v1/* and /stats\n"
        "  --image-root DIR           allow local image paths strictly inside DIR (default: off)\n"
        "  --cors-origin ORIGIN       opt-in CORS origin (or '*' wildcard; default: no CORS headers)\n"
        "  --allow-host HOST          extra allowed HTTP Host header (repeatable)\n"
        "  --demo-echo                explicit wire-format demo backend (no engine)\n"
        "  --help\n");
}

}  // namespace

int main(int argc, char** argv) {
    q4::RuntimeOptions runtime_options = q4::make_core_server_options();
    std::string env_err;
    if (!runtime_options.parse_env(env_err)) {
        std::fprintf(stderr, "invalid environment option: %s\n", env_err.c_str());
        return 2;
    }
    std::string host = runtime_options.get_string("host");
    int port = static_cast<int>(runtime_options.get_int("port"));
    std::string model_dir = runtime_options.get_string("model_dir");
    std::string tokenizer_arg;
    std::string served_model_name = "qwen4-35b-a3b";
    std::string drafter = "none";
    std::string mmproj_path;
    int mtp_steps = 2;
    std::string dflash2_dir = "models/dflash2";
    int tap_mode = 2;
    int suffix_min_match = 8;
    int spec_tree = -1, spec_tokens = 0, spec_adaptive = -1;
    const int64_t opt_max_ctx = runtime_options.get_int("max_ctx");
    int max_seq_len = opt_max_ctx > 0 ? static_cast<int>(opt_max_ctx) : 8192;
    std::string kv_mode = "k6v4rot";
    std::string hybrid_mode = "int8";
    std::string expert_profile;
    int chunk = 1024;
    int hot_cap = 0;
    int ple_threads = 8;
    bool cuda_graph = false;
    int dynamic_hot = 1;
    int prefix_anchors = 8;
    int anchor_stride = 2048;
    int default_max_tokens = 512;
    double default_temperature = 0.6;
    double default_top_p = 0.95;
    int default_top_k = 20;
    double default_presence_penalty = 0.0;
    double default_frequency_penalty = 0.0;
    double default_repetition_penalty = 1.0;
    std::string default_reasoning_effort = "high";
    int stats_poll_ms = 500;
    bool enable_system_stats = true;
    bool demo_echo = false;
    std::string api_key = runtime_options.get_string("api_key");
    std::string image_root = runtime_options.get_string("image_root");
    std::string cors_origin = runtime_options.get_string("cors_origin");
    std::vector<std::string> allowed_hosts;
    {
        const std::string ah = runtime_options.get_string("allow_host");
        size_t start = 0;
        while (start <= ah.size() && !ah.empty()) {
            const size_t comma = ah.find(',', start);
            const std::string item = ah.substr(
                start, comma == std::string::npos ? std::string::npos : comma - start);
            if (!item.empty()) allowed_hosts.push_back(item);
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--model") model_dir = next();
        else if (a == "--tokenizer") tokenizer_arg = next();
        else if (a == "--served-model-name") served_model_name = next();
        else if (a == "--drafter") drafter = next();
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--mtp-steps") mtp_steps = std::atoi(next().c_str());
        else if (a == "--dflash2-dir") dflash2_dir = next();
        else if (a == "--tap-mode") tap_mode = std::atoi(next().c_str());
        else if (a == "--suffix-min-match") suffix_min_match = std::atoi(next().c_str());
        else if (a == "--spec-tree") spec_tree = std::atoi(next().c_str());
        else if (a == "--spec-tokens") spec_tokens = std::atoi(next().c_str());
        else if (a == "--spec-adaptive") spec_adaptive = std::atoi(next().c_str());
        else if (a == "--max-seq-len" || a == "--max-ctx") max_seq_len = std::atoi(next().c_str());
        else if (a == "--kv-mode") kv_mode = next();
        else if (a == "--hybrid-mode") hybrid_mode = next();
        else if (a == "--expert-profile") expert_profile = next();
        else if (a == "--chunk") chunk = std::atoi(next().c_str());
        else if (a == "--hot-cap") hot_cap = std::atoi(next().c_str());
        else if (a == "--ple-threads") ple_threads = std::atoi(next().c_str());
        else if (a == "--cuda-graph") cuda_graph = true;
        else if (a == "--dynamic-hot") dynamic_hot = std::atoi(next().c_str());
        else if (a == "--prefix-anchors") prefix_anchors = std::atoi(next().c_str());
        else if (a == "--anchor-stride") anchor_stride = std::atoi(next().c_str());
        else if (a == "--default-max-tokens") default_max_tokens = std::atoi(next().c_str());
        else if (a == "--default-temperature") default_temperature = std::atof(next().c_str());
        else if (a == "--default-top-p") default_top_p = std::atof(next().c_str());
        else if (a == "--default-top-k") default_top_k = std::atoi(next().c_str());
        else if (a == "--default-presence-penalty")
            default_presence_penalty = std::atof(next().c_str());
        else if (a == "--default-frequency-penalty")
            default_frequency_penalty = std::atof(next().c_str());
        else if (a == "--default-repetition-penalty")
            default_repetition_penalty = std::atof(next().c_str());
        else if (a == "--reasoning-effort") default_reasoning_effort = next();
        else if (a == "--stats-poll-ms") stats_poll_ms = std::atoi(next().c_str());
        else if (a == "--no-system-stats") enable_system_stats = false;
        else if (a == "--api-key") api_key = next();
        else if (a == "--image-root") image_root = next();
        else if (a == "--cors-origin") cors_origin = next();
        else if (a == "--allow-host") allowed_hosts.push_back(next());
        else if (a == "--demo-echo") demo_echo = true;
        else if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            return 2;
        }
    }
    {
        std::string cli_err;
        if (!runtime_options.parse_cli_override(argc, argv, cli_err, true)) {
            std::fprintf(stderr, "invalid CLI option: %s\n", cli_err.c_str());
            return 2;
        }
    }
    const std::string config_hash = runtime_options.resolved_hash();
    if (port < 0 || port > 65535) {
        std::fprintf(stderr, "--port must be 0..65535\n");
        return 2;
    }
    if (prefix_anchors < 0 || prefix_anchors > 64) {
        std::fprintf(stderr, "--prefix-anchors must be 0..64\n");
        return 2;
    }
    {
        std::string normalized_effort;
        std::string effort_err;
        if (!q4::server::qwen4_chat_dialect().validate_reasoning_effort(
                default_reasoning_effort, normalized_effort, effort_err)) {
            std::fprintf(stderr, "--reasoning-effort: %s\n", effort_err.c_str());
            return 2;
        }
        default_reasoning_effort = normalized_effort;
    }
    if (!cors_origin.empty() && !q4::http_security::header_value_safe(cors_origin)) {
        std::fprintf(stderr, "--cors-origin must be a safe non-empty header value\n");
        return 2;
    }
    for (const auto& ah : allowed_hosts) {
        if (!q4::http_security::header_value_safe(ah)) {
            std::fprintf(stderr, "--allow-host must be a safe non-empty host value\n");
            return 2;
        }
    }
#ifndef CITRUS_ENABLE_CUDA_ENGINE
    // Silence host-only build unused-option warnings; these flags are consumed
    // by EngineOptions in the CUDA-enabled Phase 11 build.
    (void)mtp_steps;
    (void)tap_mode;
    (void)suffix_min_match;
    (void)spec_tree;
    (void)spec_tokens;
    (void)spec_adaptive;
    (void)max_seq_len;
    (void)chunk;
    (void)hot_cap;
    (void)ple_threads;
    (void)cuda_graph;
    (void)dynamic_hot;
#endif

    // Tokenizer (always host-side).
    Tokenizer tokenizer;
    std::string chosen_tok;
    std::string err;
    if (!resolve_tokenizer(tokenizer_arg, model_dir, chosen_tok, tokenizer, err)) {
        std::fprintf(stderr, "tokenizer load failed: %s\n", err.c_str());
        return 1;
    }

    std::unique_ptr<IGenerationBackend> backend;
    std::string drafter_label = drafter;

    if (demo_echo) {
        auto demo = std::make_unique<DemoEchoBackend>(tokenizer);
        demo->config_hash = config_hash;
        backend = std::move(demo);
        drafter_label = "demo";
        std::fprintf(stderr,
                     "[citrus_server] DEMO ECHO BACKEND ENABLED — wire-format smoke only, "
                     "NO real model inference.\n");
    } else {
#ifdef CITRUS_ENABLE_CUDA_ENGINE
        q4::EngineOptions eopts;
        eopts.model_dir = model_dir;
        eopts.hybrid_mode = hybrid_mode;
        eopts.kv_mode = kv_mode;
        eopts.expert_profile = expert_profile;
        eopts.drafter = drafter;
        eopts.mtp_steps = mtp_steps;
        eopts.dflash2_dir = dflash2_dir;
        eopts.tap_mode = tap_mode;
        eopts.suffix_min_match = suffix_min_match;
        eopts.spec_tree = spec_tree;
        eopts.spec_tokens = spec_tokens;
        eopts.spec_adaptive = spec_adaptive;
        eopts.max_ctx_tokens = max_seq_len;
        eopts.prefill_chunk = chunk;
        eopts.hot_cap = hot_cap;
        eopts.ple_threads = ple_threads;
        eopts.cuda_graph = cuda_graph;
        eopts.dynamic_hot = (dynamic_hot != 0);
        // L1: default server startup applies MADV_RANDOM + background
        // sequential prefault to the GGUF PLE n-gram shard (Q4_PLE_PREFETCH
        // overrides: off|random|willneed|read).
        eopts.ple_ngram_prefetch =
            runtime_options.get_string("ple_ngram_prefetch", "read");
        auto eng = std::make_unique<CitrusEngineBackend>();
        eng->image_root = image_root;
        eng->config_hash = config_hash;
        if (!eng->init(eopts, mmproj_path, err)) {
            std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
            return 1;
        }
        backend = std::move(eng);
#else
        std::fprintf(stderr,
                     "citrus_server was built without -DCITRUS_ENABLE_CUDA_ENGINE=1.\n"
                     "See src/server/SERVER_WIREUP.md for the CMakeLists.txt snippet; "
                     "use --demo-echo only for wire-format smoke tests.\n");
        return 1;
#endif
    }

    // Prefix anchor cache (O8): host-resident pinned anchors. Exact engine
    // state (GDN rec+conv + PLE GPU history + QSA raw indexer rings) is
    // slightly larger than the documented 63.0 MiB metadata-adjusted budget;
    // size each anchor to max(kDefaultPrefixAnchorBytes, engine requirement).
    PrefixAnchorOptions anchor_opts;
    anchor_opts.max_anchors = size_t(prefix_anchors);
    size_t anchor_bytes = kDefaultPrefixAnchorBytes;
    if (IPrefixStateBackend* psb = backend->prefix_state()) {
        const size_t need = psb->required_state_bytes();
        if (need > anchor_bytes) anchor_bytes = need;
    }
#ifdef CITRUS_ENABLE_CUDA_ENGINE
    anchor_opts.alloc_pinned = [](size_t n) -> void* {
        void* p = nullptr;
        if (cudaHostAlloc(&p, n, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            return nullptr;
        }
        return p;
    };
    anchor_opts.free_pinned = [](void* p) {
        if (p) cudaFreeHost(p);
    };
    anchor_opts.use_mlock = false;
#else
    anchor_opts.use_mlock = true;  // best-effort mlock without CUDA
#endif
    anchor_opts.bytes_per_anchor = anchor_bytes;
    PrefixAnchorCache anchors(anchor_opts);
    // L2: eagerly allocate the full pinned anchor pool at startup instead of
    // lazily inside the first capture (4K request) path.
    {
        const auto ta0 = std::chrono::steady_clock::now();
        std::string perr;
        const size_t pre = anchors.preallocate_blobs(perr);
        const double pms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - ta0)
                               .count();
        if (!perr.empty()) {
            std::fprintf(stderr,
                         "[anchors] preallocated %zu/%zu pinned slots (%.1f MiB) ms=%.1f: %s\n",
                         pre, size_t(std::max(0, prefix_anchors)),
                         double(pre) * double(anchor_opts.bytes_per_anchor) / 1048576.0, pms,
                         perr.c_str());
            std::fflush(stderr);
        } else if (prefix_anchors > 0) {
            std::printf("[anchors] preallocated %zu x %.1f MiB pinned slots (%.1f MiB) ms=%.1f\n",
                        pre, double(anchor_opts.bytes_per_anchor) / 1048576.0,
                        double(pre) * double(anchor_opts.bytes_per_anchor) / 1048576.0, pms);
            std::fflush(stdout);
        }
    }

    CitrusServerOptions sopts;
    sopts.config_hash = config_hash;
    sopts.served_model_name = served_model_name;
    sopts.display_model = "Qwen4-35B-A3B";
    sopts.model_dir = model_dir;
    sopts.default_reasoning_effort = default_reasoning_effort;
    sopts.default_max_tokens = default_max_tokens;
    sopts.default_temperature = default_temperature;
    sopts.default_top_p = default_top_p;
    sopts.default_top_k = default_top_k;
    sopts.default_presence_penalty = default_presence_penalty;
    sopts.default_frequency_penalty = default_frequency_penalty;
    sopts.default_repetition_penalty = default_repetition_penalty;
    sopts.anchor_stride = size_t(std::max(0, anchor_stride));
    sopts.enable_system_stats = enable_system_stats;
    sopts.stats_poll_ms = uint64_t(std::max(50, stats_poll_ms));
    sopts.api_key = api_key;

    HttpServerOptions hopts;
    hopts.host = host;
    hopts.port = port;
    hopts.backlog = 64;
    hopts.max_body_bytes = 64ull << 20;
    hopts.io_timeout_ms = 60000;
    hopts.cors_origin = cors_origin;
    hopts.allowed_hosts = allowed_hosts;

    HttpServer server(hopts);
    CitrusServer citrus(*backend, tokenizer, anchors, sopts);
    citrus.register_routes(server);

    // Full-chunk startup warmup: a 2048-token chunk prefill + 2 greedy decode
    // tokens exercises the steady-state prefill/decode kernels and GPU clock
    // ramp before the HTTP listener starts. Then reset_sequence() + anchors.clear()
    // leave a clean sequence state and empty anchor cache. Never captures anchors.
    if (!demo_echo) {
        const auto tw0 = std::chrono::steady_clock::now();
        const int max_seq = backend->max_seq_len();
        int warm_n = 2048;
        if (max_seq > 0) warm_n = std::min(warm_n, std::max(16, max_seq - 64));
        std::vector<uint32_t> wtoks;
        wtoks.reserve(size_t(warm_n));
        {
            // L1: diverse deterministic normal-vocab token stream instead of a
            // single repeated "warmup" word: exercises all 256 hot experts and
            // a broad PLE n-gram working set before /health. Sampling inside
            // [0, 200000) stays in the base BPE vocabulary and avoids all
            // special/EOS ids (248044+). Keep the final tokens as the old
            // "warmup warmup warmup" tail so the 2 greedy decode warm-up steps
            // still run.
            std::vector<uint32_t> tail = tokenizer.encode_segment("warmup warmup warmup", false);
            if (tail.empty()) tail.push_back(220u);
            if (int(tail.size()) > warm_n) tail.resize(size_t(warm_n));
            const int rand_n = warm_n - int(tail.size());
            const uint32_t span = 200000u;
            uint64_t s = 0x9E3779B97F4A7C15ull;
            for (int i = 0; i < rand_n; ++i) {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                wtoks.push_back(uint32_t(s % span));
            }
            for (uint32_t t : tail) wtoks.push_back(t);
            if (int(wtoks.size()) < warm_n) wtoks.resize(size_t(warm_n), 220u);
        }
        GenRequest wreq;
        wreq.prompt_tokens = wtoks;
        wreq.max_tokens = 2;
        wreq.temperature = 0.0;
        wreq.top_p = 1.0;
        wreq.top_k = 0;
        wreq.presence_penalty = 0.0;
        wreq.frequency_penalty = 0.0;
        wreq.repetition_penalty = 1.0;
        GenerationMetrics wm;
        std::string werr;
        GenCallbacks wcb;
        const bool wok = backend->generate(wreq, wcb, wm, werr);
        backend->reset_sequence();
        anchors.clear();
        const double total_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - tw0)
                                    .count();
        const double prefill_tps =
            wm.prefill_s > 0.0 ? double(wtoks.size()) / wm.prefill_s : 0.0;
        std::printf("[warmup] ok=%d tokens=%d gen=%d prefill_ms=%.1f prefill_tok_s=%.1f "
                    "total_ms=%.1f%s%s\n",
                    wok ? 1 : 0, int(wtoks.size()), wm.gen_tokens,
                    wm.prefill_s * 1000.0, prefill_tps, total_ms,
                    werr.empty() ? "" : " err=", werr.c_str());
        std::fflush(stdout);
    }

    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);
    g_signal_server.store(&server);

    if (!server.start(err)) {
        std::fprintf(stderr, "server start failed: %s\n", err.c_str());
        return 1;
    }
    std::printf(
        "CitrusMaxima server: listening=%s:%d model=%s tokenizer=%s max_seq_len=%d kv_mode=%s "
        "drafter=%s prefix_anchors=%d (%.1f MiB/anchor) reasoning_effort=%s "
        "api_key=%s cors=%s image_root=%s\n",
        host.c_str(), server.bound_port(), model_dir.c_str(), chosen_tok.c_str(),
        backend->max_seq_len(), kv_mode.c_str(), drafter_label.c_str(), prefix_anchors,
        double(anchor_opts.bytes_per_anchor) / 1048576.0, default_reasoning_effort.c_str(),
        api_key.empty() ? "off" : "on", cors_origin.empty() ? "off" : cors_origin.c_str(),
        image_root.empty() ? "off" : image_root.c_str());
    std::fflush(stdout);

    const bool served = server.serve_forever();
    g_signal_server.store(nullptr);
    citrus.shutdown();
    return served ? 0 : 1;
}
