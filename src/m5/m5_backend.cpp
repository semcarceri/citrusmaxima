// Mistral 5 Nano unified backend implementation (v1.2 Phase 2C).
//
// Wraps the isolated Mistral 5 CUDA engine (M5Prefill / M5Gpu / M5MtpDrafter /
// M5SuffixDrafter / M5VisionEncoder / host session snapshots + periodic
// anchors) behind q4::server::IGenerationBackend and exposes the Mistral 5
// Tekken chat protocol adapter ([THINK]/[/THINK], [TOOL_CALLS]/[ARGS],
// low|high|max reasoning effort, Pixtral vision) to the shared q4::HttpServer
// + q4::CitrusServer layer. All M5 CUDA kernels are untouched.

#include "m5/m5_backend.h"

#include "m5/m5_gpu.h"
#include "m5/m5_model.h"
#include "m5/m5_mtp.h"
#include "m5/m5_prefill.h"
#include "m5/m5_sampler.h"
#include "m5/m5_suffix.h"
#include "m5/m5_tokenizer.h"
#include "m5/m5_vision.h"
#include "common/http_security.h"
#include "vision/image_io.h"
#include "server/json_util.h"
#include "server/sha256.h"

#include <cuda_runtime.h>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace m5 {

using q4::server::Json;

namespace {

using Clock = std::chrono::steady_clock;

double now_s() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
int64_t unix_now() {
    return int64_t(std::chrono::duration_cast<std::chrono::seconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count());
}
std::string utc_iso_ms_now() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch()) %
                    1000;
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    std::tm tmv{};
    gmtime_r(&t, &tmv);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                  tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday, tmv.tm_hour,
                  tmv.tm_min, tmv.tm_sec, int(ms.count()));
    return std::string(buf);
}
const char* m5_domain_name(int d) {
    switch (d) {
        case 0: return "essay";
        case 1: return "prose";
        case 2: return "codeedit";
        case 3: return "general";
        default: return "none";
    }
}

bool file_exists(const std::string& p) {
    struct stat st;
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

// 128-bit rolling prefix fingerprint + exact token vector (collision-proof).
struct PrefixFp {
    int len = 0;
    uint64_t h1 = 0, h2 = 0;
    std::vector<uint32_t> tokens;
    bool ok() const { return len > 0 && int(tokens.size()) == len; }
};

inline void prefix_hash_add(uint64_t& h1, uint64_t& h2, uint32_t t) {
    h1 ^= uint64_t(t) + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2);
    h1 *= 0x100000001b3ULL;
    h2 += uint64_t(t) + 0x9e3779b97f4a7c15ULL;
    h2 = (h2 ^ (h2 >> 30)) * 0xbf58476d1ce4e5b9ULL;
    h2 = (h2 ^ (h2 >> 27)) * 0x94d049bb133111ebULL;
    h2 ^= h2 >> 31;
}

void prefix_hash_tokens(const uint32_t* t, int n, uint64_t& h1, uint64_t& h2) {
    h1 = 0x243f6a8885a308d3ULL;
    h2 = 0x13198a2e03707344ULL;
    for (int i = 0; i < n; ++i) prefix_hash_add(h1, h2, t[i]);
}

bool fp_equal(const PrefixFp& a, const PrefixFp& b) {
    return a.len == b.len && a.h1 == b.h1 && a.h2 == b.h2 &&
           a.tokens == b.tokens;
}

PrefixFp build_prefix_fp_tokens(const uint32_t* t, int len) {
    PrefixFp fp;
    if (!t || len <= 0) return fp;
    fp.len = len;
    fp.tokens.assign(t, t + len);
    prefix_hash_tokens(fp.tokens.data(), len, fp.h1, fp.h2);
    return fp;
}

// Recent-tail route histogram (last up to kM5TailWindow tokens).
struct TailHist {
    bool valid = false;
    int tokens = 0;
    std::vector<uint64_t> counts;
};

// Internal exception used to unwind a request whose client disconnected during
// prefill without touching prefix anchors/snapshots.
struct GenCancelled {};

std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' ||
                     s[b - 1] == '\n'))
        --b;
    return s.substr(a, b - a);
}

// Warm the host-down sidecar into the page cache at startup so the first
// request does not pay a cold 24 GB disk read inside M5Gpu::init().
void prewarm_file_cache(const std::string& p) {
    if (p.empty()) return;
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return;
    const double t0 = now_s();
    std::vector<char> buf(8u << 20);
    size_t total = 0;
    for (;;) {
        ssize_t n = ::read(fd, buf.data(), buf.size());
        if (n > 0) { total += size_t(n); continue; }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    ::close(fd);
    std::fprintf(stderr, "[m5-server] prewarmed sidecar %.2f GiB in %.2f s\n",
                 double(total) / (1024.0 * 1024.0 * 1024.0), now_s() - t0);
    std::fflush(stderr);
}

// ---------------------------------------------------------------------------
// Global stats (/stats schema subset consumed by the OpenCode plugin)
// ---------------------------------------------------------------------------
struct RecentRequestInfo {
    std::string time;
    std::string status;
    int prompt = 0;
    int cached = 0;
    int output = 0;
    double decode_tps = 0.0;
    double ttft_s = 0.0;
    double duration_s = 0.0;
    std::string domain = "none";
    int domain_id = -1;
    double hit_rate = 0.0;
    long promote_swaps = 0;
};

struct LastRequestInfo {
    bool valid = false;
    std::string id;
    std::string status;
    std::string finish_reason;
    std::string prefill_mode;
    int prompt_tokens = 0;
    int generated_tokens = 0;
    int reasoning_tokens = 0;
    int cached_tokens = 0;
    double prefill_s = 0.0;
    double prefill_tok_s = 0.0;            // computed suffix_tokens / prefill_s
    double effective_prefill_tok_s = 0.0;  // prompt_tokens / prefill_s (cache-adjusted)
    double decode_s = 0.0;
    double decode_tok_s = 0.0;
    double ttft_s = 0.0;
    double queue_s = 0.0;
    double duration_s = 0.0;
    bool spec_active = false;
    double spec_accept_rate = 0.0;
    bool prefix_hit = false;
    int prefix_hit_tokens = 0;
    int domain_id = -1;
    std::string domain = "none";
    double hit_rate = 0.0;
    long promote_swaps = 0;
};

struct ServerStats {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> requests_admitted{0};
    std::atomic<uint64_t> prefilling{0};
    std::atomic<uint64_t> running{0};
    std::atomic<uint64_t> waiting{0};
    std::atomic<uint64_t> peak_admitted{0};
    std::atomic<uint64_t> committed_decode{0};
    std::atomic<uint64_t> computed_prefill{0};
    std::atomic<uint64_t> decode_rounds{0};
    std::atomic<uint64_t> errors_total{0};
    std::atomic<uint64_t> cancelled_total{0};
    std::atomic<double> last_decode_tps{0.0};
    std::atomic<double> last_prefill_tps{0.0};
    std::atomic<double> last_effective_prefill_tps{0.0};
    std::atomic<double> last_spec_accept_rate{0.0};
    // Live state: 0 idle, 1 prefilling, 2 decoding.
    std::atomic<int> live_state{0};
    std::atomic<int> live_prompt_tokens{0};
    std::atomic<int> live_gen_tokens{0};
    std::atomic<double> live_decode_t0{0.0};
    std::atomic<double> live_spec_accept_rate{0.0};
    std::atomic<int> kv_used_tokens{0};
    std::atomic<int> kv_max_tokens{0};
    // Prefix-cache / snapshot / expert telemetry published by the engine.
    std::atomic<int> anchors_used{0};  // periodic anchors only (<= anchors_max)
    std::atomic<int> anchors_max{0};
    std::atomic<int> prompt_ends_used{0};
    std::atomic<int> prompt_ends_max{0};
    std::atomic<int> snapshots_used{0};
    std::atomic<int> snapshots_max{0};
    std::atomic<uint64_t> snapshot_bytes{0};
    std::atomic<uint64_t> prefix_hits{0};
    std::atomic<uint64_t> prefix_misses{0};
    std::atomic<uint64_t> saved_prefill_tokens{0};
    std::atomic<int> hot_experts{0};
    std::atomic<int> total_experts{0};
    std::atomic<uint64_t> cache_bytes{0};
    std::atomic<double> hit_rate{0.0};
    mutable std::mutex mu;
    std::vector<double> tps_history;
    std::vector<RecentRequestInfo> recent;
    LastRequestInfo last;
    double started_at = now_s();

    void publish_last(const RecentRequestInfo& rec) {
        std::lock_guard<std::mutex> lk(mu);
        recent.push_back(rec);
        if (recent.size() > 8) recent.erase(recent.begin());
    }
    void publish_tps(double tps) {
        if (!(tps > 0.0) || !std::isfinite(tps)) return;
        std::lock_guard<std::mutex> lk(mu);
        tps_history.push_back(tps);
        if (tps_history.size() > 32) tps_history.erase(tps_history.begin());
    }
};

struct GenTimings {
    double prefill_compute_s = 0.0;
    double state_copy_s = 0.0;
    double decode_anchor_copy_s = 0.0;  // periodic anchors captured during decode
    double queue_s = 0.0;
    double engine_init_s = 0.0;
    double cache_prep_s = 0.0;
    double observe_s = 0.0;
    double decode_s = 0.0;
    double ttft_s = 0.0;
    double draft_s = 0.0;
    double verify_s = 0.0;
    double plain_s = 0.0;
    double spec_observe_s = 0.0;
    double promote_s = 0.0;
    long promote_swaps = 0;
    uint64_t spec_rounds = 0;
    uint64_t spec_forwards = 0;
    uint64_t spec_drafts = 0;
    uint64_t spec_accepted = 0;
    uint64_t spec_suffix_drafts = 0;
    uint64_t spec_suffix_accepted = 0;
    uint64_t spec_suffix_proposals = 0;
    uint64_t spec_suffix_rounds = 0;
    uint64_t spec_suffix_ext_tokens = 0;
    uint64_t spec_plain_fallbacks = 0;
    uint64_t spec_k_counts[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint64_t spec_conf_discarded = 0;
    bool spec_active = false;
};

struct GenResult {
    std::vector<uint32_t> generated;
    bool stopped_eos = false;
    bool hit_length = false;
    bool cancelled = false;
    bool prefix_hit = false;
    int cached_tokens = 0;
    int suffix_tokens = 0;
    std::string prefill_mode = "cold";
    int tail_tokens = 0;
    bool tail_used = false;
    int domain = -1;
    double domain_cos = 0.0;
    int hot_slots = 0;
    int cache_cap = 0;
    double cache_hit_rate = 0.0;
    GenTimings timings;
    std::string error;
};

struct M5EngineOptions {
    bool use_sidecar = true;
    bool use_mtp = true;
    int max_ctx = 204800;
    int draft_tokens = 3;
    double draft_p_min = 0.5;
    bool kv_fp16 = true;
    int kv_mode = -1;  // -1 = default; 0=fp32, 1=fp16, 2=k8v4rot
    // B5 empirical A/B (1,039-token ctx1K prompt): --batch-prefill-max 2048
    // routes to gpu_batch_cold (48.3 s TTFT, tokens != module path), while
    // 256/1024 keep module_cold (5.55-5.78 s TTFT, bit-identical tokens).
    // Default matches the launcher's parity-clean 256 threshold.
    int batch_prefill_max = 256;
    int gpu_suffix_max = 2048;
    int prefix_anchors = 8;
    int anchor_stride = 1024;
    int hot_pin_slots = 0;  // 0 = auto (quant-aware dynamic hot budget)
    std::string mmproj_path;  // optional Pixtral mmproj GGUF (--mmproj)
    int pf_mb = 0;
    bool pf_profile = false;
    int session_slots = 8;
    double session_max_gb = 10.0;
    int prompt_end_slots = 8;
    bool no_module_warmup = false;
    bool no_vision_warmup = false;
    bool no_decode_warmup = false;
    bool no_big_warmup = false;
    int big_warmup_tokens = 0;
    int mtp_tail_threshold = 2048;
    int mtp_tail_window = 1024;
    bool timing = false;
    bool mm_gpu_batch = false;
    bool prompt_unpin = true;
    bool prompt_hostmiss = false;
    int module_anchor_chunk = 0;
    bool pf_vram_exp = true;
    bool pf_adapt_scratch = true;
    int pf_pref_mb = 1400;
    int pf_pref_min_tok = 4000;
    bool mtp_long_plain = true;
    bool suffix_debug = false;
    int mtp_suffix = 6;
    int suffix_domain_mode = 1;
    std::string turn_hist;
};

// Per-request vision encoder telemetry (0 B permanent VRAM: every device
// allocation inside m5_vision is transient and freed before encode returns).
struct VisionEncodeInfo {
    int images = 0;
    int rows = 0;       // embedding rows incl. [IMG_BREAK] rows
    int slots = 0;      // expanded prompt slots (rows + [IMG_END])
    int cache_hits = 0;
    int cache_misses = 0;
    double decode_ms = 0.0;      // host image decode (stb_image / base64)
    double encode_ms = 0.0;      // wall encode_rgb_image_ex sum
    double preprocess_ms = 0.0;
    double cuda_ms = 0.0;
    double total_ms = 0.0;
    uint64_t peak_device_bytes = 0;
    long long vram_delta_bytes = 0;  // cudaMemGetInfo free-after - free-before
};

struct VisionCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    uint64_t entries = 0;
    uint64_t bytes = 0;
    uint64_t max_entries = 16;
    uint64_t max_bytes = 256ull << 20;
};

// Per-session host snapshot: exact prefix tokens + fingerprint, recurrent
// state (GDP/conv), compact [layer][len][row] KV+indexer, MTP state, route
// counts and recent-tail histogram. Enables multi-session (parent + subagent)
// prefix reuse across interleaved requests without wiping unrelated anchors.
struct SessionSnapshot {
    bool valid = false;
    uint64_t lru = 0;
    int len = 0;
    bool origin_module = false;
    PrefixFp fp;
    TailHist tail;
    std::vector<uint64_t> routes;
    bool has_mtp = false;
    m5::mtp::M5MtpDrafter::State mtp;
    std::vector<uint8_t> rec;  // gdp_bytes_ + conv_bytes_
    std::vector<uint8_t> kv;   // compact n_attn * len * kv_row_bytes_
    std::vector<uint8_t> idx;  // compact n_attn * len * idx_row_bytes_
    size_t kv_layer_stride = 0;
    size_t idx_layer_stride = 0;
    size_t bytes = 0;
};

class M5Engine {
public:
    std::string image_root;  // optional local image root (empty = refuse local paths)
    M5Engine() = default;
    ~M5Engine() { shutdown(); }
    M5Engine(const M5Engine&) = delete;
    M5Engine& operator=(const M5Engine&) = delete;

    void shutdown() {
        gpu_.reset();
        mtp_.reset();
        vision_.reset();
        vision_cache_.clear();
        vision_cache_bytes_ = 0;
        vc_entries_.store(0);
        vc_bytes_.store(0);
        if (h_gdp_) { cudaFreeHost(h_gdp_); h_gdp_ = nullptr; }
        if (h_conv_) { cudaFreeHost(h_conv_); h_conv_ = nullptr; }
        if (h_kv_) { cudaFreeHost(h_kv_); h_kv_ = nullptr; h_kv_dev_ = nullptr; }
        if (h_idx_) { cudaFreeHost(h_idx_); h_idx_ = nullptr; }
        for (void*& p : anchor_bufs_) {
            if (p) { cudaFreeHost(p); p = nullptr; }
        }
        for (auto& pe : prompt_ends_) {
            if (pe.buf) { cudaFreeHost(pe.buf); pe.buf = nullptr; }
        }
        snapshots_.clear();
    }

    bool init(const std::string& model_path, const std::string& mtp_path,
              const std::string& sidecar_path, const M5EngineOptions& o, std::string& err) {
        model_path_ = model_path;
        mtp_path_ = mtp_path;
        sidecar_path_ = sidecar_path;
        mmproj_path_ = o.mmproj_path;
        opt_ = o;
        use_mtp_cfg_ = o.use_mtp;
        draft_tokens_ = o.draft_tokens;
        draft_p_min_ = o.draft_p_min;
        max_ctx_ = o.max_ctx;
        kv_mode_ = (o.kv_mode >= 0) ? o.kv_mode : (o.kv_fp16 ? 1 : 0);
        if (kv_mode_ < 0 || kv_mode_ > 2) {
            err = "invalid kv_mode (expected 0=fp32, 1=fp16, 2=k8v4rot)";
            return false;
        }
        kv_fp16_ = (kv_mode_ == 1);
        max_anchors_ = std::max(0, o.prefix_anchors);
        anchor_stride_ = std::max(8, o.anchor_stride);

        if (!model_.open(model_path_, err)) return false;
        if (!tok_.load(model_path_, err)) return false;

        if (mtp_path_.empty()) {
            const size_t slash = model_path_.find_last_of('/');
            const std::string dir = slash == std::string::npos ? "." : model_path_.substr(0, slash);
            mtp_path_ = dir + "/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf";
        }
        if (use_mtp_cfg_ && !file_exists(mtp_path_)) {
            err = "MTP model not found: " + mtp_path_;
            return false;
        }
        if (sidecar_path_.empty()) {
            std::string base = model_path_;
            if (base.size() > 5 && base.compare(base.size() - 5, 5, ".gguf") == 0)
                base.resize(base.size() - 5);
            sidecar_path_ = base + ".down_sidecar.bin";
        }
        if (o.use_sidecar && !file_exists(sidecar_path_)) {
            err = "host-down sidecar not found: " + sidecar_path_ +
                  " (pass --no-sidecar to disable)";
            return false;
        }
        if (!o.use_sidecar) sidecar_path_.clear();

        for (const auto& l : model_.layers) {
            if (l.is_gdn) ++n_gdp_; else ++n_attn_;
        }

        m5::M5PrefillOptions po;
        po.max_ctx = max_ctx_;
        po.max_chunk = std::min(max_ctx_, 65550);
        // Wave 5B C6: micro-batch 2048 -> 4096 cuts prefill micro-batch loops
        // and launches in half again; measured -0.6-0.9% prefill compute at
        // 64K/128K/200K and VRAM-safe at 200K (arena used 7208/7520 MiB with
        // the 1536 MiB hot-pin reserve). M5_PF_MB overrides.
        po.micro_batch = 4096;
        if (o.pf_mb >= 128) po.micro_batch = o.pf_mb;
        po.expert_cache_gb = 0.0;  // all routed experts pinned in host for persistent reuse
        po.pin_experts = true;
        // k8v4rot keeps the prefill module on fp16 KV; the handoff converts
        // fp16 KV/fp32 indexer into the active K8V4/Q8_0 format.
        po.kv_fp16 = (kv_mode_ != 0);
        po.track_tail_routes = true;
        po.cache_dense_pinned = true;  // B4 arena rebuild source (pinned host)
        po.verbose = false;
        po.profile = o.pf_profile;
        const double t0 = now_s();
        if (!pf_.init(&model_, po, err)) return false;
        // Wave 6B B4a: expose the prefill module's mapped pinned host expert
        // buffers as the decode hot-cache reload source (zero-copy H2D).
        pf_.get_host_expert_sources(host_expert_layers_);
        const double pf_init_s = now_s() - t0;

        const int n_layers = int(model_.layers.size());
        gdp_bytes_ = size_t(n_gdp_) * 24 * 64 * 128 * sizeof(float);
        conv_bytes_ = size_t(n_gdp_) * 3 * 16896 * sizeof(float);
        kv_row_bytes_ = (kv_mode_ == 2) ? size_t(416) : (kv_fp16_ ? size_t(1024) : size_t(2048));
        idx_row_bytes_ = (kv_mode_ == 2) ? size_t(136) : size_t(512);
        kv_bytes_ = size_t(n_attn_) * size_t(max_ctx_) * kv_row_bytes_;
        idx_bytes_ = size_t(n_attn_) * size_t(max_ctx_) * idx_row_bytes_;
        route_dim_ = size_t(n_layers) * 512;
        total_experts_ = 0;
        for (const auto& l : model_.layers)
            if (l.is_moe) total_experts_ += model_.cfg.experts;
        // Phase M5-8: larger snapshot ring default (8 slots / 10 GiB) so
        // parent + explore subagents keep their long-context prefixes.
        max_snapshots_ = o.session_slots;
        snap_max_bytes_ = size_t(10) << 30;
        if (o.session_max_gb >= 0.0)
            snap_max_bytes_ = size_t(o.session_max_gb * double(size_t(1) << 30));
        snapshots_.assign(size_t(max_snapshots_), SessionSnapshot{});
        if (cudaMallocHost(&h_gdp_, gdp_bytes_) != cudaSuccess ||
            cudaMallocHost(&h_conv_, conv_bytes_) != cudaSuccess ||
            cudaMallocHost(&h_idx_, idx_bytes_) != cudaSuccess) {
            err = "cudaMallocHost for pinned state handoff failed";
            return false;
        }
        // h_kv_ is mapped so an M5_KV_RAM=1 decode engine can alias the
        // pinned KV master buffer with zero copy (and device-visible rows).
        if (cudaHostAlloc(&h_kv_, kv_bytes_, cudaHostAllocMapped) != cudaSuccess) {
            err = "cudaHostAlloc(mapped) for pinned KV handoff failed";
            return false;
        }
        void* h_kv_dev = nullptr;
        if (cudaHostGetDevicePointer(&h_kv_dev, h_kv_, 0) != cudaSuccess) {
            cudaGetLastError();
            h_kv_dev = nullptr;
        }
        h_kv_dev_ = h_kv_dev;
        anchors_.resize(size_t(max_anchors_));
        anchor_bufs_.assign(size_t(max_anchors_), nullptr);
        max_prompt_ends_ = o.prompt_end_slots;
        prompt_ends_.assign(size_t(max_prompt_ends_), PromptEndAnchor{});
        // Pre-warm one tiny module prefill (same path as real long requests:
        // dense/GDN/attention/MoE kernels + hidden export) so the first user
        // request does not pay the one-time ~28 s JIT/hoist stall.
        if (!o.no_module_warmup) {
            try {
                const double wt0 = now_s();
                std::vector<uint32_t> wt(size_t(64), uint32_t(tok_.eos_id()));
                std::vector<float> wh;
                pf_.reset();
                pf_.prefill_with_hidden(wt.data(), int(wt.size()), nullptr, &wh, {});
                pf_.reset();
                std::fprintf(stderr,
                             "[m5-server] module warmup 64 tokens ok in %.2f s\n",
                             now_s() - wt0);
                std::fflush(stderr);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[m5-server] module warmup failed: %s\n", e.what());
                std::fflush(stderr);
                err = std::string("module warmup failed: ") + e.what();
                return false;
            }
        }
        if (!pf_.release_gpu(err)) return false;
        if (!sidecar_path_.empty()) prewarm_file_cache(sidecar_path_);
        if (!mmproj_path_.empty()) {
            if (!file_exists(mmproj_path_)) {
                err = "mmproj not found: " + mmproj_path_;
                return false;
            }
            vision_ = std::make_unique<m5::M5VisionEncoder>();
            m5::M5VisionOptions vo;
            vo.verbose = false;
            if (!vision_->init(mmproj_path_, vo, err)) {
                vision_.reset();
                return false;
            }
            // Load CUDA module + context state once at startup so per-request
            // cudaMemGetInfo baselines include zero permanent vision footprint.
            m5::m5_vision_cuda_warmup();
            // Warmup encode (tiny 56x56 image): touches the 1.83 GB mmap once
            // (page-cache warm for the first real image) and absorbs the
            // one-time CUDA driver growth (~2 MiB) that would otherwise show
            // up on the first request's encode delta.
            if (!o.no_vision_warmup) {
                std::vector<uint8_t> wpx(size_t(56) * 56 * 3, uint8_t(128));
                m5::M5VisionEncodeResult wres;
                std::string werr;
                const double wt0 = now_s();
                if (!vision_->encode_rgb_image_ex(wpx.data(), 56, 56, wres, werr)) {
                    std::fprintf(stderr, "[m5-server] vision warmup encode failed: %s\n",
                                 werr.c_str());
                } else {
                    std::fprintf(stderr,
                                 "[m5-server] vision warmup encode 56x56 ok: rows=%d "
                                 "cuda_ms=%.1f wall_s=%.2f\n",
                                 wres.n_rows, wres.cuda_ms, now_s() - wt0);
                }
                std::fflush(stderr);
            }
            const auto& vm = vision_->meta();
            const char* fmt = vm.matrix_format == m5::M5VisionMatrixFormat::Q8_0 ? "Q8_0"
                            : vm.matrix_format == m5::M5VisionMatrixFormat::BF16 ? "BF16"
                            : "F32";
            std::fprintf(stderr,
                         "[m5-server] vision ready: mmproj=%s fmt=%s tensors=%d kvs=%d\n",
                         mmproj_path_.c_str(), fmt, vm.n_tensors, vm.n_kvs);
        }
        // B3: startup decode warmup before /health 200.  Runs a few small
        // forward_batch calls through a real M5Gpu + MTP drafter instance and
        // a prepare_decode_cache() pass so CUDA module/JIT loading, first-touch
        // VMM mappings, pinned buffers and the drafter graph capture are paid
        // at startup instead of on the first user request.  The engine state
        // is then reset (pos=0, no anchors/snapshots/base prefix, MTP reset)
        // so the first request still has cached_tokens == 0 and zero pollution.
        double decode_warmup_s = 0.0;
        if (!o.no_decode_warmup) {
            const double dw0 = now_s();
            std::string derr;
            if (!ensure_decode_engine(derr, 8)) {
                std::fprintf(stderr, "[m5-server] decode warmup init failed: %s\n",
                             derr.c_str());
                gpu_.reset();
            } else {
                try {
                    gpu_->reset();
                    gpu_->set_host_miss(false);
                    std::vector<uint32_t> wt(8, uint32_t(tok_.eos_id()));
                    for (int rep = 0; rep < 3; ++rep) {
                        if (rep > 0) gpu_->reset();
                        gpu_->forward_batch(wt, nullptr, false);
                    }
                    gpu_->prepare_decode_cache(false, true);
                    gpu_->reset();
                    gpu_->set_host_miss(false);
                    if (mtp_) mtp_->reset();
                    mtp_prefix_coherent_ = false;
                    base_valid_ = false;
                    base_tokens_.clear();
                    live_tail_ = TailHist{};
                    last_anchor_pos_ = 0;
                    decode_warmup_s = now_s() - dw0;
                    std::fprintf(stderr,
                                 "[m5-server] decode warmup ok in %.2f s "
                                 "(hot_slots=%d)\n",
                                 decode_warmup_s, gpu_->hot_slots());
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[m5-server] decode warmup failed: %s\n",
                                 e.what());
                    gpu_.reset();
                    if (mtp_) mtp_->reset();
                    mtp_prefix_coherent_ = false;
                    base_valid_ = false;
                    base_tokens_.clear();
                    live_tail_ = TailHist{};
                    last_anchor_pos_ = 0;
                }
                std::fflush(stderr);
            }
            if (!o.no_decode_warmup && decode_warmup_s == 0.0)
                decode_warmup_s = now_s() - dw0;
        }
        // Wave 6B: big-prefill warmup after the decode engine/pool exist.
        // Mirrors one real arena-borrow module request (16K pseudo-random
        // tokens: all 512 experts routed per MoE layer, dense hoist + F1
        // pipeline, TC attention/indexer, heavy+light expert paths, CPU
        // offload, MTP target observe) so the first user request does not pay
        // first-use kernel/module/TLB costs.  All state is reset afterwards
        // (zero route counts, MTP reset, hot cache restored).
        if (!o.no_big_warmup && gpu_) {
            const double bw0 = now_s();
            try {
                int wn = 16384;
                if (o.big_warmup_tokens >= 4097 && o.big_warmup_tokens <= 32768)
                    wn = o.big_warmup_tokens;
                if (wn > max_ctx_) wn = max_ctx_;
                const int nvocab = model_.cfg.vocab > 0 ? model_.cfg.vocab : 262144;
                std::vector<uint32_t> bt(static_cast<size_t>(wn));
                uint32_t rr = 0x1234abcdU;
                for (int i = 0; i < wn; ++i) {
                    rr = rr * 1664525u + 1013904223u;
                    bt[static_cast<size_t>(i)] = uint32_t(rr >> 8) % uint32_t(nvocab);
                }
                gpu_->ensure_state_capacity(wn, /*reload_hot=*/false);
                cudaDeviceSynchronize();
                const size_t pool_bytes = gpu_->pool_bytes();
                size_t keep_bytes = gpu_->pool_reserve_bytes();
                size_t arena_bytes =
                    pool_bytes > keep_bytes ? pool_bytes - keep_bytes : pool_bytes;
                std::string aerr;
                bool aok = pf_.acquire_arena(gpu_->pool_data(), arena_bytes, wn, wn, aerr);
                if (!aok && keep_bytes > 0) {
                    keep_bytes = 0;
                    arena_bytes = pool_bytes;
                    aerr.clear();
                    aok = pf_.acquire_arena(gpu_->pool_data(), arena_bytes, wn, wn, aerr);
                }
                if (!aok) throw std::runtime_error("acquire_arena: " + aerr);
                {
                    const size_t used0 = pf_.arena_used_bytes();
                    const size_t slack = arena_bytes > used0 ? arena_bytes - used0 : 0;
                    const size_t margin = size_t(4) << 20;
                    size_t reserve = 0;
                    if (slack > margin)
                        reserve = std::min<size_t>(slack - margin, size_t(384) << 20);
                    if (reserve >= (size_t(8) << 20)) (void)pf_.arena_reserve(reserve);
                    std::vector<std::vector<const uint8_t*>> vu, vd;
                    const int nsurv = gpu_->collect_pool_experts(
                        uint64_t(pf_.arena_used_bytes()), vu, vd);
                    if (nsurv > 0)
                        pf_.set_expert_vram_tables(std::move(vu), std::move(vd));
                    else
                        pf_.clear_expert_vram_tables();
                }
                pf_.reset();
                pf_.reset_timings();
                std::vector<float> hid;
                pf_.prefill_with_hidden(bt.data(), wn, nullptr, &hid, {});
                if (mtp_ && use_mtp_cfg_ && int(hid.size() / 3072) >= wn)
                    mtp_->observe_target_batch(bt.data(), hid.data(), wn, 0);
                const size_t used = pf_.arena_used_bytes();
                pf_.release_arena();
                gpu_->reset(/*skip_kv_zero=*/true);
                gpu_->invalidate_pool_prefix(used);
                gpu_->set_route_counts(nullptr, 0);
                gpu_->set_tail_route_counts(nullptr, 0);
                gpu_->set_recent_route_counts(nullptr, 0);
                if (mtp_) mtp_->reset();
                mtp_prefix_coherent_ = false;
                base_valid_ = false;
                base_tokens_.clear();
                live_tail_ = TailHist{};
                last_anchor_pos_ = 0;
                gpu_->set_host_miss(false);
                gpu_->prepare_decode_cache(false, true);
                std::fprintf(stderr,
                             "[m5-server] big-prefill warmup %d tokens ok in %.2f s\n", wn,
                             now_s() - bw0);
                std::fflush(stderr);
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[m5-server] big-prefill warmup failed: %s\n",
                             e.what());
                std::fflush(stderr);
                try {
                    if (pf_.gpu_acquired() || pf_.arena_active()) pf_.release_arena();
                } catch (...) {
                }
                try {
                    gpu_->reset(/*skip_kv_zero=*/true);
                    gpu_->invalidate_pool_prefix(gpu_->pool_bytes());
                    gpu_->set_route_counts(nullptr, 0);
                    gpu_->set_tail_route_counts(nullptr, 0);
                    gpu_->set_recent_route_counts(nullptr, 0);
                    if (mtp_) mtp_->reset();
                    mtp_prefix_coherent_ = false;
                    base_valid_ = false;
                    base_tokens_.clear();
                    live_tail_ = TailHist{};
                    last_anchor_pos_ = 0;
                    gpu_->set_host_miss(false);
                    gpu_->prepare_decode_cache(false, true);
                } catch (...) {
                }
                std::fflush(stderr);
            }
        }
        std::fprintf(stderr,
                     "[m5-server] engine ready: model=%s max_ctx=%d max_chunk=%d kv_fp16=%d "
                     "kv_mode=%d batch_max=%d suffix_max=%d anchors=%d stride=%d use_mtp=%d "
                     "sidecar=%s prefill_init_s=%.2f decode_warmup_s=%.2f\n",
                     model_path_.c_str(), max_ctx_, po.max_chunk, int(kv_fp16_), kv_mode_,
                     opt_.batch_prefill_max, opt_.gpu_suffix_max, max_anchors_,
                     anchor_stride_, int(use_mtp_cfg_),
                     sidecar_path_.empty() ? "off" : sidecar_path_.c_str(), pf_init_s,
                     decode_warmup_s);
        std::fflush(stderr);
        ready_ = true;
        return true;
    }

    int max_ctx() const { return max_ctx_; }
    const m5::M5TekkenTokenizer& tokenizer() const { return tok_; }
    bool use_mtp() const { return use_mtp_cfg_; }
    bool kv_fp16() const { return kv_fp16_; }
    bool vision_ready() const { return vision_ != nullptr && vision_->ready(); }
    const std::string& model_path() const { return model_path_; }
    int total_experts() const { return total_experts_; }
    int anchor_slots_max() const { return max_anchors_; }
    std::string drafter_label() const {
        if (!use_mtp_cfg_) return std::string("none");
        return std::string("MTP-") + std::to_string(draft_tokens_) + " + suffix";
    }
    void set_server_stats(ServerStats* s) {
        stats_ = s;
        if (!stats_) return;
        stats_->total_experts.store(total_experts_);
        stats_->anchors_max.store(max_anchors_);
        stats_->prompt_ends_max.store(max_prompt_ends_);
        stats_->snapshots_max.store(max_snapshots_);
        stats_->kv_max_tokens.store(max_ctx_);
        publish_cache_stats();
    }

    // Bounded content-hash vision embedding cache (LRU, 16 entries / 256 MiB):
    // key = SHA-256(raw image bytes || mmproj path/meta). On HIT no decode or
    // CUDA vision encode is performed; the shared embedding rows/grid are
    // reused directly by the response (~0 ms vs ~2.6 s encode).
    static constexpr size_t kVisionCacheMaxEntries = 16;
    static constexpr uint64_t kVisionCacheMaxBytes = 256ull << 20;

    VisionCacheStats vision_cache_stats() const {
        VisionCacheStats st;
        st.hits = vc_hits_.load();
        st.misses = vc_misses_.load();
        st.evictions = vc_evictions_.load();
        st.entries = vc_entries_.load();
        st.bytes = vc_bytes_.load();
        st.max_entries = kVisionCacheMaxEntries;
        st.max_bytes = kVisionCacheMaxBytes;
        return st;
    }

    // Decode + Pixtral-encode images (data URI / local path / file:// / raw
    // base64). Serialized with generation on the engine mutex. Every CUDA
    // allocation inside the vision encoder is transient (0 B permanent VRAM).
    // out receives shared_ptr embeddings + per-image SHA-256 hex keys (used
    // both as cache keys and to derive collision-free prefix-key token ids).
    bool encode_images(const std::vector<std::string>& refs,
                       std::vector<std::shared_ptr<const m5::M5ImageEmbedding>>& out,
                       std::vector<std::string>& out_keys,
                       VisionEncodeInfo& info, std::string& err) {
        out.clear();
        out_keys.clear();
        info = VisionEncodeInfo{};
        if (refs.empty()) return true;
        if (!vision_ || !vision_->ready()) {
            err = "image input requires --mmproj (Pixtral vision encoder not configured)";
            return false;
        }
        std::unique_lock<std::mutex> lk(mu_);
        const auto t_all0 = Clock::now();
        size_t free0 = 0, total0 = 0;
        bool have_free0 = false;
        bool did_encode = false;
        // Low-VRAM fallback: at long context the decode expert pool + KV leave
        // too little free VRAM for the vision encoder's transient cudaMalloc
        // scratch (up to ~269 MiB for a 2048x2048 image). Once a loan is made,
        // subsequent images in the same request reuse it (growing if needed).
        uint8_t* vision_loan = nullptr;
        size_t vision_loan_bytes = 0;
        auto is_vision_oom = [](const std::string& e) {
            return e.find("out of memory") != std::string::npos ||
                   e.find("cudaErrorMemoryAllocation") != std::string::npos ||
                   e.find("memory allocation") != std::string::npos;
        };
        for (size_t i = 0; i < refs.size(); ++i) {
            std::vector<uint8_t> raw;
            if (!q4::vision::resolve_image_ref_bytes(refs[i], raw, err, image_root)) {
                err = "image decode (" + std::to_string(i) + "): " + err;
                return false;
            }
            const std::string key = vision_cache_key(raw);
            const std::string key_short = key.substr(0, 16);
            auto it = vision_cache_.find(key);
            if (it != vision_cache_.end()) {
                VisionCacheEntry& e = it->second;
                e.stamp = ++vision_cache_stamp_;
                vc_hits_.fetch_add(1);
                info.cache_hits += 1;
                info.images += 1;
                const int rows = e.img->n_rows();
                const int slots = int(m5::M5VisionEncoder::expanded_slots_for_grid(
                    e.img->grid_h, e.img->grid_w));
                info.rows += rows;
                info.slots += slots;
                out.push_back(e.img);
                out_keys.push_back(key);
                std::fprintf(stderr,
                             "[m5-server] vision cache=HIT key=%s image=%zu "
                             "grid=%dx%d rows=%d slots=%d saved_encode_ms=%.1f\n",
                             key_short.c_str(), i, e.img->grid_h, e.img->grid_w,
                             rows, slots, e.encode_ms);
                std::fflush(stderr);
                continue;
            }
            vc_misses_.fetch_add(1);
            info.cache_misses += 1;
            const auto td0 = Clock::now();
            q4::vision::rgb_image im;
            if (!q4::vision::decode_image_memory(raw.data(), raw.size(), im, err)) {
                err = "image decode (" + std::to_string(i) + "): " + err;
                return false;
            }
            const double dec_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - td0).count();
            if (!did_encode) {
                (void)cudaDeviceSynchronize();
                const cudaError_t ce0 = cudaMemGetInfo(&free0, &total0);
                have_free0 = (ce0 == cudaSuccess);
                did_encode = true;
            }
            m5::M5VisionEncodeResult res;
            const auto te0 = Clock::now();
            bool enc_ok = false;
            if (vision_loan) {
                enc_ok = vision_->encode_rgb_image_ex_scratch(
                    im.rgb.data(), im.width, im.height, vision_loan,
                    vision_loan_bytes, res, err);
            } else {
                enc_ok = vision_->encode_rgb_image_ex(im.rgb.data(), im.width,
                                                      im.height, res, err);
            }
            if (!enc_ok && is_vision_oom(err)) {
                // Retry using a transient loan of the expert-pool low prefix
                // (the same region the prefill module borrows). Pinned hot
                // slots in the high-address reserve are never included; the
                // slots overwritten are invalidated and reloaded by the next
                // prepare_decode_cache(), so decode speed/quality are kept.
                size_t need = 0;
                std::string serr;
                if (vision_->scratch_bytes_for_image(
                        im.width, im.height, vision_->options().f32_reference,
                        need, serr)) {
                    if (!vision_loan || need > vision_loan_bytes) {
                        if (!gpu_) {
                            std::string derr;
                            (void)ensure_decode_engine(derr);
                        }
                        std::string gerr;
                        uint8_t* loan =
                            gpu_ ? gpu_->loan_pool_scratch(need, gerr) : nullptr;
                        if (loan) {
                            std::fprintf(
                                stderr,
                                "[m5-server] vision scratch loan %.1f MiB for "
                                "image=%zu %dx%d (cudaMalloc %s)\n",
                                double(need) / (1024.0 * 1024.0), i, im.width,
                                im.height, err.c_str());
                            std::fflush(stderr);
                            vision_loan = loan;
                            vision_loan_bytes = need;
                        } else {
                            std::fprintf(
                                stderr,
                                "[m5-server] vision scratch loan unavailable: "
                                "%s\n",
                                gerr.empty() ? "no pool" : gerr.c_str());
                            std::fflush(stderr);
                        }
                    }
                    if (vision_loan) {
                        (void)cudaGetLastError();
                        err.clear();
                        enc_ok = vision_->encode_rgb_image_ex_scratch(
                            im.rgb.data(), im.width, im.height, vision_loan,
                            vision_loan_bytes, res, err);
                    }
                }
            }
            if (!enc_ok) {
                err = "vision encode (" + std::to_string(i) + "): " + err;
                return false;
            }
            const double enc_ms =
                std::chrono::duration<double, std::milli>(Clock::now() - te0).count();
            auto emb = std::make_shared<m5::M5ImageEmbedding>();
            emb->grid_h = res.grid_h;
            emb->grid_w = res.grid_w;
            emb->rows = std::move(res.emb_rows);
            {
                bool nonfinite = false;
                for (float v : emb->rows) {
                    if (!std::isfinite(v)) { nonfinite = true; break; }
                }
                if (nonfinite) {
                    err = "vision encode (" + std::to_string(i) +
                          "): non-finite embedding values";
                    return false;
                }
            }
            const int rows = emb->n_rows();
            const int slots = int(m5::M5VisionEncoder::expanded_slots_for_grid(
                emb->grid_h, emb->grid_w));
            info.images += 1;
            info.rows += rows;
            info.slots += slots;
            info.encode_ms += enc_ms;
            info.preprocess_ms += res.preprocess_ms;
            info.cuda_ms += res.cuda_ms;
            if (res.peak_device_bytes > info.peak_device_bytes)
                info.peak_device_bytes = res.peak_device_bytes;
            const double total_ms = dec_ms + enc_ms;
            vision_cache_put(key, emb, uint64_t(emb->rows.size()) * sizeof(float),
                             total_ms);
            out.push_back(emb);
            out_keys.push_back(key);
            std::fprintf(stderr,
                         "[m5-server] vision cache=MISS key=%s image=%zu src=%dx%d "
                         "resized=%dx%d grid=%dx%d rows=%d slots=%d decode_ms=%.1f "
                         "pre_ms=%.1f cuda_ms=%.1f total_ms=%.1f peak_mib=%.1f\n",
                         key_short.c_str(), i, res.src_width, res.src_height,
                         res.resized_width, res.resized_height, res.grid_h, res.grid_w,
                         rows, slots, dec_ms, res.preprocess_ms, res.cuda_ms,
                         total_ms,
                         double(res.peak_device_bytes) / (1024.0 * 1024.0));
            std::fflush(stderr);
        }
        size_t free1 = 0, total1 = 0;
        info.vram_delta_bytes = 0;
        if (did_encode) {
            (void)cudaDeviceSynchronize();
            const cudaError_t ce1 = cudaMemGetInfo(&free1, &total1);
            info.vram_delta_bytes =
                (have_free0 && ce1 == cudaSuccess)
                    ? (long long)free1 - (long long)free0
                    : 0;
        }
        info.total_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - t_all0).count();
        info.decode_ms = std::max(0.0, info.total_ms - info.encode_ms);
        std::fprintf(stderr,
                     "[m5-server] vision done images=%d hits=%d misses=%d rows=%d "
                     "slots=%d total_ms=%.1f vram_delta_bytes=%lld peak_mib=%.1f\n",
                     info.images, info.cache_hits, info.cache_misses, info.rows,
                     info.slots, info.total_ms, info.vram_delta_bytes,
                     double(info.peak_device_bytes) / (1024.0 * 1024.0));
        std::fflush(stderr);
        return true;
    }

    bool generate(const std::vector<uint32_t>& prompt, int max_tokens,
                  const m5::M5SamplingParams& sp,
                  const std::function<bool(uint32_t)>& on_token, GenResult& r,
                  ServerStats& stats,
                  const std::vector<m5::M5MmSpan>& mm_spans = {},
                  const std::function<bool()>* is_cancelled = nullptr) {
        auto cancelled_now = [&]() -> bool {
            return is_cancelled && *is_cancelled && (*is_cancelled)();
        };
        const double t_q0 = now_s();
        std::unique_lock<std::mutex> lk(mu_, std::defer_lock);
        uint64_t my_ticket = 0;
        bool queued = false;
        {
            std::lock_guard<std::mutex> qlk(q_mu_);
            if (wait_q_.empty() && lk.try_lock()) {
                // Engine free and no waiters: fast path (strict FIFO preserved).
            } else {
                my_ticket = next_ticket_++;
                wait_q_.push_back(my_ticket);
                queued = true;
            }
        }
        // Release the engine lock and wake the next FIFO waiter on every return
        // path of generate().
        struct UnlockNotify {
            std::unique_lock<std::mutex>& lk;
            std::mutex& qmu;
            std::condition_variable& qcv;
            ~UnlockNotify() {
                if (lk.owns_lock()) {
                    lk.unlock();
                    { std::lock_guard<std::mutex> g(qmu); }
                    qcv.notify_all();
                }
            }
        } unlock_notify{lk, q_mu_, q_cv_};
        if (queued) {
            stats.waiting.fetch_add(1);
            for (;;) {
                bool got = false;
                {
                    std::unique_lock<std::mutex> qlk(q_mu_);
                    if (cancelled_now()) {
                        auto it = std::find(wait_q_.begin(), wait_q_.end(), my_ticket);
                        if (it != wait_q_.end()) wait_q_.erase(it);
                        q_cv_.notify_all();
                        stats.waiting.fetch_sub(1);
                        r = GenResult{};
                        r.timings.queue_s = now_s() - t_q0;
                        r.cancelled = true;
                        return true;
                    }
                    if (!wait_q_.empty() && wait_q_.front() == my_ticket) {
                        if (lk.try_lock()) {
                            wait_q_.pop_front();
                            got = true;
                            q_cv_.notify_all();
                        }
                    }
                    if (!got) q_cv_.wait_for(qlk, std::chrono::milliseconds(10));
                }
                if (got) break;
            }
            stats.waiting.fetch_sub(1);
            queued = false;
        }
        r = GenResult{};
        r.timings.queue_s = now_s() - t_q0;
        if (cancelled_now()) { r.cancelled = true; return true; }
        const int n = int(prompt.size());
        if (n <= 0) { r.error = "empty prompt"; return false; }
        if (n >= max_ctx_ - 1) { r.error = "prompt exceeds context window"; return false; }
        if (max_tokens <= 0) max_tokens = 1;
        const int cap = max_ctx_ - n - 8;
        if (cap < 1) { r.error = "no room for generation in context window"; return false; }
        if (max_tokens > cap) { max_tokens = cap; r.hit_length = true; }

        // Multimodal (Pixtral) request: placeholder token positions in
        // mm_spans are replaced by 3072-dim F32 projected vision rows. The
        // caller encodes real images into unique hash-derived synthetic token
        // ids inside the spans, so the prompt token vector (base_tokens_ /
        // PrefixFp / anchors / snapshots) identifies image content exactly:
        // same image history matches, different images never collide. MTP and
        // prefix caching stay fully active on multimodal turns; MTP observation
        // uses the same vision rows as input embeddings for span positions.
        const bool has_mm = !mm_spans.empty();
        if (has_mm) {
            for (const auto& sp : mm_spans) {
                if (!sp.rows || sp.start < 0 || sp.count < 0 || sp.start + sp.count > n) {
                    r.error = "invalid multimodal embedding span";
                    return false;
                }
            }
        }
        const bool mtp_use = use_mtp_cfg_;
        const bool anchors_use = prefix_anchors_enabled();
        // B2: MTP tail-window observation for long module prefill.  The M5
        // MTP block is a single attention+MoE layer with its own NoPE MQA
        // KV + DSA indexer cache and no recurrent (GDN) state.  For prompts
        // above the threshold we observe only the last `window` tokens (+1
        // prior target hidden row) and draft attention/indexer read only that
        // window; target verification stays exact greedy.
        const int mtp_tail_threshold = opt_.mtp_tail_threshold;
        const int mtp_tail_window = opt_.mtp_tail_window;
        auto local_mm_spans = [&](int begin, int len) {
            std::vector<m5::M5MmSpan> out;
            if (!has_mm) return out;
            out.reserve(mm_spans.size());
            for (const auto& sp : mm_spans) {
                const int s0 = std::max(sp.start, begin);
                const int s1 = std::min(sp.start + sp.count, begin + len);
                if (s0 < s1) {
                    m5::M5MmSpan l;
                    l.start = s0 - begin;
                    l.count = s1 - s0;
                    l.rows = sp.rows + size_t(s0 - sp.start) * size_t(m5::kM5VisionProjection);
                    out.push_back(l);
                }
            }
            return out;
        };
        // Feed an MTP observation batch at `pos`, supplying the projected
        // vision embedding rows for positions covered by image spans so the
        // drafter sees the exact same input embeddings as the target model
        // (synthetic out-of-vocab prefix-key token ids are never looked up).
        auto mtp_observe = [&](const uint32_t* toks, const float* hids, int m, int pos) {
            if (!mtp_ || !mtp_use || m <= 0) return;
            if (!has_mm) {
                mtp_->observe_target_batch(toks, hids, m, pos);
                return;
            }
            const std::vector<m5::M5MmSpan> csp = local_mm_spans(pos, m);
            if (csp.empty()) {
                mtp_->observe_target_batch(toks, hids, m, pos);
                return;
            }
            const size_t H = size_t(m5::kM5VisionProjection);
            std::vector<float> emb(size_t(m) * H);
            std::vector<uint8_t> mask(size_t(m), 0);
            for (const auto& sp : csp) {
                for (int k = 0; k < sp.count; ++k) {
                    const int idx = sp.start + k;
                    if (idx < 0 || idx >= m) continue;
                    std::memcpy(emb.data() + size_t(idx) * H,
                                sp.rows + size_t(k) * H, H * sizeof(float));
                    mask[size_t(idx)] = 1;
                }
            }
            mtp_->observe_target_batch_mm(toks, hids, m, pos, emb.data(), mask.data());
        };

        if (cancelled_now()) { r.cancelled = true; return true; }
        active_prompt_ = prompt.data();
        active_prompt_n_ = n;
        active_generated_ = &r.generated;
        struct ActiveGuard {
            M5Engine* e;
            ~ActiveGuard() {
                e->active_prompt_ = nullptr;
                e->active_prompt_n_ = 0;
                e->active_generated_ = nullptr;
            }
        } active_guard{this};
        const auto t_req = Clock::now();
        const std::clock_t req_cpu0 = std::clock();
        if (opt_.timing && gpu_) gpu_->reset_timings();
        stats.requests_admitted.fetch_add(1);
        stats.prefilling.store(1);
        stats.running.store(1);
        stats.live_prompt_tokens.store(n);
        stats.live_gen_tokens.store(0);
        stats.live_spec_accept_rate.store(0.0);
        stats.live_decode_t0.store(0.0);
        stats.live_state.store(1);
        stats.kv_used_tokens.store(n);
        bool ok = false;
        bool mutated = false;
        try {
            std::string err;
            if (cancelled_now()) throw GenCancelled{};
            // ---- prefix matching & plan (fingerprint-keyed multi-session) ----
            const bool target_module = n > opt_.batch_prefill_max;
            int L_live = 0;
            int base_len = 0;
            if (base_valid_ && gpu_ && !base_tokens_.empty() &&
                gpu_->position() == int(base_tokens_.size())) {
                base_len = int(base_tokens_.size());
                const int m = std::min(n, base_len);
                while (L_live < m && prompt[size_t(L_live)] == base_tokens_[size_t(L_live)])
                    ++L_live;
            }
            enum Kind { kNone = 0, kLive = 1, kPromptEnd = 2, kSlot = 3, kSnapshot = 4 };
            auto fp_matches_prompt = [&](const PrefixFp& fp) -> bool {
                if (!fp.ok() || fp.len > n) return false;
                uint64_t h1 = 0, h2 = 0;
                prefix_hash_tokens(prompt.data(), fp.len, h1, h2);
                if (h1 != fp.h1 || h2 != fp.h2) return false;
                return std::equal(fp.tokens.begin(), fp.tokens.end(), prompt.begin());
            };
            auto snapshot_covers_prefix = [&](const PrefixFp& fp) -> int {
                for (int i = 0; i < max_snapshots_; ++i) {
                    const SessionSnapshot& s = snapshots_[size_t(i)];
                    if (!s.valid || s.len < fp.len) continue;
                    if (s.origin_module != target_module) continue;
                    if (int(s.fp.tokens.size()) < fp.len) continue;
                    if (!std::equal(fp.tokens.begin(), fp.tokens.end(),
                                    s.fp.tokens.begin()))
                        continue;
                    return i;
                }
                return -1;
            };
            Kind rkind = kNone;
            int rslot = -1;
            int resume_pos = 0;
            int kv_snap = -1;
            int best_rank = 0;
            auto kind_rank = [](int k) -> int {
                switch (k) {
                    case kLive: return 5;
                    case kPromptEnd: return 4;
                    case kSnapshot: return 3;
                    case kSlot: return 2;
                    default: return 0;
                }
            };
            auto consider = [&](int pos, Kind kind, int slot, int snap) {
                if (pos <= 0 || pos > n) return;
                if (pos == n) {
                    if (kind == kPromptEnd) {
                        if (!(slot >= 0 && slot < int(prompt_ends_.size()) &&
                              prompt_ends_[size_t(slot)].valid &&
                              prompt_ends_[size_t(slot)].len == n &&
                              prompt_ends_[size_t(slot)].has_logits))
                            return;
                    } else {
                        return;
                    }
                }
                const int rk = kind_rank(kind);
                if (pos > resume_pos || (pos == resume_pos && rk > best_rank)) {
                    resume_pos = pos;
                    rkind = kind;
                    rslot = slot;
                    kv_snap = snap;
                    best_rank = rk;
                }
            };
            if (base_valid_ && gpu_ && base_len > 0 && L_live >= base_len &&
                n > base_len && base_module_prefix_ == target_module) {
                consider(base_len, kLive, -1, -1);
            }
            for (int i = 0; i < int(prompt_ends_.size()); ++i) {
                const PromptEndAnchor& pe = prompt_ends_[size_t(i)];
                if (!pe.valid || pe.module != target_module) continue;
                if (!fp_matches_prompt(pe.fp)) continue;
                const bool in_vram = base_valid_ && gpu_ && pe.len <= L_live &&
                                     pe.len <= base_len;
                if (in_vram) {
                    consider(pe.len, kPromptEnd, i, -1);
                } else {
                    const int sn = snapshot_covers_prefix(pe.fp);
                    if (sn >= 0) consider(pe.len, kPromptEnd, i, sn);
                }
            }
            for (int i = 0; i < max_anchors_; ++i) {
                const Anchor& a = anchors_[size_t(i)];
                if (!a.valid || a.origin_module != target_module) continue;
                if (a.prefix_len >= n) continue;
                if (!fp_matches_prompt(a.fp)) continue;
                const bool in_vram = base_valid_ && gpu_ && a.prefix_len <= L_live &&
                                     a.prefix_len <= base_len;
                if (in_vram) {
                    consider(a.prefix_len, kSlot, i, -1);
                } else {
                    const int sn = snapshot_covers_prefix(a.fp);
                    if (sn >= 0) consider(a.prefix_len, kSlot, i, sn);
                }
            }
            for (int i = 0; i < max_snapshots_; ++i) {
                const SessionSnapshot& s = snapshots_[size_t(i)];
                if (!s.valid || s.origin_module != target_module) continue;
                if (s.len <= 0 || s.len >= n || s.kv.empty()) continue;
                if (!fp_matches_prompt(s.fp)) continue;
                consider(s.len, kSnapshot, i, i);
            }
            if (resume_pos > 0 && kv_snap < 0 &&
                (!gpu_ || !base_valid_ || gpu_->position() < resume_pos)) {
                resume_pos = 0;
                rkind = kNone;
                rslot = -1;
            }

            // Multimodal prompts always use the fast M5Prefill module path
            // (M5-2c/2d SOTA prefill; M5MmSpan row substitution in
            // prefill_with_hidden). Text-only prompts <= batch_prefill_max keep
            // the exact final22 M5Gpu batch-prefill path. M5_MM_GPU_BATCH=1 is
            // a verification override that routes short <=2048-token image
            // prompts through the M5Gpu batch-prefill span path instead.
            const bool force_gpu_mm = opt_.mm_gpu_batch;
            bool gpu_path = !target_module && (!has_mm || force_gpu_mm);
            if (target_module) {
                const int suffix = n - resume_pos;
                if (resume_pos > 0 && suffix <= opt_.gpu_suffix_max &&
                    (gpu_ || kv_snap >= 0))
                    gpu_path = true;
            }
            if (cancelled_now()) throw GenCancelled{};
            // Preserve the current live session in the host snapshot ring
            // before any cross-session resume/cold overwrite. Never wipe
            // unrelated anchors/prompt-ends/snapshots.
            if (rkind != kLive) {
                capture_live_snapshot(kv_snap);
                base_tokens_.clear();
                base_valid_ = false;
                live_tail_ = TailHist{};
                publish_cache_stats();
            }
            r.cached_tokens = resume_pos;
            r.suffix_tokens = n - resume_pos;
            r.prefix_hit = resume_pos > 0;
            if (r.prefix_hit) {
                stats.prefix_hits.fetch_add(1);
                stats.saved_prefill_tokens.fetch_add(uint64_t(resume_pos));
            } else {
                stats.prefix_misses.fetch_add(1);
            }
            // Wave 4B Q5A: committed decode promotion counters are conversation
            // state. A cold request (no prefix reuse) is a new unrelated
            // session; drop prior-request hit history so it cannot override the
            // new prompt's domain/prompt hot set. Genuine prefix continuations
            // keep the history for fast multi-turn reuse.
            if (resume_pos == 0) {
                promote_hits_persist_.clear();
                if (gpu_) gpu_->reset_promote_hits();
            }
            const bool origin_module = target_module;
            // Turn tail context: source histogram ending at resume_pos +
            // position-addressed route ring for newly forwarded tokens.
            turn_tail_src_ = tail_for_candidate(rkind, rslot);
            turn_tail_src_pos_ = resume_pos;
            // When an anchor/prompt-end state is used to resume at resume_pos,
            // preserve it in the periodic anchor table.
            if (rkind == kPromptEnd && rslot >= 0 &&
                rslot < int(prompt_ends_.size()) && prompt_ends_[size_t(rslot)].valid) {
                promote_prompt_end_to_anchor(rslot);
            }
            const std::vector<float>* pe_resume_logits =
                (rkind == kPromptEnd && rslot >= 0 &&
                 rslot < int(prompt_ends_.size()))
                    ? &prompt_ends_[size_t(rslot)].logits
                    : nullptr;
            std::vector<float> logits;
            const uint32_t eos_id = tok_.eos_id();

            TailHist prompt_tail;
            if (gpu_path) {
                double ti0 = now_s();
                if (!ensure_decode_engine(err, n))
                    throw std::runtime_error("decode engine init: " + err);
                r.timings.engine_init_s += now_s() - ti0;
                bool mtp_ok = false;
                if (resume_pos == 0) {
                    mutated = true;
                    gpu_->set_host_miss(false);
                    gpu_->reset();
                    if (opt_.prompt_unpin) gpu_->unpin_pool();
                    const bool prompt_hostmiss = opt_.prompt_hostmiss;
                    if (prompt_hostmiss) gpu_->set_host_miss(true);
                    if (mtp_use && mtp_) {
                        mtp_->reset();
                        mtp_ok = true;
                        mtp_prefix_coherent_ = true;
                    } else {
                        mtp_prefix_coherent_ = false;
                    }
                    const double gpu_pf_t0 = now_s();
                    std::vector<float> mtp_hrow;
                    for (int i = 0; i < n; i += 8) {
                        if (cancelled_now()) {
                            r.timings.prefill_compute_s += now_s() - gpu_pf_t0;
                            throw GenCancelled{};
                        }
                        const int cn = std::min(8, n - i);
                        std::vector<uint32_t> chunk(prompt.begin() + i, prompt.begin() + i + cn);
                        std::vector<float>* lp = (i + cn == n) ? &logits : nullptr;
                        if (has_mm) {
                            const auto cs = local_mm_spans(i, cn);
                            gpu_->forward_batch(chunk, lp, false, cs);
                        } else {
                            gpu_->forward_batch(chunk, lp, false);
                        }
                        if (mtp_use && mtp_) {
                            gpu_->get_hidden(mtp_hrow);
                            mtp_observe(chunk.data(), mtp_hrow.data(), cn, i);
                        }
                        const int cur = i + cn;
                        if (anchors_use && cur < n &&
                            cur - last_anchor_pos_ >= anchor_stride_)
                            capture_periodic_anchor(cur, origin_module, &r.timings);
                    }
                    if (cancelled_now()) {
                        r.timings.prefill_compute_s += now_s() - gpu_pf_t0;
                        throw GenCancelled{};
                    }
                    r.timings.prefill_compute_s += now_s() - gpu_pf_t0;
                    prompt_tail = tail_at_pos(n);
                    if (n > m5::kM5TailWindow && prompt_tail.valid &&
                        prompt_tail.counts.size() == route_dim_)
                        gpu_->set_tail_route_counts(prompt_tail.counts.data(),
                                                    prompt_tail.counts.size());
                    else
                        gpu_->set_tail_route_counts(nullptr, 0);
                    set_recent_routes_gpu(n);
                    double cp0 = now_s();
                    gpu_->prepare_decode_cache(false, true);
                    r.timings.cache_prep_s += now_s() - cp0;
                    gpu_->set_host_miss(true);
                    capture_prompt_end_anchor(n, logits, nullptr, mtp_ok,
                                              origin_module, &r.timings, &prompt_tail);
                    base_tokens_ = prompt;
                    base_valid_ = true;
                    base_module_prefix_ = origin_module;
                    last_anchor_pos_ = n;
                    r.prefill_mode = "gpu_batch_cold";
                } else {
                    mutated = true;
                    double ts0 = now_s();
                    mtp_ok = restore_gpu_state(rkind, rslot, resume_pos, origin_module,
                                               kv_snap);
                    r.timings.state_copy_s += now_s() - ts0;
                    mtp_prefix_coherent_ = use_mtp_cfg_ && mtp_ok;
                    last_anchor_pos_ = resume_pos;
                    gpu_->set_host_miss(false);
                    if (n == resume_pos) {
                        if (!pe_resume_logits || pe_resume_logits->empty())
                            throw std::runtime_error("prefix_exact: missing prompt-end logits");
                        logits = *pe_resume_logits;
                        prompt_tail = tail_at_pos(n);
                        if (n > m5::kM5TailWindow && prompt_tail.valid &&
                            prompt_tail.counts.size() == route_dim_)
                            gpu_->set_tail_route_counts(prompt_tail.counts.data(),
                                                        prompt_tail.counts.size());
                        else
                            gpu_->set_tail_route_counts(nullptr, 0);
                        set_recent_routes_gpu(n);
                        double cp0 = now_s();
                        gpu_->prepare_decode_cache(true, true);
                        r.timings.cache_prep_s += now_s() - cp0;
                        gpu_->set_host_miss(true);
                        r.prefill_mode = "prefix_exact";
                    } else {
                        const double gpu_pf_t0 = now_s();
                        std::vector<float> mtp_hrow;
                        int cur = resume_pos;
                        while (cur < n) {
                            if (cancelled_now()) {
                                r.timings.prefill_compute_s += now_s() - gpu_pf_t0;
                                throw GenCancelled{};
                            }
                            const int rem = n - cur;
                            const int cn = (cur % 8 == 0)
                                               ? std::min(8, rem)
                                               : std::min(8 - (cur % 8), rem);
                            std::vector<uint32_t> chunk(prompt.begin() + cur,
                                                        prompt.begin() + cur + cn);
                            const bool last = (cur + cn == n);
                            if (has_mm) {
                                const auto cs = local_mm_spans(cur, cn);
                                gpu_->forward_batch(chunk, last ? &logits : nullptr, false,
                                                    cs);
                            } else {
                                gpu_->forward_batch(chunk, last ? &logits : nullptr, false);
                            }
                            if (mtp_ok && mtp_use && mtp_) {
                                gpu_->get_hidden(mtp_hrow);
                                mtp_observe(chunk.data(), mtp_hrow.data(), cn, cur);
                            }
                            cur += cn;
                            if (anchors_use && !last &&
                                cur - last_anchor_pos_ >= anchor_stride_)
                                capture_periodic_anchor(cur, origin_module, &r.timings);
                        }
                        if (cancelled_now()) {
                            r.timings.prefill_compute_s += now_s() - gpu_pf_t0;
                            throw GenCancelled{};
                        }
                        r.timings.prefill_compute_s += now_s() - gpu_pf_t0;
                        if (mtp_ok && mtp_use && mtp_)
                            mtp_prefix_coherent_ = true;
                        prompt_tail = tail_at_pos(n);
                        if (n > m5::kM5TailWindow && prompt_tail.valid &&
                            prompt_tail.counts.size() == route_dim_)
                            gpu_->set_tail_route_counts(prompt_tail.counts.data(),
                                                        prompt_tail.counts.size());
                        else
                            gpu_->set_tail_route_counts(nullptr, 0);
                        set_recent_routes_gpu(n);
                        double cp0 = now_s();
                        gpu_->prepare_decode_cache(true, true);
                        r.timings.cache_prep_s += now_s() - cp0;
                        gpu_->set_host_miss(true);
                        capture_prompt_end_anchor(n, logits, nullptr,
                                                  mtp_ok && mtp_use && mtp_,
                                                  origin_module, &r.timings, &prompt_tail);
                        r.prefill_mode = target_module ? "prefix_gpu_suffix"
                                                       : "gpu_batch_warm";
                        last_anchor_pos_ = n;
                    }
                    base_tokens_ = prompt;
                    base_valid_ = true;
                    base_module_prefix_ = origin_module;
                }
                // Decode phase tail context: prompt tail at n + route ring
                // from positions n.. (decode tokens written on gpu).
                turn_tail_src_pos_ = n;
                turn_tail_src_ = prompt_tail;
            } else {
                // ---- M5Prefill module path (cold long prompt or large suffix) ----
                const bool module_resume = resume_pos > 0;
                const int suffix_n = n - resume_pos;
                void* anchor_gdp = nullptr;
                void* anchor_conv = nullptr;
                std::vector<uint64_t> resume_routes;
                bool resume_routes_valid = false;
                bool anchor_has_mtp = false;
                m5::mtp::M5MtpDrafter::State anchor_mtp;
                bool live_mtp = false;
                if (module_resume) {
                    if (rkind == kLive) {
                        resume_routes.clear();
                        gpu_->get_route_counts(resume_routes);
                        resume_routes_valid = !resume_routes.empty();
                        live_mtp = true;
                    } else if (rkind == kPromptEnd && rslot >= 0 &&
                               rslot < int(prompt_ends_.size())) {
                        PromptEndAnchor& pe = prompt_ends_[size_t(rslot)];
                        anchor_gdp = pe.buf;
                        anchor_conv = static_cast<uint8_t*>(pe.buf) + gdp_bytes_;
                        resume_routes = pe.routes;
                        resume_routes_valid = !resume_routes.empty();
                        anchor_has_mtp = pe.has_mtp;
                        if (anchor_has_mtp) anchor_mtp = pe.mtp;
                        pe.lru = ++lru_clock_;
                    } else if (rkind == kSlot && rslot >= 0) {
                        anchor_gdp = anchor_bufs_[size_t(rslot)];
                        anchor_conv = static_cast<uint8_t*>(anchor_gdp) + gdp_bytes_;
                        resume_routes = anchors_[size_t(rslot)].routes;
                        resume_routes_valid = !resume_routes.empty();
                        anchor_has_mtp = anchors_[size_t(rslot)].has_mtp;
                        if (anchor_has_mtp) anchor_mtp = anchors_[size_t(rslot)].mtp;
                        anchors_[size_t(rslot)].lru = ++lru_clock_;
                    } else if (rkind == kSnapshot && rslot >= 0 &&
                               rslot < int(snapshots_.size())) {
                        SessionSnapshot& s = snapshots_[size_t(rslot)];
                        anchor_gdp = s.rec.data();
                        anchor_conv =
                            s.rec.empty() ? nullptr : s.rec.data() + gdp_bytes_;
                        resume_routes = s.routes;
                        resume_routes_valid = !resume_routes.empty();
                        anchor_has_mtp = s.has_mtp;
                        if (anchor_has_mtp) anchor_mtp = s.mtp;
                        s.lru = ++lru_clock_;
                    }
                    // Export live state only when the KV prefix comes from the
                    // live VRAM base (kLive or in-VRAM anchor). Snapshot-backed
                    // restores import their compact host KV directly.
                    if (rkind == kLive || kv_snap < 0) {
                        double te0 = now_s();
                        if (rkind == kLive)
                            gpu_->export_full_state(h_gdp_, h_conv_, h_kv_, h_idx_,
                                                    resume_pos);
                        else
                            gpu_->export_full_state(nullptr, nullptr, h_kv_, h_idx_,
                                                    resume_pos);
                        r.timings.state_copy_s += now_s() - te0;
                    }
                    if (rkind == kLive) {
                        anchor_gdp = h_gdp_;
                        anchor_conv = h_conv_;
                        // Capture an anchor at resume_pos so a later
                        // interleaved request cannot wipe this recoverable
                        // prefix.
                        bool smtp = use_mtp_cfg_ && mtp_ && mtp_prefix_coherent_ &&
                                    mtp_->draft_pos() == resume_pos;
                        m5::mtp::M5MtpDrafter::State smtp_state;
                        if (smtp) mtp_->get_state(smtp_state);
                        PrefixFp lfp = make_prefix_fp(resume_pos);
                        ensure_anchor_saved(resume_pos, origin_module, h_gdp_, h_conv_,
                                            resume_routes, smtp, smtp_state, lfp,
                                            turn_tail_src_);
                    }
                }
                mutated = true;
                if (gpu_ && resume_pos > 0) {
                    std::vector<uint32_t> ph;
                    gpu_->get_promote_hits(ph);
                    if (!ph.empty()) promote_hits_persist_ = std::move(ph);
                }
                // B4: the decode engine (dense weights, KV slabs, expert pool,
                // MTP) stays resident across module prefills. M5Prefill borrows
                // the pool buffer as its GPU arena and only the overwritten
                // slot prefix is invalidated/restored afterwards.
                bool mtp_ok = false;
                if (use_mtp_cfg_ && mtp_) {
                    if (!module_resume) {
                        mtp_ok = mtp_use;
                    } else if (live_mtp) {
                        mtp_ok = mtp_prefix_coherent_ && mtp_->draft_pos() == resume_pos;
                    } else if (anchor_has_mtp) {
                        mtp_->set_state(anchor_mtp);
                        mtp_ok = (mtp_->draft_pos() == resume_pos);
                    }
                }
                if (!module_resume) mtp_ok = mtp_use && mtp_ != nullptr;
                // Per-chunk MTP observation during prefill (identical 8-row
                // batch grouping) keeps draft state coherent at intermediate
                // periodic anchors captured during module prefill.
                const bool mtp_observe_inline =
                    mtp_use && mtp_ != nullptr && (module_resume ? mtp_ok : true);
                if (!module_resume && mtp_observe_inline) mtp_->reset();
                if (mtp_observe_inline) mtp_prefix_coherent_ = true;
                else if (!module_resume || !mtp_ok) mtp_prefix_coherent_ = false;
                if (cancelled_now()) throw GenCancelled{};
                if (!gpu_) {
                    const double ti0 = now_s();
                    if (!ensure_decode_engine(err, n))
                        throw std::runtime_error("decode engine init: " + err);
                    r.timings.engine_init_s += now_s() - ti0;
                }
                const int chunk_limit = std::min(max_ctx_, 65550);
                int anchor_cut = chunk_limit;
                if (suffix_n > 0) {
                    const int k_all = (suffix_n + chunk_limit - 1) / chunk_limit;
                    if (k_all > 1) anchor_cut = (suffix_n + k_all - 1) / k_all;
                }
                if (opt_.module_anchor_chunk >= 8)
                    anchor_cut = opt_.module_anchor_chunk;
                std::vector<int> slice_ends;
                if (anchors_use && anchor_cut >= 8 && suffix_n > anchor_cut)
                    slice_ends.push_back(anchor_cut);
                if (suffix_n > 0) slice_ends.push_back(suffix_n);
                int max_chunk_req = 1;
                {
                    int prev = 0;
                    for (int e : slice_ends) {
                        const int len = e - prev;
                        if (len > 0) {
                            const int k = (len + chunk_limit - 1) / chunk_limit;
                            const int mc = (len + k - 1) / k;
                            if (mc > max_chunk_req) max_chunk_req = mc;
                        }
                        prev = e;
                    }
                }
                if (pf_.gpu_acquired()) {
                    std::string rel_err;
                    pf_.release_gpu(rel_err);
                }
                // Grow VMM KV backing (soft-VMM fp16/fp32 modes) before the
                // pool is borrowed so no pool reallocation can occur while the
                // prefill arena references it. k8v4rot uses fixed slabs (no-op).
                gpu_->ensure_state_capacity(n, /*reload_hot=*/false);
                // Ensure prior decode kernels are complete before the pool is
                // overwritten by the borrowed prefill arena.
                cudaDeviceSynchronize();
                size_t prefill_arena_cap = 0;
                {
                    const double tr0 = now_s();
                    std::string aerr;
                    // Wave 5B B3: reserve a tail slice of the expert pool outside
                    // the borrowed prefill arena. invalidate_pool_prefix() only
                    // wipes slots with slot_off < arena_used, so hot-pinned slots
                    // in the reserved tail survive the borrow and are reused by
                    // the post-prefill prepare_decode_cache() scan. M5_PF_KEEP_MB
                    // overrides the target (0 disables); capped at 1/4 of pool.
                    const size_t pool_bytes = gpu_->pool_bytes();
                    size_t keep_bytes = gpu_->pool_reserve_bytes();
                    size_t arena_bytes =
                        pool_bytes > keep_bytes ? pool_bytes - keep_bytes : pool_bytes;
                    bool rok = pf_.acquire_arena(gpu_->pool_data(), arena_bytes,
                                                 max_chunk_req, std::max(1, n), aerr);
                    if (!rok && keep_bytes > 0) {
                        // The reduced arena could not hold the prefill working
                        // set (very long prompts): retry once with the full pool.
                        std::fprintf(stderr,
                                     "[m5-server] pf.acquire_arena keep=%.0f MiB failed "
                                     "(%s); retrying full pool\n",
                                     double(keep_bytes) / (1024.0 * 1024.0), aerr.c_str());
                        std::fflush(stderr);
                        keep_bytes = 0;
                        arena_bytes = pool_bytes;
                        aerr.clear();
                        rok = pf_.acquire_arena(gpu_->pool_data(), arena_bytes,
                                                max_chunk_req, std::max(1, n), aerr);
                    }
                    const double tr_s = now_s() - tr0;
                    r.timings.engine_init_s += tr_s;
                    prefill_arena_cap = arena_bytes;
                    if (opt_.timing) {
                        std::fprintf(stderr,
                                     "[m5-server] pf.acquire_arena %.3f s used=%.1f MiB "
                                     "cap=%.1f MiB chunk=%d keep=%.1f MiB\n",
                                     tr_s, double(pf_.arena_used_bytes()) / (1024.0 * 1024.0),
                                     double(arena_bytes) / (1024.0 * 1024.0), max_chunk_req,
                                     double(keep_bytes) / (1024.0 * 1024.0));
                        std::fflush(stderr);
                    }
                    if (!rok) throw std::runtime_error("prefill acquire_arena: " + aerr);
                }
                if (opt_.timing) pf_.reset_timings();
                if (cancelled_now()) throw GenCancelled{};
                pf_.reset();
                if (module_resume) {
                    double tc0 = now_s();
                    cudaError_t ce = cudaMemcpy(pf_.gdp_state(), anchor_gdp, gdp_bytes_,
                                                cudaMemcpyHostToDevice);
                    if (ce == cudaSuccess)
                        ce = cudaMemcpy(pf_.conv_hist(), anchor_conv, conv_bytes_,
                                        cudaMemcpyHostToDevice);
                    if (ce != cudaSuccess)
                        throw std::runtime_error(std::string("prefill state restore: ") +
                                                 cudaGetErrorString(ce));
                    try {
                        if (kv_snap >= 0 && kv_snap < int(snapshots_.size()) &&
                            snapshots_[size_t(kv_snap)].valid &&
                            !snapshots_[size_t(kv_snap)].kv.empty()) {
                            const SessionSnapshot& s = snapshots_[size_t(kv_snap)];
                            if (kv_mode_ == 2)
                                pf_.import_kv_compact_k8v4(
                                    s.kv.data(), s.idx.empty() ? nullptr : s.idx.data(),
                                    resume_pos, s.kv_layer_stride, s.idx_layer_stride);
                            else
                                pf_.import_kv_compact(
                                    s.kv.data(), s.idx.empty() ? nullptr : s.idx.data(),
                                    resume_pos, s.kv_layer_stride, s.idx_layer_stride);
                        } else {
                            if (kv_mode_ == 2)
                                pf_.import_kv_state_k8v4(h_kv_, h_idx_, resume_pos);
                            else
                                pf_.import_kv_state(h_kv_, h_idx_, resume_pos);
                        }
                    } catch (const std::exception& e) {
                        throw std::runtime_error(std::string("prefill state restore: ") +
                                                 e.what());
                    }
                    pf_.set_position(resume_pos);
                    r.timings.state_copy_s += now_s() - tc0;
                }
                // Wave 6B: carve scratch out of the borrowed arena for GPU-side
                // Q4T->prepacked rematerialization of surviving decode-pool
                // experts, then publish the slot tables that survive above the
                // final arena watermark (placed after module state restore so
                // all arena allocations are done).
                {
                    const bool vram_exp_off = !opt_.pf_vram_exp;
                    const bool adapt_scratch = opt_.pf_adapt_scratch;
                    // Wave 6B: host-expert pre-staging is a net win only when
                    // the prompt's non-expert compute window is long enough to
                    // hide the copy stream. The buffer is sized to the
                    // per-layer prefetch cap (M/105 experts, same rule as
                    // moe_prefetch_layer) × the largest expert slot stride,
                    // capped at M5PF_PREF_MB (default 1024 MiB); this avoids
                    // reserving unused arena at 8K/16K while allowing large
                    // prefetch buffers at 64K/128K/200K.
                    size_t pref_want = opt_.pf_pref_mb > 0
                                           ? (size_t(opt_.pf_pref_mb) << 20)
                                           : size_t(0);
                    if (n < opt_.pf_pref_min_tok) pref_want = 0;
                    if (pref_want > 0) {
                        size_t max_stride = 0;
                        for (const auto& ML : model_.layers) {
                            if (!ML.is_moe) continue;
                            size_t s = size_t(ML.moe.up_exps.expert_stride()) +
                                       size_t(ML.moe.down_exps.expert_stride());
                            s = (s + 255) & ~size_t(255);
                            if (s > max_stride) max_stride = s;
                        }
                        int lim = n / 105;
                        if (lim < 8) lim = 8;
                        if (model_.cfg.experts > 0 && lim > model_.cfg.experts)
                            lim = model_.cfg.experts;
                        if (max_stride > 0) {
                            const size_t need =
                                size_t(lim) * max_stride + (size_t(1) << 20);
                            if (pref_want > need) pref_want = need;
                        }
                    }
                    if (!vram_exp_off && gpu_ && prefill_arena_cap > 0) {
                        const double tsc0 = now_s();
                        const size_t used0 = pf_.arena_used_bytes();
                        const size_t margin = size_t(4) << 20;
                        // At >=128K the surviving-slot remat scratch is small
                        // on average but its worst-layer requirement can eat
                        // the arena slack needed to pre-stage all routed host
                        // experts (prefetch buffer is reused across layers, so
                        // each MiB there saves far more host streaming than
                        // the densest-layer scratch need). Cap it at 96 MiB
                        // there; small prompts keep the full 384 MiB.
                        const size_t scratch_cap =
                            (n >= 100000 ? (size_t(96) << 20) : (size_t(384) << 20));
                        size_t reserve = 0;
                        if (adapt_scratch) {
                            // Size the survivor remat scratch to the densest
                            // layer's survivor count instead of a flat 384 MiB,
                            // freeing pool slots and making room for prefetch.
                            std::vector<std::vector<const uint8_t*>> tu, td;
                            (void)gpu_->collect_pool_experts(uint64_t(used0), tu, td);
                            const size_t need = pf_.recommend_survivor_scratch(tu, td);
                            reserve = need + (size_t(1) << 20);
                            if (reserve < (size_t(8) << 20))
                                reserve = size_t(8) << 20;
                            if (reserve > scratch_cap) reserve = scratch_cap;
                        } else {
                            reserve = scratch_cap;
                        }
                        {
                            const size_t slack =
                                prefill_arena_cap > used0 ? prefill_arena_cap - used0 : 0;
                            if (slack <= margin)
                                reserve = 0;
                            else if (reserve > slack - margin)
                                reserve = slack - margin;
                        }
                        if (reserve >= (size_t(8) << 20))
                            (void)pf_.arena_reserve(reserve);
                        size_t pref_res = 0;
                        if (pref_want > 0) {
                            const size_t used1 = pf_.arena_used_bytes();
                            const size_t slack =
                                prefill_arena_cap > used1 ? prefill_arena_cap - used1 : 0;
                            if (slack > margin)
                                pref_res = std::min(pref_want, slack - margin);
                            if (pref_res >= (size_t(4) << 20))
                                (void)pf_.arena_reserve_prefetch(pref_res);
                        }
                        std::vector<std::vector<const uint8_t*>> vu, vd;
                        const int nsurv = gpu_->collect_pool_experts(
                            uint64_t(pf_.arena_used_bytes()), vu, vd);
                        if (nsurv > 0)
                            pf_.set_expert_vram_tables(std::move(vu), std::move(vd));
                        else
                            pf_.clear_expert_vram_tables();
                        r.timings.engine_init_s += now_s() - tsc0;
                        if (opt_.timing) {
                            std::fprintf(stderr,
                                         "[m5-server] prefill vram experts=%d reserve=%.1f MiB "
                                         "pref=%.1f MiB (arena=%.1f MiB)\n",
                                         nsurv,
                                         double(pf_.arena_used_bytes() - used0) /
                                             (1024.0 * 1024.0),
                                         double(pref_res) / (1024.0 * 1024.0),
                                         double(pf_.arena_used_bytes()) /
                                             (1024.0 * 1024.0));
                            std::fflush(stderr);
                        }
                    } else if (gpu_) {
                        pf_.clear_expert_vram_tables();
                    }
                }
                const bool export_hidden =
                    mtp_use &&
                    (module_resume ? (mtp_ok && mtp_ != nullptr) : true);
                const bool mtp_tail =
                    export_hidden && !has_mm && n > mtp_tail_threshold &&
                    suffix_n > mtp_tail_window + 1;
                const int tail_export_rows = mtp_tail ? (mtp_tail_window + 1) : 0;
                std::vector<float> hidden_tail;
                if (mtp_tail) hidden_tail.assign(size_t(tail_export_rows) * 3072, 0.f);
                const bool keep_hidden_for_later =
                    export_hidden && !mtp_observe_inline && !mtp_tail;
                std::vector<float> hidden;  // only used when MTP was dropped pre-prefill
                double pf_chunk_s = 0.0;
                if (suffix_n > 0) {
                    // Slices were sized above (balanced with the prefill
                    // module chunking) so splitting for a periodic anchor never
                    // adds an extra expert-streaming chunk.
                    int rel = 0;
                    for (int end_rel : slice_ends) {
                        const int cn = end_rel - rel;
                        const int cur = resume_pos + rel;
                        const bool last = (end_rel == suffix_n);
                        std::vector<float>* lp = last ? &logits : nullptr;
                        const std::vector<m5::M5MmSpan> slice_spans =
                            has_mm ? local_mm_spans(cur, cn)
                                   : std::vector<m5::M5MmSpan>{};
                        if (cancelled_now()) throw GenCancelled{};
                        const double pc0 = now_s();
                        std::vector<float> hpart;
                        if (export_hidden) {
                            int slice_tail_rows = -1;  // -1: export all rows
                            if (mtp_tail) {
                                const int tail_start = n - tail_export_rows;
                                const int g0 = std::max(cur, tail_start);
                                const int g1 = std::min(cur + cn, n);
                                slice_tail_rows = g1 > g0 ? (g1 - g0) : 0;
                            }
                            try {
                                pf_.prefill_with_hidden_tail(prompt.data() + cur, cn, lp,
                                                             &hpart, slice_tail_rows,
                                                             slice_spans, is_cancelled);
                            } catch (...) {
                                pf_chunk_s += now_s() - pc0;
                                r.timings.prefill_compute_s += pf_chunk_s;
                                throw;
                            }
                            pf_chunk_s += now_s() - pc0;
                            const int hrows = int(hpart.size() / 3072);
                            if (mtp_tail) {
                                const int tail_start = n - tail_export_rows;
                                const int g0 = std::max(cur, tail_start);
                                const int g1 = std::min(cur + cn, n);
                                const int nrows = std::max(0, g1 - g0);
                                if (nrows > 0 && hrows >= nrows) {
                                    const size_t dst_row = size_t(g0 - tail_start);
                                    std::memcpy(hidden_tail.data() + dst_row * 3072,
                                                hpart.data(),
                                                size_t(nrows) * 3072 * sizeof(float));
                                }
                            } else if (mtp_observe_inline) {
                                if (hrows >= cn) {
                                    const double ob0 = now_s();
                                    if (has_mm) {
                                        for (int i = 0; i < cn; i += 1024) {
                                            const int m = std::min(1024, cn - i);
                                            mtp_observe(prompt.data() + cur + i,
                                                        hpart.data() + size_t(i) * 3072,
                                                        m, cur + i);
                                        }
                                    } else {
                                        // B1: one batched observe call for the whole
                                        // slice (observe_batch loops kBatch internally).
                                        mtp_observe(prompt.data() + cur, hpart.data(), cn,
                                                    cur);
                                    }
                                    r.timings.observe_s += now_s() - ob0;
                                }
                            } else if (keep_hidden_for_later) {
                                hidden.insert(hidden.end(), hpart.begin(), hpart.end());
                            }
                        } else {
                            try {
                                pf_.prefill(prompt.data() + cur, cn, lp, slice_spans,
                                            is_cancelled);
                            } catch (...) {
                                pf_chunk_s += now_s() - pc0;
                                r.timings.prefill_compute_s += pf_chunk_s;
                                throw;
                            }
                            pf_chunk_s += now_s() - pc0;
                        }
                        rel = end_rel;
                        if (!last && anchors_use) {
                            std::vector<uint64_t> cur_routes;
                            pf_.get_route_counts(cur_routes);
                            std::vector<uint64_t> merged_anchor(route_dim_, 0);
                            if (module_resume && resume_routes_valid) {
                                const size_t m =
                                    std::min(merged_anchor.size(), resume_routes.size());
                                for (size_t i = 0; i < m; ++i)
                                    merged_anchor[i] += resume_routes[i];
                            }
                            for (size_t i = 0;
                                 i < std::min(merged_anchor.size(), cur_routes.size());
                                 ++i)
                                merged_anchor[i] += cur_routes[i];
                            capture_anchor_from_pf(cur + cn, origin_module, merged_anchor,
                                                   &r.timings);
                        }
                    }
                } else {
                    if (!pe_resume_logits || pe_resume_logits->empty())
                        throw std::runtime_error("module suffix: missing prompt-end logits");
                    logits = *pe_resume_logits;
                }
                r.timings.prefill_compute_s += pf_chunk_s;
                if (opt_.timing) {
                    const auto& pt = pf_.timings();
                    std::fprintf(stderr,
                                 "[m5-server] pf buckets embed=%.3f dense=%.3f gdn=%.3f "
                                 "attn=%.3f idx=%.3f router=%.3f shexp=%.3f experts=%.3f "
                                 "cpu=%.3f total=%.3f host_gb=%.2f dma_gb=%.2f "
                                 "h_exp=%.0f hvy_h=%.0f cpu_exp=%.0f remat=%.0f pref=%.0f\n",
                                 pt.embed_s, pt.dense_s, pt.gdn_s, pt.attn_s, pt.idx_s,
                                 pt.moe_router_s, pt.moe_shexp_s, pt.moe_expert_s,
                                 pt.moe_cpu_s, pt.total_s,
                                 pt.moe_host_bytes / 1e9, pt.moe_dma_bytes / 1e9,
                                 pt.moe_host_experts, pt.moe_heavy_host, pt.moe_cpu_experts,
                                 pt.moe_remat_experts, pt.moe_pref_experts);
                    std::fflush(stderr);
                }
                if (logits.empty()) throw std::runtime_error("prefill returned no logits");
                prompt_tail = pf_tail_at(n - resume_pos);
                std::vector<uint64_t> suffix_routes;
                pf_.get_route_counts(suffix_routes);
                std::vector<uint64_t> merged(route_dim_, 0);
                if (module_resume && resume_routes_valid) {
                    const size_t m = std::min(merged.size(), resume_routes.size());
                    for (size_t i = 0; i < m; ++i) merged[i] += resume_routes[i];
                }
                for (size_t i = 0; i < std::min(merged.size(), suffix_routes.size()); ++i)
                    merged[i] += suffix_routes[i];
                std::vector<uint64_t> recent_routes;
                int recent_toks = 0;
                pf_.get_recent_route_counts(32, recent_routes, &recent_toks);
                {
                    const double tc0 = now_s();
                    cudaError_t ce = cudaMemcpy(h_gdp_, pf_.gdp_state(), gdp_bytes_,
                                                cudaMemcpyDeviceToHost);
                    if (ce == cudaSuccess)
                        ce = cudaMemcpy(h_conv_, pf_.conv_hist(), conv_bytes_,
                                        cudaMemcpyDeviceToHost);
                    if (ce != cudaSuccess)
                        throw std::runtime_error(std::string("prefill state copy: ") +
                                                 cudaGetErrorString(ce));
                    const double t1 = now_s();
                    // B4: direct device-to-device target KV/indexer handoff
                    // (fp16/fp32 -> K8V4/Q8_0 conversion in k8v4rot mode; no
                    // host KV roundtrip), then release the borrowed arena and
                    // invalidate only the pool slots it overwrote.
                    // B2: import_state_from_prefill_device overwrites every
                    // valid [0,pos) K8V4/Q8_0 row, so skip the full slab zero.
                    gpu_->reset(/*skip_kv_zero=*/true);
                    const double t2 = now_s();
                    gpu_->import_state_from_prefill_device(
                        pf_.gdp_state(), pf_.conv_hist(), pf_.kv_device_layer(0),
                        pf_.kv_device_layer_stride_bytes(),
                        reinterpret_cast<const float*>(pf_.idx_device_layer(0)),
                        pf_.idx_device_layer_stride_bytes(), n);
                    const double t3 = now_s();
                    const size_t arena_used = pf_.arena_used_bytes();
                    pf_.release_arena();
                    const double t4 = now_s();
                    gpu_->invalidate_pool_prefix(arena_used);
                    const double t5 = now_s();
                    r.timings.state_copy_s += t5 - tc0;
                    if (opt_.timing) {
                        std::fprintf(stderr,
                                     "[m5-server] state_copy breakdown gdp=%.1f reset=%.1f "
                                     "import=%.1f release=%.1f invalidate=%.1f ms\n",
                                     (t1 - tc0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3,
                                     (t4 - t3) * 1e3, (t5 - t4) * 1e3);
                        std::fflush(stderr);
                    }
                }
                if (!module_resume) mtp_ok = mtp_use && mtp_ != nullptr;
                gpu_->set_route_counts(merged.empty() ? nullptr : merged.data(), merged.size());
                if (n > m5::kM5TailWindow && prompt_tail.valid &&
                    prompt_tail.counts.size() == route_dim_)
                    gpu_->set_tail_route_counts(prompt_tail.counts.data(),
                                                prompt_tail.counts.size());
                else
                    gpu_->set_tail_route_counts(nullptr, 0);
                if (recent_toks > 0 && recent_routes.size() == route_dim_)
                    gpu_->set_recent_route_counts(recent_routes.data(),
                                                  recent_routes.size());
                else
                    gpu_->set_recent_route_counts(nullptr, 0);
                double cp0 = now_s();
                gpu_->prepare_decode_cache(module_resume, true);
                r.timings.cache_prep_s += now_s() - cp0;
                if (use_mtp_cfg_ && mtp_ && mtp_ok) {
                    if (mtp_tail) {
                        // B2: observe only the tail window (one batched call).
                        // hidden_tail row 0 is the target hidden of position
                        // tail_start-1 (becomes pending_h); rows 1..W are the
                        // target hidden rows of the W observed tokens.
                        const int tail_start = n - mtp_tail_window;
                        const bool have_tail =
                            int(hidden_tail.size() / 3072) >= mtp_tail_window + 1;
                        if (have_tail) {
                            const double ob0 = now_s();
                            mtp_->reset();
                            mtp_->begin_window(tail_start);
                            mtp_->set_pending_h(hidden_tail.data());
                            mtp_->observe_target_batch(
                                prompt.data() + tail_start,
                                hidden_tail.data() + size_t(3072), mtp_tail_window,
                                tail_start);
                            r.timings.observe_s += now_s() - ob0;
                            if (mtp_->draft_pos() == n) {
                                mtp_prefix_coherent_ = true;
                            } else {
                                mtp_ok = false;
                                mtp_prefix_coherent_ = false;
                            }
                        } else {
                            mtp_ok = false;
                            mtp_prefix_coherent_ = false;
                        }
                    } else if (keep_hidden_for_later) {
                        // MTP was dropped for prefill headroom and recreated by
                        // ensure_decode_engine: observe the buffered hidden
                        // rows now (legacy fallback path; one batched call).
                        if (!module_resume) mtp_->reset();
                        const int hrows = int(hidden.size() / 3072);
                        if (hrows >= suffix_n) {
                            const double ob0 = now_s();
                            if (has_mm) {
                                for (int i = 0; i < suffix_n; i += 1024) {
                                    const int m = std::min(1024, suffix_n - i);
                                    mtp_observe(prompt.data() + resume_pos + i,
                                                hidden.data() + size_t(i) * 3072, m,
                                                resume_pos + i);
                                }
                            } else {
                                mtp_observe(prompt.data() + resume_pos, hidden.data(),
                                            suffix_n, resume_pos);
                            }
                            r.timings.observe_s += now_s() - ob0;
                            mtp_prefix_coherent_ = true;
                        } else {
                            mtp_ok = false;
                            mtp_prefix_coherent_ = false;
                        }
                    } else if (mtp_prefix_coherent_ && mtp_->draft_pos() == n) {
                        mtp_prefix_coherent_ = true;
                    } else {
                        mtp_ok = false;
                        mtp_prefix_coherent_ = false;
                    }
                } else if (use_mtp_cfg_ && mtp_ && !mtp_ok) {
                    mtp_prefix_coherent_ = false;
                }
                gpu_->set_host_miss(true);
                capture_prompt_end_anchor(n, logits, &merged,
                                          mtp_ok && mtp_use && mtp_ &&
                                              mtp_prefix_coherent_,
                                          origin_module, &r.timings, &prompt_tail);
                base_tokens_ = prompt;
                base_valid_ = true;
                base_module_prefix_ = origin_module;
                last_anchor_pos_ = n;
                r.prefill_mode = module_resume ? "module_suffix_swap" : "module_cold";
                // Decode phase tail context: prompt tail at n + gpu ring
                // positions n.. written by decode tokens.
                turn_tail_src_pos_ = n;
                turn_tail_src_ = prompt_tail;
            }

            if (has_mm) r.prefill_mode += "+mm";

            stats.computed_prefill.fetch_add(uint64_t(r.suffix_tokens));
            stats.prefilling.store(0);
            if (gpu_) {
                r.domain = gpu_->selected_hot_domain();
                r.domain_cos = gpu_->selected_hot_cos();
                r.hot_slots = gpu_->hot_slots();
                r.cache_cap = gpu_->cache_cap();
                r.cache_hit_rate = gpu_->cache_hit_rate();
                r.tail_tokens = prompt_tail.tokens;
                r.tail_used = prompt_tail.valid && n > m5::kM5TailWindow &&
                              prompt_tail.counts.size() == route_dim_;
                stats.hot_experts.store(r.hot_slots);
                stats.hit_rate.store(r.cache_hit_rate);
                stats.cache_bytes.store(gpu_->expert_cache_bytes());
                std::fprintf(stderr,
                             "[m5-server] prep mode=%s cache_cap=%d hot_slots=%d "
                             "domain=%d domain_name=%s cos=%.4f blend=%d tail=%d "
                             "tail_used=%d state_copy_ms=%.1f\n",
                             r.prefill_mode.c_str(), r.cache_cap, r.hot_slots,
                             r.domain, gpu_->selected_hot_domain_name(), r.domain_cos,
                             int(gpu_->selected_general_blend()), prompt_tail.tokens,
                             int(r.tail_used), r.timings.state_copy_s * 1e3);
                std::fflush(stderr);
            }

            // ---- Decode ----
            m5::M5Sampler sampler(262144);
            sampler.begin(sp, prompt);
            const bool greedy = sampler.greedy();
            stats.running.store(1);
            stats.live_state.store(2);
            const long promote_swaps_start = gpu_ ? gpu_->promote_swaps() : 0;
            const double t_decode_start = now_s();
            stats.live_decode_t0.store(t_decode_start);
            std::vector<uint32_t>& generated = r.generated;
            bool eos_hit = false;
            bool cancelled = cancelled_now();
            auto emit = [&](uint32_t tok) {
                generated.push_back(tok);
                stats.committed_decode.fetch_add(1);
                stats.live_gen_tokens.store(int(generated.size()));
                stats.kv_used_tokens.store(int(prompt.size()) + int(generated.size()));
                if (!on_token(tok)) cancelled = true;
                if (tok == eos_id) eos_hit = true;
            };
            auto argmax_of = [](const std::vector<float>& lg) -> uint32_t {
                return uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
            };
            uint32_t first = 0;
            if (greedy) {
                first = argmax_of(logits);
            } else {
                first = sampler.sample_token(logits.data());
            }
            const bool mtp_enabled =
                mtp_use && mtp_ != nullptr && mtp_prefix_coherent_;
            const int kcap = std::min(draft_tokens_, 7);
            const float p_min = float(draft_p_min_);

            auto anchor_tick = [&](int pos) {
                if (anchors_use && pos > 0 &&
                    pos - last_anchor_pos_ >= anchor_stride_)
                    capture_periodic_anchor(pos, origin_module, &r.timings, true);
            };

            if (use_mtp_cfg_ && mtp_enabled) {
                const bool adaptive = true;
                const int mtp_head_actual = mtp_->info().draft_head;
                // Wave 5B A1-A5: robust per-width verify cost model for
                // k8v4rot.  Measured Stage-1 data showed the marginal verify
                // cost is NOT linear from the plain step: at 32K/64K a
                // 1-draft verify (M=2) costs ~21 ms while a 2-draft verify
                // (M=3) costs ~38-40 ms (CPU-miss tail), so a linear model
                // clamped at 6 ms/row under-estimated M=3 and over-selected
                // k=2 (decode regressed 52-63 tok/s).  Keep independent
                // per-width estimates initialized from the measured k8v4rot
                // priors (plain 16, M=2 21, M=3 31.5 ...), scaled between
                // checkpoints by the slot-byte ratio (IQ3_XXS ~0.917) plus
                // 1 ms/row per unit ctx_pen; update each width symmetrically
                // (median-of-3 of the last 3 samples -> 0.5 EMA), which
                // rejects single CPU-miss outliers without the W4B 0.85
                // upward EMA's limit cycle.
                const double ctx_pen =
                    std::min(1.0, std::max(0.0, (double(prompt.size()) - 32768.0) /
                                                147432.0));
                const double slot_mean_b =
                    gpu_ ? gpu_->mean_layer_slot_bytes() : 0.0;
                const double q_slope =
                    (slot_mean_b > 0.0)
                        ? std::min(1.10, std::max(0.80, slot_mean_b / 2466019.0))
                        : 1.0;
                static const double kPrior[9] = {0.0, 16.0, 21.0, 31.5, 42.0,
                                                 52.5, 63.0, 73.5, 84.0};
                struct GuardWidthEst {
                    double hist[8] = {};
                    int n = 0;
                    int next = 0;
                    double est = 0.0;
                    // Wave 6B A6a: lower-envelope robust estimate (minimum of
                    // the last 8 samples; with >=6 samples the two most recent
                    // are excluded to reject a transient fast outlier), then
                    // symmetric 0.5 EMA toward the prior-initialized est. This
                    // rejects 1-3 CPU-miss verify outliers that previously
                    // flipped IQ3_XXS to strictly slower plain rounds.
                    double add(double ms) {
                        hist[next] = ms;
                        next = (next + 1) & 7;
                        if (n < 8) ++n;
                        const int i0 = (n >= 6) ? 2 : 0;
                        double robust = 1e30;
                        for (int i = i0; i < n; ++i)
                            robust = std::min(robust, hist[(next - 1 - i) & 7]);
                        if (robust > 1e29) robust = ms;
                        est = (est <= 0.0) ? robust : (0.5 * est + 0.5 * robust);
                        return est;
                    }
                };
                GuardWidthEst plain_w;
                GuardWidthEst verify_w[9];
                double est_plain_ms = 16.0;
                double est_v_ms[9] = {};
                {
                    plain_w.est = kPrior[1];
                    est_plain_ms = kPrior[1];
                    est_v_ms[1] = kPrior[1];
                    for (int m = 2; m <= 8; ++m) {
                        const double v = kPrior[1] +
                                         (kPrior[m] - kPrior[1]) * q_slope +
                                         ctx_pen * double(m - 1);
                        verify_w[m].est = v;
                        est_v_ms[m] = v;
                    }
                }
                // Separate verify-width cost estimates for suffix gating only:
                // calibrated from measured verify times without perturbing the
                // MTP K adaptation (est_v_ms) trajectory.
                double suf_v_ms[9];
                for (int m = 0; m < 9; ++m) suf_v_ms[m] = est_v_ms[m];
                double est_d_ms = (mtp_head_actual == m5::mtp::M5_MTP_DRAFT_HEAD_Q4_0)
                                      ? 1.72 : 2.60;
                double est_o_ms = 0.09;
                double p_acc = 7.2, p_tested = 10.0;
                int adapt_iter = 0;
                int last_spec_iter = -1000000;
                // Long-context plain-only MTP guard: port of the CLI
                // M5_MTP_LONG_PLAIN guard using the measured acceptance/cost
                // EMA instead of a static prompt-length prior. Once enough
                // drafts have been measured (p_tested >= 40) on a >=32K prompt,
                // if choose_k() says even K=1 MTP cannot beat plain decode
                // (verify width M cost includes the CPU-miss ctx slope), switch
                // to exact plain decode for the rest of the turn (no periodic
                // MTP probes). M5_MTP_LONG_PLAIN=0 disables this guard for A/B.
                const bool allow_long_plain = opt_.mtp_long_plain;
                bool mtp_plain_only = false;
                // A5: reversible long-context guard state. When the guard
                // latches, exact plain decode runs for `plain_probe_interval`
                // iterations, then one K=1 MTP probe round is attempted. The
                // probe is exact-greedy verified (zero quality risk); if its
                // measured round rate beats measured plain decode, MTP is
                // re-enabled and adapts K again. Otherwise the interval backs
                // off (64..512 iterations) instead of latching for the turn.
                int plain_guard_iter = -1000000;
                int plain_probe_interval = 8;
                int draft_cooldown = 0;
                const bool suffix_debug = opt_.suffix_debug;
                // Acceptance/EMA guard state: compares the measured speculative
                // round rate (tokens/ms across MTP and/or suffix verify rounds)
                // against measured plain decode on >=32K prompts. If MTP cannot
                // beat plain decode (low acceptance or CPU-miss-heavy verify),
                // switch to exact plain decode for the rest of the turn.
                double plain_ms_ema = 0.0;
                double spec_rate_ema = 0.0;  // tokens per ms
                int spec_guard_rounds = 0;
                int draft_fail_streak = 0;
                auto switch_long_plain = [&](const char* why) {
                    if (mtp_plain_only) return;
                    mtp_plain_only = true;
                    plain_guard_iter = adapt_iter;
                    plain_probe_interval = 8;
                    spec_guard_rounds = 0;
                    spec_rate_ema = 0.0;
                    std::fprintf(stderr,
                                 "[m5-server] long-plain guard (%s): prompt=%zu "
                                 "spec_rate=%.4f plain_rate=%.4f tok/ms rounds=%d "
                                 "probe_interval=%d\n",
                                 why, prompt.size(), spec_rate_ema,
                                 plain_ms_ema > 0.0
                                     ? 1.0 / (plain_ms_ema + est_o_ms + 0.03)
                                     : 0.0,
                                 spec_guard_rounds, plain_probe_interval);
                    std::fflush(stderr);
                };
                auto update_plain_ms = [&](double ms) {
                    if (ms > 0.0)
                        plain_ms_ema = plain_ms_ema <= 0.0
                                           ? ms
                                           : (0.8 * plain_ms_ema + 0.2 * ms);
                };
                // Measured plain-step cost estimate (width 1) for choose_k():
                // median-of-3 + symmetric 0.5 EMA.
                int plain_slow_probe_streak = 0;  // A6b: 3 consecutive slow probes
                auto prior_verify_ms = [&](int m) -> double {
                    return kPrior[1] + (kPrior[m] - kPrior[1]) * q_slope +
                           ctx_pen * double(m - 1);
                };
                auto update_plain_est = [&](double ms) {
                    if (ms <= 0.0) return;
                    est_plain_ms = plain_w.add(ms);
                    est_v_ms[1] = est_plain_ms;
                };
                auto update_spec_rate = [&](int tokens, double ms) {
                    if (tokens <= 0 || ms <= 0.0) return;
                    const double r = double(tokens) / ms;
                    spec_rate_ema = spec_guard_rounds == 0
                                        ? r
                                        : (0.8 * spec_rate_ema + 0.2 * r);
                    ++spec_guard_rounds;
                };
                auto maybe_switch_plain = [&]() {
                    // A6b: track consecutive speculative rounds that measure
                    // clearly below the plain-step rate (3 needed to release
                    // the k>=1 healthy-acceptance latch in choose_k).
                    if (spec_guard_rounds > 0 && est_plain_ms > 0.0 &&
                        spec_rate_ema > 0.0) {
                        const double plain_rate =
                            1.0 / (est_v_ms[1] + est_o_ms + 0.03);
                        if (spec_rate_ema < plain_rate * 0.96)
                            ++plain_slow_probe_streak;
                        else
                            plain_slow_probe_streak = 0;
                    }
                    if (mtp_plain_only || !allow_long_plain ||
                        prompt.size() < 49152 || spec_guard_rounds < 16 ||
                        p_tested < 40.0)
                        return;
                    // Only clearly low-acceptance turns are candidates; the
                    // 0.65 threshold keeps K=1 MTP active on 0.70-0.80 turns
                    // where its measured round rate still beats plain decode.
                    if (p_acc / p_tested >= 0.65) return;
                    const double plain_ms = est_plain_ms;
                    const double plain_rate = 1.0 / (plain_ms + est_o_ms + 0.03);
                    // Latch only when measured speculative rate is clearly
                    // slower than measured plain decode (4% hysteresis; raised
                    // from 0.93 so IQ3_S does not over-latch while IQ3_XXS
                    // stays unlatched).
                    if (spec_rate_ema < plain_rate * 0.96)
                        switch_long_plain("rate");
                };
                // Suffix/N-gram proposals default ON (max 6). M5_MTP_SUFFIX=0
                // disables cleanly (legacy final22 parity runs); domain gate
                // defaults to all (tool-call/code/general) with the cost model
                // deciding per round whether suffix width M pays for itself.
                const int mtp_suffix_max =
                    std::max(0, std::min(opt_.mtp_suffix, 7));
                const int suffix_domain_mode = opt_.suffix_domain_mode;
                const int sel_dom = gpu_ ? gpu_->selected_hot_domain() : -1;
                const bool suffix_on =
                    mtp_suffix_max > 0 &&
                    (suffix_domain_mode == 1 ||
                     (suffix_domain_mode == 3 && sel_dom == 2) ||
                     (suffix_domain_mode == 2 && (sel_dom == 2 || sel_dom == 3)));
                m5::M5SuffixDrafter sxd;
                sxd.set_window(max_ctx_);
                if (suffix_on) {
                    sxd.reserve(prompt.size());
                    // Image span positions carry synthetic >= 2^31 prefix-key
                    // token ids; map them to a safe in-vocab id so the suffix
                    // drafter can never propose an out-of-vocab token to the
                    // target verifier (proposals are verified anyway).
                    for (uint32_t t : prompt)
                        sxd.append(t < 262144u ? t : 0u);
                }
                // Per-order suffix acceptance priors (matched order 8/4/2):
                // long matches on repetitive code/tool turns are precise, while
                // 2-gram matches are noisy and gated low. Each EMA updates only
                // from its own order's verified proposals so early noisy
                // low-order hits cannot poison high-order repeats.
                double suf_rate[3] = {0.95, 0.82, 0.60};
                // Learned multiplier on projected suffix verify cost from
                // measured suffix-round wall rate (clamped >=1.0 so it can
                // only make suffix gating more conservative, never optimistic).
                double suf_cost_scale = 1.0;
                int last_k_choice = 0;  // A3: k hysteresis state
                auto plan_rate_k = [&](int k, double p_in) -> double {
                    const double p = std::min(0.98, std::max(0.01, p_in));
                    double tok = 1.0, pk = 1.0;
                    for (int i = 1; i <= k; ++i) { pk *= p; tok += pk; }
                    const double cost = est_v_ms[std::min(k + 1, 8)] +
                                        double(k) * est_d_ms + est_o_ms + 0.03;
                    return tok / cost;
                };
                auto choose_k = [&](int capk) -> int {
                    if (capk <= 0) return 0;
                    const double p = p_acc / p_tested;
                    const double plain_rate = 1.0 / (est_v_ms[1] + est_o_ms + 0.03);
                    int best = 0;
                    double best_rate = plain_rate;
                    for (int k = 1; k <= capk; ++k) {
                        const double rr = plan_rate_k(k, p);
                        if (rr > best_rate) { best_rate = rr; best = k; }
                    }
                    // Wave 6B A6b: healthy-acceptance plain-latch suppression.
                    // For p >= 0.65 a k=1 MTP round is arithmetically faster
                    // than a plain step (1.65 tokens vs 1 at ~+5 ms), so only
                    // let estimator variance pick plain when acceptance is
                    // genuinely low or 3 consecutive measured rounds confirm
                    // speculation is slower. Margin is relaxed 1.02 -> 1.01 in
                    // the same regime.
                    const bool healthy = (p >= 0.65);
                    const double margin =
                        (healthy && est_plain_ms <= 16.5) ? 1.01 : 1.02;
                    if (best == 0 || best_rate <= plain_rate * margin) {
                        if (!(healthy && plain_slow_probe_streak < 3)) return 0;
                        if (last_k_choice >= 1 && last_k_choice <= capk)
                            best = last_k_choice;
                        else
                            best = 1;
                        best_rate = plan_rate_k(best, p);
                    }
                    // A3: stay on the previous k unless another width beats it
                    // by >5% (eliminates the W4B k=2 <-> plain limit cycle).
                    if (last_k_choice > 0 && last_k_choice <= capk &&
                        last_k_choice != best) {
                        const double r_last = plan_rate_k(last_k_choice, p);
                        if (best_rate <= r_last * 1.05) best = last_k_choice;
                    }
                    if (best < 0) best = 0;
                    if (best > capk) best = capk;
                    last_k_choice = best;
                    return best;
                };
                auto mtp_plan_rate = [&](int k) -> double {
                    if (k <= 0)
                        return 1.0 / (est_v_ms[1] + est_o_ms + 0.03);
                    return plan_rate_k(k, p_acc / p_tested);
                };
                auto suffix_plan_rate = [&](int nsp, double ps_in) -> double {
                    if (nsp <= 0) return 0.0;
                    const double ps = std::min(0.98, std::max(0.01, ps_in));
                    double tok = 1.0, pk = 1.0;
                    for (int i = 0; i < nsp; ++i) { pk *= ps; tok += pk; }
                    const double cost =
                        (suf_v_ms[std::min(1 + nsp, 8)] + est_o_ms + 0.03) *
                        suf_cost_scale;
                    return tok / cost;
                };
                // Suffix-only (no MTP drafts) round worth it vs plain decode?
                auto suffix_only_ok = [&](int nsp, double ps_in) -> bool {
                    if (nsp <= 0) return false;
                    const double prate = 1.0 / (est_v_ms[1] + est_o_ms + 0.03);
                    return suffix_plan_rate(nsp, ps_in) > prate * 1.10;
                };
                // Decide suffix-only vs MTP plan: at repetitive tool/code turns
                // an exact n-gram match can beat the MTP plan on expected rate;
                // require a clear >35% projected win so marginal hits never
                // regress low-hit prose/essay/code turns.
                auto prefer_suffix_over_mtp = [&](int nsp, int k_choice,
                                                  double ps_in) -> bool {
                    if (nsp <= 0) return false;
                    if (k_choice <= 0) return true;
                    return suffix_plan_rate(nsp, ps_in) >
                           mtp_plan_rate(k_choice) * 1.35;
                };
                // Measured minimum per-width verify cost (final22 adaptive rule;
                // suffix gating uses its own calibrated suf_v_ms + suf_cost_scale
                // so turning suffix on/off never perturbs the MTP K trajectory).
                // Measured robust per-width verify cost (median-of-3, symmetric
                // 0.5 EMA).  A single CPU-miss tail outlier cannot flip k.
                auto update_verify_est = [&](int m_meas, double ms) {
                    if (m_meas < 2 || m_meas > 8 || ms <= 0.0) return;
                    const double robust = verify_w[m_meas].add(ms);
                    // A6a floor: width m never drops more than 2 ms below the
                    // quant-scaled prior (rejects fast-outlier-driven k flips).
                    est_v_ms[m_meas] =
                        std::max(robust, prior_verify_ms(m_meas) - 2.0);
                    if (suffix_on && ms < suf_v_ms[m_meas]) {
                        const double ratio = ms / suf_v_ms[m_meas];
                        for (int m = 2; m <= 8; ++m) suf_v_ms[m] *= ratio;
                        suf_v_ms[m_meas] = ms;
                    }
                };
                // Append `ne` suffix proposals after `nd_mtp` accepted-prefix-
                // agreeing MTP drafts only when the wider verify batch M pays
                // for itself (accounts for CPU-miss verify slope via
                // est_v_ms[M]). Never extends low-hit long turns.
                auto suffix_extend_ok = [&](int nd_mtp, int ne, double ps_in) -> bool {
                    if (nd_mtp <= 0 || ne <= 0) return false;
                    const double p = std::min(0.98, std::max(0.01, p_acc / p_tested));
                    const double ps = std::min(0.98, std::max(0.01, ps_in));
                    const int M0 = std::min(nd_mtp + 1, 8);
                    const int M1 = std::min(nd_mtp + 1 + ne, 8);
                    const double dcost = suf_v_ms[M1] - suf_v_ms[M0];
                    if (dcost <= 0.0) return false;
                    double T0 = 1.0, pk = 1.0;
                    for (int i = 1; i <= nd_mtp; ++i) { pk *= p; T0 += pk; }
                    double ext = 0.0, psk = 1.0;
                    for (int i = 0; i < ne; ++i) { psk *= ps; ext += psk; }
                    // Require all nd_mtp drafts accepted before suffix tokens
                    // apply (conservative conditional probability p^nd).
                    const double p_all = std::pow(p, nd_mtp);
                    const double T1 = T0 + p_all * ext;
                    const double C0 = est_v_ms[M0] + double(nd_mtp) * est_d_ms +
                                      est_o_ms + 0.03;
                    const double C1 = C0 + dcost * suf_cost_scale;
                    (void)suf_v_ms;
                    return (T1 / C1) > (T0 / C0) * 1.05;
                };
                std::vector<uint32_t> drafts, batch, obs_toks;
                std::vector<float> verify_h, obs_hids, dummy_logits;
                int id_last = int(first);
                int pos0 = n;
                int emitted = 0;
                int obs_start = 0;
                // emit() wrapper that also advances the suffix history.
                auto emit_tok = [&](uint32_t tok) {
                    if (suffix_on) sxd.append(tok);
                    emit(tok);
                };
                auto flush_obs = [&]() {
                    const int cnt = int(obs_toks.size());
                    if (cnt <= 0) return;
                    const auto o0 = Clock::now();
                    mtp_->observe_target_batch(obs_toks.data(), obs_hids.data(), cnt, obs_start);
                    mtp_->accept_drafts(cnt - 1);
                    const double o_s = std::chrono::duration<double>(Clock::now() - o0).count();
                    r.timings.spec_observe_s += o_s;
                    est_o_ms = 0.85 * est_o_ms + 0.15 * (o_s * 1e3 / double(cnt));
                    obs_start += cnt;
                    obs_toks.clear();
                    obs_hids.clear();
                    if (gpu_ && gpu_->position() == obs_start) anchor_tick(obs_start);
                };
                bool stop = false;
                if (greedy) {
                    // ---- Greedy MTP path: exact target argmax verification ----
                    auto greedy_plain_step = [&]() {
                        ++r.timings.spec_rounds;
                        ++r.timings.spec_forwards;
                        ++r.timings.spec_plain_fallbacks;
                        ++r.timings.spec_k_counts[0];
                        const auto p0t = Clock::now();
                        gpu_->forward_token(uint32_t(id_last), dummy_logits, false);
                        const uint32_t next_tok = uint32_t(gpu_->last_argmax());
                        gpu_->get_hidden(verify_h);
                        const double pl_s =
                            std::chrono::duration<double>(Clock::now() - p0t).count();
                        r.timings.plain_s += pl_s;
                        update_plain_est(pl_s * 1e3);
                        update_plain_ms(pl_s * 1e3);
                        if (obs_toks.empty()) obs_start = pos0;
                        obs_toks.push_back(uint32_t(id_last));
                        obs_hids.insert(obs_hids.end(), verify_h.begin(),
                                        verify_h.begin() + 3072);
                        if (obs_toks.size() >= 8) flush_obs();
                        pos0 += 1;
                        id_last = int(next_tok);
                    };
                    while (emitted < max_tokens && !stop && !cancelled) {
                        ++adapt_iter;
                        if (draft_cooldown > 0) --draft_cooldown;
                        emit_tok(uint32_t(id_last));
                        ++emitted;
                        if (id_last == int(eos_id)) {
                            eos_hit = true;
                            r.stopped_eos = true;
                            break;
                        }
                        if (emitted >= max_tokens) break;
                        if (cancelled) break;
                        const int capk = std::min(kcap, max_ctx_ - 1 - pos0);
                        if (capk <= 0) { r.hit_length = true; break; }
                        bool probe_round = false;
                        if (mtp_plain_only) {
                            const int since = adapt_iter - plain_guard_iter;
                            if (since > 0 && (since % plain_probe_interval) == 0 &&
                                capk >= 1) {
                                probe_round = true;
                            } else {
                                greedy_plain_step();
                                continue;
                            }
                        } else {
                            maybe_switch_plain();
                            if (mtp_plain_only) {
                                greedy_plain_step();
                                continue;
                            }
                        }
                        int k_choice = probe_round ? 1 : choose_k(capk);
                        // Wave 5B A4: a draft-discard streak must not suppress
                        // K=1 MTP (only wider speculative widths are deferred).
                        if (draft_cooldown > 0 && !probe_round && k_choice > 1)
                            k_choice = 1;
                        // Suffix-only speculative round as alternative to MTP/plain.
                        bool suffix_only = false;
                        int nd = 0;
                        uint32_t sprop[8];
                        int nsp = 0;
                        int suf_rate_idx = -1;
                        double cur_suf_ps = 0.0;
                        if (!probe_round && suffix_on && emitted < max_tokens) {
                            const int sxcap =
                                std::min({mtp_suffix_max, 7, max_ctx_ - 1 - pos0});
                            nsp = sxcap > 0 ? sxd.propose(sxcap, sprop) : 0;
                            if (nsp > 0) {
                                r.timings.spec_suffix_proposals += uint64_t(nsp);
                                const int ord = sxd.last_order();
                                suf_rate_idx = ord == 8 ? 0 : (ord == 4 ? 1 : 2);
                                cur_suf_ps = suf_rate[suf_rate_idx];
                            }
                            const bool sok =
                                nsp > 0 && suffix_only_ok(nsp, cur_suf_ps);
                            const bool pref =
                                sok && prefer_suffix_over_mtp(nsp, k_choice, cur_suf_ps);
                            if (suffix_debug && nsp > 0)
                                std::fprintf(stderr,
                                             "[suffix-dbg] it=%d k=%d nsp=%d ord=%d "
                                             "ps=%.3f s_rate=%.4f m_rate=%.4f sok=%d pref=%d\n",
                                             adapt_iter, k_choice, nsp, sxd.last_order(),
                                             cur_suf_ps, suffix_plan_rate(nsp, cur_suf_ps),
                                             mtp_plan_rate(k_choice), int(sok), int(pref));
                            if (pref) {
                                suffix_only = true;
                                ++r.timings.spec_suffix_rounds;
                                drafts.assign(sprop, sprop + nsp);
                            }
                        }
                        if (adaptive && k_choice == 0 && !suffix_only) {
                            if ((adapt_iter - last_spec_iter) >= 12)
                                k_choice = 1;
                            else {
                                greedy_plain_step();
                                continue;
                            }
                        }
                        if (!obs_toks.empty()) flush_obs();
                        last_spec_iter = adapt_iter;
                        r.timings.spec_active = true;
                        int nd_mtp = 0;
                        double round_d_s = 0.0, round_v_s = 0.0;
                        if (!suffix_only) {
                            ++r.timings.spec_k_counts[k_choice];
                            const auto d0 = Clock::now();
                            if (p_min > 0.0f) {
                                m5::mtp::M5MtpDraftOptions dop;
                                dop.n_max = k_choice;
                                dop.p_min = p_min;
                                dop.margin_min = 0.0f;
                                nd = mtp_->draft_ex(dop, uint32_t(id_last), pos0, drafts,
                                                    nullptr, nullptr);
                            } else {
                                nd = mtp_->draft(uint32_t(id_last), pos0, k_choice, drafts,
                                                 nullptr);
                            }
                            const double d_s =
                                std::chrono::duration<double>(Clock::now() - d0).count();
                            r.timings.draft_s += d_s;
                            round_d_s = d_s;
                            if (nd > 0)
                                est_d_ms = 0.8 * est_d_ms + 0.2 * (d_s * 1e3 / double(nd));
                            if (nd <= 0) {
                                ++r.timings.spec_conf_discarded;
                                ++draft_fail_streak;
                                if (draft_fail_streak >= 2) {
                                    draft_cooldown = std::min(12, 2 * draft_fail_streak);
                                    draft_fail_streak = 0;
                                }
                                greedy_plain_step();
                                continue;
                            }
                            draft_fail_streak = 0;
                            draft_cooldown = 0;
                            if (int(drafts.size()) != nd)
                                throw std::runtime_error("drafter returned bad draft count");
                            nd_mtp = nd;
                            if (suffix_on && nsp > nd_mtp) {
                                bool agree = true;
                                for (int i = 0; i < nd_mtp; ++i)
                                    if (sprop[i] != drafts[size_t(i)]) {
                                        agree = false;
                                        break;
                                    }
                                if (agree) {
                                    const int ne =
                                        std::min(nsp - nd_mtp, 7 - nd_mtp);
                                    if (ne > 0 &&
                                        suffix_extend_ok(nd_mtp, ne, cur_suf_ps)) {
                                        r.timings.spec_suffix_ext_tokens += uint64_t(ne);
                                        for (int i = 0; i < ne; ++i)
                                            drafts.push_back(sprop[nd_mtp + i]);
                                    }
                                }
                            }
                        } else {
                            ++r.timings.spec_k_counts[std::min(nsp, 7)];
                        }
                        const int nd_total = int(drafts.size());
                        batch.clear();
                        batch.reserve(size_t(nd_total) + 1);
                        batch.push_back(uint32_t(id_last));
                        for (uint32_t d : drafts) batch.push_back(d);
                        const auto v0 = Clock::now();
                        gpu_->forward_batch(batch, nullptr, true);
                        const auto& am = gpu_->batch_argmax();
                        gpu_->get_hidden(verify_h);
                        const double v_s =
                            std::chrono::duration<double>(Clock::now() - v0).count();
                        r.timings.verify_s += v_s;
                        round_v_s = v_s;
                        if (nd_total + 1 <= 8) update_verify_est(nd_total + 1, v_s * 1e3);
                        if (int(am.size()) != nd_total + 1 ||
                            verify_h.size() < size_t(nd_total + 1) * 3072)
                            throw std::runtime_error("bad verify outputs from target");
                        ++r.timings.spec_forwards;
                        ++r.timings.spec_rounds;
                        int tested = 0, acc = 0;
                        for (int ri = 0; ri < nd_total && emitted < max_tokens && !stop; ++ri) {
                            ++tested;
                            if (uint32_t(am[size_t(ri)]) != drafts[size_t(ri)]) break;
                            ++acc;
                            emit_tok(drafts[size_t(ri)]);
                            ++emitted;
                            if (drafts[size_t(ri)] == eos_id) {
                                eos_hit = true;
                                r.stopped_eos = true;
                                stop = true;
                                break;
                            }
                            if (cancelled) break;
                        }
                        r.timings.spec_drafts += uint64_t(tested);
                        r.timings.spec_accepted += uint64_t(acc);
                        if (r.timings.spec_drafts)
                            stats.live_spec_accept_rate.store(
                                double(r.timings.spec_accepted) /
                                double(r.timings.spec_drafts));
                        int round_sf_tested = 0;
                        if (tested > 0) {
                            const int mt_tested = std::min(tested, nd_mtp);
                            const int mt_acc = std::min(acc, nd_mtp);
                            if (mt_tested > 0) {
                                p_acc = 0.98 * p_acc + double(mt_acc);
                                p_tested = 0.98 * p_tested + double(mt_tested);
                            }
                            const int sf_tested = tested - mt_tested;
                            const int sf_acc = std::max(0, acc - mt_acc);
                            round_sf_tested = sf_tested;
                            r.timings.spec_suffix_drafts += uint64_t(sf_tested);
                            r.timings.spec_suffix_accepted += uint64_t(sf_acc);
                            if (sf_tested > 0 && suf_rate_idx >= 0)
                                suf_rate[suf_rate_idx] =
                                    0.5 * suf_rate[suf_rate_idx] +
                                    0.5 * (double(sf_acc) / double(sf_tested));
                        }
                        const uint32_t bonus = uint32_t(am[size_t(acc)]);
                        if (stop || eos_hit || emitted >= max_tokens || cancelled) {
                            // Early break before observe/accept/commit: roll the
                            // drafter back to the committed GPU position so the
                            // next turn's kLive/anchor restore stays coherent.
                            if (mtp_ && mtp_->draft_pos() != pos0) {
                                const int from = mtp_->draft_pos();
                                mtp_->rollback_to(pos0);
                                std::fprintf(stderr,
                                             "[m5-server] mtp early-break rollback "
                                             "draft_pos %d -> %d (eos=%d cancel=%d)\n",
                                             from, pos0, int(eos_hit), int(cancelled));
                                std::fflush(stderr);
                            }
                            break;
                        }
                        const auto o0 = Clock::now();
                        mtp_->observe_target_batch(batch.data(), verify_h.data(), nd_total + 1,
                                                   pos0);
                        mtp_->accept_drafts(acc);
                        const double o_s =
                            std::chrono::duration<double>(Clock::now() - o0).count();
                        r.timings.spec_observe_s += o_s;
                        est_o_ms = 0.85 * est_o_ms + 0.15 * (o_s * 1e3);
                        if (round_sf_tested > 0) {
                            const double pred_ms =
                                est_v_ms[std::min(nd_total + 1, 8)] +
                                double(nd_mtp) * est_d_ms + est_o_ms + 0.03;
                            const double act_ms =
                                (round_d_s + round_v_s + o_s) * 1e3;
                            const double ratio =
                                act_ms / std::max(0.1, pred_ms);
                            if (ratio > 1.05)
                                suf_cost_scale = std::min(
                                    4.0, std::max(suf_cost_scale,
                                                  0.5 * suf_cost_scale +
                                                      0.5 * ratio));
                            else
                                suf_cost_scale = std::max(
                                    1.0, 0.85 * suf_cost_scale + 0.15 * ratio);
                        }
                        update_spec_rate(1 + acc,
                                         (round_d_s + round_v_s + o_s) * 1e3);
                        if (probe_round) {
                            const double plain_ms_p = est_plain_ms;
                            const double plain_rate_p =
                                1.0 / (plain_ms_p + est_o_ms + 0.03);
                            if (spec_rate_ema > plain_rate_p * 1.01) {
                                mtp_plain_only = false;
                                spec_guard_rounds = 0;
                                spec_rate_ema = 0.0;
                                plain_probe_interval = 24;
                                std::fprintf(stderr,
                                             "[m5-server] long-plain probe ok: prompt=%zu "
                                             "spec_rate=%.4f plain_rate=%.4f K=1 -> resume MTP\n",
                                             prompt.size(), spec_rate_ema, plain_rate_p);
                            } else {
                                plain_probe_interval =
                                    std::min(256, plain_probe_interval * 2);
                            }
                            plain_guard_iter = adapt_iter;
                            std::fflush(stderr);
                        }
                        gpu_->commit_speculative(1 + acc);
                        pos0 += 1 + acc;
                        id_last = int(bonus);
                        anchor_tick(pos0);
                    }
                    flush_obs();
                } else {
                    // ---- Exact stochastic MTP path (Leviathan/Chen rejection) ----
                    std::vector<float> cur_logits, all_logits;
                    sampler.add_generated(uint32_t(id_last));
                    while (emitted < max_tokens && !stop && !cancelled) {
                        ++adapt_iter;
                        if (draft_cooldown > 0) --draft_cooldown;
                        emit_tok(uint32_t(id_last));
                        ++emitted;
                        if (id_last == int(eos_id)) {
                            eos_hit = true;
                            r.stopped_eos = true;
                            break;
                        }
                        if (emitted >= max_tokens) break;
                        if (cancelled) break;
                        const int capk = std::min(kcap, max_ctx_ - 1 - pos0);
                        if (capk <= 0) { r.hit_length = true; break; }
                        auto plain_fallback = [&](bool conf_discard) {
                            if (conf_discard) ++r.timings.spec_conf_discarded;
                            ++r.timings.spec_plain_fallbacks;
                            ++r.timings.spec_k_counts[0];
                            ++r.timings.spec_rounds;
                            ++r.timings.spec_forwards;
                            const auto p0t = Clock::now();
                            gpu_->forward_token(uint32_t(id_last), cur_logits, true);
                            const uint32_t next_tok = sampler.sample_token(cur_logits.data());
                            sampler.add_generated(next_tok);
                            gpu_->get_hidden(verify_h);
                            const double pl_s =
                                std::chrono::duration<double>(Clock::now() - p0t).count();
                            r.timings.plain_s += pl_s;
                            update_plain_est(pl_s * 1e3);
                            update_plain_ms(pl_s * 1e3);
                            if (obs_toks.empty()) obs_start = pos0;
                            obs_toks.push_back(uint32_t(id_last));
                            obs_hids.insert(obs_hids.end(), verify_h.begin(),
                                            verify_h.begin() + 3072);
                            if (obs_toks.size() >= 8) flush_obs();
                            pos0 += 1;
                            id_last = int(next_tok);
                        };
                        bool probe_round = false;
                        if (mtp_plain_only) {
                            const int since = adapt_iter - plain_guard_iter;
                            if (since > 0 && (since % plain_probe_interval) == 0 &&
                                capk >= 1) {
                                probe_round = true;
                            } else {
                                plain_fallback(false);
                                continue;
                            }
                        } else {
                            maybe_switch_plain();
                            if (mtp_plain_only) {
                                plain_fallback(false);
                                continue;
                            }
                        }
                        int k_choice = probe_round ? 1 : choose_k(capk);
                        // Wave 5B A4: a draft-discard streak must not suppress
                        // K=1 MTP (only wider speculative widths are deferred).
                        if (draft_cooldown > 0 && !probe_round && k_choice > 1)
                            k_choice = 1;
                        bool suffix_only = false;
                        uint32_t sprop[8];
                        int nsp = 0;
                        int suf_rate_idx = -1;
                        double cur_suf_ps = 0.0;
                        if (!probe_round && suffix_on && emitted < max_tokens) {
                            const int sxcap =
                                std::min({mtp_suffix_max, 7, max_ctx_ - 1 - pos0});
                            nsp = sxcap > 0 ? sxd.propose(sxcap, sprop) : 0;
                            if (nsp > 0) {
                                r.timings.spec_suffix_proposals += uint64_t(nsp);
                                const int ord = sxd.last_order();
                                suf_rate_idx = ord == 8 ? 0 : (ord == 4 ? 1 : 2);
                                cur_suf_ps = suf_rate[suf_rate_idx];
                                if (suffix_debug)
                                    std::fprintf(stderr,
                                                 "[suffix-dbg-st] it=%d k=%d nsp=%d ord=%d "
                                                 "ps=%.3f sok=%d pref=%d\n",
                                                 adapt_iter, k_choice, nsp, ord, cur_suf_ps,
                                                 int(suffix_only_ok(nsp, cur_suf_ps)),
                                                 int(prefer_suffix_over_mtp(nsp, k_choice,
                                                                            cur_suf_ps)));
                            }
                            if (nsp > 0 && suffix_only_ok(nsp, cur_suf_ps) &&
                                prefer_suffix_over_mtp(nsp, k_choice, cur_suf_ps)) {
                                suffix_only = true;
                                ++r.timings.spec_suffix_rounds;
                                drafts.assign(sprop, sprop + nsp);
                            }
                        }
                        if (adaptive && k_choice == 0 && !suffix_only) {
                            if ((adapt_iter - last_spec_iter) >= 12)
                                k_choice = 1;
                            else {
                                plain_fallback(false);
                                continue;
                            }
                        }
                        if (!obs_toks.empty()) flush_obs();
                        last_spec_iter = adapt_iter;
                        r.timings.spec_active = true;
                        int nd_mtp = 0;
                        int nd_total = int(drafts.size());
                        double round_d_s = 0.0, round_v_s = 0.0;
                        if (!suffix_only) {
                            ++r.timings.spec_k_counts[k_choice];
                            const auto d0 = Clock::now();
                            int nd = 0;
                            if (p_min > 0.0f) {
                                m5::mtp::M5MtpDraftOptions dop;
                                dop.n_max = k_choice;
                                dop.p_min = p_min;
                                dop.margin_min = 0.0f;
                                nd = mtp_->draft_ex(dop, uint32_t(id_last), pos0, drafts,
                                                    nullptr, nullptr);
                            } else {
                                nd = mtp_->draft(uint32_t(id_last), pos0, k_choice, drafts,
                                                 nullptr);
                            }
                            const double d_s =
                                std::chrono::duration<double>(Clock::now() - d0).count();
                            r.timings.draft_s += d_s;
                            round_d_s = d_s;
                            if (nd > 0)
                                est_d_ms = 0.8 * est_d_ms + 0.2 * (d_s * 1e3 / double(nd));
                            if (nd <= 0) {
                                ++draft_fail_streak;
                                if (draft_fail_streak >= 2) {
                                    draft_cooldown = std::min(12, 2 * draft_fail_streak);
                                    draft_fail_streak = 0;
                                }
                                plain_fallback(true);
                                continue;
                            }
                            draft_fail_streak = 0;
                            draft_cooldown = 0;
                            if (int(drafts.size()) != nd)
                                throw std::runtime_error("drafter returned bad draft count");
                            nd_mtp = nd;
                            if (suffix_on && nsp > nd_mtp) {
                                bool agree = true;
                                for (int i = 0; i < nd_mtp; ++i)
                                    if (sprop[i] != drafts[size_t(i)]) {
                                        agree = false;
                                        break;
                                    }
                                if (agree) {
                                    const int ne =
                                        std::min(nsp - nd_mtp, 7 - nd_mtp);
                                    if (ne > 0 &&
                                        suffix_extend_ok(nd_mtp, ne, cur_suf_ps)) {
                                        r.timings.spec_suffix_ext_tokens += uint64_t(ne);
                                        for (int i = 0; i < ne; ++i)
                                            drafts.push_back(sprop[nd_mtp + i]);
                                    }
                                }
                            }
                            nd_total = int(drafts.size());
                        } else {
                            ++r.timings.spec_k_counts[std::min(nsp, 7)];
                        }
                        batch.clear();
                        batch.reserve(size_t(nd_total) + 1);
                        batch.push_back(uint32_t(id_last));
                        for (uint32_t d : drafts) batch.push_back(d);
                        const auto v0 = Clock::now();
                        gpu_->forward_batch_rows(batch, true, all_logits);
                        gpu_->get_hidden(verify_h);
                        const double v_s =
                            std::chrono::duration<double>(Clock::now() - v0).count();
                        r.timings.verify_s += v_s;
                        round_v_s = v_s;
                        if (nd_total + 1 <= 8)
                            update_verify_est(nd_total + 1, v_s * 1e3);
                        if (verify_h.size() < size_t(nd_total + 1) * 3072 ||
                            all_logits.size() < size_t(nd_total + 1) * 262144)
                            throw std::runtime_error("bad verify outputs from target");
                        ++r.timings.spec_forwards;
                        ++r.timings.spec_rounds;
                        m5::M5Sampler::ChainResult cr =
                            sampler.verify_chain(all_logits.data(), nd_total, drafts.data());
                        bool round_stop = false;
                        for (uint32_t t : cr.accepted_tokens) {
                            if (emitted >= max_tokens || cancelled) {
                                round_stop = true;
                                break;
                            }
                            emit_tok(t);
                            ++emitted;
                            if (t == eos_id) {
                                eos_hit = true;
                                r.stopped_eos = true;
                                round_stop = true;
                                break;
                            }
                            if (cancelled) {
                                round_stop = true;
                                break;
                            }
                        }
                        const int acc = cr.accepted;
                        const int tested = cr.rejected ? acc + 1 : nd_total;
                        r.timings.spec_drafts += uint64_t(tested);
                        r.timings.spec_accepted += uint64_t(acc);
                        if (r.timings.spec_drafts)
                            stats.live_spec_accept_rate.store(
                                double(r.timings.spec_accepted) /
                                double(r.timings.spec_drafts));
                        int round_sf_tested = 0;
                        if (tested > 0) {
                            const int mt_tested = std::min(tested, nd_mtp);
                            const int mt_acc = std::min(acc, nd_mtp);
                            if (mt_tested > 0) {
                                p_acc = 0.98 * p_acc + double(mt_acc);
                                p_tested = 0.98 * p_tested + double(mt_tested);
                            }
                            const int sf_tested = tested - mt_tested;
                            const int sf_acc = std::max(0, acc - mt_acc);
                            round_sf_tested = sf_tested;
                            r.timings.spec_suffix_drafts += uint64_t(sf_tested);
                            r.timings.spec_suffix_accepted += uint64_t(sf_acc);
                            if (sf_tested > 0 && suf_rate_idx >= 0)
                                suf_rate[suf_rate_idx] =
                                    0.5 * suf_rate[suf_rate_idx] +
                                    0.5 * (double(sf_acc) / double(sf_tested));
                        }
                        if (round_stop || eos_hit || emitted >= max_tokens || cancelled) {
                            if (mtp_ && mtp_->draft_pos() != pos0) {
                                const int from = mtp_->draft_pos();
                                mtp_->rollback_to(pos0);
                                std::fprintf(stderr,
                                             "[m5-server] mtp early-break rollback "
                                             "draft_pos %d -> %d (eos=%d cancel=%d)\n",
                                             from, pos0, int(eos_hit), int(cancelled));
                                std::fflush(stderr);
                            }
                            break;
                        }
                        const auto o0 = Clock::now();
                        mtp_->observe_target_batch(batch.data(), verify_h.data(),
                                                   nd_total + 1, pos0);
                        mtp_->accept_drafts(acc);
                        const double o_s =
                            std::chrono::duration<double>(Clock::now() - o0).count();
                        r.timings.spec_observe_s += o_s;
                        est_o_ms = 0.85 * est_o_ms + 0.15 * (o_s * 1e3);
                        if (round_sf_tested > 0) {
                            const double pred_ms =
                                est_v_ms[std::min(nd_total + 1, 8)] +
                                double(nd_mtp) * est_d_ms + est_o_ms + 0.03;
                            const double act_ms =
                                (round_d_s + round_v_s + o_s) * 1e3;
                            const double ratio =
                                act_ms / std::max(0.1, pred_ms);
                            if (ratio > 1.05)
                                suf_cost_scale = std::min(
                                    4.0, std::max(suf_cost_scale,
                                                  0.5 * suf_cost_scale +
                                                      0.5 * ratio));
                            else
                                suf_cost_scale = std::max(
                                    1.0, 0.85 * suf_cost_scale + 0.15 * ratio);
                        }
                        update_spec_rate(1 + acc,
                                         (round_d_s + round_v_s + o_s) * 1e3);
                        if (probe_round) {
                            const double plain_ms_p = est_plain_ms;
                            const double plain_rate_p =
                                1.0 / (plain_ms_p + est_o_ms + 0.03);
                            if (spec_rate_ema > plain_rate_p * 1.01) {
                                mtp_plain_only = false;
                                spec_guard_rounds = 0;
                                spec_rate_ema = 0.0;
                                plain_probe_interval = 24;
                                std::fprintf(stderr,
                                             "[m5-server] long-plain probe ok: prompt=%zu "
                                             "spec_rate=%.4f plain_rate=%.4f K=1 -> resume MTP\n",
                                             prompt.size(), spec_rate_ema, plain_rate_p);
                            } else {
                                plain_probe_interval =
                                    std::min(256, plain_probe_interval * 2);
                            }
                            plain_guard_iter = adapt_iter;
                            std::fflush(stderr);
                        }
                        gpu_->commit_speculative(1 + acc);
                        pos0 += 1 + acc;
                        id_last = int(cr.token);
                        anchor_tick(pos0);
                    }
                    flush_obs();
                }
                stats.decode_rounds.fetch_add(r.timings.spec_rounds);
            } else if (greedy) {
                std::vector<float> cur = logits;
                uint32_t best = first;
                for (int g = 0; g < max_tokens && !cancelled; ++g) {
                    emit(best);
                    if (best == eos_id) {
                        eos_hit = true;
                        r.stopped_eos = true;
                        break;
                    }
                    if (g + 1 >= max_tokens) break;
                    gpu_->forward_token(best, cur, false);
                    best = uint32_t(gpu_->last_argmax());
                    anchor_tick(gpu_->position());
                }
            } else {
                std::vector<float> cur = logits;
                uint32_t tok = first;
                for (int g = 0; g < max_tokens && !cancelled; ++g) {
                    emit(tok);
                    if (tok == eos_id) {
                        eos_hit = true;
                        r.stopped_eos = true;
                        break;
                    }
                    if (g + 1 >= max_tokens) break;
                    gpu_->forward_token(tok, cur, true);
                    sampler.add_generated(tok);
                    tok = sampler.sample_token(cur.data());
                    anchor_tick(gpu_->position());
                }
            }
            r.timings.decode_s = now_s() - t_decode_start;
            if (!opt_.turn_hist.empty() && gpu_) {
                std::vector<uint64_t> hc;
                gpu_->get_route_counts(hc);
                std::ofstream hf(opt_.turn_hist);
                for (size_t i = 0; i < hc.size(); ++i)
                    if (hc[i])
                        hf << (i / 512) << " " << (i % 512) << " " << hc[i] << "\n";
            }
            r.cancelled = cancelled;
            stats.live_gen_tokens.store(int(generated.size()));
            stats.kv_used_tokens.store(n + int(generated.size()));
            if (r.timings.spec_drafts) {
                const double sr = double(r.timings.spec_accepted) /
                                  double(r.timings.spec_drafts);
                stats.live_spec_accept_rate.store(sr);
                stats.last_spec_accept_rate.store(sr);
            }
            if (gpu_) {
                // Between-turn bounded incremental hot-expert promotion. Runs
                // after the last token so decode_s / TTFT are unaffected.
                // Module-path turns rebuild gpu_ next turn and re-pin from the
                // persisted hit counters in prepare_decode_cache(), so the
                // incremental swap pass is only needed when gpu_ persists.
                if (gpu_path) r.timings.promote_s += gpu_->promote_end_turn();
                // TRUE per-request swap total: in-decode swaps (since decode
                // start) + optional end-turn swaps.
                r.timings.promote_swaps += gpu_->promote_swaps() - promote_swaps_start;
                gpu_->get_promote_hits(promote_hits_persist_);
                r.cache_hit_rate = gpu_->cache_hit_rate();
                stats.hot_experts.store(gpu_->hot_slots());
                stats.hit_rate.store(r.cache_hit_rate);
                stats.cache_bytes.store(gpu_->expert_cache_bytes());
                std::fprintf(stderr, "[m5-server] stats %s\n", gpu_->stats().c_str());
                std::fflush(stderr);
                if (opt_.timing) {
                    const auto& gt = gpu_->timings();
                    const double req_cpu_s =
                        double(std::clock() - req_cpu0) / double(CLOCKS_PER_SEC);
                    std::fprintf(stderr,
                                 "[m5-server] gpu-forward timings mixer=%.3f ffn=%.3f "
                                 "expert_gpu=%.3f expert_cpu=%.3f head=%.3f total=%.3f "
                                 "proc_cpu=%.3f\n",
                                 gt.mixer_s, gt.ffn_s, gt.expert_gpu_s, gt.expert_cpu_s,
                                 gt.head_s, gt.total_s, req_cpu_s);
                    std::fflush(stderr);
                }
            }
            if (!eos_hit && int(generated.size()) >= max_tokens) r.hit_length = true;
            (void)t_req;
            finalize_base_tokens(prompt, generated);
            ok = true;
        } catch (const GenCancelled&) {
            r.cancelled = true;
            r.error.clear();
            if (mutated) {
                std::string ignored;
                size_t used = 0;
                if (pf_.gpu_acquired()) {
                    used = pf_.arena_used_bytes();
                    pf_.release_gpu(ignored);
                }
                if (gpu_) {
                    if (used > 0) gpu_->invalidate_pool_prefix(used);
                    gpu_->reset();
                }
                base_tokens_.clear();
                base_valid_ = false;
                live_tail_ = TailHist{};
                mtp_prefix_coherent_ = false;
                if (mtp_) mtp_->reset();
            }
            ok = true;
        } catch (const m5::M5PrefillCancelled&) {
            r.cancelled = true;
            r.error.clear();
            std::string ignored;
            size_t used = 0;
            if (pf_.gpu_acquired()) {
                used = pf_.arena_used_bytes();
                pf_.release_gpu(ignored);
            }
            if (gpu_) {
                if (used > 0) gpu_->invalidate_pool_prefix(used);
                gpu_->reset();
            }
            base_tokens_.clear();
            base_valid_ = false;
            live_tail_ = TailHist{};
            mtp_prefix_coherent_ = false;
            if (mtp_) mtp_->reset();
            ok = true;
        } catch (const std::exception& e) {
            r.error = e.what();
            std::string ignored;
            if (pf_.gpu_acquired()) pf_.release_gpu(ignored);
            gpu_.reset();
            mtp_.reset();
            base_tokens_.clear();
            base_valid_ = false;
            live_tail_ = TailHist{};
            mtp_prefix_coherent_ = false;
            last_anchor_pos_ = 0;
        }
        stats.prefilling.store(0);
        stats.running.store(0);
        stats.live_state.store(0);
        stats.requests_admitted.fetch_sub(1);
        publish_cache_stats();
        return ok;
    }

private:
    struct Anchor {
        bool valid = false;
        int prefix_len = 0;
        bool origin_module = false;
        uint64_t lru = 0;
        bool has_mtp = false;
        m5::mtp::M5MtpDrafter::State mtp;
        std::vector<uint64_t> routes;
        PrefixFp fp;
        TailHist tail;
    };

    struct VisionCacheEntry {
        std::shared_ptr<const m5::M5ImageEmbedding> img;
        uint64_t bytes = 0;
        uint64_t stamp = 0;
        double encode_ms = 0.0;
    };

    std::string vision_cache_key(const std::vector<uint8_t>& raw) const {
        q4::server::Sha256 h;
        static const char kTag[] = "m5-vision-embed-v1";
        h.update(kTag, sizeof(kTag));
        const uint64_t plen = mmproj_path_.size();
        h.update(&plen, sizeof(plen));
        h.update(mmproj_path_.data(), mmproj_path_.size());
        const auto& vm = vision_->meta();
        const uint64_t fbytes = vm.file_bytes;
        const int32_t meta[4] = {int32_t(vm.n_tensors), int32_t(vm.n_kvs),
                                 int32_t(vm.matrix_format), 0};
        h.update(&fbytes, sizeof(fbytes));
        h.update(meta, sizeof(meta));
        const uint64_t rlen = raw.size();
        h.update(&rlen, sizeof(rlen));
        h.update(raw.data(), raw.size());
        return q4::server::Sha256::hex(h.finish());
    }

    void vision_cache_put(const std::string& key,
                          std::shared_ptr<const m5::M5ImageEmbedding> img,
                          uint64_t bytes, double encode_ms) {
        auto it = vision_cache_.find(key);
        if (it != vision_cache_.end()) {
            vision_cache_bytes_ -= it->second.bytes;
            it->second.img = std::move(img);
            it->second.bytes = bytes;
            it->second.stamp = ++vision_cache_stamp_;
            it->second.encode_ms = encode_ms;
            vision_cache_bytes_ += bytes;
        } else {
            VisionCacheEntry e;
            e.img = std::move(img);
            e.bytes = bytes;
            e.stamp = ++vision_cache_stamp_;
            e.encode_ms = encode_ms;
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
            vc_evictions_.fetch_add(1);
        }
        vc_bytes_.store(vision_cache_bytes_);
        vc_entries_.store(vision_cache_.size());
    }

    bool prefix_anchors_enabled() const { return max_anchors_ > 0 && anchor_stride_ > 0; }

    void invalidate_live_state() {
        base_tokens_.clear();
        base_valid_ = false;
        live_tail_ = TailHist{};
        last_anchor_pos_ = 0;
        mtp_prefix_coherent_ = false;
    }

    // ---- recent-tail / fingerprint / session-snapshot helpers ----
    PrefixFp make_prefix_fp(int pos) const {
        PrefixFp fp;
        if (pos <= 0 || !active_prompt_ || active_prompt_n_ < 0) return fp;
        const int pn = active_prompt_n_;
        const int gen_avail = active_generated_ ? int(active_generated_->size()) : 0;
        if (pos > pn + gen_avail) return fp;
        fp.len = pos;
        fp.tokens.resize(size_t(pos));
        const int c0 = std::min(pos, pn);
        if (c0 > 0)
            std::memcpy(fp.tokens.data(), active_prompt_, size_t(c0) * sizeof(uint32_t));
        if (pos > pn) {
            const int c1 = pos - pn;
            std::memcpy(fp.tokens.data() + pn, active_generated_->data(),
                        size_t(c1) * sizeof(uint32_t));
        }
        prefix_hash_tokens(fp.tokens.data(), pos, fp.h1, fp.h2);
        return fp;
    }

    TailHist blend_tail(const TailHist* src, const std::vector<uint64_t>& suf,
                        int suf_tokens) const {
        TailHist out;
        const size_t dim = route_dim_;
        if (dim == 0) return out;
        if (suf_tokens <= 0) {
            if (src && src->valid && src->counts.size() == dim) {
                out = *src;
                out.counts.resize(dim);
                if (out.tokens > m5::kM5TailWindow) out.tokens = m5::kM5TailWindow;
            }
            return out;
        }
        out.counts.assign(dim, 0);
        out.valid = true;
        const size_t m = std::min(dim, suf.size());
        for (size_t i = 0; i < m; ++i) out.counts[i] = suf[i];
        if (suf_tokens >= m5::kM5TailWindow) {
            out.tokens = m5::kM5TailWindow;
            return out;
        }
        int pref_cover = 0;
        if (src && src->valid && src->counts.size() == dim && src->tokens > 0) {
            pref_cover = std::min(m5::kM5TailWindow - suf_tokens, src->tokens);
            if (pref_cover > 0) {
                if (pref_cover >= src->tokens) {
                    for (size_t i = 0; i < dim; ++i) out.counts[i] += src->counts[i];
                } else {
                    const double scale = double(pref_cover) / double(src->tokens);
                    for (size_t i = 0; i < dim; ++i)
                        out.counts[i] += uint64_t(std::llround(double(src->counts[i]) * scale));
                }
            }
            out.tokens = std::min(m5::kM5TailWindow, pref_cover + suf_tokens);
        } else {
            out.tokens = std::min(m5::kM5TailWindow, suf_tokens);
        }
        return out;
    }

    TailHist tail_for_candidate(int kind, int slot) const {
        if (kind == 1) return live_tail_;  // kLive
        if (kind == 2 && slot >= 0 && slot < int(prompt_ends_.size()))
            return prompt_ends_[size_t(slot)].tail;
        if (kind == 3 && slot >= 0 && slot < int(anchors_.size()))
            return anchors_[size_t(slot)].tail;
        if (kind == 4 && slot >= 0 && slot < int(snapshots_.size()))
            return snapshots_[size_t(slot)].tail;
        return TailHist{};
    }

    TailHist tail_at_pos(int pos) const {
        if (!gpu_ || route_dim_ == 0) return TailHist{};
        if (pos <= turn_tail_src_pos_) {
            if (pos == turn_tail_src_pos_ && turn_tail_src_.valid) return turn_tail_src_;
            return TailHist{};
        }
        const int from = turn_tail_src_pos_;
        const int span = pos - from;
        std::vector<uint64_t> ring;
        int rtoks = 0;
        gpu_->get_tail_route_counts_range(from, pos, ring, &rtoks);
        (void)rtoks;
        return blend_tail(&turn_tail_src_, ring, span);
    }

    TailHist pf_tail_at(int span) const {
        std::vector<uint64_t> pc;
        int ptoks = 0;
        pf_.get_tail_route_counts(pc, &ptoks);
        (void)ptoks;
        return blend_tail(&turn_tail_src_, pc, span);
    }

    // Last-32-token histogram from the GPU route ring (GPU-prefill paths).
    void set_recent_routes_gpu(int n) {
        if (!gpu_) return;
        std::vector<uint64_t> recent;
        int rtoks = 0;
        gpu_->get_tail_route_counts_range(std::max(0, n - 32), n, recent, &rtoks);
        if (rtoks > 0 && recent.size() == route_dim_)
            gpu_->set_recent_route_counts(recent.data(), recent.size());
        else
            gpu_->set_recent_route_counts(nullptr, 0);
    }

    void evict_snapshot(int slot) {
        if (slot < 0 || slot >= int(snapshots_.size())) return;
        SessionSnapshot& s = snapshots_[size_t(slot)];
        if (s.bytes <= snap_used_bytes_) snap_used_bytes_ -= s.bytes;
        else snap_used_bytes_ = 0;
        s = SessionSnapshot{};
    }

    void capture_live_snapshot(int protect_slot) {
        if (max_snapshots_ <= 0 || snap_max_bytes_ == 0) return;
        if (!base_valid_ || !gpu_ || base_tokens_.empty() || n_attn_ <= 0) return;
        const int len = gpu_->position();
        if (len <= 0 || len != int(base_tokens_.size()) || len > max_ctx_) return;
        if (kv_row_bytes_ == 0 || idx_row_bytes_ == 0) return;
        const size_t rec_sz = gdp_bytes_ + conv_bytes_;
        const size_t kv_sz = size_t(n_attn_) * size_t(len) * kv_row_bytes_;
        const size_t idx_sz = size_t(n_attn_) * size_t(len) * idx_row_bytes_;
        const size_t need = rec_sz + kv_sz + idx_sz + size_t(len) * sizeof(uint32_t);
        if (need > snap_max_bytes_) return;
        PrefixFp fp = build_prefix_fp_tokens(base_tokens_.data(), len);
        auto fp_covers = [](const PrefixFp& small, const PrefixFp& big) -> bool {
            if (!small.ok() || !big.ok() || small.len > big.len) return false;
            if (int(small.tokens.size()) != small.len ||
                int(big.tokens.size()) != big.len)
                return false;
            return std::equal(small.tokens.begin(), small.tokens.end(),
                              big.tokens.begin());
        };
        // Size/session-aware victim selection:
        //  - < 8K snapshots (tiny) are evicted before 8K-32K (medium) and
        //    >= 32K long-context snapshots unless large snapshots alone exceed
        //    the byte cap, in which case LRU among all eligible victims is
        //    used.
        auto find_victim = [&](bool byte_pressure, int exclude_slot) -> int {
            auto eligible = [&](int i) {
                return i >= 0 && i < max_snapshots_ && i != protect_slot &&
                       i != exclude_slot && snapshots_[size_t(i)].valid;
            };
            auto lru_in = [&](int lo, int hi) -> int {
                int best_i = -1;
                uint64_t best_lru = ~uint64_t(0);
                for (int i = 0; i < max_snapshots_; ++i) {
                    if (!eligible(i)) continue;
                    const int sl = snapshots_[size_t(i)].len;
                    if (sl < lo || sl >= hi) continue;
                    if (snapshots_[size_t(i)].lru < best_lru) {
                        best_lru = snapshots_[size_t(i)].lru;
                        best_i = i;
                    }
                }
                return best_i;
            };
            auto lru_any = [&]() -> int {
                int best_i = -1;
                uint64_t best_lru = ~uint64_t(0);
                for (int i = 0; i < max_snapshots_; ++i) {
                    if (!eligible(i)) continue;
                    if (snapshots_[size_t(i)].lru < best_lru) {
                        best_lru = snapshots_[size_t(i)].lru;
                        best_i = i;
                    }
                }
                return best_i;
            };
            if (byte_pressure) {
                size_t large_keep = 0;
                if (protect_slot >= 0 && protect_slot < max_snapshots_ &&
                    snapshots_[size_t(protect_slot)].valid)
                    large_keep += snapshots_[size_t(protect_slot)].bytes;
                for (int i = 0; i < max_snapshots_; ++i) {
                    if (!eligible(i)) continue;
                    if (snapshots_[size_t(i)].len >= 32768)
                        large_keep += snapshots_[size_t(i)].bytes;
                }
                if (large_keep + need > snap_max_bytes_) return lru_any();
                int v = lru_in(0, 8192);
                if (v < 0) v = lru_in(8192, 32768);
                return v;
            }
            int v = lru_in(0, 8192);
            if (v < 0) v = lru_in(8192, 32768);
            if (v < 0) v = lru_any();
            return v;
        };
        for (int i = 0; i < max_snapshots_; ++i) {
            SessionSnapshot& s = snapshots_[size_t(i)];
            if (s.valid && s.len == len && s.origin_module == base_module_prefix_ &&
                fp_equal(s.fp, fp)) {
                s.lru = ++lru_clock_;
                s.routes.clear();
                gpu_->get_route_counts(s.routes);
                s.tail = live_tail_;
                if (!(s.tail.valid && s.tail.counts.size() == route_dim_))
                    s.tail = TailHist{};
                s.has_mtp = use_mtp_cfg_ && mtp_ && mtp_prefix_coherent_ &&
                            mtp_->draft_pos() == len;
                if (s.has_mtp) mtp_->get_state(s.mtp);
                else s.mtp = m5::mtp::M5MtpDrafter::State{};
                publish_cache_stats();
                return;
            }
        }
        int slot = -1;
        // Same-session prefix-covered replacement: if an earlier snapshot of
        // this session is a token-prefix of the new snapshot, reuse its slot
        // and drop other redundant snapshots of the same lineage instead of
        // consuming a second slot.
        {
            int best_rep = -1;
            int best_len = -1;
            uint64_t best_lru = 0;
            for (int i = 0; i < max_snapshots_; ++i) {
                if (i == protect_slot) continue;
                const SessionSnapshot& s = snapshots_[size_t(i)];
                if (!s.valid || s.origin_module != base_module_prefix_) continue;
                if (!fp_covers(s.fp, fp)) continue;
                if (s.len > best_len || (s.len == best_len && s.lru > best_lru)) {
                    best_len = s.len;
                    best_lru = s.lru;
                    best_rep = i;
                }
            }
            if (best_rep >= 0) {
                for (int i = 0; i < max_snapshots_; ++i) {
                    if (i == best_rep || i == protect_slot) continue;
                    const SessionSnapshot& s = snapshots_[size_t(i)];
                    if (s.valid && s.origin_module == base_module_prefix_ &&
                        fp_covers(s.fp, fp))
                        evict_snapshot(i);
                }
                slot = best_rep;
                evict_snapshot(slot);
            }
        }
        if (slot < 0) {
            for (int i = 0; i < max_snapshots_; ++i) {
                if (!snapshots_[size_t(i)].valid) {
                    slot = i;
                    break;
                }
            }
            if (slot < 0) {
                slot = find_victim(false, -1);
                if (slot < 0) return;
                evict_snapshot(slot);
            }
        }
        while (snap_used_bytes_ + need > snap_max_bytes_) {
            const int victim = find_victim(true, slot);
            if (victim < 0) {
                publish_cache_stats();
                return;
            }
            evict_snapshot(victim);
        }
        SessionSnapshot& s = snapshots_[size_t(slot)];
        if (s.valid) evict_snapshot(slot);
        try {
            s.rec.resize(rec_sz);
            gpu_->export_recurrent_state(s.rec.data(), s.rec.data() + gdp_bytes_);
            s.kv.resize(kv_sz);
            s.idx.resize(idx_sz);
            s.kv_layer_stride = size_t(len) * kv_row_bytes_;
            s.idx_layer_stride = size_t(len) * idx_row_bytes_;
            gpu_->export_kv_compact(s.kv.data(), s.idx.data(), len, s.kv_layer_stride,
                                    s.idx_layer_stride);
            gpu_->get_route_counts(s.routes);
            s.has_mtp = use_mtp_cfg_ && mtp_ && mtp_prefix_coherent_ &&
                        mtp_->draft_pos() == len;
            if (s.has_mtp) mtp_->get_state(s.mtp);
            else s.mtp = m5::mtp::M5MtpDrafter::State{};
            s.tail = live_tail_;
            if (!(s.tail.valid && s.tail.counts.size() == route_dim_))
                s.tail = TailHist{};
            s.len = len;
            s.origin_module = base_module_prefix_;
            s.fp = std::move(fp);
            s.bytes = need;
            s.lru = ++lru_clock_;
            s.valid = true;
            snap_used_bytes_ += need;
            std::fprintf(stderr,
                         "[m5-server] snapshot saved slot=%d len=%d kv_mib=%.1f "
                         "used_mib=%.1f\n",
                         slot, len, double(kv_sz + idx_sz) / (1024.0 * 1024.0),
                         double(snap_used_bytes_) / (1024.0 * 1024.0));
            std::fflush(stderr);
        } catch (const std::exception& e) {
            std::fprintf(stderr, "[m5-server] snapshot capture failed: %s\n", e.what());
            std::fflush(stderr);
            s = SessionSnapshot{};
        }
        publish_cache_stats();
    }

    void* ensure_anchor_buf(int slot) {
        if (slot < 0 || slot >= int(anchor_bufs_.size())) return nullptr;
        if (!anchor_bufs_[size_t(slot)]) {
            void* p = nullptr;
            if (cudaMallocHost(&p, gdp_bytes_ + conv_bytes_) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            anchor_bufs_[size_t(slot)] = p;
        }
        return anchor_bufs_[size_t(slot)];
    }

    void* ensure_prompt_end_buf(int slot) {
        if (slot < 0 || slot >= int(prompt_ends_.size())) return nullptr;
        if (!prompt_ends_[size_t(slot)].buf) {
            void* p = nullptr;
            if (cudaMallocHost(&p, gdp_bytes_ + conv_bytes_) != cudaSuccess) {
                cudaGetLastError();
                return nullptr;
            }
            prompt_ends_[size_t(slot)].buf = p;
        }
        return prompt_ends_[size_t(slot)].buf;
    }

    int alloc_anchor_slot() {
        if (max_anchors_ <= 0) return -1;
        for (int i = 0; i < max_anchors_; ++i) {
            if (!anchors_[size_t(i)].valid) return i;
        }
        uint64_t best = ~uint64_t(0);
        int slot = 0;
        for (int i = 0; i < max_anchors_; ++i) {
            if (anchors_[size_t(i)].lru < best) {
                best = anchors_[size_t(i)].lru;
                slot = i;
            }
        }
        return slot;
    }

    int alloc_prompt_end_slot(int prefer_len, bool prefer_module, const PrefixFp& fp) {
        const int n = int(prompt_ends_.size());
        if (n <= 0) return -1;
        for (int i = 0; i < n; ++i) {
            const auto& pe = prompt_ends_[size_t(i)];
            if (pe.valid && pe.len == prefer_len && pe.module == prefer_module &&
                (pe.fp.ok() ? fp_equal(pe.fp, fp) : true))
                return i;
        }
        for (int i = 0; i < n; ++i) {
            if (!prompt_ends_[size_t(i)].valid) return i;
        }
        uint64_t best = ~uint64_t(0);
        int slot = 0;
        for (int i = 0; i < n; ++i) {
            if (prompt_ends_[size_t(i)].lru < best) {
                best = prompt_ends_[size_t(i)].lru;
                slot = i;
            }
        }
        return slot;
    }

    // Save a recurrent anchor (GDP+conv+routes+MTP+tail+fingerprint) at `pos`
    // into anchors_[] if no valid anchor with the exact same fingerprint exists.
    void ensure_anchor_saved(int pos, bool origin_module, const void* gdp,
                             const void* conv, const std::vector<uint64_t>& routes,
                             bool has_mtp, const m5::mtp::M5MtpDrafter::State& mtp,
                             const PrefixFp& fp, const TailHist& tail) {
        if (pos <= 0 || !gdp || !conv || max_anchors_ <= 0) return;
        for (int i = 0; i < max_anchors_; ++i) {
            const Anchor& a = anchors_[size_t(i)];
            if (a.valid && a.prefix_len == pos && a.origin_module == origin_module &&
                fp_equal(a.fp, fp)) {
                return;
            }
        }
        const int slot = alloc_anchor_slot();
        if (slot < 0) return;
        void* buf = ensure_anchor_buf(slot);
        if (!buf) return;
        std::memcpy(buf, gdp, gdp_bytes_);
        std::memcpy(static_cast<uint8_t*>(buf) + gdp_bytes_, conv, conv_bytes_);
        Anchor& a = anchors_[size_t(slot)];
        a.valid = true;
        a.prefix_len = pos;
        a.origin_module = origin_module;
        a.lru = ++lru_clock_;
        a.routes = routes;
        a.has_mtp = has_mtp;
        if (has_mtp) a.mtp = mtp;
        else a.mtp = m5::mtp::M5MtpDrafter::State{};
        a.fp = fp;
        a.tail = tail;
        publish_cache_stats();
    }

    // Multi-slot prompt-end table policy: before overwriting a valid slot's
    // recurrent buffer, promote its state into the periodic anchor table.
    void promote_prompt_end_to_anchor(int pe_slot) {
        if (pe_slot < 0 || pe_slot >= int(prompt_ends_.size())) return;
        const PromptEndAnchor& pe = prompt_ends_[size_t(pe_slot)];
        if (!pe.valid || !pe.buf || pe.len <= 0) return;
        ensure_anchor_saved(pe.len, pe.module, pe.buf,
                            static_cast<const uint8_t*>(pe.buf) + gdp_bytes_, pe.routes,
                            pe.has_mtp, pe.mtp, pe.fp, pe.tail);
    }

    void capture_periodic_anchor(int pos, bool origin_module, GenTimings* tm,
                                 bool decode_phase = false) {
        if (!prefix_anchors_enabled() || pos <= 0 || !gpu_) return;
        if (pos - last_anchor_pos_ < anchor_stride_) return;
        const int slot = alloc_anchor_slot();
        if (slot < 0) return;
        void* buf = ensure_anchor_buf(slot);
        if (!buf) return;
        const double t0 = now_s();
        gpu_->export_recurrent_state(buf, static_cast<uint8_t*>(buf) + gdp_bytes_);
        Anchor& a = anchors_[size_t(slot)];
        a.valid = true;
        a.prefix_len = pos;
        a.origin_module = origin_module;
        a.lru = ++lru_clock_;
        gpu_->get_route_counts(a.routes);
        const bool mok = use_mtp_cfg_ && mtp_ && mtp_prefix_coherent_ &&
                         mtp_->draft_pos() == pos;
        a.has_mtp = mok;
        if (mok) mtp_->get_state(a.mtp);
        else a.mtp = m5::mtp::M5MtpDrafter::State{};
        a.fp = make_prefix_fp(pos);
        a.tail = tail_at_pos(pos);
        last_anchor_pos_ = pos;
        if (tm) {
            if (decode_phase) tm->decode_anchor_copy_s += now_s() - t0;
            else tm->state_copy_s += now_s() - t0;
        }
        publish_cache_stats();
    }

    // Periodic anchor captured during M5Prefill module prefill: exports the
    // recurrent state straight from the prefill module at a chunk boundary so
    // interleaved requests always have a recoverable, fingerprint-validated
    // prefix in anchors_[] even before decode begins.
    void capture_anchor_from_pf(int pos, bool origin_module,
                                const std::vector<uint64_t>& routes, GenTimings* tm) {
        if (!prefix_anchors_enabled() || pos <= 0 || !pf_.gpu_acquired()) return;
        const int slot = alloc_anchor_slot();
        if (slot < 0) return;
        void* buf = ensure_anchor_buf(slot);
        if (!buf) return;
        const double t0 = now_s();
        cudaError_t ce = cudaMemcpy(buf, pf_.gdp_state(), gdp_bytes_,
                                    cudaMemcpyDeviceToHost);
        if (ce == cudaSuccess)
            ce = cudaMemcpy(static_cast<uint8_t*>(buf) + gdp_bytes_, pf_.conv_hist(),
                            conv_bytes_, cudaMemcpyDeviceToHost);
        if (ce != cudaSuccess)
            throw std::runtime_error(std::string("anchor capture from prefill: ") +
                                     cudaGetErrorString(ce));
        Anchor& a = anchors_[size_t(slot)];
        a.valid = true;
        a.prefix_len = pos;
        a.origin_module = origin_module;
        a.lru = ++lru_clock_;
        a.routes = routes;
        const bool mok = use_mtp_cfg_ && mtp_ && mtp_prefix_coherent_ &&
                         mtp_->draft_pos() == pos;
        a.has_mtp = mok;
        if (mok) mtp_->get_state(a.mtp);
        else a.mtp = m5::mtp::M5MtpDrafter::State{};
        a.fp = make_prefix_fp(pos);
        a.tail = pf_tail_at(pos - turn_tail_src_pos_);
        last_anchor_pos_ = pos;
        if (tm) tm->state_copy_s += now_s() - t0;
        publish_cache_stats();
    }

    void capture_prompt_end_anchor(int pos, const std::vector<float>& logits,
                                   const std::vector<uint64_t>* routes_override,
                                   bool mtp_ok, bool origin_module, GenTimings* tm,
                                   const TailHist* tail_override = nullptr) {
        if (!gpu_ || pos <= 0) return;
        PrefixFp fp = make_prefix_fp(pos);
        const int slot = alloc_prompt_end_slot(pos, origin_module, fp);
        if (slot < 0) return;
        // Preserve the previous occupant (pre-overwrite anchor retention).
        if (prompt_ends_[size_t(slot)].valid) promote_prompt_end_to_anchor(slot);
        void* buf = ensure_prompt_end_buf(slot);
        if (!buf) return;
        const double t0 = now_s();
        gpu_->export_recurrent_state(buf, static_cast<uint8_t*>(buf) + gdp_bytes_);
        PromptEndAnchor& pe = prompt_ends_[size_t(slot)];
        if (routes_override) {
            pe.routes = *routes_override;
        } else {
            gpu_->get_route_counts(pe.routes);
        }
        const bool mok = use_mtp_cfg_ && mtp_ && mtp_ok && mtp_prefix_coherent_ &&
                         mtp_->draft_pos() == pos;
        pe.has_mtp = mok;
        if (mok) mtp_->get_state(pe.mtp);
        else pe.mtp = m5::mtp::M5MtpDrafter::State{};
        pe.logits = logits;
        pe.has_logits = !logits.empty();
        pe.len = pos;
        pe.module = origin_module;
        pe.valid = true;
        pe.lru = ++lru_clock_;
        pe.fp = fp;
        if (tail_override && tail_override->valid &&
            tail_override->counts.size() == route_dim_)
            pe.tail = *tail_override;
        else if (tail_override)
            pe.tail = TailHist{};
        else
            pe.tail = tail_at_pos(pos);
        if (tm) tm->state_copy_s += now_s() - t0;
        publish_cache_stats();
    }

    // Restore target state (GDP/conv + route counts) and MTP state from an
    // anchor/live/snapshot state. KV/indexer caches either remain in VRAM
    // (in-VRAM anchor) or are imported from the compact host snapshot.
    bool restore_gpu_state(int kind, int slot, int pos, bool origin_module,
                           int kv_snap = -1) {
        if (!gpu_) return false;
        if (kind == 1) {  // kLive
            if (use_mtp_cfg_ && mtp_ && mtp_prefix_coherent_ &&
                mtp_->draft_pos() == pos)
                return true;
            return false;
        }
        if (kv_snap >= 0) {
            if (kv_snap >= int(snapshots_.size())) return false;
            const SessionSnapshot& s = snapshots_[size_t(kv_snap)];
            if (!s.valid || s.len < pos || s.kv.empty()) return false;
            gpu_->import_kv_compact(s.kv.data(), s.idx.empty() ? nullptr : s.idx.data(),
                                    pos, s.kv_layer_stride, s.idx_layer_stride);
        }
        const void* buf = nullptr;
        const void* conv = nullptr;
        const std::vector<uint64_t>* routes = nullptr;
        bool has_mtp = false;
        m5::mtp::M5MtpDrafter::State st;
        if (kind == 2) {  // kPromptEnd (multi-slot table)
            if (slot < 0 || slot >= int(prompt_ends_.size())) return false;
            PromptEndAnchor& pe = prompt_ends_[size_t(slot)];
            if (!pe.valid || pe.len != pos || !pe.buf) return false;
            buf = pe.buf;
            conv = static_cast<const uint8_t*>(pe.buf) + gdp_bytes_;
            routes = &pe.routes;
            has_mtp = pe.has_mtp;
            st = pe.mtp;
            pe.lru = ++lru_clock_;
        } else if (kind == 3) {  // kSlot
            if (slot < 0 || slot >= max_anchors_ || !anchors_[size_t(slot)].valid)
                return false;
            buf = anchor_bufs_[size_t(slot)];
            if (!buf) return false;
            conv = static_cast<const uint8_t*>(buf) + gdp_bytes_;
            routes = &anchors_[size_t(slot)].routes;
            has_mtp = anchors_[size_t(slot)].has_mtp;
            st = anchors_[size_t(slot)].mtp;
            anchors_[size_t(slot)].lru = ++lru_clock_;
        } else if (kind == 4) {  // kSnapshot direct
            if (slot < 0 || slot >= int(snapshots_.size())) return false;
            SessionSnapshot& s = snapshots_[size_t(slot)];
            if (!s.valid || s.len != pos || s.rec.empty()) return false;
            if (kv_snap < 0) {
                if (s.kv.empty()) return false;
                gpu_->import_kv_compact(s.kv.data(), s.idx.empty() ? nullptr : s.idx.data(),
                                        pos, s.kv_layer_stride, s.idx_layer_stride);
            }
            buf = s.rec.data();
            conv = s.rec.data() + gdp_bytes_;
            routes = &s.routes;
            has_mtp = s.has_mtp;
            st = s.mtp;
            s.lru = ++lru_clock_;
        } else {
            return false;
        }
        if (!buf) return false;
        gpu_->import_recurrent_state(buf, conv, pos);
        gpu_->set_route_counts((routes && !routes->empty()) ? routes->data() : nullptr,
                               routes ? routes->size() : 0);
        gpu_->set_recent_route_counts(nullptr, 0);
        if (use_mtp_cfg_ && mtp_ && has_mtp) {
            // Load the anchor's committed MTP state unconditionally (do not
            // require the previous turn's mtp_prefix_coherent_ flag) and
            // validate its position after restore.
            mtp_->set_state(st);
            if (mtp_->draft_pos() == pos) return true;
        }
        (void)origin_module;
        return false;
    }

    void finalize_base_tokens(const std::vector<uint32_t>& prompt,
                              const std::vector<uint32_t>& generated) {
        if (!gpu_) { base_valid_ = false; live_tail_ = TailHist{}; return; }
        const int gpos = gpu_->position();
        const int pn = int(prompt.size());
        if (gpos < pn || gpos > pn + int(generated.size())) {
            base_valid_ = false;
            base_tokens_.clear();
            live_tail_ = TailHist{};
            return;
        }
        base_tokens_.assign(prompt.begin(), prompt.end());
        base_tokens_.insert(base_tokens_.end(), generated.begin(),
                            generated.begin() + (gpos - pn));
        base_valid_ = true;
        live_tail_ = tail_at_pos(gpos);
        if (!(live_tail_.valid && live_tail_.counts.size() == route_dim_))
            live_tail_ = TailHist{};
    }

    bool ensure_decode_engine(std::string& err, int hint_tokens = -1) {
        if (gpu_) return true;
        const bool timing_dbg = opt_.timing;
        double mtp_s = 0.0, gpu_s = 0.0;
        if (use_mtp_cfg_ && !mtp_) {
            const double t0 = now_s();
            mtp_ = std::make_unique<m5::mtp::M5MtpDrafter>();
            m5::mtp::M5MtpOptions mo;
            mo.max_ctx = max_ctx_;
            mo.verbose = false;
            mo.draft_head = m5::mtp::M5_MTP_DRAFT_HEAD_Q4_0;
            if (!mtp_->init(mtp_path_, mo, err)) {
                mtp_.reset();
                return false;
            }
            mtp_->reset();
            mtp_prefix_coherent_ = false;
            mtp_s = now_s() - t0;
        }
        {
            const double t0 = now_s();
            gpu_ = std::make_unique<m5::M5Gpu>();
            m5::M5GpuOptions go;
            go.max_ctx = max_ctx_;
            go.expert_cache_gb = 14.0;
            go.moe_cpu_only = false;
            go.verbose = false;
            go.spec_batch = use_mtp_cfg_ ? 8 : 0;
            go.host_miss = false;  // exact CLI order: set after prepare_decode_cache
            go.admit_misses = false;
            go.hot_cache = true;
            go.kv_mode = kv_mode_;
            go.kv_fp16 = (kv_mode_ == 1);
            go.host_down_sidecar = sidecar_path_;
            go.hot_pin_slots = opt_.hot_pin_slots;
            // Track 1B: pass the pinned KV handoff buffer so M5_KV_RAM=1 can
            // alias it as the host KV master with zero per-turn allocation/copy.
            go.kv_ram_host = h_kv_;
            go.kv_ram_host_dev = h_kv_dev_;
            go.kv_ram_host_layer_bytes = n_attn_ > 0 ? kv_bytes_ / size_t(n_attn_) : 0;
            // Phase M5-5: VMM lazy physical KV mapping for max_ctx > 16K only;
            // small max_ctx keeps the legacy full slab (parity tests).
            go.initial_kv_tokens =
                (max_ctx_ <= 16384) ? -1 : (hint_tokens > 0 ? hint_tokens : -1);
            if (!gpu_->init(&model_, go, err)) {
                gpu_.reset();
                return false;
            }
            if (!host_expert_layers_.empty())
                gpu_->set_host_expert_src(host_expert_layers_);
            gpu_s = now_s() - t0;
        }
        if (timing_dbg) {
            std::fprintf(stderr, "[m5-server] decode engine init breakdown: mtp=%.3f gpu=%.3f\n",
                         mtp_s, gpu_s);
            std::fflush(stderr);
        }
        gpu_->reset();
        gpu_->set_host_miss(false);
        if (!promote_hits_persist_.empty()) gpu_->set_promote_hits(promote_hits_persist_);
        return true;
    }

    size_t estimate_prefill_vram_bytes() const {
        const auto& c = model_.cfg;
        const int H = c.hidden, V = c.vocab, Lat = c.latent, EH = c.expert_hidden;
        const int TopK = c.top_k, DFFN = c.ffn_dense;
        size_t est = 0;
        for (const auto& L : model_.layers) {
            est += L.attn_norm.nbytes + L.ffn_norm.nbytes + L.hc_moe_read.nbytes;
            est += 256;  // hc_* small float arrays
            if (L.is_gdn) {
                const auto& g = L.gdn;
                est += g.q.nbytes + g.k.nbytes + g.v.nbytes + g.gate.nbytes + g.out.nbytes;
                est += size_t(c.gdp_heads) * size_t(H) * 4;
                est += size_t(c.gdp_heads) * size_t(c.gdp_updates) * size_t(H) * 4;
                est += g.ssm_a.nbytes + g.ssm_dt.nbytes + g.conv.nbytes + g.norm.nbytes;
            } else {
                const auto& a = L.attn;
                est += a.q.nbytes + a.k.nbytes + a.v.nbytes + a.out.nbytes;
                est += a.idx_q_norm_w.nbytes + a.idx_q_norm_b.nbytes +
                       a.idx_k_norm_w.nbytes + a.idx_k_norm_b.nbytes;
                est += a.idx_q_b.nbytes + a.idx_k.nbytes + a.idx_proj.nbytes * 2;
            }
            if (L.has_ffn) {
                if (L.is_moe) {
                    const auto& m = L.moe;
                    est += m.gate_inp.nbytes + m.latent_down.nbytes + m.latent_up.nbytes +
                           m.up_shexp.nbytes + m.down_shexp.nbytes + m.bias.nbytes +
                           m.pre_exp_norm.nbytes + m.routed_norm.nbytes;
                } else {
                    est += L.dense.up.nbytes + L.dense.down.nbytes;
                }
            }
        }
        est += model_.output.nbytes + model_.output_norm.nbytes + model_.hc_head_read.nbytes;
        const int CH = std::min(max_ctx_, 65550);
        const int MB = std::min(1024, CH);
        est += gdp_bytes_ + conv_bytes_;
        if (kv_mode_ == 2) {
            // Prefill module always runs fp16 KV + fp32 indexer regardless of
            // the target decode KV mode.
            est += size_t(n_attn_) * size_t(max_ctx_) * (1024ull + 512ull);
        } else {
            est += kv_bytes_ + idx_bytes_;
        }
        est += size_t(CH) * 3 * size_t(H) * 4;
        est += size_t(CH) * size_t(Lat) * 4;
        est += size_t(CH) * size_t(TopK) * size_t(Lat) * 4;
        est += size_t(CH) * size_t(TopK) * 8;
        est += size_t(CH) * size_t(TopK) * 16;
        est += 512 * 4 * 6 + 64;
        const int sms = 64;
        est += size_t(sms) * 256 * size_t(Lat) * 2;
        est += size_t(sms) * 256 * size_t(EH) * 2;
        est += size_t(std::max<size_t>(size_t(MB) * 23648,
                                       size_t(4096) * size_t(3 * Lat / 2) + 1024)) *
               4;
        est += size_t(DFFN) * size_t(H) * 2;
        est += std::max<size_t>(32ull << 20,
                                std::min<size_t>(160ull << 20,
                                                 size_t(max_ctx_) * 256 * 4));
        est += size_t(MB) * size_t(c.idx_topk) * 4 + size_t(H) * 4 + size_t(V) * 4 +
               size_t(MB) * size_t(H) * 4;
        return est;
    }

    void publish_cache_stats() {
        if (!stats_) return;
        int anchors_used = 0;
        for (const auto& a : anchors_) if (a.valid) ++anchors_used;
        int prompt_ends_used = 0;
        for (const auto& pe : prompt_ends_) if (pe.valid) ++prompt_ends_used;
        int snapshots_used = 0;
        for (const auto& s : snapshots_) if (s.valid) ++snapshots_used;
        stats_->anchors_used.store(anchors_used);
        stats_->anchors_max.store(max_anchors_);
        stats_->prompt_ends_used.store(prompt_ends_used);
        stats_->prompt_ends_max.store(max_prompt_ends_);
        stats_->snapshots_used.store(snapshots_used);
        stats_->snapshots_max.store(max_snapshots_);
        stats_->snapshot_bytes.store(snap_used_bytes_);
        stats_->kv_max_tokens.store(max_ctx_);
        stats_->total_experts.store(total_experts_);
    }

    std::mutex mu_;
    // Phase M5-8 fair FIFO admission queue (strict arrival order, 10 ms
    // cancellation polling while waiting).
    std::mutex q_mu_;
    std::condition_variable q_cv_;
    std::deque<uint64_t> wait_q_;
    uint64_t next_ticket_ = 0;
    ServerStats* stats_ = nullptr;
    int total_experts_ = 0;
    bool ready_ = false;
    std::string model_path_, mtp_path_, sidecar_path_, mmproj_path_;
    std::unique_ptr<m5::M5VisionEncoder> vision_;
    std::unordered_map<std::string, VisionCacheEntry> vision_cache_;
    uint64_t vision_cache_bytes_ = 0;
    uint64_t vision_cache_stamp_ = 0;
    std::atomic<uint64_t> vc_hits_{0};
    std::atomic<uint64_t> vc_misses_{0};
    std::atomic<uint64_t> vc_evictions_{0};
    std::atomic<uint64_t> vc_entries_{0};
    std::atomic<uint64_t> vc_bytes_{0};
    M5EngineOptions opt_;
    bool use_mtp_cfg_ = true;
    int draft_tokens_ = 3;
    double draft_p_min_ = 0.5;
    int max_ctx_ = 204800;
    bool kv_fp16_ = true;
    int kv_mode_ = 1;
    int max_anchors_ = 8;
    int anchor_stride_ = 1024;
    int n_gdp_ = 0, n_attn_ = 0;
    size_t gdp_bytes_ = 0, conv_bytes_ = 0, kv_bytes_ = 0, idx_bytes_ = 0;
    size_t route_dim_ = 0;

    m5::M5Model model_;
    m5::M5TekkenTokenizer tok_;
    m5::M5Prefill pf_;
    std::unique_ptr<m5::mtp::M5MtpDrafter> mtp_;
    std::unique_ptr<m5::M5Gpu> gpu_;
    std::vector<m5::M5HostExpertLayer> host_expert_layers_;  // Wave 6B B4a reload src
    std::vector<uint32_t> promote_hits_persist_;  // online hot promotion hits across turns
    void* h_gdp_ = nullptr;
    void* h_conv_ = nullptr;
    void* h_kv_ = nullptr;
    void* h_kv_dev_ = nullptr;
    void* h_idx_ = nullptr;

    // Prefix cache / anchors.
    struct PromptEndAnchor {
        bool valid = false;
        int len = 0;
        bool module = false;
        bool has_mtp = false;
        bool has_logits = false;
        uint64_t lru = 0;
        void* buf = nullptr;  // pinned [gdp_bytes_ | conv_bytes_]
        std::vector<uint64_t> routes;
        m5::mtp::M5MtpDrafter::State mtp;
        std::vector<float> logits;
        PrefixFp fp;
        TailHist tail;
    };
    std::vector<Anchor> anchors_;
    std::vector<void*> anchor_bufs_;
    std::vector<PromptEndAnchor> prompt_ends_;
    int max_prompt_ends_ = 8;
    std::vector<uint32_t> base_tokens_;
    bool base_valid_ = false;
    bool base_module_prefix_ = false;
    bool mtp_prefix_coherent_ = false;
    int last_anchor_pos_ = 0;
    uint64_t lru_clock_ = 0;

    // Multi-session host snapshots (compact KV/indexer + recurrent + MTP).
    std::vector<SessionSnapshot> snapshots_;
    int max_snapshots_ = 8;
    size_t snap_max_bytes_ = size_t(10) << 30;
    size_t snap_used_bytes_ = 0;
    size_t kv_row_bytes_ = 0;
    size_t idx_row_bytes_ = 0;

    // Active request token context (fingerprint/tail capture).
    const uint32_t* active_prompt_ = nullptr;
    int active_prompt_n_ = 0;
    const std::vector<uint32_t>* active_generated_ = nullptr;

    // Current tail composition context.
    TailHist live_tail_;
    TailHist turn_tail_src_;
    int turn_tail_src_pos_ = 0;
};

std::string reasoning_value_to_text(const Json& v) {
    if (v.is_null()) return {};
    if (v.is_string()) return v.s;
    if (v.is_array()) {
        std::string out;
        for (const auto& part : v.arr) {
            if (part.is_string()) out += part.s;
            else if (part.is_object()) {
                const Json* tp = part.find("type");
                const bool texty = !tp || tp->is_null() ||
                                   (tp->is_string() && (tp->s == "text" || tp->s == "reasoning"));
                if (texty) {
                    const Json* tx = part.find("text");
                    if (tx && tx->is_string()) out += tx->s;
                } else {
                    out += q4::server::dump_python_json(part);
                }
            } else {
                out += q4::server::dump_python_json(part);
            }
        }
        return out;
    }
    return q4::server::dump_python_json(v);
}

bool parse_messages_json(const Json& arr, std::vector<m5::M5ChatMessage>& out,
                         std::string& err) {
    if (!arr.is_array()) { err = "messages must be an array"; return false; }
    for (const auto& mj : arr.arr) {
        if (!mj.is_object()) { err = "message must be an object"; return false; }
        m5::M5ChatMessage m;
        m.role = mj.get_string("role");
        if (m.role == "developer") m.role = "system";
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool") {
            err = "unsupported message role: " + m.role;
            return false;
        }
        const Json* content = mj.find("content");
        auto add_text = [&](const std::string& s) {
            m5::M5ContentPart p;
            p.type = m5::M5ContentPart::Type::Text;
            p.text = s;
            m.content.push_back(std::move(p));
        };
        if (content && content->is_string()) {
            if (!content->s.empty()) add_text(content->s);
        } else if (content && content->is_array()) {
            for (const auto& pj : content->arr) {
                if (!pj.is_object()) { err = "content part must be an object"; return false; }
                const std::string t = pj.get_string("type");
                if (t == "text") {
                    add_text(pj.get_string("text"));
                } else if (t == "image_url" || t == "image") {
                    m5::M5ContentPart p;
                    p.type = m5::M5ContentPart::Type::Image;
                    std::string ref;
                    if (const Json* iu = pj.find("image_url")) {
                        if (iu->is_string()) ref = iu->s;
                        else if (iu->is_object()) {
                            ref = iu->get_string("url");
                            if (ref.empty()) ref = iu->get_string("image_url");
                        }
                    }
                    if (ref.empty()) {
                        if (const Json* im = pj.find("image")) {
                            if (im->is_string()) ref = im->s;
                            else if (im->is_object()) {
                                ref = im->get_string("url");
                                if (ref.empty()) {
                                    if (const Json* iu2 = im->find("image_url")) {
                                        if (iu2->is_string()) ref = iu2->s;
                                        else if (iu2->is_object())
                                            ref = iu2->get_string("url");
                                    }
                                }
                            }
                        }
                    }
                    if (ref.empty()) ref = pj.get_string("url");
                    if (ref.empty()) {
                        err = "image content part missing url (expected data: URI, local path or base64)";
                        return false;
                    }
                    p.image_ref = std::move(ref);
                    m.content.push_back(std::move(p));
                } else if (t == "thinking") {
                    m5::M5ContentPart p;
                    p.type = m5::M5ContentPart::Type::Thinking;
                    p.text = pj.get_string("thinking");
                    p.closed = pj.get_bool("closed", true);
                    m.content.push_back(std::move(p));
                } else if (t == "input_audio") {
                    err = "audio input not supported";
                    return false;
                } else {
                    err = "unsupported content part type: " + t;
                    return false;
                }
            }
        } else if (content && !content->is_null()) {
            add_text(q4::server::dump_python_json(*content));
        }
        const Json* rc = mj.find("reasoning_content");
        if (!rc) rc = mj.find("reasoning");
        if (rc) m.reasoning_content = reasoning_value_to_text(*rc);
        m.prefix = mj.get_bool("prefix", false);
        m.tool_call_id = mj.get_string("tool_call_id");
        if (m.tool_call_id.empty()) m.tool_call_id = mj.get_string("id");
        const Json* tcs = mj.find("tool_calls");
        if (tcs && !tcs->is_null()) {
            if (!tcs->is_array()) { err = "tool_calls must be an array"; return false; }
            int tc_idx = 0;
            for (const auto& tj : tcs->arr) {
                m5::M5ToolCall tc;
                const std::string sid = tj.get_string("id");
                tc.id = sid.empty() ? ("call_" + std::to_string(tc_idx)) : sid;
                const Json* fn = tj.find("function");
                if (fn && fn->is_object()) {
                    tc.name = fn->get_string("name");
                    const Json* args = fn->find("arguments");
                    if (args && args->is_string()) tc.arguments = args->s;
                    else if (args && !args->is_null()) tc.arguments = q4::server::dump_python_json(*args);
                } else if (tj.is_object()) {
                    tc.name = tj.get_string("name");
                }
                m.tool_calls.push_back(std::move(tc));
                ++tc_idx;
            }
        }
        out.push_back(std::move(m));
    }
    return true;
}

bool parse_tools_json(const Json& tools, std::vector<m5::M5ToolSpec>& out, std::string& err) {
    if (!tools.is_array()) return true;
    for (const auto& tj : tools.arr) {
        if (!tj.is_object()) { err = "tool must be an object"; return false; }
        m5::M5ToolSpec spec;
        const Json* fn = tj.find("function");
        const Json* src = (fn && fn->is_object()) ? fn : &tj;
        spec.name = src->get_string("name");
        spec.description = src->get_string("description");
        const Json* params = src->find("parameters");
        if (params && !params->is_null()) spec.parameters = *params;
        else spec.parameters = Json::object();
        if (spec.name.empty()) { err = "tool function name is required"; return false; }
        out.push_back(std::move(spec));
    }
    return true;
}

// Minor model JSON slips in tool arguments: single-quoted strings, unquoted
// object keys, and trailing commas. Only applied after the strict parser
// rejects the raw args; the repaired text must still parse as a JSON object.
std::string repair_tool_args_json(std::string_view in) {
    auto is_id_start = [](unsigned char c) -> bool {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
               c == '_' || c == '$';
    };
    auto is_id_char = [&](unsigned char c) -> bool {
        return is_id_start(c) || (c >= '0' && c <= '9');
    };
    std::string out;
    out.reserve(in.size() + 16);
    auto prev_nonspace = [&]() -> char {
        for (size_t k = out.size(); k > 0; --k) {
            const char c = out[k - 1];
            if (c != ' ' && c != '\t' && c != '\r' && c != '\n') return c;
        }
        return '\0';
    };
    const size_t n = in.size();
    size_t i = 0;
    while (i < n) {
        const char c = in[i];
        if (c == '"') {
            // Copy a strict double-quoted JSON string verbatim.
            out.push_back(c);
            ++i;
            bool esc = false;
            while (i < n) {
                const char ch = in[i++];
                out.push_back(ch);
                if (esc) esc = false;
                else if (ch == '\\') esc = true;
                else if (ch == '"') break;
            }
            continue;
        }
        if (c == '\'') {
            // Convert a single-quoted string literal to double-quoted JSON.
            out.push_back('"');
            ++i;
            bool esc = false;
            while (i < n) {
                const char ch = in[i++];
                if (esc) {
                    if (ch == '\'') out.push_back('\'');
                    else if (ch == '"') out.push_back('"');
                    else {
                        out.push_back('\\');
                        out.push_back(ch);
                    }
                    esc = false;
                    continue;
                }
                if (ch == '\\') { esc = true; continue; }
                if (ch == '\'') break;
                if (ch == '"') { out += "\\\""; continue; }
                if (ch == '\n') { out += "\\n"; continue; }
                if (ch == '\r') { out += "\\r"; continue; }
                if (ch == '\t') { out += "\\t"; continue; }
                out.push_back(ch);
            }
            if (esc) out.push_back('\\');
            out.push_back('"');
            continue;
        }
        if (is_id_start(static_cast<unsigned char>(c))) {
            size_t j = i + 1;
            while (j < n && is_id_char(static_cast<unsigned char>(in[j]))) ++j;
            size_t k = j;
            while (k < n && (in[k] == ' ' || in[k] == '\t' || in[k] == '\r' ||
                             in[k] == '\n'))
                ++k;
            const char p = prev_nonspace();
            if (k < n && in[k] == ':' && (p == '{' || p == ',')) {
                out.push_back('"');
                out.append(in.data() + i, j - i);
                out.push_back('"');
            } else {
                out.append(in.data() + i, j - i);
            }
            i = j;
            continue;
        }
        out.push_back(c);
        ++i;
    }
    // Drop trailing commas before '}' / ']' outside strings.
    std::string clean;
    clean.reserve(out.size());
    bool in_str = false, esc = false;
    for (size_t k = 0; k < out.size(); ++k) {
        const char ch = out[k];
        if (in_str) {
            clean.push_back(ch);
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            in_str = true;
            clean.push_back(ch);
            continue;
        }
        if (ch == ',') {
            size_t m = k + 1;
            while (m < out.size() && (out[m] == ' ' || out[m] == '\t' ||
                                      out[m] == '\r' || out[m] == '\n'))
                ++m;
            if (m < out.size() && (out[m] == '}' || out[m] == ']')) continue;
        }
        clean.push_back(ch);
    }
    return trim_ws(clean);
}

// First balanced {...} region in s (string/escape aware), or empty.
std::string first_balanced_json_object(std::string_view s) {
    const size_t p = s.find('{');
    if (p == std::string_view::npos) return {};
    bool in_str = false, esc = false;
    int brace = 0;
    for (size_t k = p; k < s.size(); ++k) {
        const char ch = s[k];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') { in_str = true; continue; }
        if (ch == '{') ++brace;
        else if (ch == '}') {
            --brace;
            if (brace == 0) return std::string(s.substr(p, k - p + 1));
            if (brace < 0) return {};
        }
    }
    return {};
}

bool parse_tool_args_json(const std::string& args, Json& parsed,
                          std::string& accepted) {
    std::string perr;
    if (q4::server::parse_json(args, parsed, perr)) {
        accepted = args;
        return true;
    }
    auto try_candidate = [&](const std::string& cand) -> bool {
        std::string e;
        if (!q4::server::parse_json(cand, parsed, e)) return false;
        if (!parsed.is_object()) return false;
        accepted = cand;
        return true;
    };
    const std::string cand = repair_tool_args_json(args);
    if (cand != args && try_candidate(cand)) return true;
    // Trailing text/brace after a complete balanced object.
    const std::string lead = first_balanced_json_object(cand);
    if (!lead.empty() && lead != cand) {
        const std::string repaired_lead = repair_tool_args_json(lead);
        if (try_candidate(repaired_lead)) return true;
    }
    // Redundant extra outer braces: {{...}} -> {...}.
    std::string s = cand;
    for (int depth = 0; depth < 3; ++depth) {
        if (s.size() < 2 || s.front() != '{' || s.back() != '}') break;
        const std::string inner = trim_ws(s.substr(1, s.size() - 2));
        if (inner.size() < 2 || inner.front() != '{' || inner.back() != '}') break;
        s = repair_tool_args_json(inner);
        if (try_candidate(s)) return true;
    }
    return false;
}

// Readable visible fallback when a malformed/incomplete [TOOL_CALLS] region
// was suppressed and no content was produced: strip [THINK] reasoning and the
// raw [TOOL_CALLS] / [ARGS] control markers, falling back to reasoning or raw
// text if the outside-think text is empty. Guarantees non-empty output for any
// non-empty raw stream.
std::string malformed_tool_fallback_text(std::string_view raw,
                                         std::string_view reasoning) {
    std::string out;
    out.reserve(raw.size());
    size_t i = 0;
    const size_t n = raw.size();
    while (i < n) {
        if (raw.compare(i, 7, "[THINK]") == 0) {
            const size_t body = i + 7;
            const size_t close = raw.find("[/THINK]", body);
            const size_t tc = raw.find("[TOOL_CALLS]", body);
            if (close == std::string_view::npos ||
                (tc != std::string_view::npos && tc < close)) {
                if (tc == std::string_view::npos) {
                    i = n;
                    break;
                }
                i = tc;
                continue;
            }
            i = close + 8;
            continue;
        }
        if (raw.compare(i, 8, "[/THINK]") == 0) {
            i += 8;
            continue;
        }
        if (raw.compare(i, 12, "[TOOL_CALLS]") == 0) {
            i += 12;
            if (!out.empty() && out.back() != '\n') out.push_back('\n');
            continue;
        }
        if (raw.compare(i, 6, "[ARGS]") == 0) {
            if (!out.empty() && out.back() != ' ' && out.back() != '\n')
                out.push_back(' ');
            i += 6;
            continue;
        }
        out.push_back(raw[i++]);
    }
    std::string cleaned = trim_ws(out);
    if (!cleaned.empty()) return cleaned;
    std::string r = trim_ws(std::string(reasoning));
    if (!r.empty()) return r;
    return trim_ws(std::string(raw));
}

bool validate_tool_call(m5::M5ToolCall& tc,
                        const std::vector<std::string>& tool_names,
                        bool have_names) {
    tc.name = trim_ws(tc.name);
    std::string args = trim_ws(tc.arguments);
    if (tc.name.empty()) return false;
    auto name_ok = [&](const std::string& nm) -> bool {
        return !have_names ||
               std::find(tool_names.begin(), tool_names.end(), nm) != tool_names.end();
    };
    if (!name_ok(tc.name)) {
        // Tolerate a quoted/backticked tool name as a minor syntax slip.
        std::string unq = tc.name;
        if (unq.size() >= 2 &&
            ((unq.front() == '"' && unq.back() == '"') ||
             (unq.front() == '\'' && unq.back() == '\'') ||
             (unq.front() == '`' && unq.back() == '`'))) {
            unq = trim_ws(unq.substr(1, unq.size() - 2));
        }
        if (unq != tc.name && name_ok(unq)) tc.name = unq;
        else return false;
    }
    if (args.empty()) return false;
    Json parsed;
    std::string accepted;
    if (!parse_tool_args_json(args, parsed, accepted)) return false;
    if (!parsed.is_object()) return false;
    tc.arguments = accepted;
    return true;
}

// ---------------------------------------------------------------------------
// Mistral 5 chat protocol adapter + streaming parser
// ---------------------------------------------------------------------------
const char* kv_mode_name(int mode) {
    if (mode == 0) return "fp32";
    if (mode == 1) return "fp16";
    return "k8v4rot";
}

std::string make_m5_id() {
    static std::atomic<uint64_t> ctr{0};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "chatcmpl-%lld-%llu",
                  (long long)unix_now(),
                  (unsigned long long)ctr.fetch_add(1));
    return buf;
}

class M5ChatStreamParser final : public q4::server::IChatStreamParser {
public:
    M5ChatStreamParser(bool tools_enabled, bool reasoning_enabled,
                       std::vector<std::string> tool_names)
        : parser_(tools_enabled, reasoning_enabled),
          tools_enabled_(tools_enabled),
          tool_names_(std::move(tool_names)) {}

    void feed_text(std::string_view text,
                   std::vector<q4::server::Tokenizer::StreamDelta>& out) override {
        raw_fed_.append(text.data(), text.size());
        std::vector<M5OutputDelta> deltas;
        parser_.feed(text, deltas);
        emit_deltas(deltas, out);
    }

    void finish(std::vector<q4::server::Tokenizer::StreamDelta>& out) override {
        std::vector<M5OutputDelta> deltas;
        parser_.finish(deltas);
        emit_deltas(deltas, out);
        finished_ = true;
        const bool malformed =
            parser_.tool_call_incomplete() || parser_.tool_call_malformed();
        if (malformed) malformed_tool_call_ = true;
        if (malformed && valid_tool_calls_ == 0 && parser_.content().empty()) {
            const std::string fb =
                malformed_tool_fallback_text(raw_fed_, parser_.reasoning());
            if (!fb.empty()) {
                q4::server::Tokenizer::StreamDelta sd;
                sd.content = fb;
                out.push_back(std::move(sd));
            }
        }
    }

    bool in_reasoning() const override { return in_reasoning_; }
    // Only report malformed after finish so the shared request loop never
    // aborts mid-stream on an invalid tool call (matches original M5: the
    // invalid call is suppressed and generation continues).
    bool malformed_tool_call() const override {
        return finished_ && malformed_tool_call_;
    }
    bool incomplete_tool_call() const override {
        return parser_.tool_call_incomplete();
    }

private:
    void emit_deltas(std::vector<M5OutputDelta>& deltas,
                     std::vector<q4::server::Tokenizer::StreamDelta>& out) {
        for (auto& dl : deltas) {
            q4::server::Tokenizer::StreamDelta sd;
            sd.reasoning = std::move(dl.reasoning);
            sd.content = std::move(dl.content);
            if (!sd.reasoning.empty() && sd.content.empty() &&
                dl.new_tool_calls.empty()) {
                in_reasoning_ = true;
            } else if (!sd.content.empty() || !dl.new_tool_calls.empty()) {
                in_reasoning_ = false;
            }
            for (auto tc : dl.new_tool_calls) {
                if (tools_enabled_ &&
                    !validate_tool_call(tc, tool_names_, true)) {
                    malformed_tool_call_ = true;
                    continue;
                }
                tc.id = "call_" + std::to_string(valid_tool_calls_++);
                q4::server::Tokenizer::ToolCallResult r;
                r.id = tc.id;
                r.name = tc.name;
                r.arguments_json = tc.arguments;
                Json parsed;
                std::string perr;
                if (q4::server::parse_json(tc.arguments, parsed, perr))
                    r.arguments = std::move(parsed);
                sd.tool_calls.push_back(std::move(r));
            }
            if (!sd.reasoning.empty() || !sd.content.empty() ||
                !sd.tool_calls.empty())
                out.push_back(std::move(sd));
        }
    }

    M5OutputParser parser_;
    bool tools_enabled_ = false;
    std::vector<std::string> tool_names_;
    std::string raw_fed_;
    int valid_tool_calls_ = 0;
    bool finished_ = false;
    bool malformed_tool_call_ = false;
    bool in_reasoning_ = false;
};

class M5ChatProtocolImpl final : public q4::server::IChatProtocol {
public:
    M5ChatProtocolImpl() = default;
    void configure(const M5TekkenTokenizer* tok, const M5BackendOptions* opts) {
        tok_ = tok;
        opts_ = opts;
    }

    bool extract_reasoning_effort(const Json& body, std::string& out_effort,
                                  bool& out_present, std::string& err) const override {
        out_effort.clear();
        out_present = false;
        auto take = [&](const Json* v) -> bool {
            if (!v || !v->is_string()) return false;
            out_effort = v->s;
            out_present = true;
            return true;
        };
        bool found = false;
        if (const Json* v = body.find("reasoning_effort")) found = take(v);
        if (!found)
            if (const Json* v = body.find("reasoningEffort")) found = take(v);
        if (!found) {
            if (const Json* r = body.find("reasoning")) {
                if (r->is_string()) found = take(r);
                else if (r->is_object()) {
                    if (const Json* e = r->find("effort")) found = take(e);
                }
            }
        }
        if (!found) {
            if (const Json* k = body.find("chat_template_kwargs");
                k && k->is_object()) {
                if (const Json* v = k->find("reasoning_effort")) found = take(v);
            }
        }
        err.clear();
        return true;
    }

    bool extract_tool_policy(const Json& body, q4::server::ChatToolPolicy& out,
                             std::string& err) const override {
        out = q4::server::ChatToolPolicy{};
        std::string tool_choice = "auto";
        if (const Json* tc = body.find("tool_choice")) {
            if (tc->is_string()) tool_choice = tc->s;
            else if (tc->is_object() && tc->get_string("type") == "none")
                tool_choice = "none";
        }
        std::vector<M5ToolSpec> tools;
        bool has_tools = false;
        if (const Json* tj = body.find("tools");
            tj && tj->is_array() && !tj->arr.empty()) {
            if (!parse_tools_json(*tj, tools, err)) return false;
            has_tools = !tools.empty();
            if (tool_choice == "none") has_tools = false;
        }
        out.tools_enabled = has_tools;
        out.tool_choice_required = (tool_choice == "required");
        if (has_tools) {
            for (const auto& t : tools) out.tool_names.push_back(t.name);
        }
        err.clear();
        return true;
    }

    bool default_stream_include_usage() const override { return true; }

    bool build_chat_prompt(const Json& body, const Json& messages,
                           const std::string& normalized_effort,
                           std::vector<uint32_t>& out_prompt,
                           std::vector<std::string>& out_image_refs,
                           bool& out_thinking_on, std::string& err) const override {
        if (!tok_) {
            err = "tokenizer not initialized";
            return false;
        }
        if (messages.is_array() && messages.arr.empty()) {
            err = "messages must not be empty";
            return false;
        }
        std::vector<M5ChatMessage> msgs;
        if (!parse_messages_json(messages, msgs, err)) return false;
        out_image_refs.clear();
        for (const auto& m : msgs) {
            for (const auto& p : m.content) {
                if (p.type == M5ContentPart::Type::Image)
                    out_image_refs.push_back(p.image_ref);
            }
        }
        std::vector<M5ToolSpec> tools;
        bool has_tools = false;
        std::string tool_choice = "auto";
        if (const Json* tc = body.find("tool_choice")) {
            if (tc->is_string()) tool_choice = tc->s;
            else if (tc->is_object() && tc->get_string("type") == "none")
                tool_choice = "none";
        }
        if (const Json* tj = body.find("tools");
            tj && tj->is_array() && !tj->arr.empty()) {
            if (!parse_tools_json(*tj, tools, err)) return false;
            has_tools = !tools.empty();
            if (tool_choice == "none") has_tools = false;
        }
        M5ChatRenderOptions ropts;
        ropts.reasoning_effort = normalized_effort;
        if (has_tools) ropts.tools = tools;
        if (const Json* rf = body.find("response_format");
            rf && rf->is_object()) {
            const std::string typ = rf->get_string("type");
            if (typ == "json_schema") {
                const Json* js = rf->find("json_schema");
                if (js && js->is_object()) {
                    if (const Json* sch = js->find("schema")) {
                        ropts.has_json_schema = true;
                        ropts.json_schema = *sch;
                    } else {
                        ropts.has_json_schema = true;
                        ropts.json_schema = *js;
                    }
                }
            }
        }
        std::vector<int> image_positions;
        std::string tok_err;
        try {
            if (!tok_->tokenize_chat(msgs, ropts, true, out_prompt,
                                     image_positions, tok_err)) {
                err = "chat template error: " + tok_err;
                return false;
            }
        } catch (const std::exception& e) {
            err = std::string("chat template error: ") + e.what();
            return false;
        }
        if (out_prompt.empty()) {
            err = "chat template produced empty prompt";
            return false;
        }
        if (image_positions.size() != out_image_refs.size()) {
            err = "image prompt expansion: placeholder count does not match image parts";
            return false;
        }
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
            out_ids = tok_->tokenize(prompt_json.s, true, true, false);
            err.clear();
            return true;
        }
        if (prompt_json.is_array() && !prompt_json.arr.empty()) {
            if (prompt_json.arr[0].is_string()) {
                out_ids = tok_->tokenize(prompt_json.arr[0].s, true, true, false);
                err.clear();
                return true;
            }
            if (prompt_json.arr[0].is_number()) {
                for (const auto& v : prompt_json.arr) {
                    if (!v.is_number()) {
                        err = "prompt token ids must be integers";
                        return false;
                    }
                    const int64_t t = v.as_int(-1);
                    if (t < 0 || t >= 262144) {
                        err = "prompt token id out of range";
                        return false;
                    }
                    out_ids.push_back(uint32_t(t));
                }
                err.clear();
                return true;
            }
        }
        err = "prompt string or token id array required";
        return false;
    }

    std::string token_bytes(uint32_t id) const override {
        if (!tok_) return {};
        if (id == 0 || id == tok_->bos_id() || id == tok_->eos_id() || id == 11)
            return {};
        std::string out;
        if (!tok_->token_bytes(id, out)) return {};
        return out;
    }

    std::string completion_token_bytes(uint32_t id) const override {
        if (!tok_) return {};
        if (id == 0 || id == tok_->bos_id() || id == tok_->eos_id() || id == 11)
            return {};
        if (tok_->is_special(id)) return {};
        std::string out;
        if (!tok_->token_bytes(id, out)) return {};
        return out;
    }

    std::unique_ptr<q4::server::IChatStreamParser> make_stream_parser(
        bool thinking_on) const override {
        (void)thinking_on;
        return std::make_unique<M5ChatStreamParser>(false, true,
                                                    std::vector<std::string>{});
    }

    std::unique_ptr<q4::server::IChatStreamParser> make_stream_parser_for(
        bool thinking_on, const q4::server::ChatToolPolicy& policy) const override {
        (void)thinking_on;
        return std::make_unique<M5ChatStreamParser>(
            policy.tools_enabled, true, policy.tool_names);
    }

    bool supports_tool_choice() const override { return true; }
    bool preserve_tool_call_ids() const override { return true; }

private:
    const M5TekkenTokenizer* tok_ = nullptr;
    const M5BackendOptions* opts_ = nullptr;
};

struct M5BackendPayload {
    std::vector<std::shared_ptr<const M5ImageEmbedding>> image_embs;
    std::vector<std::string> image_keys;
    std::vector<M5MmSpan> mm_spans;
    VisionEncodeInfo vis;
};

}  // namespace

struct M5GenerationBackend::Impl {
    explicit Impl(M5BackendOptions opts) : opts_(std::move(opts)) {
        protocol_.configure(nullptr, &opts_);
    }

    bool init(std::string& err) {
        if (opts_.model_path.empty()) {
            err = "--model PATH is required";
            return false;
        }
        M5EngineOptions eo;
        eo.use_sidecar = opts_.use_sidecar;
        eo.use_mtp = opts_.use_mtp;
        eo.max_ctx = opts_.max_ctx;
        eo.draft_tokens = opts_.draft_tokens;
        eo.draft_p_min = opts_.draft_p_min;
        eo.kv_fp16 = (opts_.kv_mode == 1);
        eo.kv_mode = opts_.kv_mode;
        eo.batch_prefill_max = opts_.batch_prefill_max;
        eo.gpu_suffix_max = opts_.gpu_suffix_max;
        eo.prefix_anchors = opts_.prefix_anchors;
        eo.anchor_stride = opts_.anchor_stride;
        eo.hot_pin_slots = opts_.hot_pin_slots;
        eo.mmproj_path = (opts_.vision_enabled && !opts_.mmproj_path.empty())
                             ? opts_.mmproj_path
                             : std::string();
        eo.pf_mb = opts_.pf_mb;
        eo.pf_profile = opts_.pf_profile;
        eo.session_slots = opts_.session_slots;
        eo.session_max_gb = opts_.session_max_gb;
        eo.prompt_end_slots = opts_.prompt_end_slots;
        eo.no_module_warmup = opts_.no_module_warmup;
        eo.no_vision_warmup = opts_.no_vision_warmup;
        eo.no_decode_warmup = opts_.no_decode_warmup;
        eo.no_big_warmup = opts_.no_big_warmup;
        eo.big_warmup_tokens = opts_.big_warmup_tokens;
        eo.mtp_tail_threshold = opts_.mtp_tail_threshold;
        eo.mtp_tail_window = opts_.mtp_tail_window;
        eo.timing = opts_.timing;
        eo.mm_gpu_batch = opts_.mm_gpu_batch;
        eo.prompt_unpin = opts_.prompt_unpin;
        eo.prompt_hostmiss = opts_.prompt_hostmiss;
        eo.module_anchor_chunk = opts_.module_anchor_chunk;
        eo.pf_vram_exp = opts_.pf_vram_exp;
        eo.pf_adapt_scratch = opts_.pf_adapt_scratch;
        eo.pf_pref_mb = opts_.pf_pref_mb;
        eo.pf_pref_min_tok = opts_.pf_pref_min_tok;
        eo.mtp_long_plain = opts_.mtp_long_plain;
        eo.suffix_debug = opts_.suffix_debug;
        eo.mtp_suffix = opts_.mtp_suffix;
        eo.suffix_domain_mode = opts_.suffix_domain_mode;
        eo.turn_hist = opts_.turn_hist;
        engine_.image_root = opts_.image_root;
        if (!engine_.init(opts_.model_path, opts_.mtp_path, opts_.sidecar_path,
                          eo, err)) {
            return false;
        }
        engine_.set_server_stats(&stats_);
        protocol_.configure(&engine_.tokenizer(), &opts_);
        initialized_ = true;
        err.clear();
        return true;
    }

    bool vision_ready() const {
        return initialized_ && opts_.vision_enabled &&
               !opts_.mmproj_path.empty() && engine_.vision_ready();
    }

    bool prepare_multimodal(const q4::server::GenRequest& req,
                            q4::server::MultimodalPrep& out, std::string& err) {
        out = q4::server::MultimodalPrep{};
        if (req.image_refs.empty()) {
            out.expanded_tokens = req.prompt_tokens;
            out.prefix_key = req.prompt_tokens;
            err.clear();
            return true;
        }
        if (!vision_ready()) {
            err = "image input requires --mmproj <path> (Pixtral vision encoder not configured)";
            return false;
        }
        std::vector<int> image_positions;
        for (size_t i = 0; i < req.prompt_tokens.size(); ++i) {
            if (req.prompt_tokens[i] == kM5TokenImg)
                image_positions.push_back(int(i));
        }
        if (image_positions.size() != req.image_refs.size()) {
            err = "image prompt expansion: placeholder count does not match image parts";
            return false;
        }
        auto payload = std::make_shared<M5BackendPayload>();
        if (!engine_.encode_images(req.image_refs, payload->image_embs,
                                   payload->image_keys, payload->vis, err))
            return false;
        if (payload->image_embs.size() != req.image_refs.size() ||
            payload->image_keys.size() != req.image_refs.size()) {
            err = "image encode output count mismatch";
            return false;
        }
        std::vector<const M5ImageEmbedding*> embs_raw;
        embs_raw.reserve(payload->image_embs.size());
        for (const auto& e : payload->image_embs) embs_raw.push_back(e.get());
        std::vector<uint32_t> expanded;
        if (!M5VisionEncoder::expand_image_tokens(
                req.prompt_tokens, embs_raw, expanded, payload->mm_spans, err,
                &image_positions)) {
            err = "image prompt expansion: " + err;
            return false;
        }
        for (size_t ii = 0; ii < payload->mm_spans.size(); ++ii) {
            const std::string& hx = payload->image_keys[ii];
            if (hx.size() < 64) {
                err = "image key hash truncated";
                return false;
            }
            uint32_t hw[8] = {};
            auto hv = [](char c) -> uint32_t {
                return (c >= '0' && c <= '9') ? uint32_t(c - '0')
                     : (c >= 'a' && c <= 'f') ? uint32_t(c - 'a' + 10)
                                              : 0u;
            };
            for (int w = 0; w < 8; ++w) {
                uint32_t v = 0;
                for (int k = 0; k < 4; ++k)
                    v = (v << 4) | hv(hx[size_t(w * 4 + k)]);
                hw[w] = v;
            }
            const M5MmSpan& sp = payload->mm_spans[ii];
            for (int k = 0; k < sp.count; ++k) {
                uint32_t x = hw[0] ^ (uint32_t(k + 1) * 0x9E3779B9u);
                x ^= (hw[1] + 0x7F4A7C15u + (x << 6) + (x >> 2));
                x ^= hw[size_t(2 + (k & 3))];
                x *= 0x85EBCA6Bu;
                x ^= x >> 13;
                x *= 0xC2B2AE35u;
                x ^= x >> 16;
                expanded[size_t(sp.start + k)] = 0x80000000u | x;
            }
        }
        const int hi = int(req.image_refs.size());
        if (hi > 0) {
            const auto& v = payload->vis;
            std::fprintf(stderr,
                         "[m5-server] multimodal request: prompt_tokens=%zu "
                         "images=%d image_rows=%d image_slots=%d cache_hits=%d "
                         "cache_misses=%d total_ms=%.1f\n",
                         expanded.size(), v.images, v.rows, v.slots, v.cache_hits,
                         v.cache_misses, v.total_ms);
            std::fflush(stderr);
        }
        out.expanded_tokens = std::move(expanded);
        out.prefix_key = out.expanded_tokens;
        out.image_count = hi;
        out.image_tokens = payload->vis.slots;
        out.vision_s = payload->vis.total_ms * 1e-3;
        out.vision_all_hit = payload->vis.images > 0 && payload->vis.cache_misses == 0;
        out.vision_cache_hit = out.vision_all_hit;
        out.payload = payload;
        err.clear();
        return true;
    }

    void fill_metrics(const GenResult& gr, int prompt_n,
                      const M5BackendPayload* vp,
                      q4::server::GenerationMetrics& out) const {
        const auto& tm = gr.timings;
        const double prefill_s = tm.prefill_compute_s + tm.state_copy_s +
                                 tm.cache_prep_s + tm.observe_s + tm.engine_init_s;
        const double decode_s = tm.decode_s > 1e-9 ? tm.decode_s : 1e-9;
        out = q4::server::GenerationMetrics{};
        out.prompt_tokens = prompt_n;
        out.gen_tokens = int(gr.generated.size());
        out.prefill_s = prefill_s;
        out.prefill_tok_s =
            prefill_s > 1e-9 ? double(gr.suffix_tokens) / prefill_s : 0.0;
        out.effective_prefill_tok_s =
            prefill_s > 1e-9 ? double(prompt_n) / prefill_s : 0.0;
        out.ttft_s = tm.ttft_s;
        out.decode_s = decode_s;
        out.decode_tok_s = double(gr.generated.size()) / decode_s;
        out.decode_ms_per_tok =
            gr.generated.empty()
                ? 0.0
                : decode_s * 1000.0 / double(gr.generated.size());
        out.spec_active = tm.spec_active;
        out.spec_accept_rate =
            tm.spec_drafts ? double(tm.spec_accepted) / double(tm.spec_drafts)
                           : 0.0;
        out.prefix_hit = gr.prefix_hit;
        out.prefix_hit_tokens = gr.cached_tokens;
        out.cached_tokens = gr.cached_tokens;
        out.prefix_hit_pct =
            prompt_n > 0 ? 100.0 * double(gr.cached_tokens) / double(prompt_n) : 0.0;
        out.prefill_mode = gr.prefill_mode.empty() ? "cold" : gr.prefill_mode;
        out.stopped_on_eos = gr.stopped_eos;
        out.hit_max_tokens = gr.hit_length;
        out.cancelled = false;
        out.spec_rounds = tm.spec_rounds;
        out.spec_suffix_rounds = tm.spec_suffix_rounds;
        out.spec_dflash_rounds = tm.spec_suffix_rounds;
        out.spec_hybrid_rounds = 0;
        out.spec_proposed = tm.spec_drafts;
        out.spec_accepted = tm.spec_accepted;
        out.spec_verify_tokens = tm.spec_forwards;
        out.spec_mean_accepted_len =
            tm.spec_rounds ? double(tm.spec_accepted) / double(tm.spec_rounds) : 0.0;
        out.spec_draft_ms = tm.draft_s * 1000.0;
        out.spec_verify_ms = tm.verify_s * 1000.0;
        out.spec_commit_ms = 0.0;
        if (vp) {
            out.vision_s = vp->vis.total_ms * 1e-3;
            out.vision_cache_hit =
                vp->vis.images > 0 && vp->vis.cache_misses == 0;
            out.vision_tokens = vp->vis.slots;
        }
        out.domain = m5_domain_name(gr.domain);
        out.domain_id = gr.domain;
        out.cache_hit_rate = gr.cache_hit_rate;
        out.promote_swaps = gr.timings.promote_swaps;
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
        std::vector<uint32_t> prompt;
        std::vector<M5MmSpan> mm_spans;
        const M5BackendPayload* vp = nullptr;
        if (req.multimodal != nullptr) {
            prompt = req.multimodal->expanded_tokens;
            vp = static_cast<const M5BackendPayload*>(req.multimodal->payload.get());
            if (vp) mm_spans = vp->mm_spans;
        } else {
            prompt = req.prompt_tokens;
        }
        if (prompt.empty()) {
            err = "empty prompt";
            return false;
        }
        if (opts_.server_log_prompt) {
            std::fprintf(stderr, "[m5-server] prompt_n=%zu prompt_tokens=",
                         prompt.size());
            for (size_t i = 0; i < prompt.size(); ++i)
                std::fprintf(stderr, "%s%u", i ? "," : "", prompt[i]);
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
        m5::M5SamplingParams sp;
        sp.temperature = req.temperature;
        sp.top_p = req.top_p;
        sp.top_k = req.top_k;
        sp.presence_penalty = req.presence_penalty;
        sp.frequency_penalty = req.frequency_penalty;
        sp.repetition_penalty = req.repetition_penalty;
        sp.seed = req.seed;
        sp.stop = req.stop_strings;
        bool client_cancel = false;
        const double t_req0 = now_s();
        GenResult gr;
        bool ok = false;
#ifdef CITRUS_ENABLE_TEST_HOOKS
        const Json* scripted = nullptr;
        if (opts_.enable_test_hook && req.raw_request_body) {
            scripted = req.raw_request_body->find("m5_test_scripted_text");
        }
        if (scripted && scripted->is_string()) {
            const std::vector<uint32_t> scripted_ids =
                engine_.tokenizer().tokenize(scripted->s, false, true, false);
            gr.generated.reserve(scripted_ids.size() + 1);
            gr.timings.prefill_compute_s = 0.002;
            gr.timings.decode_s = 0.002;
            for (uint32_t sid : scripted_ids) {
                gr.generated.push_back(sid);
                if (cb.on_token && !cb.on_token(sid, 0)) break;
                if (cb.on_round_flush) cb.on_round_flush();
            }
            const uint32_t eos = engine_.tokenizer().eos_id();
            gr.generated.push_back(eos);
            if (cb.on_token) cb.on_token(eos, 0);
            gr.stopped_eos = true;
            gr.suffix_tokens = int(prompt.size());
            gr.prefill_mode = "test_scripted";
            gr.domain = 3;
            gr.prefix_hit = false;
            gr.cached_tokens = 0;
            ok = true;
        } else
#endif
        {
            auto engine_on_token = [&](uint32_t tok) -> bool {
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
            std::function<bool()> cancel_cb = [&]() -> bool {
                if (cb.is_cancelled && cb.is_cancelled()) {
                    client_cancel = true;
                    return true;
                }
                return false;
            };
            ok = engine_.generate(prompt, req.max_tokens, sp, engine_on_token, gr,
                                  stats_, mm_spans, &cancel_cb);
            if (gr.cancelled && !client_cancel) gr.cancelled = false;
        }
        if (cb.is_cancelled && cb.is_cancelled()) client_cancel = true;
        if (!ok) {
            out = q4::server::GenerationMetrics{};
            if (client_cancel || gr.cancelled) {
                stats_.requests_total.fetch_add(1);
                stats_.cancelled_total.fetch_add(1);
                out.cancelled = true;
                err = "cancelled";
                return false;
            }
            err = gr.error.empty() ? "generation failed" : gr.error;
            return false;
        }
        if (client_cancel || gr.cancelled) {
            stats_.requests_total.fetch_add(1);
            stats_.cancelled_total.fetch_add(1);
            out = q4::server::GenerationMetrics{};
            out.cancelled = true;
            err = "cancelled";
            return false;
        }
        fill_metrics(gr, int(prompt.size()), vp, out);
        const double wall_s = now_s() - t_req0;
        stats_.requests_total.fetch_add(1);
        if (out.decode_tok_s > 0.0 && std::isfinite(out.decode_tok_s)) {
            stats_.last_decode_tps.store(out.decode_tok_s);
            std::lock_guard<std::mutex> lk(stats_.mu);
            stats_.tps_history.push_back(out.decode_tok_s);
            if (stats_.tps_history.size() > 32)
                stats_.tps_history.erase(stats_.tps_history.begin());
        }
        stats_.last_prefill_tps.store(out.prefill_tok_s);
        stats_.last_effective_prefill_tps.store(out.effective_prefill_tok_s);
        stats_.last_spec_accept_rate.store(out.spec_accept_rate);
        if (opts_.server_log_tokens) {
            std::fprintf(stderr, "[m5-server] tokens=");
            for (size_t i = 0; i < gr.generated.size(); ++i)
                std::fprintf(stderr, "%s%u", i ? "," : "", gr.generated[i]);
            std::fprintf(stderr, "\n");
            std::fflush(stderr);
        }
        {
            std::lock_guard<std::mutex> lk(telem_mu_);
            last_gr_ = std::move(gr);
            last_prompt_n_ = int(prompt.size());
            last_vis_ = vp ? vp->vis : VisionEncodeInfo{};
            last_wall_s_ = wall_s;
            last_valid_ = true;
        }
        err.clear();
        return true;
    }

    Json build_timings_extra() const {
        Json j = Json::object();
        std::lock_guard<std::mutex> lk(telem_mu_);
        if (!last_valid_) return j;
        const GenResult& gr = last_gr_;
        const auto& tm = gr.timings;
        const int prompt_n = last_prompt_n_;
        const VisionEncodeInfo& vis = last_vis_;
        const double prefill_s = tm.prefill_compute_s + tm.state_copy_s +
                                 tm.cache_prep_s + tm.observe_s + tm.engine_init_s;
        const double prefill_ms = prefill_s * 1e3;
        const double decode_s = tm.decode_s > 1e-9 ? tm.decode_s : 1e-9;
        const double decode_tps = double(gr.generated.size()) / decode_s;
        const double prefill_tps =
            prefill_ms > 1e-3 ? double(gr.suffix_tokens) / (prefill_ms * 1e-3) : 0.0;
        const double effective_prefill_tps =
            prefill_ms > 1e-3 ? double(prompt_n) / (prefill_ms * 1e-3) : 0.0;
        size_t completion_tokens = 0;
        const uint32_t eos = engine_.tokenizer().eos_id();
        for (uint32_t t : gr.generated) {
            if (t == eos || t == 0 || t == 1 || t == 11) continue;
            ++completion_tokens;
        }
        const double wall_tps =
            last_wall_s_ > 1e-9 ? double(completion_tokens) / last_wall_s_ : 0.0;
        j.set("prompt_tokens", Json::integer(prompt_n));
        j.set("cached_tokens", Json::integer(gr.cached_tokens));
        j.set("suffix_tokens", Json::integer(gr.suffix_tokens));
        j.set("prompt_per_second", Json::number(prefill_tps));
        j.set("prefill_tok_s", Json::number(prefill_tps));
        j.set("effective_prefill_tok_s", Json::number(effective_prefill_tps));
        j.set("predicted_n", Json::integer(int64_t(gr.generated.size())));
        j.set("predicted_ms", Json::number(decode_s * 1e3));
        j.set("predicted_per_second", Json::number(decode_tps));
        j.set("spec_active", Json::boolean(tm.spec_active));
        j.set("spec_rounds", Json::integer(int64_t(tm.spec_rounds)));
        j.set("spec_forwards", Json::integer(int64_t(tm.spec_forwards)));
        j.set("spec_plain_fallbacks",
              Json::integer(int64_t(tm.spec_plain_fallbacks)));
        j.set("spec_drafts", Json::integer(int64_t(tm.spec_drafts)));
        j.set("spec_accepted", Json::integer(int64_t(tm.spec_accepted)));
        j.set("spec_accept_rate",
              Json::number(tm.spec_drafts
                               ? double(tm.spec_accepted) / double(tm.spec_drafts)
                               : 0.0));
        j.set("suffix_drafts", Json::integer(int64_t(tm.spec_suffix_drafts)));
        j.set("suffix_accepted", Json::integer(int64_t(tm.spec_suffix_accepted)));
        j.set("suffix_accept_rate",
              Json::number(tm.spec_suffix_drafts
                               ? double(tm.spec_suffix_accepted) /
                                     double(tm.spec_suffix_drafts)
                               : 0.0));
        j.set("suffix_proposals",
              Json::integer(int64_t(tm.spec_suffix_proposals)));
        j.set("suffix_rounds", Json::integer(int64_t(tm.spec_suffix_rounds)));
        j.set("suffix_ext_tokens",
              Json::integer(int64_t(tm.spec_suffix_ext_tokens)));
        j.set("queue_ms", Json::number(tm.queue_s * 1e3));
        j.set("engine_init_ms", Json::number(tm.engine_init_s * 1e3));
        j.set("cache_prep_ms", Json::number(tm.cache_prep_s * 1e3));
        j.set("observe_ms", Json::number(tm.observe_s * 1e3));
        j.set("state_copy_ms", Json::number(tm.state_copy_s * 1e3));
        j.set("decode_anchor_copy_ms",
              Json::number(tm.decode_anchor_copy_s * 1e3));
        j.set("promote_ms", Json::number(tm.promote_s * 1e3));
        j.set("promote_swaps", Json::integer(int64_t(tm.promote_swaps)));
        j.set("domain", Json::integer(int64_t(gr.domain)));
        j.set("domain_cos", Json::number(gr.domain_cos));
        j.set("hot_slots", Json::integer(int64_t(gr.hot_slots)));
        j.set("tail_tokens", Json::integer(int64_t(gr.tail_tokens)));
        j.set("decode_tps", Json::number(decode_tps));
        j.set("wall_tps", Json::number(wall_tps));
        j.set("draft_ms", Json::number(tm.draft_s * 1e3));
        j.set("verify_ms", Json::number(tm.verify_s * 1e3));
        j.set("plain_ms", Json::number(tm.plain_s * 1e3));
        j.set("spec_observe_ms", Json::number(tm.spec_observe_s * 1e3));
        j.set("spec_conf_discarded",
              Json::integer(int64_t(tm.spec_conf_discarded)));
        j.set("prefill_compute_ms", Json::number(tm.prefill_compute_s * 1e3));
        if (vis.images > 0) {
            j.set("images", Json::integer(vis.images));
            j.set("image_rows", Json::integer(vis.rows));
            j.set("image_tokens", Json::integer(vis.slots));
            j.set("vision_decode_ms", Json::number(vis.decode_ms));
            j.set("vision_encode_ms", Json::number(vis.encode_ms));
            j.set("vision_preprocess_ms", Json::number(vis.preprocess_ms));
            j.set("vision_cuda_ms", Json::number(vis.cuda_ms));
            j.set("vision_total_ms", Json::number(vis.total_ms));
            j.set("vision_peak_mib",
                  Json::number(double(vis.peak_device_bytes) / (1024.0 * 1024.0)));
            j.set("vision_vram_delta_bytes",
                  Json::integer(int64_t(vis.vram_delta_bytes)));
            j.set("vision_cache_hits", Json::integer(vis.cache_hits));
            j.set("vision_cache_misses", Json::integer(vis.cache_misses));
            j.set("vision_cache_hit",
                  Json::boolean(vis.images > 0 && vis.cache_misses == 0));
        }
        return j;
    }

    M5BackendOptions opts_;
    ServerStats stats_;
    M5Engine engine_;
    M5ChatProtocolImpl protocol_;
    bool initialized_ = false;
    mutable std::mutex telem_mu_;
    GenResult last_gr_;
    int last_prompt_n_ = 0;
    VisionEncodeInfo last_vis_;
    double last_wall_s_ = 0.0;
    bool last_valid_ = false;
};

// ---------------------------------------------------------------------------
// Public backend facade
// ---------------------------------------------------------------------------
M5GenerationBackend::M5GenerationBackend(M5BackendOptions opts)
    : impl_(std::make_unique<Impl>(std::move(opts))) {}

M5GenerationBackend::~M5GenerationBackend() = default;

bool M5GenerationBackend::init(std::string& err) { return impl_->init(err); }

bool M5GenerationBackend::is_ready(std::string* err) const {
    if (!impl_->initialized_) {
        if (err) *err = "engine not initialized";
        return false;
    }
    return true;
}

void M5GenerationBackend::reset_sequence() {}

std::string M5GenerationBackend::model_name() const { return impl_->opts_.display_model; }
int M5GenerationBackend::max_seq_len() const { return impl_->opts_.max_ctx; }
int M5GenerationBackend::vocab_size() const { return 262144; }
std::string M5GenerationBackend::drafter_label() const {
    return impl_->initialized_ ? impl_->engine_.drafter_label() : std::string("none");
}

q4::server::BackendCapabilities M5GenerationBackend::capabilities() const {
    q4::server::BackendCapabilities caps;
    caps.family_id = "mistral5";
    caps.is_moe = true;
    caps.supports_prefix_cache = true;
    caps.supports_session_snapshots = true;
    caps.supports_vision = impl_->vision_ready();
    caps.drafter_label = drafter_label();
    caps.config_hash = impl_->opts_.config_hash;
    caps.server_version = std::string();
    caps.reports_prefix_stats = true;
    return caps;
}

q4::server::BackendStatsSnapshot M5GenerationBackend::stats_snapshot() const {
    q4::server::BackendStatsSnapshot snap;
    const ServerStats& st = impl_->stats_;
    snap.is_moe = true;
    snap.hot_experts = st.hot_experts.load();
    snap.total_experts = impl_->initialized_ ? impl_->engine_.total_experts() : 0;
    snap.prompt_ends_used = st.prompt_ends_used.load();
    snap.prompt_ends_max = st.prompt_ends_max.load();
    snap.prefix_hits = st.prefix_hits.load();
    snap.prefix_misses = st.prefix_misses.load();
    snap.anchors_used = st.anchors_used.load();
    snap.anchors_max = st.anchors_max.load();
    snap.saved_prefill_tokens = st.saved_prefill_tokens.load();
    snap.snapshots_used = st.snapshots_used.load();
    snap.snapshots_max = st.snapshots_max.load();
    snap.snapshot_bytes = st.snapshot_bytes.load();
    snap.expert_hit_rate = st.hit_rate.load();
    snap.expert_cache_bytes = st.cache_bytes.load();
    return snap;
}

const q4::server::ChatDialect& M5GenerationBackend::chat_dialect() const {
    return q4::server::mistral5_chat_dialect();
}

const q4::server::IChatProtocol* M5GenerationBackend::chat_protocol() const {
    return &impl_->protocol_;
}

std::string M5GenerationBackend::engine_label() const { return "m5"; }
std::string M5GenerationBackend::server_version() const { return std::string(); }

q4::server::Json M5GenerationBackend::health_extra() const {
    Json j = Json::object();
    j.set("engine", Json::str("m5"));
    j.set("model_path", Json::str(impl_->opts_.model_path));
    j.set("kv_mode", Json::str(kv_mode_name(impl_->opts_.kv_mode)));
    j.set("drafter", Json::str(drafter_label()));
    j.set("vision", Json::boolean(impl_->vision_ready()));
    j.set("vision_mode",
          Json::str(impl_->vision_ready() ? "dynamic" : "disabled"));
    return j;
}

q4::server::Json M5GenerationBackend::stats_extra() const {
    Json j = Json::object();
    const ServerStats& st = impl_->stats_;
    j.set("model_path", Json::str(impl_->opts_.model_path));
    j.set("kv_mode", Json::str(kv_mode_name(impl_->opts_.kv_mode)));
    j.set("vision", Json::boolean(impl_->vision_ready()));
    j.set("vision_mode",
          Json::str(impl_->vision_ready() ? "dynamic" : "disabled"));
    {
        Json dr = Json::object();
        dr.set("label", Json::str(drafter_label()));
        dr.set("mtp", Json::boolean(impl_->opts_.use_mtp));
        dr.set("draft_tokens", Json::integer(impl_->opts_.draft_tokens));
        j.set("drafter", std::move(dr));
    }
    {
        Json reqj = Json::object();
        reqj.set("admitted", Json::integer(int64_t(st.requests_admitted.load())));
        reqj.set("prefilling", Json::integer(int64_t(st.prefilling.load())));
        reqj.set("running", Json::integer(int64_t(st.running.load())));
        reqj.set("waiting", Json::integer(int64_t(st.waiting.load())));
        reqj.set("peak_admitted", Json::integer(int64_t(st.peak_admitted.load())));
        j.set("requests", std::move(reqj));
    }
    {
        Json tokj = Json::object();
        tokj.set("committed_decode",
                 Json::integer(int64_t(st.committed_decode.load())));
        tokj.set("computed_prefill",
                 Json::integer(int64_t(st.computed_prefill.load())));
        j.set("tokens", std::move(tokj));
    }
    {
        Json tp = Json::object();
        tp.set("decode", Json::number(st.last_decode_tps.load()));
        tp.set("prefill", Json::number(st.last_prefill_tps.load()));
        tp.set("effective_prefill",
               Json::number(st.last_effective_prefill_tps.load()));
        j.set("throughput_tokens_per_second", std::move(tp));
    }
    {
        Json ctr = Json::object();
        ctr.set("committed_decode_tokens",
                Json::integer(int64_t(st.committed_decode.load())));
        ctr.set("computed_prefill_tokens",
                Json::integer(int64_t(st.computed_prefill.load())));
        ctr.set("decode_rounds", Json::integer(int64_t(st.decode_rounds.load())));
        ctr.set("requests_total", Json::integer(int64_t(st.requests_total.load())));
        ctr.set("cancelled_total", Json::integer(int64_t(st.cancelled_total.load())));
        j.set("counters", std::move(ctr));
    }
    return j;
}

q4::server::Json M5GenerationBackend::request_timings_extra(
    const q4::server::GenerationMetrics& gm) const {
    (void)gm;
    return impl_->build_timings_extra();
}

bool M5GenerationBackend::prepare_multimodal(const q4::server::GenRequest& req,
                                             q4::server::MultimodalPrep& out,
                                             std::string& err) {
    return impl_->prepare_multimodal(req, out, err);
}

q4::server::VisionCacheStats M5GenerationBackend::vision_cache_stats() const {
    q4::server::VisionCacheStats out;
    if (!impl_->initialized_) return out;
    const VisionCacheStats vcs = impl_->engine_.vision_cache_stats();
    out.hits = vcs.hits;
    out.misses = vcs.misses;
    out.evictions = vcs.evictions;
    out.entries = vcs.entries;
    out.bytes = vcs.bytes;
    out.max_entries = vcs.max_entries;
    out.max_bytes = vcs.max_bytes;
    return out;
}

bool M5GenerationBackend::generate(const q4::server::GenRequest& req,
                                   const q4::server::GenCallbacks& cb,
                                   q4::server::GenerationMetrics& out,
                                   std::string& err) {
    return impl_->generate(req, cb, out, err);
}

bool M5GenerationBackend::is_client_error(const std::string& err) const {
    return err.rfind("image input requires", 0) == 0 ||
           err.rfind("image decode (", 0) == 0 ||
           err.rfind("image encode (", 0) == 0 ||
           err.rfind("vision encode (", 0) == 0 ||
           err.rfind("image prompt expansion:", 0) == 0 ||
           err.rfind("vision embedding shape mismatch", 0) == 0 ||
           err.rfind("image key hash truncated", 0) == 0 ||
           err.rfind("image encode output count mismatch", 0) == 0 ||
           err.rfind("chat template error:", 0) == 0 ||
           err.rfind("chat template produced empty prompt", 0) == 0 ||
           err.rfind("prompt exceeds context window", 0) == 0 ||
           err.rfind("prompt exceeds max_ctx", 0) == 0 ||
           err.rfind("no room for generation in context window", 0) == 0 ||
           err.rfind("invalid multimodal embedding span", 0) == 0 ||
           err.rfind("empty prompt", 0) == 0;
}

std::string M5GenerationBackend::client_error_type(const std::string& err) const {
    if (err.rfind("image input requires", 0) == 0) return "unsupported_content";
    if (err.rfind("prompt exceeds context window", 0) == 0 ||
        err.rfind("no room for generation in context window", 0) == 0)
        return "context_length_exceeded";
    return "invalid_request_error";
}

bool M5GenerationBackend::requires_auth(std::string_view path) const {
    // Preserve Mistral 5 live contract: /health, /stats and /v1/stats stay
    // public; every other route requires the Bearer key when configured.
    return !(path == "/health" || path == "/stats" || path == "/v1/stats");
}

// ---------------------------------------------------------------------------
// M5TokenizerAdapter (request-boundary ITokenizer contract)
// ---------------------------------------------------------------------------
M5TokenizerAdapter::M5TokenizerAdapter(const M5TekkenTokenizer& tokenizer)
    : tok_(&tokenizer) {}

std::vector<int32_t> M5TokenizerAdapter::encode(std::string_view text,
                                                bool add_special) const {
    const std::vector<uint32_t> ids =
        tok_->tokenize(std::string(text), add_special, true, true);
    std::vector<int32_t> out;
    out.reserve(ids.size());
    for (uint32_t id : ids) out.push_back(static_cast<int32_t>(id));
    return out;
}

std::string M5TokenizerAdapter::decode(const std::vector<int32_t>& ids,
                                       bool skip_special) const {
    std::vector<uint32_t> raw;
    raw.reserve(ids.size());
    for (int32_t id : ids) {
        if (id < 0) continue;
        raw.push_back(static_cast<uint32_t>(id));
    }
    return tok_->detokenize(raw, !skip_special, true);
}

std::string M5TokenizerAdapter::decode_piece(int32_t id) const {
    if (id < 0) return std::string();
    std::string out;
    if (!tok_->token_bytes(static_cast<uint32_t>(id), out)) return std::string();
    return out;
}

int32_t M5TokenizerAdapter::vocab_size() const {
    return static_cast<int32_t>(tok_->vocab_size());
}

int32_t M5TokenizerAdapter::eos_token_id() const {
    return static_cast<int32_t>(tok_->eos_id());
}

bool M5TokenizerAdapter::is_stop_token(int32_t id) const {
    return id == static_cast<int32_t>(tok_->eos_id()) || id == 0 || id == 1 ||
           id == 11;
}

std::string_view M5TokenizerAdapter::name() const { return "mistral5"; }

}  // namespace m5
