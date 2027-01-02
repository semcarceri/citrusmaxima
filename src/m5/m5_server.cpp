// CitrusMaxima Mistral 5 Nano (NemoChonk IQ3_S) OpenAI-compatible server.
//
// Endpoints:
//   POST /v1/chat/completions   (streaming SSE + non-streaming JSON)
//   POST /v1/completions        (raw prompt / raw token-id array)
//   GET  /v1/models
//   GET  /health
//   GET  /stats, /v1/stats      (server counters for OpenCode plugin)
//
// Exact default path: M5Prefill fast prefill module (canonical kv state), full
// G1 host-down sidecar, two-stream routed-MoE overlap, MTP adaptive K3 p0.5 Q4
// draft head, deterministic hot cache. Short prompts <= --batch-prefill-max use
// the resident M5Gpu batch-prefill path (identical to the final22 CLI path).
// Unified lifecycle: M5Gpu + M5Mtp stay resident across requests; prefix-state
// anchors (GDP/conv/MTP + exact route counts + valid KV length) restore exact
// state and prefill only the suffix. Greedy decoding (temperature <= 0 or
// omitted) keeps the bit-exact argmax path; temperature > 0 uses lossless
// exact stochastic sampling + Leviathan/Chen rejection with MTP.

#include "m5/m5_gpu.h"
#include "m5/m5_model.h"
#include "m5/m5_mtp.h"
#include "m5/m5_suffix.h"
#include "m5/m5_prefill.h"
#include "m5/m5_sampler.h"
#include "m5/m5_tokenizer.h"
#include "m5/m5_vision.h"
#include "common/http_security.h"
#include "vision/image_io.h"
#include "server/json_util.h"
#include "server/sha256.h"

#include <cuda_runtime.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>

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
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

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

// Non-blocking client disconnect probe: an aborted HTTP client (Ctrl+C, killed
// subagent) closes its socket; poll + MSG_PEEK EOF detects it without consuming
// request bytes. Returns true only when the peer is definitively gone.
bool socket_peer_closed(int fd) {
    if (fd < 0) return true;
    pollfd p{};
    p.fd = fd;
    p.events = POLLIN | POLLERR | POLLHUP;
    const int pr = ::poll(&p, 1, 0);
    if (pr < 0) return false;
    if (pr == 0) return false;
    if (p.revents & (POLLERR | POLLNVAL)) return true;
    if (p.revents & (POLLIN | POLLHUP)) {
        char c = 0;
        const ssize_t n = ::recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)
            return true;
    }
    return false;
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
// Streaming stop-sequence filter with full holdback of partial prefixes.
// ---------------------------------------------------------------------------
class StopStringFilter {
public:
    explicit StopStringFilter(std::vector<std::string> stops) : stops_(std::move(stops)) {
        stops_.erase(std::remove_if(stops_.begin(), stops_.end(),
                                    [](const std::string& s) { return s.empty(); }),
                     stops_.end());
        for (const auto& s : stops_) max_len_ = std::max(max_len_, s.size());
    }
    bool active() const { return !stops_.empty(); }
    bool stopped() const { return stopped_; }
    std::string feed(const std::string& text) {
        if (stopped_) return {};
        if (stops_.empty()) return text;
        buf_ += text;
        return drain(false);
    }
    std::string finish() {
        if (stopped_) return {};
        if (stops_.empty()) {
            std::string out = std::move(buf_);
            buf_.clear();
            return out;
        }
        return drain(true);
    }

private:
    std::string drain(bool flush) {
        if (stops_.empty()) { std::string o = std::move(buf_); buf_.clear(); return o; }
        // Earliest stop occurrence in the buffer.
        size_t best_pos = std::string::npos;
        for (const auto& s : stops_) {
            size_t p = buf_.find(s);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos))
                best_pos = p;
        }
        if (best_pos != std::string::npos) {
            std::string out = buf_.substr(0, best_pos);
            buf_.clear();
            stopped_ = true;
            return out;
        }
        size_t hold = 0;
        if (!flush) {
            for (const auto& s : stops_) {
                const size_t maxk = std::min(buf_.size(), s.size() - 1);
                for (size_t k = maxk; k > 0; --k) {
                    if (buf_.compare(buf_.size() - k, k, s, 0, k) == 0) {
                        hold = std::max(hold, k);
                        break;
                    }
                }
            }
        }
        const size_t emit = buf_.size() - hold;
        std::string out = buf_.substr(0, emit);
        buf_.erase(0, emit);
        return out;
    }
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    std::string buf_;
    bool stopped_ = false;
};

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

// ---------------------------------------------------------------------------
// Engine: persistent M5Prefill (pinned host experts) + resident decode engine
// + exact prefix-state anchor cache.
// ---------------------------------------------------------------------------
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
        // Server-only prefill tuning: the higher AVX-512 CPU-offload budget
        // is worth ~0.1-0.15 s at 8K/16K server prompts. Keep the CLI/library
        // default (0.75) so NLL quality paths stay on the benchmarked
        // numerical configuration.
        if (!std::getenv("M5PF_CPU_SAFETY"))
            setenv("M5PF_CPU_SAFETY", "1.15", 0);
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
        if (const char* mb = std::getenv("M5_PF_MB")) {
            const int v = std::atoi(mb);
            if (v >= 128) po.micro_batch = v;
        }
        po.expert_cache_gb = 0.0;  // all routed experts pinned in host for persistent reuse
        po.pin_experts = true;
        // k8v4rot keeps the prefill module on fp16 KV; the handoff converts
        // fp16 KV/fp32 indexer into the active K8V4/Q8_0 format.
        po.kv_fp16 = (kv_mode_ != 0);
        po.track_tail_routes = true;
        po.cache_dense_pinned = true;  // B4 arena rebuild source (pinned host)
        po.verbose = false;
        po.profile = std::getenv("M5_PF_PROFILE") != nullptr;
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
        max_snapshots_ = 8;
        if (const char* ss = std::getenv("M5_SESSION_SLOTS")) {
            const int v = std::atoi(ss);
            if (v >= 0 && v <= 16) max_snapshots_ = v;
        }
        snap_max_bytes_ = size_t(10) << 30;
        if (const char* sm = std::getenv("M5_SESSION_MAX_GB")) {
            const double v = std::atof(sm);
            if (v >= 0.0) snap_max_bytes_ = size_t(v * double(size_t(1) << 30));
        }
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
        max_prompt_ends_ = 8;
        if (const char* pe = std::getenv("M5_PROMPT_END_SLOTS")) {
            const int v = std::atoi(pe);
            if (v >= 1 && v <= 16) max_prompt_ends_ = v;
        }
        prompt_ends_.assign(size_t(max_prompt_ends_), PromptEndAnchor{});
        // Pre-warm one tiny module prefill (same path as real long requests:
        // dense/GDN/attention/MoE kernels + hidden export) so the first user
        // request does not pay the one-time ~28 s JIT/hoist stall.
        if (!std::getenv("M5_NO_MODULE_WARMUP")) {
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
            if (!std::getenv("M5_NO_VISION_WARMUP")) {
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
        if (!std::getenv("M5_NO_DECODE_WARMUP")) {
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
            if (!std::getenv("M5_NO_DECODE_WARMUP") && decode_warmup_s == 0.0)
                decode_warmup_s = now_s() - dw0;
        }
        // Wave 6B: big-prefill warmup after the decode engine/pool exist.
        // Mirrors one real arena-borrow module request (16K pseudo-random
        // tokens: all 512 experts routed per MoE layer, dense hoist + F1
        // pipeline, TC attention/indexer, heavy+light expert paths, CPU
        // offload, MTP target observe) so the first user request does not pay
        // first-use kernel/module/TLB costs.  All state is reset afterwards
        // (zero route counts, MTP reset, hot cache restored).
        if (!std::getenv("M5_NO_BIG_WARMUP") && gpu_) {
            const double bw0 = now_s();
            try {
                int wn = 16384;
                if (const char* e = std::getenv("M5_BIG_WARMUP_TOKENS")) {
                    const int v = std::atoi(e);
                    if (v >= 4097 && v <= 32768) wn = v;
                }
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
        int mtp_tail_threshold = 2048;
        if (const char* e = std::getenv("M5_MTP_TAIL_THRESHOLD"))
            mtp_tail_threshold = std::atoi(e);
        int mtp_tail_window = 1024;
        if (const char* e = std::getenv("M5_MTP_TAIL_WINDOW")) {
            const int v = std::atoi(e);
            if (v >= 64 && v <= 16384) mtp_tail_window = v;
        }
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
        if (std::getenv("M5_TIMING") && gpu_) gpu_->reset_timings();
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
            bool force_gpu_mm = false;
            if (has_mm) {
                if (const char* e = std::getenv("M5_MM_GPU_BATCH")) {
                    force_gpu_mm = e[0] != '\0' && std::strcmp(e, "0") != 0;
                }
            }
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
                    const char* unpin_env = std::getenv("M5_PROMPT_UNPIN");
                    const bool prompt_unpin =
                        !unpin_env || (std::strcmp(unpin_env, "0") != 0 &&
                                       std::strcmp(unpin_env, "off") != 0);
                    if (prompt_unpin) gpu_->unpin_pool();
                    const char* hm_env = std::getenv("M5_PROMPT_HOSTMISS");
                    const bool prompt_hostmiss =
                        hm_env && hm_env[0] && std::strcmp(hm_env, "0") != 0;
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
                if (const char* mc = std::getenv("M5_MODULE_ANCHOR_CHUNK")) {
                    const int v = std::atoi(mc);
                    if (v >= 8) anchor_cut = v;
                }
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
                    if (std::getenv("M5_TIMING")) {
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
                if (std::getenv("M5_TIMING")) pf_.reset_timings();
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
                    static const bool vram_exp_off = []() {
                        const char* e = std::getenv("M5_PF_VRAM_EXP");
                        return e && (std::strcmp(e, "0") == 0 ||
                                     std::strcmp(e, "off") == 0);
                    }();
                    static const bool adapt_scratch = []() {
                        const char* e = std::getenv("M5PF_ADAPT_SCRATCH");
                        return !(e && (std::strcmp(e, "0") == 0 ||
                                       std::strcmp(e, "off") == 0));
                    }();
                    // Wave 6B: host-expert pre-staging is a net win only when
                    // the prompt's non-expert compute window is long enough to
                    // hide the copy stream. The buffer is sized to the
                    // per-layer prefetch cap (M/105 experts, same rule as
                    // moe_prefetch_layer) × the largest expert slot stride,
                    // capped at M5PF_PREF_MB (default 1024 MiB); this avoids
                    // reserving unused arena at 8K/16K while allowing large
                    // prefetch buffers at 64K/128K/200K.
                    size_t pref_want = []() {
                        const char* e = std::getenv("M5PF_PREF_MB");
                        const int v = e ? std::atoi(e) : 1400;
                        return v > 0 ? (size_t(v) << 20) : size_t(0);
                    }();
                    {
                        const char* e = std::getenv("M5PF_PREF_MIN_TOK");
                        const int v = e ? std::atoi(e) : 4000;
                        if (n < v) pref_want = 0;
                    }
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
                        if (std::getenv("M5_TIMING")) {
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
                if (std::getenv("M5_TIMING")) {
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
                    if (std::getenv("M5_TIMING")) {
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
                bool allow_long_plain = true;
                if (const char* lp = std::getenv("M5_MTP_LONG_PLAIN")) {
                    if (std::strcmp(lp, "0") == 0 || std::strcmp(lp, "off") == 0)
                        allow_long_plain = false;
                }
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
                const bool suffix_debug = std::getenv("M5_SUFFIX_DEBUG") != nullptr;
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
                int mtp_suffix_max = 6;
                if (const char* ms = std::getenv("M5_MTP_SUFFIX")) {
                    if (!ms[0] || std::strcmp(ms, "0") == 0 ||
                        std::strcmp(ms, "off") == 0)
                        mtp_suffix_max = 0;
                    else {
                        const int v = std::atoi(ms);
                        mtp_suffix_max = v > 0 ? std::min(v, 7) : 0;
                    }
                }
                int suffix_domain_mode = 1;  // 1=all (default), 2=codeedit+general,
                                             // 3=codeedit only, 0=off
                if (const char* sd = std::getenv("M5_SUFFIX_DOMAIN")) {
                    if (std::strcmp(sd, "0") == 0 || std::strcmp(sd, "off") == 0)
                        suffix_domain_mode = 0;
                    else if (std::strcmp(sd, "all") == 0 || std::strcmp(sd, "1") == 0)
                        suffix_domain_mode = 1;
                    else if (std::strcmp(sd, "codeedit_general") == 0)
                        suffix_domain_mode = 2;
                    else if (std::strcmp(sd, "codeedit") == 0 || std::strcmp(sd, "3") == 0)
                        suffix_domain_mode = 3;
                    else
                        suffix_domain_mode = 1;
                }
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
            if (const char* th = std::getenv("M5_TURN_HIST")) {
                if (*th && gpu_) {
                    std::vector<uint64_t> hc;
                    gpu_->get_route_counts(hc);
                    std::ofstream hf(th);
                    for (size_t i = 0; i < hc.size(); ++i)
                        if (hc[i])
                            hf << (i / 512) << " " << (i % 512) << " " << hc[i]
                               << "\n";
                }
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
                if (std::getenv("M5_TIMING")) {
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
        const bool timing_dbg = std::getenv("M5_TIMING") != nullptr;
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

// ---------------------------------------------------------------------------
// Minimal HTTP/1.1 server (Connection: close; Content-Length + chunked input;
// chunked SSE output).
// ---------------------------------------------------------------------------
struct HttpRequest {
    std::string method, target, path, query, version;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    std::string header(std::string_view name) const {
        for (const auto& kv : headers) {
            if (kv.first.size() == name.size()) {
                bool eq = true;
                for (size_t i = 0; i < name.size(); ++i) {
                    char a = kv.first[i], b = name[i];
                    if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
                    if (b >= 'A' && b <= 'Z') b = char(b - 'A' + 'a');
                    if (a != b) { eq = false; break; }
                }
                if (eq) return kv.second;
            }
        }
        return {};
    }
    bool has_header(std::string_view name) const {
        for (const auto& kv : headers) {
            if (kv.first.size() != name.size()) continue;
            bool eq = true;
            for (size_t i = 0; i < name.size(); ++i) {
                char a = kv.first[i], b = name[i];
                if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
                if (b >= 'A' && b <= 'Z') b = char(b - 'A' + 'a');
                if (a != b) { eq = false; break; }
            }
            if (eq) return true;
        }
        return false;
    }
};

struct SocketReader {
    int fd = -1;
    std::string buf;
    size_t pos = 0;
    bool recv_more() {
        char tmp[65536];
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, size_t(n));
        return true;
    }
    bool read_line(std::string& line, size_t max_len = 65536) {
        for (;;) {
            size_t p = buf.find("\r\n", pos);
            if (p != std::string::npos) {
                if (p - pos > max_len) return false;
                line.assign(buf, pos, p - pos);
                pos = p + 2;
                return true;
            }
            if (buf.size() - pos > max_len) return false;
            if (!recv_more()) return false;
        }
    }
    bool read_n(size_t n, std::string& out) {
        while (buf.size() - pos < n) {
            if (!recv_more()) return false;
        }
        out.assign(buf, pos, n);
        pos += n;
        return true;
    }
};

struct Conn {
    int fd = -1;
    bool chunked = false;
    bool sse_started = false;
    bool failed = false;
    std::string cors_origin;
    std::string request_origin;

    bool send_all(std::string_view s) {
        if (failed) return false;
        size_t off = 0;
        while (off < s.size()) {
            ssize_t n = ::send(fd, s.data() + off, s.size() - off, MSG_NOSIGNAL);
            if (n <= 0) {
                if (errno == EINTR) continue;
                failed = true;
                return false;
            }
            off += size_t(n);
        }
        return true;
    }
    bool send_json(int status, const Json& body, const std::string& extra_headers = {}) {
        const std::string s = q4::server::dump_json(body);
        const char* reason = status == 200 ? "OK" : status == 400 ? "Bad Request"
                            : status == 401 ? "Unauthorized" : status == 403 ? "Forbidden"
                            : status == 404 ? "Not Found"
                            : status == 405 ? "Method Not Allowed" : status == 500 ? "Internal Server Error"
                            : status == 503 ? "Service Unavailable" : "Error";
        std::string h;
        h += "HTTP/1.1 " + std::to_string(status) + " " + reason + "\r\n";
        h += "Content-Type: application/json\r\n";
        h += "Content-Length: " + std::to_string(s.size()) + "\r\n";
        h += "Connection: close\r\n";
        h += extra_headers;
        q4::http_security::append_cors_headers(h, cors_origin, request_origin, false);
        h += "\r\n";
        return send_all(h) && send_all(s);
    }
    bool send_no_content() {
        std::string h;
        h += "HTTP/1.1 204 No Content\r\n";
        h += "Connection: close\r\n";
        q4::http_security::append_cors_headers(h, cors_origin, request_origin, true);
        h += "\r\n";
        return send_all(h);
    }
    bool start_sse() {
        std::string h;
        h += "HTTP/1.1 200 OK\r\n";
        h += "Content-Type: text/event-stream; charset=utf-8\r\n";
        h += "Cache-Control: no-cache\r\n";
        h += "Connection: close\r\n";
        h += "Transfer-Encoding: chunked\r\n";
        q4::http_security::append_cors_headers(h, cors_origin, request_origin, false);
        h += "\r\n";
        chunked = true;
        sse_started = true;
        return send_all(h);
    }
    bool send_chunk(std::string_view payload) {
        char hdr[32];
        std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
        return send_all(hdr) && send_all(payload) && send_all("\r\n");
    }
    bool send_sse_raw(std::string_view payload) { return chunked ? send_chunk(payload) : send_all(payload); }
    bool send_sse_json(const Json& j) {
        std::string s = "data: ";
        s += q4::server::dump_json(j);
        s += "\n\n";
        return send_sse_raw(s);
    }
    bool end_sse() { return send_all("0\r\n\r\n"); }
};

bool parse_http_request(SocketReader& rd, HttpRequest& req, std::string& err) {
    std::string line;
    if (!rd.read_line(line)) { err = "failed to read request line"; return false; }
    {
        std::istringstream iss(line);
        if (!(iss >> req.method >> req.target >> req.version)) {
            err = "bad request line";
            return false;
        }
    }
    size_t qp = req.target.find('?');
    if (qp == std::string::npos) req.path = req.target;
    else { req.path = req.target.substr(0, qp); req.query = req.target.substr(qp + 1); }
    for (;;) {
        if (!rd.read_line(line)) { err = "failed reading headers"; return false; }
        if (line.empty()) break;
        size_t c = line.find(':');
        if (c == std::string::npos) { err = "bad header"; return false; }
        std::string name = line.substr(0, c);
        std::string val = line.substr(c + 1);
        while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.erase(val.begin());
        req.headers.emplace_back(std::move(name), std::move(val));
    }
    const std::string te = req.header("Transfer-Encoding");
    const std::string cl = req.header("Content-Length");
    if (te.find("chunked") != std::string::npos || te.find("Chunked") != std::string::npos) {
        for (;;) {
            std::string szline;
            if (!rd.read_line(szline)) { err = "failed reading chunk size"; return false; }
            size_t semi = szline.find(';');
            if (semi != std::string::npos) szline.resize(semi);
            unsigned long long sz = 0;
            try { sz = std::stoull(szline, nullptr, 16); } catch (...) { err = "bad chunk size"; return false; }
            if (sz == 0) {
                for (;;) {
                    std::string t;
                    if (!rd.read_line(t)) return false;
                    if (t.empty()) break;
                }
                break;
            }
            if (req.body.size() + sz > (64ull << 20)) { err = "request body too large"; return false; }
            std::string part;
            if (!rd.read_n(size_t(sz), part)) { err = "truncated chunk"; return false; }
            req.body += part;
            std::string crlf;
            if (!rd.read_n(2, crlf)) { err = "missing chunk CRLF"; return false; }
        }
    } else if (!cl.empty()) {
        unsigned long long n = 0;
        try { n = std::stoull(cl); } catch (...) { err = "bad Content-Length"; return false; }
        if (n > (64ull << 20)) { err = "request body too large"; return false; }
        if (n > 0 && !rd.read_n(size_t(n), req.body)) { err = "truncated body"; return false; }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Cached system / GPU telemetry collector (/stats): sampled at most 1x/sec on
// a background thread so live requests pay zero polling overhead.
// ---------------------------------------------------------------------------
struct GpuStatSnapshot {
    bool available = false;
    std::string name;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    double util_pct = 0.0;
    double temp_c = 0.0;
    double power_w = 0.0;
    double power_limit_w = 0.0;
    int pcie_gen = 0;
    int pcie_width = 0;
};

struct SysStatSnapshot {
    double cpu_pct = 0.0;
    bool has_cpu_pct = false;
    std::string cpu_name;
    int cpu_cores = 0;
    int cpu_threads = 0;
    uint64_t ram_used_bytes = 0;
    uint64_t ram_total_bytes = 0;
    double disk_read_mb_s = 0.0;
    double disk_write_mb_s = 0.0;
};

struct CpuStatTimes {
    uint64_t total = 0;
    uint64_t idle = 0;
    bool valid = false;
};

CpuStatTimes read_cpu_stat_times() {
    CpuStatTimes t;
    FILE* f = std::fopen("/proc/stat", "r");
    if (!f) return t;
    char line[512];
    if (std::fgets(line, sizeof(line), f) && std::strncmp(line, "cpu ", 4) == 0) {
        const char* p = line + 4;
        uint64_t vals[8] = {0};
        int n = 0;
        while (n < 8) {
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == '\0' || *p == '\n') break;
            char* end = nullptr;
            const unsigned long long v = std::strtoull(p, &end, 10);
            if (end == p) break;
            vals[n++] = uint64_t(v);
            p = end;
        }
        if (n >= 4) {
            for (int i = 0; i < n; ++i) t.total += vals[i];
            t.idle = vals[3] + (n > 4 ? vals[4] : 0);
            t.valid = true;
        }
    }
    std::fclose(f);
    return t;
}

void read_mem_stat(uint64_t& used, uint64_t& total) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return;
    uint64_t mem_total_kb = 0, mem_avail_kb = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemTotal:", 9) == 0)
            mem_total_kb = std::strtoull(line + 9, nullptr, 10);
        else if (std::strncmp(line, "MemAvailable:", 13) == 0)
            mem_avail_kb = std::strtoull(line + 13, nullptr, 10);
    }
    std::fclose(f);
    total = mem_total_kb * 1024ull;
    used = (mem_total_kb > mem_avail_kb ? mem_total_kb - mem_avail_kb : 0) * 1024ull;
}

struct DiskStatTotals {
    uint64_t read_sectors = 0;
    uint64_t write_sectors = 0;
    bool valid = false;
};

bool is_whole_disk_name(const std::string& n) {
    if (n.rfind("nvme", 0) == 0)
        return n.find('p') == std::string::npos && !n.empty() &&
               n.back() >= '0' && n.back() <= '9';
    if (n.rfind("sd", 0) == 0 || n.rfind("vd", 0) == 0)
        return n.size() == 3 &&
               ((n[2] >= 'a' && n[2] <= 'z') || (n[2] >= 'A' && n[2] <= 'Z'));
    if (n.rfind("xvd", 0) == 0)
        return n.size() == 4 && n[3] >= 'a' && n[3] <= 'z';
    if (n.rfind("mmcblk", 0) == 0) return n.find('p') == std::string::npos;
    return false;
}

DiskStatTotals read_disk_stat_totals() {
    DiskStatTotals t;
    FILE* f = std::fopen("/proc/diskstats", "r");
    if (!f) return t;
    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
        std::istringstream iss(line);
        int major = 0, minor = 0;
        std::string dev;
        if (!(iss >> major >> minor >> dev)) continue;
        if (!is_whole_disk_name(dev)) continue;
        uint64_t v[11] = {0};
        bool ok = true;
        for (int i = 0; i < 11; ++i)
            if (!(iss >> v[i])) { ok = false; break; }
        if (!ok) continue;
        t.read_sectors += v[2];
        t.write_sectors += v[5];
        t.valid = true;
    }
    std::fclose(f);
    return t;
}

bool parse_stat_double(const std::string& s, double& out) {
    const std::string t = trim_ws(s);
    if (t.empty() || t.find("N/A") != std::string::npos) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(t.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

GpuStatSnapshot query_gpu_stat_snapshot() {
    GpuStatSnapshot g;
    static const char* kCmd =
        "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,"
        "temperature.gpu,power.draw,power.limit,pcie.link.gen.max,"
        "pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current "
        "--format=csv,noheader,nounits 2>/dev/null";
    FILE* p = ::popen(kCmd, "r");
    if (!p) return g;
    char line[512];
    const bool got = std::fgets(line, sizeof(line), p) != nullptr;
    ::pclose(p);
    if (!got) return g;
    const std::string s = trim_ws(line);
    std::vector<std::string> f;
    size_t start = 0;
    while (true) {
        const size_t c = s.find(',', start);
        if (c == std::string::npos) {
            f.push_back(trim_ws(s.substr(start)));
            break;
        }
        f.push_back(trim_ws(s.substr(start, c - start)));
        start = c + 1;
    }
    if (f.size() < 7) return g;
    g.available = true;
    g.name = f[0];
    double v = 0.0;
    if (parse_stat_double(f[1], v)) g.vram_used_bytes = uint64_t(v * 1048576.0);
    if (parse_stat_double(f[2], v)) g.vram_total_bytes = uint64_t(v * 1048576.0);
    if (parse_stat_double(f[3], v)) g.util_pct = v;
    if (parse_stat_double(f[4], v)) g.temp_c = v;
    if (parse_stat_double(f[5], v)) g.power_w = v;
    if (parse_stat_double(f[6], v)) g.power_limit_w = v;
    if (f.size() >= 11) {
        double gen_max = 0.0, gen_cur = 0.0, wid_max = 0.0, wid_cur = 0.0;
        parse_stat_double(f[7], gen_max);
        parse_stat_double(f[8], gen_cur);
        parse_stat_double(f[9], wid_max);
        parse_stat_double(f[10], wid_cur);
        g.pcie_gen = int(gen_max > 0.0 ? gen_max : gen_cur);
        g.pcie_width = int(wid_cur > 0.0 ? wid_cur : wid_max);
    }
    return g;
}

class M5SystemCollector {
public:
    M5SystemCollector() { read_static(); }
    ~M5SystemCollector() { stop(); }

    void start() {
        if (running_.load()) return;
        stop_.store(false);
        sample_once();  // first snapshot available immediately after startup
        running_.store(true);
        thread_ = std::thread([this]() { run(); });
    }
    void stop() {
        if (!running_.load()) return;
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            stop_.store(true);
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        running_.store(false);
    }
    void snapshot(GpuStatSnapshot& g, SysStatSnapshot& s) const {
        std::lock_guard<std::mutex> lk(mu_);
        g = gpu_;
        s = sys_;
    }

private:
    void read_static() {
        FILE* f = std::fopen("/proc/cpuinfo", "r");
        int threads = 0, cores = 0;
        std::set<std::pair<int, int>> core_ids;
        if (f) {
            char line[512];
            int phys = -1, core = -1;
            while (std::fgets(line, sizeof(line), f)) {
                if (std::strncmp(line, "processor", 9) == 0) {
                    ++threads;
                    phys = -1;
                    core = -1;
                } else if (std::strncmp(line, "model name", 10) == 0 &&
                           sys_.cpu_name.empty()) {
                    const char* c = std::strchr(line, ':');
                    if (c) sys_.cpu_name = trim_ws(c + 1);
                } else if (std::strncmp(line, "physical id", 11) == 0) {
                    const char* c = std::strchr(line, ':');
                    if (c) phys = std::atoi(c + 1);
                } else if (std::strncmp(line, "core id", 7) == 0) {
                    const char* c = std::strchr(line, ':');
                    if (c) {
                        core = std::atoi(c + 1);
                        core_ids.insert({phys, core});
                    }
                }
            }
            std::fclose(f);
        }
        cores = int(core_ids.size());
        if (cores <= 0) cores = threads;
        sys_.cpu_threads = threads;
        sys_.cpu_cores = cores;
        if (sys_.cpu_name.empty()) sys_.cpu_name = "unknown";
        read_mem_stat(sys_.ram_used_bytes, sys_.ram_total_bytes);
    }

    void sample_once() {
        GpuStatSnapshot g = query_gpu_stat_snapshot();
        const CpuStatTimes cpu_now = read_cpu_stat_times();
        uint64_t ram_used = 0, ram_total = 0;
        read_mem_stat(ram_used, ram_total);
        const DiskStatTotals dk = read_disk_stat_totals();
        const double t_now = now_s();
        double cpu_pct = 0.0;
        bool has_cpu_pct = false;
        if (cpu_now.valid && prev_cpu_.valid && cpu_now.total > prev_cpu_.total) {
            const uint64_t dt = cpu_now.total - prev_cpu_.total;
            const uint64_t di = cpu_now.idle >= prev_cpu_.idle
                                    ? cpu_now.idle - prev_cpu_.idle : 0;
            cpu_pct = 100.0 * double(dt - std::min(dt, di)) / double(dt);
            has_cpu_pct = true;
        }
        double read_mb_s = 0.0, write_mb_s = 0.0;
        if (dk.valid && prev_disk_.valid && prev_disk_t_ > 0.0 && t_now > prev_disk_t_) {
            const double dt = t_now - prev_disk_t_;
            const uint64_t dr = dk.read_sectors >= prev_disk_.read_sectors
                                    ? dk.read_sectors - prev_disk_.read_sectors : 0;
            const uint64_t dw = dk.write_sectors >= prev_disk_.write_sectors
                                    ? dk.write_sectors - prev_disk_.write_sectors : 0;
            read_mb_s = double(dr) * 512.0 / 1048576.0 / dt;
            write_mb_s = double(dw) * 512.0 / 1048576.0 / dt;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (g.available) gpu_ = g;
            sys_.ram_used_bytes = ram_used;
            sys_.ram_total_bytes = ram_total;
            if (has_cpu_pct) {
                sys_.cpu_pct = cpu_pct;
                sys_.has_cpu_pct = true;
            }
            sys_.disk_read_mb_s = read_mb_s;
            sys_.disk_write_mb_s = write_mb_s;
        }
        prev_cpu_ = cpu_now;
        prev_disk_ = dk;
        prev_disk_t_ = t_now;
    }

    void run() {
        while (true) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            if (cv_.wait_for(lk, std::chrono::milliseconds(1000),
                             [this]() { return stop_.load(); }))
                break;
            lk.unlock();
            sample_once();
        }
    }

    mutable std::mutex mu_;
    GpuStatSnapshot gpu_;
    SysStatSnapshot sys_;
    CpuStatTimes prev_cpu_;
    DiskStatTotals prev_disk_;
    double prev_disk_t_ = 0.0;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::mutex cv_mu_;
    std::condition_variable cv_;
};

// ---------------------------------------------------------------------------
// Chat request/response handling
// ---------------------------------------------------------------------------
Json error_json(const std::string& msg, const std::string& type = "invalid_request_error") {
    Json e = Json::object();
    e.set("error", [&]() {
        Json o = Json::object();
        o.set("message", Json::str(msg));
        o.set("type", Json::str(type));
        return o;
    }());
    return e;
}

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

std::string pick_reasoning_effort(const Json& body, std::string& err) {
    std::string eff = "high";
    auto take = [&](const Json* v) -> bool {
        if (!v) return false;
        if (v->is_string()) { eff = v->s; return true; }
        return false;
    };
    bool found = false;
    if (const Json* v = body.find("reasoning_effort")) found = take(v);
    if (!found) if (const Json* v = body.find("reasoningEffort")) found = take(v);
    if (!found) {
        if (const Json* r = body.find("reasoning"); r) {
            if (r->is_string()) { eff = r->s; found = true; }
            else if (r->is_object()) {
                if (const Json* e = r->find("effort")) found = take(e);
            }
        }
    }
    if (!found) {
        if (const Json* k = body.find("chat_template_kwargs"); k && k->is_object()) {
            if (const Json* v = k->find("reasoning_effort")) found = take(v);
        }
    }
    if (eff == "minimal" || eff == "medium" || eff == "xhigh") {
        err = "reasoning_effort must be low, high or max";
        return {};
    }
    if (eff != "low" && eff != "high" && eff != "max") {
        err = "reasoning_effort must be low, high or max";
        return {};
    }
    return eff;
}

bool parse_sampling_params(const Json& body, m5::M5SamplingParams& sp, std::string& err) {
    auto num = [&](const char* key, double& out) -> bool {
        const Json* v = body.find(key);
        if (!v || v->is_null()) return true;
        if (!v->is_number()) { err = std::string(key) + " must be a number"; return false; }
        out = v->as_double(out);
        return true;
    };
    if (!num("temperature", sp.temperature)) return false;
    if (!num("top_p", sp.top_p)) return false;
    if (!num("presence_penalty", sp.presence_penalty)) return false;
    if (!num("frequency_penalty", sp.frequency_penalty)) return false;
    if (!num("repetition_penalty", sp.repetition_penalty)) return false;
    if (const Json* v = body.find("top_k")) {
        if (v && !v->is_null()) {
            if (!v->is_number()) { err = "top_k must be an integer"; return false; }
            sp.top_k = int(v->as_int(0));
        }
    }
    if (const Json* v = body.find("seed")) {
        if (v && !v->is_null()) {
            if (!v->is_number()) { err = "seed must be an integer"; return false; }
            sp.seed = v->as_int(-1);
        }
    }
    if (const Json* st = body.find("stop"); st && !st->is_null()) {
        if (st->is_string()) {
            if (!st->s.empty()) sp.stop.push_back(st->s);
        } else if (st->is_array()) {
            for (const Json& s : st->arr) {
                if (!s.is_string()) { err = "stop must be a string or array of strings"; return false; }
                if (!s.s.empty()) sp.stop.push_back(s.s);
            }
        } else {
            err = "stop must be a string or array of strings";
            return false;
        }
    }
    return true;
}

std::string make_id() {
    static std::atomic<uint64_t> ctr{0};
    char buf[64];
    std::snprintf(buf, sizeof(buf), "chatcmpl-%lld-%llu",
                  (long long)unix_now(), (unsigned long long)ctr.fetch_add(1));
    return buf;
}

std::string json_id_for_tool(size_t i, const std::string& base) {
    return base + "_tc" + std::to_string(i);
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

// Server wrapper owning engine, tokenizer, stats and options.
class M5Server {
public:
    M5Engine engine;
    ServerStats stats;
    M5SystemCollector collector;
    std::string model_id = "nemochonk";
    std::string api_key;
    std::string image_root;
    std::string bind_host = "127.0.0.1";
    std::string cors_origin;
    std::vector<std::string> allowed_hosts;
    int default_max_tokens = 8192;

    void record_request(const std::string& id, const std::string& status,
                        const std::string& finish_reason, const std::string& prefill_mode,
                        const GenResult& gr, double prefill_ms, double prefill_tps,
                        double effective_prefill_tps, double decode_tps, double decode_s,
                        double total_wall_s, int prompt_tokens, int output_tokens,
                        int reasoning_tokens, double spec_accept_rate, bool spec_active) {
        RecentRequestInfo rec;
        rec.time = utc_iso_ms_now();
        rec.status = status;
        rec.prompt = prompt_tokens;
        rec.cached = gr.cached_tokens;
        rec.output = output_tokens;
        rec.decode_tps = decode_tps;
        rec.ttft_s = gr.timings.ttft_s;
        rec.duration_s = total_wall_s;
        rec.domain_id = gr.domain;
        rec.domain = m5_domain_name(gr.domain);
        rec.hit_rate = gr.cache_hit_rate;
        rec.promote_swaps = gr.timings.promote_swaps;
        stats.publish_last(rec);
        stats.publish_tps(decode_tps);
        LastRequestInfo lr;
        lr.valid = true;
        lr.id = id;
        lr.status = status;
        lr.finish_reason = finish_reason;
        lr.prefill_mode = prefill_mode;
        lr.prompt_tokens = prompt_tokens;
        lr.generated_tokens = output_tokens;
        lr.reasoning_tokens = reasoning_tokens;
        lr.cached_tokens = gr.cached_tokens;
        lr.prefill_s = prefill_ms * 1e-3;
        lr.prefill_tok_s = prefill_tps;
        lr.effective_prefill_tok_s = effective_prefill_tps;
        lr.decode_s = decode_s;
        lr.decode_tok_s = decode_tps;
        lr.ttft_s = gr.timings.ttft_s;
        lr.queue_s = gr.timings.queue_s;
        lr.duration_s = total_wall_s;
        lr.spec_active = spec_active;
        lr.spec_accept_rate = spec_accept_rate;
        lr.prefix_hit = gr.prefix_hit;
        lr.prefix_hit_tokens = gr.cached_tokens;
        lr.domain_id = gr.domain;
        lr.domain = m5_domain_name(gr.domain);
        lr.hit_rate = gr.cache_hit_rate;
        lr.promote_swaps = gr.timings.promote_swaps;
        {
            std::lock_guard<std::mutex> lk(stats.mu);
            stats.last = lr;
        }
        stats.requests_total.fetch_add(1);
        if (status == "cancelled") stats.cancelled_total.fetch_add(1);
        stats.last_spec_accept_rate.store(spec_accept_rate);
        stats.last_decode_tps.store(decode_tps);
        stats.last_prefill_tps.store(prefill_tps);
        stats.last_effective_prefill_tps.store(effective_prefill_tps);
    }

    Json stats_json() const {
        GpuStatSnapshot g;
        SysStatSnapshot sy;
        collector.snapshot(g, sy);
        const double uptime = now_s() - stats.started_at;
        Json root = Json::object();
        root.set("object", Json::str("citrusmaxima.stats"));
        root.set("status", Json::str("ok"));
        root.set("engine", Json::str("m5"));
        root.set("model", Json::str("NemoChonk-95B-A7B"));
        root.set("served_model", Json::str(model_id));
        root.set("model_path", Json::str(engine.model_path()));
        root.set("uptime_s", Json::number(uptime));
        const int state_i = stats.live_state.load();
        root.set("state", Json::str(state_i == 2 ? "decoding"
                                                : (state_i == 1 ? "prefilling" : "idle")));
        root.set("live_gen_tokens", Json::integer(int64_t(stats.live_gen_tokens.load())));
        root.set("live_prompt_tokens", Json::integer(int64_t(stats.live_prompt_tokens.load())));

        Json gpu = Json::object();
        gpu.set("name", Json::str(g.name));
        gpu.set("vram_used_bytes", Json::integer(int64_t(g.vram_used_bytes)));
        gpu.set("vram_total_bytes", Json::integer(int64_t(g.vram_total_bytes)));
        gpu.set("util_pct", Json::number(g.util_pct));
        gpu.set("temp_c", Json::number(g.temp_c));
        gpu.set("power_w", Json::number(g.power_w));
        gpu.set("power_limit_w", Json::number(g.power_limit_w));
        gpu.set("pcie_gen", Json::integer(int64_t(g.pcie_gen)));
        gpu.set("pcie_width", Json::integer(int64_t(g.pcie_width)));
        root.set("gpu", std::move(gpu));

        Json sysj = Json::object();
        sysj.set("cpu_pct", Json::number(sy.cpu_pct));
        sysj.set("cpu_name", Json::str(sy.cpu_name));
        sysj.set("cpu_cores", Json::integer(int64_t(sy.cpu_cores)));
        sysj.set("cpu_threads", Json::integer(int64_t(sy.cpu_threads)));
        sysj.set("ram_used_bytes", Json::integer(int64_t(sy.ram_used_bytes)));
        sysj.set("ram_total_bytes", Json::integer(int64_t(sy.ram_total_bytes)));
        sysj.set("disk_read_mb_s", Json::number(sy.disk_read_mb_s));
        sysj.set("disk_write_mb_s", Json::number(sy.disk_write_mb_s));
        root.set("system", std::move(sysj));

        const uint64_t hits = stats.prefix_hits.load();
        const uint64_t misses = stats.prefix_misses.load();
        const double prefix_hit_pct =
            (hits + misses) > 0 ? 100.0 * double(hits) / double(hits + misses) : 0.0;
        double decode_tok_s = 0.0;
        if (state_i == 2) {
            const double t0 = stats.live_decode_t0.load();
            const double el = now_s() - t0;
            if (el > 1e-6)
                decode_tok_s =
                    std::max(0.0, double(stats.live_gen_tokens.load()) / el);
        }
        const double prefill_tok_s = stats.last_prefill_tps.load();
        const double effective_prefill_tok_s = stats.last_effective_prefill_tps.load();
        const double spec_rate = state_i == 2 ? stats.live_spec_accept_rate.load()
                                              : stats.last_spec_accept_rate.load();
        std::vector<double> tps_hist;
        std::vector<RecentRequestInfo> recent_copy;
        LastRequestInfo last_copy;
        {
            std::lock_guard<std::mutex> lk(stats.mu);
            tps_hist = stats.tps_history;
            recent_copy = stats.recent;
            last_copy = stats.last;
        }
        Json live = Json::object();
        live.set("prefill_tok_s", Json::number(prefill_tok_s));
        live.set("effective_prefill_tok_s", Json::number(effective_prefill_tok_s));
        live.set("decode_tok_s", Json::number(decode_tok_s));
        live.set("spec_accept_rate", Json::number(spec_rate));
        live.set("prefix_hit_pct", Json::number(prefix_hit_pct));
        Json histj = Json::array();
        for (double v : tps_hist) histj.push_back(Json::number(v));
        live.set("tps_history", std::move(histj));
        root.set("live", std::move(live));

        Json kv = Json::object();
        kv.set("used_tokens", Json::integer(int64_t(stats.kv_used_tokens.load())));
        kv.set("max_tokens", Json::integer(int64_t(engine.max_ctx())));
        root.set("kv", std::move(kv));

        Json experts = Json::object();
        experts.set("hot", Json::integer(int64_t(stats.hot_experts.load())));
        experts.set("total", Json::integer(int64_t(engine.total_experts())));
        experts.set("hit_rate", Json::number(stats.hit_rate.load()));
        experts.set("cache_bytes", Json::integer(int64_t(stats.cache_bytes.load())));
        root.set("experts", std::move(experts));

        Json pc = Json::object();
        pc.set("anchors_used", Json::integer(int64_t(stats.anchors_used.load())));
        pc.set("anchors_max", Json::integer(int64_t(stats.anchors_max.load())));
        pc.set("prompt_ends_used", Json::integer(int64_t(stats.prompt_ends_used.load())));
        pc.set("prompt_ends_max", Json::integer(int64_t(stats.prompt_ends_max.load())));
        pc.set("snapshots_used", Json::integer(int64_t(stats.snapshots_used.load())));
        pc.set("snapshots_max", Json::integer(int64_t(stats.snapshots_max.load())));
        pc.set("snapshot_bytes", Json::integer(int64_t(stats.snapshot_bytes.load())));
        pc.set("hits", Json::integer(int64_t(hits)));
        pc.set("misses", Json::integer(int64_t(misses)));
        pc.set("saved_prefill_tokens",
               Json::integer(int64_t(stats.saved_prefill_tokens.load())));
        root.set("prefix_cache", std::move(pc));

        {
            const VisionCacheStats vcs = engine.vision_cache_stats();
            Json vcj = Json::object();
            vcj.set("hits", Json::integer(int64_t(vcs.hits)));
            vcj.set("misses", Json::integer(int64_t(vcs.misses)));
            vcj.set("evictions", Json::integer(int64_t(vcs.evictions)));
            vcj.set("entries", Json::integer(int64_t(vcs.entries)));
            vcj.set("bytes", Json::integer(int64_t(vcs.bytes)));
            vcj.set("max_entries", Json::integer(int64_t(vcs.max_entries)));
            vcj.set("max_bytes", Json::integer(int64_t(vcs.max_bytes)));
            root.set("vision_cache", std::move(vcj));
        }

        const uint64_t waiting = stats.waiting.load();
        const uint64_t run = stats.running.load();
        Json q = Json::object();
        q.set("running", Json::integer(int64_t(run)));
        q.set("waiting", Json::integer(int64_t(waiting)));
        q.set("max_queue", Json::integer(1));
        q.set("depth", Json::integer(int64_t(waiting + (run > 0 ? 1 : 0))));
        root.set("queue", std::move(q));

        Json dr = Json::object();
        dr.set("label", Json::str(engine.drafter_label()));
        root.set("drafter", std::move(dr));

        Json recent_arr = Json::array();
        for (const auto& r : recent_copy) {
            Json o = Json::object();
            o.set("time", Json::str(r.time));
            o.set("status", Json::str(r.status));
            o.set("prompt", Json::integer(int64_t(r.prompt)));
            o.set("cached", Json::integer(int64_t(r.cached)));
            o.set("output", Json::integer(int64_t(r.output)));
            o.set("decode_tps", Json::number(r.decode_tps));
            o.set("ttft_s", Json::number(r.ttft_s));
            o.set("duration_s", Json::number(r.duration_s));
            o.set("domain", Json::str(r.domain));
            o.set("domain_id", Json::integer(int64_t(r.domain_id)));
            o.set("hit_rate", Json::number(r.hit_rate));
            o.set("promote_swaps", Json::integer(int64_t(r.promote_swaps)));
            recent_arr.push_back(std::move(o));
        }
        root.set("recent_requests", std::move(recent_arr));

        if (last_copy.valid) {
            const auto& lr = last_copy;
            Json l = Json::object();
            l.set("id", Json::str(lr.id));
            l.set("status", Json::str(lr.status));
            l.set("finish_reason", Json::str(lr.finish_reason));
            l.set("prefill_mode", Json::str(lr.prefill_mode));
            l.set("prompt_tokens", Json::integer(lr.prompt_tokens));
            l.set("generated_tokens", Json::integer(lr.generated_tokens));
            l.set("reasoning_tokens", Json::integer(lr.reasoning_tokens));
            l.set("cached_tokens", Json::integer(lr.cached_tokens));
            l.set("prefill_s", Json::number(lr.prefill_s));
            l.set("prefill_tok_s", Json::number(lr.prefill_tok_s));
            l.set("effective_prefill_tok_s", Json::number(lr.effective_prefill_tok_s));
            l.set("decode_s", Json::number(lr.decode_s));
            l.set("decode_tok_s", Json::number(lr.decode_tok_s));
            l.set("ttft_s", Json::number(lr.ttft_s));
            l.set("queue_s", Json::number(lr.queue_s));
            l.set("duration_s", Json::number(lr.duration_s));
            l.set("spec_active", Json::boolean(lr.spec_active));
            l.set("spec_accept_rate", Json::number(lr.spec_accept_rate));
            l.set("prefix_hit", Json::boolean(lr.prefix_hit));
            l.set("prefix_hit_tokens", Json::integer(lr.prefix_hit_tokens));
            l.set("domain", Json::str(lr.domain));
            l.set("domain_id", Json::integer(lr.domain_id));
            l.set("hit_rate", Json::number(lr.hit_rate));
            l.set("promote_swaps", Json::integer(int64_t(lr.promote_swaps)));
            root.set("last_request", std::move(l));
        }

        // Legacy M5 stats keys retained for existing dashboard consumers.
        const uint64_t admitted_now = stats.requests_admitted.load();
        const uint64_t pre_now = stats.prefilling.load();
        Json req = Json::object();
        req.set("admitted", Json::integer(int64_t(admitted_now)));
        req.set("prefilling", Json::integer(int64_t(pre_now)));
        req.set("running", Json::integer(int64_t(run)));
        req.set("waiting", Json::integer(int64_t(waiting)));
        req.set("peak_admitted", Json::integer(int64_t(stats.peak_admitted.load())));
        root.set("requests", std::move(req));
        const uint64_t cd = stats.committed_decode.load();
        const uint64_t cp = stats.computed_prefill.load();
        Json tok = Json::object();
        tok.set("committed_decode", Json::integer(int64_t(cd)));
        tok.set("computed_prefill", Json::integer(int64_t(cp)));
        root.set("tokens", std::move(tok));
        Json ctr = Json::object();
        ctr.set("committed_decode_tokens", Json::integer(int64_t(cd)));
        ctr.set("computed_prefill_tokens", Json::integer(int64_t(cp)));
        ctr.set("decode_rounds", Json::integer(int64_t(stats.decode_rounds.load())));
        ctr.set("requests_total", Json::integer(int64_t(stats.requests_total.load())));
        ctr.set("cancelled_total", Json::integer(int64_t(stats.cancelled_total.load())));
        ctr.set("errors_total", Json::integer(int64_t(stats.errors_total.load())));
        root.set("counters", std::move(ctr));
        Json tp = Json::object();
        tp.set("decode", Json::number(stats.last_decode_tps.load()));
        tp.set("prefill", Json::number(stats.last_prefill_tps.load()));
        tp.set("effective_prefill", Json::number(stats.last_effective_prefill_tps.load()));
        root.set("throughput_tokens_per_second", std::move(tp));
        root.set("uptime_seconds", Json::number(uptime));
        return root;
    }

    void handle_connection(int fd);
    void handle_chat(HttpRequest& req, Conn& conn);
    void handle_completions(HttpRequest& req, Conn& conn);
};

void M5Server::handle_connection(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    SocketReader rd;
    rd.fd = fd;
    HttpRequest req;
    std::string err;
    Conn conn;
    conn.fd = fd;
    conn.cors_origin = cors_origin;
    if (!parse_http_request(rd, req, err)) {
        conn.send_json(400, error_json(err));
        ::close(fd);
        return;
    }
    conn.request_origin = req.header("Origin");
    if (!q4::http_security::host_header_allowed(req.header("Host"),
                                                req.has_header("Host"), bind_host,
                                                allowed_hosts)) {
        conn.send_json(403, error_json("forbidden host header"));
        ::close(fd);
        return;
    }
    auto need_auth = [&]() -> bool {
        return q4::http_security::bearer_authorized(req.header("Authorization"), api_key);
    };
    if (req.method == "OPTIONS") {
        // CORS preflight: 204 (CORS headers only when --cors-origin is set),
        // before API-key auth and routing so browsers can probe endpoints.
        conn.send_no_content();
    } else if (req.path == "/health" && req.method == "GET") {
        Json j = Json::object();
        j.set("status", Json::str("ok"));
        j.set("model", Json::str(model_id));
        conn.send_json(200, j);
    } else if (req.path == "/stats" || req.path == "/v1/stats") {
        conn.send_json(200, stats_json());
    } else if (!need_auth()) {
        conn.send_json(401, error_json("invalid api key", "authentication_error"),
                       "WWW-Authenticate: Bearer\r\n");
    } else if (req.path == "/v1/models" && req.method == "GET") {
        Json root = Json::object();
        root.set("object", Json::str("list"));
        Json arr = Json::array();
        Json m = Json::object();
        m.set("id", Json::str(model_id));
        m.set("object", Json::str("model"));
        m.set("created", Json::integer(unix_now()));
        m.set("owned_by", Json::str("citrusmaxima"));
        m.set("context_length", Json::integer(engine.max_ctx()));
        m.set("max_model_len", Json::integer(engine.max_ctx()));
        arr.arr.push_back(std::move(m));
        root.set("data", std::move(arr));
        conn.send_json(200, root);
    } else if (req.path == "/v1/chat/completions" && req.method == "POST") {
        handle_chat(req, conn);
    } else if (req.path == "/v1/completions" && req.method == "POST") {
        handle_completions(req, conn);
    } else {
        conn.send_json(404, error_json("not found"));
    }
    if (fd >= 0) ::close(fd);
}

void M5Server::handle_chat(HttpRequest& req, Conn& conn) {
    Json body;
    std::string perr;
    if (!q4::server::parse_json(req.body, body, perr) || !body.is_object()) {
        conn.send_json(400, error_json("invalid JSON body: " + perr));
        return;
    }
    const std::string model = body.get_string("model", model_id);
    std::string err;
    std::vector<m5::M5ChatMessage> messages;
    if (!parse_messages_json(body.find("messages") ? *body.find("messages") : Json::array(),
                             messages, err)) {
        conn.send_json(400, error_json(err));
        return;
    }
    if (messages.empty()) {
        conn.send_json(400, error_json("messages must not be empty"));
        return;
    }
    std::vector<m5::M5ToolSpec> tools;
    bool has_tools = false;
    std::string tool_choice = "auto";
    if (const Json* tc = body.find("tool_choice")) {
        if (tc->is_string()) tool_choice = tc->s;
        else if (tc->is_object() && tc->get_string("type") == "none") tool_choice = "none";
    }
    if (const Json* tj = body.find("tools"); tj && tj->is_array() && !tj->arr.empty()) {
        if (!parse_tools_json(*tj, tools, err)) {
            conn.send_json(400, error_json(err));
            return;
        }
        has_tools = !tools.empty();
        if (tool_choice == "none") has_tools = false;
    }
    std::vector<std::string> tool_names;
    for (const auto& t : tools) tool_names.push_back(t.name);
    std::vector<std::string> image_refs;
    for (const auto& m : messages) {
        for (const auto& p : m.content) {
            if (p.type == m5::M5ContentPart::Type::Image) image_refs.push_back(p.image_ref);
        }
    }
    if (!image_refs.empty() && !engine.vision_ready()) {
        conn.send_json(400, error_json(
            "image input requires --mmproj <path> (Pixtral vision encoder not configured)",
            "unsupported_content"));
        return;
    }
    std::string eff_err;
    const std::string effort = pick_reasoning_effort(body, eff_err);
    if (!eff_err.empty()) {
        conn.send_json(400, error_json(eff_err));
        return;
    }
    m5::M5SamplingParams sp;
    if (!parse_sampling_params(body, sp, err)) {
        conn.send_json(400, error_json(err));
        return;
    }
    m5::M5ChatRenderOptions ropts;
    ropts.reasoning_effort = effort;
    if (has_tools) ropts.tools = tools;
    if (const Json* rf = body.find("response_format"); rf && rf->is_object()) {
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
    const m5::M5TekkenTokenizer& tok = engine.tokenizer();
    // Plain chat/tool text is tokenized WITHOUT parsing image-control special
    // tokens; real image content parts emit kM5TokenImg programmatically at
    // their exact template positions (literal "[IMG]" in code/chat stays text).
    std::vector<uint32_t> prompt;
    std::vector<int> image_positions;
    std::string tok_err;
    try {
        if (!tok.tokenize_chat(messages, ropts, true, prompt, image_positions,
                               tok_err)) {
            conn.send_json(400, error_json("chat template error: " + tok_err));
            return;
        }
    } catch (const std::exception& e) {
        conn.send_json(400, error_json(std::string("chat template error: ") + e.what()));
        return;
    }
    if (prompt.empty()) {
        conn.send_json(400, error_json("chat template produced empty prompt"));
        return;
    }
    if (image_positions.size() != image_refs.size()) {
        conn.send_json(400, error_json("image prompt expansion: placeholder count "
                                       "does not match image parts"));
        return;
    }
    // Multimodal: encode images (0 B permanent VRAM, bounded content-hash
    // cache), then expand each real [IMG] (id 10) into embedding rows +
    // literal [IMG_END] (id 13) and build the M5MmSpan row-substitution table
    // consumed by prefill/decode. Each expanded image span gets hash-derived
    // synthetic token ids (>= 2^31) unique to the image content so prefix
    // fingerprints/anchors/snapshots match identical image history and never
    // collide between different images.
    std::vector<std::shared_ptr<const m5::M5ImageEmbedding>> image_embs;
    std::vector<std::string> image_keys;
    std::vector<m5::M5MmSpan> mm_spans;
    VisionEncodeInfo vis_info;
    if (!image_refs.empty()) {
        if (!engine.encode_images(image_refs, image_embs, image_keys, vis_info, err)) {
            conn.send_json(400, error_json(err));
            return;
        }
        if (image_embs.size() != image_refs.size() ||
            image_keys.size() != image_refs.size()) {
            conn.send_json(400, error_json("image encode output count mismatch"));
            return;
        }
        std::vector<const m5::M5ImageEmbedding*> embs_raw;
        embs_raw.reserve(image_embs.size());
        for (const auto& e : image_embs) embs_raw.push_back(e.get());
        std::vector<uint32_t> expanded;
        if (!m5::M5VisionEncoder::expand_image_tokens(prompt, embs_raw, expanded,
                                                      mm_spans, err,
                                                      &image_positions)) {
            conn.send_json(400, error_json("image prompt expansion: " + err));
            return;
        }
        for (size_t ii = 0; ii < mm_spans.size(); ++ii) {
            const std::string& hx = image_keys[ii];
            if (hx.size() < 64) {
                conn.send_json(400, error_json("image key hash truncated"));
                return;
            }
            uint32_t hw[8] = {};
            auto hv = [](char c) -> uint32_t {
                return (c >= '0' && c <= '9') ? uint32_t(c - '0')
                     : (c >= 'a' && c <= 'f') ? uint32_t(c - 'a' + 10)
                                              : 0u;
            };
            for (int w = 0; w < 8; ++w) {
                uint32_t v = 0;
                for (int k = 0; k < 4; ++k) v = (v << 4) | hv(hx[size_t(w * 4 + k)]);
                hw[w] = v;
            }
            const m5::M5MmSpan& sp = mm_spans[ii];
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
        prompt = std::move(expanded);
    }
    if (std::getenv("M5_SERVER_LOG_PROMPT")) {
        std::fprintf(stderr, "[m5-server] prompt_n=%zu prompt_tokens=", prompt.size());
        for (size_t i = 0; i < prompt.size(); ++i)
            std::fprintf(stderr, "%s%u", i ? "," : "", prompt[i]);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    int max_tokens = default_max_tokens;
    if (const Json* mt = body.find("max_completion_tokens")) {
        if (mt->is_number()) max_tokens = int(mt->as_int(default_max_tokens));
    }
    if (const Json* mt = body.find("max_tokens")) {
        if (mt->is_number()) max_tokens = int(mt->as_int(max_tokens));
    }
    if (max_tokens <= 0) max_tokens = default_max_tokens;
    if (prompt.size() >= size_t(engine.max_ctx() - 8)) {
        conn.send_json(400, error_json("prompt length exceeds context window",
                                       "context_length_exceeded"));
        return;
    }
    const bool stream = body.get_bool("stream", false);
    bool include_usage = true;
    if (const Json* so = body.find("stream_options"); so && so->is_object()) {
        include_usage = so->get_bool("include_usage", true);
    }
    (void)include_usage;
    const bool tools_enabled = has_tools;

    const std::string id = make_id();
    const int64_t created = unix_now();

    std::vector<uint32_t> generated_ids;
    m5::M5OutputParser parser(tools_enabled, true);
    m5::M5DetokenizerStream detok(tok);
    StopStringFilter stop_filter(sp.stop);
    std::string raw_visible_text;  // post-stop-filter stream text (fallback source)
    uint64_t reasoning_tokens = 0;
    uint64_t completion_tokens = 0;
    bool first_chunk_sent = false;
    int tool_index_base = 0;
    bool stop_hit = false;
    bool any_tool_calls = false;
    bool malformed_tool_call = false;
    std::vector<m5::M5ToolCall> valid_tool_calls;
    Conn* c = &conn;

    auto send_sse_chunk = [&](Json delta, const char* finish_reason, const Json* usage,
                              const Json* timings) {
        Json ch = Json::object();
        ch.set("id", Json::str(id));
        ch.set("object", Json::str("chat.completion.chunk"));
        ch.set("created", Json::integer(created));
        ch.set("model", Json::str(model));
        Json chs = Json::array();
        Json c0 = Json::object();
        c0.set("index", Json::integer(0));
        c0.set("delta", std::move(delta));
        if (finish_reason) c0.set("finish_reason", Json::str(finish_reason));
        else c0.set("finish_reason", Json::null());
        chs.arr.push_back(std::move(c0));
        ch.set("choices", std::move(chs));
        if (usage) ch.set("usage", *usage);
        if (timings) ch.set("timings", *timings);
        c->send_sse_json(ch);
    };
    auto send_reasoning = [&](const std::string& s) {
        if (s.empty()) return;
        Json d = Json::object();
        d.set("reasoning_content", Json::str(s));
        send_sse_chunk(std::move(d), nullptr, nullptr, nullptr);
        first_chunk_sent = true;
    };
    auto send_content = [&](const std::string& s) {
        if (s.empty()) return;
        Json d = Json::object();
        d.set("content", Json::str(s));
        send_sse_chunk(std::move(d), nullptr, nullptr, nullptr);
        first_chunk_sent = true;
    };
    auto send_tool_call = [&](const m5::M5ToolCall& tc) {
        Json d = Json::object();
        Json tcs = Json::array();
        Json o = Json::object();
        Json fn = Json::object();
        fn.set("name", Json::str(tc.name));
        fn.set("arguments", Json::str(tc.arguments));
        o.set("index", Json::integer(tool_index_base++));
        o.set("id", Json::str(tc.id));
        o.set("type", Json::str("function"));
        o.set("function", std::move(fn));
        tcs.arr.push_back(std::move(o));
        d.set("tool_calls", std::move(tcs));
        send_sse_chunk(std::move(d), nullptr, nullptr, nullptr);
        first_chunk_sent = true;
    };

    if (stream) {
        if (!conn.start_sse()) return;
        Json d = Json::object();
        d.set("role", Json::str("assistant"));
        d.set("content", Json::str(""));
        send_sse_chunk(std::move(d), nullptr, nullptr, nullptr);
        first_chunk_sent = true;
    }

    const double t_req0 = now_s();
    double ttft_capture = 0.0;
    std::function<bool()> cancel_fn = [&]() -> bool {
        if (conn.failed) return true;
        return socket_peer_closed(conn.fd);
    };
    auto deliver_delta = [&](const m5::M5OutputDelta& dl, bool live) {
        if (!dl.reasoning.empty()) {
            if (live && stream) send_reasoning(dl.reasoning);
        }
        if (!dl.content.empty()) {
            if (live && stream) send_content(dl.content);
        }
        for (auto tc : dl.new_tool_calls) {
            if (!validate_tool_call(tc, tool_names, tools_enabled)) {
                malformed_tool_call = true;
                continue;
            }
            tc.id = "call_" + std::to_string(valid_tool_calls.size());
            valid_tool_calls.push_back(tc);
            any_tool_calls = true;
            if (live && stream) send_tool_call(tc);
        }
    };
    auto on_token = [&](uint32_t tid) -> bool {
        if (ttft_capture == 0.0) ttft_capture = now_s() - t_req0;
        generated_ids.push_back(tid);
        if (tid == tok.eos_id() || tid == 0 || tid == 1 || tid == 11)
            return !cancel_fn();
        const std::string text = detok.push(tid, true);
        if (text.empty()) return !cancel_fn();
        const std::string safe = stop_filter.feed(text);
        if (!safe.empty()) {
            raw_visible_text += safe;
            std::vector<m5::M5OutputDelta> deltas;
            const size_t r0 = parser.reasoning().size();
            const size_t c0 = parser.content().size();
            const size_t t0 = parser.tool_calls().size();
            parser.feed(safe, deltas);
            const bool r_grew = parser.reasoning().size() > r0;
            const bool c_grew = parser.content().size() > c0;
            const bool t_grew = parser.tool_calls().size() > t0;
            if (r_grew && !c_grew && !t_grew) ++reasoning_tokens;
            for (const auto& dl : deltas) deliver_delta(dl, true);
        }
        if (stop_filter.stopped()) {
            stop_hit = true;
            return false;
        }
        return !cancel_fn();
    };

    GenResult gr;
    bool ok = false;
    // Optional deterministic test hook. Compiled out by default; requires a
    // build with -DCITRUS_ENABLE_TEST_HOOKS=ON plus M5_SERVER_ENABLE_TEST_HOOK=1
    // at runtime. Lets regression tests drive the parser / streaming /
    // response path with fixed output text without GPU sampling. Never active
    // in normal release builds.
#ifdef CITRUS_ENABLE_TEST_HOOKS
    const Json* scripted_field = nullptr;
    if (const char* e = std::getenv("M5_SERVER_ENABLE_TEST_HOOK")) {
        if (std::strcmp(e, "1") == 0) scripted_field = body.find("m5_test_scripted_text");
    }
    if (scripted_field && scripted_field->is_string()) {
        const std::vector<uint32_t> scripted_ids =
            tok.tokenize(scripted_field->s, false, true, false);
        gr.generated.reserve(scripted_ids.size() + 1);
        gr.timings.prefill_compute_s = 0.002;
        gr.timings.decode_s = 0.002;
        for (uint32_t sid : scripted_ids) {
            gr.generated.push_back(sid);
            if (!on_token(sid)) break;
        }
        const uint32_t eos = tok.eos_id();
        gr.generated.push_back(eos);
        on_token(eos);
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
        ok = engine.generate(prompt, max_tokens, sp, on_token, gr, stats, mm_spans,
                             &cancel_fn);
    }
    if (!ok) {
        if (stream) {
            Json e = error_json(gr.error.empty() ? "generation failed" : gr.error, "server_error");
            c->send_sse_raw("data: " + q4::server::dump_json(e) + "\n\n");
            c->send_sse_raw("data: [DONE]\n\n");
            c->end_sse();
        } else {
            conn.send_json(500, error_json(gr.error.empty() ? "generation failed" : gr.error,
                                           "server_error"));
        }
        return;
    }
    // Flush detokenizer + stop filter + parser.
    {
        const std::string tail = detok.flush();
        const std::string safe_tail = stop_filter.feed(tail);
        std::vector<m5::M5OutputDelta> deltas;
        if (!safe_tail.empty()) {
            raw_visible_text += safe_tail;
            parser.feed(safe_tail, deltas);
        }
        if (stop_filter.stopped()) stop_hit = true;
        else {
            const std::string held = stop_filter.finish();
            if (!held.empty()) {
                raw_visible_text += held;
                parser.feed(held, deltas);
            }
        }
        parser.finish(deltas);
        for (const auto& dl : deltas) deliver_delta(dl, stream);
        if (parser.tool_call_incomplete() || parser.tool_call_malformed())
            malformed_tool_call = true;
    }
    if (!any_tool_calls && !valid_tool_calls.empty()) any_tool_calls = true;
    completion_tokens = 0;
    for (uint32_t t : generated_ids) {
        if (t == tok.eos_id() || t == 0 || t == 1 || t == 11) continue;
        ++completion_tokens;
    }
    if (tool_choice == "required" && valid_tool_calls.empty()) {
        const std::string msg = "tool_choice=\"required\" but model produced no valid tool call";
        if (stream) {
            Json e = error_json(msg, "server_error");
            c->send_sse_raw("data: " + q4::server::dump_json(e) + "\n\n");
            c->send_sse_raw("data: [DONE]\n\n");
            c->end_sse();
        } else {
            conn.send_json(500, error_json(msg, "server_error"));
        }
        return;
    }
    // P1 (M5-10): a malformed/incomplete [TOOL_CALLS] region with no valid
    // tool call must never silently return HTTP 200 with blank content.
    // Whenever visible content is empty (regardless of whether reasoning is
    // empty or non-empty), fall back to the readable raw visible text.
    std::string fallback_content;
    if (malformed_tool_call && valid_tool_calls.empty() && parser.content().empty()) {
        fallback_content =
            malformed_tool_fallback_text(raw_visible_text, parser.reasoning());
        if (fallback_content.empty()) {
            const std::string msg =
                "model emitted a malformed or incomplete tool call; no valid tool call produced";
            if (stream) {
                Json e = error_json(msg, "server_error");
                c->send_sse_raw("data: " + q4::server::dump_json(e) + "\n\n");
                c->send_sse_raw("data: [DONE]\n\n");
                c->end_sse();
            } else {
                conn.send_json(500, error_json(msg, "server_error"));
            }
            return;
        }
    }
    // A stop-sequence hit ends generation through the same on_token false
    // path as a client disconnect; it is a normal stop, not a cancellation.
    // Keep telemetry (status, cancelled_total, prefill throughput) accurate.
    if (stop_hit) gr.cancelled = false;
    if (gr.timings.ttft_s == 0.0 && ttft_capture > 0.0) gr.timings.ttft_s = ttft_capture;
    const auto& tm = gr.timings;
    const double decode_s = tm.decode_s > 1e-9 ? tm.decode_s : 1e-9;
    const double prefill_ms = (tm.prefill_compute_s + tm.state_copy_s + tm.cache_prep_s +
                               tm.observe_s + tm.engine_init_s) * 1e3;
    const double total_wall_s = now_s() - t_req0;
    if (gr.timings.ttft_s <= 0.0 && (gr.cancelled || gr.generated.empty()))
        gr.timings.ttft_s = total_wall_s;
    const double decode_tps = double(gr.generated.size()) / decode_s;
    // Telemetry: prefill_tok_s is actual computed suffix prefill throughput
    // (suffix_tokens / prefill_s), not the full cached prompt length.
    // Cancelled requests have partial prefill coverage; never divide by a
    // truncated prefill time.
    const double prefill_tps =
        (!gr.cancelled && prefill_ms > 1e-3)
            ? double(gr.suffix_tokens) / (prefill_ms * 1e-3)
            : 0.0;
    const double effective_prefill_tps =
        (!gr.cancelled && prefill_ms > 1e-3)
            ? double(prompt.size()) / (prefill_ms * 1e-3)
            : 0.0;
    const double wall_tps = total_wall_s > 1e-9
                                ? double(completion_tokens) / total_wall_s : 0.0;
    const double spec_accept_rate =
        tm.spec_drafts ? double(tm.spec_accepted) / double(tm.spec_drafts) : 0.0;

    std::string finish_reason;
    if (gr.cancelled && !stop_hit) finish_reason = "cancelled";
    else if (any_tool_calls) finish_reason = "tool_calls";
    else if (gr.hit_length && !gr.stopped_eos && !stop_hit) finish_reason = "length";
    else finish_reason = "stop";
    if ((!gr.cancelled || stop_hit) && !any_tool_calls && malformed_tool_call &&
        gr.hit_length)
        finish_reason = "length";
    record_request(id, gr.cancelled ? "cancelled" : "ok", finish_reason,
                   gr.prefill_mode, gr, prefill_ms, prefill_tps, effective_prefill_tps,
                   decode_tps, decode_s, total_wall_s, int(prompt.size()),
                   int(gr.generated.size()), int(reasoning_tokens), spec_accept_rate,
                   tm.spec_active);

    Json usage = Json::object();
    usage.set("prompt_tokens", Json::integer(int64_t(prompt.size())));
    usage.set("completion_tokens", Json::integer(int64_t(completion_tokens)));
    usage.set("total_tokens", Json::integer(int64_t(prompt.size() + completion_tokens)));
    Json ptd = Json::object();
    ptd.set("cached_tokens", Json::integer(int64_t(gr.cached_tokens)));
    usage.set("prompt_tokens_details", std::move(ptd));
    Json ctd = Json::object();
    ctd.set("reasoning_tokens", Json::integer(int64_t(reasoning_tokens)));
    usage.set("completion_tokens_details", std::move(ctd));

    Json timings = Json::object();
    timings.set("prompt_tokens", Json::integer(int64_t(prompt.size())));
    timings.set("cached_tokens", Json::integer(int64_t(gr.cached_tokens)));
    timings.set("suffix_tokens", Json::integer(int64_t(gr.suffix_tokens)));
    timings.set("prompt_n", Json::integer(int64_t(prompt.size())));
    timings.set("prompt_ms", Json::number(prefill_ms));
    timings.set("prompt_per_second", Json::number(prefill_tps));
    timings.set("prefill_tok_s", Json::number(prefill_tps));
    timings.set("effective_prefill_tok_s", Json::number(effective_prefill_tps));
    timings.set("predicted_n", Json::integer(int64_t(gr.generated.size())));
    timings.set("predicted_ms", Json::number(decode_s * 1e3));
    timings.set("predicted_per_second", Json::number(decode_tps));
    timings.set("ttft_ms", Json::number(tm.ttft_s * 1e3));
    timings.set("total_ms", Json::number(total_wall_s * 1e3));
    timings.set("spec_active", Json::boolean(tm.spec_active));
    timings.set("spec_rounds", Json::integer(int64_t(tm.spec_rounds)));
    timings.set("spec_forwards", Json::integer(int64_t(tm.spec_forwards)));
    timings.set("spec_plain_fallbacks", Json::integer(int64_t(tm.spec_plain_fallbacks)));
    timings.set("spec_drafts", Json::integer(int64_t(tm.spec_drafts)));
    timings.set("spec_accepted", Json::integer(int64_t(tm.spec_accepted)));
    timings.set("spec_accept_rate", Json::number(
        tm.spec_drafts ? double(tm.spec_accepted) / double(tm.spec_drafts) : 0.0));
    timings.set("suffix_drafts", Json::integer(int64_t(tm.spec_suffix_drafts)));
    timings.set("suffix_accepted", Json::integer(int64_t(tm.spec_suffix_accepted)));
    timings.set("suffix_accept_rate",
                Json::number(tm.spec_suffix_drafts
                                 ? double(tm.spec_suffix_accepted) /
                                       double(tm.spec_suffix_drafts)
                                 : 0.0));
    timings.set("suffix_proposals", Json::integer(int64_t(tm.spec_suffix_proposals)));
    timings.set("suffix_rounds", Json::integer(int64_t(tm.spec_suffix_rounds)));
    timings.set("suffix_ext_tokens", Json::integer(int64_t(tm.spec_suffix_ext_tokens)));
    timings.set("prefix_hit", Json::boolean(gr.prefix_hit));
    timings.set("prefix_hit_tokens", Json::integer(int64_t(gr.cached_tokens)));
    timings.set("cache_n", Json::integer(int64_t(gr.cached_tokens)));
    timings.set("prefill_mode", Json::str(gr.prefill_mode));
    timings.set("prefill_ms", Json::number(prefill_ms));
    timings.set("queue_ms", Json::number(tm.queue_s * 1e3));
    timings.set("engine_init_ms", Json::number(tm.engine_init_s * 1e3));
    timings.set("cache_prep_ms", Json::number(tm.cache_prep_s * 1e3));
    timings.set("observe_ms", Json::number(tm.observe_s * 1e3));
    timings.set("state_copy_ms", Json::number(tm.state_copy_s * 1e3));
    timings.set("decode_anchor_copy_ms", Json::number(tm.decode_anchor_copy_s * 1e3));
    timings.set("promote_ms", Json::number(tm.promote_s * 1e3));
    timings.set("promote_swaps", Json::integer(int64_t(tm.promote_swaps)));
    timings.set("domain", Json::integer(int64_t(gr.domain)));
    timings.set("domain_cos", Json::number(gr.domain_cos));
    timings.set("hot_slots", Json::integer(int64_t(gr.hot_slots)));
    timings.set("tail_tokens", Json::integer(int64_t(gr.tail_tokens)));
    timings.set("decode_ms", Json::number(decode_s * 1e3));
    timings.set("decode_tps", Json::number(decode_tps));
    timings.set("wall_tps", Json::number(wall_tps));
    timings.set("draft_ms", Json::number(tm.draft_s * 1e3));
    timings.set("verify_ms", Json::number(tm.verify_s * 1e3));
    timings.set("plain_ms", Json::number(tm.plain_s * 1e3));
    timings.set("spec_observe_ms", Json::number(tm.spec_observe_s * 1e3));
    timings.set("spec_conf_discarded", Json::integer(int64_t(tm.spec_conf_discarded)));
    timings.set("prefill_compute_ms", Json::number(tm.prefill_compute_s * 1e3));
    if (vis_info.images > 0) {
        timings.set("images", Json::integer(vis_info.images));
        timings.set("image_rows", Json::integer(vis_info.rows));
        timings.set("image_tokens", Json::integer(vis_info.slots));
        timings.set("vision_decode_ms", Json::number(vis_info.decode_ms));
        timings.set("vision_encode_ms", Json::number(vis_info.encode_ms));
        timings.set("vision_preprocess_ms", Json::number(vis_info.preprocess_ms));
        timings.set("vision_cuda_ms", Json::number(vis_info.cuda_ms));
        timings.set("vision_total_ms", Json::number(vis_info.total_ms));
        timings.set("vision_peak_mib",
                    Json::number(double(vis_info.peak_device_bytes) / (1024.0 * 1024.0)));
        timings.set("vision_vram_delta_bytes",
                    Json::integer(int64_t(vis_info.vram_delta_bytes)));
        timings.set("vision_cache_hits", Json::integer(vis_info.cache_hits));
        timings.set("vision_cache_misses", Json::integer(vis_info.cache_misses));
        timings.set("vision_cache_hit",
                    Json::boolean(vis_info.images > 0 && vis_info.cache_misses == 0));
    }

    std::vector<m5::M5ToolCall> out_calls = valid_tool_calls;
    for (size_t i = 0; i < out_calls.size(); ++i) {
        if (out_calls[i].id.empty()) out_calls[i].id = json_id_for_tool(i, id);
    }

    if (std::getenv("M5_SERVER_LOG_TOKENS")) {
        std::fprintf(stderr, "[m5-server] tokens=");
        for (size_t i = 0; i < gr.generated.size(); ++i)
            std::fprintf(stderr, "%s%u", i ? "," : "", gr.generated[i]);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    const char* malformed_tag =
        (malformed_tool_call && !any_tool_calls)
            ? (fallback_content.empty() ? " (malformed_tool_call_suppressed)"
                                        : " (malformed_tool_call_fallback)")
            : "";
    std::fprintf(stderr,
                 "[m5-server] %s | prompt %zu cached %d suffix %d mode %s | output %llu | "
                 "prefill %.2fs (%.1f tok/s) | decode %.2fs (%.1f tok/s) | ttft %.2fs | "
                 "queue %.1fms | wall %.1f tok/s | spec %llu/%llu | suffix %llu/%llu | "
                 "domain %d cos %.4f hot_slots %d | state_copy %.1fms promote_swaps %ld | "
                 "finish %s%s | prompt_tokens=%zu cached_tokens=%d suffix_tokens=%d "
                 "ttft_ms=%.1f queue_ms=%.1f prefill_ms=%.1f prefill_tok_s=%.1f "
                 "effective_prefill_tok_s=%.1f decode_ms=%.1f "
                 "decode_tps=%.1f wall_tps=%.1f state_copy_ms=%.1f "
                 "decode_anchor_copy_ms=%.1f promote_swaps=%ld suffix_drafts=%llu "
                 "suffix_accepted=%llu domain=%d domain_cos=%.4f hot_slots=%d "
                 "tail_tokens=%d\n",
                 id.c_str(), prompt.size(), gr.cached_tokens, gr.suffix_tokens,
                 gr.prefill_mode.c_str(), (unsigned long long)gr.generated.size(),
                 prefill_ms * 1e-3, prefill_tps, decode_s, decode_tps, tm.ttft_s,
                 tm.queue_s * 1e3, wall_tps,
                 (unsigned long long)tm.spec_accepted, (unsigned long long)tm.spec_drafts,
                 (unsigned long long)tm.spec_suffix_accepted,
                 (unsigned long long)tm.spec_suffix_drafts, gr.domain, gr.domain_cos,
                 gr.hot_slots, tm.state_copy_s * 1e3, tm.promote_swaps,
                 finish_reason.c_str(), malformed_tag,
                 prompt.size(), gr.cached_tokens, gr.suffix_tokens, tm.ttft_s * 1e3,
                 tm.queue_s * 1e3, prefill_ms, prefill_tps, effective_prefill_tps,
                 decode_s * 1e3, decode_tps, wall_tps,
                 tm.state_copy_s * 1e3, tm.decode_anchor_copy_s * 1e3, tm.promote_swaps,
                 (unsigned long long)tm.spec_suffix_drafts,
                 (unsigned long long)tm.spec_suffix_accepted, gr.domain, gr.domain_cos,
                 gr.hot_slots, gr.tail_tokens);
    std::fflush(stderr);

    if (stream) {
        if (!fallback_content.empty()) send_content(fallback_content);
        Json fd = Json::object();
        send_sse_chunk(std::move(fd), finish_reason.c_str(), nullptr, &timings);
        Json uch = Json::object();
        uch.set("id", Json::str(id));
        uch.set("object", Json::str("chat.completion.chunk"));
        uch.set("created", Json::integer(created));
        uch.set("model", Json::str(model));
        uch.set("choices", Json::array());
        uch.set("usage", usage);
        uch.set("timings", timings);
        c->send_sse_json(uch);
        c->send_sse_raw("data: [DONE]\n\n");
        c->end_sse();
        return;
    }

    Json resp = Json::object();
    resp.set("id", Json::str(id));
    resp.set("object", Json::str("chat.completion"));
    resp.set("created", Json::integer(created));
    resp.set("model", Json::str(model));
    Json choices = Json::array();
    Json ch0 = Json::object();
    ch0.set("index", Json::integer(0));
    Json msg = Json::object();
    msg.set("role", Json::str("assistant"));
    const std::string content =
        !fallback_content.empty() ? fallback_content : parser.content();
    const std::string reasoning = parser.reasoning();
    if (out_calls.empty()) {
        msg.set("content", Json::str(content));
    } else {
        msg.set("content", content.empty() ? Json::null() : Json::str(content));
    }
    if (!reasoning.empty()) msg.set("reasoning_content", Json::str(reasoning));
    if (!out_calls.empty()) {
        Json tcsj = Json::array();
        for (const auto& tc : out_calls) {
            Json o = Json::object();
            Json fn = Json::object();
            fn.set("name", Json::str(tc.name));
            fn.set("arguments", Json::str(tc.arguments));
            o.set("id", Json::str(tc.id));
            o.set("type", Json::str("function"));
            o.set("function", std::move(fn));
            tcsj.arr.push_back(std::move(o));
        }
        msg.set("tool_calls", std::move(tcsj));
    }
    msg.set("refusal", Json::null());
    ch0.set("message", std::move(msg));
    ch0.set("finish_reason", Json::str(finish_reason));
    ch0.set("logprobs", Json::null());
    choices.arr.push_back(std::move(ch0));
    resp.set("choices", std::move(choices));
    resp.set("usage", usage);
    resp.set("timings", timings);
    conn.send_json(200, resp);
}

void M5Server::handle_completions(HttpRequest& req, Conn& conn) {
    Json body;
    std::string perr;
    if (!q4::server::parse_json(req.body, body, perr) || !body.is_object()) {
        conn.send_json(400, error_json("invalid JSON body: " + perr));
        return;
    }
    const m5::M5TekkenTokenizer& tok = engine.tokenizer();
    std::vector<uint32_t> prompt;
    const Json* pj = body.find("prompt");
    if (pj && pj->is_string()) {
        prompt = tok.tokenize(pj->s, true, true, false);
    } else if (pj && pj->is_array() && !pj->arr.empty() && pj->arr[0].is_string()) {
        prompt = tok.tokenize(pj->arr[0].s, true, true, false);
    } else if (pj && pj->is_array() && !pj->arr.empty() && pj->arr[0].is_number()) {
        // Raw token-id array extension (used for exact final22 parity tests).
        for (const auto& v : pj->arr) {
            if (!v.is_number()) { conn.send_json(400, error_json("prompt token ids must be integers")); return; }
            const int64_t t = v.as_int(-1);
            if (t < 0 || t >= 262144) { conn.send_json(400, error_json("prompt token id out of range")); return; }
            prompt.push_back(uint32_t(t));
        }
    } else {
        conn.send_json(400, error_json("prompt string or token id array required"));
        return;
    }
    if (prompt.empty()) { conn.send_json(400, error_json("prompt tokenization produced empty prompt")); return; }
    std::string err;
    m5::M5SamplingParams sp;
    if (!parse_sampling_params(body, sp, err)) {
        conn.send_json(400, error_json(err));
        return;
    }
    int max_tokens = default_max_tokens;
    if (const Json* mt = body.find("max_tokens"); mt && mt->is_number())
        max_tokens = int(mt->as_int(max_tokens));
    if (max_tokens <= 0) max_tokens = default_max_tokens;
    if (prompt.size() >= size_t(engine.max_ctx() - 8)) {
        conn.send_json(400, error_json("prompt length exceeds context window"));
        return;
    }
    const bool stream = body.get_bool("stream", false);
    const std::string id = "cmpl-" + std::to_string(unix_now());
    m5::M5DetokenizerStream detok(tok);
    StopStringFilter stop_filter(sp.stop);
    std::string text_acc;
    bool stop_hit = false;
    double ttft = 0.0;
    const double t_req0 = now_s();
    std::function<bool()> cancel_fn = [&]() -> bool {
        if (conn.failed) return true;
        return socket_peer_closed(conn.fd);
    };
    auto on_token = [&](uint32_t tid) -> bool {
        if (ttft == 0.0) ttft = now_s() - t_req0;
        if (tid == tok.eos_id() || tid == 0 || tid == 1 || tid == 11)
            return !cancel_fn();
        const std::string s = detok.push(tid, false);
        const std::string safe = stop_filter.feed(s);
        if (!safe.empty()) {
            text_acc += safe;
            if (stream) {
                Json ch = Json::object();
                ch.set("id", Json::str(id));
                ch.set("object", Json::str("text_completion"));
                ch.set("created", Json::integer(unix_now()));
                ch.set("model", Json::str(model_id));
                Json arr = Json::array();
                Json c0 = Json::object();
                c0.set("text", Json::str(safe));
                c0.set("index", Json::integer(0));
                c0.set("finish_reason", Json::null());
                arr.arr.push_back(std::move(c0));
                ch.set("choices", std::move(arr));
                conn.send_sse_json(ch);
            }
        }
        if (stop_filter.stopped()) { stop_hit = true; return false; }
        return !cancel_fn();
    };
    if (stream && !conn.start_sse()) return;
    GenResult gr;
    const bool ok = engine.generate(prompt, max_tokens, sp, on_token, gr, stats, {}, &cancel_fn);
    if (!ok) {
        if (stream) { conn.end_sse(); }
        else conn.send_json(500, error_json(gr.error));
        return;
    }
    {
        const std::string tail = detok.flush();
        const std::string safe = stop_filter.feed(tail);
        if (!safe.empty()) text_acc += safe;
        if (stop_filter.stopped()) stop_hit = true;
        else {
            const std::string held = stop_filter.finish();
            if (!held.empty()) text_acc += held;
        }
    }
    // Stop-sequence hits are normal completions (finish_reason stop), not
    // client cancellations; normalize before telemetry/stats accounting.
    if (stop_hit) gr.cancelled = false;
    if (std::getenv("M5_SERVER_LOG_TOKENS")) {
        std::fprintf(stderr, "[m5-server] tokens=");
        for (size_t i = 0; i < gr.generated.size(); ++i)
            std::fprintf(stderr, "%s%u", i ? "," : "", gr.generated[i]);
        std::fprintf(stderr, "\n");
        std::fflush(stderr);
    }
    const double total_wall_s = now_s() - t_req0;
    std::string finish_reason;
    if (gr.cancelled && !stop_hit) finish_reason = "cancelled";
    else if (gr.hit_length && !gr.stopped_eos && !stop_hit) finish_reason = "length";
    else finish_reason = "stop";
    if (gr.timings.ttft_s <= 0.0 && ttft > 0.0) gr.timings.ttft_s = ttft;
    if (gr.timings.ttft_s <= 0.0 && (gr.cancelled || gr.generated.empty()))
        gr.timings.ttft_s = total_wall_s;
    const double decode_s = gr.timings.decode_s > 1e-9 ? gr.timings.decode_s : 1e-9;
    const double prefill_ms = (gr.timings.prefill_compute_s + gr.timings.state_copy_s +
                               gr.timings.cache_prep_s + gr.timings.observe_s +
                               gr.timings.engine_init_s) * 1e3;
    const double decode_tps = double(gr.generated.size()) / decode_s;
    const double prefill_tps =
        (!gr.cancelled && prefill_ms > 1e-3)
            ? double(gr.suffix_tokens) / (prefill_ms * 1e-3)
            : 0.0;
    const double effective_prefill_tps =
        (!gr.cancelled && prefill_ms > 1e-3)
            ? double(prompt.size()) / (prefill_ms * 1e-3)
            : 0.0;
    const double spec_accept_rate =
        gr.timings.spec_drafts
            ? double(gr.timings.spec_accepted) / double(gr.timings.spec_drafts)
            : 0.0;
    record_request(id, gr.cancelled ? "cancelled" : "ok", finish_reason,
                   gr.prefill_mode, gr, prefill_ms, prefill_tps, effective_prefill_tps,
                   decode_tps, decode_s, total_wall_s, int(prompt.size()),
                   int(gr.generated.size()), 0, spec_accept_rate,
                   gr.timings.spec_active);
    if (stream) {
        Json ch = Json::object();
        ch.set("id", Json::str(id));
        ch.set("object", Json::str("text_completion"));
        ch.set("created", Json::integer(unix_now()));
        ch.set("model", Json::str(model_id));
        Json arr = Json::array();
        Json c0 = Json::object();
        c0.set("text", Json::str(""));
        c0.set("index", Json::integer(0));
        c0.set("finish_reason", Json::str(finish_reason));
        arr.arr.push_back(std::move(c0));
        ch.set("choices", std::move(arr));
        conn.send_sse_json(ch);
        conn.send_sse_raw("data: [DONE]\n\n");
        conn.end_sse();
        return;
    }
    Json resp = Json::object();
    resp.set("id", Json::str(id));
    resp.set("object", Json::str("text_completion"));
    resp.set("created", Json::integer(unix_now()));
    resp.set("model", Json::str(model_id));
    Json arr = Json::array();
    Json c0 = Json::object();
    c0.set("text", Json::str(text_acc));
    c0.set("index", Json::integer(0));
    c0.set("finish_reason", Json::str(finish_reason));
    arr.arr.push_back(std::move(c0));
    resp.set("choices", std::move(arr));
    Json usage = Json::object();
    usage.set("prompt_tokens", Json::integer(int64_t(prompt.size())));
    usage.set("completion_tokens", Json::integer(int64_t(gr.generated.size())));
    usage.set("total_tokens", Json::integer(int64_t(prompt.size() + gr.generated.size())));
    resp.set("usage", usage);
    Json timings = Json::object();
    timings.set("prompt_tokens", Json::integer(int64_t(prompt.size())));
    timings.set("cached_tokens", Json::integer(int64_t(gr.cached_tokens)));
    timings.set("suffix_tokens", Json::integer(int64_t(gr.suffix_tokens)));
    timings.set("ttft_ms", Json::number(gr.timings.ttft_s * 1e3));
    timings.set("queue_ms", Json::number(gr.timings.queue_s * 1e3));
    timings.set("prefill_ms", Json::number(prefill_ms));
    timings.set("prompt_per_second", Json::number(prefill_tps));
    timings.set("prefill_tok_s", Json::number(prefill_tps));
    timings.set("effective_prefill_tok_s", Json::number(effective_prefill_tps));
    timings.set("decode_ms", Json::number(decode_s * 1e3));
    timings.set("decode_tps", Json::number(decode_tps));
    timings.set("wall_tps", Json::number(total_wall_s > 1e-9
                                            ? double(gr.generated.size()) / total_wall_s
                                            : 0.0));
    timings.set("prefix_hit", Json::boolean(gr.prefix_hit));
    timings.set("prefill_mode", Json::str(gr.prefill_mode));
    timings.set("engine_init_ms", Json::number(gr.timings.engine_init_s * 1e3));
    timings.set("cache_prep_ms", Json::number(gr.timings.cache_prep_s * 1e3));
    timings.set("state_copy_ms", Json::number(gr.timings.state_copy_s * 1e3));
    timings.set("decode_anchor_copy_ms",
                Json::number(gr.timings.decode_anchor_copy_s * 1e3));
    timings.set("promote_ms", Json::number(gr.timings.promote_s * 1e3));
    timings.set("promote_swaps", Json::integer(int64_t(gr.timings.promote_swaps)));
    timings.set("observe_ms", Json::number(gr.timings.observe_s * 1e3));
    timings.set("spec_observe_ms", Json::number(gr.timings.spec_observe_s * 1e3));
    timings.set("spec_conf_discarded",
                Json::integer(int64_t(gr.timings.spec_conf_discarded)));
    timings.set("domain", Json::integer(int64_t(gr.domain)));
    timings.set("domain_cos", Json::number(gr.domain_cos));
    timings.set("hot_slots", Json::integer(int64_t(gr.hot_slots)));
    timings.set("tail_tokens", Json::integer(int64_t(gr.tail_tokens)));
    timings.set("prefill_compute_ms", Json::number(gr.timings.prefill_compute_s * 1e3));
    timings.set("spec_active", Json::boolean(gr.timings.spec_active));
    timings.set("spec_rounds", Json::integer(int64_t(gr.timings.spec_rounds)));
    timings.set("spec_forwards", Json::integer(int64_t(gr.timings.spec_forwards)));
    timings.set("spec_plain_fallbacks",
                Json::integer(int64_t(gr.timings.spec_plain_fallbacks)));
    timings.set("spec_drafts", Json::integer(int64_t(gr.timings.spec_drafts)));
    timings.set("spec_accepted", Json::integer(int64_t(gr.timings.spec_accepted)));
    timings.set("spec_accept_rate",
                Json::number(gr.timings.spec_drafts
                                 ? double(gr.timings.spec_accepted) /
                                       double(gr.timings.spec_drafts)
                                 : 0.0));
    timings.set("suffix_drafts", Json::integer(int64_t(gr.timings.spec_suffix_drafts)));
    timings.set("suffix_accepted",
                Json::integer(int64_t(gr.timings.spec_suffix_accepted)));
    timings.set("suffix_accept_rate",
                Json::number(gr.timings.spec_suffix_drafts
                                 ? double(gr.timings.spec_suffix_accepted) /
                                       double(gr.timings.spec_suffix_drafts)
                                 : 0.0));
    timings.set("suffix_proposals",
                Json::integer(int64_t(gr.timings.spec_suffix_proposals)));
    timings.set("suffix_rounds",
                Json::integer(int64_t(gr.timings.spec_suffix_rounds)));
    timings.set("suffix_ext_tokens",
                Json::integer(int64_t(gr.timings.spec_suffix_ext_tokens)));
    resp.set("timings", timings);
    conn.send_json(200, resp);
}

}  // namespace

int main(int argc, char** argv) {
    signal(SIGPIPE, SIG_IGN);
    std::string model_path;
    std::string mtp_path;
    std::string sidecar_path;
    std::string mmproj_path;
    std::string host = "127.0.0.1";
    int port = 8080;
    int max_ctx = 204800;
    int draft_tokens = 3;
    double draft_p_min = 0.5;
    bool use_mtp = true;
    bool use_sidecar = true;
    std::string api_key;  // empty = no auth (safe on default loopback bind)
    if (const char* env = std::getenv("M5_API_KEY")) api_key = env;
    std::string image_root;
    std::string cors_origin;
    if (const char* env = std::getenv("CITRUS_CORS_ORIGIN")) cors_origin = env;
    std::vector<std::string> allowed_hosts;
    int default_max_tokens = 8192;
    M5EngineOptions eopt;
    eopt.max_ctx = max_ctx;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = next();
        else if (a == "--mtp-model") mtp_path = next();
        else if (a == "--host-down-sidecar") sidecar_path = next();
        else if (a == "--mmproj") mmproj_path = next();
        else if (a == "--no-sidecar") use_sidecar = false;
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::stoi(next());
        else if (a == "--max-ctx") max_ctx = std::stoi(next());
        else if (a == "--drafter") {
            std::string v = next();
            if (v == "none") use_mtp = false;
            else if (v == "mtp") use_mtp = true;
            else { std::fprintf(stderr, "--drafter must be none|mtp\n"); return 2; }
        } else if (a == "--draft-tokens") draft_tokens = std::stoi(next());
        else if (a == "--draft-p-min") draft_p_min = std::stod(next());
        else if (a == "--api-key") api_key = next();
        else if (a == "--image-root") image_root = next();
        else if (a == "--cors-origin") cors_origin = next();
        else if (a == "--allow-host") allowed_hosts.push_back(next());
        else if (a == "--default-max-tokens") default_max_tokens = std::stoi(next());
        else if (a == "--kv-fp16") {
            const std::string v = next();
            if (v == "1" || v == "true" || v == "yes") { eopt.kv_fp16 = true; eopt.kv_mode = 1; }
            else if (v == "0" || v == "false" || v == "no") { eopt.kv_fp16 = false; eopt.kv_mode = 0; }
            else { std::fprintf(stderr, "--kv-fp16 must be 0|1\n"); return 2; }
        } else if (a == "--no-kv-fp16") { eopt.kv_fp16 = false; eopt.kv_mode = 0; }
        else if (a == "--kv-mode") {
            const std::string v = next();
            if (v == "fp32") eopt.kv_mode = 0;
            else if (v == "fp16") eopt.kv_mode = 1;
            else if (v == "k8v4rot") eopt.kv_mode = 2;
            else { std::fprintf(stderr, "--kv-mode must be fp32|fp16|k8v4rot\n"); return 2; }
            eopt.kv_fp16 = (eopt.kv_mode == 1);
        }
        else if (a == "--batch-prefill-max") eopt.batch_prefill_max = std::stoi(next());
        else if (a == "--gpu-suffix-max") eopt.gpu_suffix_max = std::stoi(next());
        else if (a == "--prefix-anchors") eopt.prefix_anchors = std::stoi(next());
        else if (a == "--anchor-stride") eopt.anchor_stride = std::stoi(next());
        else if (a == "--no-prefix-cache") eopt.prefix_anchors = 0;
        else if (a == "--hot-pin-slots") eopt.hot_pin_slots = std::stoi(next());
        else if (a == "--help" || a == "-h") {
            std::printf(
                "usage: citrus_m5_server --model FILE [--mtp-model FILE] [--host-down-sidecar FILE]"
                " [--mmproj FILE] [--no-sidecar] [--host ADDR (default 127.0.0.1)] [--port N] [--max-ctx N]"
                " [--drafter none|mtp] [--draft-tokens N] [--draft-p-min P]"
                " [--kv-mode fp32|fp16|k8v4rot] [--kv-fp16 0|1] [--batch-prefill-max N] [--gpu-suffix-max N]"
                " [--prefix-anchors N] [--anchor-stride N] [--no-prefix-cache]"
                " [--hot-pin-slots N] [--api-key KEY] [--image-root DIR]"
                " [--cors-origin ORIGIN] [--allow-host HOST] [--default-max-tokens N]\n");
            return 0;
        } else {
            std::fprintf(stderr, "unknown arg %s\n", a.c_str());
            return 2;
        }
    }
    if (model_path.empty()) {
        std::fprintf(stderr, "--model required\n");
        return 2;
    }
    if (draft_tokens < 1 || draft_tokens > 7) {
        std::fprintf(stderr, "--draft-tokens must be 1..7\n");
        return 2;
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
    if (host != "127.0.0.1" && host.rfind("127.", 0) != 0 && api_key.empty()) {
        std::fprintf(stderr,
                     "[m5-server] WARNING: binding %s without --api-key exposes an "
                     "unauthenticated endpoint\n",
                     host.c_str());
    }
    if (eopt.kv_mode < 0) {
        int mode = 2;  // production default: k8v4rot (quality-gated)
        if (const char* km = std::getenv("M5_KV_MODE")) {
            if (!km[0] || std::strcmp(km, "2") == 0 || std::strcmp(km, "k8v4rot") == 0)
                mode = 2;
            else if (std::strcmp(km, "1") == 0 || std::strcmp(km, "fp16") == 0)
                mode = 1;
            else if (std::strcmp(km, "0") == 0 || std::strcmp(km, "fp32") == 0)
                mode = 0;
            else {
                std::fprintf(stderr, "invalid M5_KV_MODE=%s\n", km);
                return 2;
            }
        }
        eopt.kv_mode = mode;
    }
    eopt.kv_fp16 = (eopt.kv_mode == 1);
    if (eopt.batch_prefill_max < 1) eopt.batch_prefill_max = 1;
    if (eopt.gpu_suffix_max < 1) eopt.gpu_suffix_max = 1;
    if (eopt.prefix_anchors < 0) eopt.prefix_anchors = 0;
    if (eopt.anchor_stride < 8) eopt.anchor_stride = 8;
    if (!std::getenv("M5_HOST_POOL")) setenv("M5_HOST_POOL", "0", 0);
    if (!std::getenv("M5_TWO_STREAM")) setenv("M5_TWO_STREAM", "1", 0);
    // A1 host-pool thermal hygiene defaults: no busy-spin pool wait and pin
    // pool workers when the pool is enabled.  OMP_WAIT_POLICY=PASSIVE was
    // A/B-tested and measured no CPU-temperature drop (slightly hotter peak
    // core + ~9% lower decode on ctx16K), so OpenMP keeps the library default
    // (active spin) unless the launcher user overrides it explicitly.
    if (!std::getenv("M5_HOST_SPIN_US")) setenv("M5_HOST_SPIN_US", "0", 0);
    if (!std::getenv("M5_HOST_PIN")) setenv("M5_HOST_PIN", "1", 0);
    eopt.max_ctx = max_ctx;
    eopt.use_sidecar = use_sidecar;
    eopt.use_mtp = use_mtp;
    eopt.draft_tokens = draft_tokens;
    eopt.draft_p_min = draft_p_min;
    eopt.mmproj_path = mmproj_path;

    auto server = std::make_unique<M5Server>();
    server->api_key = api_key;
    server->image_root = image_root;
    server->engine.image_root = image_root;
    server->bind_host = host;
    server->cors_origin = cors_origin;
    server->allowed_hosts = allowed_hosts;
    server->default_max_tokens = default_max_tokens;
    std::string err;
    const double t0 = now_s();
    if (!server->engine.init(model_path, mtp_path, sidecar_path, eopt, err)) {
        std::fprintf(stderr, "[m5-server] init failed: %s\n", err.c_str());
        return 1;
    }
    server->engine.set_server_stats(&server->stats);
    server->collector.start();
    std::fprintf(stderr, "[m5-server] initialized in %.2f s\n", now_s() - t0);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) { std::perror("socket"); return 1; }
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    if (host == "0.0.0.0") addr.sin_addr.s_addr = INADDR_ANY;
    else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "invalid --host %s\n", host.c_str());
        return 1;
    }
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        return 1;
    }
    if (::listen(lfd, 64) != 0) { std::perror("listen"); return 1; }
    std::fprintf(stderr, "[m5-server] listening on http://%s:%d (model_id=nemochonk)\n",
                 host.c_str(), port);
    std::fflush(stderr);

    for (;;) {
        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        int cfd = ::accept(lfd, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            std::perror("accept");
            continue;
        }
        std::thread([server_ptr = server.get(), cfd]() {
            server_ptr->handle_connection(cfd);
        }).detach();
    }
    return 0;
}
