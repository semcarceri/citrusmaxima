// CitrusMaxima Muse Glimmer 1.5 30B OpenAI-compatible server.
//
// Endpoints:
//   POST /v1/chat/completions   (streaming SSE + non-streaming JSON)
//   POST /v1/completions        (streaming SSE + non-streaming JSON)
//   GET  /v1/models
//   GET  /health
//   GET  /stats, /v1/stats      (citrusmaxima.stats subset for Pomelo dashboard)
//   GET  /metrics               (Prometheus text)
//
// Chat rendering, assistant reasoning/tool parsing, stop-sequence detection and
// JSON/SSE serialization live in mg_server_core.h (unit tested on the host).
// Token generation uses MgGpu (52-layer target) with MgTokenizer and the live
// M3 speculative loop (MgSpecRunner over MgDFlashEngine + MgSuffixDrafter +
// MgSpecSelector, exact lossless greedy / rejection sampling + KV rollback);
// without a drafter generation is exact single-token decode.
//
// Clean-room implementation; no cuBLAS, no external HTTP library, loopback
// bind by default (127.0.0.1:8090), optional Bearer API key for non-loopback.

#include "mg/mg_dflash.h"
#include "mg/mg_gpu.h"
#include "mg/mg_model.h"
#include "common/http_security.h"
#include "mg/mg_server_core.h"
#include "mg/mg_spec.h"
#include "mg/mg_suffix.h"
#include "mg/mg_tokenizer.h"
#include "mg/mg_vision.h"
#include "server/json_util.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <csignal>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <fstream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using mg::srv::Json;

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
std::string local_date_string() {
    const std::time_t t = std::time(nullptr);
    std::tm tmv{};
    localtime_r(&t, &tmv);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d", &tmv);
    return std::string(buf);
}
std::string local_time_string() {
    const std::time_t t = std::time(nullptr);
    std::tm tmv{};
    localtime_r(&t, &tmv);
    char buf[32];
    std::strftime(buf, sizeof(buf), "%H:%M:%S", &tmv);
    return std::string(buf);
}
std::string random_id(const char* prefix) {
    static std::atomic<uint64_t> ctr{0};
    const uint64_t v = ctr.fetch_add(1, std::memory_order_relaxed);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%lld%06llu", prefix, (long long)unix_now(),
                  (unsigned long long)(v & 0xFFFFFF));
    return std::string(buf);
}

// ---------------------------------------------------------------------------
// Server options
// ---------------------------------------------------------------------------
// M5 default prefill selection (kept in sync with citrus_mg_main.cpp): the
// fastest W8A8 coarse-group candidate that passed all quality gates.
constexpr bool kDefaultPrefillS8 = true;
constexpr int kDefaultS8Group = 64;
constexpr bool kDefaultS8Magic = false;

struct MgServerOptions {
    std::string model_path;
    std::string dflash_model;
    std::string mmproj;
    std::string host = "127.0.0.1";
    int port = 8090;
    int max_ctx = 65536;
    std::string kv_mode = "k8v4rot";
    std::string api_key;
    std::string image_root;
    std::string cors_origin;
    std::vector<std::string> allowed_hosts;
    std::string served_model = "muse-glimmer-1.5-30b";
    std::string reasoning_effort = "xhigh";
    std::string cutoff_date = "2026-02-28";
    std::string current_date = local_date_string();
    int default_max_tokens = 4096;
    double default_temperature = 1.0;
    double default_top_p = 0.95;
    int default_top_k = 64;
    bool dflash = false;
    bool no_suffix = false;
    bool suffix_explicit = false;
    bool no_vision = false;
    bool vision_resident = false;
    bool no_graphs = false;
    bool verbose = false;
    bool prefill_s8_coarse = kDefaultPrefillS8;
    bool prefill_fp16 = false;
    int s8_group = kDefaultS8Group;
    bool s8_magic = kDefaultS8Magic;
    bool adaptive_t = true;  // M6 Rank 4: confidence-gated adaptive verify T
};

void print_usage(const char* argv0) {
    std::printf(
        "CitrusMaxima Muse Glimmer 1.5 30B OpenAI-compatible server\n\n"
        "Usage: %s --model <main.gguf> [options]\n\n"
        "  --model PATH             Main Muse-Glimmer IQ3_XXS GGUF (required)\n"
        "  --dflash                 Enable DFlash-2 speculative drafting (if model provided)\n"
        "  --no-dflash              Disable DFlash-2 drafting (default without --dflash)\n"
        "  --dflash-model PATH      DFlash-2 drafter GGUF (also enables --dflash)\n"
        "  --suffix                 Enable host suffix drafter + adaptive selector (default)\n"
        "  --no-suffix              Disable suffix drafting / selector (DFlash-only drafting)\n"
        "  --mmproj PATH            Vision projector GGUF (Q8_0; dynamic host-mmap, 0 MiB idle VRAM)\n"
        "  --no-vision              Disable vision (text-only, 0 host RAM / 0 MiB vision VRAM)\n"
        "  --vision-resident        Reserved (dynamic streaming is always used; accepted for CLI compat)\n"
        "  --host HOST              Listen address (default 127.0.0.1)\n"
        "  --port PORT              Listen port (default 8090)\n"
        "  --max-ctx N              KV/context capacity in tokens (default 65536)\n"
        "  --kv-mode MODE           fp16 | k8v4rot (default k8v4rot)\n"
        "  --prefill-s8-coarse      W8A8 coarse-group INT8-TC prefill (M5 default)\n"
        "  --prefill-fp16           exact M2A blocked FP16 prefill fallback\n"
        "  --s8-group N             W8A8 scale group: 64|256|512\n"
        "  --s8-magic               magic-I2F bias-fold conversion (approximate)\n"
        "  --no-s8-magic            exact int2float conversion\n"
        "  --adaptive-t             confidence-gated adaptive verify T (M6 default)\n"
        "  --no-adaptive-t          fixed T=16 speculative verify (M5 behaviour)\n"
        "  --api-key KEY            Require Authorization: Bearer KEY for /v1/*\n"
        "  --image-root DIR         Allow local image paths strictly inside DIR (default: off)\n"
        "  --cors-origin ORIGIN     Opt-in CORS origin (or '*' wildcard; default: no CORS)\n"
        "  --allow-host HOST        Extra allowed HTTP Host header (repeatable)\n"
        "  --default-max-tokens N   Default max_tokens for chat/completions\n"
        "  --reasoning-effort E     low|medium|high|xhigh (default xhigh)\n"
        "  --cutoff-date YYYY-MM-DD Override template knowledge cutoff date\n"
        "  --current-date DATE      Override template current date (empty disables)\n"
        "  --no-graphs              Disable CUDA graph capture\n"
        "  --verbose                Extra startup logging\n",
        argv0);
}

bool parse_options(int argc, char** argv, MgServerOptions& o, std::string& err) {
    bool saw_s8 = false, saw_fp16 = false;
    if (const char* env = std::getenv("MG_API_KEY")) o.api_key = env;
    if (const char* env = std::getenv("CITRUS_CORS_ORIGIN")) o.cors_origin = env;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                err = "missing value for " + a;
                return std::string();
            }
            return argv[++i];
        };
        if (a == "-h" || a == "--help") return false;
        else if (a == "--model") o.model_path = next();
        else if (a == "--dflash") o.dflash = true;
        else if (a == "--no-dflash") o.dflash = false;
        else if (a == "--dflash-model") {
            o.dflash_model = next();
            o.dflash = true;
        } else if (a == "--suffix") {
            o.no_suffix = false;
            o.suffix_explicit = true;
        } else if (a == "--no-suffix") o.no_suffix = true;
        else if (a == "--mmproj") o.mmproj = next();
        else if (a == "--no-vision") o.no_vision = true;
        else if (a == "--vision-resident") o.vision_resident = true;
        else if (a == "--host") o.host = next();
        else if (a == "--port") o.port = std::atoi(next().c_str());
        else if (a == "--max-ctx") o.max_ctx = std::atoi(next().c_str());
        else if (a == "--kv-mode") o.kv_mode = next();
        else if (a == "--prefill-s8-coarse") {
            o.prefill_s8_coarse = true;
            saw_s8 = true;
        } else if (a == "--prefill-fp16") {
            o.prefill_fp16 = true;
            saw_fp16 = true;
        } else if (a == "--s8-group") {
            o.s8_group = std::atoi(next().c_str());
        } else if (a == "--s8-magic") {
            o.s8_magic = true;
        } else if (a == "--no-s8-magic") {
            o.s8_magic = false;
        } else if (a == "--adaptive-t") {
            o.adaptive_t = true;
        } else if (a == "--no-adaptive-t") {
            o.adaptive_t = false;
        } else if (a == "--api-key") o.api_key = next();
        else if (a == "--image-root") o.image_root = next();
        else if (a == "--cors-origin") o.cors_origin = next();
        else if (a == "--allow-host") o.allowed_hosts.push_back(next());
        else if (a == "--default-max-tokens") o.default_max_tokens = std::atoi(next().c_str());
        else if (a == "--reasoning-effort") o.reasoning_effort = next();
        else if (a == "--cutoff-date") o.cutoff_date = next();
        else if (a == "--current-date") o.current_date = next();
        else if (a == "--no-graphs") o.no_graphs = true;
        else if (a == "--verbose") o.verbose = true;
        else {
            err = "unknown argument: " + a;
            return false;
        }
        if (!err.empty()) return false;
    }
    if (o.model_path.empty()) {
        err = "--model PATH is required";
        return false;
    }
    if (o.port <= 0 || o.port > 65535) {
        err = "invalid --port";
        return false;
    }
    if (o.max_ctx < 512) {
        err = "invalid --max-ctx";
        return false;
    }
    if (o.kv_mode != "fp16" && o.kv_mode != "k8v4rot") {
        err = "invalid --kv-mode (use fp16 or k8v4rot)";
        return false;
    }
    if (saw_s8 && saw_fp16) {
        err = "--prefill-s8-coarse cannot be combined with --prefill-fp16";
        return false;
    }
    if (o.s8_group != 64 && o.s8_group != 256 && o.s8_group != 512) {
        err = "invalid --s8-group (use 64, 256 or 512)";
        return false;
    }
    if (saw_fp16) {
        o.prefill_s8_coarse = false;
        o.prefill_fp16 = true;
    }
    if (!mg::srv::valid_reasoning_effort(o.reasoning_effort)) {
        err = "invalid --reasoning-effort (low|medium|high|xhigh)";
        return false;
    }
    if (!o.cors_origin.empty() && !q4::http_security::header_value_safe(o.cors_origin)) {
        err = "--cors-origin must be a safe non-empty header value";
        return false;
    }
    for (const auto& ah : o.allowed_hosts) {
        if (!q4::http_security::header_value_safe(ah)) {
            err = "--allow-host must be a safe non-empty host value";
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// Minimal POSIX HTTP/1.1 + SSE responder
// ---------------------------------------------------------------------------
struct HttpRequest {
    std::string method;
    std::string target;
    std::string path;
    std::string version;
    std::vector<std::pair<std::string, std::string>> headers;
    std::string body;
    std::string header(std::string_view name) const {
        const std::string want = mg::srv::lower_ascii(name);
        for (const auto& kv : headers) {
            if (mg::srv::lower_ascii(kv.first) == want) return kv.second;
        }
        return std::string();
    }
    bool has_header(std::string_view name) const {
        const std::string want = mg::srv::lower_ascii(name);
        for (const auto& kv : headers) {
            if (mg::srv::lower_ascii(kv.first) == want) return true;
        }
        return false;
    }
};

bool write_all_fd(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        off += size_t(n);
    }
    return true;
}

bool peer_closed_fd(int fd) {
    pollfd p{};
    p.fd = fd;
    p.events = POLLIN;
    const int r = ::poll(&p, 1, 0);
    if (r <= 0) return false;
    char b;
    const ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    return false;
}

class HttpResponder {
public:
    explicit HttpResponder(int fd, std::string cors_origin = {},
                           std::string request_origin = {})
        : fd_(fd), cors_origin_(std::move(cors_origin)),
          request_origin_(std::move(request_origin)) {}
    bool responded() const { return responded_; }
    bool client_closed() const { return fd_ >= 0 && peer_closed_fd(fd_); }

    bool send_raw(int status, const std::string& body, const char* ctype,
                  const std::string& extra_headers = "") {
        if (responded_) return false;
        responded_ = true;
        std::string h = "HTTP/1.1 " + std::to_string(status) + " " + reason(status) +
                        "\r\nContent-Type: " + ctype +
                        "\r\nContent-Length: " + std::to_string(body.size()) +
                        "\r\nConnection: close\r\n" + extra_headers;
        q4::http_security::append_cors_headers(h, cors_origin_, request_origin_, false);
        h += "\r\n";
        return write_all_fd(fd_, h.data(), h.size()) &&
               write_all_fd(fd_, body.data(), body.size());
    }
    bool send_json(int status, const Json& j, const std::string& extra_headers = "") {
        return send_raw(status, q4::server::dump_json(j),
                        "application/json; charset=utf-8", extra_headers);
    }
    bool send_error(int status, const std::string& message,
                    const char* type = "invalid_request_error",
                    const std::string& extra_headers = "") {
        Json root = Json::object();
        Json e = Json::object();
        e.set("message", Json::str(message));
        e.set("type", Json::str(type));
        e.set("param", Json::null());
        e.set("code", Json::null());
        root.set("error", std::move(e));
        return send_json(status, root, extra_headers);
    }
    bool send_no_content() {
        if (responded_) return false;
        responded_ = true;
        std::string h = "HTTP/1.1 204 No Content\r\nConnection: close\r\n";
        q4::http_security::append_cors_headers(h, cors_origin_, request_origin_, true);
        h += "\r\n";
        return write_all_fd(fd_, h.data(), h.size());
    }
    bool start_sse() {
        if (responded_) return false;
        responded_ = true;
        streaming_ = true;
        std::string h = "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream; charset=utf-8\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Transfer-Encoding: chunked\r\n"
                        "Connection: close\r\n";
        q4::http_security::append_cors_headers(h, cors_origin_, request_origin_, false);
        h += "\r\n";
        return write_all_fd(fd_, h.data(), h.size());
    }
    bool write_chunk(std::string_view payload) {
        if (!streaming_) return false;
        char lenbuf[32];
        const int n = std::snprintf(lenbuf, sizeof(lenbuf), "%zx\r\n", payload.size());
        if (n <= 0) return false;
        if (!write_all_fd(fd_, lenbuf, size_t(n))) return false;
        if (!write_all_fd(fd_, payload.data(), payload.size())) return false;
        return write_all_fd(fd_, "\r\n", 2);
    }
    bool write_sse_raw(std::string_view payload) { return write_chunk(payload); }
    bool write_sse_json(const Json& j) {
        const std::string frame = mg::srv::mg_sse_frame(j);
        return write_chunk(frame);
    }
    bool end_stream() {
        if (!streaming_ || finished_) return false;
        finished_ = true;
        return write_all_fd(fd_, "0\r\n\r\n", 5);
    }

private:
    static const char* reason(int s) {
        switch (s) {
            case 200: return "OK";
            case 204: return "No Content";
            case 400: return "Bad Request";
            case 401: return "Unauthorized";
            case 403: return "Forbidden";
            case 404: return "Not Found";
            case 405: return "Method Not Allowed";
            case 413: return "Payload Too Large";
            case 422: return "Unprocessable Entity";
            case 500: return "Internal Server Error";
            case 503: return "Service Unavailable";
            default: return "OK";
        }
    }
    int fd_ = -1;
    std::string cors_origin_;
    std::string request_origin_;
    bool responded_ = false;
    bool streaming_ = false;
    bool finished_ = false;
};

bool read_http_request(int fd, HttpRequest& req, int timeout_ms, std::string& err) {
    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t header_end = std::string::npos;
    while (header_end == std::string::npos) {
        pollfd p{};
        p.fd = fd;
        p.events = POLLIN;
        if (::poll(&p, 1, timeout_ms) <= 0) {
            err = "timeout reading request";
            return false;
        }
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) {
            err = "connection closed";
            return false;
        }
        raw.append(buf, size_t(n));
        if (raw.size() > (1u << 20)) {
            err = "request headers too large";
            return false;
        }
        header_end = raw.find("\r\n\r\n");
    }
    const std::string head = raw.substr(0, header_end);
    std::string body = raw.substr(header_end + 4);
    std::istringstream hs(head);
    std::string line;
    if (!std::getline(hs, line)) {
        err = "malformed request line";
        return false;
    }
    if (!line.empty() && line.back() == '\r') line.pop_back();
    {
        std::istringstream ls(line);
        ls >> req.method >> req.target >> req.version;
    }
    req.path = req.target;
    const size_t qpos = req.path.find('?');
    if (qpos != std::string::npos) req.path.resize(qpos);
    while (std::getline(hs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        const size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string name = line.substr(0, colon);
        std::string value = line.substr(colon + 1);
        while (!value.empty() && (value.front() == ' ' || value.front() == '\t'))
            value.erase(value.begin());
        req.headers.emplace_back(std::move(name), std::move(value));
    }
    const std::string cl = req.header("content-length");
    if (!cl.empty()) {
        const size_t need = size_t(std::strtoull(cl.c_str(), nullptr, 10));
        if (need > (64ull << 20)) {
            err = "request body too large";
            return false;
        }
        while (body.size() < need) {
            pollfd p{};
            p.fd = fd;
            p.events = POLLIN;
            if (::poll(&p, 1, timeout_ms) <= 0) {
                err = "timeout reading body";
                return false;
            }
            const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) {
                err = "connection closed reading body";
                return false;
            }
            body.append(buf, size_t(n));
        }
        body.resize(need);
    } else if (mg::srv::lower_ascii(req.header("transfer-encoding")).find("chunked") !=
               std::string::npos) {
        // Minimal chunked decoder for completeness.
        std::string out;
        size_t pos = 0;
        while (true) {
            while (body.size() < pos + 2) {
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) {
                    err = "chunked body truncated";
                    return false;
                }
                body.append(buf, size_t(n));
            }
            const size_t nl = body.find("\r\n", pos);
            if (nl == std::string::npos) {
                err = "bad chunk header";
                return false;
            }
            const size_t clen =
                size_t(std::strtoull(body.substr(pos, nl - pos).c_str(), nullptr, 16));
            pos = nl + 2;
            while (body.size() < pos + clen + 2) {
                const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n <= 0) {
                    err = "chunked body truncated";
                    return false;
                }
                body.append(buf, size_t(n));
            }
            if (clen == 0) break;
            out.append(body, pos, clen);
            pos += clen + 2;
        }
        body.swap(out);
    }
    req.body = std::move(body);
    return true;
}

// ---------------------------------------------------------------------------
// Stats
// ---------------------------------------------------------------------------
struct RecentRequest {
    std::string time;
    std::string status;
    std::string finish_reason;
    int prompt = 0;
    int output = 0;
    int reasoning = 0;
    double decode_tps = 0.0;
    double ttft_s = 0.0;
    double duration_s = 0.0;
    bool spec_active = false;
    double spec_accept_rate = 0.0;
    uint64_t spec_rounds = 0;
    uint64_t spec_proposed = 0;
    uint64_t spec_accepted = 0;
    double spec_mean_accepted_len = 0.0;
    double spec_draft_ms = 0.0;
    double spec_verify_ms = 0.0;
    double spec_commit_ms = 0.0;
    // M4 dynamic vision telemetry (0 when the request had no image parts).
    double vision_ms = 0.0;
    bool vision_cache_hit = false;
    int vision_tokens = 0;
    // M8 Rank 0/1 telemetry.
    double temperature = 0.0;
    double top_p = 1.0;
    int top_k = 0;
    int cached_tokens = 0;
    double prefix_hit_pct = 0.0;
    std::string prefill_mode = "cold";
    double prefill_tok_s = 0.0;
    double effective_prefill_tok_s = 0.0;
};

struct SpecStats {
    bool active = false;
    bool dflash = false;
    bool suffix = false;
    uint64_t rounds = 0;
    uint64_t dflash_rounds = 0;
    uint64_t suffix_rounds = 0;
    uint64_t hybrid_rounds = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t verify_tokens = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double commit_ms = 0.0;
    double acceptance_rate = 0.0;
    double mean_accepted_len = 0.0;
    // Cumulative across all completed requests.
    uint64_t total_rounds = 0;
    uint64_t total_proposed = 0;
    uint64_t total_accepted = 0;
};

struct ServerStats {
    mutable std::mutex mu;
    std::atomic<uint64_t> requests{0};
    std::atomic<uint64_t> errors{0};
    std::atomic<uint64_t> prompt_tokens{0};
    std::atomic<uint64_t> completion_tokens{0};
    std::atomic<uint64_t> reasoning_tokens{0};
    std::atomic<uint64_t> stop_hits{0};
    std::atomic<uint64_t> cancellations{0};
    std::atomic<uint64_t> suffix_rounds{0};
    std::atomic<uint64_t> dflash_rounds{0};
    std::atomic<int> running{0};
    std::atomic<int> waiting{0};
    double started_at = now_s();
    // Lock-free live telemetry: updated by the active request thread and read
    // by /stats and /metrics without ever touching the engine/generation lock.
    std::atomic<int> live_state{0};  // 0 idle, 1 prefilling, 2 decoding
    std::atomic<int> live_phase{0};  // 0 idle, 1 prefill, 2 thinking, 3 content
    std::atomic<int> live_prompt_tokens{0};
    std::atomic<int> live_gen_tokens{0};
    std::atomic<int> live_prefill_done{0};
    std::atomic<int> live_kv_used{0};
    std::atomic<double> live_prefill_tps{0.0};
    std::atomic<double> live_effective_prefill_tps{0.0};
    std::atomic<double> live_decode_t0{0.0};
    std::atomic<double> live_spec_accept_rate{0.0};
    std::atomic<double> live_prefix_hit_pct{0.0};
    std::atomic<double> last_decode_tps{0.0};
    std::atomic<double> last_prefill_tps{0.0};
    std::atomic<double> last_effective_prefill_tps{0.0};
    std::atomic<double> last_spec_accept_rate{0.0};
    double last_prefill_ms = 0.0;
    double last_decode_ms = 0.0;
    double last_tok_s = 0.0;
    double last_ttft_s = 0.0;
    int last_prompt_tokens = 0;
    int last_completion_tokens = 0;
    int last_kv_used = 0;
    double last_prefill_tok_s = 0.0;
    double last_effective_prefill_tok_s = 0.0;
    SpecStats spec;
    std::deque<double> tps_hist;
    RecentRequest last;
    bool has_last = false;
    std::deque<RecentRequest> recent;
    mg::vision::MkVisionCacheStats vision_cache;

    void begin_request(int prompt_tokens_n) {
        live_prompt_tokens.store(prompt_tokens_n, std::memory_order_relaxed);
        live_gen_tokens.store(0, std::memory_order_relaxed);
        live_prefill_done.store(0, std::memory_order_relaxed);
        live_kv_used.store(0, std::memory_order_relaxed);
        live_prefill_tps.store(0.0, std::memory_order_relaxed);
        live_effective_prefill_tps.store(0.0, std::memory_order_relaxed);
        live_prefix_hit_pct.store(0.0, std::memory_order_relaxed);
        live_decode_t0.store(0.0, std::memory_order_relaxed);
        live_spec_accept_rate.store(0.0, std::memory_order_relaxed);
        live_phase.store(1, std::memory_order_relaxed);
        live_state.store(1, std::memory_order_relaxed);
        running.store(1, std::memory_order_relaxed);
    }
    void set_live_prompt_tokens(int n) {
        live_prompt_tokens.store(n, std::memory_order_relaxed);
    }
    void update_prefill(int done, int total, double elapsed_s, int cached_tokens = 0) {
        live_prefill_done.store(done, std::memory_order_relaxed);
        const int processed = std::max(0, done - cached_tokens);
        const double tps = elapsed_s > 1e-6 ? double(processed) / elapsed_s : 0.0;
        const double eff = elapsed_s > 1e-6 ? double(done) / elapsed_s : 0.0;
        live_prefill_tps.store(tps, std::memory_order_relaxed);
        live_effective_prefill_tps.store(eff, std::memory_order_relaxed);
        live_kv_used.store(done, std::memory_order_relaxed);
        if (total > 0)
            live_prefix_hit_pct.store(100.0 * double(cached_tokens) / double(total),
                                      std::memory_order_relaxed);
    }
    void finish_prefill(int total, double elapsed_s, int cached_tokens = 0) {
        live_prefill_done.store(total, std::memory_order_relaxed);
        const int processed = std::max(0, total - cached_tokens);
        const double tps = elapsed_s > 1e-6 ? double(processed) / elapsed_s : 0.0;
        const double eff = elapsed_s > 1e-6 ? double(total) / elapsed_s : 0.0;
        live_prefill_tps.store(tps, std::memory_order_relaxed);
        live_effective_prefill_tps.store(eff, std::memory_order_relaxed);
        live_prefix_hit_pct.store(total > 0 ? 100.0 * double(cached_tokens) / double(total)
                                            : 0.0,
                                  std::memory_order_relaxed);
        live_kv_used.store(total, std::memory_order_relaxed);
        live_decode_t0.store(now_s(), std::memory_order_relaxed);
        live_phase.store(2, std::memory_order_relaxed);
        live_state.store(2, std::memory_order_relaxed);
    }
    void note_token(int emitted_total) {
        live_gen_tokens.store(emitted_total, std::memory_order_relaxed);
        if (live_state.load(std::memory_order_relaxed) == 1) {
            live_decode_t0.store(now_s(), std::memory_order_relaxed);
            live_phase.store(2, std::memory_order_relaxed);
            live_state.store(2, std::memory_order_relaxed);
        }
        const int p = live_prompt_tokens.load(std::memory_order_relaxed);
        live_kv_used.store(p + emitted_total, std::memory_order_relaxed);
    }
    void note_thinking() {
        if (live_state.load(std::memory_order_relaxed) == 2 &&
            live_phase.load(std::memory_order_relaxed) != 3)
            live_phase.store(2, std::memory_order_relaxed);
    }
    void note_content() {
        if (live_state.load(std::memory_order_relaxed) == 2)
            live_phase.store(3, std::memory_order_relaxed);
    }
    void update_spec_live(int emitted, uint64_t rounds, uint64_t proposed,
                          uint64_t accepted) {
        if (emitted > live_gen_tokens.load(std::memory_order_relaxed))
            live_gen_tokens.store(emitted, std::memory_order_relaxed);
        if (proposed > 0)
            live_spec_accept_rate.store(double(accepted) / double(proposed),
                                        std::memory_order_relaxed);
        else if (rounds == 0 && accepted == 0)
            live_spec_accept_rate.store(0.0, std::memory_order_relaxed);
        if (emitted > 0) {
            const int p = live_prompt_tokens.load(std::memory_order_relaxed);
            live_kv_used.store(p + emitted, std::memory_order_relaxed);
        }
    }
    void clear_live_state() {
        live_state.store(0, std::memory_order_relaxed);
        live_phase.store(0, std::memory_order_relaxed);
        live_decode_t0.store(0.0, std::memory_order_relaxed);
        running.store(0, std::memory_order_relaxed);
    }
    double live_decode_tok_s() const {
        if (live_state.load(std::memory_order_relaxed) != 2)
            return last_decode_tps.load(std::memory_order_relaxed);
        const double t0 = live_decode_t0.load(std::memory_order_relaxed);
        const double g = double(live_gen_tokens.load(std::memory_order_relaxed));
        const double el = now_s() - t0;
        if (t0 > 0.0 && el > 1e-6 && g > 0.0) return g / el;
        return 0.0;
    }
    void set_vision_cache(const mg::vision::MkVisionCacheStats& vs) {
        std::lock_guard<std::mutex> lk(mu);
        vision_cache = vs;
    }
    mg::vision::MkVisionCacheStats vision_cache_snapshot() const {
        std::lock_guard<std::mutex> lk(mu);
        return vision_cache;
    }

    void record(const RecentRequest& r) {
        std::lock_guard<std::mutex> lk(mu);
        last = r;
        has_last = true;
        recent.push_front(r);
        if (recent.size() > 32) recent.pop_back();
    }
    void record_spec(bool active, uint64_t rounds, uint64_t dflash_rounds,
                     uint64_t suffix_rounds, uint64_t hybrid_rounds, uint64_t proposed,
                     uint64_t accepted, uint64_t verify_tokens, double draft_ms,
                     double verify_ms, double commit_ms, double acceptance_rate,
                     double mean_accepted_len) {
        std::lock_guard<std::mutex> lk(mu);
        SpecStats& sp = spec;
        sp.active = active;
        sp.rounds = rounds;
        sp.dflash_rounds = dflash_rounds;
        sp.suffix_rounds = suffix_rounds;
        sp.hybrid_rounds = hybrid_rounds;
        sp.proposed = proposed;
        sp.accepted = accepted;
        sp.verify_tokens = verify_tokens;
        const double n = rounds > 0 ? double(rounds) : 1.0;
        sp.draft_ms = draft_ms / n;
        sp.verify_ms = verify_ms / n;
        sp.commit_ms = commit_ms / n;
        sp.acceptance_rate = acceptance_rate;
        sp.mean_accepted_len = mean_accepted_len;
        sp.total_rounds += rounds;
        sp.total_proposed += proposed;
        sp.total_accepted += accepted;
        last_spec_accept_rate.store(acceptance_rate, std::memory_order_relaxed);
    }
};

// ---------------------------------------------------------------------------
// Sampling helpers
// ---------------------------------------------------------------------------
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
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return probs[a] > probs[b]; });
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
        std::mt19937_64 rng(seed ? seed : (uint64_t)unix_now());
        std::uniform_real_distribution<double> u(0.0, s2);
        const double r = u(rng);
        double acc2 = 0.0;
        for (size_t j = 0; j < p2.size(); ++j) {
            acc2 += p2[j];
            if (r <= acc2 || j + 1 == p2.size()) return uint32_t(id2[j]);
        }
    }
    std::mt19937_64 rng(seed ? seed : (uint64_t)unix_now());
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const double r = u(rng);
    double acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc || i + 1 == probs.size()) return uint32_t(idx[i]);
    }
    return argmax_logits(logits);
}

// ---------------------------------------------------------------------------
// Generation result / request
// ---------------------------------------------------------------------------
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
    // M3 speculative telemetry (spec_active = false on the plain path).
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
    // M8 Rank 1 prefix reuse telemetry.
    int cached_tokens = 0;
    double prefix_hit_pct = 0.0;
    std::string prefill_mode = "cold";
    double prefill_tok_s = 0.0;
    double effective_prefill_tok_s = 0.0;
};

// Lock-free live progress emitted by MgEngine::generate (prefill chunks,
// prefill completion, and every speculative round).
struct MgGenProgress {
    int prefill_done = 0;
    int prefill_total = 0;
    int prefill_processed = 0;
    int cached_tokens = 0;
    double prefill_elapsed_s = 0.0;
    bool prefill_complete = false;
    int emitted = 0;
    uint64_t rounds = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
};
using MgGenProgressFn = std::function<void(const MgGenProgress&)>;

// ---------------------------------------------------------------------------
// Multimodal request helpers
// ---------------------------------------------------------------------------
static_assert(mg::vision::kProjection == mg::kHidden,
              "vision projection width must match the text hidden size");

// Collect image references from OpenAI message content parts in the exact
// order render_content() emits <|patch|> placeholders (matching the GGUF chat
// template types image / input_image / image_url).
bool collect_image_refs(const Json& messages, std::vector<std::string>& refs,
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

// ---------------------------------------------------------------------------
// Engine wrapper around MgGpu + live M3 speculative decoding + M4 vision
// ---------------------------------------------------------------------------
class MgEngine {
public:
    MgEngine(MgServerOptions opts) : opts_(std::move(opts)) {}

    bool init(std::string& err) {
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
        const bool want_suffix = !opts_.no_suffix && (want_dflash || opts_.suffix_explicit);
        mg::MgGpuOptions go;
        go.max_ctx = opts_.max_ctx;
        go.kv_mode = opts_.kv_mode == "k8v4rot" ? mg::KvMode::K8V4Rot : mg::KvMode::Fp16;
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
        const mg::MgTokenizer& tk = model_.tokenizer();
        if (tk.chat_template().size() < 1000) {
            std::fprintf(stderr, "[mg-server] warning: chat template missing/short in GGUF\n");
        }
        if (want_dflash) {
            if (cudaStreamCreateWithFlags(&dflash_stream_, cudaStreamNonBlocking) !=
                cudaSuccess) {
                err = "DFlash-2 cudaStreamCreate failed";
                return false;
            }
            dflash_.reset(new mg::df::MgDFlashEngine());
            if (!dflash_->load(opts_.dflash_model, err)) {
                err = "DFlash-2 load failed: " + err;
                return false;
            }
            const mg::MgTensor* tie = model_.token_embd();
            if (!tie || tie->type != mg::T_BF16) {
                err = "token_embd BF16 host tensor missing";
                return false;
            }
            const uint8_t* head_soa = gpu_.head_soa_ptr();
            if (!head_soa) {
                err = "shared lm_head SoA not built (IQ4_XS required)";
                return false;
            }
            if (!dflash_->attach_shared_embed_and_head(
                    reinterpret_cast<const uint16_t*>(tie->data), head_soa, mg::kVocab,
                    mg::kHidden, dflash_stream_, err)) {
                err = "DFlash-2 attach failed: " + err;
                return false;
            }
            // M6 Rank 5: share the target engine's FP64-precomputed RoPE
            // table by pointer (0 extra VRAM; rows = max_ctx + 16).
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
            spec_runner_.reset(new mg::MgSpecRunner(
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
        // M4 dynamic vision: host-only mmap (0 CUDA calls, 0 MiB VRAM at load);
        // transient encode workspace is freed before returning (0 MiB idle).
        // --no-vision never constructs the encoder (0 host RAM, 0 MiB VRAM).
        if (!opts_.no_vision && !opts_.mmproj.empty()) {
            if (opts_.vision_resident) {
                std::fprintf(stderr,
                             "[mg-server] note: --vision-resident is not implemented in M4; "
                             "using dynamic host-mmap vision (0 MiB idle VRAM)\n");
            }
            vision_.reset(new mg::vision::MgVisionEncoder());
            mg::vision::MkVisionOptions vo;
            vo.verbose = opts_.verbose;
            if (!vision_->load(opts_.mmproj, vo, err)) {
                vision_.reset();
                err = "vision load failed: " + err;
                return false;
            }
            // Eagerly load the vision CUDA module (one-time ~22 MiB code
            // footprint; no weights/workspace) so that per-image idle VRAM
            // delta is 0 MiB from the first image turn onward. Mirrors the M5
            // server convention; MG_NO_MODULE_WARMUP=1 defers it to first use.
            if (std::getenv("MG_NO_MODULE_WARMUP") == nullptr) {
                mg::vision::mg_vision_cuda_warmup();
                if (cudaGetLastError() != cudaSuccess) {
                    err = "vision: cuda module warmup failed";
                    vision_.reset();
                    return false;
                }
            }
        }
        std::fprintf(stderr,
                     "[mg-server] drafter: %s (dflash_loaded=%d suffix=%d spec=%d)\n",
                     drafter_label(), dflash_loaded_ ? 1 : 0, suffix_enabled_ ? 1 : 0,
                     spec_runner_ ? 1 : 0);
        if (dflash_loaded_) {
            const mg::df::MgDFlashInfo di = dflash_->info();
            std::fprintf(stderr,
                         "[mg-server] dflash-2: gpu_w=%.3f GB screen=%.3f GB host_cb=%.3f GB "
                         "load=%.2fs attach=%.2fs\n",
                         double(di.gpu_weight_bytes) / 1e9,
                         double(di.gpu_screen_bytes) / 1e9,
                         double(di.selector_host_bytes) / 1e9, di.load_s, di.attach_s);
        }
        initialized_ = true;
        return true;
    }

    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return std::min(2048, opts_.max_ctx); }
    int kv_used_tokens() const { return std::min(opts_.max_ctx, gpu_.position()); }
    const mg::MgTokenizer& tokenizer() const { return model_.tokenizer(); }
    const mg::MgModel& model() const { return model_; }
    const MgServerOptions& options() const { return opts_; }
    bool dflash_configured() const { return dflash_configured_; }
    bool dflash_loaded() const { return dflash_loaded_; }
    bool suffix_enabled() const { return suffix_enabled_; }
    bool spec_active() const { return spec_runner_ != nullptr; }
    bool adaptive_t() const {
        return spec_runner_ != nullptr && spec_runner_->adaptive_verify();
    }
    bool vision_ready() const { return vision_ && vision_->ready(); }
    mg::vision::MgVisionEncoder* vision_encoder() {
        return vision_ready() ? vision_.get() : nullptr;
    }
    mg::vision::MkVisionCacheStats vision_cache_stats() const {
        return vision_ ? vision_->cache_stats() : mg::vision::MkVisionCacheStats{};
    }
    const char* drafter_label() const {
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

    // Exact autoregressive (plain) or exact lossless speculative generation.
    // Calls cb.on_token for each generated token id; returning false from cb
    // aborts immediately (stop/cancel). Optional vision spans use absolute
    // prompt token coordinates and replace token embeddings at those rows.
    template <typename CB>
    bool generate(const std::vector<uint32_t>& prompt, const MgGenParams& gp,
                  const CB& cb, MgGenResult& res, std::string& err,
                  const std::vector<mg::MgVisionSpan>* spans = nullptr,
                  const MgGenProgressFn& on_progress = {}) {
        if (!initialized_) {
            err = "engine not initialized";
            return false;
        }
        if (prompt.empty()) {
            err = "empty prompt";
            return false;
        }
        const int P = int(prompt.size());
        if (P >= opts_.max_ctx) {
            err = "prompt exceeds max_ctx";
            return false;
        }
        if (spec_runner_) {
            return generate_spec(prompt, gp, cb, res, err, spans, on_progress);
        }
        const auto t0 = Clock::now();
        auto prefill_progress = [&](const mg::MgPrefillProgress& pp) {
            if (!on_progress) return;
            MgGenProgress p;
            p.prefill_done = pp.done;
            p.prefill_total = pp.total;
            p.prefill_processed = pp.done;
            p.cached_tokens = 0;
            p.prefill_elapsed_s = pp.elapsed_s;
            p.emitted = res.emitted;
            on_progress(p);
        };
        gpu_.reset_kv();
        int last_T = 0;
        if (!mg::mg_gpu_prefill_prompt(gpu_, prompt.data(), P,
                                       spans ? spans->data() : nullptr,
                                       spans ? int(spans->size()) : 0, last_T, err,
                                       prefill_progress))
            return false;
        if (!gpu_.compute_final_norm(last_T, true, false, err)) return false;
        std::vector<float> logits;
        int argmax = 0;
        if (!gpu_.head_gemv_row(last_T - 1, &logits, argmax, err)) return false;
        const double prefill_s = std::chrono::duration<double>(Clock::now() - t0).count();
        res.prefill_s = prefill_s;
        res.ttft_s = prefill_s;
        res.cached_tokens = 0;
        res.prefix_hit_pct = 0.0;
        res.prefill_mode = "cold";
        res.prefill_tok_s = prefill_s > 1e-9 ? double(P) / prefill_s : 0.0;
        res.effective_prefill_tok_s = res.prefill_tok_s;
        if (on_progress) {
            MgGenProgress p;
            p.prefill_done = P;
            p.prefill_total = P;
            p.prefill_processed = P;
            p.cached_tokens = 0;
            p.prefill_elapsed_s = prefill_s;
            p.prefill_complete = true;
            p.emitted = res.emitted;
            on_progress(p);
        }
        const auto td0 = Clock::now();
        const int max_tokens = std::max(1, gp.max_tokens);
        const mg::MgTokenizer& tk = tokenizer();
        const uint32_t eos = tk.eos_id();
        const uint32_t eot = tk.eot_id();
        for (int step = 0; step < max_tokens; ++step) {
            uint32_t tok = 0;
            if (gp.temperature <= 1e-6) {
                tok = uint32_t(argmax);
            } else {
                const uint64_t seed =
                    gp.seed >= 0 ? uint64_t(gp.seed) + uint64_t(step) * 6364136223846793005ull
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
            if (!cb(tok)) {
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
        const double dec_s = std::chrono::duration<double>(Clock::now() - td0).count();
        res.decode_s = dec_s;
        res.decode_tok_s =
            dec_s > 1e-6 ? double(std::max(0, res.emitted - 1)) / dec_s : 0.0;
        return true;
    }

private:
    template <typename CB>
    bool generate_spec(const std::vector<uint32_t>& prompt, const MgGenParams& gp,
                       const CB& cb, MgGenResult& res, std::string& err,
                       const std::vector<mg::MgVisionSpan>* spans = nullptr,
                       const MgGenProgressFn& on_progress = {}) {
        mg::MgSpecParams sp;
        sp.max_tokens = gp.max_tokens;
        sp.temperature = gp.temperature;
        sp.top_p = gp.top_p;
        sp.top_k = gp.top_k;
        sp.seed = gp.seed;
        sp.ignore_eos = gp.ignore_eos;
        sp.stop_ids = gp.stop_ids;
        mg::MgSpecGenResult sr;
        mg::MgSpecLiveProgressFn progress;
        if (on_progress) {
            progress = [&](const mg::MgSpecLiveProgress& lp) {
                MgGenProgress p;
                p.prefill_done = lp.prefill_done;
                p.prefill_total = lp.prefill_total;
                p.prefill_processed = lp.prefill_processed;
                p.cached_tokens = lp.cached_tokens;
                p.prefill_elapsed_s = lp.prefill_elapsed_s;
                p.prefill_complete = lp.prefill_complete;
                p.emitted = lp.emitted;
                p.rounds = lp.rounds;
                p.proposed = lp.proposed;
                p.accepted = lp.accepted;
                on_progress(p);
            };
        }
        if (!spec_runner_->run(prompt, sp, cb, sr, err, spans, progress, &prefix_cache_))
            return false;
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
        return true;
    }

    MgServerOptions opts_;
    mg::MgModel model_;
    mg::MgGpu gpu_;
    std::unique_ptr<mg::df::MgDFlashEngine> dflash_;
    cudaStream_t dflash_stream_ = nullptr;
    mg::MgSuffixDrafter suffix_;
    mg::MgSpecSelector selector_;
    mg::MgSpecPrefixCache prefix_cache_;
    std::unique_ptr<mg::MgSpecRunner> spec_runner_;
    std::unique_ptr<mg::vision::MgVisionEncoder> vision_;
    bool initialized_ = false;
    bool dflash_configured_ = false;
    bool dflash_loaded_ = false;
    bool suffix_enabled_ = false;
};


// ---------------------------------------------------------------------------
// Host / GPU telemetry helpers for /stats
// ---------------------------------------------------------------------------
struct MgGpuTelemetry {
    bool valid = false;
    std::string name;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    bool has_util = false;
    bool has_temp = false;
    bool has_power = false;
    bool has_limit = false;
    double util_pct = 0.0;
    double temp_c = 0.0;
    double power_w = 0.0;
    double power_limit_w = 0.0;
};

inline bool parse_csv_double(const std::string& s, double& v) {
    char* end = nullptr;
    errno = 0;
    const double d = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || errno != 0 || !std::isfinite(d)) return false;
    v = d;
    return true;
}

MgGpuTelemetry query_mg_gpu_telemetry() {
    MgGpuTelemetry g;
    FILE* p = ::popen(
        "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,"
        "temperature.gpu,power.draw,power.limit --format=csv,noheader,nounits 2>/dev/null",
        "r");
    if (p) {
        char buf[512];
        if (std::fgets(buf, sizeof(buf), p)) {
            std::string line(buf);
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
            std::vector<std::string> f;
            std::stringstream ss(line);
            std::string item;
            while (std::getline(ss, item, ',')) {
                const size_t b = item.find_first_not_of(" \t");
                if (b == std::string::npos) item.clear();
                else item = item.substr(b);
                f.push_back(item);
            }
            if (f.size() >= 7) {
                double v = 0.0;
                g.name = f[0];
                if (parse_csv_double(f[1], v)) {
                    g.vram_used_bytes = uint64_t(v * 1048576.0);
                    g.valid = true;
                }
                if (parse_csv_double(f[2], v)) g.vram_total_bytes = uint64_t(v * 1048576.0);
                if (parse_csv_double(f[3], v)) {
                    g.util_pct = v;
                    g.has_util = true;
                }
                if (parse_csv_double(f[4], v)) {
                    g.temp_c = v;
                    g.has_temp = true;
                }
                if (parse_csv_double(f[5], v)) {
                    g.power_w = v;
                    g.has_power = true;
                }
                if (parse_csv_double(f[6], v)) {
                    g.power_limit_w = v;
                    g.has_limit = true;
                }
            }
        }
        ::pclose(p);
    }
    if (!g.valid) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
            g.vram_used_bytes = uint64_t(tot - fr);
            g.vram_total_bytes = uint64_t(tot);
            g.valid = true;
        }
    }
    return g;
}

struct MgSystemTelemetry {
    std::string cpu_name;
    int cpu_cores = 0;
    int cpu_threads = 0;
    uint64_t ram_used_bytes = 0;
    uint64_t ram_total_bytes = 0;
};

MgSystemTelemetry query_mg_system_telemetry() {
    MgSystemTelemetry t;
    const long onln = ::sysconf(_SC_NPROCESSORS_ONLN);
    t.cpu_threads = onln > 0 ? int(onln) : 0;
    t.cpu_cores = t.cpu_threads;
    {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0) {
                const size_t c = line.find(':');
                if (c != std::string::npos) {
                    std::string v = line.substr(c + 1);
                    const size_t b = v.find_first_not_of(" \t");
                    if (b != std::string::npos) v = v.substr(b);
                    t.cpu_name = v;
                }
                break;
            }
        }
    }
    {
        std::ifstream f("/proc/meminfo");
        std::string key;
        uint64_t val = 0;
        std::string unit;
        while (f >> key >> val >> unit) {
            if (key == "MemTotal:") t.ram_total_bytes = val * 1024ull;
            else if (key == "MemAvailable:") t.ram_used_bytes = val * 1024ull;
            // Reset per-line; simpler line-based parse below instead.
        }
    }
    if (t.ram_total_bytes > 0) {
        uint64_t avail = 0;
        {
            std::ifstream f("/proc/meminfo");
            std::string line;
            while (std::getline(f, line)) {
                if (line.rfind("MemAvailable:", 0) == 0) {
                    std::istringstream is(line.substr(13));
                    is >> avail;
                    break;
                }
            }
        }
        const uint64_t avail_b = avail * 1024ull;
        t.ram_used_bytes = t.ram_total_bytes > avail_b ? t.ram_total_bytes - avail_b : 0;
    }
    return t;
}

// Background GPU/system telemetry sampler for /stats: sampled at most 1x/sec
// on a dedicated thread so /stats never invokes nvidia-smi or /proc parsing
// on the request path (sub-ms responses even during heavy prefill/decode).
class MgTelemetryCollector {
public:
    MgTelemetryCollector() = default;
    ~MgTelemetryCollector() { stop(); }
    MgTelemetryCollector(const MgTelemetryCollector&) = delete;
    MgTelemetryCollector& operator=(const MgTelemetryCollector&) = delete;

    void start() {
        if (running_.load(std::memory_order_relaxed)) return;
        stop_.store(false, std::memory_order_relaxed);
        sample_once();  // first snapshot available immediately after startup
        running_.store(true, std::memory_order_relaxed);
        thread_ = std::thread([this]() { run(); });
    }
    void stop() {
        if (!running_.load(std::memory_order_relaxed)) return;
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            stop_.store(true, std::memory_order_relaxed);
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
        running_.store(false, std::memory_order_relaxed);
    }
    void snapshot(MgGpuTelemetry& g, MgSystemTelemetry& s) const {
        std::lock_guard<std::mutex> lk(mu_);
        g = gpu_;
        s = sys_;
    }

private:
    void sample_once() {
        MgGpuTelemetry g = query_mg_gpu_telemetry();
        MgSystemTelemetry s = query_mg_system_telemetry();
        std::lock_guard<std::mutex> lk(mu_);
        if (g.valid) gpu_ = std::move(g);
        sys_ = std::move(s);
    }
    void run() {
        while (true) {
            std::unique_lock<std::mutex> lk(cv_mu_);
            if (cv_.wait_for(lk, std::chrono::milliseconds(1000),
                             [this]() { return stop_.load(std::memory_order_relaxed); }))
                break;
            lk.unlock();
            sample_once();
        }
    }

    mutable std::mutex mu_;
    MgGpuTelemetry gpu_;
    MgSystemTelemetry sys_;
    std::thread thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::mutex cv_mu_;
    std::condition_variable cv_;
};

struct LiveRequestReset {
    ServerStats* stats = nullptr;
    bool armed = false;
    ~LiveRequestReset() {
        if (armed && stats) stats->clear_live_state();
    }
};

// ---------------------------------------------------------------------------
// HTTP server
// ---------------------------------------------------------------------------
class MgHttpServer {
public:
    MgHttpServer(MgServerOptions opts, MgEngine& engine, ServerStats& stats)
        : opts_(std::move(opts)), engine_(engine), stats_(stats) {}

    void request_stop() { stop_.store(true, std::memory_order_relaxed); }

    bool run(std::string& err) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) {
            err = "socket() failed";
            return false;
        }
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(uint16_t(opts_.port));
        if (::inet_pton(AF_INET, opts_.host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            err = "invalid listen host: " + opts_.host;
            return false;
        }
        if (::bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            err = "bind() failed on " + opts_.host + ":" + std::to_string(opts_.port) + ": " +
                  std::strerror(errno);
            ::close(fd);
            return false;
        }
        if (::listen(fd, 128) != 0) {
            err = "listen() failed";
            ::close(fd);
            return false;
        }
        collector_.start();
        std::fprintf(stderr, "[mg-server] listening on http://%s:%d (served model: %s)\n",
                     opts_.host.c_str(), opts_.port, opts_.served_model.c_str());
        while (!stop_.load()) {
            pollfd p{};
            p.fd = fd;
            p.events = POLLIN;
            const int pr = ::poll(&p, 1, 100);
            if (pr <= 0) continue;
            sockaddr_in caddr{};
            socklen_t clen = sizeof(caddr);
            const int cfd = ::accept(fd, reinterpret_cast<sockaddr*>(&caddr), &clen);
            if (cfd < 0) continue;
            int nodelay = 1;
            ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
            {
                std::lock_guard<std::mutex> lk(conn_mu_);
                ++active_conns_;
            }
            // One detached connection thread per client: /health, /stats,
            // /v1/stats, /metrics and /v1/models stay responsive while a
            // generation request is prefilling or streaming tokens.
            std::thread([this, cfd]() {
                handle_connection(cfd);
                ::close(cfd);
                bool done = false;
                {
                    std::lock_guard<std::mutex> lk(conn_mu_);
                    done = (--active_conns_ == 0);
                }
                if (done) conn_cv_.notify_all();
            }).detach();
        }
        {
            std::unique_lock<std::mutex> lk(conn_mu_);
            conn_cv_.wait(lk, [this]() { return active_conns_ == 0; });
        }
        collector_.stop();
        ::close(fd);
        return true;
    }

private:
    bool check_auth(const HttpRequest& req) const {
        return q4::http_security::bearer_authorized(req.header("authorization"), opts_.api_key);
    }

    Json health_json() const {
        Json j = Json::object();
        j.set("status", Json::str("ok"));
        j.set("engine", Json::str("mg"));
        j.set("model", Json::str(opts_.served_model));
        j.set("max_ctx", Json::integer(opts_.max_ctx));
        j.set("kv_mode", Json::str(opts_.kv_mode));
        j.set("dflash_configured", Json::boolean(engine_.dflash_configured()));
        j.set("dflash_loaded", Json::boolean(engine_.dflash_loaded()));
        j.set("suffix_enabled", Json::boolean(engine_.suffix_enabled()));
        j.set("spec_active", Json::boolean(engine_.spec_active()));
        j.set("adaptive_t", Json::boolean(engine_.adaptive_t()));
        j.set("drafter", Json::str(engine_.drafter_label()));
        j.set("prefill", Json::str(engine_.prefill_label()));
        const bool vision_on = engine_.vision_ready();
        j.set("vision", Json::boolean(vision_on));
        j.set("vision_mode", Json::str(vision_on ? "dynamic" : "disabled"));
        {
            const mg::vision::MkVisionCacheStats vs = stats_.vision_cache_snapshot();
            Json vc = Json::object();
            vc.set("hits", Json::integer(int64_t(vs.hits)));
            vc.set("misses", Json::integer(int64_t(vs.misses)));
            vc.set("evictions", Json::integer(int64_t(vs.evictions)));
            vc.set("entries", Json::integer(int64_t(vs.entries)));
            vc.set("bytes", Json::integer(int64_t(vs.bytes)));
            j.set("vision_cache", std::move(vc));
        }
        j.set("version", Json::str("0.1.0-m8"));
        return j;
    }

    Json models_json() const {
        Json root = Json::object();
        root.set("object", Json::str("list"));
        Json data = Json::array();
        Json m = Json::object();
        m.set("id", Json::str(opts_.served_model));
        m.set("object", Json::str("model"));
        m.set("created", Json::integer(1767225600));
        m.set("owned_by", Json::str("citrusmaxima"));
        data.push_back(std::move(m));
        root.set("data", std::move(data));
        return root;
    }

    Json stats_json() const {
        const double uptime = now_s() - stats_.started_at;
        Json root = Json::object();
        root.set("object", Json::str("citrusmaxima.stats"));
        root.set("status", Json::str("ok"));
        root.set("engine", Json::str("mg"));
        root.set("model", Json::str("Muse-Glimmer-1.5-30B"));
        root.set("served_model", Json::str(opts_.served_model));
        root.set("model_path", Json::str(opts_.model_path));
        root.set("prefill", Json::str(engine_.prefill_label()));
        root.set("uptime_s", Json::number(uptime));
        // Copy bounded history/request tables under the stats mutex once; live
        // counters/state are lock-free atomics updated by the generation thread.
        std::vector<double> tps_hist_copy;
        std::vector<RecentRequest> recent_copy;
        RecentRequest last_copy;
        bool has_last_copy = false;
        SpecStats spec_copy;
        mg::vision::MkVisionCacheStats vision_copy;
        double last_prefill_ms_c = 0.0;
        double last_decode_ms_c = 0.0;
        double last_prefill_tok_s_c = 0.0;
        double last_effective_prefill_tok_s_c = 0.0;
        {
            std::lock_guard<std::mutex> lk(stats_.mu);
            tps_hist_copy.assign(stats_.tps_hist.begin(), stats_.tps_hist.end());
            recent_copy.assign(stats_.recent.begin(), stats_.recent.end());
            has_last_copy = stats_.has_last;
            if (has_last_copy) last_copy = stats_.last;
            spec_copy = stats_.spec;
            vision_copy = stats_.vision_cache;
            last_prefill_ms_c = stats_.last_prefill_ms;
            last_decode_ms_c = stats_.last_decode_ms;
            last_prefill_tok_s_c = stats_.last_prefill_tok_s;
            last_effective_prefill_tok_s_c = stats_.last_effective_prefill_tok_s;
        }
        const int state_i = stats_.live_state.load(std::memory_order_relaxed);
        const int phase_i = stats_.live_phase.load(std::memory_order_relaxed);
        const char* state_s = state_i == 2 ? "decoding"
                                           : (state_i == 1 ? "prefilling" : "idle");
        const char* phase_s = phase_i == 1 ? "prefill"
                                            : (phase_i == 2 ? "thinking"
                                                            : (phase_i == 3 ? "content"
                                                                            : "idle"));
        const int live_prompt = stats_.live_prompt_tokens.load(std::memory_order_relaxed);
        const int live_gen = stats_.live_gen_tokens.load(std::memory_order_relaxed);
        const int live_prefill_done =
            stats_.live_prefill_done.load(std::memory_order_relaxed);
        const double live_prefill_tps =
            state_i != 0 ? stats_.live_prefill_tps.load(std::memory_order_relaxed)
                         : stats_.last_prefill_tps.load(std::memory_order_relaxed);
        const double live_eff_prefill_tps =
            state_i != 0
                ? stats_.live_effective_prefill_tps.load(std::memory_order_relaxed)
                : stats_.last_effective_prefill_tps.load(std::memory_order_relaxed);
        const double live_prefix_hit_pct =
            stats_.live_prefix_hit_pct.load(std::memory_order_relaxed);
        const double live_decode_tps = stats_.live_decode_tok_s();
        const double live_spec_rate =
            state_i == 2 ? stats_.live_spec_accept_rate.load(std::memory_order_relaxed)
                         : stats_.last_spec_accept_rate.load(std::memory_order_relaxed);
        root.set("state", Json::str(state_s));
        root.set("phase", Json::str(phase_s));
        root.set("live_prefill_done", Json::integer(live_prefill_done));
        root.set("live_gen_tokens", Json::integer(live_gen));
        root.set("live_prompt_tokens", Json::integer(live_prompt));
        Json live = Json::object();
        live.set("prefill_tok_s", Json::number(live_prefill_tps));
        live.set("effective_prefill_tok_s", Json::number(live_eff_prefill_tps));
        live.set("prefill_done_tokens", Json::integer(live_prefill_done));
        live.set("prefill_pct", Json::number(
            live_prompt > 0 ? 100.0 * double(live_prefill_done) / double(live_prompt)
                            : 0.0));
        live.set("decode_tok_s", Json::number(live_decode_tps));
        live.set("spec_accept_rate", Json::number(live_spec_rate));
        live.set("prefix_hit_pct", Json::number(live_prefix_hit_pct));
        live.set("phase", Json::str(phase_s));
        Json hist = Json::array();
        for (double v : tps_hist_copy) hist.push_back(Json::number(v));
        live.set("tps_history", std::move(hist));
        root.set("live", std::move(live));
        {
            Json recent = Json::array();
            for (const auto& r : recent_copy) {
                Json o = Json::object();
                o.set("time", Json::str(r.time));
                o.set("status", Json::str(r.status));
                o.set("prompt", Json::integer(r.prompt));
                o.set("cached", Json::integer(r.cached_tokens));
                o.set("prefix_hit_pct", Json::number(r.prefix_hit_pct));
                o.set("prefill_mode", Json::str(r.prefill_mode));
                o.set("output", Json::integer(r.output));
                o.set("decode_tps", Json::number(r.decode_tps));
                o.set("ttft_s", Json::number(r.ttft_s));
                o.set("duration_s", Json::number(r.duration_s));
                o.set("spec_active", Json::boolean(r.spec_active));
                o.set("spec_accept_rate", Json::number(r.spec_accept_rate));
                o.set("domain", Json::str("general"));
                o.set("domain_id", Json::integer(0));
                o.set("hit_rate", Json::number(0.0));
                o.set("promote_swaps", Json::integer(0));
                recent.push_back(std::move(o));
            }
            root.set("recent_requests", std::move(recent));
            if (has_last_copy) {
                const auto& lr = last_copy;
                Json l = Json::object();
                l.set("id", Json::str("last"));
                l.set("status", Json::str(lr.status));
                l.set("finish_reason", Json::str(lr.finish_reason));
                l.set("prefill_mode", Json::str(lr.prefill_mode));
                l.set("prompt_tokens", Json::integer(lr.prompt));
                l.set("generated_tokens", Json::integer(lr.output));
                l.set("reasoning_tokens", Json::integer(lr.reasoning));
                l.set("cached_tokens", Json::integer(lr.cached_tokens));
                l.set("prefix_hit_pct", Json::number(lr.prefix_hit_pct));
                l.set("temperature", Json::number(lr.temperature));
                l.set("top_p", Json::number(lr.top_p));
                l.set("top_k", Json::integer(lr.top_k));
                l.set("prefill_s", Json::number(last_prefill_ms_c / 1000.0));
                l.set("prefill_tok_s", Json::number(last_prefill_tok_s_c));
                l.set("effective_prefill_tok_s",
                      Json::number(last_effective_prefill_tok_s_c));
                l.set("decode_s", Json::number(last_decode_ms_c / 1000.0));
                l.set("decode_tok_s", Json::number(lr.decode_tps));
                l.set("ttft_s", Json::number(lr.ttft_s));
                l.set("queue_s", Json::number(0.0));
                l.set("duration_s", Json::number(lr.duration_s));
                l.set("spec_active", Json::boolean(lr.spec_active));
                l.set("spec_accept_rate", Json::number(lr.spec_accept_rate));
                l.set("spec_rounds", Json::integer(int64_t(lr.spec_rounds)));
                l.set("spec_proposed", Json::integer(int64_t(lr.spec_proposed)));
                l.set("spec_accepted", Json::integer(int64_t(lr.spec_accepted)));
                l.set("spec_mean_accepted_len",
                      Json::number(lr.spec_mean_accepted_len));
                l.set("spec_draft_ms", Json::number(lr.spec_draft_ms));
                l.set("spec_verify_ms", Json::number(lr.spec_verify_ms));
                l.set("spec_commit_ms", Json::number(lr.spec_commit_ms));
                l.set("vision_ms", Json::number(lr.vision_ms));
                l.set("vision_cache_hit", Json::boolean(lr.vision_cache_hit));
                l.set("vision_tokens", Json::integer(lr.vision_tokens));
                l.set("prefix_hit", Json::boolean(lr.cached_tokens > 0));
                l.set("prefix_hit_tokens", Json::integer(lr.cached_tokens));
                l.set("domain", Json::str("general"));
                l.set("domain_id", Json::integer(0));
                l.set("hit_rate", Json::number(0.0));
                l.set("promote_swaps", Json::integer(0));
                root.set("last_request", std::move(l));
            }
            // Speculative decoding telemetry (per-request + cumulative).
            Json sp = Json::object();
            sp.set("active", Json::boolean(spec_copy.active));
            sp.set("configured_dflash", Json::boolean(spec_copy.dflash));
            sp.set("configured_suffix", Json::boolean(spec_copy.suffix));
            sp.set("rounds", Json::integer(int64_t(spec_copy.rounds)));
            sp.set("dflash_rounds", Json::integer(int64_t(spec_copy.dflash_rounds)));
            sp.set("suffix_rounds", Json::integer(int64_t(spec_copy.suffix_rounds)));
            sp.set("hybrid_rounds", Json::integer(int64_t(spec_copy.hybrid_rounds)));
            sp.set("proposed_drafts", Json::integer(int64_t(spec_copy.proposed)));
            sp.set("accepted_drafts", Json::integer(int64_t(spec_copy.accepted)));
            sp.set("verify_tokens", Json::integer(int64_t(spec_copy.verify_tokens)));
            sp.set("adaptive_t", Json::boolean(engine_.adaptive_t()));
            sp.set("acceptance_rate", Json::number(spec_copy.acceptance_rate));
            sp.set("acceptance_pct", Json::number(spec_copy.acceptance_rate * 100.0));
            sp.set("mean_accepted_len", Json::number(spec_copy.mean_accepted_len));
            sp.set("draft_ms_per_round", Json::number(spec_copy.draft_ms));
            sp.set("verify_ms_per_round", Json::number(spec_copy.verify_ms));
            sp.set("commit_ms_per_round", Json::number(spec_copy.commit_ms));
            sp.set("rounds_total", Json::integer(int64_t(spec_copy.total_rounds)));
            sp.set("proposed_drafts_total", Json::integer(int64_t(spec_copy.total_proposed)));
            sp.set("accepted_drafts_total", Json::integer(int64_t(spec_copy.total_accepted)));
            root.set("spec", std::move(sp));
        }
        // Live GPU / system telemetry (cached background sample; no blocking).
        MgGpuTelemetry g;
        MgSystemTelemetry sys;
        collector_.snapshot(g, sys);
        if (g.valid) {
            Json gpu = Json::object();
            if (!g.name.empty()) gpu.set("name", Json::str(g.name));
            gpu.set("vram_used_bytes", Json::integer(int64_t(g.vram_used_bytes)));
            gpu.set("vram_total_bytes", Json::integer(int64_t(g.vram_total_bytes)));
            if (g.has_util) gpu.set("util_pct", Json::number(g.util_pct));
            if (g.has_temp) gpu.set("temp_c", Json::number(g.temp_c));
            if (g.has_power) gpu.set("power_w", Json::number(g.power_w));
            if (g.has_limit) gpu.set("power_limit_w", Json::number(g.power_limit_w));
            root.set("gpu", std::move(gpu));
        }
        {
            Json s = Json::object();
            if (!sys.cpu_name.empty()) s.set("cpu_name", Json::str(sys.cpu_name));
            s.set("cpu_cores", Json::integer(sys.cpu_cores));
            s.set("cpu_threads", Json::integer(sys.cpu_threads));
            s.set("ram_used_bytes", Json::integer(int64_t(sys.ram_used_bytes)));
            s.set("ram_total_bytes", Json::integer(int64_t(sys.ram_total_bytes)));
            root.set("system", std::move(s));
        }
        {
            const int kv_used = stats_.live_kv_used.load(std::memory_order_relaxed);
            Json kv = Json::object();
            kv.set("used_tokens", Json::integer(kv_used));
            kv.set("max_tokens", Json::integer(engine_.max_ctx()));
            root.set("kv", std::move(kv));
        }
        Json q = Json::object();
        q.set("running", Json::integer(stats_.running.load()));
        q.set("waiting", Json::integer(stats_.waiting.load()));
        q.set("max_queue", Json::integer(1));
        q.set("depth", Json::integer(stats_.waiting.load() + stats_.running.load()));
        root.set("queue", std::move(q));
        Json dr = Json::object();
        dr.set("label", Json::str(engine_.drafter_label()));
        dr.set("dflash_loaded", Json::boolean(engine_.dflash_loaded()));
        dr.set("suffix_enabled", Json::boolean(engine_.suffix_enabled()));
        root.set("drafter", std::move(dr));
        const bool vision_on = engine_.vision_ready();
        root.set("vision", Json::boolean(vision_on));
        root.set("vision_mode", Json::str(vision_on ? "dynamic" : "disabled"));
        {
            const mg::vision::MkVisionCacheStats vs = vision_copy;
            Json vc = Json::object();
            vc.set("hits", Json::integer(int64_t(vs.hits)));
            vc.set("misses", Json::integer(int64_t(vs.misses)));
            vc.set("evictions", Json::integer(int64_t(vs.evictions)));
            vc.set("entries", Json::integer(int64_t(vs.entries)));
            vc.set("bytes", Json::integer(int64_t(vs.bytes)));
            vc.set("max_entries", Json::integer(int64_t(vs.max_entries)));
            vc.set("max_bytes", Json::integer(int64_t(vs.max_bytes)));
            root.set("vision_cache", std::move(vc));
        }
        root.set("requests_total", Json::integer(int64_t(stats_.requests.load())));
        root.set("errors_total", Json::integer(int64_t(stats_.errors.load())));
        root.set("prompt_tokens_total", Json::integer(int64_t(stats_.prompt_tokens.load())));
        root.set("completion_tokens_total",
                 Json::integer(int64_t(stats_.completion_tokens.load())));
        root.set("reasoning_tokens_total",
                 Json::integer(int64_t(stats_.reasoning_tokens.load())));
        root.set("stop_hits_total", Json::integer(int64_t(stats_.stop_hits.load())));
        root.set("cancellations_total", Json::integer(int64_t(stats_.cancellations.load())));
        return root;
    }

    std::string metrics_text() const {
        std::ostringstream o;
        o << "# TYPE citrusmaxima_requests_total counter\n"
          << "citrusmaxima_requests_total " << stats_.requests.load() << "\n"
          << "# TYPE citrusmaxima_errors_total counter\n"
          << "citrusmaxima_errors_total " << stats_.errors.load() << "\n"
          << "# TYPE citrusmaxima_prompt_tokens_total counter\n"
          << "citrusmaxima_prompt_tokens_total " << stats_.prompt_tokens.load() << "\n"
          << "# TYPE citrusmaxima_completion_tokens_total counter\n"
          << "citrusmaxima_completion_tokens_total " << stats_.completion_tokens.load() << "\n"
          << "# TYPE citrusmaxima_stop_hits_total counter\n"
          << "citrusmaxima_stop_hits_total " << stats_.stop_hits.load() << "\n"
          << "# TYPE citrusmaxima_cancellations_total counter\n"
          << "citrusmaxima_cancellations_total " << stats_.cancellations.load() << "\n"
          << "citrusmaxima_queue_depth " << stats_.running.load() << "\n";
        const int state_i = stats_.live_state.load(std::memory_order_relaxed);
        const double spec_rate =
            state_i == 2 ? stats_.live_spec_accept_rate.load(std::memory_order_relaxed)
                         : stats_.last_spec_accept_rate.load(std::memory_order_relaxed);
        const double decode_tps = stats_.live_decode_tok_s();
        const int kv_used_tokens = stats_.live_kv_used.load(std::memory_order_relaxed);
        o << "# TYPE citrusmaxima_spec_accept_rate gauge\n"
          << "citrusmaxima_spec_accept_rate " << spec_rate << "\n"
          << "# TYPE citrusmaxima_decode_tok_s gauge\n"
          << "citrusmaxima_decode_tok_s " << decode_tps << "\n"
          << "# TYPE citrusmaxima_kv_used_tokens gauge\n"
          << "citrusmaxima_kv_used_tokens " << kv_used_tokens << "\n"
          << "# TYPE citrusmaxima_kv_max_tokens gauge\n"
          << "citrusmaxima_kv_max_tokens " << engine_.max_ctx() << "\n"
          << "# TYPE citrusmaxima_prefix_hit_pct gauge\n"
          << "citrusmaxima_prefix_hit_pct "
          << stats_.live_prefix_hit_pct.load(std::memory_order_relaxed) << "\n";
        return o.str();
    }

    void handle_connection(int fd) {
        HttpRequest req;
        std::string err;
        if (!read_http_request(fd, req, 30000, err)) {
            HttpResponder r(fd);
            r.send_error(400, err);
            return;
        }
        HttpResponder resp(fd, opts_.cors_origin, req.header("Origin"));
        if (!q4::http_security::host_header_allowed(req.header("Host"),
                                                    req.has_header("Host"), opts_.host,
                                                    opts_.allowed_hosts)) {
            stats_.errors.fetch_add(1);
            resp.send_error(403, "forbidden host header");
            return;
        }
        if (req.method == "OPTIONS") {
            resp.send_no_content();
            return;
        }
        if (req.path == "/health" || req.path == "/stats" || req.path == "/v1/stats" ||
            req.path == "/metrics" || req.path == "/v1/models") {
            // Public endpoints (unauthenticated even when API key is set).
        } else if (!check_auth(req)) {
            stats_.errors.fetch_add(1);
            resp.send_error(401, "invalid or missing Authorization: Bearer API key",
                            "authentication_error", "WWW-Authenticate: Bearer\r\n");
            return;
        }
        if (req.path == "/health" && req.method == "GET") {
            resp.send_json(200, health_json());
        } else if (req.path == "/v1/models" && req.method == "GET") {
            resp.send_json(200, models_json());
        } else if ((req.path == "/stats" || req.path == "/v1/stats") &&
                   req.method == "GET") {
            resp.send_json(200, stats_json());
        } else if (req.path == "/metrics" && req.method == "GET") {
            resp.send_raw(200, metrics_text(), "text/plain; version=0.0.4; charset=utf-8");
        } else if (req.path == "/v1/chat/completions" && req.method == "POST") {
            handle_chat(req, resp);
        } else if (req.path == "/v1/completions" && req.method == "POST") {
            handle_completions(req, resp);
        } else {
            resp.send_error(404, "not found");
        }
    }

    struct StreamCtx {
        HttpResponder* resp = nullptr;
        bool stream = false;
        bool include_usage = false;
        bool headers_sent = false;
        bool client_gone = false;
        std::string id;
        std::string model;
        int64_t created = 0;
        std::function<bool(const Json&)> send_chunk;
        std::function<bool(std::string_view)> send_sse;
    };

    static bool stream_send(StreamCtx& sc, const Json& chunk) {
        if (!sc.stream) return true;
        if (sc.client_gone) return false;
        if (!sc.headers_sent) {
            if (!sc.resp->start_sse()) {
                sc.client_gone = true;
                return false;
            }
            sc.headers_sent = true;
        }
        if (sc.resp->client_closed()) {
            sc.client_gone = true;
            return false;
        }
        if (!sc.resp->write_sse_json(chunk)) {
            sc.client_gone = true;
            return false;
        }
        return true;
    }

    bool parse_gen_params(const Json& body, MgGenParams& gp, std::string& err) const {
        gp.max_tokens = opts_.default_max_tokens;
        if (const Json* mt = body.find("max_completion_tokens")) {
            if (mt->is_number()) gp.max_tokens = int(mt->as_int(opts_.default_max_tokens));
        } else if (const Json* mt = body.find("max_tokens")) {
            if (mt->is_number()) gp.max_tokens = int(mt->as_int(opts_.default_max_tokens));
        }
        if (gp.max_tokens < 1) gp.max_tokens = 1;
        if (gp.max_tokens > opts_.max_ctx - 1) gp.max_tokens = opts_.max_ctx - 1;
        gp.temperature = opts_.default_temperature;
        if (const Json* t = body.find("temperature")) {
            if (t->is_number()) gp.temperature = t->as_double();
        }
        if (gp.temperature < 0.0) gp.temperature = 0.0;
        gp.top_p = opts_.default_top_p;
        if (const Json* p = body.find("top_p")) {
            if (p->is_number()) gp.top_p = p->as_double();
        }
        gp.top_k = opts_.default_top_k;
        if (const Json* k = body.find("top_k")) {
            if (k->is_number()) gp.top_k = int(k->as_int());
        }
        gp.seed = -1;
        if (const Json* s = body.find("seed")) {
            if (s->is_number()) gp.seed = s->as_int();
        }
        if (const Json* ie = body.find("ignore_eos")) {
            if (ie->is_bool()) gp.ignore_eos = ie->b;
        }
        gp.stop_ids.clear();
        if (const Json* st = body.find("stop")) {
            auto add_stop = [&](const std::string& s) {
                if (s.empty()) return;
                // Text stop strings are handled by MgStopDetector in the HTTP layer;
                // token stop ids can be supplied via stop_token_ids.
            };
            if (st->is_string()) add_stop(st->s);
            else if (st->is_array()) {
                for (const auto& e : st->arr) {
                    if (e.is_string()) add_stop(e.s);
                }
            }
        }
        if (const Json* sti = body.find("stop_token_ids")) {
            if (sti->is_array()) {
                for (const auto& e : sti->arr) {
                    if (e.is_number()) gp.stop_ids.push_back(uint32_t(e.as_int()));
                }
            }
        }
        (void)err;
        return true;
    }

    std::vector<std::string> collect_stop_strings(const Json& body) const {
        std::vector<std::string> stops;
        if (const Json* st = body.find("stop")) {
            if (st->is_string()) {
                if (!st->s.empty()) stops.push_back(st->s);
            } else if (st->is_array()) {
                for (const auto& e : st->arr) {
                    if (e.is_string() && !e.s.empty()) stops.push_back(e.s);
                }
            }
        }
        return stops;
    }

    void handle_chat(const HttpRequest& req, HttpResponder& resp) {
        const auto t_req0 = Clock::now();
        const int64_t created = unix_now();
        const std::string id = random_id("chatcmpl-");
        Json body;
        std::string err;
        if (!q4::server::parse_json(req.body, body, err) || !body.is_object()) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, "invalid JSON body: " + err);
            return;
        }
        const Json* msgs = body.find("messages");
        if (!msgs || !msgs->is_array()) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, "messages array is required");
            return;
        }
        std::vector<std::string> image_refs;
        if (!collect_image_refs(*msgs, image_refs, err)) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, err);
            return;
        }
        if (!image_refs.empty() && !engine_.vision_ready()) {
            stats_.errors.fetch_add(1);
            resp.send_error(400,
                            "image input requires --mmproj <path> (dynamic vision disabled on "
                            "this server)",
                            "unsupported_content");
            return;
        }
        mg::srv::MgRenderOptions ro;
        ro.reasoning_effort = opts_.reasoning_effort;
        const Json* re = body.find("reasoning_effort");
        if (!re) re = body.find("reasoningEffort");
        if (!re) {
            if (const Json* rj = body.find("reasoning"); rj && rj->is_object()) {
                re = rj->find("effort");
            }
        }
        if (re && re->is_string()) ro.reasoning_effort = re->s;
        if (!mg::srv::valid_reasoning_effort(ro.reasoning_effort)) {
            stats_.errors.fetch_add(1);
            resp.send_error(400,
                            "Unsupported reasoning_effort: " + ro.reasoning_effort +
                                ". Expected one of: low, medium, high, xhigh.");
            return;
        }
        ro.cutoff_date = opts_.cutoff_date;
        ro.current_date = opts_.current_date;
        ro.add_generation_prompt = true;
        const Json* tools = body.find("tools");
        if (tools && tools->is_array()) ro.tools = tools;
        const Json* rf = body.find("response_format");
        if (rf && rf->is_object()) ro.response_format = rf;

        std::string prompt_text;
        if (!mg::srv::render_chat(*msgs, ro, prompt_text, err)) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, err);
            return;
        }
        const mg::MgTokenizer& tk = engine_.tokenizer();
        std::vector<uint32_t> prompt = tk.tokenize(prompt_text, false, true);
        if (prompt.empty()) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, "rendered prompt tokenized to empty sequence");
            return;
        }
        std::unique_lock<std::mutex> engine_lk(engine_mu_, std::defer_lock);
        LiveRequestReset live_reset{&stats_, false};
        auto acquire_engine = [&]() {
            if (engine_lk.owns_lock()) return;
            stats_.waiting.fetch_add(1, std::memory_order_relaxed);
            engine_lk.lock();
            stats_.waiting.fetch_sub(1, std::memory_order_relaxed);
        };
        // M4 multimodal: encode referenced images (host-mmap encoder, SHA-256
        // RAM LRU cache, transient GPU workspace freed before returning = 0 MiB
        // idle VRAM), expand each rendered <|patch|> placeholder into n_merged
        // consecutive patch tokens and record embedding spans in prompt coords.
        std::vector<mg::vision::MkVisionEncodeResult> vision_encs;
        std::vector<mg::MgVisionSpan> vision_spans;
        double vision_wall_ms = 0.0;
        bool vision_all_hit = false;
        int vision_tokens = 0;
        if (!image_refs.empty()) {
            acquire_engine();
            stats_.begin_request(int(prompt.size()));
            live_reset.armed = true;
            const size_t n_img = image_refs.size();
            const double tv0 = now_s();
            vision_encs.reserve(n_img);
            size_t hit_count = 0;
            int merged_total = 0;
            mg::vision::MgVisionEncoder* encp = engine_.vision_encoder();
            for (size_t i = 0; i < n_img; ++i) {
                mg::vision::MkVisionEncodeResult enc;
                std::string verr;
                const double te0 = now_s();
                if (!encp || !encp->encode_image_ref(image_refs[i], enc, verr,
                                                     opts_.image_root)) {
                    stats_.errors.fetch_add(1);
                    resp.send_error(400, "image encode (" + std::to_string(i) + "): " +
                                             (verr.empty() ? "failed" : verr));
                    return;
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
                vision_encs.push_back(std::move(enc));
                stats_.set_vision_cache(engine_.vision_cache_stats());
            }
            std::vector<int> patch_pos;
            for (size_t i = 0; i < prompt.size(); ++i) {
                if (prompt[i] == mg::kTokPatch) patch_pos.push_back(int(i));
            }
            if (patch_pos.size() != vision_encs.size()) {
                stats_.errors.fetch_add(1);
                resp.send_error(400,
                                "image prompt expansion: <|patch|> placeholder count (" +
                                    std::to_string(patch_pos.size()) +
                                    ") does not match image parts (" +
                                    std::to_string(vision_encs.size()) + ")");
                return;
            }
            std::vector<uint32_t> expanded;
            expanded.reserve(prompt.size() + size_t(merged_total));
            vision_spans.reserve(vision_encs.size());
            size_t img_idx = 0;
            for (uint32_t tok : prompt) {
                if (tok == mg::kTokPatch) {
                    const mg::vision::MkVisionEncodeResult& enc = vision_encs[img_idx++];
                    const int n = enc.n_merged;
                    if (n <= 0 ||
                        enc.embedding.rows.size() !=
                            size_t(n) * size_t(mg::vision::kProjection)) {
                        stats_.errors.fetch_add(1);
                        resp.send_error(500, "vision embedding shape mismatch");
                        return;
                    }
                    mg::MgVisionSpan sp;
                    sp.start = int(expanded.size());
                    sp.count = n;
                    sp.rows = enc.embedding.rows.data();
                    vision_spans.push_back(sp);
                    expanded.insert(expanded.end(), size_t(n), mg::kTokPatch);
                } else {
                    expanded.push_back(tok);
                }
            }
            if (expanded.size() >= size_t(opts_.max_ctx)) {
                stats_.errors.fetch_add(1);
                resp.send_error(
                    400, "prompt exceeds max_ctx after image expansion (" +
                             std::to_string(expanded.size()) + " >= " +
                             std::to_string(opts_.max_ctx) + ")");
                return;
            }
            prompt = std::move(expanded);
            stats_.set_live_prompt_tokens(int(prompt.size()));
            stats_.set_vision_cache(engine_.vision_cache_stats());
            vision_wall_ms = (now_s() - tv0) * 1000.0;
            vision_all_hit = hit_count == n_img;
            vision_tokens = merged_total;
            std::fprintf(stderr,
                         "[mg-server] vision request: images=%zu cache_hits=%zu "
                         "vision_tokens=%d prompt_tokens=%zu encode_wall_ms=%.1f\n",
                         n_img, hit_count, merged_total, prompt.size(), vision_wall_ms);
            std::fflush(stderr);
        }
        MgGenParams gp;
        parse_gen_params(body, gp, err);
        const std::vector<std::string> stops = collect_stop_strings(body);
        mg::srv::MgStopDetector stop_filter(stops);
        bool stream = false;
        if (const Json* sj = body.find("stream"); sj && sj->is_bool()) stream = sj->b;
        bool include_usage = false;
        if (const Json* so = body.find("stream_options"); so && so->is_object()) {
            include_usage = so->get_bool("include_usage", false);
        }
        const std::string model_id = body.get_string("model", opts_.served_model);

        StreamCtx sc;
        sc.resp = &resp;
        sc.stream = stream;
        sc.include_usage = include_usage;
        sc.id = id;
        sc.model = model_id;
        sc.created = created;

        // Streaming state.
        if (stream) {
            Json role = mg::srv::mg_chat_chunk_role(id, model_id, created);
            if (!stream_send(sc, role)) return;
        }
        mg::srv::MgAssistantParser parser;
        parser.reset();
        bool stop_hit = false;
        std::string full_content;
        std::string full_reasoning;
        size_t sent_tool_calls = 0;

        auto emit_content = [&](const std::string& delta) -> bool {
            if (delta.empty()) return true;
            if (stop_filter.has_stops()) {
                const std::string safe = stop_filter.feed(delta);
                if (!safe.empty()) {
                    if (stream) {
                        Json d = Json::object();
                        d.set("content", Json::str(safe));
                        Json ch = mg::srv::mg_chat_chunk_delta(id, model_id, created, d, false);
                        if (!stream_send(sc, ch)) return false;
                    }
                    full_content += safe;
                }
                if (stop_filter.stopped()) {
                    stop_hit = true;
                    return false;
                }
            } else {
                if (stream) {
                    Json d = Json::object();
                    d.set("content", Json::str(delta));
                    Json ch = mg::srv::mg_chat_chunk_delta(id, model_id, created, d, false);
                    if (!stream_send(sc, ch)) return false;
                }
                full_content += delta;
            }
            return true;
        };
        auto emit_reasoning = [&](const std::string& delta) -> bool {
            if (delta.empty()) return true;
            full_reasoning += delta;
            if (stream) {
                Json d = Json::object();
                d.set("reasoning_content", Json::str(delta));
                Json ch = mg::srv::mg_chat_chunk_delta(id, model_id, created, d, false);
                if (!stream_send(sc, ch)) return false;
            }
            return true;
        };

        MgGenResult gr;
        struct Cb {
            decltype(&emit_content) ec;
            decltype(&emit_reasoning) er;
            mg::srv::MgAssistantParser* parser;
            const mg::MgTokenizer* tk;
            size_t* sent_tc;
            StreamCtx* sc;
            std::string id;
            std::string model_id;
            int64_t created;
            bool* aborted;
            ServerStats* stats;
            bool operator()(uint32_t tok) const {
                const std::string piece = tk->token_bytes(tok);
                const auto d = parser->feed(piece);
                if (stats) {
                    if (!d.reasoning.empty()) stats->note_thinking();
                    if (!d.content.empty()) stats->note_content();
                }
                if (!(*er)(d.reasoning)) { *aborted = true; return false; }
                if (!(*ec)(d.content)) { *aborted = true; return false; }
                if (d.tool_calls_changed && parser->tool_calls().size() > *sent_tc) {
                    *sent_tc = parser->tool_calls().size();
                    if (stats) stats->note_content();
                }
                return true;
            }
        };
        bool aborted = false;
        Cb cb{&emit_content, &emit_reasoning, &parser, &tk, &sent_tool_calls, &sc,
              id, model_id, created, &aborted, &stats_};
        if (!live_reset.armed) {
            acquire_engine();
            stats_.begin_request(int(prompt.size()));
            live_reset.armed = true;
        } else {
            stats_.set_live_prompt_tokens(int(prompt.size()));
        }
        int live_emitted = 0;
        auto token_cb = [&](uint32_t tok) -> bool {
            stats_.note_token(++live_emitted);
            return cb(tok);
        };
        auto progress_cb = [&](const MgGenProgress& p) {
            if (!p.prefill_complete) {
                stats_.update_prefill(p.prefill_done, p.prefill_total,
                                      p.prefill_elapsed_s, p.cached_tokens);
                return;
            }
            if (stats_.live_state.load(std::memory_order_relaxed) == 1)
                stats_.finish_prefill(p.prefill_total, p.prefill_elapsed_s,
                                      p.cached_tokens);
            stats_.live_prefix_hit_pct.store(
                p.prefill_total > 0
                    ? 100.0 * double(p.cached_tokens) / double(p.prefill_total)
                    : 0.0,
                std::memory_order_relaxed);
            if (p.rounds > 0 || p.proposed > 0 || p.emitted > 0)
                stats_.update_spec_live(p.emitted, p.rounds, p.proposed, p.accepted);
        };
        const bool ok = engine_.generate(
            prompt, gp, token_cb, gr, err,
            vision_spans.empty() ? nullptr : &vision_spans, progress_cb);
        if (!ok) {
            stats_.errors.fetch_add(1);
            if (stream && !resp.responded()) {
                resp.send_error(500, err, "server_error");
            } else if (stream) {
                Json e = Json::object();
                e.set("error", Json::str(err));
                resp.write_sse_json(e);
                resp.write_sse_raw(mg::srv::mg_sse_done());
                resp.end_stream();
            } else {
                resp.send_error(500, err, "server_error");
            }
            return;
        }
        // Flush parser at end of generation.
        {
            const auto d = parser.finish();
            emit_reasoning(d.reasoning);
            emit_content(d.content);
        }
        if (!stop_filter.stopped()) {
            const std::string tail = stop_filter.finish();
            if (!tail.empty()) {
                if (stream) {
                    Json dj = Json::object();
                    dj.set("content", Json::str(tail));
                    Json ch = mg::srv::mg_chat_chunk_delta(id, model_id, created, dj, false);
                    stream_send(sc, ch);
                }
                full_content += tail;
            }
        }
        if (stop_filter.stopped()) stop_hit = true;
        if (gr.cancelled && !stop_hit && sc.client_gone) {
            stats_.cancellations.fetch_add(1);
        }
        // Stop-sequence hits are normal completions, never client cancellations.
        if (stop_hit) gr.cancelled = false;
        bool any_tool_calls = !parser.tool_calls().empty();
        mg::srv::MgFinishState fs;
        fs.cancelled = gr.cancelled;
        fs.stop_hit = stop_hit;
        fs.hit_length = gr.hit_length;
        fs.stopped_eos = gr.stopped_eos;
        fs.any_tool_calls = any_tool_calls;
        mg::srv::mg_normalize_stop_cancel(fs);
        std::string finish_reason = mg::srv::mg_finish_reason(fs);
        if (sc.client_gone) finish_reason = "cancelled";
        const int reasoning_tokens = int(std::count_if(
            full_reasoning.begin(), full_reasoning.end(),
            [](unsigned char c) { return c == ' '; }));  // proxy token count
        const int completion_tokens = gr.emitted;
        const auto t_req1 = Clock::now();
        const double total_s = std::chrono::duration<double>(t_req1 - t_req0).count();

        Json tool_calls_json = mg::srv::mg_tool_calls_to_openai(parser.tool_calls());
        if (stream) {
            if (any_tool_calls) {
                Json d = Json::object();
                Json arr = Json::array();
                int idx = 0;
                for (const auto& tc : tool_calls_json.arr) {
                    Json o = Json::object();
                    o.set("index", Json::integer(idx++));
                    o.set("id", Json::str(tc.get_string("id")));
                    o.set("type", Json::str("function"));
                    o.set("function", *tc.find("function"));
                    arr.push_back(std::move(o));
                }
                d.set("tool_calls", std::move(arr));
                Json ch = mg::srv::mg_chat_chunk_delta(id, model_id, created, d, false);
                stream_send(sc, ch);
            }
            Json fin = mg::srv::mg_chat_chunk_finish(id, model_id, created, finish_reason);
            stream_send(sc, fin);
            if (include_usage) {
                Json u = Json::object();
                Json usage = mg::srv::mg_usage_json(int(prompt.size()), completion_tokens,
                                                     reasoning_tokens);
                u.set("choices", Json::array());
                u.set("usage", std::move(usage));
                stream_send(sc, u);
            }
            resp.write_sse_raw(mg::srv::mg_sse_done());
            resp.end_stream();
        } else {
            Json out = mg::srv::mg_chat_completion_json(
                id, model_id, created, full_content, full_reasoning, tool_calls_json,
                finish_reason, int(prompt.size()), completion_tokens, reasoning_tokens);
            // Extra non-standard telemetry fields (harmless for OpenAI clients).
            Json timings = Json::object();
            timings.set("prefill_ms", Json::number(gr.prefill_s * 1000.0));
            timings.set("decode_ms", Json::number(gr.decode_s * 1000.0));
            timings.set("decode_tok_s", Json::number(gr.decode_tok_s));
            out.set("timings", std::move(timings));
            resp.send_json(200, out);
        }
        stats_.requests.fetch_add(1);
        stats_.prompt_tokens.fetch_add(uint64_t(prompt.size()));
        stats_.completion_tokens.fetch_add(uint64_t(completion_tokens));
        stats_.reasoning_tokens.fetch_add(uint64_t(reasoning_tokens));
        if (stop_hit) stats_.stop_hits.fetch_add(1);
        RecentRequest rr;
        rr.time = local_time_string();
        rr.status = (gr.cancelled || sc.client_gone) ? "cancelled" : "ok";
        rr.finish_reason = finish_reason;
        rr.prompt = int(prompt.size());
        rr.output = completion_tokens;
        rr.reasoning = reasoning_tokens;
        rr.decode_tps = gr.decode_tok_s;
        rr.ttft_s = gr.ttft_s;
        rr.duration_s = total_s;
        rr.temperature = gp.temperature;
        rr.top_p = gp.top_p;
        rr.top_k = gp.top_k;
        rr.cached_tokens = gr.cached_tokens;
        rr.prefix_hit_pct = gr.prefix_hit_pct;
        rr.prefill_mode = gr.prefill_mode;
        rr.prefill_tok_s = gr.prefill_s > 1e-9
                               ? double(prompt.size() - gr.cached_tokens) / gr.prefill_s
                               : 0.0;
        rr.effective_prefill_tok_s =
            gr.prefill_s > 1e-9 ? double(prompt.size()) / gr.prefill_s : 0.0;
        rr.spec_active = gr.spec_active;
        rr.spec_accept_rate = gr.spec_accept_rate;
        rr.spec_rounds = gr.spec_rounds;
        rr.spec_proposed = gr.spec_proposed;
        rr.spec_accepted = gr.spec_accepted;
        rr.spec_mean_accepted_len = gr.spec_mean_accepted_len;
        rr.spec_draft_ms = gr.spec_rounds ? gr.spec_draft_ms / double(gr.spec_rounds) : 0.0;
        rr.spec_verify_ms = gr.spec_rounds ? gr.spec_verify_ms / double(gr.spec_rounds) : 0.0;
        rr.spec_commit_ms = gr.spec_rounds ? gr.spec_commit_ms / double(gr.spec_rounds) : 0.0;
        rr.vision_ms = vision_wall_ms;
        rr.vision_cache_hit = vision_all_hit;
        rr.vision_tokens = vision_tokens;
        stats_.record(rr);
        stats_.record_spec(gr.spec_active, gr.spec_rounds, gr.spec_dflash_rounds,
                           gr.spec_suffix_rounds, gr.spec_hybrid_rounds, gr.spec_proposed,
                           gr.spec_accepted, gr.spec_verify_tokens, gr.spec_draft_ms,
                           gr.spec_verify_ms, gr.spec_commit_ms, gr.spec_accept_rate,
                           gr.spec_mean_accepted_len);
        const double prefill_tok_s =
            gr.prefill_s > 1e-9 ? double(prompt.size() - gr.cached_tokens) / gr.prefill_s
                                : 0.0;
        const double effective_prefill_tok_s =
            gr.prefill_s > 1e-9 ? double(prompt.size()) / gr.prefill_s : 0.0;
        {
            std::lock_guard<std::mutex> lk(stats_.mu);
            stats_.last_prefill_ms = gr.prefill_s * 1000.0;
            stats_.last_decode_ms = gr.decode_s * 1000.0;
            stats_.last_tok_s = gr.decode_tok_s;
            stats_.last_ttft_s = gr.ttft_s;
            stats_.last_prompt_tokens = int(prompt.size());
            stats_.last_completion_tokens = completion_tokens;
            stats_.last_kv_used = engine_.kv_used_tokens();
            stats_.last_prefill_tok_s = prefill_tok_s;
            stats_.last_effective_prefill_tok_s = effective_prefill_tok_s;
            if (gr.decode_tok_s > 0.0) {
                stats_.tps_hist.push_front(gr.decode_tok_s);
                while (stats_.tps_hist.size() > 32) stats_.tps_hist.pop_back();
            }
        }
        stats_.last_decode_tps.store(gr.decode_tok_s, std::memory_order_relaxed);
        stats_.last_prefill_tps.store(prefill_tok_s, std::memory_order_relaxed);
        stats_.last_effective_prefill_tps.store(effective_prefill_tok_s,
                                                std::memory_order_relaxed);
        stats_.last_spec_accept_rate.store(gr.spec_accept_rate,
                                           std::memory_order_relaxed);
        stats_.live_prompt_tokens.store(int(prompt.size()), std::memory_order_relaxed);
        stats_.live_gen_tokens.store(completion_tokens, std::memory_order_relaxed);
        stats_.live_prefill_done.store(int(prompt.size()), std::memory_order_relaxed);
        stats_.live_prefill_tps.store(prefill_tok_s, std::memory_order_relaxed);
        stats_.live_effective_prefill_tps.store(effective_prefill_tok_s,
                                                std::memory_order_relaxed);
        stats_.live_prefix_hit_pct.store(gr.prefix_hit_pct,
                                        std::memory_order_relaxed);
        stats_.live_spec_accept_rate.store(gr.spec_accept_rate,
                                          std::memory_order_relaxed);
        stats_.live_kv_used.store(engine_.kv_used_tokens(), std::memory_order_relaxed);
        stats_.set_vision_cache(engine_.vision_cache_stats());
        std::fprintf(stderr,
                     "[mg-server] chat finish %s prompt_tokens=%zu completion_tokens=%d "
                     "decode_tok_s=%.2f\n",
                     finish_reason.c_str(), prompt.size(), completion_tokens, gr.decode_tok_s);
    }

    void handle_completions(const HttpRequest& req, HttpResponder& resp) {
        const auto t_req0 = Clock::now();
        const int64_t created = unix_now();
        const std::string id = random_id("cmpl-");
        Json body;
        std::string err;
        if (!q4::server::parse_json(req.body, body, err) || !body.is_object()) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, "invalid JSON body: " + err);
            return;
        }
        const Json* prompt_j = body.find("prompt");
        if (!prompt_j) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, "prompt is required");
            return;
        }
        const mg::MgTokenizer& tk = engine_.tokenizer();
        std::vector<uint32_t> prompt;
        if (prompt_j->is_string()) {
            prompt = tk.tokenize(prompt_j->s, true, true);
        } else if (prompt_j->is_array()) {
            for (const auto& e : prompt_j->arr) {
                if (e.is_number()) prompt.push_back(uint32_t(e.as_int()));
            }
        } else {
            stats_.errors.fetch_add(1);
            resp.send_error(400, "prompt must be a string or token-id array");
            return;
        }
        if (prompt.empty()) {
            stats_.errors.fetch_add(1);
            resp.send_error(400, "prompt tokenized to empty sequence");
            return;
        }
        std::unique_lock<std::mutex> engine_lk(engine_mu_, std::defer_lock);
        LiveRequestReset live_reset{&stats_, false};
        auto acquire_engine = [&]() {
            if (engine_lk.owns_lock()) return;
            stats_.waiting.fetch_add(1, std::memory_order_relaxed);
            engine_lk.lock();
            stats_.waiting.fetch_sub(1, std::memory_order_relaxed);
        };
        MgGenParams gp;
        parse_gen_params(body, gp, err);
        const std::vector<std::string> stops = collect_stop_strings(body);
        mg::srv::MgStopDetector stop_filter(stops);
        bool stream = false;
        if (const Json* sj = body.find("stream"); sj && sj->is_bool()) stream = sj->b;
        bool include_usage = false;
        if (const Json* so = body.find("stream_options"); so && so->is_object()) {
            include_usage = so->get_bool("include_usage", false);
        }
        const std::string model_id = body.get_string("model", opts_.served_model);
        if (stream) {
            if (!resp.start_sse()) return;
        }
        std::string full_text;
        bool stop_hit = false;
        bool aborted = false;
        struct Cb {
            const mg::MgTokenizer* tk;
            mg::srv::MgStopDetector* sf;
            HttpResponder* resp;
            StreamCtx* sc;
            std::string* full;
            bool stream;
            bool* aborted;
            std::string id;
            std::string model_id;
            int64_t created;
            bool operator()(uint32_t tok) const {
                if (tk->is_special(tok)) return true;  // control tokens omitted
                const std::string piece = tk->token_bytes(tok);
                std::string safe;
                if (sf->has_stops()) {
                    safe = sf->feed(piece);
                    if (sf->stopped()) {
                        if (!safe.empty()) {
                            if (stream) {
                                Json d = Json::object();
                                d.set("text", Json::str(safe));
                                Json ch = Json::object();
                                ch.set("id", Json::str(id));
                                ch.set("object", Json::str("text_completion"));
                                ch.set("created", Json::integer(created));
                                ch.set("model", Json::str(model_id));
                                Json chs = Json::array();
                                Json c0 = Json::object();
                                c0.set("index", Json::integer(0));
                                c0.set("text", Json::str(safe));
                                c0.set("finish_reason", Json::null());
                                chs.push_back(std::move(c0));
                                ch.set("choices", std::move(chs));
                                if (!sc->resp->write_sse_json(ch)) *aborted = true;
                            }
                            *full += safe;
                        }
                        return false;
                    }
                } else {
                    safe = piece;
                }
                if (!safe.empty()) {
                    *full += safe;
                    if (stream) {
                        Json ch = Json::object();
                        ch.set("id", Json::str(id));
                        ch.set("object", Json::str("text_completion"));
                        ch.set("created", Json::integer(created));
                        ch.set("model", Json::str(model_id));
                        Json chs = Json::array();
                        Json c0 = Json::object();
                        c0.set("index", Json::integer(0));
                        c0.set("text", Json::str(safe));
                        c0.set("finish_reason", Json::null());
                        chs.push_back(std::move(c0));
                        ch.set("choices", std::move(chs));
                        if (!sc->resp->write_sse_json(ch)) {
                            *aborted = true;
                            return false;
                        }
                        if (sc->resp->client_closed()) {
                            *aborted = true;
                            return false;
                        }
                    }
                }
                return true;
            }
        };
        StreamCtx sc;
        sc.resp = &resp;
        sc.stream = stream;
        sc.include_usage = include_usage;
        sc.id = id;
        sc.model = model_id;
        sc.created = created;
        sc.headers_sent = stream;
        Cb cb{&tk, &stop_filter, &resp, &sc, &full_text, stream, &aborted, id, model_id, created};
        MgGenResult gr;
        acquire_engine();
        stats_.begin_request(int(prompt.size()));
        live_reset.armed = true;
        int live_emitted = 0;
        auto token_cb = [&](uint32_t tok) -> bool {
            stats_.note_token(++live_emitted);
            stats_.note_content();
            return cb(tok);
        };
        auto progress_cb = [&](const MgGenProgress& p) {
            if (!p.prefill_complete) {
                stats_.update_prefill(p.prefill_done, p.prefill_total,
                                      p.prefill_elapsed_s, p.cached_tokens);
                return;
            }
            if (stats_.live_state.load(std::memory_order_relaxed) == 1)
                stats_.finish_prefill(p.prefill_total, p.prefill_elapsed_s,
                                      p.cached_tokens);
            stats_.live_prefix_hit_pct.store(
                p.prefill_total > 0
                    ? 100.0 * double(p.cached_tokens) / double(p.prefill_total)
                    : 0.0,
                std::memory_order_relaxed);
            if (p.rounds > 0 || p.proposed > 0 || p.emitted > 0)
                stats_.update_spec_live(p.emitted, p.rounds, p.proposed, p.accepted);
        };
        const bool ok = engine_.generate(prompt, gp, token_cb, gr, err, nullptr, progress_cb);
        if (!ok) {
            stats_.errors.fetch_add(1);
            if (stream) {
                Json e = Json::object();
                e.set("error", Json::str(err));
                resp.write_sse_json(e);
                resp.write_sse_raw(mg::srv::mg_sse_done());
                resp.end_stream();
            } else {
                resp.send_error(500, err, "server_error");
            }
            return;
        }
        if (!stop_filter.stopped()) {
            const std::string tail = stop_filter.finish();
            if (!tail.empty()) full_text += tail;
        }
        if (stop_filter.stopped()) stop_hit = true;
        if (gr.cancelled && !stop_hit && aborted) stats_.cancellations.fetch_add(1);
        // Stop-sequence hits are normal completions, never client cancellations.
        if (stop_hit) gr.cancelled = false;
        mg::srv::MgFinishState fs;
        fs.cancelled = gr.cancelled;
        fs.stop_hit = stop_hit;
        fs.hit_length = gr.hit_length;
        fs.stopped_eos = gr.stopped_eos;
        mg::srv::mg_normalize_stop_cancel(fs);
        std::string finish_reason = mg::srv::mg_finish_reason(fs);
        if (aborted) finish_reason = "cancelled";
        if (stream) {
            Json ch = Json::object();
            ch.set("id", Json::str(id));
            ch.set("object", Json::str("text_completion"));
            ch.set("created", Json::integer(created));
            ch.set("model", Json::str(model_id));
            Json chs = Json::array();
            Json c0 = Json::object();
            c0.set("index", Json::integer(0));
            c0.set("text", Json::str(""));
            c0.set("finish_reason", Json::str(finish_reason));
            chs.push_back(std::move(c0));
            ch.set("choices", std::move(chs));
            resp.write_sse_json(ch);
            if (include_usage) {
                Json u = Json::object();
                u.set("choices", Json::array());
                u.set("usage", mg::srv::mg_usage_json(int(prompt.size()), gr.emitted, 0));
                resp.write_sse_json(u);
            }
            resp.write_sse_raw(mg::srv::mg_sse_done());
            resp.end_stream();
        } else {
            Json out = mg::srv::mg_completion_json(id, model_id, created, full_text,
                                                   finish_reason, int(prompt.size()),
                                                   gr.emitted);
            resp.send_json(200, out);
        }
        stats_.requests.fetch_add(1);
        stats_.prompt_tokens.fetch_add(uint64_t(prompt.size()));
        stats_.completion_tokens.fetch_add(uint64_t(gr.emitted));
        if (stop_hit) stats_.stop_hits.fetch_add(1);
        RecentRequest rr;
        rr.time = local_time_string();
        rr.status = aborted ? "cancelled" : "ok";
        rr.finish_reason = finish_reason;
        rr.prompt = int(prompt.size());
        rr.output = gr.emitted;
        rr.decode_tps = gr.decode_tok_s;
        rr.ttft_s = gr.ttft_s;
        rr.duration_s = std::chrono::duration<double>(Clock::now() - t_req0).count();
        rr.temperature = gp.temperature;
        rr.top_p = gp.top_p;
        rr.top_k = gp.top_k;
        rr.cached_tokens = gr.cached_tokens;
        rr.prefix_hit_pct = gr.prefix_hit_pct;
        rr.prefill_mode = gr.prefill_mode;
        rr.prefill_tok_s = gr.prefill_s > 1e-9
                               ? double(prompt.size() - gr.cached_tokens) / gr.prefill_s
                               : 0.0;
        rr.effective_prefill_tok_s =
            gr.prefill_s > 1e-9 ? double(prompt.size()) / gr.prefill_s : 0.0;
        rr.spec_active = gr.spec_active;
        rr.spec_accept_rate = gr.spec_accept_rate;
        rr.spec_rounds = gr.spec_rounds;
        rr.spec_proposed = gr.spec_proposed;
        rr.spec_accepted = gr.spec_accepted;
        rr.spec_mean_accepted_len = gr.spec_mean_accepted_len;
        rr.spec_draft_ms = gr.spec_rounds ? gr.spec_draft_ms / double(gr.spec_rounds) : 0.0;
        rr.spec_verify_ms = gr.spec_rounds ? gr.spec_verify_ms / double(gr.spec_rounds) : 0.0;
        rr.spec_commit_ms = gr.spec_rounds ? gr.spec_commit_ms / double(gr.spec_rounds) : 0.0;
        stats_.record(rr);
        stats_.record_spec(gr.spec_active, gr.spec_rounds, gr.spec_dflash_rounds,
                           gr.spec_suffix_rounds, gr.spec_hybrid_rounds, gr.spec_proposed,
                           gr.spec_accepted, gr.spec_verify_tokens, gr.spec_draft_ms,
                           gr.spec_verify_ms, gr.spec_commit_ms, gr.spec_accept_rate,
                           gr.spec_mean_accepted_len);
        const double prefill_tok_s =
            gr.prefill_s > 1e-9 ? double(prompt.size() - gr.cached_tokens) / gr.prefill_s
                                : 0.0;
        const double effective_prefill_tok_s =
            gr.prefill_s > 1e-9 ? double(prompt.size()) / gr.prefill_s : 0.0;
        {
            std::lock_guard<std::mutex> lk(stats_.mu);
            stats_.last_prefill_ms = gr.prefill_s * 1000.0;
            stats_.last_decode_ms = gr.decode_s * 1000.0;
            stats_.last_tok_s = gr.decode_tok_s;
            stats_.last_ttft_s = gr.ttft_s;
            stats_.last_prompt_tokens = int(prompt.size());
            stats_.last_completion_tokens = gr.emitted;
            stats_.last_kv_used = engine_.kv_used_tokens();
            stats_.last_prefill_tok_s = prefill_tok_s;
            stats_.last_effective_prefill_tok_s = effective_prefill_tok_s;
            if (gr.decode_tok_s > 0.0) {
                stats_.tps_hist.push_front(gr.decode_tok_s);
                while (stats_.tps_hist.size() > 32) stats_.tps_hist.pop_back();
            }
        }
        stats_.last_decode_tps.store(gr.decode_tok_s, std::memory_order_relaxed);
        stats_.last_prefill_tps.store(prefill_tok_s, std::memory_order_relaxed);
        stats_.last_effective_prefill_tps.store(effective_prefill_tok_s,
                                                std::memory_order_relaxed);
        stats_.last_spec_accept_rate.store(gr.spec_accept_rate,
                                           std::memory_order_relaxed);
        stats_.live_prompt_tokens.store(int(prompt.size()), std::memory_order_relaxed);
        stats_.live_gen_tokens.store(gr.emitted, std::memory_order_relaxed);
        stats_.live_prefill_done.store(int(prompt.size()), std::memory_order_relaxed);
        stats_.live_prefill_tps.store(prefill_tok_s, std::memory_order_relaxed);
        stats_.live_effective_prefill_tps.store(effective_prefill_tok_s,
                                                std::memory_order_relaxed);
        stats_.live_prefix_hit_pct.store(gr.prefix_hit_pct,
                                        std::memory_order_relaxed);
        stats_.live_spec_accept_rate.store(gr.spec_accept_rate,
                                          std::memory_order_relaxed);
        stats_.live_kv_used.store(engine_.kv_used_tokens(), std::memory_order_relaxed);
    }

    MgServerOptions opts_;
    MgEngine& engine_;
    ServerStats& stats_;
    std::atomic<bool> stop_{false};
    std::mutex engine_mu_;
    std::mutex conn_mu_;
    std::condition_variable conn_cv_;
    int active_conns_ = 0;
    mutable MgTelemetryCollector collector_;
};

MgHttpServer* g_server = nullptr;
void on_signal(int) {
    if (g_server) g_server->request_stop();
}

}  // namespace

int main(int argc, char** argv) {
    MgServerOptions opts;
    std::string err;
    if (!parse_options(argc, argv, opts, err)) {
        if (!err.empty()) {
            std::fprintf(stderr, "error: %s\n\n", err.c_str());
            print_usage(argv[0]);
            return 2;
        }
        print_usage(argv[0]);
        return 0;
    }
    MgEngine engine(opts);
    if (!engine.init(err)) {
        std::fprintf(stderr, "error: engine init failed: %s\n", err.c_str());
        return 1;
    }
    if (engine.vision_ready()) {
        const mg::vision::MkVisionMeta& vm = engine.vision_encoder()->meta();
        std::fprintf(stderr,
                     "[mg-server] vision enabled: dynamic host-mmap mmproj=%s "
                     "(%llu bytes, %d KVs, %d tensors; 0 MiB VRAM at load/encode, "
                     "transient workspace freed per image)\n",
                     opts.mmproj.c_str(), (unsigned long long)vm.file_bytes, vm.n_kvs,
                     vm.n_tensors);
    } else if (opts.no_vision) {
        std::fprintf(stderr,
                     "[mg-server] vision disabled (--no-vision); 0 host RAM / "
                     "0 MiB vision VRAM\n");
    } else {
        std::fprintf(stderr,
                     "[mg-server] vision disabled (no --mmproj); text-only, "
                     "0 host RAM / 0 MiB vision VRAM\n");
    }
    std::fprintf(stderr, "[mg-server] prefill=%s max_chunk=%d kv=%s adaptive_t=%d\n",
                 engine.prefill_label().c_str(), engine.max_chunk(), opts.kv_mode.c_str(),
                 opts.adaptive_t ? 1 : 0);
    ServerStats stats;
    stats.spec.dflash = engine.dflash_loaded();
    stats.spec.suffix = engine.suffix_enabled();
    stats.set_vision_cache(engine.vision_cache_stats());
    MgHttpServer server(opts, engine, stats);
    g_server = &server;
    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    if (!server.run(err)) {
        std::fprintf(stderr, "error: server failed: %s\n", err.c_str());
        return 1;
    }
    g_server = nullptr;
    return 0;
}
