// POSIX HTTP/1.1 + SSE server and CitrusMaxima OpenAI-compatible service.

#include "server/http_server.h"

#include "common/http_security.h"

#include <algorithm>
#include <arpa/inet.h>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <limits>
#include <mutex>
#include <netdb.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <utility>

namespace q4::server {

namespace {

using SteadyClock = std::chrono::steady_clock;

double secs_since(SteadyClock::time_point t0) {
    return std::chrono::duration<double>(SteadyClock::now() - t0).count();
}

int64_t unix_now_s() {
    return static_cast<int64_t>(std::time(nullptr));
}

uint64_t unix_now_ms() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

// UTC ISO-8601 timestamp with milliseconds for the per-request access log.
std::string utc_iso_ms_now() {
    const auto now = std::chrono::system_clock::now();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now.time_since_epoch())
                        .count();
    const std::time_t t = std::time_t(ms / 1000);
    std::tm tmv{};
    gmtime_r(&t, &tmv);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ",
                  tmv.tm_year + 1900, tmv.tm_mon + 1, tmv.tm_mday, tmv.tm_hour,
                  tmv.tm_min, tmv.tm_sec, int(ms % 1000));
    return std::string(buf);
}

std::string trim_ows(std::string_view s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return std::string(s.substr(a, b - a));
}

char ascii_lower(char c) { return (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c; }

bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (ascii_lower(a[i]) != ascii_lower(b[i])) return false;
    }
    return true;
}

bool icontains(std::string_view hay, std::string_view needle) {
    if (needle.empty()) return true;
    if (hay.size() < needle.size()) return false;
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        if (iequals(hay.substr(i, needle.size()), needle)) return true;
    }
    return false;
}

size_t utf8_safe_cut(std::string_view s, size_t cut) {
    if (cut >= s.size()) return s.size();
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
    return cut;
}

double clamp_double(double v, double lo, double hi) {
    if (!std::isfinite(v)) return lo;
    return std::max(lo, std::min(hi, v));
}

// Append JSON-escaped string contents directly into an output buffer (same
// escaping rules as q4::server::json_escape, without an intermediate string).
void append_json_escaped(std::string& out, std::string_view s) {
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", unsigned(c));
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
        }
    }
}

// Deep-merge additive backend telemetry into a JSON object: nested objects merge
// recursively; scalar/array values from `extra` replace existing values.
void merge_json_extra(Json& dst, const Json& extra) {
    if (!extra.is_object()) return;
    if (!dst.is_object()) dst = Json::object();
    for (const auto& kv : extra.obj) {
        Json* existing = dst.find(kv.first);
        if (existing && existing->is_object() && kv.second.is_object()) {
            merge_json_extra(*existing, kv.second);
        } else {
            dst.set(kv.first, kv.second);
        }
    }
}

std::string qwen4_compatible_effort(std::string_view family_id, std::string_view effort) {
    if (family_id == "qwen4") return std::string(effort);
    if (effort == "off") return "off";
    if (effort == "low") return "low";
    if (effort == "medium" || effort == "high") return "high";
    if (effort == "max" || effort == "xhigh") return "xhigh";
    return "high";
}

std::string reasoning_effort_error(const ChatDialect& dialect, std::string_view raw,
                                   std::string dialect_err) {
    if (dialect.family_id == "muse_glimmer") {
        return "Unsupported reasoning_effort: " + std::string(raw) +
               ". Expected one of: low, medium, high, xhigh.";
    }
    if (dialect.family_id == "mistral5") {
        return "reasoning_effort must be low, high or max";
    }
    if (!dialect_err.empty()) return dialect_err;
    return "unsupported reasoning_effort value: '" + std::string(raw) + "'";
}

}  // namespace

// ---------------------------------------------------------------------------
// HTTP request parsing / framing
// ---------------------------------------------------------------------------
const char* http_reason_phrase(int status) {
    switch (status) {
        case 200: return "OK";
        case 204: return "No Content";
        case 400: return "Bad Request";
        case 401: return "Unauthorized";
        case 403: return "Forbidden";
        case 404: return "Not Found";
        case 405: return "Method Not Allowed";
        case 413: return "Payload Too Large";
        case 429: return "Too Many Requests";
        case 500: return "Internal Server Error";
        case 503: return "Service Unavailable";
        default: return "OK";
    }
}

std::string HttpRequest::header(std::string_view name) const {
    for (const auto& kv : headers) {
        if (iequals(kv.first, name)) return kv.second;
    }
    return {};
}

bool HttpRequest::has_header(std::string_view name) const {
    for (const auto& kv : headers) {
        if (iequals(kv.first, name)) return true;
    }
    return false;
}

bool parse_request_head(std::string_view head, HttpRequest& req, std::string& err) {
    req = HttpRequest{};
    size_t pos = 0;
    bool first = true;
    while (pos <= head.size()) {
        size_t nl = head.find("\r\n", pos);
        std::string_view line;
        if (nl == std::string_view::npos) {
            line = head.substr(pos);
            pos = head.size() + 1;
        } else {
            line = head.substr(pos, nl - pos);
            pos = nl + 2;
        }
        if (line.empty()) {
            if (first) {
                err = "empty HTTP request";
                return false;
            }
            break;
        }
        if (first) {
            first = false;
            // METHOD SP TARGET SP HTTP/x.y
            const size_t s1 = line.find(' ');
            if (s1 == std::string_view::npos) {
                err = "malformed request line";
                return false;
            }
            const size_t s2 = line.find(' ', s1 + 1);
            if (s2 == std::string_view::npos) {
                err = "malformed request line (missing version)";
                return false;
            }
            req.method = std::string(line.substr(0, s1));
            req.target = std::string(line.substr(s1 + 1, s2 - s1 - 1));
            req.version = std::string(line.substr(s2 + 1));
            if (req.version.rfind("HTTP/", 0) != 0) {
                err = "unsupported HTTP version";
                return false;
            }
            const size_t q = req.target.find('?');
            if (q == std::string::npos) {
                req.path = req.target;
            } else {
                req.path = req.target.substr(0, q);
                req.query = req.target.substr(q + 1);
            }
            continue;
        }
        const size_t colon = line.find(':');
        if (colon == std::string_view::npos || colon == 0) {
            err = "malformed HTTP header line";
            return false;
        }
        std::string name = trim_ows(line.substr(0, colon));
        std::string value = trim_ows(line.substr(colon + 1));
        if (name.empty()) {
            err = "empty HTTP header name";
            return false;
        }
        req.headers.emplace_back(std::move(name), std::move(value));
        if (req.headers.size() > 256) {
            err = "too many HTTP headers";
            return false;
        }
    }
    if (first) {
        err = "empty HTTP request";
        return false;
    }
    return true;
}

bool decode_chunked_body_partial(std::string_view in, std::string& out, size_t& consumed,
                                 bool& complete, size_t max_out, std::string& err) {
    out.clear();
    consumed = 0;
    complete = false;
    size_t pos = 0;
    while (true) {
        const size_t nl = in.find("\r\n", pos);
        if (nl == std::string_view::npos) {
            if (in.size() - pos > 4096) {
                err = "chunk size line too long";
                return false;
            }
            return true;  // need more data
        }
        // Parse hex size (ignore chunk extensions after ';').
        std::string_view line = in.substr(pos, nl - pos);
        const size_t semi = line.find(';');
        if (semi != std::string_view::npos) line = line.substr(0, semi);
        while (!line.empty() && line.back() == ' ') line.remove_suffix(1);
        while (!line.empty() && line.front() == ' ') line.remove_prefix(1);
        if (line.empty()) {
            err = "empty chunk size";
            return false;
        }
        size_t chunk_size = 0;
        for (char c : line) {
            int d = -1;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else {
                err = "invalid hex digit in chunk size";
                return false;
            }
            if (chunk_size > (size_t(1) << 40)) {
                err = "chunk size too large";
                return false;
            }
            chunk_size = chunk_size * 16 + size_t(d);
        }
        pos = nl + 2;
        if (chunk_size == 0) {
            // Consume optional trailers until an empty line.
            while (true) {
                const size_t tnl = in.find("\r\n", pos);
                if (tnl == std::string_view::npos) return true;  // need more data
                if (tnl == pos) {
                    pos += 2;
                    consumed = pos;
                    complete = true;
                    err.clear();
                    return true;
                }
                pos = tnl + 2;
            }
        }
        if (chunk_size > max_out || out.size() > max_out - chunk_size) {
            err = "chunked body exceeds maximum size";
            return false;
        }
        if (in.size() < pos + chunk_size) return true;  // need more data
        if (in.size() < pos + chunk_size + 2) return true;  // need trailing CRLF
        if (in.substr(pos + chunk_size, 2) != "\r\n") {
            err = "missing CRLF after chunk payload";
            return false;
        }
        out.append(in.substr(pos, chunk_size));
        pos += chunk_size + 2;
    }
}

bool decode_chunked_body(std::string_view in, std::string& out, size_t& consumed,
                         std::string& err) {
    bool complete = false;
    size_t max_out = 512ull << 20;
    if (!decode_chunked_body_partial(in, out, consumed, complete, max_out, err)) return false;
    if (!complete) {
        err = "incomplete chunked body";
        return false;
    }
    err.clear();
    return true;
}

bool parse_http_request(std::string_view raw, HttpRequest& req, std::string& err) {
    const size_t hpos = raw.find("\r\n\r\n");
    if (hpos == std::string_view::npos) {
        err = "missing HTTP header terminator";
        return false;
    }
    if (!parse_request_head(raw.substr(0, hpos), req, err)) return false;
    const std::string_view rest = raw.substr(hpos + 4);
    const std::string te = req.header("Transfer-Encoding");
    if (icontains(te, "chunked")) {
        size_t consumed = 0;
        if (!decode_chunked_body(rest, req.body, consumed, err)) return false;
        return true;
    }
    const std::string cl_str = req.header("Content-Length");
    if (!cl_str.empty()) {
        char* end = nullptr;
        errno = 0;
        const unsigned long long cl = std::strtoull(cl_str.c_str(), &end, 10);
        if (errno != 0 || !end || *end != '\0') {
            err = "invalid Content-Length";
            return false;
        }
        if (rest.size() < cl) {
            err = "truncated request body";
            return false;
        }
        req.body.assign(rest.substr(0, size_t(cl)));
    }
    return true;
}

std::string encode_http_chunk(std::string_view payload) {
    char hdr[32];
    std::snprintf(hdr, sizeof(hdr), "%zx\r\n", payload.size());
    std::string out;
    out.reserve(payload.size() + 16);
    out += hdr;
    out.append(payload.data(), payload.size());
    out += "\r\n";
    return out;
}

// ---------------------------------------------------------------------------
// ChunkedWriter / HttpResponder
// ---------------------------------------------------------------------------
bool ChunkedWriter::write_chunk(std::string_view payload) {
    if (finished_ || failed_) return false;
    if (payload.empty()) return true;
    const std::string framed = encode_http_chunk(payload);
    if (!sink_.write(framed.data(), framed.size())) {
        failed_ = true;
        return false;
    }
    return true;
}

bool ChunkedWriter::finish() {
    if (finished_) return !failed_;
    if (failed_) return false;
    finished_ = true;
    static const char kTerm[] = "0\r\n\r\n";
    if (!sink_.write(kTerm, 5)) {
        failed_ = true;
        return false;
    }
    return true;
}

bool HttpResponder::write_header_block(
    int status, std::string_view content_type, size_t content_length, bool chunked,
    const std::vector<std::pair<std::string, std::string>>& extra, bool omit_content_length,
    bool preflight) {
    if (responded_) return false;
    std::string h;
    h.reserve(256);
    h += "HTTP/1.1 ";
    h += std::to_string(status);
    h += " ";
    h += http_reason_phrase(status);
    h += "\r\n";
    if (!content_type.empty()) {
        h += "Content-Type: ";
        h += content_type;
        h += "\r\n";
    }
    if (chunked) {
        h += "Transfer-Encoding: chunked\r\n";
    } else if (!omit_content_length) {
        h += "Content-Length: ";
        h += std::to_string(content_length);
        h += "\r\n";
    }
    h += "Connection: close\r\n";
    for (const auto& kv : extra) {
        h += kv.first;
        h += ": ";
        h += kv.second;
        h += "\r\n";
    }
    q4::http_security::append_cors_headers(h, cors_origin_, request_origin_, preflight);
    h += "Server: CitrusMaxima\r\n";
    h += "\r\n";
    responded_ = true;
    return sink_.write(h.data(), h.size());
}

bool HttpResponder::send_json(int status, const Json& body,
                              const std::vector<std::pair<std::string, std::string>>& extra_headers) {
    if (responded_) return false;
    const std::string payload = dump_json(body);
    if (!write_header_block(status, "application/json; charset=utf-8", payload.size(), false,
                            extra_headers)) {
        return false;
    }
    return sink_.write(payload.data(), payload.size());
}


bool HttpResponder::send_text(int status, std::string_view body, std::string_view content_type) {
    if (responded_) return false;
    if (!write_header_block(status, content_type, body.size(), false, {})) return false;
    if (body.empty()) return true;
    return sink_.write(body.data(), body.size());
}

bool HttpResponder::send_error(
    int status, const std::string& message, const std::string& type,
    const std::vector<std::pair<std::string, std::string>>& extra_headers) {
    Json root = Json::object();
    Json e = Json::object();
    e.set("message", Json::str(message));
    e.set("type", Json::str(type));
    e.set("code", Json::integer(status));
    root.set("error", std::move(e));
    return send_json(status, root, extra_headers);
}

bool HttpResponder::send_no_content() {
    if (responded_) return false;
    return write_header_block(204, "", 0, false, {}, true, true);
}

bool HttpResponder::start_chunked(int status, std::string_view content_type) {
    if (responded_) return false;
    if (!write_header_block(status, content_type, 0, true, {})) return false;
    chunked_ = std::make_unique<ChunkedWriter>(sink_);
    streaming_ = true;
    return true;
}

bool HttpResponder::start_sse(int status) {
    if (responded_) return false;
    std::vector<std::pair<std::string, std::string>> extra = {
        {"Cache-Control", "no-cache"},
        {"X-Accel-Buffering", "no"},
    };
    if (!write_header_block(status, "text/event-stream; charset=utf-8", 0, true, extra)) {
        return false;
    }
    chunked_ = std::make_unique<ChunkedWriter>(sink_);
    streaming_ = true;
    return true;
}

bool HttpResponder::write_sse_raw(std::string_view payload) {
    if (!begin_sse_frame()) return false;
    sse_buf_.append(payload.data(), payload.size());
    return end_sse_frame();
}

bool HttpResponder::begin_sse_frame() {
    if (!streaming_ || !chunked_) return false;
    sse_buf_ += "data: ";
    return true;
}

bool HttpResponder::end_sse_frame() {
    if (!streaming_ || !chunked_) return false;
    sse_buf_ += "\n\n";
    return true;
}

bool HttpResponder::flush_sse() {
    if (sse_buf_.empty()) return true;
    if (!streaming_ || !chunked_) return false;
    std::string out;
    out.swap(sse_buf_);
    return chunked_->write_chunk(out);
}

bool HttpResponder::write_sse_json(const Json& payload) {
    return write_sse_raw(dump_json(payload));
}

bool HttpResponder::write_sse_done() { return write_sse_raw("[DONE]"); }

bool HttpResponder::write_chunk(std::string_view bytes) {
    if (!streaming_ || !chunked_) return false;
    return chunked_->write_chunk(bytes);
}

bool HttpResponder::end_stream() {
    if (!chunked_) return false;
    if (!sse_buf_.empty() && !flush_sse()) return false;
    return chunked_->finish();
}

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------
namespace {

class FdSink : public IByteSink {
public:
    explicit FdSink(int fd) : fd_(fd) {}
    bool write(const char* data, size_t len) override {
        size_t off = 0;
        while (off < len) {
            const ssize_t n = ::send(fd_, data + off, len - off, MSG_NOSIGNAL);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            off += size_t(n);
        }
        return true;
    }
    // Lightweight client-liveness probe: non-blocking poll + MSG_PEEK.
    // Detects peer FIN (recv MSG_PEEK == 0) and socket errors/hangups without
    // consuming any request bytes.
    bool peer_closed() const override {
        struct pollfd pfd;
        pfd.fd = fd_;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr;
        do {
            pr = ::poll(&pfd, 1, 0);
        } while (pr < 0 && errno == EINTR);
        if (pr < 0) return false;
        if (pr == 0) return false;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
        if (pfd.revents & POLLIN) {
            char c = 0;
            ssize_t n;
            do {
                n = ::recv(fd_, &c, 1, MSG_PEEK | MSG_DONTWAIT);
            } while (n < 0 && errno == EINTR);
            if (n == 0) return true;
            if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) return true;
        }
        return false;
    }

private:
    int fd_;
};

bool send_all_fd(int fd, const char* data, size_t len) {
    size_t off = 0;
    while (off < len) {
        const ssize_t n = ::send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        off += size_t(n);
    }
    return true;
}

void send_simple_http_error(int fd, int status, const std::string& msg,
                            const std::string& cors_origin = {},
                            const std::string& request_origin = {}) {
    Json root = Json::object();
    Json e = Json::object();
    e.set("message", Json::str(msg));
    e.set("type", Json::str("invalid_request_error"));
    e.set("code", Json::integer(status));
    root.set("error", std::move(e));
    const std::string body = dump_json(root);
    std::string raw;
    raw += "HTTP/1.1 " + std::to_string(status) + " " + http_reason_phrase(status) + "\r\n";
    raw += "Content-Type: application/json; charset=utf-8\r\n";
    raw += "Content-Length: " + std::to_string(body.size()) + "\r\n";
    raw += "Connection: close\r\n";
    q4::http_security::append_cors_headers(raw, cors_origin, request_origin, false);
    raw += "\r\n";
    raw += body;
    (void)send_all_fd(fd, raw.data(), raw.size());
}

// Reads more bytes from fd with poll timeout. Returns 1 on data, 0 on EOF/error,
// -1 on timeout.
int recv_with_timeout(int fd, std::string& buf, int timeout_ms) {
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    int pr;
    do {
        pr = ::poll(&pfd, 1, timeout_ms);
    } while (pr < 0 && errno == EINTR);
    if (pr == 0) return -1;
    if (pr < 0) return 0;
    char tmp[16384];
    ssize_t n;
    do {
        n = ::recv(fd, tmp, sizeof(tmp), 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return 0;
    buf.append(tmp, size_t(n));
    return 1;
}

bool set_nonblocking_cloexec(int fd) {
    int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return false;
    if (::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) return false;
    int fl = ::fcntl(fd, F_GETFD, 0);
    if (fl >= 0) (void)::fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
    return true;
}

}  // namespace

HttpServer::HttpServer(HttpServerOptions opts, HttpHandler handler)
    : opts_(std::move(opts)), handler_(std::move(handler)) {}

HttpServer::~HttpServer() {
    stop();
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    for (int& p : wake_pipe_) {
        if (p >= 0) {
            ::close(p);
            p = -1;
        }
    }
}

void HttpServer::set_handler(HttpHandler handler) { handler_ = std::move(handler); }

bool HttpServer::start(std::string& err) {
    if (listen_fd_ >= 0) {
        err = "server already started";
        return false;
    }
    if (::pipe(wake_pipe_) != 0) {
        err = std::string("pipe() failed: ") + std::strerror(errno);
        return false;
    }
    set_nonblocking_cloexec(wake_pipe_[0]);
    set_nonblocking_cloexec(wake_pipe_[1]);

    struct addrinfo hints;
    std::memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    struct addrinfo* res = nullptr;
    const std::string port_str = std::to_string(opts_.port);
    const int gai = ::getaddrinfo(opts_.host.empty() ? nullptr : opts_.host.c_str(), port_str.c_str(),
                                  &hints, &res);
    if (gai != 0) {
        err = std::string("getaddrinfo failed: ") + gai_strerror(gai);
        return false;
    }
    int fd = -1;
    int last_errno = 0;
    for (struct addrinfo* ai = res; ai; ai = ai->ai_next) {
        fd = ::socket(ai->ai_family, ai->ai_socktype | SOCK_CLOEXEC, ai->ai_protocol);
        if (fd < 0) {
            last_errno = errno;
            continue;
        }
        int one = 1;
        (void)::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 && ::listen(fd, opts_.backlog) == 0) {
            break;
        }
        last_errno = errno;
        ::close(fd);
        fd = -1;
    }
    ::freeaddrinfo(res);
    if (fd < 0) {
        err = std::string("bind/listen failed: ") + std::strerror(last_errno);
        return false;
    }
    listen_fd_ = fd;
    // Resolve bound port (handles port == 0 ephemeral).
    struct sockaddr_storage ss;
    socklen_t slen = sizeof(ss);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&ss), &slen) == 0) {
        if (ss.ss_family == AF_INET) {
            bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in*>(&ss)->sin_port);
        } else if (ss.ss_family == AF_INET6) {
            bound_port_ = ntohs(reinterpret_cast<struct sockaddr_in6*>(&ss)->sin6_port);
        }
    }
    if (bound_port_ == 0) bound_port_ = opts_.port;
    stop_.store(false);
    err.clear();
    return true;
}

void HttpServer::stop() {
    stop_.store(true);
    if (wake_pipe_[1] >= 0) {
        const char c = 'x';
        const ssize_t ignored = ::write(wake_pipe_[1], &c, 1);
        (void)ignored;
    }
}

void HttpServer::wake_from_signal() {
    stop_.store(true);
    if (wake_pipe_[1] >= 0) {
        const char c = 'x';
        const ssize_t ignored = ::write(wake_pipe_[1], &c, 1);
        (void)ignored;
    }
}

bool HttpServer::serve_forever() {
    if (listen_fd_ < 0) return false;
    bool ok = true;
    while (!stop_.load()) {
        struct pollfd pfds[2];
        pfds[0].fd = listen_fd_;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = wake_pipe_[0];
        pfds[1].events = POLLIN;
        pfds[1].revents = 0;
        int pr = ::poll(pfds, 2, -1);
        if (pr < 0) {
            if (errno == EINTR) continue;
            ok = false;
            break;
        }
        if (pfds[1].revents & POLLIN) {
            char drain[64];
            while (::read(wake_pipe_[0], drain, sizeof(drain)) > 0) {
            }
            if (stop_.load()) break;
        }
        if (pfds[0].revents & (POLLIN | POLLERR | POLLHUP)) {
            const int cfd = ::accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
            if (cfd < 0) {
                if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
                if (stop_.load()) break;
                continue;
            }
            active_.fetch_add(1);
            std::thread([this, cfd]() {
                handle_connection(cfd);
                active_.fetch_sub(1);
            }).detach();
        }
    }
    if (listen_fd_ >= 0) {
        ::shutdown(listen_fd_, SHUT_RDWR);
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    // Wait briefly for in-flight connections to finish.
    for (int i = 0; i < 1000 && active_.load() > 0; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return ok;
}

void HttpServer::handle_connection(int fd) {
    std::string buf;
    buf.reserve(4096);
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(opts_.io_timeout_ms);

    auto read_more = [&]() -> bool {
        while (true) {
            const int remaining_ms = int(std::chrono::duration_cast<std::chrono::milliseconds>(
                                            deadline - SteadyClock::now())
                                            .count());
            if (remaining_ms <= 0) return false;
            const int r = recv_with_timeout(fd, buf, std::min(remaining_ms, 1000));
            if (r == 1) return true;
            if (r == 0) return false;
        }
    };

    // Read headers.
    size_t hpos = std::string::npos;
    while ((hpos = buf.find("\r\n\r\n")) == std::string::npos) {
        if (buf.size() > 65536) {
            send_simple_http_error(fd, 400, "HTTP headers too large", opts_.cors_origin);
            ::close(fd);
            return;
        }
        if (SteadyClock::now() > deadline || !read_more()) {
            ::close(fd);
            return;
        }
    }
    HttpRequest req;
    std::string err;
    if (!parse_request_head(std::string_view(buf).substr(0, hpos), req, err)) {
        send_simple_http_error(fd, 400, err, opts_.cors_origin);
        ::close(fd);
        return;
    }
    const std::string request_origin = req.header("Origin");
    if (!q4::http_security::host_header_allowed(req.header("Host"), req.has_header("Host"),
                                                opts_.host, opts_.allowed_hosts)) {
        send_simple_http_error(fd, 403, "forbidden host header", opts_.cors_origin,
                               request_origin);
        ::close(fd);
        return;
    }
    std::string rest = buf.substr(hpos + 4);
    buf.clear();

    // 100-continue support for curl / OpenAI clients sending large bodies.
    const std::string expect = req.header("Expect");
    if (icontains(expect, "100-continue")) {
        static const char k100[] = "HTTP/1.1 100 Continue\r\n\r\n";
        if (!send_all_fd(fd, k100, sizeof(k100) - 1)) {
            ::close(fd);
            return;
        }
    }

    const std::string te = req.header("Transfer-Encoding");
    if (icontains(te, "chunked")) {
        std::string body;
        while (true) {
            size_t consumed = 0;
            bool complete = false;
            std::string derr;
            if (!decode_chunked_body_partial(rest, body, consumed, complete, opts_.max_body_bytes,
                                             derr)) {
                send_simple_http_error(fd, 400, derr.empty() ? "bad chunked body" : derr,
                                       opts_.cors_origin, request_origin);
                ::close(fd);
                return;
            }
            if (complete) {
                req.body = std::move(body);
                break;
            }
            if (rest.size() > opts_.max_body_bytes + (16ull << 20)) {
                send_simple_http_error(fd, 413, "request body too large", opts_.cors_origin,
                                       request_origin);
                ::close(fd);
                return;
            }
            if (SteadyClock::now() > deadline || !read_more()) {
                ::close(fd);
                return;
            }
            rest += buf;
            buf.clear();
        }
    } else {
        const std::string cl_str = req.header("Content-Length");
        if (!cl_str.empty()) {
            char* end = nullptr;
            errno = 0;
            const unsigned long long cl = std::strtoull(cl_str.c_str(), &end, 10);
            if (errno != 0 || !end || *end != '\0') {
                send_simple_http_error(fd, 400, "invalid Content-Length", opts_.cors_origin,
                                       request_origin);
                ::close(fd);
                return;
            }
            if (cl > opts_.max_body_bytes) {
                send_simple_http_error(fd, 413, "request body too large", opts_.cors_origin,
                                       request_origin);
                ::close(fd);
                return;
            }
            while (rest.size() < cl) {
                if (SteadyClock::now() > deadline) {
                    ::close(fd);
                    return;
                }
                buf.clear();
                if (!read_more()) {
                    ::close(fd);
                    return;
                }
                rest += buf;
            }
            req.body.assign(rest.substr(0, size_t(cl)));
        }
    }

    FdSink sink(fd);
    HttpResponder resp(sink, opts_.cors_origin, request_origin);
    if (req.method == "OPTIONS") {
        // CORS preflight is answered at the transport layer, before any
        // authentication or route dispatch.
        resp.send_no_content();
    } else if (handler_) {
        try {
            handler_(req, resp);
        } catch (const std::exception& e) {
            if (!resp.responded()) {
                resp.send_error(500, std::string("internal error: ") + e.what(), "server_error");
            }
        } catch (...) {
            if (!resp.responded()) {
                resp.send_error(500, "internal error", "server_error");
            }
        }
    }
    if (!resp.responded()) {
        resp.send_error(500, "no handler response", "server_error");
    } else if (resp.streaming()) {
        (void)resp.end_stream();
    }
    ::close(fd);
}

// ---------------------------------------------------------------------------
// System / GPU stats collector
// ---------------------------------------------------------------------------
namespace {

struct GpuInfo {
    bool available = false;
    std::string name;
    uint64_t vram_used_bytes = 0;
    uint64_t vram_total_bytes = 0;
    double util_pct = 0.0;
    bool has_util = false;
    double temp_c = 0.0;
    bool has_temp = false;
    double power_w = 0.0;
    bool has_power = false;
    double power_limit_w = 0.0;
    bool has_power_limit = false;
    int pcie_gen = 0;
    int pcie_width = 0;
};

struct SysInfo {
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

struct DiskSectors {
    uint64_t read_sectors = 0;
    uint64_t write_sectors = 0;
    bool valid = false;
};

void read_cpu_topology(int& cores, int& threads) {
    threads = int(std::thread::hardware_concurrency());
    if (threads <= 0) threads = 1;
    FILE* f = std::fopen("/proc/cpuinfo", "r");
    if (!f) {
        cores = threads;
        return;
    }
    char line[512];
    int phys = 0;
    int core = -1;
    int procs = 0;
    std::pair<int, int> seen[1024];
    int nseen = 0;
    auto push_core = [&]() {
        if (core < 0 || nseen >= 1024) return;
        const std::pair<int, int> p(phys, core);
        for (int i = 0; i < nseen; ++i) {
            if (seen[i] == p) return;
        }
        seen[nseen++] = p;
    };
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "processor", 9) == 0) {
            push_core();
            ++procs;
            phys = 0;
            core = -1;
        } else if (std::strncmp(line, "physical id", 11) == 0) {
            const char* c = std::strchr(line, ':');
            if (c) phys = std::atoi(c + 1);
        } else if (std::strncmp(line, "core id", 7) == 0) {
            const char* c = std::strchr(line, ':');
            if (c) core = std::atoi(c + 1);
        }
    }
    push_core();
    std::fclose(f);
    if (procs > 0) threads = procs;
    if (nseen > 0) cores = nseen;
    else if (procs > 0) cores = procs;
    else cores = threads;
}

DiskSectors read_disk_sectors() {
    DiskSectors d;
    FILE* f = std::fopen("/proc/diskstats", "r");
    if (!f) return d;
    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
        char dev[64] = {0};
        unsigned long long f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0, f8 = 0, f9 = 0, f10 = 0;
        const int n = std::sscanf(line, "%*u %*u %63s %llu %llu %llu %llu %llu %llu %llu %llu",
                                  dev, &f3, &f4, &f5, &f6, &f7, &f8, &f9, &f10);
        if (n < 9) continue;
        const std::string name(dev);
        auto starts = [&](const char* p) { return name.rfind(p, 0) == 0; };
        if (starts("loop") || starts("ram") || starts("sr") || starts("fd") ||
            starts("dm-") || starts("md") || starts("zram")) {
            continue;
        }
        bool whole = false;
        if (starts("nvme") || starts("mmcblk")) {
            whole = name.find('p') == std::string::npos;
        } else if (starts("sd") || starts("vd") || starts("xvd") || starts("hd")) {
            whole = !name.empty() && !std::isdigit(static_cast<unsigned char>(name.back()));
        }
        if (!whole) continue;
        d.read_sectors += f5;
        d.write_sectors += f9;
        d.valid = true;
    }
    std::fclose(f);
    return d;
}

std::string cpu_model_from_proc() {
    FILE* f = std::fopen("/proc/cpuinfo", "r");
    if (!f) return "unknown";
    char line[512];
    std::string out = "unknown";
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "model name", 10) == 0) {
            const char* c = std::strchr(line, ':');
            if (c) {
                out = trim_ows(c + 1);
                break;
            }
        }
    }
    std::fclose(f);
    return out;
}

struct CpuTimes {
    uint64_t total = 0;
    uint64_t idle = 0;
    bool valid = false;
};

CpuTimes read_proc_stat() {
    CpuTimes t;
    FILE* f = std::fopen("/proc/stat", "r");
    if (!f) return t;
    char line[512];
    if (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "cpu ", 4) == 0) {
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
    }
    std::fclose(f);
    return t;
}

void read_meminfo(uint64_t& used, uint64_t& total) {
    FILE* f = std::fopen("/proc/meminfo", "r");
    if (!f) return;
    uint64_t mem_total_kb = 0, mem_avail_kb = 0;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, "MemTotal:", 9) == 0) {
            mem_total_kb = std::strtoull(line + 9, nullptr, 10);
        } else if (std::strncmp(line, "MemAvailable:", 13) == 0) {
            mem_avail_kb = std::strtoull(line + 13, nullptr, 10);
        }
    }
    std::fclose(f);
    total = mem_total_kb * 1024ull;
    used = (mem_total_kb > mem_avail_kb ? mem_total_kb - mem_avail_kb : 0) * 1024ull;
}

bool parse_csv_double(const std::string& s, double& out) {
    const std::string t = trim_ows(s);
    if (t.empty() || t.find("N/A") != std::string::npos) return false;
    char* end = nullptr;
    errno = 0;
    const double v = std::strtod(t.c_str(), &end);
    if (errno != 0 || !end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

GpuInfo query_gpu_nvidia_smi() {
    GpuInfo g;
    static const char* kCmd =
        "nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,"
        "power.draw,power.limit,pcie.link.gen.max,pcie.link.gen.current,"
        "pcie.link.width.max,pcie.link.width.current --format=csv,noheader,nounits 2>/dev/null";
    FILE* p = ::popen(kCmd, "r");
    if (!p) return g;
    char line[512];
    if (!std::fgets(line, sizeof(line), p)) {
        ::pclose(p);
        return g;
    }
    ::pclose(p);
    std::string s = trim_ows(line);
    std::vector<std::string> fields;
    size_t start = 0;
    while (true) {
        const size_t c = s.find(',', start);
        if (c == std::string::npos) {
            fields.push_back(trim_ows(s.substr(start)));
            break;
        }
        fields.push_back(trim_ows(s.substr(start, c - start)));
        start = c + 1;
    }
    if (fields.size() < 7) return g;
    g.available = true;
    g.name = fields[0];
    double v = 0;
    if (parse_csv_double(fields[1], v)) g.vram_used_bytes = uint64_t(v * 1048576.0);
    if (parse_csv_double(fields[2], v)) g.vram_total_bytes = uint64_t(v * 1048576.0);
    if (parse_csv_double(fields[3], v)) {
        g.util_pct = v;
        g.has_util = true;
    }
    if (parse_csv_double(fields[4], v)) {
        g.temp_c = v;
        g.has_temp = true;
    }
    if (parse_csv_double(fields[5], v)) {
        g.power_w = v;
        g.has_power = true;
    }
    if (parse_csv_double(fields[6], v)) {
        g.power_limit_w = v;
        g.has_power_limit = true;
    }
    if (fields.size() >= 11) {
        double gen_max = 0.0, gen_cur = 0.0, wid_max = 0.0, wid_cur = 0.0;
        parse_csv_double(fields[7], gen_max);
        parse_csv_double(fields[8], gen_cur);
        parse_csv_double(fields[9], wid_max);
        parse_csv_double(fields[10], wid_cur);
        g.pcie_gen = int(gen_max > 0.0 ? gen_max : gen_cur);
        g.pcie_width = int(wid_cur > 0.0 ? wid_cur : wid_max);
    }
    return g;
}

class SystemStatsCollector {
public:
    SystemStatsCollector(bool enabled, uint64_t poll_ms)
        : enabled_(enabled), poll_ms_(poll_ms == 0 ? 500 : poll_ms) {
        sys_.cpu_name = cpu_model_from_proc();
        read_cpu_topology(sys_.cpu_cores, sys_.cpu_threads);
        read_meminfo(sys_.ram_used_bytes, sys_.ram_total_bytes);
        if (enabled_) {
            prev_cpu_ = read_proc_stat();
            thread_ = std::thread([this]() { run(); });
        }
    }

    ~SystemStatsCollector() {
        {
            std::lock_guard<std::mutex> lk(cv_mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }

    void snapshot(GpuInfo& gpu, SysInfo& sys) const {
        std::lock_guard<std::mutex> lk(mu_);
        gpu = gpu_;
        sys = sys_;
    }

private:
    void sample_once() {
        GpuInfo g = query_gpu_nvidia_smi();
        CpuTimes now_cpu = read_proc_stat();
        uint64_t ram_used = 0, ram_total = 0;
        read_meminfo(ram_used, ram_total);
        double cpu_pct = 0.0;
        bool has_cpu_pct = false;
        if (now_cpu.valid && prev_cpu_.valid && now_cpu.total > prev_cpu_.total) {
            const uint64_t dt = now_cpu.total - prev_cpu_.total;
            const uint64_t di = now_cpu.idle >= prev_cpu_.idle ? now_cpu.idle - prev_cpu_.idle : 0;
            cpu_pct = 100.0 * double(dt - std::min(dt, di)) / double(dt);
            has_cpu_pct = true;
        }
        const DiskSectors dk = read_disk_sectors();
        const double t_now =
            std::chrono::duration<double>(SteadyClock::now().time_since_epoch()).count();
        double read_mb_s = 0.0, write_mb_s = 0.0;
        if (dk.valid && prev_disk_.valid && prev_disk_t_ > 0.0 && t_now > prev_disk_t_) {
            const double dts = t_now - prev_disk_t_;
            const uint64_t dr = dk.read_sectors >= prev_disk_.read_sectors
                                    ? dk.read_sectors - prev_disk_.read_sectors : 0;
            const uint64_t dw = dk.write_sectors >= prev_disk_.write_sectors
                                    ? dk.write_sectors - prev_disk_.write_sectors : 0;
            read_mb_s = double(dr) * 512.0 / 1048576.0 / dts;
            write_mb_s = double(dw) * 512.0 / 1048576.0 / dts;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (g.available) gpu_ = g;
            sys_.ram_used_bytes = ram_used;
            sys_.ram_total_bytes = ram_total;
            sys_.disk_read_mb_s = read_mb_s;
            sys_.disk_write_mb_s = write_mb_s;
            if (has_cpu_pct) {
                sys_.cpu_pct = cpu_pct;
                sys_.has_cpu_pct = true;
            }
        }
        prev_cpu_ = now_cpu;
        prev_disk_ = dk;
        prev_disk_t_ = t_now;
    }

    void run() {
        while (true) {
            sample_once();
            std::unique_lock<std::mutex> lk(cv_mu_);
            if (cv_.wait_for(lk, std::chrono::milliseconds(poll_ms_), [this]() { return stop_; })) {
                break;
            }
        }
    }

    bool enabled_;
    uint64_t poll_ms_;
    mutable std::mutex mu_;
    GpuInfo gpu_;
    SysInfo sys_;
    CpuTimes prev_cpu_;
    DiskSectors prev_disk_;
    double prev_disk_t_ = 0.0;
    std::mutex cv_mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::thread thread_;
};

// ---------------------------------------------------------------------------
// Stop-string filter (streaming holdback, UTF-8 safe)
// ---------------------------------------------------------------------------
class StopStringFilter {
public:
    explicit StopStringFilter(std::vector<std::string> stops) {
        for (auto& s : stops) {
            if (!s.empty()) {
                stops_.push_back(std::move(s));
                max_len_ = std::max(max_len_, stops_.back().size());
            }
        }
    }

    bool active() const { return !stops_.empty(); }
    bool stopped() const { return stopped_; }

    std::string feed(std::string_view chunk) {
        if (stopped_ || !active()) return std::string(chunk);
        buf_.append(chunk.data(), chunk.size());
        size_t best_pos = std::string::npos;
        for (const auto& s : stops_) {
            const size_t p = buf_.find(s);
            if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                best_pos = p;
            }
        }
        if (best_pos != std::string::npos) {
            std::string out = buf_.substr(0, best_pos);
            buf_.clear();
            stopped_ = true;
            return out;
        }
        if (buf_.size() <= max_len_ - 1) return {};
        const size_t emit = utf8_safe_cut(buf_, buf_.size() - (max_len_ - 1));
        std::string out = buf_.substr(0, emit);
        buf_.erase(0, emit);
        return out;
    }

    std::string finish() {
        if (stopped_) {
            buf_.clear();
            return {};
        }
        std::string out = std::move(buf_);
        buf_.clear();
        return out;
    }

private:
    std::vector<std::string> stops_;
    size_t max_len_ = 0;
    std::string buf_;
    bool stopped_ = false;
};

std::string make_short_id(const char* prefix) {
    static std::atomic<uint64_t> seq{1};
    const uint64_t s = seq.fetch_add(1);
    const auto now = std::chrono::system_clock::now().time_since_epoch().count();
    const uint64_t mix = uint64_t(now) * 0x9E3779B97F4A7C15ull ^ (s * 0xBF58476D1CE4E5B9ull);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s%08llx%08llx", prefix,
                  static_cast<unsigned long long>((mix >> 32) & 0xffffffffull),
                  static_cast<unsigned long long>(mix & 0xffffffffull));
    return buf;
}

}  // namespace

// ---------------------------------------------------------------------------
// CitrusServer::Impl
// ---------------------------------------------------------------------------
struct CitrusServer::Impl {
    struct RequestParams {
        bool is_chat = true;
        std::vector<uint32_t> prompt_ids;
        int max_tokens = 512;
        double temperature = 0.0;
        double top_p = 1.0;
        int top_k = 0;
        double presence_penalty = 0.0;
        double frequency_penalty = 0.0;
        double repetition_penalty = 1.0;
        int64_t seed = -1;
        bool ignore_eos = false;
        bool stream = false;
        bool include_usage = false;
        std::string model;
        std::vector<std::string> stop_strings;
        std::vector<uint32_t> stop_token_ids;
        bool thinking_on = true;
        std::vector<std::string> image_refs;  // Phase 8V (one per image pad)
        bool validate_tools = false;          // request supplied a tools array
        std::vector<std::string> tool_names;  // declared function names
        bool tool_choice_none = false;        // omit tools + suppress tool calls
        bool tool_choice_required = false;    // require >=1 valid tool call
        ChatToolPolicy tool_policy;           // IChatProtocol tool context
        const Json* raw_body = nullptr;       // optional parsed request body
    };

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
        long long promote_swaps = 0;
        double prefix_hit_pct = 0.0;
        std::string prefill_mode = "cold";
        bool spec_active = false;
        double spec_accept_rate = 0.0;
    };

    struct LastRequestInfo {
        bool valid = false;
        std::string id;
        std::string status;
        int prompt_tokens = 0;
        int generated_tokens = 0;
        int reasoning_tokens = 0;
        int cached_tokens = 0;
        double prefill_s = 0;
        double prefill_tok_s = 0;
        double effective_prefill_tok_s = 0;
        double decode_s = 0;
        double decode_tok_s = 0;
        double ttft_s = 0;
        double duration_s = 0;
        bool spec_active = false;
        double spec_accept_rate = 0;
        bool prefix_hit = false;
        int prefix_hit_tokens = 0;
        double vision_s = 0;
        bool vision_cache_hit = false;
        int vision_tokens = 0;
        std::string finish_reason;
        // M8 sampling / prefix-reuse / spec telemetry.
        double temperature = 0.0;
        double top_p = 1.0;
        int top_k = 0;
        double prefix_hit_pct = 0.0;
        std::string prefill_mode = "cold";
        double queue_s = 0.0;
        uint64_t spec_rounds = 0;
        uint64_t spec_dflash_rounds = 0;
        uint64_t spec_suffix_rounds = 0;
        uint64_t spec_hybrid_rounds = 0;
        uint64_t spec_proposed = 0;
        uint64_t spec_accepted = 0;
        uint64_t spec_verify_tokens = 0;
        double spec_mean_accepted_len = 0.0;
        double spec_draft_ms = 0.0;
        double spec_verify_ms = 0.0;
        double spec_commit_ms = 0.0;
        std::string domain = "none";
        int domain_id = -1;
        double hit_rate = 0.0;
        long long promote_swaps = 0;
    };

    IGenerationBackend& backend;
    Tokenizer& tok;
    PrefixAnchorCache& anchors;
    CitrusServerOptions opts;
    SystemStatsCollector stats_collector;
    SteadyClock::time_point started;

    std::mutex gen_mu;
    mutable std::mutex state_mu;
    int waiting = 0;
    int running = 0;
    bool busy = false;
    int live_state = 0;  // 0 idle, 1 prefilling, 2 decoding
    double live_prefill_tok_s = 0;
    double live_effective_prefill_tok_s = 0;
    double live_decode_tok_s = 0;
    double live_spec_accept_rate = 0;
    double live_prefix_hit_pct = 0;
    int live_prompt_tokens = 0;
    int live_gen_tokens = 0;
    int live_prefill_done = 0;
    int live_phase = 0;  // 0 idle, 1 prefill, 2 thinking/decode, 3 content
    std::vector<double> tps_history;
    std::vector<RecentRequestInfo> recent_requests;
    LastRequestInfo last;
    std::atomic<uint64_t> request_seq{1};
    uint64_t requests_total = 0;
    uint64_t errors_total = 0;
    uint64_t cancellations_total = 0;
    uint64_t prompt_tokens_total = 0;
    uint64_t completion_tokens_total = 0;
    uint64_t reasoning_tokens_total = 0;
    uint64_t stop_hits_total = 0;
    uint64_t spec_rounds_total = 0;
    uint64_t spec_proposed_total = 0;
    uint64_t spec_accepted_total = 0;

    Impl(IGenerationBackend& b, Tokenizer& t, PrefixAnchorCache& a, CitrusServerOptions o)
        : backend(b),
          tok(t),
          anchors(a),
          opts(std::move(o)),
          stats_collector(opts.enable_system_stats, opts.stats_poll_ms),
          started(SteadyClock::now()) {}

    struct SlotGuard {
        Impl* self;
        SlotGuard(Impl* s) : self(s) {
            {
                std::lock_guard<std::mutex> lk(self->state_mu);
                ++self->waiting;
            }
            self->gen_mu.lock();
            {
                std::lock_guard<std::mutex> lk(self->state_mu);
                --self->waiting;
                ++self->running;
                self->busy = true;
                self->live_state = 1;
                self->live_prefill_tok_s = 0;
                self->live_effective_prefill_tok_s = 0;
                self->live_decode_tok_s = 0;
                self->live_spec_accept_rate = 0;
                self->live_prefix_hit_pct = 0;
                self->live_prompt_tokens = 0;
                self->live_gen_tokens = 0;
                self->live_prefill_done = 0;
                self->live_phase = 1;
            }
        }
        ~SlotGuard() {
            {
                std::lock_guard<std::mutex> lk(self->state_mu);
                --self->running;
                if (self->running <= 0) {
                    self->running = 0;
                    self->busy = false;
                    self->live_state = 0;
                    self->live_phase = 0;
                }
            }
            self->gen_mu.unlock();
        }
    };

    void record_request_error() {
        std::lock_guard<std::mutex> lk(state_mu);
        ++errors_total;
    }

    std::string backend_version() const {
        std::string v = backend.server_version();
        if (!v.empty()) return v;
        const BackendCapabilities caps = backend.capabilities();
        if (!caps.server_version.empty()) return caps.server_version;
        if (caps.family_id == "muse_glimmer") return "0.1.0-m8";
        return std::string();
    }

    void handle_health(HttpResponder& resp) {
        std::string berr;
        const bool ready = backend.is_ready(&berr);
        int w = 0, r = 0;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            w = waiting;
            r = running;
        }
        Json out = Json::object();
        out.set("status", Json::str(ready ? "ok" : "loading"));
        out.set("ok", Json::boolean(ready));
        out.set("ready", Json::boolean(ready));
        out.set("engine", Json::str(backend.engine_label()));
        out.set("model", Json::str(opts.served_model_name));
        out.set("display_model", Json::str(opts.display_model));
        out.set("max_seq_len", Json::integer(backend.max_seq_len()));
        const std::string ver = backend_version();
        if (!ver.empty()) {
            out.set("version", Json::str(ver));
            out.set("server_version", Json::str(ver));
        }
        out.set("waiting", Json::integer(w));
        out.set("running", Json::integer(r));
        out.set("max_queue", Json::integer(1));
        {
            const VisionCacheStats vc = backend.vision_cache_stats();
            Json vcj = Json::object();
            vcj.set("hits", Json::integer(int64_t(vc.hits)));
            vcj.set("misses", Json::integer(int64_t(vc.misses)));
            vcj.set("evictions", Json::integer(int64_t(vc.evictions)));
            vcj.set("entries", Json::integer(int64_t(vc.entries)));
            vcj.set("bytes", Json::integer(int64_t(vc.bytes)));
            out.set("vision_cache", std::move(vcj));
        }
        if (!ready && !berr.empty()) out.set("error", Json::str(berr));
        const Json extra = backend.health_extra();
        if (extra.is_object()) merge_json_extra(out, extra);
        resp.send_json(200, out);
    }

    void handle_models(const HttpRequest& req, HttpResponder& resp) {
        (void)req;
        Json data = Json::array();
        Json m = Json::object();
        m.set("id", Json::str(opts.served_model_name));
        m.set("object", Json::str("model"));
        m.set("created", Json::integer(int64_t(started.time_since_epoch().count() / 1000000000ll)));
        m.set("owned_by", Json::str("citrusmaxima"));
        m.set("context_length", Json::integer(backend.max_seq_len()));
        m.set("max_model_len", Json::integer(backend.max_seq_len()));
        data.push_back(std::move(m));
        Json root = Json::object();
        root.set("object", Json::str("list"));
        root.set("data", std::move(data));
        resp.send_json(200, root);
    }

    Json build_stats_json() const {
        GpuInfo g;
        SysInfo s;
        stats_collector.snapshot(g, s);
        const PrefixAnchorCache::Stats cs = anchors.stats();
        const BackendCapabilities caps = backend.capabilities();
        const BackendStatsSnapshot bstats = backend.stats_snapshot();
        const std::string config_hash =
            !caps.config_hash.empty() ? caps.config_hash : opts.config_hash;
        Json root = Json::object();
        const double uptime_s = secs_since(started);
        const std::string version = backend_version();
        root.set("object", Json::str("citrusmaxima.stats"));
        root.set("status", Json::str("ok"));
        root.set("engine", Json::str(backend.engine_label()));
        root.set("family_id", Json::str(caps.family_id));
        root.set("model", Json::str(opts.display_model));
        root.set("served_model", Json::str(opts.served_model_name));
        if (!opts.model_dir.empty()) root.set("model_dir", Json::str(opts.model_dir));
        root.set("uptime_s", Json::number(uptime_s));
        root.set("server_version", Json::str(version));
        root.set("version", Json::str(version));
        root.set("config_hash", Json::str(config_hash));
        {
            Json capj = Json::object();
            capj.set("family_id", Json::str(caps.family_id));
            capj.set("is_moe", Json::boolean(caps.is_moe));
            capj.set("supports_prefix_cache", Json::boolean(caps.supports_prefix_cache));
            capj.set("supports_session_snapshots",
                     Json::boolean(caps.supports_session_snapshots));
            capj.set("supports_vision", Json::boolean(caps.supports_vision));
            capj.set("drafter_label",
                     Json::str(caps.drafter_label.empty() ? backend.drafter_label()
                                                         : caps.drafter_label));
            if (!caps.server_version.empty()) capj.set("server_version", Json::str(caps.server_version));
            root.set("capabilities", std::move(capj));
        }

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
        sysj.set("cpu_pct", Json::number(s.cpu_pct));
        sysj.set("cpu_name", Json::str(s.cpu_name));
        sysj.set("cpu_cores", Json::integer(int64_t(s.cpu_cores)));
        sysj.set("cpu_threads", Json::integer(int64_t(s.cpu_threads)));
        sysj.set("ram_used_bytes", Json::integer(int64_t(s.ram_used_bytes)));
        sysj.set("ram_total_bytes", Json::integer(int64_t(s.ram_total_bytes)));
        sysj.set("disk_read_mb_s", Json::number(s.disk_read_mb_s));
        sysj.set("disk_write_mb_s", Json::number(s.disk_write_mb_s));
        root.set("system", std::move(sysj));

        Json live = Json::object();
        double dec = 0.0, pre = 0.0, spec = 0.0;
        double pre_eff = 0.0, live_prefix_pct_val = 0.0;
        int used_tokens = 0;
        std::vector<double> hist;
        LastRequestInfo lr;
        std::vector<RecentRequestInfo> recent_copy;
        int state_i = 0;
        int live_gen = 0, live_prompt = 0, pre_done = 0, phase_i = 0;
        uint64_t req_total = 0, req_cancelled = 0, req_errors = 0;
        uint64_t prompt_tokens_total_c = 0, completion_tokens_total_c = 0;
        uint64_t reasoning_tokens_total_c = 0, stop_hits_total_c = 0;
        uint64_t spec_rounds_c = 0, spec_proposed_c = 0, spec_accepted_c = 0;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            const bool b = busy || running > 0;
            dec = b ? live_decode_tok_s : 0.0;
            pre = b ? live_prefill_tok_s : (last.valid ? last.prefill_tok_s : 0.0);
            spec = b ? live_spec_accept_rate : (last.valid ? last.spec_accept_rate : 0.0);
            pre_eff = b ? live_effective_prefill_tok_s
                        : (last.valid ? last.effective_prefill_tok_s : pre);
            live_prefix_pct_val = live_prefix_hit_pct;
            used_tokens = b ? (live_prompt_tokens + live_gen_tokens)
                            : (last.valid ? last.prompt_tokens + last.generated_tokens : 0);
            hist = tps_history;
            lr = last;
            recent_copy = recent_requests;
            state_i = live_state;
            live_gen = live_gen_tokens;
            live_prompt = live_prompt_tokens;
            pre_done = live_prefill_done;
            phase_i = live_phase;
            req_total = requests_total;
            req_cancelled = cancellations_total;
            req_errors = errors_total;
            prompt_tokens_total_c = prompt_tokens_total;
            completion_tokens_total_c = completion_tokens_total;
            reasoning_tokens_total_c = reasoning_tokens_total;
            stop_hits_total_c = stop_hits_total;
            spec_rounds_c = spec_rounds_total;
            spec_proposed_c = spec_proposed_total;
            spec_accepted_c = spec_accepted_total;
        }
        const char* state_s = state_i == 2 ? "decoding"
                                           : (state_i == 1 ? "prefilling" : "idle");
        const char* phase_s = phase_i == 1 ? "prefill"
                                           : (phase_i == 2 ? "thinking"
                                                           : (phase_i == 3 ? "content" : "idle"));
        root.set("state", Json::str(state_s));
        root.set("phase", Json::str(phase_s));
        root.set("live_gen_tokens", Json::integer(live_gen));
        root.set("live_prompt_tokens", Json::integer(live_prompt));
        root.set("live_prefill_done", Json::integer(pre_done));
        live.set("prefill_tok_s", Json::number(pre));
        live.set("effective_prefill_tok_s", Json::number(pre_eff));
        live.set("prefill_done_tokens", Json::integer(pre_done));
        live.set("prefill_pct", Json::number(
            live_prompt > 0 ? 100.0 * double(pre_done) / double(live_prompt) : 0.0));
        live.set("decode_tok_s", Json::number(dec));
        live.set("spec_accept_rate", Json::number(spec));
        const bool use_backend_pc = caps.reports_prefix_stats;
        const uint64_t pc_hits_base = use_backend_pc ? bstats.prefix_hits : cs.hits;
        const uint64_t pc_misses_base = use_backend_pc ? bstats.prefix_misses : cs.misses;
        const uint64_t total_lookups = pc_hits_base + pc_misses_base;
        double prefix_hit_pct =
            total_lookups > 0
                ? 100.0 * double(pc_hits_base) / double(total_lookups)
                : 0.0;
        const bool busy_now = (state_i != 0);
        if (busy_now) {
            prefix_hit_pct = live_prefix_pct_val;
        } else if (!use_backend_pc && lr.valid && lr.prefix_hit_pct > prefix_hit_pct) {
            prefix_hit_pct = lr.prefix_hit_pct;
        }
        live.set("prefix_hit_pct", Json::number(prefix_hit_pct));
        live.set("phase", Json::str(phase_s));
        Json histj = Json::array();
        for (double v : hist) histj.push_back(Json::number(v));
        live.set("tps_history", std::move(histj));
        root.set("live", std::move(live));

        Json kv = Json::object();
        kv.set("used_tokens", Json::integer(used_tokens));
        kv.set("max_tokens", Json::integer(backend.max_seq_len()));
        root.set("kv", std::move(kv));

        Json experts = Json::object();
        const int hot_experts = caps.is_moe ? bstats.hot_experts : 0;
        const int total_experts = caps.is_moe ? bstats.total_experts : 0;
        experts.set("hot", Json::integer(hot_experts));
        experts.set("total", Json::integer(total_experts));
        experts.set("is_moe", Json::boolean(caps.is_moe));
        experts.set("hit_rate", Json::number(bstats.expert_hit_rate));
        experts.set("cache_bytes", Json::integer(int64_t(bstats.expert_cache_bytes)));
        root.set("experts", std::move(experts));

        const bool use_backend_prefix_stats = caps.reports_prefix_stats;
        int prompt_ends_used = bstats.prompt_ends_used;
        int prompt_ends_max = bstats.prompt_ends_max;
        if (prompt_ends_max == 0 && backend.chat_dialect().supports_prompt_end_cache) {
            prompt_ends_max = 1;
            prompt_ends_used = lr.valid ? 1 : 0;
        }
        const uint64_t pc_hits = use_backend_prefix_stats ? bstats.prefix_hits : cs.hits;
        const uint64_t pc_misses = use_backend_prefix_stats ? bstats.prefix_misses : cs.misses;
        const int pc_anchors_used =
            use_backend_prefix_stats ? bstats.anchors_used : int(cs.anchors_used);
        const int pc_anchors_max =
            use_backend_prefix_stats ? bstats.anchors_max : int(cs.anchors_max);
        const uint64_t pc_snapshots_used =
            use_backend_prefix_stats ? bstats.snapshots_used : 0;
        const uint64_t pc_snapshots_max =
            use_backend_prefix_stats ? bstats.snapshots_max : 0;
        const uint64_t pc_snapshot_bytes =
            use_backend_prefix_stats ? bstats.snapshot_bytes : 0;
        const uint64_t pc_saved_prefill =
            use_backend_prefix_stats ? bstats.saved_prefill_tokens
                                     : cs.saved_prefill_tokens;
        Json pc = Json::object();
        pc.set("anchors_used", Json::integer(int64_t(pc_anchors_used)));
        pc.set("anchors_max", Json::integer(int64_t(pc_anchors_max)));
        pc.set("prompt_ends_used", Json::integer(prompt_ends_used));
        pc.set("prompt_ends_max", Json::integer(prompt_ends_max));
        pc.set("snapshots_used", Json::integer(int64_t(pc_snapshots_used)));
        pc.set("snapshots_max", Json::integer(int64_t(pc_snapshots_max)));
        pc.set("snapshot_bytes", Json::integer(int64_t(pc_snapshot_bytes)));
        pc.set("hits", Json::integer(int64_t(pc_hits)));
        pc.set("misses", Json::integer(int64_t(pc_misses)));
        pc.set("restores", Json::integer(int64_t(cs.restores)));
        pc.set("restore_failures", Json::integer(int64_t(cs.restore_failures)));
        pc.set("saved_prefill_tokens", Json::integer(int64_t(pc_saved_prefill)));
        if (use_backend_prefix_stats)
            pc.set("backend_hits", Json::integer(int64_t(pc_hits)));
        root.set("prefix_cache", std::move(pc));

        const VisionCacheStats vc = backend.vision_cache_stats();
        Json vcj = Json::object();
        vcj.set("hits", Json::integer(int64_t(vc.hits)));
        vcj.set("misses", Json::integer(int64_t(vc.misses)));
        vcj.set("evictions", Json::integer(int64_t(vc.evictions)));
        vcj.set("entries", Json::integer(int64_t(vc.entries)));
        vcj.set("bytes", Json::integer(int64_t(vc.bytes)));
        vcj.set("max_entries", Json::integer(int64_t(vc.max_entries)));
        vcj.set("max_bytes", Json::integer(int64_t(vc.max_bytes)));
        root.set("vision_cache", std::move(vcj));

        Json queue = Json::object();
        int wq = 0, rq = 0;
        {
            std::lock_guard<std::mutex> lk(state_mu);
            wq = waiting;
            rq = running;
        }
        queue.set("running", Json::integer(rq));
        queue.set("waiting", Json::integer(wq));
        queue.set("max_queue", Json::integer(1));
        queue.set("depth", Json::integer(wq + (rq > 0 ? 1 : 0)));
        root.set("queue", std::move(queue));

        Json drafter = Json::object();
        drafter.set("label", Json::str(caps.drafter_label.empty() ? backend.drafter_label()
                                                                  : caps.drafter_label));
        root.set("drafter", std::move(drafter));

        Json recent_arr = Json::array();
        for (const auto& rec : recent_copy) {
            Json o = Json::object();
            o.set("time", Json::str(rec.time));
            o.set("status", Json::str(rec.status));
            o.set("prompt", Json::integer(rec.prompt));
            o.set("cached", Json::integer(rec.cached));
            o.set("output", Json::integer(rec.output));
            o.set("decode_tps", Json::number(rec.decode_tps));
            o.set("ttft_s", Json::number(rec.ttft_s));
            o.set("duration_s", Json::number(rec.duration_s));
            o.set("domain", Json::str(rec.domain));
            o.set("domain_id", Json::integer(rec.domain_id));
            o.set("hit_rate", Json::number(rec.hit_rate));
            o.set("promote_swaps", Json::integer(rec.promote_swaps));
            o.set("prefix_hit_pct", Json::number(rec.prefix_hit_pct));
            o.set("prefill_mode", Json::str(rec.prefill_mode));
            o.set("spec_active", Json::boolean(rec.spec_active));
            o.set("spec_accept_rate", Json::number(rec.spec_accept_rate));
            recent_arr.push_back(std::move(o));
        }
        root.set("recent_requests", std::move(recent_arr));

        if (lr.valid) {
            Json l = Json::object();
            l.set("id", Json::str(lr.id));
            l.set("status", Json::str(lr.status));
            l.set("prompt_tokens", Json::integer(lr.prompt_tokens));
            l.set("generated_tokens", Json::integer(lr.generated_tokens));
            l.set("reasoning_tokens", Json::integer(lr.reasoning_tokens));
            l.set("cached_tokens", Json::integer(lr.cached_tokens));
            l.set("prefix_hit_pct", Json::number(lr.prefix_hit_pct));
            l.set("prefill_mode", Json::str(lr.prefill_mode));
            l.set("temperature", Json::number(lr.temperature));
            l.set("top_p", Json::number(lr.top_p));
            l.set("top_k", Json::integer(lr.top_k));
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
            l.set("spec_rounds", Json::integer(int64_t(lr.spec_rounds)));
            l.set("spec_proposed", Json::integer(int64_t(lr.spec_proposed)));
            l.set("spec_accepted", Json::integer(int64_t(lr.spec_accepted)));
            l.set("spec_mean_accepted_len", Json::number(lr.spec_mean_accepted_len));
            l.set("spec_draft_ms", Json::number(lr.spec_draft_ms));
            l.set("spec_verify_ms", Json::number(lr.spec_verify_ms));
            l.set("spec_commit_ms", Json::number(lr.spec_commit_ms));
            l.set("prefix_hit", Json::boolean(lr.prefix_hit));
            l.set("prefix_hit_tokens", Json::integer(lr.prefix_hit_tokens));
            l.set("vision_ms", Json::number(lr.vision_s * 1000.0));
            l.set("vision_cache_hit", Json::boolean(lr.vision_cache_hit));
            l.set("vision_tokens", Json::integer(lr.vision_tokens));
            l.set("finish_reason", Json::str(lr.finish_reason));
            l.set("domain", Json::str(lr.domain));
            l.set("domain_id", Json::integer(lr.domain_id));
            l.set("hit_rate", Json::number(lr.hit_rate));
            l.set("promote_swaps", Json::integer(lr.promote_swaps));
            root.set("last_request", std::move(l));
        }
        const std::string drafter_label =
            caps.drafter_label.empty() ? backend.drafter_label() : caps.drafter_label;
        if (caps.family_id == "muse_glimmer" || lr.spec_active || lr.spec_rounds > 0 ||
            drafter_label.find("DFlash") != std::string::npos ||
            drafter_label.find("dflash") != std::string::npos) {
            Json sp = Json::object();
            sp.set("active", Json::boolean(lr.spec_active));
            sp.set("configured_dflash",
                   Json::boolean(drafter_label.find("dflash") != std::string::npos ||
                                 drafter_label.find("DFlash") != std::string::npos));
            sp.set("configured_suffix",
                   Json::boolean(drafter_label.find("suffix") != std::string::npos));
            sp.set("rounds", Json::integer(int64_t(lr.spec_rounds)));
            sp.set("dflash_rounds", Json::integer(int64_t(lr.spec_dflash_rounds)));
            sp.set("suffix_rounds", Json::integer(int64_t(lr.spec_suffix_rounds)));
            sp.set("hybrid_rounds", Json::integer(int64_t(lr.spec_hybrid_rounds)));
            sp.set("proposed_drafts", Json::integer(int64_t(lr.spec_proposed)));
            sp.set("accepted_drafts", Json::integer(int64_t(lr.spec_accepted)));
            sp.set("verify_tokens", Json::integer(int64_t(lr.spec_verify_tokens)));
            sp.set("adaptive_t", Json::boolean(true));
            sp.set("acceptance_rate", Json::number(lr.spec_accept_rate));
            sp.set("acceptance_pct", Json::number(lr.spec_accept_rate * 100.0));
            sp.set("mean_accepted_len", Json::number(lr.spec_mean_accepted_len));
            sp.set("draft_ms_per_round", Json::number(lr.spec_draft_ms));
            sp.set("verify_ms_per_round", Json::number(lr.spec_verify_ms));
            sp.set("commit_ms_per_round", Json::number(lr.spec_commit_ms));
            sp.set("rounds_total", Json::integer(int64_t(spec_rounds_c)));
            sp.set("proposed_drafts_total", Json::integer(int64_t(spec_proposed_c)));
            sp.set("accepted_drafts_total", Json::integer(int64_t(spec_accepted_c)));
            root.set("spec", std::move(sp));
        }
        Json ctr = Json::object();
        ctr.set("committed_decode_tokens", Json::integer(int64_t(completion_tokens_total_c)));
        ctr.set("computed_prefill_tokens", Json::integer(int64_t(prompt_tokens_total_c)));
        ctr.set("decode_rounds", Json::integer(int64_t(spec_rounds_c)));
        ctr.set("requests_total", Json::integer(int64_t(req_total)));
        ctr.set("cancelled_total", Json::integer(int64_t(req_cancelled)));
        ctr.set("errors_total", Json::integer(int64_t(req_errors)));
        root.set("counters", std::move(ctr));
        // Flat counters (Muse Glimmer legacy /stats schema and MG metrics).
        root.set("requests_total", Json::integer(int64_t(req_total)));
        root.set("errors_total", Json::integer(int64_t(req_errors)));
        root.set("prompt_tokens_total", Json::integer(int64_t(prompt_tokens_total_c)));
        root.set("completion_tokens_total", Json::integer(int64_t(completion_tokens_total_c)));
        root.set("reasoning_tokens_total", Json::integer(int64_t(reasoning_tokens_total_c)));
        root.set("stop_hits_total", Json::integer(int64_t(stop_hits_total_c)));
        root.set("cancellations_total", Json::integer(int64_t(req_cancelled)));
        root.set("uptime_seconds", Json::number(uptime_s));
        const Json extra = backend.stats_extra();
        if (extra.is_object()) merge_json_extra(root, extra);
        return root;
    }

    std::string build_metrics_text() const {
        GpuInfo g;
        SysInfo s;
        stats_collector.snapshot(g, s);
        const Json st = build_stats_json();
        auto num_of = [&](const char* k1, const char* k2) -> double {
            const Json* a = st.find(k1);
            if (!a || !a->is_object()) return 0.0;
            const Json* b = a->find(k2);
            return (b && b->is_number()) ? b->as_double() : 0.0;
        };
        auto root_num = [&](const char* key) -> double {
            const Json* v = st.find(key);
            return (v && v->is_number()) ? v->as_double() : 0.0;
        };
        std::string out;
        char line[256];
        auto metric = [&](const char* name, const char* help, const char* type, double v) {
            if (!std::isfinite(v)) v = 0.0;
            out += "# HELP ";
            out += name;
            out += " ";
            out += help;
            out += "\n# TYPE ";
            out += name;
            out += " ";
            out += type;
            out += "\n";
            std::snprintf(line, sizeof(line), "%s %.6g\n", name, v);
            out += line;
        };
        metric("citrusmaxima_uptime_seconds", "Server uptime in seconds", "gauge",
               root_num("uptime_s"));
        metric("citrusmaxima_decode_tok_s", "Live/last decode tokens per second", "gauge",
               num_of("live", "decode_tok_s"));
        metric("citrusmaxima_prefill_tok_s", "Live/last prefill tokens per second", "gauge",
               num_of("live", "prefill_tok_s"));
        metric("citrusmaxima_effective_prefill_tok_s",
               "Live/last effective prefill tokens per second", "gauge",
               num_of("live", "effective_prefill_tok_s"));
        metric("citrusmaxima_spec_accept_rate", "Speculative acceptance rate (0..1)", "gauge",
               num_of("live", "spec_accept_rate"));
        metric("citrusmaxima_prefix_hit_pct", "Prefix anchor hit percentage", "gauge",
               num_of("live", "prefix_hit_pct"));
        metric("citrusmaxima_queue_depth", "Active queue depth", "gauge",
               num_of("queue", "depth"));
        metric("citrusmaxima_kv_used_tokens", "KV context tokens in use", "gauge",
               num_of("kv", "used_tokens"));
        metric("citrusmaxima_kv_max_tokens", "KV context capacity tokens", "gauge",
               num_of("kv", "max_tokens"));
        metric("citrusmaxima_experts_hot", "Hot VRAM experts per layer", "gauge",
               num_of("experts", "hot"));
        metric("citrusmaxima_experts_total", "Total experts per layer", "gauge",
               num_of("experts", "total"));
        metric("citrusmaxima_prefix_anchors_used", "Resident prefix anchors", "gauge",
               num_of("prefix_cache", "anchors_used"));
        metric("citrusmaxima_prefix_anchors_max", "Prefix anchor capacity", "gauge",
               num_of("prefix_cache", "anchors_max"));
        metric("citrusmaxima_prefix_prompt_ends_used", "Prompt-end prefix cache slots used",
               "gauge", num_of("prefix_cache", "prompt_ends_used"));
        metric("citrusmaxima_prefix_prompt_ends_max", "Prompt-end prefix cache capacity", "gauge",
               num_of("prefix_cache", "prompt_ends_max"));
        metric("citrusmaxima_prefix_cache_hits_total", "Prefix cache hits", "counter",
               num_of("prefix_cache", "hits"));
        metric("citrusmaxima_prefix_cache_misses_total", "Prefix cache misses", "counter",
               num_of("prefix_cache", "misses"));
        metric("citrusmaxima_prefix_cache_restores_total", "Successful prefix anchor restores",
               "counter", num_of("prefix_cache", "restores"));
        metric("citrusmaxima_prefix_cache_restore_failures_total",
               "Failed prefix anchor restores", "counter",
               num_of("prefix_cache", "restore_failures"));
        metric("citrusmaxima_saved_prefill_tokens_total", "Prefill tokens skipped by prefix reuse",
               "counter", num_of("prefix_cache", "saved_prefill_tokens"));
        metric("citrusmaxima_requests_total", "Completed requests", "counter",
               root_num("requests_total"));
        metric("citrusmaxima_request_errors_total", "Failed requests", "counter",
               root_num("errors_total"));
        metric("citrusmaxima_errors_total", "Failed requests (legacy alias)", "counter",
               root_num("errors_total"));
        metric("citrusmaxima_requests_cancelled_total",
               "Requests aborted by client disconnect", "counter",
               root_num("cancellations_total"));
        metric("citrusmaxima_cancellations_total", "Cancelled requests (legacy alias)",
               "counter", root_num("cancellations_total"));
        metric("citrusmaxima_prompt_tokens_total", "Total prompt tokens processed", "counter",
               root_num("prompt_tokens_total"));
        metric("citrusmaxima_prefill_tokens_total", "Total prefill tokens processed (alias)",
               "counter", root_num("prompt_tokens_total"));
        metric("citrusmaxima_completion_tokens_total", "Total completion tokens generated",
               "counter", root_num("completion_tokens_total"));
        metric("citrusmaxima_decode_tokens_total", "Total decode tokens generated (alias)",
               "counter", root_num("completion_tokens_total"));
        metric("citrusmaxima_reasoning_tokens_total", "Total reasoning tokens generated",
               "counter", root_num("reasoning_tokens_total"));
        metric("citrusmaxima_stop_hits_total", "Normal stop completions", "counter",
               root_num("stop_hits_total"));
        {
            const VisionCacheStats vc = backend.vision_cache_stats();
            metric("citrusmaxima_vision_cache_hits_total", "Vision embedding cache hits",
                   "counter", double(vc.hits));
            metric("citrusmaxima_vision_cache_misses_total", "Vision embedding cache misses",
                   "counter", double(vc.misses));
            metric("citrusmaxima_vision_cache_entries", "Vision embedding cache entries",
                   "gauge", double(vc.entries));
            metric("citrusmaxima_vision_cache_bytes", "Vision embedding cache bytes", "gauge",
                   double(vc.bytes));
        }
        if (g.available) {
            metric("citrusmaxima_gpu_vram_used_bytes", "GPU VRAM used bytes", "gauge",
                   double(g.vram_used_bytes));
            metric("citrusmaxima_gpu_vram_total_bytes", "GPU VRAM total bytes", "gauge",
                   double(g.vram_total_bytes));
            if (g.has_util) metric("citrusmaxima_gpu_util_pct", "GPU utilization percent", "gauge", g.util_pct);
            if (g.has_temp) metric("citrusmaxima_gpu_temp_c", "GPU temperature Celsius", "gauge", g.temp_c);
            if (g.has_power) metric("citrusmaxima_gpu_power_w", "GPU power draw watts", "gauge", g.power_w);
        }
        if (s.has_cpu_pct) metric("citrusmaxima_cpu_pct", "Host CPU utilization percent", "gauge", s.cpu_pct);
        metric("citrusmaxima_ram_used_bytes", "Host RAM used bytes", "gauge", double(s.ram_used_bytes));
        metric("citrusmaxima_ram_total_bytes", "Host RAM total bytes", "gauge", double(s.ram_total_bytes));
        return out;
    }

    // ---- OpenAI handlers ----
    void handle_chat(const HttpRequest& req, HttpResponder& resp) {
        Json body;
        std::string err;
        if (!parse_json(req.body, body, err)) {
            record_request_error();
            resp.send_error(400, "invalid JSON request body: " + err);
            return;
        }
        if (!body.is_object()) {
            record_request_error();
            resp.send_error(400, "request body must be a JSON object");
            return;
        }
        const Json* msgs_j = body.find("messages");
        if (!msgs_j || !msgs_j->is_array()) {
            record_request_error();
            resp.send_error(400, "messages must be an array");
            return;
        }
        const ChatDialect& dialect = backend.chat_dialect();
        const std::string configured_default =
            opts.default_reasoning_effort.empty()
                ? std::string(dialect.default_reasoning_effort)
                : opts.default_reasoning_effort;
        std::string normalized_default;
        if (!dialect.validate_reasoning_effort(configured_default, normalized_default, err)) {
            record_request_error();
            resp.send_error(400, err);
            return;
        }
        // Family chat protocol adapter (Muse Glimmer / future Mistral 5)
        // handles its own raw template rendering + tokenizer. Validation of
        // reasoning_effort still runs through the shared ChatDialect above.
        if (const IChatProtocol* proto = backend.chat_protocol()) {
            std::string raw_effort;
            bool has_explicit = false;
            if (!proto->extract_reasoning_effort(body, raw_effort, has_explicit, err)) {
                record_request_error();
                resp.send_error(400, err);
                return;
            }
            std::string effective_effort;
            if (has_explicit) {
                std::string verr;
                if (raw_effort.empty() ||
                    !dialect.validate_reasoning_effort(raw_effort, effective_effort, verr)) {
                    record_request_error();
                    resp.send_error(400, reasoning_effort_error(dialect, raw_effort, verr));
                    return;
                }
            } else {
                effective_effort = normalized_default;
            }
            ChatToolPolicy tool_policy;
            if (!proto->extract_tool_policy(body, tool_policy, err)) {
                record_request_error();
                resp.send_error(400, err);
                return;
            }
            std::vector<uint32_t> prompt_ids;
            std::vector<std::string> image_refs;
            bool thinking_on = true;
            if (!proto->build_chat_prompt(body, *msgs_j, effective_effort, prompt_ids,
                                          image_refs, thinking_on, err)) {
                record_request_error();
                resp.send_error(400, err);
                return;
            }
            RequestParams p;
            p.is_chat = true;
            p.prompt_ids = std::move(prompt_ids);
            p.image_refs = std::move(image_refs);
            p.thinking_on = thinking_on;
            p.tool_policy = tool_policy;
            p.tool_choice_required = tool_policy.tool_choice_required;
            p.tool_names = tool_policy.tool_names;
            p.raw_body = &body;
            if (!fill_common_params(body, p, resp, err)) return;
            run_generation(p, resp);
            return;
        }
        std::vector<Tokenizer::ChatMessage> messages;
        std::vector<std::string> image_refs;
        if (!Tokenizer::parse_chat_messages(*msgs_j, messages, err, &image_refs)) {
            record_request_error();
            resp.send_error(400, err);
            return;
        }
        for (const auto& ref : image_refs) {
            if (ref.empty()) {
                record_request_error();
                resp.send_error(400, "image part is missing its image reference");
                return;
            }
        }
        std::vector<Json> tools;
        if (!Tokenizer::normalize_tools(body.find("tools"), tools, err)) {
            record_request_error();
            resp.send_error(400, err);
            return;
        }
        auto tool_name_of = [](const Json& t) -> std::string {
            const Json* fn = t.find("function");
            if (fn && fn->is_object()) return fn->get_string("name", "");
            return "";
        };
        std::vector<std::string> declared_names;
        for (const Json& t : tools) {
            const std::string nm = tool_name_of(t);
            if (!nm.empty()) declared_names.push_back(nm);
        }
        // ---- tool_choice validation (OpenAI-compatible) ----
        enum class ToolChoiceMode { Auto, None, Required, Specific };
        ToolChoiceMode tc_mode = ToolChoiceMode::Auto;
        std::string tc_specific_name;
        if (const Json* tcj = body.find("tool_choice"); tcj && !tcj->is_null()) {
            if (tcj->is_string()) {
                if (tcj->s == "auto") {
                    tc_mode = ToolChoiceMode::Auto;
                } else if (tcj->s == "none") {
                    tc_mode = ToolChoiceMode::None;
                } else if (tcj->s == "required") {
                    tc_mode = ToolChoiceMode::Required;
                } else {
                    record_request_error();
                    resp.send_error(
                        400, "invalid tool_choice: expected \"auto\", \"none\", \"required\", "
                             "or {\"type\":\"function\",\"function\":{\"name\":...}}");
                    return;
                }
            } else if (tcj->is_object()) {
                const std::string typ = tcj->get_string("type", "");
                const Json* fn = tcj->find("function");
                const std::string nm =
                    (fn && fn->is_object()) ? fn->get_string("name", "") : std::string();
                if (typ != "function" || !fn || !fn->is_object() || nm.empty()) {
                    record_request_error();
                    resp.send_error(400, "invalid tool_choice: expected "
                                         "{\"type\":\"function\",\"function\":{\"name\":...}}");
                    return;
                }
                bool found = false;
                for (const auto& n : declared_names) {
                    if (n == nm) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    record_request_error();
                    resp.send_error(400,
                                    "invalid tool_choice: function \"" + nm +
                                        "\" is not declared in tools");
                    return;
                }
                tc_mode = ToolChoiceMode::Specific;
                tc_specific_name = nm;
            } else {
                record_request_error();
                resp.send_error(400, "invalid tool_choice: unsupported value type");
                return;
            }
        }
        if (tc_mode == ToolChoiceMode::Required && tools.empty()) {
            record_request_error();
            resp.send_error(400, "tool_choice \"required\" requires a non-empty tools array");
            return;
        }
        if (tc_mode == ToolChoiceMode::None) {
            tools.clear();
            declared_names.clear();
        } else if (tc_mode == ToolChoiceMode::Specific) {
            std::vector<Json> filtered;
            for (const Json& t : tools) {
                if (tool_name_of(t) == tc_specific_name) filtered.push_back(t);
            }
            tools = std::move(filtered);
            declared_names.assign(1, tc_specific_name);
        }
        Tokenizer::ChatOptions copts;
        if (tc_mode == ToolChoiceMode::Required) copts.require_tool_call = true;
        if (!Tokenizer::parse_chat_request_controls(body, copts, err)) {
            record_request_error();
            resp.send_error(400, err);
            return;
        }
        if (!copts.has_reasoning_effort && dialect.family_id != "qwen4") {
            const Json* re = body.find("reasoningEffort");
            if (!re) {
                const Json* rj = body.find("reasoning");
                if (rj && rj->is_object()) re = rj->find("effort");
            }
            if (re && !re->is_null()) {
                if (!re->is_string()) {
                    record_request_error();
                    resp.send_error(400, "reasoning_effort must be a string");
                    return;
                }
                copts.has_reasoning_effort = true;
                copts.reasoning_effort = re->s;
            }
        }
        const bool explicit_effort = copts.has_reasoning_effort;
        std::string effective_effort;
        if (explicit_effort) {
            std::string verr;
            if (copts.reasoning_effort.empty() ||
                !dialect.validate_reasoning_effort(copts.reasoning_effort, effective_effort,
                                                   verr)) {
                record_request_error();
                resp.send_error(
                    400, reasoning_effort_error(dialect, copts.reasoning_effort, verr));
                return;
            }
        } else if (dialect.supports_enable_thinking && copts.has_enable_thinking) {
            effective_effort = copts.enable_thinking ? "high" : "off";
        } else {
            effective_effort = normalized_default;
        }
        if (dialect.supports_enable_thinking && copts.has_enable_thinking && explicit_effort) {
            if (!copts.enable_thinking && effective_effort != "off") {
                record_request_error();
                resp.send_error(400,
                                "conflict thinking settings: enable_thinking=False with "
                                "reasoning_effort=" + effective_effort);
                return;
            }
            if (copts.enable_thinking && effective_effort == "off") {
                record_request_error();
                resp.send_error(400,
                                "conflict thinking settings: enable_thinking=True with "
                                "reasoning_effort=off");
                return;
            }
        }
        copts.has_enable_thinking = false;
        copts.has_reasoning_effort = true;
        copts.reasoning_effort =
            qwen4_compatible_effort(dialect.family_id, effective_effort);
        std::vector<uint32_t> prompt_ids;
        if (!tok.build_chat_prompt(messages, tools, copts, prompt_ids, err)) {
            record_request_error();
            resp.send_error(400, err);
            return;
        }
        RequestParams p;
        p.is_chat = true;
        p.prompt_ids = std::move(prompt_ids);
        p.image_refs = std::move(image_refs);
        p.thinking_on = (effective_effort != "off");
        if (tc_mode == ToolChoiceMode::None) {
            p.tool_choice_none = true;
        } else if (tc_mode == ToolChoiceMode::Required) {
            p.tool_choice_required = true;
            p.validate_tools = true;
            p.tool_names = declared_names;
        } else if (tc_mode == ToolChoiceMode::Specific) {
            p.validate_tools = true;
            p.tool_names = declared_names;
        } else if (const Json* tj = body.find("tools"); tj && !tj->is_null()) {
            p.validate_tools = true;
            p.tool_names = declared_names;
        }
        p.raw_body = &body;
        if (!fill_common_params(body, p, resp, err)) return;
        run_generation(p, resp);
    }

    void handle_completions(const HttpRequest& req, HttpResponder& resp) {
        Json body;
        std::string err;
        if (!parse_json(req.body, body, err)) {
            record_request_error();
            resp.send_error(400, "invalid JSON request body: " + err);
            return;
        }
        if (!body.is_object()) {
            record_request_error();
            resp.send_error(400, "request body must be a JSON object");
            return;
        }
        const Json* prompt = body.find("prompt");
        RequestParams p;
        p.is_chat = false;
        if (!prompt) {
            record_request_error();
            resp.send_error(400, "prompt is required");
            return;
        }
        const IChatProtocol* proto = backend.chat_protocol();
        if (proto) {
            if (!proto->encode_completion_prompt(*prompt, p.prompt_ids, err)) {
                record_request_error();
                resp.send_error(400, err.empty() ? "invalid prompt" : err);
                return;
            }
            if (p.prompt_ids.empty()) {
                record_request_error();
                resp.send_error(400, "prompt tokenized to empty sequence");
                return;
            }
        } else if (prompt->is_string()) {
            p.prompt_ids = tok.encode_segment(prompt->s, false);
        } else if (prompt->is_array()) {
            if (prompt->arr.empty()) {
                record_request_error();
                resp.send_error(400, "prompt array is empty");
                return;
            }
            bool all_int = true, all_str = true;
            for (const Json& item : prompt->arr) {
                if (!item.is_int()) all_int = false;
                if (!item.is_string()) all_str = false;
            }
            if (all_int) {
                const int vocab = backend.vocab_size() > 0 ? backend.vocab_size()
                                                            : tok.vocab_size();
                for (const Json& item : prompt->arr) {
                    const int64_t id = item.as_int(-1);
                    if (id < 0 || id >= vocab) {
                        record_request_error();
                        resp.send_error(400, "prompt token id out of range");
                        return;
                    }
                    p.prompt_ids.push_back(uint32_t(id));
                }
            } else if (all_str && prompt->arr.size() == 1) {
                p.prompt_ids = tok.encode_segment(prompt->arr[0].s, false);
            } else {
                record_request_error();
                resp.send_error(400, "only a single string prompt or one token-id array is supported");
                return;
            }
        } else {
            record_request_error();
            resp.send_error(400, "prompt must be a string or array");
            return;
        }
        p.raw_body = &body;
        if (!fill_common_params(body, p, resp, err)) return;
        run_generation(p, resp);
    }

    bool fill_common_params(const Json& body, RequestParams& p, HttpResponder& resp,
                            std::string& err) {
        (void)err;
        p.model = body.get_string("model", opts.served_model_name);
        if (p.model.empty()) p.model = opts.served_model_name;
        const Json* stream_j = body.find("stream");
        if (stream_j && !stream_j->is_null()) {
            if (!stream_j->is_bool()) {
                record_request_error();
                resp.send_error(400, "stream must be a boolean");
                return false;
            }
            p.stream = stream_j->b;
        }
        {
            const IChatProtocol* usage_proto = backend.chat_protocol();
            const bool default_usage =
                usage_proto && usage_proto->default_stream_include_usage();
            p.include_usage = default_usage;
            if (const Json* so = body.find("stream_options"); so && so->is_object()) {
                p.include_usage = so->get_bool("include_usage", default_usage);
            }
        }
        // Sampling parameters: omitted fields take the configured Qwen4
        // coding/agent defaults (server CLI --default-temperature etc.).
        // Explicit "temperature": 0 is preserved and forces exact greedy in
        // the engine even when penalty defaults are non-neutral.
        auto read_num = [&](const char* name, double def, double& out) -> bool {
            const Json* j = body.find(name);
            if (!j || j->is_null()) {
                out = def;
                return true;
            }
            if (!j->is_number()) {
                record_request_error();
                resp.send_error(400, std::string(name) + " must be a number");
                return false;
            }
            out = j->as_double(def);
            if (!std::isfinite(out)) {
                record_request_error();
                resp.send_error(400, std::string(name) + " must be finite");
                return false;
            }
            return true;
        };
        if (!read_num("temperature", opts.default_temperature, p.temperature)) return false;
        if (!read_num("top_p", opts.default_top_p, p.top_p)) return false;
        if (!read_num("presence_penalty", opts.default_presence_penalty,
                      p.presence_penalty))
            return false;
        if (!read_num("frequency_penalty", opts.default_frequency_penalty,
                      p.frequency_penalty))
            return false;
        if (!read_num("repetition_penalty", opts.default_repetition_penalty,
                      p.repetition_penalty))
            return false;
        {
            const Json* jk = body.find("top_k");
            if (!jk || jk->is_null()) {
                p.top_k = opts.default_top_k;
            } else if (!jk->is_number()) {
                record_request_error();
                resp.send_error(400, "top_k must be an integer");
                return false;
            } else {
                const int64_t k = jk->as_int(int64_t(opts.default_top_k));
                p.top_k = int(std::max<int64_t>(0, std::min<int64_t>(k, 1000000000)));
            }
        }
        p.seed = body.has("seed") ? body.get_int("seed", -1) : -1;
        {
            const Json* jie = body.find("ignore_eos");
            if (jie && !jie->is_null()) {
                if (!jie->is_bool()) {
                    record_request_error();
                    resp.send_error(400, "ignore_eos must be a boolean");
                    return false;
                }
                p.ignore_eos = jie->b;
            }
        }
        int64_t req_max = body.has("max_completion_tokens")
                              ? body.get_int("max_completion_tokens", opts.default_max_tokens)
                              : body.get_int("max_tokens", opts.default_max_tokens);
        if (req_max <= 0) {
            record_request_error();
            resp.send_error(400, "max_tokens must be >= 1");
            return false;
        }
        if (const Json* stop = body.find("stop"); stop && !stop->is_null()) {
            if (stop->is_string()) {
                if (!stop->s.empty()) p.stop_strings.push_back(stop->s);
            } else if (stop->is_array()) {
                for (const Json& s : stop->arr) {
                    if (s.is_string() && !s.s.empty()) p.stop_strings.push_back(s.s);
                }
            } else {
                record_request_error();
                resp.send_error(400, "stop must be a string or array of strings");
                return false;
            }
        }
        if (const Json* sti = body.find("stop_token_ids"); sti && sti->is_array()) {
            for (const Json& e : sti->arr) {
                if (e.is_number()) p.stop_token_ids.push_back(uint32_t(e.as_int()));
            }
        }
        const int max_seq = backend.max_seq_len();
        if (max_seq > 0 && int64_t(p.prompt_ids.size()) >= max_seq) {
            record_request_error();
            resp.send_error(400,
                            "This model's maximum context length is " + std::to_string(max_seq) +
                                " tokens; request has " + std::to_string(p.prompt_ids.size()) +
                                " prompt tokens",
                            "context_length_exceeded");
            return false;
        }
        int cap = req_max > int(1 << 30) ? (1 << 30) : int(req_max);
        if (max_seq > 0) {
            cap = std::min(cap, max_seq - int(p.prompt_ids.size()));
        }
        if (cap <= 0) {
            record_request_error();
            resp.send_error(400, "prompt leaves no room for generation",
                            "context_length_exceeded");
            return false;
        }
        p.max_tokens = cap;
        return true;
    }

    void run_generation(const RequestParams& p, HttpResponder& resp) {
        std::string ready_err;
        if (!backend.is_ready(&ready_err)) {
            record_request_error();
            resp.send_error(503, ready_err.empty() ? "engine not ready" : ready_err,
                            "service_unavailable");
            return;
        }
        const auto t_request = SteadyClock::now();
        SlotGuard slot(this);
        const auto t_gen = SteadyClock::now();

        const std::string rid = make_short_id(p.is_chat ? "chatcmpl-" : "cmpl-");
        const int64_t created = unix_now_s();

        // ---- Multimodal preparation (vision encode/cache + prompt expansion) ----
        // Runs before prefix-anchor lookup so multimodal requests participate in
        // the same anchor machinery as text-only requests. The anchor key
        // sequence uses hash-derived sentinels for image spans, so identical
        // history matches while different images at the same position never do.
        const bool is_mm = !p.image_refs.empty();
        MultimodalPrep mm_prep;
        bool prep_ok = true;
        std::string prep_err;
        if (is_mm) {
            GenRequest prep_req;
            prep_req.prompt_tokens = p.prompt_ids;
            prep_req.image_refs = p.image_refs;
            if (!backend.prepare_multimodal(prep_req, mm_prep, prep_err)) prep_ok = false;
        }
        const std::vector<uint32_t>& key_seq =
            (is_mm && prep_ok) ? mm_prep.prefix_key : p.prompt_ids;

        // ---- O8 prefix anchor restore ----
        IPrefixStateBackend* ps = backend.prefix_state();
        bool restore_ok = false;
        size_t resume_prefix_len = 0;
        uint64_t matched_anchor_id = 0;
        if (prep_ok && ps && anchors.capacity() > 0 && !key_seq.empty()) {
            const PrefixAnchorCache::Match m =
                anchors.peek_longest(key_seq.data(), key_seq.size());
            if (m.hit) {
                std::string rerr;
                if (anchors.restore(*ps, m.anchor_id, rerr)) {
                    restore_ok = true;
                    resume_prefix_len = m.prefix_len;
                    matched_anchor_id = m.anchor_id;
                    // Record hit/saved tokens ONLY after restore succeeded.
                    anchors.record_hit(m.prefix_len);
                    // This request will overwrite KV pages from
                    // resume_prefix_len onward, so cached anchors extending
                    // past it must be dropped before their pages go stale.
                    anchors.invalidate_longer(resume_prefix_len);
                } else {
                    // Matched anchor failed restore: counts as a miss from the
                    // cache effectiveness perspective (restore_failures already
                    // incremented inside restore(); engine logs the detail).
                    anchors.record_miss();
                }
            } else {
                anchors.record_miss();
            }
        }
        // Single-stream VRAM KV safety: a request that cannot resume from an
        // anchor runs a cold full prefill whose reset_sequence() zeroes the KV
        // arena, invalidating every previously captured anchor's prefix KV
        // pages. Drop stale anchors before the cold prefill; this request's
        // periodic checkpoints capture fresh anchors while its KV is built.
        if (prep_ok && ps && anchors.capacity() > 0 && !restore_ok) anchors.clear();
        std::vector<size_t> capture_positions;
        if (prep_ok && ps && anchors.capacity() > 0) {
            // Only request snapshots on the backend's exact cold-prefill chunk
            // grid. Unaligned positions (typically the trailing prompt_len) are
            // refused by the engine for bit-exactness reasons; filtering them
            // here avoids pointless snapshot attempts and any anchor churn.
            // Multi-scale selection (B2): retain an early base/turn anchor,
            // evenly spaced milestones across the interior, and the newest
            // anchors near the prompt end, so a later reasoning-stripped turn
            // that diverges mid-conversation still finds a pre-divergence
            // anchor to restore. The cache-aware variant fills free slots
            // without evicting resident milestones and bounds the batch when
            // the pool is already full.
            const int raw_align = backend.prefix_anchor_alignment();
            const size_t align = raw_align > 0 ? size_t(raw_align) : 1;
            const std::vector<size_t> existing_anchors = anchors.anchor_prefix_lens();
            capture_positions = PrefixAnchorCache::select_capture_positions(
                key_seq.size(), resume_prefix_len, opts.anchor_stride, align, anchors.capacity(),
                existing_anchors);
        }

        const bool use_parser = p.is_chat;
        const IChatProtocol* proto = backend.chat_protocol();
        std::string full_reasoning;
        std::string full_content;
        std::vector<Tokenizer::ToolCallResult> all_tool_calls;
        int emitted_tokens = 0;
        int reasoning_tokens = 0;
        bool saw_first_token = false;
        double first_token_elapsed = 0.0;
        SteadyClock::time_point t_first_token{};
        bool stop_hit = false;
        bool client_closed = false;
        GenerationMetrics gm;
        std::string gerr;
        bool gen_ok = false;
        bool gen_cancelled = false;
        // Non-blocking client-liveness probe polled between prefill chunks and
        // decode rounds; latches client_closed on first disconnect.
        auto client_gone = [&]() -> bool {
            if (client_closed) return true;
            if (resp.client_closed()) {
                client_closed = true;
                return true;
            }
            return false;
        };

        auto make_chunk = [&]() {
            Json chunk = Json::object();
            chunk.set("id", Json::str(rid));
            chunk.set("object", Json::str(p.is_chat ? "chat.completion.chunk" : "text_completion"));
            chunk.set("created", Json::integer(created));
            chunk.set("model", Json::str(p.model));
            return chunk;
        };
        auto send_chat_delta = [&](Json delta) -> bool {
            if (!p.stream) return true;
            Json chunk = make_chunk();
            Json choices = Json::array();
            Json ch = Json::object();
            ch.set("index", Json::integer(0));
            ch.set("delta", std::move(delta));
            ch.set("finish_reason", Json::null());
            choices.push_back(std::move(ch));
            chunk.set("choices", std::move(choices));
            const bool ok = resp.write_sse_json(chunk);
            if (!ok) client_closed = true;
            return ok;
        };
        auto send_completion_chunk = [&](const std::string& text) -> bool {
            if (!p.stream) return true;
            Json chunk = make_chunk();
            Json choices = Json::array();
            Json ch = Json::object();
            ch.set("text", Json::str(text));
            ch.set("index", Json::integer(0));
            ch.set("logprobs", Json::null());
            ch.set("finish_reason", Json::null());
            choices.push_back(std::move(ch));
            chunk.set("choices", std::move(choices));
            const bool ok = resp.write_sse_json(chunk);
            if (!ok) client_closed = true;
            return ok;
        };
        // Fast streaming frame builders: avoid per-delta Json tree allocation
        // and serialization overhead on the engine callback thread.
        std::string fast_chat_head, fast_cmpl_head;
        auto ensure_fast_heads = [&]() {
            if (!fast_chat_head.empty()) return;
            std::string id_esc, model_esc;
            append_json_escaped(id_esc, rid);
            append_json_escaped(model_esc, p.model);
            const std::string cr = std::to_string(created);
            fast_chat_head = "{\"id\":\"" + id_esc +
                             "\",\"object\":\"chat.completion.chunk\",\"created\":" + cr +
                             ",\"model\":\"" + model_esc +
                             "\",\"choices\":[{\"index\":0,\"delta\":";
            fast_cmpl_head = "{\"id\":\"" + id_esc +
                             "\",\"object\":\"text_completion\",\"created\":" + cr +
                             ",\"model\":\"" + model_esc +
                             "\",\"choices\":[{\"text\":\"";
        };
        auto send_chat_text_delta = [&](const char* key, const std::string& val) -> bool {
            if (!p.stream) return true;
            ensure_fast_heads();
            if (!resp.begin_sse_frame()) {
                client_closed = true;
                return false;
            }
            std::string& payload = resp.sse_frame_body();
            payload += fast_chat_head;
            payload += "{\"";
            payload += key;
            payload += "\":\"";
            append_json_escaped(payload, val);
            payload += "\"},\"finish_reason\":null}]}";
            resp.end_sse_frame();
            return true;
        };
        auto send_completion_text_chunk = [&](const std::string& text) -> bool {
            if (!p.stream) return true;
            ensure_fast_heads();
            if (!resp.begin_sse_frame()) {
                client_closed = true;
                return false;
            }
            std::string& payload = resp.sse_frame_body();
            payload += fast_cmpl_head;
            append_json_escaped(payload, text);
            payload += "\",\"index\":0,\"logprobs\":null,\"finish_reason\":null}]}";
            resp.end_sse_frame();
            return true;
        };
        auto send_tool_call_delta = [&](const Tokenizer::ToolCallResult& tc, int index) {
            if (!p.stream || client_closed) return;
            Json delta = Json::object();
            Json tcs = Json::array();
            Json tcj = Json::object();
            tcj.set("index", Json::integer(index));
            tcj.set("id", Json::str(tc.id));
            tcj.set("type", Json::str("function"));
            Json fn = Json::object();
            fn.set("name", Json::str(tc.name));
            fn.set("arguments", Json::str(tc.arguments_json));
            tcj.set("function", std::move(fn));
            tcs.push_back(std::move(tcj));
            delta.set("tool_calls", std::move(tcs));
            send_chat_delta(std::move(delta));
        };

        // Streaming headers + initial role chunk.
        if (p.stream) {
            if (!resp.start_sse(200)) {
                record_request_error();
                return;
            }
            if (p.is_chat) {
                Json delta = Json::object();
                delta.set("role", Json::str("assistant"));
                delta.set("content", Json::str(""));
                if (!send_chat_delta(std::move(delta))) {
                    // Client already gone; bail without running the engine.
                    return;
                }
                if (!resp.flush_sse()) {
                    client_closed = true;
                    return;
                }
            }
        }

        struct AttemptState {
            std::string reasoning;
            std::string content;
            std::vector<Tokenizer::ToolCallResult> tool_calls;
            std::vector<Tokenizer::StreamDelta> buffered;
            int emitted_tokens = 0;
            int reasoning_tokens = 0;
            int tool_counter = 0;
            bool saw_first_token = false;
            bool stop_hit = false;
            bool malformed = false;
            bool incomplete_tool_call = false;
            bool prefill_live_set = false;
            double first_token_elapsed = 0.0;
            SteadyClock::time_point t_first_token{};
            GenerationMetrics gm;
            std::string gerr;
            bool ok = false;
        };

        auto run_attempt = [&](int attempt, bool live, bool strict, AttemptState& A) {
            std::unique_ptr<IChatStreamParser> cparser;
            std::unique_ptr<AssistantResponseParser> qparser;
            if (use_parser) {
                if (proto) {
                    cparser = proto->make_stream_parser_for(p.thinking_on, p.tool_policy);
                } else {
                    qparser = std::make_unique<AssistantResponseParser>(
                        p.thinking_on, tok.id_endoftext(), tok.id_im_end(),
                        tok.id_think_open(), tok.id_think_close(), tok.id_tool_call(),
                        tok.id_tool_call_end());
                    // Never leak raw tool-call markup into HTTP responses: strict
                    // suppression is always on for chat (the strict flag only
                    // controls whether malformed markup triggers a resample).
                    qparser->set_strict_tool_calls(true);
                    (void)strict;
                    const bool tools_enabled =
                        !p.tool_choice_none && p.validate_tools && !p.tool_names.empty();
                    // No tools / tool_choice="none": marker text is ordinary prose.
                    if (!tools_enabled) qparser->set_tool_calls_disabled(true);
                    if (p.validate_tools) qparser->set_allowed_tool_names(p.tool_names);
                }
            }
            auto parser_in_reasoning = [&]() -> bool {
                if (cparser) return cparser->in_reasoning();
                return qparser ? qparser->in_reasoning() : false;
            };
            auto parser_malformed = [&]() -> bool {
                if (cparser) return cparser->malformed_tool_call();
                return qparser ? qparser->malformed_tool_call() : false;
            };
            auto parser_incomplete = [&]() -> bool {
                if (cparser) return cparser->incomplete_tool_call();
                return qparser ? qparser->incomplete_tool_call() : false;
            };
            auto parser_feed = [&](const std::string& text,
                                   std::vector<Tokenizer::StreamDelta>& out) {
                if (cparser) cparser->feed_text(text, out);
                else if (qparser) qparser->feed_text(text, out);
            };
            auto parser_finish = [&](std::vector<Tokenizer::StreamDelta>& out) {
                if (cparser) cparser->finish(out);
                else if (qparser) qparser->finish(out);
            };
            StopStringFilter stop_filter(p.stop_strings);
            Tokenizer::IncrementalDecoder raw_dec;
            std::vector<Tokenizer::StreamDelta> token_deltas;
            std::string raw_tok;
            const int attempt_prompt_n =
                (is_mm && prep_ok) ? int(mm_prep.expanded_tokens.size())
                                   : int(p.prompt_ids.size());

            auto emit_deltas_att = [&](const std::vector<Tokenizer::StreamDelta>& deltas) {
                for (const auto& d : deltas) {
                    if (!d.reasoning.empty()) {
                        A.reasoning += d.reasoning;
                        if (!client_closed) {
                            if (live) {
                                send_chat_text_delta("reasoning_content", d.reasoning);
                            } else if (p.stream) {
                                Tokenizer::StreamDelta bd;
                                bd.reasoning = d.reasoning;
                                A.buffered.push_back(std::move(bd));
                            }
                        }
                    }
                    if (!d.content.empty()) {
                        A.content += d.content;
                        if (!client_closed) {
                            if (live) {
                                send_chat_text_delta("content", d.content);
                            } else if (p.stream) {
                                Tokenizer::StreamDelta bd;
                                bd.content = d.content;
                                A.buffered.push_back(std::move(bd));
                            }
                        }
                    }
                    for (auto tc : d.tool_calls) {
                        const bool keep_id =
                            proto && proto->preserve_tool_call_ids() && !tc.id.empty();
                        if (!keep_id) {
                            tc.id = "call_" +
                                    rid.substr(rid.size() > 8 ? rid.size() - 8 : 0) + "_" +
                                    std::to_string(A.tool_counter);
                        }
                        ++A.tool_counter;
                        A.tool_calls.push_back(tc);
                        if (!client_closed) {
                            if (live) {
                                send_tool_call_delta(tc, int(A.tool_calls.size()) - 1);
                            } else if (p.stream) {
                                Tokenizer::StreamDelta bd;
                                bd.tool_calls.push_back(std::move(tc));
                                A.buffered.push_back(std::move(bd));
                            }
                        }
                    }
                }
            };
            auto emit_text = [&](const std::string& text) {
                if (text.empty()) return;
                if (use_parser) {
                    token_deltas.clear();
                    parser_feed(text, token_deltas);
                    emit_deltas_att(token_deltas);
                } else {
                    A.content += text;
                    if (!client_closed) {
                        if (live) send_completion_text_chunk(text);
                        else if (p.stream) {
                            Tokenizer::StreamDelta bd;
                            bd.content = text;
                            A.buffered.push_back(std::move(bd));
                        }
                    }
                }
            };
            auto feed_filtered = [&](const std::string& text) {
                if (text.empty() || client_closed) return;
                if (!stop_filter.active()) {
                    emit_text(text);
                    return;
                }
                const std::string em = stop_filter.feed(text);
                if (!em.empty()) emit_text(em);
            };
            const ChatDialect& req_dialect = backend.chat_dialect();
            auto handle_generated_token = [&](uint32_t id) -> bool {
                if (client_closed) return false;
                const int iid = int(id);
                const bool legacy_stop_tok =
                    proto == nullptr &&
                    (iid == tok.id_endoftext() || iid == tok.id_im_end());
                if (!p.ignore_eos &&
                    (req_dialect.is_eos_token_id(iid) || legacy_stop_tok)) {
                    A.stop_hit = true;
                    return false;
                }
                ++A.emitted_tokens;
                // Protocol-parser backends (Mistral 5, Muse Glimmer) keep the
                // legacy per-token growth accounting: a token counts as
                // reasoning only when it grows reasoning text without also
                // emitting content/tool calls. Qwen4 keeps its parser-state
                // pre-feed rule below.
                const bool growth_reasoning_count = use_parser && cparser != nullptr;
                const size_t r_before = A.reasoning.size();
                const size_t c_before = A.content.size();
                const size_t t_before = A.tool_calls.size();
                if (use_parser && !growth_reasoning_count && parser_in_reasoning() &&
                    (!qparser || iid != tok.id_think_close())) {
                    ++A.reasoning_tokens;
                }
                if (use_parser && qparser) {
                    const bool is_marker = iid == tok.id_think_open() ||
                                           iid == tok.id_think_close() ||
                                           iid == tok.id_tool_call() ||
                                           iid == tok.id_tool_call_end();
                    if (is_marker) {
                        const std::string rem = raw_dec.flush();
                        if (!rem.empty()) feed_filtered(rem);
                        std::string_view m;
                        if (req_dialect.family_id == "qwen4") {
                            if (iid == tok.id_think_open()) m = req_dialect.reasoning_open_marker;
                            else if (iid == tok.id_think_close()) m = req_dialect.reasoning_close_marker;
                            else if (iid == tok.id_tool_call()) m = req_dialect.tool_call_open_marker;
                            else m = req_dialect.tool_call_close_marker;
                        }
                        if (m.empty()) {
                            if (iid == tok.id_tool_call_end()) m = "</tool_call>";
                            else if (iid == tok.id_think_open()) m = "<" "think" ">";
                            else if (iid == tok.id_think_close()) m = "</" "think>";
                            else if (iid == tok.id_tool_call()) m = "<tool_call>";
                        }
                        feed_filtered(std::string(m));
                    } else {
                        raw_tok.clear();
                        tok.append_token_bytes(id, raw_tok);
                        const std::string chunk = raw_dec.push_bytes(raw_tok, false);
                        if (!chunk.empty()) feed_filtered(chunk);
                    }
                } else {
                    raw_tok.clear();
                    if (proto) {
                        raw_tok = use_parser ? proto->token_bytes(id)
                                             : proto->completion_token_bytes(id);
                    } else {
                        tok.append_token_bytes(id, raw_tok);
                    }
                    const std::string chunk = raw_dec.push_bytes(raw_tok, false);
                    if (!chunk.empty()) feed_filtered(chunk);
                }
                if (growth_reasoning_count &&
                    A.reasoning.size() > r_before &&
                    A.content.size() == c_before &&
                    A.tool_calls.size() == t_before) {
                    ++A.reasoning_tokens;
                }
                if (use_parser && parser_malformed()) {
                    A.malformed = true;
                    return false;
                }
                if (stop_filter.stopped()) {
                    A.stop_hit = true;
                    return false;
                }
                if (!A.saw_first_token) {
                    A.saw_first_token = true;
                    A.t_first_token = SteadyClock::now();
                    A.first_token_elapsed = secs_since(t_request);
                }
                (void)t_gen;
                return true;
            };

            size_t att_resume = resume_prefix_len;
            if (attempt > 0 && ps && restore_ok) {
                std::string rr;
                if (!anchors.restore(*ps, matched_anchor_id, rr)) {
                    att_resume = 0;
                    if (ps && anchors.capacity() > 0) anchors.clear();
                }
            }
            GenRequest greq;
            greq.prompt_tokens = p.prompt_ids;
            greq.max_tokens = p.max_tokens;
            greq.temperature = p.temperature;
            greq.top_p = p.top_p;
            greq.top_k = p.top_k;
            greq.presence_penalty = p.presence_penalty;
            greq.frequency_penalty = p.frequency_penalty;
            greq.repetition_penalty = p.repetition_penalty;
            greq.seed = p.seed >= 0 ? p.seed + attempt : p.seed;
            greq.ignore_eos = p.ignore_eos;
            greq.stop_strings = p.stop_strings;
            if (!req_dialect.eos_token_ids.empty()) {
                for (int32_t eid : req_dialect.eos_token_ids)
                    greq.stop_token_ids.push_back(uint32_t(eid));
            } else {
                greq.stop_token_ids = {uint32_t(tok.id_endoftext()),
                                       uint32_t(tok.id_im_end())};
            }
            for (uint32_t sid : p.stop_token_ids) greq.stop_token_ids.push_back(sid);
            greq.resume_prefix_len = att_resume;
            greq.prefix_cache = ps ? &anchors : nullptr;
            greq.capture_positions = capture_positions;
            greq.request_seq = request_seq.fetch_add(1);
            greq.image_refs = p.image_refs;
            greq.multimodal = (is_mm && prep_ok) ? &mm_prep : nullptr;
            greq.raw_request_body = p.raw_body;

            GenCallbacks gcb;
            gcb.on_token = [&](uint32_t id, int) -> bool {
                return handle_generated_token(id);
            };
            gcb.is_cancelled = [&]() -> bool {
                return client_gone();
            };
            gcb.on_progress = [&](const GenLiveProgress& lp) {
                if (!live) return;
                std::lock_guard<std::mutex> lk(state_mu);
                if (lp.prompt_total > 0) {
                    live_prompt_tokens = lp.prompt_total;
                    live_prefill_done = lp.prompt_done;
                    if (lp.prefill_elapsed_s > 1e-9 && lp.prompt_done > 0) {
                        live_prefill_tok_s =
                            double(std::max(0, lp.prompt_done - lp.cached_tokens)) /
                            lp.prefill_elapsed_s;
                        live_effective_prefill_tok_s =
                            double(lp.prompt_done) / lp.prefill_elapsed_s;
                        live_prefix_hit_pct =
                            100.0 * double(lp.cached_tokens) / double(lp.prompt_total);
                    }
                }
                if (lp.prefill_complete) {
                    live_state = 2;
                    live_phase = 2;
                }
                if (lp.emitted > live_gen_tokens) live_gen_tokens = lp.emitted;
                if (lp.spec_proposed > 0) {
                    live_spec_accept_rate =
                        double(lp.spec_accepted) / double(lp.spec_proposed);
                }
            };
            gcb.on_round_flush = [&]() {
                if (!live) return;
                if (!client_closed && !resp.flush_sse()) client_closed = true;
                if (A.saw_first_token && A.emitted_tokens > 0) {
                    const double dec_elapsed = std::max(
                        1e-6, std::chrono::duration<double>(SteadyClock::now() - A.t_first_token)
                                  .count());
                    std::lock_guard<std::mutex> lk(state_mu);
                    live_state = 2;
                    live_prompt_tokens = attempt_prompt_n;
                    live_gen_tokens = A.emitted_tokens;
                    if (!A.prefill_live_set) {
                        const double tt = std::max(1e-6, A.first_token_elapsed);
                        live_prefill_tok_s = double(attempt_prompt_n) / tt;
                        A.prefill_live_set = true;
                    }
                    live_decode_tok_s =
                        A.emitted_tokens > 1
                            ? double(A.emitted_tokens - 1) / dec_elapsed
                            : 1.0 / dec_elapsed;
                }
            };
            std::string last_capture_err;
            gcb.on_anchor_checkpoint = [&](size_t pos) -> bool {
                if (!ps || !greq.prefix_cache || pos == 0 || pos > key_seq.size()) return true;
                PrefixStateMeta meta;
                meta.flags = (is_mm && prep_ok) ? 8u : 0u;  // bit3: multimodal M-RoPE metadata
                meta.created_unix_ms = unix_now_ms();
                std::string cerr;
                (void)anchors.capture(*ps, key_seq.data(), pos, meta, nullptr, cerr);
                if (!cerr.empty()) {
                    last_capture_err = cerr;
                    std::fprintf(stderr, "[anchor] capture pos=%zu failed: %s\n", pos,
                                 cerr.c_str());
                }
                return true;
            };

            A.ok = backend.generate(greq, gcb, A.gm, A.gerr);
            if (A.ok && A.gm.cancelled) {
                A.ok = false;
                A.gerr = "cancelled";
            }
            if (!A.ok) return;
            // Flush the decoder / stop filter / parser pipelines.
            const std::string tail_dec = raw_dec.flush();
            if (!tail_dec.empty() && !client_closed) feed_filtered(tail_dec);
            if (!stop_filter.stopped() && !client_closed) {
                const std::string tail_sf = stop_filter.finish();
                if (!tail_sf.empty()) emit_text(tail_sf);
            } else {
                (void)stop_filter.finish();
            }
            if (use_parser && !client_closed) {
                std::vector<Tokenizer::StreamDelta> fin;
                parser_finish(fin);
                emit_deltas_att(fin);
                if (parser_malformed()) A.malformed = true;
                A.incomplete_tool_call = parser_incomplete();
            }
        };

        const int max_attempts =
            (p.is_chat && (p.validate_tools || p.tool_choice_required)) ? 3 : 1;
        AttemptState accepted;
        int stream_total_emitted = 0;
        int stream_total_reasoning = 0;
        if (!prep_ok) {
            gerr = prep_err;
            gen_ok = false;
        }
        for (int attempt = 0; prep_ok && attempt < max_attempts; ++attempt) {
            const bool final_attempt = (attempt == max_attempts - 1);
            const bool strict = p.is_chat && p.validate_tools && !final_attempt;
            const bool live = (attempt == 0);
            AttemptState A;
            run_attempt(attempt, live, strict, A);
            if (!A.ok) {
                gerr = A.gerr;
                gen_cancelled = A.gm.cancelled || A.gerr == "cancelled";
                accepted = std::move(A);
                gen_ok = false;
                break;
            }
            const bool need_required_retry =
                p.tool_choice_required && A.tool_calls.empty();
            const bool need_malformed_retry =
                A.malformed && A.tool_calls.empty() && !A.incomplete_tool_call;
            if (!final_attempt && !client_closed &&
                (need_required_retry || need_malformed_retry)) {
                // Strict mode suppressed the malformed/incomplete markup (or
                // tool_choice=required produced no call). Keep any live
                // deltas already streamed, then resample cleanly.
                if (live && A.saw_first_token && !saw_first_token) {
                    saw_first_token = true;
                    first_token_elapsed = A.first_token_elapsed;
                    t_first_token = A.t_first_token;
                }
                stream_total_emitted += A.emitted_tokens;
                stream_total_reasoning += A.reasoning_tokens;
                continue;
            }
            if (p.tool_choice_required && A.tool_calls.empty()) {
                gerr = "tool_choice=\"required\" but model produced no valid tool call";
                gen_ok = false;
                break;
            }
            accepted = std::move(A);
            gen_ok = true;
            if (!p.stream) {
                full_reasoning = accepted.reasoning;
                full_content = accepted.content;
                all_tool_calls = accepted.tool_calls;
                emitted_tokens = accepted.emitted_tokens;
                reasoning_tokens = accepted.reasoning_tokens;
                stop_hit = accepted.stop_hit;
                if (accepted.saw_first_token) {
                    saw_first_token = true;
                    first_token_elapsed = accepted.first_token_elapsed;
                    t_first_token = accepted.t_first_token;
                }
            } else {
                if (attempt == 0) {
                    full_reasoning = accepted.reasoning;
                    full_content = accepted.content;
                    all_tool_calls = accepted.tool_calls;
                    stream_total_emitted += accepted.emitted_tokens;
                    stream_total_reasoning += accepted.reasoning_tokens;
                    if (accepted.saw_first_token && !saw_first_token) {
                        saw_first_token = true;
                        first_token_elapsed = accepted.first_token_elapsed;
                        t_first_token = accepted.t_first_token;
                    }
                } else {
                    // Buffered retry: forward only valid tool calls when the
                    // retry produced them; otherwise forward its content.
                    const bool flush_tools = !accepted.tool_calls.empty();
                    if (!client_closed) {
                        int tidx = 0;
                        for (const auto& d : accepted.buffered) {
                            if (!flush_tools && !d.content.empty()) {
                                Json delta = Json::object();
                                delta.set("content", Json::str(d.content));
                                send_chat_delta(std::move(delta));
                            }
                            for (const auto& tc : d.tool_calls)
                                send_tool_call_delta(tc, tidx++);
                        }
                    }
                    all_tool_calls = accepted.tool_calls;
                    if (!flush_tools) full_content += accepted.content;
                    stream_total_emitted += accepted.emitted_tokens;
                    stream_total_reasoning += accepted.reasoning_tokens;
                }
                emitted_tokens = stream_total_emitted;
                reasoning_tokens = stream_total_reasoning;
                stop_hit = accepted.stop_hit;
                if (accepted.saw_first_token && !saw_first_token) {
                    saw_first_token = true;
                    first_token_elapsed = accepted.first_token_elapsed;
                    t_first_token = accepted.t_first_token;
                }
            }
            gm = accepted.gm;
            gerr = accepted.gerr;
            break;
        }
        const bool ok = gen_ok;
        const auto t_end = SteadyClock::now();
        const bool cancelled = gen_cancelled || client_closed;
        if (!ok && !cancelled && ps && anchors.capacity() > 0) anchors.clear();
        if (proto && ok) {
            reasoning_tokens = proto->count_reasoning_tokens(full_reasoning, reasoning_tokens);
        }

        if (cancelled) {
            // Client disconnected/aborted: unwind cleanly. Keep valid prefix
            // anchors and do NOT overwrite last_request / tps_history with a
            // bogus aborted prefill/decode sample.
            {
                std::lock_guard<std::mutex> lk(state_mu);
                ++cancellations_total;
            }
            const double elapsed_s = std::chrono::duration<double>(t_end - t_request).count();
            const int fallback_prompt_n =
                (is_mm && prep_ok) ? int(mm_prep.expanded_tokens.size())
                                   : int(p.prompt_ids.size());
            const int cached_n = restore_ok ? int(resume_prefix_len) : 0;
            const std::string ts = utc_iso_ms_now();
            std::fprintf(stdout,
                         "[req %s] id=%s prompt=%d cached=%d suffix=%d finish=cancelled "
                         "elapsed_ms=%.1f\n",
                         ts.c_str(), rid.c_str(), fallback_prompt_n, cached_n,
                         std::max(0, fallback_prompt_n - cached_n), elapsed_s * 1000.0);
            std::fflush(stdout);
            if (p.stream) {
                if (!client_closed) {
                    Json chunk = make_chunk();
                    Json choices = Json::array();
                    Json ch = Json::object();
                    ch.set("index", Json::integer(0));
                    ch.set("delta", Json::object());
                    ch.set("finish_reason", Json::str("cancelled"));
                    choices.push_back(std::move(ch));
                    chunk.set("choices", std::move(choices));
                    resp.write_sse_json(chunk);
                    resp.write_sse_done();
                }
                (void)resp.end_stream();
            }
            return;
        }

        if (!ok) {
            record_request_error();
            const std::string emsg = gerr.empty() ? "generation failed" : gerr;
            const bool client_err = backend.is_client_error(gerr);
            const std::string etype =
                client_err ? backend.client_error_type(gerr) : "server_error";
            std::fprintf(stdout, "[req %s] id=%s prompt=%d error finish=error detail=%s\n",
                         utc_iso_ms_now().c_str(), rid.c_str(),
                         (is_mm && prep_ok) ? int(mm_prep.expanded_tokens.size())
                                            : int(p.prompt_ids.size()),
                         emsg.c_str());
            std::fflush(stdout);
            if (p.stream) {
                if (!client_closed) {
                    Json er = Json::object();
                    Json e = Json::object();
                    e.set("message", Json::str(emsg));
                    e.set("type", Json::str(etype));
                    er.set("error", std::move(e));
                    resp.write_sse_raw(dump_json(er));
                    resp.write_sse_done();
                }
                (void)resp.end_stream();
            } else {
                resp.send_error(client_err ? 400 : 500, emsg, etype);
            }
            return;
        }

        // ---- Timings / usage / finish reason ----
        const double total_s = std::chrono::duration<double>(t_end - t_request).count();
        const double wall_ttft = saw_first_token ? first_token_elapsed : total_s;
        const double wall_decode = std::max(0.0, total_s - wall_ttft);
        const int fallback_prompt_n =
            (is_mm && prep_ok) ? int(mm_prep.expanded_tokens.size()) : int(p.prompt_ids.size());
        const int prompt_n = gm.prompt_tokens > 0 ? gm.prompt_tokens : fallback_prompt_n;
        const double prefill_s = gm.prefill_s > 0 ? gm.prefill_s : wall_ttft;
        const double prefill_tps =
            gm.prefill_tok_s > 0
                ? gm.prefill_tok_s
                : (prefill_s > 0 ? double(prompt_n) / prefill_s : 0.0);
        const double vision_s =
            is_mm ? (gm.vision_s > 0 ? gm.vision_s : mm_prep.vision_s) : 0.0;
        const bool vision_hit =
            is_mm ? (gm.vision_cache_hit || mm_prep.vision_cache_hit) : false;
        const int vision_tokens =
            is_mm ? (gm.vision_tokens > 0 ? gm.vision_tokens : mm_prep.image_tokens) : 0;
        // Accurate wall-true TTFT: measured from t_request (before vision
        // encode/prefix lookup/queue wait) to the first emitted token. Fall back
        // to engine prefill + vision when no token was emitted live.
        const double ttft_s =
            saw_first_token ? wall_ttft
                            : (gm.ttft_s > 0 ? gm.ttft_s + vision_s : total_s);
        const double decode_s = gm.decode_s > 0 ? gm.decode_s : wall_decode;
        double decode_tps = gm.decode_tok_s;
        if (!(decode_tps > 0)) {
            decode_tps = (decode_s > 0 && emitted_tokens > 1) ? double(emitted_tokens - 1) / decode_s
                                                              : 0.0;
        }
        const bool spec_active = gm.spec_active;
        const double spec_rate = spec_active ? clamp_double(gm.spec_accept_rate, 0.0, 1.0) : 0.0;
        const int gm_cached = gm.cached_tokens >= 0
                                  ? gm.cached_tokens
                                  : (gm.prefix_hit_tokens > 0
                                         ? gm.prefix_hit_tokens
                                         : (restore_ok ? int(resume_prefix_len) : 0));
        const int prefix_hit_tokens =
            std::max(0, std::min(prompt_n, restore_ok ? int(resume_prefix_len) : gm_cached));
        const bool prefix_hit = restore_ok || gm.prefix_hit || prefix_hit_tokens > 0;
        const double prefix_hit_pct =
            gm.prefix_hit_pct >= 0.0
                ? gm.prefix_hit_pct
                : (prompt_n > 0 ? 100.0 * double(prefix_hit_tokens) / double(prompt_n) : 0.0);
        const std::string prefill_mode = gm.prefill_mode.empty() ? "cold" : gm.prefill_mode;
        const double effective_prefill_tps =
            gm.effective_prefill_tok_s > 0.0
                ? gm.effective_prefill_tok_s
                : (prefill_s > 0 ? double(prompt_n) / prefill_s : 0.0);
        const int suffix_tokens = std::max(0, prompt_n - prefix_hit_tokens);

        std::string finish_reason;
        if (!all_tool_calls.empty()) {
            finish_reason = "tool_calls";
        } else if (stop_hit || gm.stopped_on_eos) {
            finish_reason = "stop";
        } else if (emitted_tokens >= p.max_tokens || gm.hit_max_tokens) {
            finish_reason = "length";
        } else if (saw_first_token) {
            finish_reason = "stop";
        } else {
            finish_reason = p.max_tokens > 0 ? "length" : "stop";
        }

        Json usage = Json::object();
        usage.set("prompt_tokens", Json::integer(prompt_n));
        usage.set("completion_tokens", Json::integer(emitted_tokens));
        usage.set("total_tokens", Json::integer(prompt_n + emitted_tokens));
        Json ptd = Json::object();
        ptd.set("cached_tokens", Json::integer(prefix_hit_tokens));
        usage.set("prompt_tokens_details", std::move(ptd));
        Json ctd = Json::object();
        ctd.set("reasoning_tokens", Json::integer(reasoning_tokens));
        usage.set("completion_tokens_details", std::move(ctd));

        Json timings = Json::object();
        timings.set("prompt_n", Json::integer(prompt_n));
        timings.set("prompt_ms", Json::number(prefill_s * 1000.0));
        timings.set("prompt_per_second", Json::number(prefill_tps));
        timings.set("effective_prefill_tok_s", Json::number(effective_prefill_tps));
        timings.set("prefill_ms", Json::number(prefill_s * 1000.0));
        timings.set("predicted_n", Json::integer(gm.gen_tokens > 0 ? gm.gen_tokens : emitted_tokens));
        timings.set("predicted_ms", Json::number(decode_s * 1000.0));
        timings.set("predicted_per_second", Json::number(decode_tps));
        timings.set("decode_ms", Json::number(decode_s * 1000.0));
        timings.set("decode_tok_s", Json::number(decode_tps));
        timings.set("ttft_ms", Json::number(ttft_s * 1000.0));
        timings.set("prefill_mode", Json::str(prefill_mode));
        timings.set("cached_tokens", Json::integer(prefix_hit_tokens));
        timings.set("prefix_hit_pct", Json::number(prefix_hit_pct));
        timings.set("spec_active", Json::boolean(spec_active));
        timings.set("spec_accept_rate", Json::number(spec_rate));
        timings.set("prefix_hit", Json::boolean(prefix_hit));
        timings.set("prefix_hit_tokens", Json::integer(prefix_hit_tokens));
        timings.set("cache_n", Json::integer(prefix_hit_tokens));
        timings.set("vision_ms", Json::number(vision_s * 1000.0));
        timings.set("vision_cache_hit", Json::boolean(vision_hit));
        timings.set("vision_tokens", Json::integer(vision_tokens));
        {
            const Json textra = backend.request_timings_extra(gm);
            if (textra.is_object()) merge_json_extra(timings, textra);
        }

        // ---- Update stats state ----
        const std::string status_str = (gen_cancelled || client_closed) ? "cancelled" : "ok";
        const double duration_s = secs_since(t_request);
        const bool is_mg_dense = backend.chat_dialect().family_id == "muse_glimmer";
        const std::string req_domain =
            !gm.domain.empty() ? gm.domain : (is_mg_dense ? "general" : "none");
        const int req_domain_id =
            gm.domain_id >= 0 ? gm.domain_id : (is_mg_dense ? 0 : -1);
        {
            std::lock_guard<std::mutex> lk(state_mu);
            live_prefill_tok_s = prefill_tps;
            live_effective_prefill_tok_s = effective_prefill_tps;
            live_decode_tok_s = decode_tps;
            live_spec_accept_rate = spec_rate;
            live_prompt_tokens = prompt_n;
            live_gen_tokens = emitted_tokens;
            live_prefill_done = prompt_n;
            live_prefix_hit_pct = prefix_hit_pct;
            live_state = 0;
            live_phase = 0;
            if (decode_tps > 0 && std::isfinite(decode_tps)) {
                tps_history.push_back(decode_tps);
                if (tps_history.size() > 32) tps_history.erase(tps_history.begin());
            }
            last.valid = true;
            last.id = rid;
            last.status = status_str;
            last.prompt_tokens = prompt_n;
            last.generated_tokens = emitted_tokens;
            last.reasoning_tokens = reasoning_tokens;
            last.cached_tokens = prefix_hit_tokens;
            last.prefix_hit_pct = prefix_hit_pct;
            last.prefill_mode = prefill_mode;
            last.temperature = p.temperature;
            last.top_p = p.top_p;
            last.top_k = p.top_k;
            last.prefill_s = prefill_s;
            last.prefill_tok_s = prefill_tps;
            last.effective_prefill_tok_s = effective_prefill_tps;
            last.decode_s = decode_s;
            last.decode_tok_s = decode_tps;
            last.ttft_s = ttft_s;
            last.queue_s = 0.0;
            last.duration_s = duration_s;
            last.spec_active = spec_active;
            last.spec_accept_rate = spec_rate;
            last.spec_rounds = gm.spec_rounds;
            last.spec_dflash_rounds = gm.spec_dflash_rounds;
            last.spec_suffix_rounds = gm.spec_suffix_rounds;
            last.spec_hybrid_rounds = gm.spec_hybrid_rounds;
            last.spec_proposed = gm.spec_proposed;
            last.spec_accepted = gm.spec_accepted;
            last.spec_verify_tokens = gm.spec_verify_tokens;
            last.spec_mean_accepted_len = gm.spec_mean_accepted_len;
            last.spec_draft_ms =
                gm.spec_rounds > 0 ? gm.spec_draft_ms / double(gm.spec_rounds) : 0.0;
            last.spec_verify_ms =
                gm.spec_rounds > 0 ? gm.spec_verify_ms / double(gm.spec_rounds) : 0.0;
            last.spec_commit_ms =
                gm.spec_rounds > 0 ? gm.spec_commit_ms / double(gm.spec_rounds) : 0.0;
            last.prefix_hit = prefix_hit;
            last.prefix_hit_tokens = prefix_hit_tokens;
            last.vision_s = vision_s;
            last.vision_cache_hit = vision_hit;
            last.vision_tokens = vision_tokens;
            last.finish_reason = finish_reason;
            last.domain = req_domain;
            last.domain_id = req_domain_id;
            last.hit_rate = gm.cache_hit_rate;
            last.promote_swaps = gm.promote_swaps;
            RecentRequestInfo rec;
            rec.time = utc_iso_ms_now();
            rec.status = status_str;
            rec.prompt = prompt_n;
            rec.cached = prefix_hit_tokens;
            rec.output = emitted_tokens;
            rec.decode_tps = decode_tps;
            rec.ttft_s = ttft_s;
            rec.duration_s = duration_s;
            rec.prefix_hit_pct = prefix_hit_pct;
            rec.prefill_mode = prefill_mode;
            rec.spec_active = spec_active;
            rec.spec_accept_rate = spec_rate;
            rec.domain = req_domain;
            rec.domain_id = req_domain_id;
            rec.hit_rate = gm.cache_hit_rate;
            rec.promote_swaps = gm.promote_swaps;
            recent_requests.push_back(rec);
            if (recent_requests.size() > 8) recent_requests.erase(recent_requests.begin());
            ++requests_total;
            prompt_tokens_total += uint64_t(prompt_n);
            completion_tokens_total += uint64_t(emitted_tokens);
            reasoning_tokens_total += uint64_t(reasoning_tokens);
            if (stop_hit || gm.stopped_on_eos) ++stop_hits_total;
            spec_rounds_total += gm.spec_rounds;
            spec_proposed_total += gm.spec_proposed;
            spec_accepted_total += gm.spec_accepted;
        }
        // Per-request access log (one crisp line to stdout -> live log file).
        {
            const std::string ts = utc_iso_ms_now();
            std::fprintf(stdout,
                         "[req %s] id=%s prompt=%d cached=%d suffix=%d vision_ms=%.1f "
                         "vision_hit=%d prefill_ms=%.1f decode_ms=%.1f decode_tps=%.1f "
                         "ttft_ms=%.1f spec_active=%d spec_accept=%.3f finish=%s\n",
                         ts.c_str(), rid.c_str(), prompt_n, prefix_hit_tokens, suffix_tokens,
                         vision_s * 1000.0, vision_hit ? 1 : 0, prefill_s * 1000.0,
                         decode_s * 1000.0, decode_tps, ttft_s * 1000.0,
                         spec_active ? 1 : 0, spec_rate, finish_reason.c_str());
            std::fflush(stdout);
        }

        // ---- Final wire response ----
        if (p.stream) {
            if (!client_closed) {
                Json chunk = make_chunk();
                Json choices = Json::array();
                Json ch = Json::object();
                ch.set("index", Json::integer(0));
                ch.set("delta", Json::object());
                ch.set("finish_reason", Json::str(finish_reason));
                choices.push_back(std::move(ch));
                chunk.set("choices", std::move(choices));
                chunk.set("timings", timings);
                resp.write_sse_json(chunk);
                if (p.include_usage) {
                    Json uchunk = make_chunk();
                    uchunk.set("choices", Json::array());
                    uchunk.set("usage", usage);
                    uchunk.set("timings", timings);
                    resp.write_sse_json(uchunk);
                }
                resp.write_sse_done();
            }
            (void)resp.end_stream();
        } else {
            Json root = Json::object();
            root.set("id", Json::str(rid));
            root.set("object", Json::str(p.is_chat ? "chat.completion" : "text_completion"));
            root.set("created", Json::integer(created));
            root.set("model", Json::str(p.model));
            Json choices = Json::array();
            Json ch = Json::object();
            ch.set("index", Json::integer(0));
            if (p.is_chat) {
                Json msg = Json::object();
                msg.set("role", Json::str("assistant"));
                msg.set("content", Json::str(full_content));
                msg.set("reasoning_content", Json::str(full_reasoning));
                if (!all_tool_calls.empty()) {
                    Json tcs = Json::array();
                    for (const auto& tc : all_tool_calls) {
                        Json tcj = Json::object();
                        tcj.set("id", Json::str(tc.id));
                        tcj.set("type", Json::str("function"));
                        Json fn = Json::object();
                        fn.set("name", Json::str(tc.name));
                        fn.set("arguments", Json::str(tc.arguments_json));
                        tcj.set("function", std::move(fn));
                        tcs.push_back(std::move(tcj));
                    }
                    msg.set("tool_calls", std::move(tcs));
                }
                ch.set("message", std::move(msg));
            } else {
                ch.set("text", Json::str(full_content));
                ch.set("logprobs", Json::null());
            }
            ch.set("finish_reason", Json::str(finish_reason));
            choices.push_back(std::move(ch));
            root.set("choices", std::move(choices));
            root.set("usage", usage);
            root.set("timings", timings);
            resp.send_json(200, root);
        }
    }
};

// ---------------------------------------------------------------------------
// CitrusServer public facade
// ---------------------------------------------------------------------------
CitrusServer::CitrusServer(IGenerationBackend& backend, Tokenizer& tokenizer,
                           PrefixAnchorCache& anchors, CitrusServerOptions opts)
    : impl_(std::make_unique<Impl>(backend, tokenizer, anchors, std::move(opts))) {}

CitrusServer::~CitrusServer() = default;

void CitrusServer::register_routes(HttpServer& server) {
    server.set_handler([this](const HttpRequest& req, HttpResponder& resp) {
        this->handle_request(req, resp);
    });
}

void CitrusServer::handle_request(const HttpRequest& req, HttpResponder& resp) {
    Impl& im = *impl_;
    // CORS preflight: handled before route/method checks so browsers can probe
    // any endpoint without an authenticated request body.
    if (req.method == "OPTIONS") {
        resp.send_no_content();
        return;
    }
    const std::string& path = req.path;
    if (!im.opts.api_key.empty() && im.backend.requires_auth(path)) {
        if (!q4::http_security::bearer_authorized(req.header("Authorization"),
                                                  im.opts.api_key)) {
            if (im.backend.auth_error_counts()) im.record_request_error();
            resp.send_error(401, im.backend.auth_error_message(),
                            "authentication_error", {{"WWW-Authenticate", "Bearer"}});
            return;
        }
    }
    if (path == "/health") {
        if (req.method != "GET") {
            resp.send_error(405, "method not allowed");
            return;
        }
        im.handle_health(resp);
        return;
    }
    if (path == "/v1/models") {
        if (req.method != "GET") {
            resp.send_error(405, "method not allowed");
            return;
        }
        im.handle_models(req, resp);
        return;
    }
    if (path == "/stats" || path == "/v1/stats") {
        if (req.method != "GET") {
            resp.send_error(405, "method not allowed");
            return;
        }
        resp.send_json(200, im.build_stats_json());
        return;
    }
    if (path == "/metrics") {
        if (req.method != "GET") {
            resp.send_error(405, "method not allowed");
            return;
        }
        resp.send_text(200, im.build_metrics_text(), "text/plain; version=0.0.4; charset=utf-8");
        return;
    }
    if (path == "/v1/chat/completions") {
        if (req.method != "POST") {
            resp.send_error(405, "method not allowed");
            return;
        }
        im.handle_chat(req, resp);
        return;
    }
    if (path == "/v1/completions") {
        if (req.method != "POST") {
            resp.send_error(405, "method not allowed");
            return;
        }
        im.handle_completions(req, resp);
        return;
    }
    resp.send_error(404, "not found: " + path);
}

Json CitrusServer::stats_json() const { return impl_->build_stats_json(); }

std::string CitrusServer::metrics_text() const { return impl_->build_metrics_text(); }

void CitrusServer::shutdown() {
    // Currently no background tasks besides the stats collector owned by Impl;
    // present so main can call a uniform shutdown hook.
}

}  // namespace q4::server
