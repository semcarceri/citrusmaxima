#pragma once
// Shared HTTP security helpers (NVCC-free, host-only C++20).
//
// Reused by the Qwen4, Mistral 5, and Muse Glimmer HTTP servers so all three
// enforce identical, unit-tested Host-header DNS-rebinding validation, opt-in
// CORS headers, and constant-time Bearer API-key checks.

#include <arpa/inet.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace q4::http_security {

inline std::string ascii_lower(std::string_view s) {
    std::string out(s);
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    }
    return out;
}

inline std::string trim_copy(std::string_view s) {
    size_t b = 0;
    while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
    size_t e = s.size();
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
    return std::string(s.substr(b, e - b));
}

inline bool header_value_safe(std::string_view v) {
    if (v.empty() || v.size() > 1024) return false;
    for (unsigned char c : v) {
        if (c == '\r' || c == '\n' || c == '\0') return false;
    }
    return true;
}

inline bool parse_port_string(std::string_view p) {
    if (p.empty() || p.size() > 5) return false;
    unsigned v = 0;
    for (char c : p) {
        if (c < '0' || c > '9') return false;
        v = v * 10u + unsigned(c - '0');
    }
    return v <= 65535u;
}

// Returns canonical textual IP (inet_ntop) when `s` is a valid IPv4/IPv6 literal.
inline bool canonicalize_ip(std::string_view s, std::string& out) {
    out.clear();
    if (s.empty() || s.size() > 64) return false;
    std::string t(s);
    char buf[INET6_ADDRSTRLEN];
    in_addr a4{};
    if (::inet_pton(AF_INET, t.c_str(), &a4) == 1) {
        if (::inet_ntop(AF_INET, &a4, buf, sizeof(buf))) {
            out = buf;
            return true;
        }
        return false;
    }
    in6_addr a6{};
    if (::inet_pton(AF_INET6, t.c_str(), &a6) == 1) {
        if (::inet_ntop(AF_INET6, &a6, buf, sizeof(buf))) {
            out = ascii_lower(buf);
            return true;
        }
        return false;
    }
    return false;
}

inline bool is_ip_literal(std::string_view s) {
    std::string canon;
    return canonicalize_ip(s, canon);
}

inline bool is_loopback_literal(std::string_view s) {
    std::string canon;
    if (!canonicalize_ip(s, canon)) return false;
    in_addr a4{};
    if (::inet_pton(AF_INET, canon.c_str(), &a4) == 1) {
        return (ntohl(a4.s_addr) >> 24) == 127u;
    }
    in6_addr a6{};
    if (::inet_pton(AF_INET6, canon.c_str(), &a6) == 1) {
        if (IN6_IS_ADDR_LOOPBACK(&a6)) return true;
        // IPv4-mapped loopback (::ffff:127.x.x.x)
        if (IN6_IS_ADDR_V4MAPPED(&a6)) {
            uint32_t v4 = (uint32_t(a6.s6_addr[12]) << 24) |
                          (uint32_t(a6.s6_addr[13]) << 16) |
                          (uint32_t(a6.s6_addr[14]) << 8) |
                          uint32_t(a6.s6_addr[15]);
            return (v4 >> 24) == 127u;
        }
    }
    return false;
}

inline bool is_loopback_host(const std::string& normalized_host) {
    if (normalized_host == "localhost") return true;
    return is_loopback_literal(normalized_host);
}

// Parses an HTTP Host header value (host[:port] or [ipv6][:port]) into a
// canonical lowercase host without port. Rejects malformed values.
inline bool parse_host_header(std::string_view raw, std::string& host_out) {
    host_out.clear();
    const std::string s = trim_copy(raw);
    if (s.empty() || s.size() > 512) return false;
    for (unsigned char c : s) {
        if (c <= 0x20 || c == 0x7f) return false;
        if (c == '/' || c == '\\' || c == '@' || c == ',' || c == '#') return false;
    }
    std::string host_part;
    if (s.front() == '[') {
        const size_t rb = s.find(']');
        if (rb == std::string::npos || rb <= 1) return false;
        host_part = s.substr(1, rb - 1);
        const std::string rest = s.substr(rb + 1);
        if (!rest.empty()) {
            if (rest.front() != ':' || !parse_port_string(std::string_view(rest).substr(1))) {
                return false;
            }
        }
        if (host_part.find(':') == std::string::npos) return false;
        std::string canon;
        if (!canonicalize_ip(host_part, canon)) return false;
        host_out = canon;
        return true;
    }
    const size_t first_colon = s.find(':');
    const size_t last_colon = s.rfind(':');
    if (first_colon == std::string::npos) {
        host_part = s;
    } else if (first_colon == last_colon) {
        host_part = s.substr(0, first_colon);
        if (host_part.empty()) return false;
        if (!parse_port_string(std::string_view(s).substr(first_colon + 1))) return false;
    } else {
        // Bare IPv6 literal (non-standard for Host but unambiguous).
        host_part = s;
    }
    if (host_part.empty()) return false;
    std::string canon;
    if (canonicalize_ip(host_part, canon)) {
        host_out = canon;
        return true;
    }
    if (host_part.back() == '.') host_part.pop_back();
    if (host_part.empty() || host_part.size() > 253) return false;
    if (host_part.front() == '.' || host_part.front() == '-' ||
        host_part.back() == '.' || host_part.back() == '-' ||
        host_part.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char c : host_part) {
        if (!(std::isalnum(c) || c == '-' || c == '.')) return false;
    }
    host_out = ascii_lower(host_part);
    return true;
}

inline bool normalize_configured_host(std::string_view raw, std::string& host_out) {
    const std::string t = trim_copy(raw);
    if (t.empty()) return false;
    std::string parsed;
    if (parse_host_header(t, parsed)) {
        host_out = parsed;
        return true;
    }
    // Allow a bind address that is not a valid Host header form (e.g. raw "::").
    if (t.front() == '[' && t.back() == ']' && t.size() > 2) {
        if (canonicalize_ip(std::string_view(t).substr(1, t.size() - 2), parsed)) {
            host_out = parsed;
            return true;
        }
    }
    if (canonicalize_ip(t, parsed)) {
        host_out = parsed;
        return true;
    }
    std::string lower = ascii_lower(t);
    if (!lower.empty() && lower.back() == '.') lower.pop_back();
    if (lower.empty()) return false;
    for (unsigned char c : lower) {
        if (!(std::isalnum(c) || c == '-' || c == '.')) return false;
    }
    host_out = lower;
    return true;
}

inline bool hosts_equal(const std::string& a, const std::string& b) {
    std::string ca, cb;
    const bool ia = canonicalize_ip(a, ca);
    const bool ib = canonicalize_ip(b, cb);
    if (ia && ib) return ca == cb;
    if (ia != ib) return false;
    return ascii_lower(a) == ascii_lower(b);
}

// Validates an HTTP Host header against the configured bind address and
// optional --allow-host entries.
//
// Policy:
//   * Loopback bind (127.0.0.0/8, localhost, ::1): only loopback hosts plus
//     explicit --allow-host entries.
//   * Wildcard bind (0.0.0.0, ::, empty): loopback hosts, any valid IP literal,
//     and explicit --allow-host entries (arbitrary domain names refused).
//   * Specific non-loopback bind: loopback hosts, the bound host itself, and
//     explicit --allow-host entries.
inline bool host_header_allowed(const std::string& host_header_value, bool has_host_header,
                                const std::string& bind_host,
                                const std::vector<std::string>& allowed_hosts) {
    if (!has_host_header) return false;
    std::string req_host;
    if (!parse_host_header(host_header_value, req_host)) return false;

    std::string bind_norm;
    const std::string bind_trim = trim_copy(bind_host);
    const bool bind_empty = bind_trim.empty();
    const bool bind_ok = bind_empty || normalize_configured_host(bind_trim, bind_norm);
    if (!bind_ok) return false;
    const bool wildcard = bind_empty || bind_norm == "0.0.0.0" || bind_norm == "::";
    const bool loopback_bind = !wildcard && is_loopback_host(bind_norm);

    if (is_loopback_host(req_host)) return true;
    if (!wildcard && !loopback_bind && hosts_equal(req_host, bind_norm)) return true;
    for (const auto& raw_allowed : allowed_hosts) {
        std::string allow_norm;
        if (!normalize_configured_host(raw_allowed, allow_norm)) continue;
        if (hosts_equal(req_host, allow_norm)) return true;
    }
    if (wildcard && is_ip_literal(req_host)) return true;
    return false;
}

// ---------------------------------------------------------------------------
// Opt-in CORS
// ---------------------------------------------------------------------------
// Empty allowed_origin disables CORS entirely (no headers emitted).
inline std::string cors_allow_origin_for(const std::string& allowed_origin,
                                         const std::string& request_origin) {
    if (allowed_origin.empty()) return {};
    if (allowed_origin == "*") return "*";
    const std::string ro = trim_copy(request_origin);
    if (ro.empty()) return allowed_origin;
    if (ascii_lower(ro) == ascii_lower(allowed_origin)) return allowed_origin;
    return {};
}

// Appends CORS headers (with CRLF terminators) only when CORS is configured.
inline void append_cors_headers(std::string& out, const std::string& allowed_origin,
                                const std::string& request_origin, bool preflight) {
    if (allowed_origin.empty()) return;
    out += "Vary: Origin\r\n";
    const std::string ao = cors_allow_origin_for(allowed_origin, request_origin);
    if (ao.empty()) return;
    out += "Access-Control-Allow-Origin: ";
    out += ao;
    out += "\r\n";
    if (preflight) {
        out += "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
        out += "Access-Control-Allow-Headers: Authorization, Content-Type\r\n";
        out += "Access-Control-Max-Age: 86400\r\n";
    }
}

// ---------------------------------------------------------------------------
// Constant-time API key comparison
// ---------------------------------------------------------------------------
inline bool constant_time_equal(std::string_view a, std::string_view b) {
    const size_t n = std::max(a.size(), b.size());
    unsigned char diff = (a.size() == b.size()) ? 0u : 1u;
    for (size_t i = 0; i < n; ++i) {
        const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0u;
        const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0u;
        diff = static_cast<unsigned char>(diff | (ca ^ cb));
    }
    return diff == 0u;
}

inline bool bearer_authorized(const std::string& auth_header, const std::string& api_key) {
    if (api_key.empty()) return true;
    const std::string a = trim_copy(auth_header);
    constexpr std::string_view kPrefix = "Bearer ";
    if (a.size() <= kPrefix.size()) return false;
    if (ascii_lower(std::string_view(a).substr(0, kPrefix.size())) != "bearer ") return false;
    const std::string_view token(std::string_view(a).substr(kPrefix.size()));
    return constant_time_equal(token, api_key);
}

}  // namespace q4::http_security
