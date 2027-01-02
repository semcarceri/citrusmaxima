// Qwen4 tokenizer + ChatML encoder + assistant response stream parser.
// See tokenizer.h for the contract. Pure C++20, no external dependencies.

#include "server/tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>

namespace q4::server {

namespace {

// ---------------------------------------------------------------------------
// UTF-8 helpers
// ---------------------------------------------------------------------------

// Decodes one UTF-8 codepoint at s[pos]. Invalid bytes decode as a single
// byte value with next = pos + 1. Returns false only when pos >= size.
bool decode_utf8(std::string_view s, size_t pos, uint32_t& cp, size_t& next) {
    if (pos >= s.size()) return false;
    const unsigned char b0 = static_cast<unsigned char>(s[pos]);
    if (b0 < 0x80) {
        cp = b0;
        next = pos + 1;
        return true;
    }
    size_t need = 0;
    uint32_t v = 0;
    uint32_t min_cp = 0;
    if ((b0 & 0xE0) == 0xC0) {
        need = 2;
        v = b0 & 0x1F;
        min_cp = 0x80;
    } else if ((b0 & 0xF0) == 0xE0) {
        need = 3;
        v = b0 & 0x0F;
        min_cp = 0x800;
    } else if ((b0 & 0xF8) == 0xF0) {
        need = 4;
        v = b0 & 0x07;
        min_cp = 0x10000;
    } else {
        cp = b0;
        next = pos + 1;
        return true;
    }
    if (pos + need > s.size()) {
        cp = b0;
        next = pos + 1;
        return true;
    }
    for (size_t i = 1; i < need; ++i) {
        const unsigned char bi = static_cast<unsigned char>(s[pos + i]);
        if ((bi & 0xC0) != 0x80) {
            cp = b0;
            next = pos + 1;
            return true;
        }
        v = (v << 6) | (bi & 0x3F);
    }
    if (v < min_cp || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) {
        cp = b0;
        next = pos + 1;
        return true;
    }
    cp = v;
    next = pos + need;
    return true;
}

void append_replacement(std::string& out) { out.append("\xEF\xBF\xBD"); }

// Emits the longest valid UTF-8 prefix of `pending` into `out`. Incomplete
// trailing sequences stay in `pending` unless `flush` is true, in which case
// they are replaced with U+FFFD.
void utf8_stream_process(std::string& pending, bool flush, std::string& out) {
    size_t i = 0;
    const size_t n = pending.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(pending[i]);
        if (b0 < 0x80) {
            out.push_back(char(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        uint32_t v = 0;
        uint32_t min_cp = 0;
        if ((b0 & 0xE0) == 0xC0) {
            need = 2;
            v = b0 & 0x1F;
            min_cp = 0x80;
        } else if ((b0 & 0xF0) == 0xE0) {
            need = 3;
            v = b0 & 0x0F;
            min_cp = 0x800;
        } else if ((b0 & 0xF8) == 0xF0) {
            need = 4;
            v = b0 & 0x07;
            min_cp = 0x10000;
        } else {
            append_replacement(out);
            ++i;
            continue;
        }
        if (i + need > n) {
            if (!flush) break;
            append_replacement(out);
            i = n;
            continue;
        }
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            const unsigned char bk = static_cast<unsigned char>(pending[i + k]);
            if ((bk & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            v = (v << 6) | (bk & 0x3F);
        }
        if (!ok || v < min_cp || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) {
            append_replacement(out);
            ++i;
            continue;
        }
        out.append(pending, i, need);
        i += need;
    }
    pending.erase(0, i);
}

std::string utf8_sanitize(std::string_view raw) {
    std::string pending(raw);
    std::string out;
    out.reserve(raw.size());
    utf8_stream_process(pending, true, out);
    return out;
}

std::string ascii_lstrip(std::string s) {
    size_t i = 0;
    while (i < s.size()) {
        const char c = s[i];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') {
            ++i;
        } else {
            break;
        }
    }
    return s.substr(i);
}

std::string ascii_rstrip(std::string s) {
    size_t n = s.size();
    while (n > 0) {
        const char c = s[n - 1];
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') {
            --n;
        } else {
            break;
        }
    }
    s.resize(n);
    return s;
}

std::string ascii_strip(std::string_view s) {
    return ascii_rstrip(ascii_lstrip(std::string(s)));
}

// Reduces a byte cut position so the prefix [0, cut) ends on a UTF-8 codepoint
// boundary (never splits a continuation byte).
size_t utf8_safe_cut(std::string_view s, size_t cut) {
    if (cut >= s.size()) return s.size();
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0) == 0x80) --cut;
    return cut;
}

// ---------------------------------------------------------------------------
// Base64 (standard alphabet, '=' padding)
// ---------------------------------------------------------------------------

int b64_value(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

bool b64_decode(std::string_view in, std::string& out) {
    out.clear();
    out.reserve(in.size() * 3 / 4 + 3);
    uint32_t val = 0;
    int valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        if (c == '\r' || c == '\n' || c == ' ') continue;
        const int d = b64_value(c);
        if (d < 0) return false;
        val = (val << 6) | uint32_t(d);
        valb += 6;
        if (valb >= 0) {
            out.push_back(char((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// GPT-2 byte-level unicode mapping (tokenizer.json vocab/merges fallback)
// ---------------------------------------------------------------------------

bool gpt2_identity_byte(int b) {
    return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

uint8_t gpt2_cp_to_byte(uint32_t cp) {
    if (gpt2_identity_byte(int(cp))) return static_cast<uint8_t>(cp);
    if (cp >= 256) {
        int n = int(cp) - 256;
        int idx = 0;
        for (int b = 0; b < 256; ++b) {
            if (!gpt2_identity_byte(b)) {
                if (idx == n) return static_cast<uint8_t>(b);
                ++idx;
            }
        }
    }
    return 0;
}

std::string gpt2_byte_decode(std::string_view escaped) {
    std::string out;
    size_t pos = 0;
    while (pos < escaped.size()) {
        uint32_t cp = 0;
        size_t next = 0;
        if (!decode_utf8(escaped, pos, cp, next)) break;
        out.push_back(char(gpt2_cp_to_byte(cp)));
        pos = next;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Qwen4 pretokenizer classification and scanner
// ---------------------------------------------------------------------------

enum : uint32_t {
    kFL = 1u << 0,      // \p{L}
    kFM = 1u << 1,      // \p{M}
    kFN = 1u << 2,      // \p{N}
    kFS = 1u << 3,      // \s
    kFCRLF = 1u << 4,   // \r or \n
};

// Unicode general categories N (Nd/Nl/No), generated from the Unicode
// character database, so \p{N} matches the official Qwen4 tiktoken regex for
// non-ASCII digits, fractions and numerals (e.g. U+00BD, U+2150..218B).
struct CpRange {
    uint32_t lo, hi;
};
constexpr CpRange kUnicodeN[] = {
    {0x00B2, 0x00B3}, {0x00B9, 0x00B9}, {0x00BC, 0x00BE}, {0x0660, 0x0669},
    {0x06F0, 0x06F9}, {0x07C0, 0x07C9}, {0x0966, 0x096F}, {0x09E6, 0x09EF},
    {0x09F4, 0x09F9}, {0x0A66, 0x0A6F}, {0x0AE6, 0x0AEF}, {0x0B66, 0x0B6F},
    {0x0B72, 0x0B77}, {0x0BE6, 0x0BF2}, {0x0C66, 0x0C6F}, {0x0C78, 0x0C7E},
    {0x0CE6, 0x0CEF}, {0x0D58, 0x0D5E}, {0x0D66, 0x0D78}, {0x0DE6, 0x0DEF},
    {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9}, {0x0F20, 0x0F33}, {0x1040, 0x1049},
    {0x1090, 0x1099}, {0x1369, 0x137C}, {0x16EE, 0x16F0}, {0x17E0, 0x17E9},
    {0x17F0, 0x17F9}, {0x1810, 0x1819}, {0x1946, 0x194F}, {0x19D0, 0x19DA},
    {0x1A80, 0x1A89}, {0x1A90, 0x1A99}, {0x1B50, 0x1B59}, {0x1BB0, 0x1BB9},
    {0x1C40, 0x1C49}, {0x1C50, 0x1C59}, {0x2070, 0x2070}, {0x2074, 0x2079},
    {0x2080, 0x2089}, {0x2150, 0x2182}, {0x2185, 0x2189}, {0x2460, 0x249B},
    {0x24EA, 0x24FF}, {0x2776, 0x2793}, {0x2CFD, 0x2CFD}, {0x3007, 0x3007},
    {0x3021, 0x3029}, {0x3038, 0x303A}, {0x3192, 0x3195}, {0x3220, 0x3229},
    {0x3248, 0x324F}, {0x3251, 0x325F}, {0x3280, 0x3289}, {0x32B1, 0x32BF},
    {0xA620, 0xA629}, {0xA6E6, 0xA6EF}, {0xA830, 0xA835}, {0xA8D0, 0xA8D9},
    {0xA900, 0xA909}, {0xA9D0, 0xA9D9}, {0xA9F0, 0xA9F9}, {0xAA50, 0xAA59},
    {0xABF0, 0xABF9}, {0xFF10, 0xFF19}, {0x10107, 0x10133}, {0x10140, 0x10178},
    {0x1018A, 0x1018B}, {0x102E1, 0x102FB}, {0x10320, 0x10323}, {0x10341, 0x10341},
    {0x1034A, 0x1034A}, {0x103D1, 0x103D5}, {0x104A0, 0x104A9}, {0x10858, 0x1085F},
    {0x10879, 0x1087F}, {0x108A7, 0x108AF}, {0x108FB, 0x108FF}, {0x10916, 0x1091B},
    {0x109BC, 0x109BD}, {0x109C0, 0x109CF}, {0x109D2, 0x109FF}, {0x10A40, 0x10A48},
    {0x10A7D, 0x10A7E}, {0x10A9D, 0x10A9F}, {0x10AEB, 0x10AEF}, {0x10B58, 0x10B5F},
    {0x10B78, 0x10B7F}, {0x10BA9, 0x10BAF}, {0x10CFA, 0x10CFF}, {0x10D30, 0x10D39},
    {0x10E60, 0x10E7E}, {0x10F1D, 0x10F26}, {0x10F51, 0x10F54}, {0x10FC5, 0x10FCB},
    {0x11052, 0x1106F}, {0x110F0, 0x110F9}, {0x11136, 0x1113F}, {0x111D0, 0x111D9},
    {0x111E1, 0x111F4}, {0x112F0, 0x112F9}, {0x11450, 0x11459}, {0x114D0, 0x114D9},
    {0x11650, 0x11659}, {0x116C0, 0x116C9}, {0x11730, 0x1173B}, {0x118E0, 0x118F2},
    {0x11950, 0x11959}, {0x11C50, 0x11C6C}, {0x11D50, 0x11D59}, {0x11DA0, 0x11DA9},
    {0x11F50, 0x11F59}, {0x11FC0, 0x11FD4}, {0x12400, 0x1246E}, {0x16A60, 0x16A69},
    {0x16AC0, 0x16AC9}, {0x16B50, 0x16B59}, {0x16B5B, 0x16B61}, {0x16E80, 0x16E96},
    {0x1D2C0, 0x1D2D3}, {0x1D2E0, 0x1D2F3}, {0x1D360, 0x1D378}, {0x1D7CE, 0x1D7FF},
    {0x1E140, 0x1E149}, {0x1E2F0, 0x1E2F9}, {0x1E4F0, 0x1E4F9}, {0x1E8C7, 0x1E8CF},
    {0x1E950, 0x1E959}, {0x1EC71, 0x1ECAB}, {0x1ECAD, 0x1ECAF}, {0x1ECB1, 0x1ECB4},
    {0x1ED01, 0x1ED2D}, {0x1ED2F, 0x1ED3D}, {0x1F100, 0x1F10C}, {0x1FBF0, 0x1FBF9},
};

bool is_unicode_number(uint32_t cp) {
    int lo = 0, hi = int(sizeof(kUnicodeN) / sizeof(kUnicodeN[0])) - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        if (cp < kUnicodeN[mid].lo)
            hi = mid - 1;
        else if (cp > kUnicodeN[mid].hi)
            lo = mid + 1;
        else
            return true;
    }
    return false;
}

uint32_t classify_cp(uint32_t cp) {
    if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return kFL;
        if (cp >= '0' && cp <= '9') return kFN;
        if (cp == '\r' || cp == '\n') return kFS | kFCRLF;
        if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f') return kFS;
        return 0;
    }
    // Unicode number characters (Nd/Nl/No) must win over the broad letter
    // ranges below so \p{N} matches the official Qwen4 pretokenizer regex.
    if (is_unicode_number(cp)) return kFN;
    // Whitespace / line separators.
    if (cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 ||
        cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000) {
        return kFS;
    }
    // Combining marks (common blocks).
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x0483 && cp <= 0x0489) ||
        (cp >= 0x0591 && cp <= 0x05BD) || cp == 0x05BF || (cp >= 0x05C1 && cp <= 0x05C2) ||
        (cp >= 0x05C4 && cp <= 0x05C5) || cp == 0x05C7 || (cp >= 0x0610 && cp <= 0x061A) ||
        (cp >= 0x064B && cp <= 0x065F) || cp == 0x0670 || (cp >= 0x06D6 && cp <= 0x06DC) ||
        (cp >= 0x06DF && cp <= 0x06E4) || (cp >= 0x06E7 && cp <= 0x06E8) ||
        (cp >= 0x06EA && cp <= 0x06ED) || (cp >= 0x0711 && cp <= 0x0711) ||
        (cp >= 0x0730 && cp <= 0x074A) || (cp >= 0x07A6 && cp <= 0x07B0) ||
        (cp >= 0x07EB && cp <= 0x07F3) || (cp >= 0x0816 && cp <= 0x0823) ||
        (cp >= 0x0825 && cp <= 0x0827) || (cp >= 0x0829 && cp <= 0x082D) ||
        (cp >= 0x0859 && cp <= 0x085B) || (cp >= 0x08D3 && cp <= 0x0902) ||
        (cp >= 0x093A && cp <= 0x093A) || cp == 0x093C || (cp >= 0x0941 && cp <= 0x0948) ||
        cp == 0x094D || (cp >= 0x0951 && cp <= 0x0957) || (cp >= 0x0962 && cp <= 0x0963) ||
        (cp >= 0x1AB0 && cp <= 0x1AFF) || (cp >= 0x1DC0 && cp <= 0x1DFF) ||
        (cp >= 0x20D0 && cp <= 0x20FF) || (cp >= 0xFE20 && cp <= 0xFE2F)) {
        return kFM;
    }
    // Decimal digits in common scripts (non-ASCII).
    if ((cp >= 0x0660 && cp <= 0x0669) || (cp >= 0x06F0 && cp <= 0x06F9) ||
        (cp >= 0x0966 && cp <= 0x096F) || (cp >= 0xFF10 && cp <= 0xFF19)) {
        return kFN;
    }
    // Letters: broad script coverage sufficient for BPE pretokenization.
    if ((cp >= 0x00C0 && cp <= 0x02FF) || (cp >= 0x0370 && cp <= 0x052F) ||
        (cp >= 0x0531 && cp <= 0x0588) || (cp >= 0x05D0 && cp <= 0x05EA) ||
        (cp >= 0x0620 && cp <= 0x064A) || (cp >= 0x066E && cp <= 0x06D3) ||
        (cp >= 0x06FA && cp <= 0x06FF) || (cp >= 0x0710 && cp <= 0x072F) ||
        (cp >= 0x074D && cp <= 0x07B1) || (cp >= 0x0904 && cp <= 0x0939) ||
        cp == 0x093D || cp == 0x0950 || (cp >= 0x0958 && cp <= 0x0961) ||
        (cp >= 0x0971 && cp <= 0x0980) || (cp >= 0x0985 && cp <= 0x09B9) ||
        (cp >= 0x0A05 && cp <= 0x0A39) || (cp >= 0x0A85 && cp <= 0x0AB9) ||
        (cp >= 0x0B05 && cp <= 0x0B39) || (cp >= 0x0B85 && cp <= 0x0BB9) ||
        (cp >= 0x0C05 && cp <= 0x0C39) || (cp >= 0x0C85 && cp <= 0x0CB9) ||
        (cp >= 0x0D05 && cp <= 0x0D3A) || (cp >= 0x0D85 && cp <= 0x0DC6) ||
        (cp >= 0x0E01 && cp <= 0x0E30) || (cp >= 0x0E40 && cp <= 0x0E46) ||
        (cp >= 0x0E81 && cp <= 0x0EB0) || (cp >= 0x0F40 && cp <= 0x0F6C) ||
        (cp >= 0x1000 && cp <= 0x102A) || (cp >= 0x10A0 && cp <= 0x10FF) ||
        (cp >= 0x1100 && cp <= 0x11FF) || (cp >= 0x1200 && cp <= 0x137F) ||
        (cp >= 0x13A0 && cp <= 0x13F5) || (cp >= 0x1401 && cp <= 0x166C) ||
        (cp >= 0x1681 && cp <= 0x169A) || (cp >= 0x16A0 && cp <= 0x16EA) ||
        (cp >= 0x1700 && cp <= 0x170C) || (cp >= 0x1780 && cp <= 0x17B3) ||
        (cp >= 0x1820 && cp <= 0x1878) || (cp >= 0x1E00 && cp <= 0x1FFF) ||
        (cp >= 0x2C00 && cp <= 0x2CE4) || (cp >= 0x2D00 && cp <= 0x2D2D) ||
        (cp >= 0x2E80 && cp <= 0x2EF3) || (cp >= 0x2F00 && cp <= 0x2FD5) ||
        (cp >= 0x3005 && cp <= 0x3006) || (cp >= 0x3041 && cp <= 0x3096) ||
        (cp >= 0x309D && cp <= 0x309F) || (cp >= 0x30A1 && cp <= 0x30FA) ||
        (cp >= 0x30FC && cp <= 0x30FF) || (cp >= 0x3105 && cp <= 0x312F) ||
        (cp >= 0x3131 && cp <= 0x318E) || (cp >= 0x31A0 && cp <= 0x31BF) ||
        (cp >= 0x31F0 && cp <= 0x31FF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xA000 && cp <= 0xA48C) ||
        (cp >= 0xA4D0 && cp <= 0xA4FD) || (cp >= 0xAC00 && cp <= 0xD7A3) ||
        (cp >= 0xF900 && cp <= 0xFA6D) || (cp >= 0xFB00 && cp <= 0xFB06) ||
        (cp >= 0xFB1D && cp <= 0xFB28) || (cp >= 0xFF21 && cp <= 0xFF3A) ||
        (cp >= 0xFF41 && cp <= 0xFF5A) || (cp >= 0xFF66 && cp <= 0xFFDC) ||
        (cp >= 0x1D400 && cp <= 0x1D7FF) || (cp >= 0x20000 && cp <= 0x2FA1F)) {
        return kFL;
    }
    return 0;
}

// Returns the byte length of `'s|'t|'re|'ve|'m|'ll|'d` (case-insensitive)
// at pos, or 0 if no match.
size_t match_contraction(std::string_view s, size_t pos) {
    if (pos >= s.size() || s[pos] != '\'') return 0;
    auto lower = [](char c) -> char {
        if (c >= 'A' && c <= 'Z') return char(c - 'A' + 'a');
        return c;
    };
    if (pos + 1 >= s.size()) return 0;
    const char c1 = lower(s[pos + 1]);
    // Two-letter contractions checked explicitly (regex alternation order
    // 's|'t|'re|'ve|'m|'ll|'d: all are unambiguous by first char).
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < s.size()) {
        const char c2 = lower(s[pos + 2]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

template <typename Fn>
void for_each_pretoken(std::string_view s, Fn&& fn) {
    size_t i = 0;
    const size_t n = s.size();
    auto is_other = [](uint32_t f) {
        return (f & (kFS | kFL | kFM | kFN)) == 0;
    };
    while (i < n) {
        // Rule 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        const size_t cm = match_contraction(s, i);
        if (cm > 0) {
            fn(s.substr(i, cm));
            i += cm;
            continue;
        }
        uint32_t cp0 = 0;
        size_t next0 = 0;
        decode_utf8(s, i, cp0, next0);
        const uint32_t f0 = classify_cp(cp0);

        // Rule 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        bool matched = false;
        if ((f0 & (kFCRLF | kFL | kFN)) == 0 && next0 < n) {
            uint32_t cp1 = 0;
            size_t next1 = 0;
            decode_utf8(s, next0, cp1, next1);
            if (classify_cp(cp1) & (kFL | kFM)) {
                size_t k = next1;
                while (k < n) {
                    uint32_t cp = 0;
                    size_t nx = 0;
                    decode_utf8(s, k, cp, nx);
                    if (classify_cp(cp) & (kFL | kFM)) {
                        k = nx;
                    } else {
                        break;
                    }
                }
                fn(s.substr(i, k - i));
                i = k;
                matched = true;
            }
        }
        if (matched) continue;
        if (f0 & (kFL | kFM)) {
            size_t k = next0;
            while (k < n) {
                uint32_t cp = 0;
                size_t nx = 0;
                decode_utf8(s, k, cp, nx);
                if (classify_cp(cp) & (kFL | kFM)) {
                    k = nx;
                } else {
                    break;
                }
            }
            fn(s.substr(i, k - i));
            i = k;
            continue;
        }

        // Rule 3: \p{N} (single codepoint)
        if (f0 & kFN) {
            fn(s.substr(i, next0 - i));
            i = next0;
            continue;
        }

        // Rule 4: ' ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*'
        if (s[i] == ' ' && i + 1 < n) {
            uint32_t cp1 = 0;
            size_t next1 = 0;
            decode_utf8(s, i + 1, cp1, next1);
            if (is_other(classify_cp(cp1))) {
                size_t k = i + 1;
                while (k < n) {
                    uint32_t cp = 0;
                    size_t nx = 0;
                    decode_utf8(s, k, cp, nx);
                    if (is_other(classify_cp(cp))) {
                        k = nx;
                    } else {
                        break;
                    }
                }
                while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
                fn(s.substr(i, k - i));
                i = k;
                continue;
            }
        }
        if (is_other(f0)) {
            size_t k = i;
            while (k < n) {
                uint32_t cp = 0;
                size_t nx = 0;
                decode_utf8(s, k, cp, nx);
                if (is_other(classify_cp(cp))) {
                    k = nx;
                } else {
                    break;
                }
            }
            while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
            fn(s.substr(i, k - i));
            i = k;
            continue;
        }

        // Rule 5: \s*[\r\n]+ — rightmost CR/LF inside the leading whitespace run.
        {
            size_t j = i;
            size_t last_crlf = std::string::npos;
            while (j < n) {
                uint32_t cp = 0;
                size_t nx = 0;
                decode_utf8(s, j, cp, nx);
                const uint32_t f = classify_cp(cp);
                if (!(f & kFS)) break;
                if (f & kFCRLF) last_crlf = j;
                j = nx;
            }
            if (last_crlf != std::string::npos) {
                size_t k = last_crlf;
                while (k < n && (s[k] == '\r' || s[k] == '\n')) ++k;
                fn(s.substr(i, k - i));
                i = k;
                continue;
            }
        }

        // Rule 6: \s+(?!\S)
        if (f0 & kFS) {
            size_t j = i;
            size_t last_start = i;
            while (j < n) {
                uint32_t cp = 0;
                size_t nx = 0;
                decode_utf8(s, j, cp, nx);
                if (!(classify_cp(cp) & kFS)) break;
                last_start = j;
                j = nx;
            }
            if (j == n) {
                fn(s.substr(i, j - i));
                i = j;
                continue;
            }
            if (last_start > i) {
                fn(s.substr(i, last_start - i));
                i = last_start;
                continue;
            }
        }

        // Rule 7: \s+
        if (f0 & kFS) {
            size_t k = i;
            while (k < n) {
                uint32_t cp = 0;
                size_t nx = 0;
                decode_utf8(s, k, cp, nx);
                if (!(classify_cp(cp) & kFS)) break;
                k = nx;
            }
            fn(s.substr(i, k - i));
            i = k;
            continue;
        }

        // Fallback: consume one codepoint (e.g. standalone mark edge case).
        fn(s.substr(i, next0 - i));
        i = next0;
    }
}

// ---------------------------------------------------------------------------
// Qwen4 built-in special token table (from tokenizer.json added_tokens)
// ---------------------------------------------------------------------------
struct BuiltinSpecial {
    int id;
    const char* text;
};
const BuiltinSpecial kBuiltinSpecials[] = {
    {248044, "<|endoftext|>"}, {248045, "<|im_start|>"},     {248046, "<|im_end|>"},
    {248047, "<|object_ref_start|>"}, {248048, "<|object_ref_end|>"},
    {248049, "<|box_start|>"}, {248050, "<|box_end|>"},      {248051, "<|quad_start|>"},
    {248052, "<|quad_end|>"},  {248053, "<|vision_start|>"}, {248054, "<|vision_end|>"},
    {248055, "<|vision_pad|>"}, {248056, "<|image_pad|>"},   {248057, "<|video_pad|>"},
    {248058, "<tool_call>"},   {248059, "</tool_call>"},     {248060, "<|fim_prefix|>"},
    {248061, "<|fim_middle|>"}, {248062, "<|fim_suffix|>"},  {248063, "<|fim_pad|>"},
    {248064, "<|repo_name|>"}, {248065, "<|file_sep|>"},     {248066, "<tool_response>"},
    {248067, "</tool_response>"}, {248068, "<" "think" ">"},        {248069, "</think>"},
    {248070, "<|audio_start|>"}, {248071, "<|audio_end|>"},  {248072, "<tts_pad>"},
    {248073, "<tts_text_bos>"}, {248074, "<tts_text_eod>"},  {248075, "<tts_text_bos_single>"},
    {248076, "<|audio_pad|>"},
};

}  // namespace

// ---------------------------------------------------------------------------
// Tokenizer::Impl
// ---------------------------------------------------------------------------
struct Tokenizer::Impl {
    std::vector<std::string> id_bytes;       // token id -> raw bytes
    std::vector<uint8_t> is_special;         // token id -> added token flag
    std::unordered_map<std::string, uint32_t> ranks;     // raw bytes -> token id
    std::unordered_map<std::string, uint32_t> rank_of;   // raw bytes -> BPE merge priority
    std::unordered_map<std::string, uint32_t> specials;  // special text -> token id
    std::vector<std::vector<std::pair<std::string, uint32_t>>> special_by_first_byte;
    int vocab_size = 248320;
    int base_vocab_size = 0;
    bool has_ranks = false;

    void ensure_id(int id) {
        if (id < 0) return;
        if (size_t(id) >= id_bytes.size()) {
            id_bytes.resize(size_t(id) + 1);
            is_special.resize(size_t(id) + 1, 0);
        }
    }

    void register_special(int id, const std::string& text) {
        if (id < 0 || text.empty()) return;
        ensure_id(id);
        id_bytes[size_t(id)] = text;
        is_special[size_t(id)] = 1;
        specials[text] = uint32_t(id);
    }

    void rebuild_special_buckets() {
        special_by_first_byte.assign(256, {});
        for (const auto& kv : specials) {
            if (kv.first.empty()) continue;
            const unsigned char b = static_cast<unsigned char>(kv.first[0]);
            special_by_first_byte[b].emplace_back(kv.first, kv.second);
        }
        for (auto& bucket : special_by_first_byte) {
            std::sort(bucket.begin(), bucket.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                          return a.first < b.first;
                      });
        }
    }

    void install_builtin_specials_if_empty() {
        if (!specials.empty()) return;
        for (const auto& s : kBuiltinSpecials) register_special(s.id, s.text);
    }

    // Standard BPE merge using rank_of for pair priority and ranks for output.
    void bpe_piece(std::string_view piece, std::vector<uint32_t>& out) const {
        if (piece.empty()) return;
        struct Node {
            std::string bytes;
            int prev = -1;
            int next = -1;
            bool alive = true;
        };
        struct Cand {
            uint32_t rank;
            int left;
            int right;
            bool operator<(const Cand& o) const {
                if (rank != o.rank) return rank > o.rank;  // min-heap
                if (left != o.left) return left > o.left;
                return right > o.right;
            }
        };
        std::vector<Node> nodes;
        nodes.reserve(piece.size());
        for (size_t i = 0; i < piece.size(); ++i) {
            Node nd;
            nd.bytes.assign(1, piece[i]);
            nd.prev = int(i) - 1;
            nd.next = (i + 1 < piece.size()) ? int(i + 1) : -1;
            nodes.push_back(std::move(nd));
        }
        auto rank_of_concat = [&](int l, int r) -> uint32_t {
            if (l < 0 || r < 0) return std::numeric_limits<uint32_t>::max();
            const std::string ab = nodes[size_t(l)].bytes + nodes[size_t(r)].bytes;
            auto it = rank_of.find(ab);
            return it == rank_of.end() ? std::numeric_limits<uint32_t>::max() : it->second;
        };
        std::priority_queue<Cand> heap;
        for (int i = 0; i + 1 < int(nodes.size()); ++i) {
            const uint32_t r = rank_of_concat(i, i + 1);
            if (r != std::numeric_limits<uint32_t>::max()) heap.push({r, i, i + 1});
        }
        while (!heap.empty()) {
            const Cand c = heap.top();
            heap.pop();
            if (c.left < 0 || c.right < 0 || c.left >= int(nodes.size()) ||
                c.right >= int(nodes.size())) {
                continue;
            }
            Node& L = nodes[size_t(c.left)];
            Node& R = nodes[size_t(c.right)];
            if (!L.alive || !R.alive || L.next != c.right || R.prev != c.left) continue;
            const uint32_t now_rank = rank_of_concat(c.left, c.right);
            if (now_rank != c.rank) continue;
            L.bytes += R.bytes;
            R.alive = false;
            L.next = R.next;
            if (R.next >= 0) nodes[size_t(R.next)].prev = c.left;
            R.prev = -1;
            // New candidate with right neighbor; left neighbor's pair unchanged
            // text-wise? L.bytes changed, so refresh both neighbors.
            if (L.prev >= 0) {
                const uint32_t rl = rank_of_concat(L.prev, c.left);
                if (rl != std::numeric_limits<uint32_t>::max()) heap.push({rl, L.prev, c.left});
            }
            if (L.next >= 0) {
                const uint32_t rr = rank_of_concat(c.left, L.next);
                if (rr != std::numeric_limits<uint32_t>::max()) heap.push({rr, c.left, L.next});
            }
        }
        int idx = 0;
        while (idx >= 0 && idx < int(nodes.size())) {
            if (nodes[size_t(idx)].alive) {
                auto it = ranks.find(nodes[size_t(idx)].bytes);
                if (it != ranks.end()) out.push_back(it->second);
            }
            idx = nodes[size_t(idx)].next;
        }
    }

    void encode_plain(std::string_view text, std::vector<uint32_t>& out) const {
        for_each_pretoken(text, [&](std::string_view piece) { bpe_piece(piece, out); });
    }

    std::vector<uint32_t> encode_segment(std::string_view text, bool allow_special) const {
        std::vector<uint32_t> out;
        if (!allow_special || specials.empty()) {
            encode_plain(text, out);
            return out;
        }
        size_t pos = 0;
        size_t data_start = 0;
        while (pos < text.size()) {
            const unsigned char b = static_cast<unsigned char>(text[pos]);
            uint32_t hit_id = 0;
            size_t hit_len = 0;
            if (b < special_by_first_byte.size()) {
                for (const auto& cand : special_by_first_byte[b]) {
                    if (cand.first.size() <= text.size() - pos &&
                        text.compare(pos, cand.first.size(), cand.first) == 0) {
                        hit_id = cand.second;
                        hit_len = cand.first.size();
                        break;
                    }
                }
            }
            if (hit_len > 0) {
                if (pos > data_start) encode_plain(text.substr(data_start, pos - data_start), out);
                out.push_back(hit_id);
                pos += hit_len;
                data_start = pos;
            } else {
                ++pos;
            }
        }
        if (data_start < text.size()) encode_plain(text.substr(data_start), out);
        return out;
    }
};

// ---------------------------------------------------------------------------
// Tokenizer lifecycle / loading
// ---------------------------------------------------------------------------
Tokenizer::Tokenizer() : impl_(std::make_unique<Impl>()) {}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;

bool Tokenizer::loaded() const { return impl_ && impl_->has_ranks; }
int Tokenizer::vocab_size() const { return impl_ ? impl_->vocab_size : 0; }
int Tokenizer::base_vocab_size() const { return impl_ ? impl_->base_vocab_size : 0; }

bool Tokenizer::is_special(int id) const {
    if (!impl_ || id < 0 || size_t(id) >= impl_->is_special.size()) return false;
    return impl_->is_special[size_t(id)] != 0;
}

int Tokenizer::special_id(std::string_view text) const {
    if (!impl_) return -1;
    auto it = impl_->specials.find(std::string(text));
    return it == impl_->specials.end() ? -1 : int(it->second);
}

std::string Tokenizer::token_text(int id) const {
    if (!impl_ || id < 0 || size_t(id) >= impl_->id_bytes.size()) return {};
    return utf8_sanitize(impl_->id_bytes[size_t(id)]);
}

bool Tokenizer::load_tiktoken_model(const std::string& path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open tiktoken model: " + path;
        return false;
    }
    std::string line;
    size_t entries = 0;
    int max_rank = -1;
    while (std::getline(in, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) continue;
        const size_t sp = line.rfind(' ');
        if (sp == std::string::npos || sp + 1 >= line.size()) {
            err = "malformed tiktoken.model line (missing rank)";
            return false;
        }
        const std::string tok_b64 = line.substr(0, sp);
        const std::string rank_str = line.substr(sp + 1);
        char* end = nullptr;
        const long rv = std::strtol(rank_str.c_str(), &end, 10);
        if (!end || *end != '\0' || rv < 0 || rv > 10000000) {
            err = "malformed tiktoken.model rank: " + rank_str;
            return false;
        }
        std::string raw;
        if (!b64_decode(tok_b64, raw)) {
            err = "malformed base64 token in tiktoken.model";
            return false;
        }
        const int rank = int(rv);
        impl_->ensure_id(rank);
        impl_->id_bytes[size_t(rank)] = raw;
        impl_->ranks[raw] = uint32_t(rank);
        impl_->rank_of[raw] = uint32_t(rank);
        if (rank > max_rank) max_rank = rank;
        ++entries;
    }
    if (entries == 0) {
        err = "tiktoken.model is empty";
        return false;
    }
    impl_->base_vocab_size = max_rank + 1;
    impl_->has_ranks = true;
    impl_->install_builtin_specials_if_empty();
    impl_->vocab_size = std::max({impl_->vocab_size, impl_->base_vocab_size, 248320});
    impl_->rebuild_special_buckets();
    err.clear();
    return true;
}

bool Tokenizer::load_tokenizer_json(const std::string& path, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        err = "cannot open tokenizer.json: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    Json root;
    std::string perr;
    if (!parse_json(text, root, perr)) {
        err = "tokenizer.json parse error: " + perr;
        return false;
    }
    if (!root.is_object()) {
        err = "tokenizer.json root is not an object";
        return false;
    }
    int max_id = -1;
    if (const Json* added = root.find("added_tokens")) {
        if (!added->is_array()) {
            err = "tokenizer.json added_tokens is not an array";
            return false;
        }
        for (const Json& at : added->arr) {
            if (!at.is_object()) continue;
            const int id = int(at.get_int("id", -1));
            const std::string content = at.get_string("content", "");
            if (id < 0 || content.empty()) continue;
            impl_->register_special(id, content);
            max_id = std::max(max_id, id);
        }
    }
    if (!impl_->has_ranks) {
        const Json* model = root.find("model");
        if (!model || !model->is_object()) {
            err = "tokenizer.json missing model object";
            return false;
        }
        const Json* vocab = model->find("vocab");
        if (!vocab || !vocab->is_object()) {
            err = "tokenizer.json missing model.vocab";
            return false;
        }
        for (const auto& kv : vocab->obj) {
            const std::string raw = gpt2_byte_decode(kv.first);
            const int id = int(kv.second.as_int(-1));
            if (id < 0) continue;
            impl_->ensure_id(id);
            impl_->id_bytes[size_t(id)] = raw;
            impl_->ranks[raw] = uint32_t(id);
            if (id > max_id) max_id = id;
        }
        if (vocab->obj.size() == 0) {
            err = "tokenizer.json model.vocab is empty";
            return false;
        }
        impl_->base_vocab_size = max_id + 1;
        // Merge priority: merge list index order. Base byte token rank does not
        // participate in pair merges (two-symbol concatenations are >= 2 bytes).
        if (const Json* merges = model->find("merges")) {
            if (merges->is_array()) {
                size_t idx = 0;
                for (const Json& m : merges->arr) {
                    if (!m.is_string()) {
                        ++idx;
                        continue;
                    }
                    const std::string& line = m.s;
                    const size_t sp = line.find(' ');
                    if (sp == std::string::npos) {
                        ++idx;
                        continue;
                    }
                    const std::string a = gpt2_byte_decode(std::string_view(line).substr(0, sp));
                    const std::string b = gpt2_byte_decode(std::string_view(line).substr(sp + 1));
                    const std::string merged = a + b;
                    if (impl_->rank_of.find(merged) == impl_->rank_of.end()) {
                        impl_->rank_of[merged] = uint32_t(256 + idx);
                    }
                    ++idx;
                }
            }
        }
        impl_->has_ranks = !impl_->ranks.empty();
    }
    impl_->install_builtin_specials_if_empty();
    impl_->vocab_size = std::max({impl_->vocab_size, impl_->base_vocab_size, max_id + 1, 248320});
    impl_->rebuild_special_buckets();
    err.clear();
    return impl_->has_ranks;
}

bool Tokenizer::load_from_model_dir(const std::string& model_dir, std::string& err) {
    std::string dir = model_dir;
    while (!dir.empty() && dir.back() == '/') dir.pop_back();
    const std::string tik = dir + "/tiktoken.model";
    const std::string tj = dir + "/tokenizer.json";
    bool any = false;
    std::string e;
    if (std::ifstream(tik).good()) {
        if (!load_tiktoken_model(tik, e)) {
            err = e;
            return false;
        }
        any = true;
    }
    if (std::ifstream(tj).good()) {
        if (!load_tokenizer_json(tj, e)) {
            err = e;
            return false;
        }
        any = true;
    }
    if (!any) {
        err = "no tiktoken.model or tokenizer.json in model dir: " + dir;
        return false;
    }
    if (!impl_->has_ranks) {
        err = "tokenizer has no BPE ranks";
        return false;
    }
    err.clear();
    return true;
}

// ---------------------------------------------------------------------------
// Encode / decode
// ---------------------------------------------------------------------------
std::vector<uint32_t> Tokenizer::encode_segment(std::string_view text, bool allow_special) const {
    if (!impl_ || !impl_->has_ranks) return {};
    return impl_->encode_segment(text, allow_special);
}

void Tokenizer::append_token_bytes(uint32_t id, std::string& out) const {
    if (!impl_ || size_t(id) >= impl_->id_bytes.size()) return;
    out += impl_->id_bytes[size_t(id)];
}

std::string Tokenizer::token_bytes(uint32_t id) const {
    if (!impl_ || size_t(id) >= impl_->id_bytes.size()) return {};
    return impl_->id_bytes[size_t(id)];
}

std::string Tokenizer::decode_bytes(const std::vector<uint32_t>& ids) const {
    std::string out;
    if (!impl_) return out;
    out.reserve(ids.size() * 2);
    for (uint32_t id : ids) append_token_bytes(id, out);
    return out;
}

std::string Tokenizer::decode(const std::vector<uint32_t>& ids) const {
    return utf8_sanitize(decode_bytes(ids));
}

std::string Tokenizer::IncrementalDecoder::push_bytes(std::string_view bytes, bool flush) {
    if (!bytes.empty()) pending_.append(bytes.data(), bytes.size());
    std::string out;
    out.reserve(pending_.size() + 8);
    utf8_stream_process(pending_, flush, out);
    return out;
}

// ---------------------------------------------------------------------------
// Chat template
// ---------------------------------------------------------------------------
namespace {

const char* kThinkOpenStr = "<" "think" ">";
const char* kThinkCloseStr = "</think>";
const char* kImEndStr = "<|im_end|>";
const char* kToolCallOpenStr = "<tool_call>";
const char* kToolCallCloseStr = "</tool_call>";

int effort_index(const std::string& e) {
    if (e == "off") return 0;
    if (e == "low") return 1;
    if (e == "high") return 2;
    if (e == "xhigh") return 3;
    return -1;
}

std::string effort_name(int idx) {
    switch (idx) {
        case 0: return "off";
        case 1: return "low";
        case 2: return "high";
        case 3: return "xhigh";
        default: return "";
    }
}

std::string json_value_to_text(const Json& v) { return dump_python_json(v); }

std::string reasoning_to_text(const Json& v) {
    if (v.is_null()) return {};
    if (v.is_string()) return v.s;
    if (v.is_array()) {
        std::string out;
        for (const Json& part : v.arr) {
            if (part.is_string()) {
                out += part.s;
            } else if (part.is_object()) {
                const Json* tp = part.find("type");
                const bool texty = !tp || tp->is_null() || (tp->is_string() && tp->s == "text");
                if (texty) {
                    const Json* tx = part.find("text");
                    if (tx && tx->is_string()) out += tx->s;
                } else {
                    out += json_value_to_text(part);
                }
            } else {
                out += json_value_to_text(part);
            }
        }
        return out;
    }
    return json_value_to_text(v);
}

std::string tool_argument_value_text(const Json& v) {
    if (v.is_string()) return v.s;
    return dump_python_json(v);
}

}  // namespace

bool Tokenizer::resolve_reasoning_effort(const ChatOptions& opts, std::string& effective,
                                         std::string& err) {
    int eff = -1;
    if (opts.has_reasoning_effort) {
        eff = effort_index(opts.reasoning_effort);
        if (eff < 0) {
            err = "unsupported reasoning_effort value: '" + opts.reasoning_effort +
                  "' (expected xhigh|high|low|off)";
            return false;
        }
    }
    const int en = opts.has_enable_thinking ? (opts.enable_thinking ? 1 : 0) : -1;
    int resolved = -1;
    if (en == -1 && eff == -1) {
        resolved = 2;  // default "high"
    } else if (en == -1) {
        resolved = eff;
    } else if (en == 0) {
        if (eff == -1 || eff == 0) {
            resolved = 0;  // off
        } else {
            err = "conflict thinking settings: enable_thinking=False with reasoning_effort=" +
                  opts.reasoning_effort;
            return false;
        }
    } else {  // en == 1
        if (eff == -1) {
            resolved = 2;  // high
        } else if (eff == 0) {
            err = "conflict thinking settings: enable_thinking=True with reasoning_effort=off";
            return false;
        } else {
            resolved = eff;
        }
    }
    effective = effort_name(resolved);
    err.clear();
    return true;
}

bool Tokenizer::normalize_tools(const Json* tools_json, std::vector<Json>& out_tools,
                                std::string& err) {
    out_tools.clear();
    if (!tools_json || tools_json->is_null()) return true;
    if (!tools_json->is_array()) {
        err = "tools must be an array";
        return false;
    }
    for (const Json& t : tools_json->arr) {
        if (!t.is_object()) {
            err = "unsupported tool spec: expected object";
            return false;
        }
        const Json* tp = t.find("type");
        const Json* fn = t.find("function");
        if (tp && tp->is_string() && tp->s == "function" && fn && fn->is_object()) {
            out_tools.push_back(t);
        } else if (fn && fn->is_object()) {
            Json wrapped = Json::object();
            wrapped.set("type", Json::str("function"));
            wrapped.set("function", *fn);
            out_tools.push_back(std::move(wrapped));
        } else {
            Json wrapped = Json::object();
            wrapped.set("type", Json::str("function"));
            wrapped.set("function", t);
            out_tools.push_back(std::move(wrapped));
        }
    }
    return true;
}

bool Tokenizer::parse_chat_messages(const Json& messages_json,
                                    std::vector<ChatMessage>& out, std::string& err,
                                    std::vector<std::string>* image_refs) {
    out.clear();
    if (image_refs) image_refs->clear();
    if (!messages_json.is_array()) {
        err = "messages must be an array";
        return false;
    }
    for (const Json& mj : messages_json.arr) {
        if (!mj.is_object()) {
            err = "each message must be an object";
            return false;
        }
        ChatMessage m;
        const Json* role = mj.find("role");
        if (!role || !role->is_string()) {
            err = "message missing string role";
            return false;
        }
        m.role = role->s;
        if (m.role == "developer") m.role = "system";
        if (m.role != "system" && m.role != "user" && m.role != "assistant" && m.role != "tool") {
            err = "unsupported message role: '" + m.role + "'";
            return false;
        }
        const Json* content = mj.find("content");
        if (content && !content->is_null()) {
            if (content->is_string()) {
                if (!content->s.empty()) {
                    m.content.push_back({content->s, false});
                }
            } else if (content->is_array()) {
                for (const Json& part : content->arr) {
                    if (part.is_string()) {
                        if (!part.s.empty()) m.content.push_back({part.s, false});
                        continue;
                    }
                    if (!part.is_object()) {
                        err = "unsupported content part (expected object)";
                        return false;
                    }
                    const std::string ptype = part.get_string("type", "");
                    if (ptype == "text") {
                        std::string tx = part.get_string("text", "");
                        if (!tx.empty()) m.content.push_back({std::move(tx), false});
                    } else if (ptype == "image" || ptype == "image_url") {
                        // Phase 8V: collect the image reference for the vision
                        // tower, mirroring Qwen4VLProcessor._collect_visuals
                        // (including OpenAI nested {"image_url":{"url":...}}).
                        std::string ref;
                        if (ptype == "image") {
                            for (const char* kk : {"image", "url", "path", "base64"}) {
                                const Json* v = part.find(kk);
                                if (!v || v->is_null()) continue;
                                if (v->is_string()) {
                                    ref = v->s;
                                    break;
                                }
                            }
                        } else {
                            const Json* info = part.find("image_url");
                            if (info && info->is_string()) {
                                ref = info->s;
                            } else if (info && info->is_object()) {
                                const Json* u = info->find("url");
                                if (u && u->is_string()) ref = u->s;
                            }
                        }
                        if (image_refs) image_refs->push_back(ref);
                        m.content.push_back(
                            {"<|vision_start|><|image_pad|><|vision_end|>", true});
                    } else if (ptype == "video" || ptype == "video_url") {
                        m.content.push_back(
                            {"<|vision_start|><|video_pad|><|vision_end|>", true});
                    } else if (ptype == "audio" || ptype == "audio_url") {
                        m.content.push_back(
                            {"<|audio_start|><|audio_pad|><|audio_end|>", true});
                    } else {
                        err = "unsupported content part type: '" + ptype + "'";
                        return false;
                    }
                }
            } else {
                m.content.push_back({json_value_to_text(*content), false});
            }
        }
        const Json* rc = mj.find("reasoning_content");
        if (!rc) rc = mj.find("reasoning");
        if (rc) m.reasoning_content = reasoning_to_text(*rc);
        if (const Json* tcs = mj.find("tool_calls"); tcs && tcs->is_array()) {
            for (const Json& tcj : tcs->arr) {
                if (!tcj.is_object()) continue;
                ChatMessage::ToolCall tc;
                tc.id = tcj.get_string("id", "");
                const Json* fn = tcj.find("function");
                const Json* name_j = nullptr;
                const Json* args_j = nullptr;
                if (fn && fn->is_object()) {
                    name_j = fn->find("name");
                    args_j = fn->find("arguments");
                } else {
                    name_j = tcj.find("name");
                    args_j = tcj.find("arguments");
                }
                if (name_j && name_j->is_string()) tc.name = name_j->s;
                if (args_j && !args_j->is_null()) {
                    if (args_j->is_string()) {
                        tc.arguments_json = args_j->s;
                    } else {
                        tc.arguments_json = dump_json(*args_j);
                    }
                }
                m.tool_calls.push_back(std::move(tc));
            }
        }
        if (const Json* tcid = mj.find("tool_call_id")) {
            if (tcid->is_string()) m.tool_call_id = tcid->s;
        } else if (const Json* id = mj.find("id")) {
            if (id->is_string()) m.tool_call_id = id->s;
        }
        out.push_back(std::move(m));
    }
    err.clear();
    return true;
}

bool Tokenizer::parse_chat_request_controls(const Json& body, ChatOptions& opts,
                                            std::string& err) {
    opts.add_generation_prompt = true;
    // Matches the official Qwen4 GGUF tokenizer.chat_template:
    //   {%- set preserve_thinking = preserve_thinking | default(true) -%}
    // Historical assistant reasoning is preserved across user turns by
    // default; an explicit preserve_thinking=false (top-level or inside
    // chat_template_kwargs) strips it before the last user turn.
    opts.preserve_thinking = true;
    auto find_control = [&](std::string_view name) -> const Json* {
        const Json* v = body.find(name);
        if (v) return v;
        if (const Json* kw = body.find("chat_template_kwargs"); kw && kw->is_object()) {
            return kw->find(name);
        }
        return nullptr;
    };
    if (const Json* v = find_control("enable_thinking")) {
        if (!v->is_null()) {
            if (!v->is_bool()) {
                err = "enable_thinking must be a boolean";
                return false;
            }
            opts.has_enable_thinking = true;
            opts.enable_thinking = v->b;
        }
    }
    if (const Json* v = find_control("reasoning_effort")) {
        if (!v->is_null()) {
            if (!v->is_string()) {
                err = "reasoning_effort must be a string";
                return false;
            }
            opts.has_reasoning_effort = true;
            opts.reasoning_effort = v->s;
        }
    }
    if (const Json* v = find_control("preserve_thinking")) {
        if (!v->is_null()) {
            if (!v->is_bool()) {
                err = "preserve_thinking must be a boolean";
                return false;
            }
            opts.preserve_thinking = v->b;
        }
    }
    err.clear();
    return true;
}

bool Tokenizer::parse_tool_arguments(const std::string& arguments_json,
                                     std::vector<std::pair<std::string, Json>>& out,
                                     std::string& err) {
    out.clear();
    const std::string s = ascii_strip(arguments_json);
    if (s.empty()) return true;
    Json v;
    std::string perr;
    if (!parse_json(s, v, perr)) {
        err = "tool arguments not valid JSON: " + perr;
        return false;
    }
    if (v.is_object()) {
        out = v.obj;
        err.clear();
        return true;
    }
    if (v.is_array()) {
        for (const Json& item : v.arr) {
            if (!item.is_object()) {
                err = "list argument element must be object";
                return false;
            }
            for (const auto& kv : item.obj) out.push_back(kv);
        }
        err.clear();
        return true;
    }
    err = "unsupported tool arguments type (expected JSON object or list of objects)";
    return false;
}

bool Tokenizer::build_chat_prompt(const std::vector<ChatMessage>& messages,
                                  const std::vector<Json>& tools, const ChatOptions& opts,
                                  std::vector<uint32_t>& out_ids, std::string& err) const {
    out_ids.clear();
    if (!loaded()) {
        err = "tokenizer not loaded";
        return false;
    }
    std::string effective_effort;
    if (!resolve_reasoning_effort(opts, effective_effort, err)) return false;

    // Normalize messages (copy).
    std::vector<ChatMessage> msgs = messages;
    for (auto& m : msgs) {
        if (m.role == "developer") m.role = "system";
        if (m.role != "system" && m.role != "user" && m.role != "assistant" &&
            m.role != "tool") {
            err = "unsupported message role: '" + m.role + "'";
            return false;
        }
    }
    // Qwen4 GGUF chat_template semantics (default(true)): historical
    // reasoning survives across user turns, preserving multi-turn thinking
    // and prefix-cache continuity. With an explicit preserve_thinking=false,
    // reasoning survives only on and after the last user turn (active
    // multi-step tool loop); stale reasoning from earlier assistant turns
    // before the last user message is stripped.
    if (!opts.preserve_thinking) {
        int last_user = -1;
        for (int i = int(msgs.size()) - 1; i >= 0; --i) {
            if (msgs[size_t(i)].role == "user") {
                last_user = i;
                break;
            }
        }
        for (int i = 0; i < last_user; ++i) {
            if (msgs[size_t(i)].role == "assistant") msgs[size_t(i)].reasoning_content.clear();
        }
    }
    // Reorder runs of tool messages to match the preceding assistant's
    // tool_calls order (by tool_call_id), leaving unmatched runs untouched.
    {
        std::vector<ChatMessage> reordered;
        reordered.reserve(msgs.size());
        std::unordered_map<std::string, std::pair<int, std::string>> id_index;
        size_t i = 0;
        while (i < msgs.size()) {
            const ChatMessage& m = msgs[i];
            if (m.role == "assistant") {
                id_index.clear();
                int pos = 0;
                for (const auto& tc : m.tool_calls) {
                    ++pos;
                    if (tc.id.empty()) continue;
                    if (id_index.find(tc.id) == id_index.end()) {
                        id_index.emplace(tc.id, std::make_pair(pos, tc.name));
                    }
                }
                reordered.push_back(m);
                ++i;
                continue;
            }
            if (m.role != "tool") {
                reordered.push_back(m);
                ++i;
                continue;
            }
            struct Tmp {
                bool matched = false;
                int pos = 0;
                int off = 0;
                ChatMessage msg;
                std::string name;
            };
            std::vector<Tmp> run;
            bool unresolved = false;
            int off = 0;
            while (i < msgs.size() && msgs[i].role == "tool") {
                Tmp t;
                t.off = off++;
                t.msg = msgs[i];
                auto it = id_index.find(msgs[i].tool_call_id);
                if (msgs[i].tool_call_id.empty() || it == id_index.end()) {
                    unresolved = true;
                } else {
                    t.matched = true;
                    t.pos = it->second.first;
                    t.name = it->second.second;
                }
                run.push_back(std::move(t));
                ++i;
            }
            if (unresolved) {
                for (auto& t : run) reordered.push_back(std::move(t.msg));
            } else {
                std::stable_sort(run.begin(), run.end(), [](const Tmp& a, const Tmp& b) {
                    if (a.pos != b.pos) return a.pos < b.pos;
                    return a.off < b.off;
                });
                for (auto& t : run) reordered.push_back(std::move(t.msg));
            }
        }
        msgs = std::move(reordered);
    }

    // Leading reasoning-effort system message (Qwen4ChatEncoder always inserts
    // the instruction for off/low/high/xhigh).
    {
        ChatMessage sys;
        sys.role = "system";
        const std::string inst = "Reasoning effort is set to " + effective_effort + ".";
        sys.content.push_back({inst, false});
        msgs.insert(msgs.begin(), std::move(sys));
    }
    // Tools attach to the first system message if present, else synthesize one.
    int tools_target = -1;
    if (!tools.empty()) {
        if (!msgs.empty() && msgs[0].role == "system") {
            tools_target = 0;
        } else {
            ChatMessage sys;
            sys.role = "system";
            msgs.insert(msgs.begin(), std::move(sys));
            tools_target = 0;
        }
    }

    struct Seg {
        std::string text;
        bool allow_special = false;
    };
    std::vector<Seg> segs;
    auto sp = [&](const std::string& text) {
        if (!text.empty()) segs.push_back({text, true});
    };
    auto dt = [&](const std::string& text) {
        if (!text.empty()) segs.push_back({text, false});
    };

    auto render_tools_block = [&]() {
        sp("# Tools\n\n"
           "You may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n"
           "<tools>\n");
        for (const Json& t : tools) {
            dt(dump_python_json(t));
            sp("\n");
        }
        sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        sp("<tool_call>\n");
        dt("<function={function-name}>\n"
           "<parameter={parameter-name}>\n"
           "{parameter-value}\n"
           "</parameter>\n"
           "</function>\n");
        sp("</tool_call>");
        if (opts.require_tool_call) {
            sp("\n\nYou must call at least one function listed above to answer the "
               "user query. Do not reply with plain text only.");
        }
    };

    for (size_t mi = 0; mi < msgs.size(); ++mi) {
        const ChatMessage& m = msgs[mi];
        if (m.role == "system") {
            sp("<|im_start|>system\n");
            bool any_content = false;
            for (const auto& c : m.content) {
                if (!c.text.empty()) {
                    any_content = true;
                    if (c.allow_special) sp(c.text); else dt(c.text);
                }
            }
            if (int(mi) == tools_target) {
                if (any_content) sp("\n\n");
                render_tools_block();
            }
            sp("<|im_end|>\n");
        } else if (m.role == "user") {
            sp("<|im_start|>user\n");
            for (const auto& c : m.content) {
                if (c.text.empty()) continue;
                if (c.allow_special) sp(c.text); else dt(c.text);
            }
            sp("<|im_end|>\n");
        } else if (m.role == "tool") {
            sp("<|im_start|>tool\n");
            for (const auto& c : m.content) {
                if (c.text.empty()) continue;
                if (c.allow_special) sp(c.text); else dt(c.text);
            }
            sp(std::string("\n") + kImEndStr + "\n");
        } else {  // assistant
            sp("<|im_start|>assistant\n");
            // Content block: copy and canonicalize outer data-text whitespace.
            std::vector<ChatMessage::Segment> block = m.content;
            for (auto& s : block) {
                if (s.text.empty()) continue;
                if (s.allow_special) break;
                s.text = ascii_lstrip(std::move(s.text));
                if (!s.text.empty()) break;
            }
            for (size_t ri = block.size(); ri > 0; --ri) {
                auto& s = block[ri - 1];
                if (s.text.empty()) continue;
                if (s.allow_special) break;
                s.text = ascii_rstrip(std::move(s.text));
                if (!s.text.empty()) break;
            }
            const std::string reasoning_text = ascii_strip(m.reasoning_content);
            sp(kThinkOpenStr);
            dt(reasoning_text);
            sp(kThinkCloseStr);
            for (const auto& s : block) {
                if (s.text.empty()) continue;
                if (s.allow_special) sp(s.text); else dt(s.text);
            }
            for (const auto& tc : m.tool_calls) {
                std::vector<std::pair<std::string, Json>> pairs;
                std::string perr;
                if (!parse_tool_arguments(tc.arguments_json, pairs, perr)) {
                    err = "assistant tool_call arguments invalid: " + perr;
                    return false;
                }
                std::string body = "<function=" + tc.name + ">\n";
                for (const auto& kv : pairs) {
                    body += "<parameter=" + kv.first + ">\n";
                    body += tool_argument_value_text(kv.second);
                    body += "\n</parameter>\n";
                }
                body += "</function>\n";
                sp(std::string(kToolCallOpenStr) + "\n");
                dt(body);
                sp(kToolCallCloseStr);
            }
            sp(kImEndStr);
            sp("\n");
        }
    }
    if (opts.add_generation_prompt) {
        sp("<|im_start|>assistant\n");
        sp(kThinkOpenStr);
        if (effective_effort == "off") sp(kThinkCloseStr);
    }

    for (const auto& seg : segs) {
        std::vector<uint32_t> ids = impl_->encode_segment(seg.text, seg.allow_special);
        out_ids.insert(out_ids.end(), ids.begin(), ids.end());
    }
    err.clear();
    return true;
}

// ---------------------------------------------------------------------------
// Tool-call markup parser
// ---------------------------------------------------------------------------
bool Tokenizer::parse_tool_call_markup(std::string_view inner_body, size_t call_index,
                                       ToolCallResult& out, std::string& err) {
    // inner_body is the text strictly between <tool_call> and </tool_call>.
    // Canonical Qwen4 markup:
    //   \r?\n<function=NAME>\r?\n BODY </function>\r?\n
    // Accepts CRLF/LF and harmless whitespace around tags/parameters, while
    // rejecting malformed function names (whitespace or tag characters in a
    // name), stray text between tags, and missing/embedded closing tags.
    auto is_ws = [](char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    auto trim = [&](std::string_view s) {
        size_t a = 0, b = s.size();
        while (a < b && is_ws(s[a])) ++a;
        while (b > a && is_ws(s[b - 1])) --b;
        return std::string(s.substr(a, b - a));
    };
    auto valid_ident = [](const std::string& s) {
        if (s.empty()) return false;
        for (char c : s) {
            const unsigned char u = static_cast<unsigned char>(c);
            if (u <= 0x20 || u == 0x7f || c == '<' || c == '>' || c == '=') return false;
        }
        return true;
    };
    constexpr std::string_view kFnOpen = "<function=";
    constexpr std::string_view kFnClose = "</function>";
    constexpr std::string_view kParamOpen = "<parameter=";
    constexpr std::string_view kParamClose = "</parameter>";

    size_t p = 0;
    while (p < inner_body.size() && is_ws(inner_body[p])) ++p;
    if (inner_body.substr(p, kFnOpen.size()) != kFnOpen) {
        err = "tool call missing <function= tag";
        return false;
    }
    p += kFnOpen.size();
    const size_t name_end = inner_body.find('>', p);
    if (name_end == std::string_view::npos) {
        err = "tool call unterminated <function=NAME>";
        return false;
    }
    const std::string name = trim(inner_body.substr(p, name_end - p));
    if (!valid_ident(name)) {
        err = "tool call malformed <function=NAME>";
        return false;
    }
    p = name_end + 1;
    // Locate the closing </function>; only whitespace may follow it.
    size_t fn_close = inner_body.rfind(kFnClose);
    if (fn_close == std::string_view::npos || fn_close < p) {
        err = "tool call missing closing </function>";
        return false;
    }
    {
        size_t tail = fn_close + kFnClose.size();
        while (tail < inner_body.size() && is_ws(inner_body[tail])) ++tail;
        if (tail != inner_body.size()) {
            err = "tool call has trailing text after </function>";
            return false;
        }
    }
    const std::string_view body = inner_body.substr(p, fn_close - p);

    Json args = Json::object();
    size_t scan = 0;
    while (true) {
        while (scan < body.size() && is_ws(body[scan])) ++scan;
        if (scan >= body.size()) break;
        if (body.substr(scan, kParamOpen.size()) != kParamOpen) {
            err = "tool call unexpected text in function body";
            return false;
        }
        scan += kParamOpen.size();
        const size_t gt = body.find('>', scan);
        if (gt == std::string_view::npos) {
            err = "tool call unterminated <parameter=KEY>";
            return false;
        }
        const std::string key = trim(body.substr(scan, gt - scan));
        if (!valid_ident(key)) {
            err = "tool call malformed <parameter=KEY>";
            return false;
        }
        size_t val_start = gt + 1;
        {
            size_t nl = val_start;
            while (nl < body.size() && (body[nl] == ' ' || body[nl] == '\t')) ++nl;
            if (nl + 1 < body.size() && body[nl] == '\r' && body[nl + 1] == '\n') {
                val_start = nl + 2;
            } else if (nl < body.size() && body[nl] == '\n') {
                val_start = nl + 1;
            } else {
                err = "tool call missing newline after <parameter=KEY>";
                return false;
            }
        }
        // Find a </parameter> terminator that sits on its own line boundary
        // (or immediately after the opening delimiter for an empty value) and
        // is followed by whitespace / next parameter / end of function body.
        // A literal "</parameter>" inside an argument value is skipped.
        size_t close = std::string_view::npos;
        size_t search = val_start;
        while (true) {
            const size_t q = body.find(kParamClose, search);
            if (q == std::string_view::npos) break;
            const bool before_ok = (q == val_start) || body[q - 1] == '\n' ||
                                   (body[q - 1] == '\r' && q >= 2 && body[q - 2] == '\n');
            bool after_ok = false;
            if (before_ok) {
                size_t a = q + kParamClose.size();
                while (a < body.size() && (body[a] == ' ' || body[a] == '\t')) ++a;
                after_ok = (a >= body.size()) || body[a] == '\n' || body[a] == '\r' ||
                           body.substr(a, kParamOpen.size()) == kParamOpen;
            }
            if (before_ok && after_ok) {
                close = q;
                break;
            }
            search = q + kParamClose.size();
        }
        if (close == std::string_view::npos) {
            err = "tool call missing </parameter>";
            return false;
        }
        size_t val_end = close;
        if (val_end > val_start && body[val_end - 1] == '\n') {
            --val_end;
            if (val_end > val_start && body[val_end - 1] == '\r') --val_end;
        } else if (val_end > val_start && body[val_end - 1] == '\r') {
            --val_end;
        }
        const std::string value(body.substr(val_start, val_end - val_start));
        Json parsed;
        std::string perr;
        if (parse_json(value, parsed, perr)) {
            args.set(key, std::move(parsed));
        } else {
            args.set(key, Json::str(value));
        }
        scan = close + kParamClose.size();
    }

    out.id = "call_" + std::to_string(call_index);
    out.name = name;
    out.arguments = args;
    out.arguments_json = dump_json(args);
    err.clear();
    return true;
}

// ---------------------------------------------------------------------------
// Streaming response parser
// ---------------------------------------------------------------------------
namespace {
const std::string kThinkOpenMarker = "<" "think" ">";
const std::string kThinkCloseMarker = "</think>";
const std::string kToolCallOpenMarker = "<tool_call>";
const std::string kToolCallCloseMarker = "</tool_call>";
// Raw fragments that must never leak into assistant content.
const std::string kToolFunctionOpenMarker = "<function=";
const std::string kToolParameterOpenMarker = "<parameter=";
const std::string kToolFunctionCloseMarker = "</function>";
const std::string kToolParameterCloseMarker = "</parameter>";

const std::string* kContentForbiddenMarkers[] = {
    &kToolCallOpenMarker,      &kToolFunctionOpenMarker, &kToolParameterOpenMarker,
    &kToolFunctionCloseMarker, &kToolParameterCloseMarker, &kToolCallCloseMarker,
};
constexpr size_t kMaxToolMarkerLen = sizeof("</parameter>") - 1;  // 12

bool is_tool_marker_prefix_suffix(std::string_view s, size_t& len_out) {
    for (const std::string* m : kContentForbiddenMarkers) {
        const size_t maxk = std::min(s.size(), m->size());
        for (size_t k = maxk; k > 0; --k) {
            if (s.substr(s.size() - k) == std::string_view(*m).substr(0, k)) {
                if (k > len_out) len_out = k;
                break;
            }
        }
    }
    return len_out > 0;
}
}  // namespace

AssistantResponseParser::AssistantResponseParser(bool thinking_on, int id_endoftext,
                                                 int id_im_end, int id_think_open,
                                                 int id_think_close, int id_tool_call,
                                                 int id_tool_call_end)
    : state_(thinking_on ? State::Reasoning : State::Content),
      id_endoftext_(id_endoftext),
      id_im_end_(id_im_end),
      id_think_open_(id_think_open),
      id_think_close_(id_think_close),
      id_tool_call_(id_tool_call),
      id_tool_call_end_(id_tool_call_end) {}

AssistantResponseParser::AssistantResponseParser(bool thinking_on)
    : AssistantResponseParser(thinking_on, kIdEndOfText, kIdImEnd, kIdThinkOpen, kIdThinkClose,
                              kIdToolCall, kIdToolCallEnd) {}

void AssistantResponseParser::feed_token(const Tokenizer& tok, uint32_t id,
                                         std::vector<Tokenizer::StreamDelta>& out) {
    if (finished_) return;
    const int iid = int(id);
    if (iid == id_endoftext_ || iid == id_im_end_) {
        return;  // stop token; caller finalizes
    }
    if (iid == id_think_close_) {
        const std::string rem = decoder_.flush();
        if (!rem.empty()) feed_text(rem, out);
        feed_text(kThinkCloseMarker, out);
        return;
    }
    if (iid == id_think_open_) {
        const std::string rem = decoder_.flush();
        if (!rem.empty()) feed_text(rem, out);
        feed_text(kThinkOpenMarker, out);
        return;
    }
    if (iid == id_tool_call_) {
        const std::string rem = decoder_.flush();
        if (!rem.empty()) feed_text(rem, out);
        feed_text(kToolCallOpenMarker, out);
        return;
    }
    if (iid == id_tool_call_end_) {
        const std::string rem = decoder_.flush();
        if (!rem.empty()) feed_text(rem, out);
        feed_text(kToolCallCloseMarker, out);
        return;
    }
    const std::string raw = tok.token_bytes(id);
    if (raw.empty()) return;
    const std::string chunk = decoder_.push_bytes(raw, false);
    if (!chunk.empty()) feed_text(chunk, out);
}

void AssistantResponseParser::feed_text(std::string_view text,
                                        std::vector<Tokenizer::StreamDelta>& out) {
    if (finished_ || text.empty()) return;
    pending_.append(text.data(), text.size());
    process_pending(out);
}

void AssistantResponseParser::process_pending(std::vector<Tokenizer::StreamDelta>& out) {
    if (suppress_rest_) {
        pending_.clear();
        return;
    }
    bool progress = true;
    while (progress) {
        progress = false;
        if (state_ == State::Reasoning) {
            // Ignore a single leading  if the caller passed the prefilled body.
            if (at_start_) {
                if (pending_.empty()) return;
                if (pending_.size() < kThinkOpenMarker.size() &&
                    kThinkOpenMarker.compare(0, pending_.size(), pending_) == 0) {
                    return;  // wait to see whether it is 
                }
                if (pending_.compare(0, kThinkOpenMarker.size(), kThinkOpenMarker) == 0) {
                    pending_.erase(0, kThinkOpenMarker.size());
                    at_start_ = false;
                    progress = true;
                    continue;
                }
                at_start_ = false;
            }
            const size_t pos_close = pending_.find(kThinkCloseMarker);
            // Some Qwen4 tool-loop samples emit a tool-call block without
            // closing thinking first (observed: 10.7K-token reasoning spiral
            // ending in a valid <tool_call>...</tool_call> without a closing
            // think tag). Tool-call syntax is reserved; honor the block instead of
            // silently emitting it as reasoning text and losing the call.
            const size_t pos_tool =
                tool_calls_disabled_ ? std::string::npos
                                     : pending_.find(kToolCallOpenMarker);
            const bool tool_first =
                pos_tool != std::string::npos &&
                (pos_close == std::string::npos || pos_tool < pos_close);
            const size_t pos = tool_first ? pos_tool : pos_close;
            if (pos != std::string::npos) {
                if (pos > 0) {
                    Tokenizer::StreamDelta d;
                    d.reasoning = pending_.substr(0, pos);
                    out.push_back(std::move(d));
                }
                if (tool_first) {
                    // Leave the opener in pending_; Content state consumes it
                    // via ToolCallProbe/ToolCall through the normal path.
                    pending_.erase(0, pos);
                    state_ = State::Content;
                    at_content_start_ = false;
                } else {
                    pending_.erase(0, pos + kThinkCloseMarker.size());
                    state_ = State::Content;
                    saw_think_close_ = true;
                }
                progress = true;
                continue;
            }
            const size_t hold =
                std::max(kThinkCloseMarker.size(), kToolCallOpenMarker.size()) - 1;
            if (pending_.size() > hold) {
                const size_t emit = utf8_safe_cut(pending_, pending_.size() - hold);
                if (emit > 0) {
                    Tokenizer::StreamDelta d;
                    d.reasoning = pending_.substr(0, emit);
                    out.push_back(std::move(d));
                    pending_.erase(0, emit);
                }
            }
        } else if (state_ == State::Content) {
            // Tolerate a prefilled  at the start of an effort=off body.
            if (at_content_start_) {
                if (pending_.empty()) return;
                if (pending_.size() < kThinkCloseMarker.size() &&
                    kThinkCloseMarker.compare(0, pending_.size(), pending_) == 0) {
                    return;
                }
                if (pending_.compare(0, kThinkCloseMarker.size(), kThinkCloseMarker) == 0) {
                    pending_.erase(0, kThinkCloseMarker.size());
                    at_content_start_ = false;
                    progress = true;
                    continue;
                }
                at_content_start_ = false;
            }
            if (tool_calls_disabled_) {
                // No tools / tool_choice="none": all marker text is ordinary
                // content and passes through intact.
                if (pending_.empty()) return;
                Tokenizer::StreamDelta d;
                d.content = pending_;
                out.push_back(std::move(d));
                pending_.clear();
                return;
            }
            // Find the earliest complete tool-call markup marker (opener or
            // any stray raw fragment). Content before it is safe to emit.
            size_t best_pos = std::string::npos;
            const std::string* best_marker = nullptr;
            bool best_open = false;
            for (const std::string* m : kContentForbiddenMarkers) {
                const size_t pos = pending_.find(*m);
                if (pos != std::string::npos &&
                    (pos < best_pos || (pos == best_pos && best_marker != nullptr &&
                                        m->size() > best_marker->size()))) {
                    best_pos = pos;
                    best_marker = m;
                    best_open = (m == &kToolCallOpenMarker);
                }
            }
            if (best_marker != nullptr) {
                if (best_pos > 0) {
                    Tokenizer::StreamDelta d;
                    d.content = pending_.substr(0, best_pos);
                    out.push_back(std::move(d));
                }
                const size_t mlen = best_marker->size();
                pending_.erase(0, best_pos + mlen);
                if (best_open) {
                    // Buffer briefly to decide whether this is a genuine tool
                    // call body (<function=...) or a literal mention in prose.
                    state_ = State::ToolCallProbe;
                    tool_buf_.clear();
                    progress = true;
                    continue;
                }
                // Stray <function=/<parameter=/closing tag outside a real
                // <tool_call> attempt: redact only the marker substring and
                // keep emitting the remainder of the response normally.
                progress = true;
                continue;
            }
            // Hold back enough trailing bytes to recognize any split marker.
            const size_t hold = kMaxToolMarkerLen - 1;
            if (pending_.size() > hold) {
                const size_t emit = utf8_safe_cut(pending_, pending_.size() - hold);
                if (emit > 0) {
                    Tokenizer::StreamDelta d;
                    d.content = pending_.substr(0, emit);
                    out.push_back(std::move(d));
                    pending_.erase(0, emit);
                }
            }
        } else if (state_ == State::ToolCallProbe) {
            // After <tool_call>, wait until we can tell whether the body is a
            // real function call (optional whitespace then "<function=") or
            // literal prose. Whitespace/prefix-only tails wait for more input
            // (and are dropped as an incomplete call at finish).
            auto is_ws = [](char c) {
                return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' ||
                       c == '\f';
            };
            size_t i = 0;
            while (i < pending_.size() && is_ws(pending_[i])) ++i;
            if (i >= pending_.size()) return;  // only whitespace so far
            if (pending_[i] != '<') {
                state_ = State::Content;
                progress = true;
                continue;
            }
            const std::string_view rest(pending_.data() + i, pending_.size() - i);
            constexpr std::string_view kFn = "<function=";
            if (rest.size() >= kFn.size()) {
                if (rest.substr(0, kFn.size()) == kFn) {
                    state_ = State::ToolCall;
                } else {
                    state_ = State::Content;
                }
                progress = true;
                continue;
            }
            if (kFn.compare(0, rest.size(), rest) == 0) return;  // partial <function=
            state_ = State::Content;
            progress = true;
            continue;
        } else {  // ToolCall
            const size_t pos = pending_.find(kToolCallCloseMarker);
            if (pos != std::string::npos) {
                tool_buf_.append(pending_.substr(0, pos));
                pending_.erase(0, pos + kToolCallCloseMarker.size());
                if (tool_calls_disabled_) {
                    // tool_choice="none": silently discard the block.
                    tool_buf_.clear();
                    state_ = State::Content;
                    at_content_start_ = false;
                    progress = true;
                    continue;
                }
                Tokenizer::ToolCallResult tc;
                std::string perr;
                bool ok = Tokenizer::parse_tool_call_markup(tool_buf_, size_t(tool_call_index_),
                                                            tc, perr);
                if (ok && validate_tool_names_) {
                    bool allowed = false;
                    for (const auto& n : allowed_tool_names_) {
                        if (n == tc.name) {
                            allowed = true;
                            break;
                        }
                    }
                    if (!allowed) {
                        ok = false;
                        perr = "tool call function not declared in request tools: " + tc.name;
                    }
                }
                if (ok) {
                    ++tool_call_index_;
                    saw_tool_call_ = true;
                    Tokenizer::StreamDelta d;
                    d.tool_calls.push_back(std::move(tc));
                    out.push_back(std::move(d));
                } else {
                    malformed_tool_call_ = true;
                    if (error_.empty()) error_ = perr;
                    if (!strict_tool_calls_) {
                        // Malformed markup fallback (legacy behavior): emit it
                        // literally so text is never silently lost. In strict
                        // mode suppress it so the caller can retry cleanly.
                        Tokenizer::StreamDelta d;
                        d.content = kToolCallOpenMarker + tool_buf_ + kToolCallCloseMarker;
                        out.push_back(std::move(d));
                    }
                }
                tool_buf_.clear();
                state_ = State::Content;
                at_content_start_ = false;
                progress = true;
                continue;
            }
            const size_t hold = kToolCallCloseMarker.size() - 1;
            if (pending_.size() > hold) {
                const size_t emit = pending_.size() - hold;
                tool_buf_.append(pending_.substr(0, emit));
                pending_.erase(0, emit);
            }
        }
    }
}

void AssistantResponseParser::finish(std::vector<Tokenizer::StreamDelta>& out) {
    if (finished_) return;
    const std::string rem = decoder_.flush();
    if (!rem.empty()) pending_.append(rem);
    process_pending(out);
    finished_ = true;
    if (state_ == State::Reasoning) {
        if (at_start_ && !pending_.empty() &&
            pending_.compare(0, kThinkOpenMarker.size(), kThinkOpenMarker) == 0) {
            pending_.erase(0, kThinkOpenMarker.size());
        }
        if (!pending_.empty()) {
            Tokenizer::StreamDelta d;
            d.reasoning = pending_;
            out.push_back(std::move(d));
        }
        pending_.clear();
    } else if (state_ == State::Content) {
        if (at_content_start_ && !pending_.empty() &&
            pending_.compare(0, kThinkCloseMarker.size(), kThinkCloseMarker) == 0) {
            pending_.erase(0, kThinkCloseMarker.size());
        }
        // Drop any trailing partial tool-call marker (e.g. "<tool_ca"); the
        // generation ended before it could resolve into text or a tool call.
        // With tool parsing disabled, marker text is ordinary content.
        if (!tool_calls_disabled_) {
            size_t prefix_len = 0;
            if (is_tool_marker_prefix_suffix(pending_, prefix_len) && prefix_len > 0) {
                pending_.erase(pending_.size() - prefix_len);
                incomplete_tool_call_ = true;
            }
        }
        if (!pending_.empty() && !suppress_rest_) {
            Tokenizer::StreamDelta d;
            d.content = pending_;
            out.push_back(std::move(d));
        }
        pending_.clear();
    } else {  // unfinished tool call at end of generation
        incomplete_tool_call_ = true;
        pending_.clear();
        tool_buf_.clear();
        if (!tool_calls_disabled_) {
            malformed_tool_call_ = true;
            if (error_.empty()) error_ = "unterminated <tool_call> block at end of generation";
        }
        // Incomplete tool-call markup is always dropped, never emitted into
        // content (even in legacy non-strict mode).
    }
}

Tokenizer::AssistantResponse AssistantResponseParser::parse_full(
    const Tokenizer& tok, const std::vector<uint32_t>& ids, bool thinking_on) {
    AssistantResponseParser parser(thinking_on, tok.id_endoftext(), tok.id_im_end(),
                                   tok.id_think_open(), tok.id_think_close(),
                                   tok.id_tool_call(), tok.id_tool_call_end());
    std::vector<Tokenizer::StreamDelta> deltas;
    for (uint32_t id : ids) {
        const int iid = int(id);
        if (iid == tok.id_im_end() || iid == tok.id_endoftext()) break;
        parser.feed_token(tok, id, deltas);
    }
    parser.finish(deltas);
    Tokenizer::AssistantResponse res;
    for (const auto& d : deltas) {
        res.reasoning += d.reasoning;
        res.content += d.content;
        for (const auto& tc : d.tool_calls) res.tool_calls.push_back(tc);
    }
    return res;
}

Tokenizer::AssistantResponse AssistantResponseParser::parse_full_text(
    const Tokenizer& tok, std::string_view text, bool thinking_on) {
    AssistantResponseParser parser(thinking_on, tok.id_endoftext(), tok.id_im_end(),
                                   tok.id_think_open(), tok.id_think_close(),
                                   tok.id_tool_call(), tok.id_tool_call_end());
    std::vector<Tokenizer::StreamDelta> deltas;
    parser.feed_text(text, deltas);
    parser.finish(deltas);
    Tokenizer::AssistantResponse res;
    for (const auto& d : deltas) {
        res.reasoning += d.reasoning;
        res.content += d.content;
        for (const auto& tc : d.tool_calls) res.tool_calls.push_back(tc);
    }
    return res;
}

}  // namespace q4::server
