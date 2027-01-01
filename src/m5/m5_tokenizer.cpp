// Mistral 5 Nano (NemoChonk) tokenizer, chat template renderer, streaming
// detokenizer and [THINK]/[TOOL_CALLS] output parser.
//
// The pre-tokenizer and Unicode tables follow the GGUF tekken-num3
// pre-tokenizer specification; see m5_tokenizer_unicode.inc for the
// Unicode table data (Unicode Consortium derived).

#include "m5/m5_tokenizer.h"

#include "m5/m5_vision.h"  // kM5TokenImg / kM5TokenImgBreak / kM5TokenImgEnd

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace m5 {
namespace {

#include "m5_tokenizer_unicode.inc"

// ---------------------------------------------------------------------------
// Small byte helpers
// ---------------------------------------------------------------------------

inline bool is_utf8_ws_byte(uint8_t b) {
    // ECMAScript/Python bytes \s: [ \t\n\r\f\v]
    return b == 0x09 || b == 0x0A || b == 0x0B || b == 0x0C || b == 0x0D || b == 0x20;
}

inline bool is_letter_class(uint8_t b) {
    return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z') || b == 0xD2 || b == 0xD6 ||
           b == 0xD7;
}
inline bool is_mark_class(uint8_t b) { return b == 0xD4; }
inline bool is_LM(uint8_t b) { return is_letter_class(b) || is_mark_class(b); }
inline bool is_number_class(uint8_t b) { return (b >= '0' && b <= '9') || b == 0xD1; }
inline bool is_upish(uint8_t b) { return is_LM(b) && !(b >= 'a' && b <= 'z'); }
inline bool is_lowish(uint8_t b) { return is_LM(b) && !(b >= 'A' && b <= 'Z'); }
inline bool is_not_LN(uint8_t b) {
    return b != '\r' && b != '\n' && !is_letter_class(b) && !is_number_class(b);
}
inline bool is_not_LN_space(uint8_t b) {
    return !is_utf8_ws_byte(b) && !is_letter_class(b) && !is_number_class(b);
}

uint16_t unicode_flags(uint32_t cp) {
    // Largest entry whose start <= cp (the table has a sentinel at 0x110000).
    constexpr size_t n = sizeof(kM5UnicodeRangesFlags) / sizeof(kM5UnicodeRangesFlags[0]);
    size_t lo = 0, hi = n;
    while (lo + 1 < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (kM5UnicodeRangesFlags[mid].start <= cp) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    uint16_t flags = kM5UnicodeRangesFlags[lo].flags;
    constexpr size_t nw = sizeof(kM5UnicodeWhitespace) / sizeof(kM5UnicodeWhitespace[0]);
    if (std::binary_search(kM5UnicodeWhitespace, kM5UnicodeWhitespace + nw, cp)) {
        flags |= 0x0100;  // unicode_cpt_flags::WHITESPACE
    }
    return flags;
}

uint8_t collapse_codepoint(uint32_t cp) {
    if (cp < 128) return static_cast<uint8_t>(cp);
    const uint16_t f = unicode_flags(cp);
    if (f & 0x0100) return 0x0B;
    switch (f & 0x06FF) {  // MASK_CATEGORIES | LOWERCASE | UPPERCASE
        case 0x0002: return 0xD1;  // NUMBER
        case 0x0004: return 0xD2;  // LETTER
        case 0x0020: return 0xD3;  // PUNCTUATION
        case 0x0010: return 0xD4;  // ACCENT_MARK
        case 0x0040: return 0xD5;  // SYMBOL
        case 0x0404: return 0xD6;  // LETTER | UPPERCASE
        case 0x0204: return 0xD7;  // LETTER | LOWERCASE
        default: return 0xD0;
    }
}

// Decodes one UTF-8 codepoint. Invalid sequences consume one byte and yield
// U+FFFD. The tokenizer input is normally valid UTF-8.
size_t utf8_decode_one(const char* p, size_t avail, uint32_t& cp) {
    const uint8_t b0 = static_cast<uint8_t>(p[0]);
    if (b0 < 0x80) {
        cp = b0;
        return 1;
    }
    auto cont = [&](size_t k) {
        return k < avail && (static_cast<uint8_t>(p[k]) & 0xC0) == 0x80;
    };
    if ((b0 & 0xE0) == 0xC0 && b0 >= 0xC2) {
        if (cont(1)) {
            cp = ((uint32_t(b0) & 0x1F) << 6) | (uint32_t(static_cast<uint8_t>(p[1])) & 0x3F);
            return 2;
        }
    } else if ((b0 & 0xF0) == 0xE0) {
        if (cont(1) && cont(2)) {
            uint32_t v = ((uint32_t(b0) & 0x0F) << 12) |
                         ((uint32_t(static_cast<uint8_t>(p[1])) & 0x3F) << 6) |
                         (uint32_t(static_cast<uint8_t>(p[2])) & 0x3F);
            if (v >= 0x800 && !(v >= 0xD800 && v <= 0xDFFF)) {
                cp = v;
                return 3;
            }
        }
    } else if ((b0 & 0xF8) == 0xF0 && b0 <= 0xF4) {
        if (cont(1) && cont(2) && cont(3)) {
            uint32_t v = ((uint32_t(b0) & 0x07) << 18) |
                         ((uint32_t(static_cast<uint8_t>(p[1])) & 0x3F) << 12) |
                         ((uint32_t(static_cast<uint8_t>(p[2])) & 0x3F) << 6) |
                         (uint32_t(static_cast<uint8_t>(p[3])) & 0x3F);
            if (v >= 0x10000 && v <= 0x10FFFF) {
                cp = v;
                return 4;
            }
        }
    }
    cp = 0xFFFD;
    return 1;
}

void utf8_encode_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7F) {
        out.push_back(char(cp));
    } else if (cp <= 0x7FF) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0xFFFF) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp <= 0x10FFFF) {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.append("\xEF\xBF\xBD");
    }
}

// GPT-2 byte <-> unicode-codepoint mapping. Byte b is represented by the
// UTF-8 encoding of codepoint cp; reverse maps cp back to b.
struct Gpt2ByteMap {
    std::array<std::string, 256> b2u;
    std::array<int16_t, 512> u2b;
    Gpt2ByteMap() {
        u2b.fill(-1);
        bool in_bs[256] = {};
        for (int b = 0x21; b <= 0x7E; ++b) in_bs[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) in_bs[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) in_bs[b] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = in_bs[b] ? uint32_t(b) : uint32_t(256 + n++);
            utf8_encode_cp(b2u[b], cp);
            if (cp < u2b.size()) u2b[cp] = int16_t(b);
        }
    }
};

const Gpt2ByteMap& gpt2_map() {
    static const Gpt2ByteMap m;
    return m;
}

// ---------------------------------------------------------------------------
// Collapsed tekken-num3 pre-tokenizer
//
// Exact byte-level equivalent of the GGUF tekken-num3 pre-tokenizer
// regex applied to the collapsed representation. At each position we return
// the end offset of the leftmost-first regex match (or pos+1 as a safe
// fallback). Equivalent to Python's re on the same byte string:
//   notLN? ((?=LM)[^a-z])* ((?=LM)[^A-Z])+
// | notLN? ((?=LM)[^a-z])+ ((?=LM)[^A-Z])*
// | N{1,3}(?=(?:N{3})*(?!N)) | N{1,2}
// | " ?" [^\sLN]+ [\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// ---------------------------------------------------------------------------

size_t alt1_body(const uint8_t* c, size_t s, size_t n) {
    size_t u = s;
    while (u < n && is_upish(c[u])) ++u;
    if (u < n && is_lowish(c[u])) {
        size_t e = u;
        while (e < n && is_lowish(c[e])) ++e;
        return e;
    }
    if (u > s) {
        size_t t = u;
        while (t > s) {
            --t;
            if (is_lowish(c[t])) {
                size_t e = t;
                while (e < n && is_lowish(c[e])) ++e;
                return e;
            }
        }
    }
    return 0;
}

size_t alt2_body(const uint8_t* c, size_t s, size_t n) {
    if (s >= n || !is_upish(c[s])) return 0;
    size_t u = s;
    while (u < n && is_upish(c[u])) ++u;
    size_t e = u;
    while (e < n && is_lowish(c[e])) ++e;
    return e;
}

size_t regex_match_at(const uint8_t* c, size_t pos, size_t n) {
    const uint8_t b0 = c[pos];
    if (is_not_LN(b0) && pos + 1 < n) {
        size_t e = alt1_body(c, pos + 1, n);
        if (e) return e;
    }
    {
        size_t e = alt1_body(c, pos, n);
        if (e) return e;
    }
    if (is_not_LN(b0) && pos + 1 < n) {
        size_t e = alt2_body(c, pos + 1, n);
        if (e) return e;
    }
    {
        size_t e = alt2_body(c, pos, n);
        if (e) return e;
    }
    if (is_number_class(b0)) {
        size_t len = 0;
        while (pos + len < n && is_number_class(c[pos + len])) ++len;
        size_t k = len % 3;
        if (k == 0) k = 3;
        if (k <= len) return pos + k;
        if (len >= 2) return pos + 2;
        return pos + 1;
    }
    if (b0 == ' ' && pos + 1 < n && is_not_LN_space(c[pos + 1])) {
        size_t e = pos + 1;
        while (e < n && is_not_LN_space(c[e])) ++e;
        while (e < n && (c[e] == '\r' || c[e] == '\n' || c[e] == '/')) ++e;
        return e;
    }
    if (b0 != ' ' && is_not_LN_space(b0)) {
        size_t e = pos;
        while (e < n && is_not_LN_space(c[e])) ++e;
        while (e < n && (c[e] == '\r' || c[e] == '\n' || c[e] == '/')) ++e;
        return e;
    }
    if (is_utf8_ws_byte(b0)) {
        size_t we = pos;
        while (we < n && is_utf8_ws_byte(c[we])) ++we;
        size_t last_crlf = SIZE_MAX;
        for (size_t i = pos; i < we; ++i) {
            if (c[i] == '\r' || c[i] == '\n') last_crlf = i;
        }
        if (last_crlf != SIZE_MAX) return last_crlf + 1;
        if (we == n) return we;
        if (we - pos >= 2) return we - 1;
        return we;
    }
    return pos + 1;
}

// ---------------------------------------------------------------------------
// GGUF metadata reader (streams the KV block; never reads tensor payloads)
// ---------------------------------------------------------------------------

class GgufReader {
public:
    explicit GgufReader(FILE* f) : f_(f) {}

    bool ok = true;
    std::string err;

    bool fail(const std::string& msg) {
        if (ok) {
            ok = false;
            err = msg;
        }
        return false;
    }

    bool read(void* dst, size_t n) {
        if (!ok) return false;
        if (n == 0) return true;
        if (std::fread(dst, 1, n, f_) != n) return fail("unexpected end of GGUF metadata");
        return true;
    }
    bool read_u32(uint32_t& v) {
        uint8_t b[4];
        if (!read(b, 4)) return false;
        v = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) |
            (uint32_t(b[3]) << 24);
        return true;
    }
    bool read_u64(uint64_t& v) {
        uint32_t lo = 0, hi = 0;
        if (!read_u32(lo) || !read_u32(hi)) return false;
        v = uint64_t(lo) | (uint64_t(hi) << 32);
        return true;
    }
    bool skip_bytes(uint64_t n) {
        if (!ok) return false;
        if (n > uint64_t(std::numeric_limits<off_t>::max())) return fail("GGUF skip too large");
        if (n == 0) return true;
        if (::fseeko(f_, off_t(n), SEEK_CUR) != 0) return fail("cannot seek in GGUF file");
        return true;
    }
    bool read_string(std::string& out) {
        uint64_t n = 0;
        if (!read_u64(n)) return false;
        if (n > (1ull << 28)) return fail("GGUF string too large");
        out.resize(size_t(n));
        if (n && !read(&out[0], size_t(n))) return false;
        return true;
    }
    bool append_string(std::string& blob, std::vector<uint32_t>& offs) {
        uint64_t n = 0;
        if (!read_u64(n)) return false;
        if (n > (1ull << 28) || uint64_t(blob.size()) + n > 0xFFFFFFFFull)
            return fail("GGUF string array too large");
        offs.push_back(uint32_t(blob.size()));
        const size_t old = blob.size();
        blob.resize(old + size_t(n));
        if (n && !read(&blob[old], size_t(n))) return false;
        return true;
    }
    bool skip_array(uint32_t elem_type, uint64_t count, int depth) {
        if (depth > 16) return fail("GGUF array nesting too deep");
        if (count > 100000000ull) return fail("GGUF array too large");
        size_t scalar = 0;
        switch (elem_type) {
            case 0: case 1: case 7: scalar = 1; break;
            case 2: case 3: scalar = 2; break;
            case 4: case 5: case 6: scalar = 4; break;
            case 10: case 11: case 12: scalar = 8; break;
            default: break;
        }
        if (scalar) {
            if (count > std::numeric_limits<uint64_t>::max() / scalar)
                return fail("GGUF array byte size overflow");
            return skip_bytes(count * scalar);
        }
        if (elem_type == 8) {
            for (uint64_t i = 0; i < count; ++i) {
                uint64_t n = 0;
                if (!read_u64(n)) return false;
                if (n > (1ull << 28)) return fail("GGUF string too large");
                if (!skip_bytes(n)) return false;
            }
            return true;
        }
        if (elem_type == 9) {
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_value(9, depth + 1)) return false;
            }
            return true;
        }
        return fail("unsupported GGUF array element type " + std::to_string(elem_type));
    }
    bool skip_value(uint32_t type, int depth = 0) {
        size_t scalar = 0;
        switch (type) {
            case 0: case 1: case 7: scalar = 1; break;
            case 2: case 3: scalar = 2; break;
            case 4: case 5: case 6: scalar = 4; break;
            case 8: {
                uint64_t n = 0;
                if (!read_u64(n)) return false;
                if (n > (1ull << 28)) return fail("GGUF string too large");
                return skip_bytes(n);
            }
            case 9: {
                uint32_t et = 0;
                uint64_t count = 0;
                if (!read_u32(et) || !read_u64(count)) return false;
                return skip_array(et, count, depth + 1);
            }
            case 10: case 11: case 12: scalar = 8; break;
            default: return fail("unsupported GGUF value type " + std::to_string(type));
        }
        return skip_bytes(scalar);
    }
    bool read_scalar_int(uint32_t type, int64_t& out) {
        switch (type) {
            case 0: {
                uint8_t v;
                if (!read(&v, 1)) return false;
                out = v;
                return true;
            }
            case 1: {
                int8_t v;
                if (!read(&v, 1)) return false;
                out = v;
                return true;
            }
            case 2: {
                uint8_t b[2];
                if (!read(b, 2)) return false;
                out = uint16_t(b[0]) | (uint16_t(b[1]) << 8);
                return true;
            }
            case 3: {
                uint8_t b[2];
                if (!read(b, 2)) return false;
                out = int16_t(uint16_t(b[0]) | (uint16_t(b[1]) << 8));
                return true;
            }
            case 4: {
                uint32_t v;
                if (!read_u32(v)) return false;
                out = v;
                return true;
            }
            case 5: {
                uint32_t v;
                if (!read_u32(v)) return false;
                out = int32_t(v);
                return true;
            }
            case 7: {
                uint8_t v;
                if (!read(&v, 1)) return false;
                out = v ? 1 : 0;
                return true;
            }
            case 10: {
                uint64_t v;
                if (!read_u64(v)) return false;
                if (v > uint64_t(std::numeric_limits<int64_t>::max())) {
                    out = std::numeric_limits<int64_t>::max();
                } else {
                    out = int64_t(v);
                }
                return true;
            }
            case 11: {
                uint64_t v;
                if (!read_u64(v)) return false;
                out = int64_t(v);
                return true;
            }
            default:
                return fail("unexpected GGUF scalar type " + std::to_string(type));
        }
    }
    bool read_string_array(std::string& blob, std::vector<uint32_t>& offs,
                           uint64_t max_count) {
        uint32_t et = 0;
        uint64_t cnt = 0;
        if (!read_u32(et) || !read_u64(cnt)) return false;
        if (et != 8) return fail("expected GGUF string array");
        if (cnt == 0 || cnt > max_count) return fail("invalid GGUF string array count");
        blob.clear();
        offs.clear();
        offs.reserve(size_t(cnt) + 1);
        // Reserve typical size to avoid repeated blob reallocations.
        blob.reserve(size_t(std::min<uint64_t>(cnt * 16ull, 64ull << 20)));
        for (uint64_t i = 0; i < cnt; ++i) {
            if (!append_string(blob, offs)) return false;
        }
        if (blob.size() > 0xFFFFFFFFull) return fail("GGUF string array exceeds 4 GiB");
        offs.push_back(uint32_t(blob.size()));
        return true;
    }

private:
    FILE* f_;
};

// ---------------------------------------------------------------------------
// Tokenizer implementation
// ---------------------------------------------------------------------------

struct MergeRule {
    uint32_t rank = 0;
    uint32_t result = 0;
};

struct SpecialToken {
    uint32_t id = 0;
    uint32_t off = 0;
    uint32_t len = 0;
};

struct SpecialTrieNode {
    int32_t first_child = -1;
    int32_t next_sibling = -1;
    uint32_t token_id = 0xFFFFFFFFu;
    uint8_t byte = 0;
};

struct HeapEntry {
    uint32_t rank;
    uint32_t left;
    uint32_t right;
    uint32_t sym_left;
    uint32_t sym_right;
    uint32_t result;
};

struct HeapEntryCmp {
    bool operator()(const HeapEntry& a, const HeapEntry& b) const {
        if (a.rank != b.rank) return a.rank > b.rank;
        return a.left > b.left;
    }
};

struct BpeWorkspace {
    std::string enc;
    std::vector<uint32_t> syms;
    std::vector<int32_t> prev;
    std::vector<int32_t> next;
    std::vector<uint8_t> alive;
    std::vector<HeapEntry> heap;
    std::vector<uint8_t> col;
    std::vector<size_t> byte_off;
};

bool json_truthy(const q4::server::Json& v) {
    switch (v.type) {
        case q4::server::Json::Type::Null: return false;
        case q4::server::Json::Type::Bool: return v.b;
        case q4::server::Json::Type::Int: return v.i != 0;
        case q4::server::Json::Type::Double: return v.d != 0.0;
        case q4::server::Json::Type::String: return !v.s.empty();
        case q4::server::Json::Type::Array: return !v.arr.empty();
        case q4::server::Json::Type::Object: return !v.obj.empty();
    }
    return false;
}

}  // namespace

struct M5TekkenTokenizer::Impl {
    std::string token_blob;
    std::vector<uint32_t> tok_off;  // N+1 offsets into token_blob
    std::vector<int32_t> tok_type;
    std::unordered_map<std::string_view, uint32_t> voc;

    std::vector<SpecialToken> specials;  // length-descending
    std::vector<SpecialTrieNode> trie;
    bool specials_simple = true;

    std::unordered_map<uint64_t, MergeRule> merge_rule;
    std::array<uint32_t, 256> byte_token_id;

    uint32_t bos_id = 1;
    uint32_t eos_id = 2;
    uint32_t pad_id = 11;
    std::string chat_template;
    std::string eos_text = "</s>";
    bool loaded = false;

    Impl() { byte_token_id.fill(0xFFFFFFFFu); }

    size_t ntokens() const { return tok_off.empty() ? 0 : tok_off.size() - 1; }
    std::string_view tok_sv(uint32_t id) const {
        return std::string_view(token_blob.data() + tok_off[id], tok_off[id + 1] - tok_off[id]);
    }
    bool is_normal(uint32_t id) const { return id < ntokens() && tok_type[id] == 1; }
    bool is_special_id(uint32_t id) const { return id < ntokens() && tok_type[id] != 1; }
    bool special_allowed(uint32_t id, bool parse_special,
                         bool parse_image_special) const {
        if (!parse_image_special &&
            (id == kM5TokenImg || id == kM5TokenImgBreak || id == kM5TokenImgEnd))
            return false;
        if (parse_special) return true;
        const int32_t t = tok_type[id];
        // CONTROL (3) and UNKNOWN (2) tokens are skipped
        // special-token partition rules when parse_special == false.
        return !(t == 2 || t == 3);
    }
    bool skip_id(uint32_t id) const {
        return id == 0 || id == bos_id || id == eos_id || id == pad_id;
    }

    bool load(const std::string& path, std::string& err);

    void build_vocab() {
        const size_t n = ntokens();
        voc.max_load_factor(0.7f);
        voc.reserve(n * 2);
        for (uint32_t i = 0; i < n; ++i) {
            voc.emplace(tok_sv(i), i);
        }
        const Gpt2ByteMap& gm = gpt2_map();
        byte_token_id.fill(0xFFFFFFFFu);
        for (int b = 0; b < 256; ++b) {
            auto it = voc.find(std::string_view(gm.b2u[b]));
            if (it != voc.end()) byte_token_id[b] = it->second;
        }
    }

    void build_merges(std::string& merge_blob, std::vector<uint32_t>& merge_off) {
        merge_rule.max_load_factor(0.7f);
        merge_rule.reserve(merge_off.size() * 2);
        std::string tmp;
        const size_t nm = merge_off.empty() ? 0 : merge_off.size() - 1;
        for (size_t i = 0; i < nm; ++i) {
            std::string_view m(merge_blob.data() + merge_off[i], merge_off[i + 1] - merge_off[i]);
            const size_t sp = m.find(' ');
            if (sp == std::string_view::npos) continue;
            const std::string_view left = m.substr(0, sp);
            const std::string_view right = m.substr(sp + 1);
            auto il = voc.find(left);
            auto ir = voc.find(right);
            if (il == voc.end() || ir == voc.end()) continue;
            tmp.clear();
            tmp.reserve(left.size() + right.size());
            tmp.append(left.data(), left.size());
            tmp.append(right.data(), right.size());
            auto ires = voc.find(std::string_view(tmp));
            if (ires == voc.end()) continue;
            const uint64_t key = (uint64_t(il->second) << 32) | uint64_t(ir->second);
            merge_rule.emplace(key, MergeRule{uint32_t(i), ires->second});
        }
    }

    void build_specials() {
        specials.clear();
        const size_t n = ntokens();
        for (uint32_t i = 0; i < n; ++i) {
            if (tok_type[i] != 1) {
                specials.push_back(SpecialToken{i, tok_off[i], tok_off[i + 1] - tok_off[i]});
            }
        }
        std::sort(specials.begin(), specials.end(), [](const SpecialToken& a, const SpecialToken& b) {
            if (a.len != b.len) return a.len > b.len;
            return a.id < b.id;
        });
        // Determine whether occurrences of different special tokens can overlap
        // or contain each other. In that rare case we use the exact
        // special-token-priority splitting; otherwise a single left-to-right
        // trie pass is equivalent and much faster.
        specials_simple = true;
        const size_t ns = specials.size();
        for (size_t i = 0; i < ns && specials_simple; ++i) {
            const std::string_view a = tok_sv(specials[i].id);
            for (size_t j = i + 1; j < ns; ++j) {
                const std::string_view b = tok_sv(specials[j].id);
                if (a.find(b) != std::string_view::npos ||
                    b.find(a) != std::string_view::npos) {
                    specials_simple = false;
                    break;
                }
                const size_t mk = std::min(a.size(), b.size());
                for (size_t k = 1; k < mk; ++k) {
                    if (a.compare(a.size() - k, k, b, 0, k) == 0 ||
                        b.compare(b.size() - k, k, a, 0, k) == 0) {
                        specials_simple = false;
                        break;
                    }
                }
                if (!specials_simple) break;
            }
        }
        trie.clear();
        trie.push_back(SpecialTrieNode{});
        for (const auto& sp : specials) {
            const std::string_view s = tok_sv(sp.id);
            int32_t node = 0;
            for (unsigned char b : s) {
                int32_t child = -1;
                for (int32_t c = trie[node].first_child; c != -1; c = trie[c].next_sibling) {
                    if (trie[c].byte == b) {
                        child = c;
                        break;
                    }
                }
                if (child < 0) {
                    SpecialTrieNode nd;
                    nd.byte = b;
                    nd.next_sibling = trie[node].first_child;
                    child = int32_t(trie.size());
                    trie.push_back(nd);
                    trie[node].first_child = child;
                }
                node = child;
            }
            trie[node].token_id = sp.id;
        }
    }

    // Appends token ids for a raw (non-special) text fragment using the
    // collapsed tekken-num3 pre-tokenizer + GPT-2 BPE.
    void tokenize_raw(std::string_view text, BpeWorkspace& ws, std::vector<uint32_t>& out) const {
        if (text.empty()) return;
        const size_t nb = text.size();
        ws.col.clear();
        ws.byte_off.clear();
        ws.col.reserve(nb);
        ws.byte_off.reserve(nb + 1);
        size_t i = 0;
        while (i < nb) {
            ws.byte_off.push_back(i);
            uint32_t cp = 0;
            const size_t len = utf8_decode_one(text.data() + i, nb - i, cp);
            ws.col.push_back(collapse_codepoint(cp));
            i += len;
        }
        ws.byte_off.push_back(nb);
        const size_t n = ws.col.size();
        const uint8_t* c = ws.col.data();
        size_t pos = 0;
        while (pos < n) {
            size_t end = regex_match_at(c, pos, n);
            if (end <= pos) end = pos + 1;
            if (end > n) end = n;
            const size_t b0 = ws.byte_off[pos];
            const size_t b1 = ws.byte_off[end];
            bpe_word(text.substr(b0, b1 - b0), ws, out);
            pos = end;
        }
    }

    void bpe_word(std::string_view word, BpeWorkspace& ws, std::vector<uint32_t>& out) const {
        if (word.empty()) return;
        const Gpt2ByteMap& gm = gpt2_map();
        ws.enc.clear();
        ws.enc.reserve(word.size() * 2);
        for (unsigned char b : word) ws.enc += gm.b2u[b];
        auto whole = voc.find(std::string_view(ws.enc));
        if (whole != voc.end()) {
            out.push_back(whole->second);
            return;
        }
        const size_t n = word.size();
        ws.syms.resize(n);
        for (size_t i = 0; i < n; ++i) {
            ws.syms[i] = byte_token_id[static_cast<unsigned char>(word[i])];
        }
        if (n > 1) {
            ws.prev.resize(n);
            ws.next.resize(n);
            ws.alive.assign(n, 1);
            for (size_t i = 0; i < n; ++i) {
                ws.prev[i] = int32_t(i) - 1;
                ws.next[i] = (i + 1 < n) ? int32_t(i + 1) : -1;
            }
            ws.heap.clear();
            auto push_pair = [&](int32_t l, int32_t r) {
                if (l < 0 || r < 0) return;
                const uint32_t sl = ws.syms[size_t(l)];
                const uint32_t sr = ws.syms[size_t(r)];
                if (sl == 0xFFFFFFFFu || sr == 0xFFFFFFFFu) return;
                const uint64_t key = (uint64_t(sl) << 32) | uint64_t(sr);
                auto it = merge_rule.find(key);
                if (it == merge_rule.end()) return;
                ws.heap.push_back(HeapEntry{it->second.rank, uint32_t(l), uint32_t(r), sl, sr,
                                            it->second.result});
                std::push_heap(ws.heap.begin(), ws.heap.end(), HeapEntryCmp{});
            };
            for (size_t i = 0; i + 1 < n; ++i) push_pair(int32_t(i), int32_t(i + 1));
            while (!ws.heap.empty()) {
                std::pop_heap(ws.heap.begin(), ws.heap.end(), HeapEntryCmp{});
                const HeapEntry e = ws.heap.back();
                ws.heap.pop_back();
                if (e.left >= n || e.right >= n) continue;
                if (!ws.alive[e.left] || !ws.alive[e.right]) continue;
                if (ws.next[e.left] != int32_t(e.right)) continue;
                if (ws.syms[e.left] != e.sym_left || ws.syms[e.right] != e.sym_right) continue;
                const int32_t left = int32_t(e.left);
                ws.syms[e.left] = e.result;
                ws.alive[e.right] = 0;
                const int32_t nr = ws.next[e.right];
                ws.next[e.left] = nr;
                if (nr >= 0) ws.prev[nr] = left;
                push_pair(ws.prev[e.left], left);
                push_pair(left, ws.next[e.left]);
            }
            int32_t cur = 0;
            while (cur >= 0) {
                const uint32_t id = ws.syms[size_t(cur)];
                if (id != 0xFFFFFFFFu) out.push_back(id);
                cur = ws.next[size_t(cur)];
            }
        } else {
            const uint32_t id = ws.syms[0];
            if (id != 0xFFFFFFFFu) out.push_back(id);
        }
    }

    void tokenize_partitioned(std::string_view text, bool parse_special,
                              bool parse_image_special, BpeWorkspace& ws,
                              std::vector<uint32_t>& out) const {
        if (text.empty()) return;
        if (specials.empty()) {
            tokenize_raw(text, ws, out);
            return;
        }
        if (specials_simple) {
            size_t raw_start = 0;
            size_t i = 0;
            const size_t n = text.size();
            while (i < n) {
                // Trie match starting at i.
                int32_t node = 0;
                size_t j = i;
                uint32_t best = 0xFFFFFFFFu;
                size_t best_end = i;
                while (j < n) {
                    const uint8_t b = static_cast<uint8_t>(text[j]);
                    int32_t child = -1;
                    for (int32_t c = trie[node].first_child; c != -1; c = trie[c].next_sibling) {
                        if (trie[c].byte == b) {
                            child = c;
                            break;
                        }
                    }
                    if (child < 0) break;
                    node = child;
                    ++j;
                    if (trie[node].token_id != 0xFFFFFFFFu) {
                        best = trie[node].token_id;
                        best_end = j;
                    }
                }
                if (best != 0xFFFFFFFFu &&
                    special_allowed(best, parse_special, parse_image_special)) {
                    if (i > raw_start) {
                        tokenize_raw(text.substr(raw_start, i - raw_start), ws, out);
                    }
                    out.push_back(best);
                    i = best_end;
                    raw_start = i;
                } else {
                    ++i;
                }
            }
            if (n > raw_start) tokenize_raw(text.substr(raw_start, n - raw_start), ws, out);
            return;
        }

        // Exact special-token partition semantics: process special
        // tokens in descending length order, splitting raw fragments.
        struct Frag {
            bool special = false;
            uint32_t id = 0;
            size_t start = 0;
            size_t len = 0;
        };
        std::vector<Frag> frags;
        frags.push_back(Frag{false, 0, 0, text.size()});
        for (const auto& sp : specials) {
            if (!special_allowed(sp.id, parse_special, parse_image_special)) continue;
            const std::string_view s = tok_sv(sp.id);
            if (s.empty()) continue;
            std::vector<Frag> next;
            next.reserve(frags.size() + 2);
            for (const auto& f : frags) {
                if (f.special) {
                    next.push_back(f);
                    continue;
                }
                size_t cur = f.start;
                const size_t end = f.start + f.len;
                while (cur < end) {
                    const size_t pos = text.find(s, cur);
                    if (pos == std::string_view::npos || pos >= end) break;
                    if (pos > cur) next.push_back(Frag{false, 0, cur, pos - cur});
                    next.push_back(Frag{true, sp.id, 0, 0});
                    cur = pos + s.size();
                }
                if (cur < end) next.push_back(Frag{false, 0, cur, end - cur});
            }
            frags.swap(next);
        }
        for (const auto& f : frags) {
            if (f.special) {
                out.push_back(f.id);
            } else if (f.len) {
                tokenize_raw(text.substr(f.start, f.len), ws, out);
            }
        }
    }

    std::vector<uint32_t> tokenize(std::string_view text, bool add_special,
                                   bool parse_special, bool parse_image_special) const {
        std::vector<uint32_t> out;
        if (!loaded) return out;
        if (add_special) out.push_back(bos_id);
        if (text.empty()) return out;
        out.reserve(add_special ? text.size() / 3 + 4 : text.size() / 3 + 2);
        BpeWorkspace ws;
        tokenize_partitioned(text, parse_special, parse_image_special, ws, out);
        return out;
    }

    bool token_bytes(uint32_t id, std::string& out) const {
        if (id >= ntokens()) {
            out.clear();
            return false;
        }
        const std::string_view raw = tok_sv(id);
        if (tok_type[id] != 1) {
            out.assign(raw.data(), raw.size());
            return true;
        }
        const Gpt2ByteMap& gm = gpt2_map();
        out.clear();
        out.reserve(raw.size());
        size_t i = 0;
        while (i < raw.size()) {
            uint32_t cp = 0;
            const size_t len = utf8_decode_one(raw.data() + i, raw.size() - i, cp);
            if (len == 1 && cp == 0xFFFD && static_cast<uint8_t>(raw[i]) >= 0x80) {
                // Unknown/invalid byte in token text: preserve it verbatim
                // (matches gguf_detok.py's fallback).
                out.push_back(raw[i]);
                ++i;
                continue;
            }
            if (cp < gm.u2b.size() && gm.u2b[cp] >= 0) {
                out.push_back(char(gm.u2b[cp]));
            } else {
                out.append(raw.data() + i, len);
            }
            i += len;
        }
        return true;
    }

    std::string detokenize(const std::vector<uint32_t>& ids, bool render_special,
                           bool skip_bos_eos) const;
    bool render_chat_impl(const std::vector<M5ChatMessage>& messages,
                          const M5ChatRenderOptions& opts,
                          const std::string& image_marker, std::string& out) const;
    std::string render_chat(const std::vector<M5ChatMessage>& messages,
                            const M5ChatRenderOptions& opts) const;
    bool tokenize_chat(const std::vector<M5ChatMessage>& messages,
                       const M5ChatRenderOptions& opts, bool add_special,
                       std::vector<uint32_t>& out_tokens,
                       std::vector<int>& out_image_positions, std::string& err) const;
};

namespace {

// Valid complete UTF-8 prefix length (stops before incomplete OR invalid data).
size_t utf8_complete_prefix_len(std::string_view s) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            ++i;
            continue;
        }
        size_t need = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            need = 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            need = 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            need = 4;
        } else {
            break;
        }
        if (i + need > n) break;
        bool ok = true;
        for (size_t k = 1; k < need; ++k) {
            const uint8_t bk = static_cast<uint8_t>(s[i + k]);
            if ((bk & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            if (k == 1) {
                if (b0 == 0xE0 && bk < 0xA0) ok = false;
                if (b0 == 0xED && bk >= 0xA0) ok = false;
                if (b0 == 0xF0 && bk < 0x90) ok = false;
                if (b0 == 0xF4 && bk >= 0x90) ok = false;
            }
            if (!ok) break;
        }
        if (!ok) break;
        i += need;
    }
    return i;
}

// Replace malformed UTF-8 with U+FFFD (maximal-subpart style).
void utf8_sanitize_append(std::string_view s, std::string& out) {
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(s[i]);
        if (b0 < 0x80) {
            out.push_back(char(b0));
            ++i;
            continue;
        }
        size_t need = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            need = 2;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            need = 3;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            need = 4;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        size_t k = 1;
        bool ok = true;
        while (k < need && i + k < n) {
            const uint8_t bk = static_cast<uint8_t>(s[i + k]);
            if ((bk & 0xC0) != 0x80) {
                ok = false;
                break;
            }
            if (k == 1) {
                if (b0 == 0xE0 && bk < 0xA0) ok = false;
                if (b0 == 0xED && bk >= 0xA0) ok = false;
                if (b0 == 0xF0 && bk < 0x90) ok = false;
                if (b0 == 0xF4 && bk >= 0x90) ok = false;
            }
            if (!ok) break;
            ++k;
        }
        if (!ok) {
            out.append("\xEF\xBF\xBD");
            i += k;  // consume maximal valid subpart
            continue;
        }
        if (k < need) {
            out.append("\xEF\xBF\xBD");
            i = n;
            continue;
        }
        out.append(s.data() + i, need);
        i += need;
    }
}

std::string utf8_sanitize(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    utf8_sanitize_append(s, out);
    return out;
}

}  // namespace

bool M5TekkenTokenizer::Impl::load(const std::string& path, std::string& err) {
    err.clear();
    loaded = false;
    std::vector<char> io_buf(1 << 20);
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        err = "cannot open GGUF file: " + path + " (" + std::strerror(errno) + ")";
        return false;
    }
    // io_buf is declared before file_guard so the FILE is closed first on
    // every exit path (stdio holds a pointer to io_buf).
    std::unique_ptr<FILE, int (*)(FILE*)> file_guard(f, &std::fclose);
    // Give stdio a larger buffer; metadata is read sequentially.
    std::setvbuf(f, io_buf.data(), _IOFBF, io_buf.size());

    GgufReader r(f);
    uint32_t magic = 0, version = 0;
    uint64_t tensor_count = 0, kv_count = 0;
    if (!r.read_u32(magic)) {
        err = r.err;
        return false;
    }
    if (magic != 0x46554747u) {  // "GGUF" little-endian
        err = "not a GGUF file (bad magic): " + path;
        return false;
    }
    if (!r.read_u32(version) || !r.read_u64(tensor_count) || !r.read_u64(kv_count)) {
        err = r.err;
        return false;
    }
    (void)tensor_count;
    if (version != 2 && version != 3) {
        err = "unsupported GGUF version " + std::to_string(version);
        return false;
    }
    if (kv_count > 1000000ull) {
        err = "unreasonable GGUF KV count";
        return false;
    }

    std::string token_blob_tmp;
    std::vector<uint32_t> tok_off_tmp;
    std::string merge_blob_tmp;
    std::vector<uint32_t> merge_off_tmp;
    std::vector<uint32_t> tok_type_raw;
    bool has_tokens = false;
    // Temporarily store directly in member fields, then validate/build.
    token_blob.clear();
    tok_off.clear();
    tok_type.clear();
    chat_template.clear();
    bos_id = 1;
    eos_id = 2;
    pad_id = 11;

    for (uint64_t ki = 0; ki < kv_count; ++ki) {
        std::string key;
        uint32_t vtype = 0;
        if (!r.read_string(key) || !r.read_u32(vtype)) {
            err = r.err;
            return false;
        }
        if (key == "tokenizer.ggml.tokens") {
            if (vtype != 9) {
                err = "tokenizer.ggml.tokens is not an array";
                return false;
            }
            if (!r.read_string_array(token_blob, tok_off, 10000000ull)) {
                err = r.err.empty() ? "failed to read tokenizer.ggml.tokens" : r.err;
                return false;
            }
            has_tokens = true;
        } else if (key == "tokenizer.ggml.merges") {
            if (vtype != 9) {
                err = "tokenizer.ggml.merges is not an array";
                return false;
            }
            if (!r.read_string_array(merge_blob_tmp, merge_off_tmp, 10000000ull)) {
                err = r.err.empty() ? "failed to read tokenizer.ggml.merges" : r.err;
                return false;
            }
        } else if (key == "tokenizer.ggml.token_type") {
            if (vtype != 9) {
                err = "tokenizer.ggml.token_type is not an array";
                return false;
            }
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (!r.read_u32(et) || !r.read_u64(cnt)) {
                err = r.err;
                return false;
            }
            if (et != 4 && et != 5) {
                err = "tokenizer.ggml.token_type has unsupported element type";
                return false;
            }
            if (cnt > 10000000ull) {
                err = "tokenizer.ggml.token_type too large";
                return false;
            }
            tok_type_raw.resize(size_t(cnt));
            std::vector<uint8_t> raw(size_t(cnt) * 4);
            if (cnt && !r.read(raw.data(), raw.size())) {
                err = r.err;
                return false;
            }
            for (size_t i = 0; i < raw.size(); i += 4) {
                tok_type_raw[i / 4] = uint32_t(raw[i]) | (uint32_t(raw[i + 1]) << 8) |
                                      (uint32_t(raw[i + 2]) << 16) | (uint32_t(raw[i + 3]) << 24);
            }
        } else if (key == "tokenizer.ggml.bos_token_id" ||
                   key == "tokenizer.ggml.eos_token_id") {
            int64_t v = 0;
            if (!r.read_scalar_int(vtype, v)) {
                err = r.err.empty() ? "invalid token id in GGUF metadata" : r.err;
                return false;
            }
            if (v < 0 || v > uint32_t(-1)) {
                err = "token id out of range in GGUF metadata";
                return false;
            }
            if (key == "tokenizer.ggml.bos_token_id") {
                bos_id = uint32_t(v);
            } else {
                eos_id = uint32_t(v);
            }
        } else if (key == "tokenizer.chat_template" ||
                   key == "tokenizer.ggml.chat_template") {
            if (vtype != 8) {
                err = "tokenizer chat_template is not a string";
                return false;
            }
            if (!r.read_string(chat_template)) {
                err = r.err;
                return false;
            }
        } else {
            if (!r.skip_value(vtype)) {
                err = r.err.empty() ? "failed to skip GGUF metadata value" : r.err;
                return false;
            }
        }
    }
    if (!r.ok) {
        err = r.err;
        return false;
    }
    // Close file before building indexes (and release the read buffer).
    file_guard.reset();
    io_buf.clear();
    io_buf.shrink_to_fit();

    if (!has_tokens || tok_off.size() < 2) {
        err = "GGUF metadata missing tokenizer.ggml.tokens";
        return false;
    }
    const size_t ntok = tok_off.size() - 1;
    tok_type.assign(ntok, 1);
    if (!tok_type_raw.empty()) {
        if (tok_type_raw.size() != ntok) {
            err = "token_type count does not match token count";
            return false;
        }
        for (size_t i = 0; i < ntok; ++i) {
            int32_t t = int32_t(tok_type_raw[i]);
            tok_type[i] = t;
        }
    }
    if (bos_id >= ntok || eos_id >= ntok) {
        // Keep metadata values but warn only via failure? Real model has valid
        // ids; an invalid id indicates corrupt metadata.
        err = "bos/eos token id out of range";
        return false;
    }
    // Locate <pad> if present (the M5 vocab has <pad> = 11).
    pad_id = 11;
    for (uint32_t i = 0; i < ntok; ++i) {
        if (tok_sv(i) == "<pad>") {
            pad_id = i;
            break;
        }
    }
    eos_text.assign(tok_sv(eos_id).data(), tok_sv(eos_id).size());

    build_vocab();
    if (!merge_off_tmp.empty()) {
        build_merges(merge_blob_tmp, merge_off_tmp);
        merge_blob_tmp.clear();
        merge_blob_tmp.shrink_to_fit();
        merge_off_tmp.clear();
        merge_off_tmp.shrink_to_fit();
    }
    build_specials();
    loaded = true;
    return true;
}

std::string M5TekkenTokenizer::Impl::detokenize(const std::vector<uint32_t>& ids,
                                                 bool render_special,
                                                 bool skip_bos_eos) const {
    std::string raw;
    std::string piece;
    for (uint32_t id : ids) {
        if (skip_bos_eos && skip_id(id)) continue;
        if (!token_bytes(id, piece)) continue;
        if (tok_type[id] != 1 && !render_special) continue;
        raw += piece;
    }
    return utf8_sanitize(raw);
}

bool M5TekkenTokenizer::Impl::render_chat_impl(const std::vector<M5ChatMessage>& messages,
                                               const M5ChatRenderOptions& opts,
                                               const std::string& image_marker,
                                               std::string& out) const {
    // reasoning_effort is validated by the template. An invalid value makes
    // the renderer fail (callers/server validate first).
    std::string effort = opts.reasoning_effort.empty() ? "high" : opts.reasoning_effort;
    if (effort != "low" && effort != "high" && effort != "max") return false;

    out.clear();
    if (messages.empty()) return true;

    // Pre-render tool specs / settings JSON only if a first user exists.
    bool first_user = true;
    bool ns_text = false;
    std::vector<M5ToolCall> calls;
    std::vector<const M5ChatMessage*> results;

    auto append_content = [&](const M5ChatMessage& msg, bool& state_text) -> bool {
        std::string sep = state_text ? "\n\n" : "";
        for (const auto& part : msg.content) {
            if (part.type == M5ContentPart::Type::Text) {
                if (!part.text.empty()) {
                    out += sep;
                    out += part.text;
                    sep.clear();
                    state_text = true;
                }
            } else if (part.type == M5ContentPart::Type::Image) {
                if (msg.role != "user" && msg.role != "tool") return false;
                out += image_marker;
                sep.clear();
                state_text = false;
            } else if (part.type == M5ContentPart::Type::Thinking) {
                if (msg.role != "assistant") return false;
                out += "[THINK]";
                out += part.text;
                sep.clear();
                state_text = false;
                if (part.closed) out += "[/THINK]";
            }
        }
        return true;
    };

    auto emit_tool_result = [&](const M5ChatMessage& res) -> bool {
        out += "[TOOL_RESULTS]";
        bool st = false;
        if (!append_content(res, st)) return false;
        out += "[/TOOL_RESULTS]";
        return true;
    };

    auto render_tools_json = [&]() -> std::string {
        std::string s = "[AVAILABLE_TOOLS][";
        for (size_t ti = 0; ti < opts.tools.size(); ++ti) {
            const auto& tool = opts.tools[ti];
            q4::server::Json fn = q4::server::Json::object();
            fn.set("name", q4::server::Json::str(tool.name));
            fn.set("description", q4::server::Json::str(tool.description));
            q4::server::Json params =
                json_truthy(tool.parameters) ? tool.parameters : q4::server::Json::object();
            fn.set("parameters", std::move(params));
            q4::server::Json root = q4::server::Json::object();
            root.set("type", q4::server::Json::str("function"));
            root.set("function", std::move(fn));
            s += q4::server::dump_python_json(root);
            if (ti + 1 < opts.tools.size()) s += ", ";
        }
        s += "][/AVAILABLE_TOOLS]";
        return s;
    };

    const size_t nm = messages.size();
    for (size_t i = 0; i < nm; ++i) {
        const auto& msg = messages[i];
        const bool first = (i == 0) || (messages[i - 1].role != msg.role);
        const bool last = (i + 1 == nm) || (messages[i + 1].role != msg.role);
        if (first || msg.role == "system") ns_text = false;

        if (msg.role == "system") {
            out += "[SYSTEM_PROMPT]";
            if (!append_content(msg, ns_text)) return false;
            out += "[/SYSTEM_PROMPT]";
        } else if (msg.role == "user") {
            if (first_user) {
                first_user = false;
                if (!opts.tools.empty()) {
                    out += render_tools_json();
                }
                q4::server::Json settings = q4::server::Json::object();
                if (opts.has_json_schema) {
                    settings.set("json_schema", opts.json_schema);
                }
                settings.set("reasoning_effort", q4::server::Json::str(effort));
                out += "[MODEL_SETTINGS]";
                out += q4::server::dump_python_json(settings);
                out += "[/MODEL_SETTINGS]";
            }
            if (first) out += "[INST]";
            if (!append_content(msg, ns_text)) return false;
            if (last) out += "[/INST]";
        } else if (msg.role == "assistant") {
            if (!msg.reasoning_content.empty()) {
                out += "[THINK]";
                out += msg.reasoning_content;
                out += "[/THINK]";
                ns_text = false;
            }
            if (!append_content(msg, ns_text)) return false;
            if (first) calls.clear();
            for (const auto& tc : msg.tool_calls) calls.push_back(tc);
            if (last) {
                for (const auto& call : calls) {
                    out += "[TOOL_CALLS]";
                    out += call.name;
                    out += "[ARGS]";
                    if (!call.arguments.empty()) {
                        out += call.arguments;
                    } else {
                        out += "{}";
                    }
                }
                if (!msg.prefix) out += eos_text;
            }
        } else if (msg.role == "tool") {
            results.push_back(&msg);
            if (last) {
                std::vector<std::string> ids;
                ids.reserve(calls.size());
                for (const auto& call : calls) ids.push_back(call.id);
                for (const auto& id : ids) {
                    if (id.empty()) continue;
                    for (const auto* res : results) {
                        if (res->tool_call_id == id && !emit_tool_result(*res)) return false;
                    }
                }
                for (const auto* res : results) {
                    const bool in_ids =
                        std::find(ids.begin(), ids.end(), res->tool_call_id) != ids.end();
                    if ((res->tool_call_id.empty() || !in_ids) && !emit_tool_result(*res)) {
                        return false;
                    }
                }
                results.clear();
                calls.clear();
            }
        } else {
            return false;
        }
    }
    return true;
}

std::string M5TekkenTokenizer::Impl::render_chat(
    const std::vector<M5ChatMessage>& messages, const M5ChatRenderOptions& opts) const {
    std::string out;
    if (!render_chat_impl(messages, opts, "[IMG]", out)) return std::string();
    return out;
}

bool M5TekkenTokenizer::Impl::tokenize_chat(
    const std::vector<M5ChatMessage>& messages, const M5ChatRenderOptions& opts,
    bool add_special, std::vector<uint32_t>& out_tokens,
    std::vector<int>& out_image_positions, std::string& err) const {
    out_tokens.clear();
    out_image_positions.clear();
    err.clear();
    if (!loaded) {
        err = "tokenizer not loaded";
        return false;
    }
    size_t n_images = 0;
    for (const auto& m : messages) {
        for (const auto& p : m.content) {
            if (p.type == M5ContentPart::Type::Image) {
                if (m.role != "user" && m.role != "tool") {
                    err = "image content part is only supported in user/tool messages";
                    return false;
                }
                ++n_images;
            } else if (p.type == M5ContentPart::Type::Thinking &&
                       m.role != "assistant") {
                err = "thinking content part is only supported in assistant messages";
                return false;
            }
        }
    }
    if (messages.empty()) return true;
    std::string rendered;
    // Pick a marker that cannot be produced by any plain-text content part:
    // render once, verify the occurrence count equals the number of real
    // Image parts, and retry with a longer variant on the (pathological)
    // chance that user/tool text contains the same byte sequence.
    for (int attempt = 0; attempt < 24; ++attempt) {
        std::string marker;
        marker.push_back('\x00');
        marker.push_back('\x1e');
        marker += "M5CHATIMG";
        marker.push_back(char('A' + (attempt % 26)));
        marker.append(size_t(attempt), '\x00');
        marker.push_back('\x1e');
        marker.push_back('\x00');
        if (!render_chat_impl(messages, opts, marker, rendered)) {
            err = "chat template render failed";
            return false;
        }
        size_t cnt = 0;
        for (size_t pos = rendered.find(marker); pos != std::string::npos;
             pos = rendered.find(marker, pos + marker.size()))
            ++cnt;
        if (cnt != n_images) continue;
        if (rendered.empty()) return true;
        if (add_special) out_tokens.push_back(bos_id);
        BpeWorkspace ws;
        size_t start = 0;
        for (;;) {
            const size_t p = rendered.find(marker, start);
            const size_t end = p == std::string::npos ? rendered.size() : p;
            if (end > start) {
                tokenize_partitioned(
                    std::string_view(rendered).substr(start, end - start), true,
                    false, ws, out_tokens);
            }
            if (p == std::string::npos) break;
            out_image_positions.push_back(int(out_tokens.size()));
            out_tokens.push_back(kM5TokenImg);
            start = p + marker.size();
            if (start >= rendered.size()) break;
        }
        return true;
    }
    err = "could not choose a collision-free image marker";
    return false;
}

// ---------------------------------------------------------------------------
// Public tokenizer wrappers
// ---------------------------------------------------------------------------

M5TekkenTokenizer::M5TekkenTokenizer() : impl_(std::make_unique<Impl>()) {}
M5TekkenTokenizer::~M5TekkenTokenizer() = default;

bool M5TekkenTokenizer::load(const std::string& gguf_path, std::string& err) {
    return impl_->load(gguf_path, err);
}

const std::string& M5TekkenTokenizer::chat_template() const { return impl_->chat_template; }
uint32_t M5TekkenTokenizer::bos_id() const { return impl_->bos_id; }
uint32_t M5TekkenTokenizer::eos_id() const { return impl_->eos_id; }
uint32_t M5TekkenTokenizer::vocab_size() const { return uint32_t(impl_->ntokens()); }
bool M5TekkenTokenizer::is_special(uint32_t id) const { return impl_->is_special_id(id); }

std::vector<uint32_t> M5TekkenTokenizer::tokenize(const std::string& text, bool add_special,
                                                   bool parse_special,
                                                   bool parse_image_special) const {
    return impl_->tokenize(std::string_view(text), add_special, parse_special,
                           parse_image_special);
}

bool M5TekkenTokenizer::token_bytes(uint32_t id, std::string& out) const {
    return impl_->token_bytes(id, out);
}

std::string M5TekkenTokenizer::detokenize(const std::vector<uint32_t>& ids, bool render_special,
                                          bool skip_bos_eos) const {
    return impl_->detokenize(ids, render_special, skip_bos_eos);
}

std::string M5TekkenTokenizer::render_chat(const std::vector<M5ChatMessage>& messages,
                                            const M5ChatRenderOptions& opts) const {
    return impl_->render_chat(messages, opts);
}

bool M5TekkenTokenizer::tokenize_chat(const std::vector<M5ChatMessage>& messages,
                                      const M5ChatRenderOptions& opts, bool add_special,
                                      std::vector<uint32_t>& out_tokens,
                                      std::vector<int>& out_image_positions,
                                      std::string& err) const {
    return impl_->tokenize_chat(messages, opts, add_special, out_tokens,
                                out_image_positions, err);
}

// ---------------------------------------------------------------------------
// Streaming detokenizer
// ---------------------------------------------------------------------------

M5DetokenizerStream::M5DetokenizerStream(const M5TekkenTokenizer& tok) : tok_(&tok) {}

std::string M5DetokenizerStream::push(uint32_t id, bool render_special) {
    if (!tok_) return {};
    // BOS/EOS/PAD/UNK are always suppressed in streaming output.
    if (id == 0 || id == tok_->bos_id() || id == tok_->eos_id() || id == 11) return {};
    if (tok_->is_special(id) && !render_special) return {};
    std::string bytes;
    if (!tok_->token_bytes(id, bytes)) return {};
    if (bytes.empty()) return {};
    pending_bytes_ += bytes;
    const size_t good = utf8_complete_prefix_len(pending_bytes_);
    if (good == 0) return {};
    std::string out = pending_bytes_.substr(0, good);
    pending_bytes_.erase(0, good);
    return out;
}

std::string M5DetokenizerStream::flush() {
    if (pending_bytes_.empty()) return {};
    std::string out;
    utf8_sanitize_append(pending_bytes_, out);
    pending_bytes_.clear();
    return out;
}

void M5DetokenizerStream::reset() { pending_bytes_.clear(); }

// ---------------------------------------------------------------------------
// Streaming [THINK]/[TOOL_CALLS] output parser
// ---------------------------------------------------------------------------

struct M5OutputParser::Impl {
    enum class State { Start, Content, Reasoning, ToolName, ToolArgs };

    bool tools_enabled = true;
    bool reasoning_enabled = true;
    State state = State::Start;
    bool finished = false;
    std::string pending;
    std::string current_name;
    std::string reasoning_acc;
    std::string content_acc;
    std::vector<M5ToolCall> call_acc;
    uint32_t next_call_index = 0;
    bool incomplete_call = false;
    bool malformed_call = false;

    static std::string trim_ws(std::string s) {
        size_t a = 0, b = s.size();
        while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
        while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' ||
                         s[b - 1] == '\n'))
            --b;
        return s.substr(a, b - a);
    }

    static constexpr std::string_view kThinkOpen = "[THINK]";
    static constexpr std::string_view kThinkClose = "[/THINK]";
    static constexpr std::string_view kToolCalls = "[TOOL_CALLS]";
    static constexpr std::string_view kArgs = "[ARGS]";

    static size_t suffix_prefix_len(std::string_view s, std::string_view marker) {
        const size_t maxk = std::min(s.size(), marker.size() - 1);
        for (size_t k = maxk; k > 0; --k) {
            if (s.compare(s.size() - k, k, marker, 0, k) == 0) return k;
        }
        return 0;
    }

    static void add_reasoning(M5OutputDelta& d, std::string_view s, std::string& acc) {
        if (s.empty()) return;
        d.reasoning.append(s.data(), s.size());
        acc.append(s.data(), s.size());
    }
    static void add_content(M5OutputDelta& d, std::string_view s, std::string& acc) {
        if (s.empty()) return;
        d.content.append(s.data(), s.size());
        acc.append(s.data(), s.size());
    }

    void finalize_call(const std::string& name, const std::string& args, M5OutputDelta& d) {
        M5ToolCall tc;
        tc.id = "call_" + std::to_string(next_call_index++);
        tc.name = name;
        tc.arguments = args;
        call_acc.push_back(tc);
        d.new_tool_calls.push_back(std::move(tc));
    }

    void process(M5OutputDelta& d) {
        while (true) {
            switch (state) {
                case State::Start: {
                    if (pending.empty()) return;
                    if (reasoning_enabled) {
                        const size_t m = std::min(pending.size(), kThinkOpen.size());
                        if (pending.compare(0, m, kThinkOpen.data(), m) == 0) {
                            if (pending.size() < kThinkOpen.size()) return;
                            pending.erase(0, kThinkOpen.size());
                            state = State::Reasoning;
                            continue;
                        }
                    }
                    state = State::Content;
                    continue;
                }
                case State::Content: {
                    if (pending.empty()) return;
                    if (!tools_enabled) {
                        add_content(d, pending, content_acc);
                        pending.clear();
                        return;
                    }
                    const size_t pos = pending.find(kToolCalls);
                    if (pos != std::string::npos) {
                        if (pos) add_content(d, std::string_view(pending).substr(0, pos), content_acc);
                        pending.erase(0, pos + kToolCalls.size());
                        state = State::ToolName;
                        continue;
                    }
                    const size_t hold = suffix_prefix_len(pending, kToolCalls);
                    const size_t emit = pending.size() - hold;
                    if (emit) add_content(d, std::string_view(pending).substr(0, emit), content_acc);
                    pending.erase(0, emit);
                    return;
                }
                case State::Reasoning: {
                    if (pending.empty()) return;
                    size_t best_pos = std::string::npos;
                    size_t best_len = 0;
                    int best_kind = -1;
                    size_t p = pending.find(kThinkClose);
                    if (p != std::string::npos) {
                        best_pos = p;
                        best_len = kThinkClose.size();
                        best_kind = 0;
                    }
                    if (tools_enabled) {
                        p = pending.find(kToolCalls);
                        if (p != std::string::npos && (best_pos == std::string::npos || p < best_pos)) {
                            best_pos = p;
                            best_len = kToolCalls.size();
                            best_kind = 1;
                        }
                    }
                    if (best_pos != std::string::npos) {
                        if (best_pos) {
                            add_reasoning(d, std::string_view(pending).substr(0, best_pos),
                                          reasoning_acc);
                        }
                        pending.erase(0, best_pos + best_len);
                        if (best_kind == 0) {
                            state = State::Content;
                        } else {
                            state = State::ToolName;
                        }
                        continue;
                    }
                    size_t hold = suffix_prefix_len(pending, kThinkClose);
                    if (tools_enabled) {
                        hold = std::max(hold, suffix_prefix_len(pending, kToolCalls));
                    }
                    const size_t emit = pending.size() - hold;
                    if (emit) add_reasoning(d, std::string_view(pending).substr(0, emit), reasoning_acc);
                    pending.erase(0, emit);
                    return;
                }
                case State::ToolName: {
                    if (pending.empty()) return;
                    const size_t pos = pending.find(kArgs);
                    if (pos != std::string::npos) {
                        current_name = trim_ws(pending.substr(0, pos));
                        if (current_name.empty()) malformed_call = true;
                        pending.erase(0, pos + kArgs.size());
                        state = State::ToolArgs;
                        continue;
                    }
                    // A new call starting before [ARGS] means the previous name
                    // region was malformed; drop it and start over.
                    const size_t m = pending.find(kToolCalls);
                    if (m != std::string::npos) {
                        malformed_call = true;
                        incomplete_call = true;
                        current_name.clear();
                        pending.erase(0, m + kToolCalls.size());
                        state = State::ToolName;
                        continue;
                    }
                    return;
                }
                case State::ToolArgs: {
                    if (pending.empty()) return;
                    size_t i = 0;
                    while (i < pending.size() &&
                           (pending[i] == ' ' || pending[i] == '\t' ||
                            pending[i] == '\r' || pending[i] == '\n'))
                        ++i;
                    if (i >= pending.size()) return;
                    if (pending[i] != '{' && pending[i] != '[') {
                        // Not a JSON object/array: malformed tool call. Drop
                        // through the next marker (or finish).
                        malformed_call = true;
                        incomplete_call = true;
                        const size_t m = pending.find(kToolCalls);
                        if (m != std::string::npos) {
                            pending.erase(0, m + kToolCalls.size());
                            current_name.clear();
                            state = State::ToolName;
                            continue;
                        }
                        return;
                    }
                    bool in_str = false, esc = false;
                    int brace = 0, brack = 0;
                    size_t end = std::string::npos;
                    for (size_t k = i; k < pending.size(); ++k) {
                        const char ch = pending[k];
                        if (in_str) {
                            if (esc) esc = false;
                            else if (ch == '\\') esc = true;
                            else if (ch == '"') in_str = false;
                            continue;
                        }
                        if (ch == '"') {
                            in_str = true;
                            continue;
                        }
                        if (ch == '{') ++brace;
                        else if (ch == '}') {
                            if (brace > 0) --brace;
                            else malformed_call = true;
                        } else if (ch == '[') ++brack;
                        else if (ch == ']') {
                            if (brack > 0) --brack;
                            else malformed_call = true;
                        }
                        if (brace == 0 && brack == 0) {
                            end = k;
                            break;
                        }
                    }
                    if (end == std::string::npos) return;
                    const std::string args = pending.substr(0, end + 1);
                    finalize_call(current_name, args, d);
                    current_name.clear();
                    pending.erase(0, end + 1);
                    state = State::Content;
                    continue;
                }
            }
        }
    }

    void finish(M5OutputDelta& d) {
        if (finished) return;
        switch (state) {
            case State::Start:
                if (!pending.empty()) add_content(d, pending, content_acc);
                break;
            case State::Content:
                if (!pending.empty()) add_content(d, pending, content_acc);
                break;
            case State::Reasoning:
                if (!pending.empty()) add_reasoning(d, pending, reasoning_acc);
                break;
            case State::ToolName:
                // Marker without a complete name+args region: do not emit a
                // garbled tool call.
                incomplete_call = true;
                malformed_call = true;
                break;
            case State::ToolArgs:
                // Unbalanced/truncated arguments at end of stream.
                incomplete_call = true;
                malformed_call = true;
                break;
        }
        pending.clear();
        current_name.clear();
        finished = true;
    }
};

M5OutputParser::M5OutputParser(bool tools_enabled, bool reasoning_enabled)
    : impl_(std::make_unique<Impl>()) {
    impl_->tools_enabled = tools_enabled;
    impl_->reasoning_enabled = reasoning_enabled;
}
M5OutputParser::~M5OutputParser() = default;

void M5OutputParser::feed(std::string_view text, std::vector<M5OutputDelta>& out) {
    if (!impl_ || impl_->finished) return;
    impl_->pending.append(text.data(), text.size());
    M5OutputDelta d;
    impl_->process(d);
    if (!d.reasoning.empty() || !d.content.empty() || !d.new_tool_calls.empty()) {
        out.push_back(std::move(d));
    }
}

void M5OutputParser::finish(std::vector<M5OutputDelta>& out) {
    if (!impl_ || impl_->finished) return;
    M5OutputDelta d;
    impl_->finish(d);
    if (!d.reasoning.empty() || !d.content.empty() || !d.new_tool_calls.empty()) {
        out.push_back(std::move(d));
    }
}

const std::string& M5OutputParser::reasoning() const { return impl_->reasoning_acc; }
const std::string& M5OutputParser::content() const { return impl_->content_acc; }
const std::vector<M5ToolCall>& M5OutputParser::tool_calls() const { return impl_->call_acc; }
bool M5OutputParser::tool_call_incomplete() const { return impl_->incomplete_call; }
bool M5OutputParser::tool_call_malformed() const { return impl_->malformed_call; }

}  // namespace m5
