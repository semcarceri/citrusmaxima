#include "mg/mg_tokenizer.h"

#include "mg/mg_loader.h"
#include "mg/mg_unicode.inc"

#include <algorithm>
#include <array>
#include <cstring>
#include <iterator>
#include <limits>
#include <unordered_map>
#include <utility>

namespace mg {

namespace {

// Decode one UTF-8 codepoint at s[pos]. Invalid bytes decode as single byte.
void decode_utf8(std::string_view s, size_t pos, uint32_t& cp, size_t& next) {
    const uint8_t b0 = uint8_t(s[pos]);
    if (b0 < 0x80) {
        cp = b0;
        next = pos + 1;
        return;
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
        return;
    }
    if (pos + need > s.size()) {
        cp = b0;
        next = pos + 1;
        return;
    }
    for (size_t i = 1; i < need; ++i) {
        const uint8_t bi = uint8_t(s[pos + i]);
        if ((bi & 0xC0) != 0x80) {
            cp = b0;
            next = pos + 1;
            return;
        }
        v = (v << 6) | (bi & 0x3F);
    }
    if (v < min_cp || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) {
        cp = b0;
        next = pos + 1;
        return;
    }
    cp = v;
    next = pos + need;
}

void append_utf8(std::string& out, uint32_t cp) {
    if (cp < 0x80) {
        out.push_back(char(cp));
    } else if (cp < 0x800) {
        out.push_back(char(0xC0 | (cp >> 6)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(char(0xE0 | (cp >> 12)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(char(0xF0 | (cp >> 18)));
        out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(char(0x80 | (cp & 0x3F)));
    }
}

constexpr uint8_t kFlagL = 1;
constexpr uint8_t kFlagUpper = 2;
constexpr uint8_t kFlagLower = 4;
constexpr uint8_t kFlagN = 8;
constexpr uint8_t kFlagSpace = 16;
constexpr uint8_t kFlagCRLF = 32;

uint8_t cp_flags(uint32_t cp) {
    size_t lo = 0, hi = kMgUniRangeCount;
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        const MgUniRange& r = kMgUniRanges[mid];
        if (cp < r.lo) {
            hi = mid;
        } else if (cp > r.hi) {
            lo = mid + 1;
        } else {
            return r.flags;
        }
    }
    return 0;
}

// GPT-2 bytes -> unicode codepoint mapping.
bool gpt2_identity_byte(int b) {
    return (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255);
}

const std::array<uint32_t, 256>& byte_to_cp_table() {
    static const std::array<uint32_t, 256> tbl = [] {
        std::array<uint32_t, 256> t{};
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (gpt2_identity_byte(b)) {
                t[b] = uint32_t(b);
            } else {
                t[b] = 256u + uint32_t(n++);
            }
        }
        return t;
    }();
    return tbl;
}

const std::array<uint8_t, 512>& cp_to_byte_table() {
    static const std::array<uint8_t, 512> tbl = [] {
        std::array<uint8_t, 512> t{};
        t.fill(0);
        std::array<bool, 512> seen{};
        seen.fill(false);
        const auto& b2c = byte_to_cp_table();
        for (int b = 0; b < 256; ++b) {
            const uint32_t cp = b2c[b];
            if (cp < 512) {
                t[cp] = uint8_t(b);
                seen[cp] = true;
            }
        }
        return t;
    }();
    return tbl;
}

const std::array<std::string, 256>& byte_to_sym_table() {
    static const std::array<std::string, 256> tbl = [] {
        std::array<std::string, 256> t;
        const auto& b2c = byte_to_cp_table();
        for (int b = 0; b < 256; ++b) {
            t[b].clear();
            append_utf8(t[b], b2c[b]);
        }
        return t;
    }();
    return tbl;
}

const char* match_contraction_ci(std::string_view s, size_t pos) {
    if (pos >= s.size() || s[pos] != '\'') return nullptr;
    auto lower = [](char c) -> char {
        if (c >= 'A' && c <= 'Z') return char(c - 'A' + 'a');
        return c;
    };
    if (pos + 1 >= s.size()) return nullptr;
    const char c1 = lower(s[pos + 1]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
        return (c1 == 's') ? "'s" : (c1 == 't') ? "'t" : (c1 == 'm') ? "'m" : "'d";
    }
    if (pos + 2 < s.size()) {
        const char c2 = lower(s[pos + 2]);
        if (c1 == 'r' && c2 == 'e') return "'re";
        if (c1 == 'v' && c2 == 'e') return "'ve";
        if (c1 == 'l' && c2 == 'l') return "'ll";
    }
    return nullptr;
}

size_t contraction_len(std::string_view s, size_t pos) {
    const char* m = match_contraction_ci(s, pos);
    return m ? std::strlen(m) : 0;
}

// Match o200k_words starting at `start` (after optional prefix). Returns 0 if
// no match, otherwise end offset (excluding optional contraction). Supports
// U* D+ | U+ D* with regex-style greedy/backtracking.
size_t match_o200k_letters(std::string_view s, size_t start, size_t n) {
    // Collect codepoint flags until a non-(upper|lower) char.
    struct Cp {
        size_t pos, next;
        uint8_t fl;
    };
    std::vector<Cp> cps;
    size_t p = start;
    while (p < n) {
        uint32_t cp = 0;
        size_t nx = 0;
        decode_utf8(s, p, cp, nx);
        const uint8_t f = cp_flags(cp);
        if (!(f & (kFlagUpper | kFlagLower))) break;
        cps.push_back({p, nx, f});
        p = nx;
    }
    if (cps.empty()) return 0;
    // alt1: U* D+
    size_t u_max = 0;
    while (u_max < cps.size() && (cps[u_max].fl & kFlagUpper)) ++u_max;
    size_t best = 0;
    for (size_t q = u_max + 1; q-- > 0;) {
        if (q < cps.size() && (cps[q].fl & kFlagLower)) {
            size_t r = q;
            while (r < cps.size() && (cps[r].fl & kFlagLower)) ++r;
            best = cps[r - 1].next;
            break;
        }
        if (q == 0) break;
    }
    if (best) return best;
    // alt2: U+ D*
    if (cps[0].fl & kFlagUpper) {
        size_t r = 0;
        while (r < cps.size() && (cps[r].fl & kFlagUpper)) ++r;
        while (r < cps.size() && (cps[r].fl & kFlagLower)) ++r;
        return cps[r - 1].next;
    }
    return 0;
}

size_t o200k_word_end(std::string_view s, size_t pos) {
    const size_t n = s.size();
    // Try with optional prefix consumed first (greedy), then without.
    for (int with_prefix = 1; with_prefix >= 0; --with_prefix) {
        size_t p = pos;
        if (with_prefix) {
            uint32_t cp = 0;
            size_t nx = 0;
            decode_utf8(s, p, cp, nx);
            const uint8_t f = cp_flags(cp);
            if (f & (kFlagL | kFlagN | kFlagCRLF)) continue;
            // Only if at least one char follows.
            if (nx >= n) continue;
            p = nx;
        }
        size_t e = match_o200k_letters(s, p, n);
        if (!e) continue;
        const size_t cl = contraction_len(s, e);
        return e + cl;
    }
    return 0;
}

size_t next_piece_end(std::string_view s, size_t pos) {
    const size_t n = s.size();
    // 1. o200k words (+ optional contraction).
    {
        const size_t e = o200k_word_end(s, pos);
        if (e > pos) return e;
    }
    // 2. \p{N}{1,3}
    {
        uint32_t cp = 0;
        size_t nx = 0;
        decode_utf8(s, pos, cp, nx);
        if (cp_flags(cp) & kFlagN) {
            size_t p = pos;
            int cnt = 0;
            while (p < n && cnt < 3) {
                decode_utf8(s, p, cp, nx);
                if (!(cp_flags(cp) & kFlagN)) break;
                p = nx;
                ++cnt;
            }
            return p;
        }
    }
    // 3. ' ?' + [^\s\p{L}\p{N}]+ + [\r\n/]*
    {
        size_t p = pos;
        if (s[p] == ' ') ++p;
        size_t count = 0;
        while (p < n) {
            uint32_t cp = 0;
            size_t nx = 0;
            decode_utf8(s, p, cp, nx);
            const uint8_t f = cp_flags(cp);
            if (f & (kFlagSpace | kFlagL | kFlagN)) break;
            p = nx;
            ++count;
        }
        if (count > 0) {
            while (p < n) {
                uint32_t cp = 0;
                size_t nx = 0;
                decode_utf8(s, p, cp, nx);
                if (cp == '\r' || cp == '\n' || cp == '/') {
                    p = nx;
                } else {
                    break;
                }
            }
            return p;
        }
    }
    // 4/5/6. whitespace: \s*[\r\n]+ | \s+(?!\S) | \s+
    {
        uint32_t cp0 = 0;
        size_t nx0 = 0;
        decode_utf8(s, pos, cp0, nx0);
        if (cp_flags(cp0) & kFlagSpace) {
            // Scan complete whitespace run, tracking codepoint starts and last CR/LF.
            std::vector<size_t> starts;
            size_t p = pos;
            size_t last_crlf = std::string::npos;
            while (p < n) {
                uint32_t cp = 0;
                size_t nx = 0;
                decode_utf8(s, p, cp, nx);
                const uint8_t f = cp_flags(cp);
                if (!(f & kFlagSpace)) break;
                starts.push_back(p);
                if (f & kFlagCRLF) last_crlf = p;
                p = nx;
            }
            if (last_crlf != std::string::npos) {
                size_t k = last_crlf;
                while (k < n) {
                    uint32_t cp = 0;
                    size_t nx = 0;
                    decode_utf8(s, k, cp, nx);
                    if (cp == '\r' || cp == '\n') {
                        k = nx;
                    } else {
                        break;
                    }
                }
                return k;
            }
            if (p == n) return p;
            if (starts.size() >= 2) {
                return starts.back();  // leave the final whitespace codepoint
            }
            return p;  // \s+
        }
    }
    uint32_t cp = 0;
    size_t nx = 0;
    decode_utf8(s, pos, cp, nx);
    return nx;
}

}  // namespace

struct MgTokenizer::Impl {
    std::vector<std::string> tokens;  // raw GGUF token strings
    std::vector<std::string> token_bytes_decoded;  // raw bytes for normal tokens
    std::vector<uint8_t> token_type;
    std::unordered_map<std::string, uint32_t> tok_to_id;
    std::unordered_map<std::string, uint32_t> merge_rank;
    std::unordered_map<std::string, uint32_t> specials;
    std::vector<std::vector<std::pair<std::string, uint32_t>>> special_by_first;
    std::string chat_template;
    uint32_t bos = 200000, eos = 200001, eot = 200008, pad = 200018;
    bool add_bos_token = true;
    bool has_tokenizer = false;

    void build_indexes() {
        tok_to_id.reserve(tokens.size() * 2);
        special_by_first.assign(256, {});
        const auto& cp2b = cp_to_byte_table();
        token_bytes_decoded.resize(tokens.size());
        for (size_t i = 0; i < tokens.size(); ++i) {
            tok_to_id.emplace(tokens[i], uint32_t(i));
            const bool special = (i < token_type.size() && token_type[i] != 1);
            if (special && !tokens[i].empty()) {
                specials.emplace(tokens[i], uint32_t(i));
                special_by_first[uint8_t(tokens[i][0])].emplace_back(tokens[i], uint32_t(i));
            }
            if (!special) {
                // Decode GPT-2 unicode string back to raw bytes.
                std::string raw;
                std::string_view sv = tokens[i];
                size_t pos = 0;
                while (pos < sv.size()) {
                    uint32_t cp = 0;
                    size_t nx = 0;
                    decode_utf8(sv, pos, cp, nx);
                    if (cp < 512) {
                        raw.push_back(char(cp2b[cp]));
                    } else {
                        raw.append(sv.substr(pos, nx - pos));
                    }
                    pos = nx;
                }
                token_bytes_decoded[i] = std::move(raw);
            } else {
                token_bytes_decoded[i] = tokens[i];
            }
        }
        for (auto& b : special_by_first) {
            std::sort(b.begin(), b.end(), [](const auto& a, const auto& c) {
                if (a.first.size() != c.first.size()) return a.first.size() > c.first.size();
                return a.first < c.first;
            });
        }
    }

    void bpe_piece(std::string_view piece, std::vector<uint32_t>& out) const {
        if (piece.empty()) return;
        const auto& b2s = byte_to_sym_table();
        std::vector<std::string> syms;
        syms.reserve(piece.size());
        for (unsigned char b : piece) syms.push_back(b2s[b]);
        if (syms.size() > 1) {
            while (true) {
                uint32_t best_rank = std::numeric_limits<uint32_t>::max();
                size_t best_i = std::numeric_limits<size_t>::max();
                std::string key;
                for (size_t i = 0; i + 1 < syms.size(); ++i) {
                    std::string k;
                    k.reserve(syms[i].size() + syms[i + 1].size() + 1);
                    k.append(syms[i]);
                    k.push_back('\x01');
                    k.append(syms[i + 1]);
                    auto it = merge_rank.find(k);
                    if (it != merge_rank.end() && it->second < best_rank) {
                        best_rank = it->second;
                        best_i = i;
                        key = std::move(k);
                    }
                }
                if (best_i == std::numeric_limits<size_t>::max()) break;
                syms[best_i] += syms[best_i + 1];
                syms.erase(syms.begin() + int64_t(best_i + 1));
            }
        }
        for (const auto& s : syms) {
            auto it = tok_to_id.find(s);
            if (it != tok_to_id.end()) {
                out.push_back(it->second);
            }
        }
    }

    void encode_plain(std::string_view text, std::vector<uint32_t>& out) const {
        size_t pos = 0;
        const size_t n = text.size();
        while (pos < n) {
            size_t end = next_piece_end(text, pos);
            if (end <= pos) end = pos + 1;
            bpe_piece(text.substr(pos, end - pos), out);
            pos = end;
        }
    }

    std::string decode_normal(uint32_t id) const {
        if (id < token_bytes_decoded.size()) return token_bytes_decoded[id];
        return {};
    }
};

MgTokenizer::MgTokenizer() : impl_(std::make_unique<Impl>()) {}
MgTokenizer::~MgTokenizer() = default;

bool MgTokenizer::loaded() const { return impl_ && impl_->has_tokenizer; }
int MgTokenizer::vocab_size() const { return int(impl_->tokens.size()); }
uint32_t MgTokenizer::bos_id() const { return impl_->bos; }
uint32_t MgTokenizer::eos_id() const { return impl_->eos; }
uint32_t MgTokenizer::eot_id() const { return impl_->eot; }
uint32_t MgTokenizer::pad_id() const { return impl_->pad; }
bool MgTokenizer::add_bos() const { return impl_->add_bos_token; }
const std::string& MgTokenizer::chat_template() const { return impl_->chat_template; }

bool MgTokenizer::is_special(uint32_t id) const {
    return id < impl_->token_type.size() && impl_->token_type[id] != 1;
}

bool MgTokenizer::load_from_gguf(const MgGgufFile& f, std::string& err) {
    try {
        auto& im = *impl_;
        const MgKv* tok_kv = f.find_kv("tokenizer.ggml.tokens");
        if (!tok_kv || !tok_kv->is_array || tok_kv->strs.empty()) {
            err = "missing tokenizer.ggml.tokens";
            return false;
        }
        im.tokens = tok_kv->strs;
        const MgKv* type_kv = f.find_kv("tokenizer.ggml.token_type");
        if (type_kv && type_kv->is_array) {
            im.token_type.resize(type_kv->ints.size());
            for (size_t i = 0; i < type_kv->ints.size(); ++i)
                im.token_type[i] = uint8_t(type_kv->ints[i]);
        }
        const MgKv* merges_kv = f.find_kv("tokenizer.ggml.merges");
        if (merges_kv && merges_kv->is_array) {
            im.merge_rank.reserve(merges_kv->strs.size() * 2);
            for (uint32_t i = 0; i < merges_kv->strs.size(); ++i) {
                const std::string& m = merges_kv->strs[i];
                const size_t sp = m.find(' ');
                if (sp == std::string::npos) continue;
                std::string key;
                key.reserve(m.size());
                key.append(m, 0, sp);
                key.push_back('\x01');
                key.append(m, sp + 1, std::string::npos);
                im.merge_rank.emplace(std::move(key), i);
            }
        }
        uint64_t u = 0;
        if (f.get_u64("tokenizer.ggml.bos_token_id", u)) im.bos = uint32_t(u);
        if (f.get_u64("tokenizer.ggml.eos_token_id", u)) im.eos = uint32_t(u);
        if (f.get_u64("tokenizer.ggml.eot_token_id", u)) im.eot = uint32_t(u);
        if (f.get_u64("tokenizer.ggml.padding_token_id", u)) im.pad = uint32_t(u);
        bool b = true;
        if (f.get_bool("tokenizer.ggml.add_bos_token", b)) im.add_bos_token = b;
        f.get_string("tokenizer.chat_template", im.chat_template);
        im.build_indexes();
        im.has_tokenizer = !im.tokens.empty();
        return im.has_tokenizer;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

std::string MgTokenizer::token_bytes(uint32_t id) const {
    if (id >= impl_->token_bytes_decoded.size()) return {};
    return impl_->token_bytes_decoded[id];
}

std::vector<uint32_t> MgTokenizer::tokenize(std::string_view text, bool add_special,
                                            bool parse_special) const {
    std::vector<uint32_t> out;
    if (!loaded()) return out;
    const auto& im = *impl_;
    if (add_special && im.add_bos_token) out.push_back(im.bos);
    if (!parse_special || im.specials.empty()) {
        im.encode_plain(text, out);
        return out;
    }
    size_t pos = 0;
    size_t data_start = 0;
    const size_t n = text.size();
    while (pos < n) {
        const uint8_t b = uint8_t(text[pos]);
        uint32_t hit_id = 0;
        size_t hit_len = 0;
        if (b < im.special_by_first.size()) {
            for (const auto& cand : im.special_by_first[b]) {
                if (cand.first.size() <= n - pos &&
                    text.compare(pos, cand.first.size(), cand.first) == 0) {
                    hit_id = cand.second;
                    hit_len = cand.first.size();
                    break;
                }
            }
        }
        if (hit_len > 0) {
            if (pos > data_start) {
                im.encode_plain(text.substr(data_start, pos - data_start), out);
            }
            out.push_back(hit_id);
            pos += hit_len;
            data_start = pos;
        } else {
            ++pos;
        }
    }
    if (data_start < n) im.encode_plain(text.substr(data_start, n - data_start), out);
    return out;
}

std::string MgTokenizer::detokenize(const std::vector<uint32_t>& ids, bool render_special,
                                    bool skip_bos_eos) const {
    std::string out;
    if (!loaded()) return out;
    const auto& im = *impl_;
    for (uint32_t id : ids) {
        if (skip_bos_eos && (id == im.bos || id == im.eos || id == im.pad)) continue;
        if (is_special(id)) {
            if (render_special && id < im.tokens.size()) out += im.tokens[id];
            continue;
        }
        out += im.decode_normal(id);
    }
    return out;
}

}  // namespace mg
