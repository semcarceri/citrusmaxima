#pragma once
// GPT-2/llama4 byte-level BPE tokenizer loaded directly from GGUF tokenizer
// metadata (tokenizer.ggml.{tokens,merges,token_type,bos_token_id,...}).
// llama4 uses the GPT-4o / o200k pre-tokenization regex (llama.cpp maps
// tokenizer.ggml.pre="llama4" to LLAMA_VOCAB_PRE_TYPE_GPT4O).
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mg {

class MgGgufFile;

class MgTokenizer {
public:
    MgTokenizer();
    ~MgTokenizer();
    MgTokenizer(const MgTokenizer&) = delete;
    MgTokenizer& operator=(const MgTokenizer&) = delete;

    bool load_from_gguf(const MgGgufFile& f, std::string& err);
    bool loaded() const;

    int vocab_size() const;
    uint32_t bos_id() const;
    uint32_t eos_id() const;
    uint32_t eot_id() const;
    uint32_t pad_id() const;
    bool add_bos() const;
    bool is_special(uint32_t id) const;
    const std::string& chat_template() const;

    // Raw bytes for normal tokens (GPT-2 byte-decoded), literal text for
    // special tokens. Empty for out-of-range ids.
    std::string token_bytes(uint32_t id) const;

    // Encode text. add_special adds BOS; parse_special recognizes control
    // token strings (token_type != 1) before pretokenization.
    std::vector<uint32_t> tokenize(std::string_view text, bool add_special = true,
                                   bool parse_special = true) const;

    // Decode ids to UTF-8. render_special emits literal control token strings.
    std::string detokenize(const std::vector<uint32_t>& ids, bool render_special = false,
                           bool skip_bos_eos = true) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace mg
