#pragma once
// Unified request-boundary tokenizer contract (v1.2 Phase 2A).
//
// Dependency-free host interface implemented by thin family adapters. The
// contract is only used at HTTP request/response boundaries; it adds no
// virtual call to any token decode loop. Family adapters live in their own
// isolated modules (zero cross-family includes):
//
// Phase 2A (implemented in tokenizer_contract.cpp):
//   Qwen4TokenizerAdapter(const q4::server::Tokenizer&)
//     encode(text, add_special) -> encode_segment(text, add_special)
//     decode(ids, skip_special)  -> decode(filtered uint32 ids)
//     decode_piece(id)           -> token_text(id)
//     vocab_size()               -> tok.vocab_size()
//     eos_token_id()             -> tok.id_endoftext()
//     is_stop_token(id)          -> id == id_endoftext() || id == id_im_end()
//     name()                     -> "qwen4"
//
// Phase 2B adapter signatures (documented here, implemented in each family):
//   M5TokenizerAdapter(const m5::M5TekkenTokenizer&)
//     encode(text, add_special) -> tokenize(text, add_special, true, true)
//     decode(ids, skip_special)  -> detokenize(ids, !skip_special, true)
//     decode_piece(id)           -> token_bytes(id) (UTF-8 sanitized)
//     vocab_size()               -> int32_t(tok.vocab_size())
//     eos_token_id()             -> int32_t(tok.eos_id())
//     is_stop_token(id)          -> id == int32_t(tok.eos_id()) (plus pad/BOS ignored ids)
//     name()                     -> "mistral5"
//   MgTokenizerAdapter(const mg::MgTokenizer&)
//     encode(text, add_special) -> tokenize(text, add_special, true)
//     decode(ids, skip_special)  -> detokenize(ids, skip_special)
//     decode_piece(id)           -> token_text(id)
//     vocab_size()               -> int32_t(tok.vocab_size())
//     eos_token_id()             -> 200001 (kTokEos)
//     is_stop_token(id)          -> id == 200001 || id == 200008 (kTokEos/kTokEot)
//     name()                     -> "muse_glimmer"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace q4::server {

class Tokenizer;  // Qwen4 tokenizer; forward-declared to keep this header isolated.

class ITokenizer {
public:
    virtual ~ITokenizer() = default;
    virtual std::vector<int32_t> encode(std::string_view text, bool add_special = false) const = 0;
    virtual std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const = 0;
    virtual std::string decode_piece(int32_t id) const = 0;
    virtual int32_t vocab_size() const = 0;
    virtual int32_t eos_token_id() const = 0;
    virtual bool is_stop_token(int32_t id) const = 0;
    virtual std::string_view name() const = 0;
};

class Qwen4TokenizerAdapter final : public ITokenizer {
public:
    explicit Qwen4TokenizerAdapter(const Tokenizer& tokenizer) : tok_(tokenizer) {}

    std::vector<int32_t> encode(std::string_view text, bool add_special = false) const override;
    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const override;
    std::string decode_piece(int32_t id) const override;
    int32_t vocab_size() const override;
    int32_t eos_token_id() const override;
    bool is_stop_token(int32_t id) const override;
    std::string_view name() const override;

private:
    const Tokenizer& tok_;
};

}  // namespace q4::server
