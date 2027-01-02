#include "server/tokenizer_contract.h"

#include "server/tokenizer.h"

#include <vector>

namespace q4::server {

std::vector<int32_t> Qwen4TokenizerAdapter::encode(std::string_view text, bool add_special) const {
    // Qwen4 has no BOS token; add_special maps to allow_special decoding of
    // special-token literals (e.g. "<|im_end|>") in the input text.
    const std::vector<uint32_t> ids = tok_.encode_segment(text, add_special);
    std::vector<int32_t> out;
    out.reserve(ids.size());
    for (uint32_t id : ids) out.push_back(static_cast<int32_t>(id));
    return out;
}

std::string Qwen4TokenizerAdapter::decode(const std::vector<int32_t>& ids,
                                          bool skip_special) const {
    std::vector<uint32_t> raw;
    raw.reserve(ids.size());
    for (int32_t id : ids) {
        if (id < 0) continue;
        if (skip_special && tok_.is_special(id)) continue;
        raw.push_back(static_cast<uint32_t>(id));
    }
    return tok_.decode(raw);
}

std::string Qwen4TokenizerAdapter::decode_piece(int32_t id) const { return tok_.token_text(id); }

int32_t Qwen4TokenizerAdapter::vocab_size() const { return static_cast<int32_t>(tok_.vocab_size()); }

int32_t Qwen4TokenizerAdapter::eos_token_id() const {
    return static_cast<int32_t>(tok_.id_endoftext());
}

bool Qwen4TokenizerAdapter::is_stop_token(int32_t id) const {
    return id == tok_.id_endoftext() || id == tok_.id_im_end();
}

std::string_view Qwen4TokenizerAdapter::name() const { return "qwen4"; }

}  // namespace q4::server
