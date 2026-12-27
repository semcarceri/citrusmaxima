#pragma once
// Qwen4 EXL3 Layer-0 metadata loader built on the zero-copy safetensors reader.

#include "format/safetensors.h"

#include <array>
#include <cstdint>
#include <string>

namespace q4 {

struct Exl3MatrixHost {
    const uint16_t* trellis = nullptr;  // packed int16 words [I/16][O/16][16*K]
    const uint16_t* suh = nullptr;      // f16 bits [I]
    const uint16_t* svh = nullptr;      // f16 bits [O]
    int I = 0;
    int O = 0;
    int bits = 0;       // rate K (integer; routed experts here are 4)
    int tile_words = 0; // 16 * bits uint16 words per 16x16 tile
    int64_t tensor_offset = 0;  // absolute location for alignment diagnostics
    int shard_slot = -1;

    uint64_t trellis_bytes() const { return uint64_t(I / 16) * uint64_t(O / 16) * uint64_t(tile_words) * 2ull; }
    uint64_t total_bytes() const { return trellis_bytes() + uint64_t(I + O) * 2ull; }
};

struct ExpertHost {
    int expert_id = -1;
    Exl3MatrixHost gate;
    Exl3MatrixHost up;
    Exl3MatrixHost down;
};

struct HcHost {
    const uint16_t* down = nullptr;    // [R, 4*E] f16 (input_mix_weight_down.weight)
    const uint16_t* up = nullptr;      // [4*E, R] f16 (input_mix_weight_up.weight)
    const uint16_t* inject = nullptr;  // [4, 4*E] f16 (block_inject_weight.weight)
    const uint16_t* norm = nullptr;    // [4*E] f16   (hc_norm.weight, Gemma 1+w)
    int R = 256;
    int E = 2048;
    int HC = 4;
};

struct Layer0Model {
    static constexpr int kHidden = 2048;
    static constexpr int kInter = 512;
    static constexpr int kExperts = 256;
    static constexpr int kTopK = 8;
    static constexpr int kHc = 4;
    static constexpr int kHcRank = 256;

    SafetensorsCollection ckpt;
    std::array<ExpertHost, kExperts> experts;
    HcHost hc_mlp;
    HcHost hc_attn;
    const uint16_t* router = nullptr;  // [256, 2048] f16
    int8_t alignment_check = 0;
};

// Loads all 256 Layer-0 routed experts (gate/up/down), both Layer-0 HC mixers,
// and the Layer-0 router from the EXL3 model directory. Zero-copy views into
// mmap'd shards. Returns false with diagnostic in err on any schema mismatch.
bool load_layer0_model(const std::string& model_dir, Layer0Model& out, std::string& err);

}  // namespace q4
