#pragma once
// Muse Glimmer 1.5 30B GSQ-RCO IQ3_XXS exact configuration constants.
// Values match the GGUF metadata (verified by citrus_mg_loader_test).
#include <cstdint>

namespace mg {

// Text backbone hyperparameters (Muse-Glimmer-1.5-30B).
constexpr int kHidden = 6656;         // embedding_length H
constexpr int kFfn = 19968;           // feed_forward_length F
constexpr int kLayers = 52;           // block_count L
constexpr int kQHeads = 32;           // head_count Nh
constexpr int kKVHeads = 2;           // head_count_kv Nkv
constexpr int kHeadDim = 128;         // key/value length Dh
constexpr int kVocab = 202048;        // vocab_size V
constexpr int kSwaWindow = 2048;      // sliding_window W
constexpr int kGqa = kQHeads / kKVHeads;  // 16
constexpr int kQDim = kQHeads * kHeadDim;  // 4096
constexpr int kKVDim = kKVHeads * kHeadDim;  // 256

constexpr float kEpsPre = 1e-5f;
constexpr float kEpsPost = 1e-8f;
constexpr float kRopeTheta = 500000.0f;
constexpr float kQkScale = 3.87f;      // attn_q_norm.weight constant
constexpr float kKkScale = 1.0f;       // attn_k_norm.weight constant
// 1 / sqrt(26); float32 nearest matches GGUF KV muse-glimmer.logit_scale.
constexpr float kLogitScale = 0.19611613513818404f;
constexpr float kLogitSoftcap = 20.0f;
constexpr float kAttnScale = 0.08838834764831845f;  // 1 / sqrt(128)

// Special token ids.
constexpr uint32_t kTokBos = 200000;
constexpr uint32_t kTokEos = 200001;
constexpr uint32_t kTokEom = 200007;
constexpr uint32_t kTokEot = 200008;
constexpr uint32_t kTokPad = 200018;
constexpr uint32_t kTokImage = 200090;
constexpr uint32_t kTokVideo = 200091;
constexpr uint32_t kTokPatch = 200092;

// sliding_window_pattern[52]: [T,T,T,F] x 13; global (NoPE) at 3,7,...,51.
inline constexpr bool kSlidingWindowPattern[kLayers] = {
    true, true, true, false, true, true, true, false, true, true, true, false,
    true, true, true, false, true, true, true, false, true, true, true, false,
    true, true, true, false, true, true, true, false, true, true, true, false,
    true, true, true, false, true, true, true, false, true, true, true, false,
    true, true, true, false,
};

inline constexpr bool mg_is_swa(int layer) {
    return layer >= 0 && layer < kLayers && kSlidingWindowPattern[layer];
}

// Per-layer tensor counts: 14 tensors x 52 = 728, plus 3 global = 731.
constexpr int kMainTensorCount = 731;
constexpr int kMainKvCount = 42;

// DFlash-2 drafter (dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf).
namespace dflash {

constexpr int kLayers = 5;
constexpr int kQHeads = 32;
constexpr int kKVHeads = 8;          // GQA 4:1
constexpr int kHeadDim = 128;
constexpr int kBlockSize = 16;       // draft block width
constexpr int kConvKernel = 2;
constexpr int kConvGroup = 16;       // groups = 6656/16 = 416
constexpr int kConvSides = 2;        // prepare/finish
constexpr int kConvTaps = 2;         // conv_kernel
constexpr int kConvProjRows = kConvSides * kConvTaps * (kHidden / kConvGroup);  // 1664
constexpr int kSelectorRank = 256;
constexpr int kSelectorTopK = 16;
constexpr int kSwaWindow = 2048;
constexpr int kMaskToken = 201818;
constexpr int kKVHeadsTotal = kKVHeads * kHeadDim;  // 1024
constexpr int kFcOut = kLayers * kHidden;           // 33280
// GGUF stores 1-indexed target_layers [2,14,26,38,50]; hidden states after
// 0-indexed target layers [1,13,25,37,49].
constexpr int kTargetLayers[kLayers] = {1, 13, 25, 37, 49};
constexpr int kTargetLayers1Based[kLayers] = {2, 14, 26, 38, 50};

constexpr int kTensorCount = 81;
constexpr int kKvCount = 44;

}  // namespace dflash

// Expected main tensor roles (73 names per layer x 14 tensors + 3 global).
// Used for validation in mg_model.cpp.
enum class MainTensorRole : int {
    AttnNorm = 0,
    AttnQ,
    AttnK,
    AttnV,
    AttnGate,
    AttnQNorm,
    AttnKNorm,
    AttnOutput,
    PostAttnNorm,
    FfnNorm,
    FfnGate,
    FfnUp,
    FfnDown,
    PostFfnNorm,
    Count
};

}  // namespace mg
