#pragma once
// Phase 8V: multimodal request preparation shared by the CLI and server.
//
// Encodes an image reference (file path, data: URI with base64, or raw base64)
// with the on-demand vision tower (0 permanent VRAM) and expands the prompt's
// single <|image_pad|> placeholders into the Qwen4 token/position layout:
//   * text token at text position p:        (t,h,w) = (p, p, p), p += 1
//   * image row i (0..nx*ny-1) at p0:       (p0, p0 + i/nx, p0 + i%nx),
//     text position advances by max(nx, ny) after the image (mtmd M-RoPE rule)
//   * next_text_pos = text position after the last prompt token

#include "runtime/citrus_engine.h"
#include "vision/vision_model.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace q4::vision {

inline constexpr uint32_t kIdVisionStart = 248053;
inline constexpr uint32_t kIdVisionEnd = 248054;
inline constexpr uint32_t kIdVisionPad = 248055;
inline constexpr uint32_t kIdImagePad = 248056;
inline constexpr uint32_t kIdVideoPad = 248057;

struct PreparedVisionImage {
    int src_width = 0, src_height = 0;
    int width = 0, height = 0;  // resized
    int nx = 0, ny = 0;
    double decode_ms = 0.0;
    double prepare_ms = 0.0;
    double encode_ms = 0.0;
    double gpu_ms = 0.0;
    uint64_t peak_alloc_bytes = 0;
    std::vector<float> embd;  // [nx*ny][out_hidden] FP32
};

// Phase 12C: optional transient-VRAM hooks around the vision encode.
//   ensure(peak_bytes, err): runs after prepare_image (so the exact patch /
//     token counts are known) and before vision_encode allocates any GPU
//     scratch. When free VRAM < peak + 64 MiB the server engine FIRST yields
//     lendable hot-expert tail VM chunks (KV pages untouched, kv_reset_epoch
//     unchanged, so prefix anchors survive new-image requests); reclaiming
//     grown KV is only a last resort when yielding all lendable experts
//     cannot fit the encode.
//   release(err): runs after vision_encode has freed every device buffer (on
//     both success and failure), restoring exactly the borrowed hot-expert
//     slots before any LLM token runs.
// When ensure is not provided, encode behavior is bit-identical to before.
struct VisionVramHooks {
    std::function<bool(uint64_t needed_bytes, std::string& err)> ensure;
    std::function<bool(std::string& err)> release;
};

bool encode_rgb_image(const VisionWeights& weights, const rgb_image& img,
                      PreparedVisionImage& out, std::string& err,
                      const VisionVramHooks* hooks = nullptr);
bool encode_image_file(const VisionWeights& weights, const std::string& path,
                       PreparedVisionImage& out, std::string& err,
                       const VisionVramHooks* hooks = nullptr);
bool encode_image_ref(const VisionWeights& weights, const std::string& ref,
                      PreparedVisionImage& out, std::string& err,
                      const VisionVramHooks* hooks = nullptr,
                      const std::string& image_root = "");

// Expands prompt_with_pads (exactly one <|image_pad|> per image, in reading
// order) into expanded_ids and builds the engine's MultimodalInput.
bool build_multimodal_prompt(const std::vector<uint32_t>& prompt_with_pads,
                             const std::vector<PreparedVisionImage>& images,
                             std::vector<uint32_t>& expanded_ids, MultimodalInput& mm,
                             std::string& err);
// Pointer overload: avoids copying cached PreparedVisionImage entries into a
// temporary vector (the caller keeps the pointed-to images alive during call).
bool build_multimodal_prompt_ptrs(const std::vector<uint32_t>& prompt_with_pads,
                                  const std::vector<const PreparedVisionImage*>& images,
                                  std::vector<uint32_t>& expanded_ids, MultimodalInput& mm,
                                  std::string& err);

}  // namespace q4::vision
