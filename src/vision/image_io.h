#pragma once
// Phase 8V: image decode + Qwen4 image preprocessing (pure host C++20).
//
// Pipeline (matches Qwen4VLProcessor / Qwen2VLImageProcessorFast):
//   bytes -> RGB8 -> smart_resize (factor 32; preprocessor_config size
//   shortest_edge/longest_edge) -> Pillow-compatible bicubic resize
//   (22-bit fixed point, horizontal then vertical) -> normalize with
//   image_mean/image_std -> im2col patches in 2x2 merge order.
//
// PNG/JPEG/BMP/PNM decoding uses the vendored public-domain stb_image.h
// (v2.30). No other external dependencies.

#include <cstdint>
#include <string>
#include <vector>

namespace q4::vision {

struct rgb_image {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;  // height * width * 3, row major, top first
};

struct image_size {
    int width = 0;
    int height = 0;
};

// Geometry + preprocessing constants for Qwen4-35B-A3B's vision tower.
struct VisionGeometry {
    int patch_size = 16;
    int spatial_merge = 2;
    int temporal_patch = 2;
    int in_channels = 3;
    int hidden_size = 1152;       // E
    int num_heads = 16;           // d_head = 72
    int depth = 27;
    int intermediate_size = 4304; // F (logical; EXL3 stores 4352 padded)
    int pos_count = 2304;         // learned position table rows (48 x 48)
    int pos_side = 48;
    int out_hidden = 2048;
    float layernorm_eps = 1e-6f;
    // preprocessor_config.json: size { shortest_edge: 65536, longest_edge: 16777216 }
    int min_pixels = 65536;
    int max_pixels = 16777216;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
    int factor() const { return patch_size * spatial_merge; }
};

// Raw bytes -> RGB8 (PNG/JPEG/BMP/PNM via stb_image).
bool decode_image_memory(const uint8_t* data, size_t len, rgb_image& out, std::string& err);
bool decode_image_file(const std::string& path, rgb_image& out, std::string& err);

// Base64 / data URI helpers.
bool base64_decode(const std::string& in, std::vector<uint8_t>& out, std::string& err);
// Resolves an image reference to the raw encoded image bytes (data URI base64
// payload, local file contents, or raw base64 payload) without decoding pixels.
// Used for content-hash vision embedding cache keys.
//
// Security policy (fail-closed): local file paths and file:// URLs are refused
// unless `image_root` is non-empty. When `image_root` is set, both the root and
// target are canonicalized (all symlinks resolved) and the target must be a
// regular file strictly inside `image_root`. Data URIs and raw base64 payloads
// are always accepted. Error strings never echo filesystem paths.
bool resolve_image_ref_bytes(const std::string& ref, std::vector<uint8_t>& bytes,
                             std::string& err, const std::string& image_root = "");
// Accepts "data:image/...;base64,....", a local path/file:// (only under
// `image_root`), or raw base64.
bool decode_image_ref(const std::string& ref, rgb_image& out, std::string& err,
                      const std::string& image_root = "");

// Smart resize (Qwen2VLImageProcessorFast / Qwen4 preprocessor_config.json):
// factor = patch * merge; double arithmetic, round half to even.
image_size vision_smart_resize(int width, int height, int factor, int min_pixels, int max_pixels);

// Pillow-compatible bicubic resize (Pillow's BICUBIC, a = -0.5, 22-bit fixed
// point weights, horizontal pass then vertical; skipped when size matches).
bool vision_resize_bicubic(const rgb_image& src, int width, int height, rgb_image& dst,
                           std::string& err);

// Normalized patches in 2x2 merge order:
//   rows = (gx/2)*(gy/2)*4 where gx = width/patch, gy = height/patch
//   row i holds (c, kh, kw) for 16x16x3 = 768 floats (c outermost, kw fastest).
struct prepared_image {
    int src_width = 0, src_height = 0;
    int width = 0, height = 0;
    int gx = 0, gy = 0;   // patch grid (across, down)
    int nx = 0, ny = 0;   // token grid (across, down)
    int n_patches = 0;
    std::vector<float> patches;  // [n_patches][3*patch*patch]
};

bool prepare_image(const rgb_image& src, const VisionGeometry& geom, prepared_image& out,
                   std::string& err);

}  // namespace q4::vision
