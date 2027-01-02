// Phase 8V: multimodal request preparation (image encode + prompt expansion).
#include "vision/multimodal.h"

#include "vision/image_io.h"
#include "vision/vision_encoder.h"

#include <chrono>
#include <cstring>

namespace q4::vision {

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
}  // namespace

bool encode_rgb_image(const VisionWeights& weights, const rgb_image& img,
                      PreparedVisionImage& out, std::string& err,
                      const VisionVramHooks* hooks) {
    out = PreparedVisionImage{};
    out.src_width = img.width;
    out.src_height = img.height;
    const auto t0 = Clock::now();
    prepared_image prep;
    if (!prepare_image(img, weights.geom(), prep, err)) return false;
    out.prepare_ms = ms_since(t0);
    out.width = prep.width;
    out.height = prep.height;
    out.nx = prep.nx;
    out.ny = prep.ny;

    // Phase 12C: transient VRAM borrow request (server engine hook) after the
    // exact patch/token grid is known. Zero-cost when no hook is supplied.
    bool ensured = false;
    if (hooks && hooks->ensure) {
        const uint64_t need = vision_encode_peak_bytes(weights, prep.n_patches);
        if (!hooks->ensure(need, err)) return false;
        ensured = true;
    }
    VisionEncodeResult er;
    std::string verr;
    const bool enc_ok = vision_encode(weights, prep, er, verr);
    if (ensured && hooks->release) {
        std::string rerr;
        if (!hooks->release(rerr)) {
            if (enc_ok) {
                err = "vision vram release: " + rerr;
                return false;
            }
        }
    }
    if (!enc_ok) {
        err = verr;
        return false;
    }
    out.encode_ms = er.encode_ms;
    out.gpu_ms = er.gpu_ms;
    out.peak_alloc_bytes = er.peak_alloc_bytes;
    out.embd = std::move(er.embd);
    return true;
}

bool encode_image_file(const VisionWeights& weights, const std::string& path,
                       PreparedVisionImage& out, std::string& err,
                       const VisionVramHooks* hooks) {
    const auto t0 = Clock::now();
    rgb_image img;
    if (!decode_image_file(path, img, err)) return false;
    const double dec_ms = ms_since(t0);
    if (!encode_rgb_image(weights, img, out, err, hooks)) return false;
    out.decode_ms = dec_ms;
    return true;
}

bool encode_image_ref(const VisionWeights& weights, const std::string& ref,
                      PreparedVisionImage& out, std::string& err,
                      const VisionVramHooks* hooks, const std::string& image_root) {
    const auto t0 = Clock::now();
    rgb_image img;
    if (!decode_image_ref(ref, img, err, image_root)) return false;
    const double dec_ms = ms_since(t0);
    if (!encode_rgb_image(weights, img, out, err, hooks)) return false;
    out.decode_ms = dec_ms;
    return true;
}

bool build_multimodal_prompt_ptrs(const std::vector<uint32_t>& prompt_with_pads,
                                  const std::vector<const PreparedVisionImage*>& images,
                                  std::vector<uint32_t>& expanded_ids, MultimodalInput& mm,
                                  std::string& err) {
    expanded_ids.clear();
    mm = MultimodalInput{};
    size_t n_pads = 0;
    for (uint32_t t : prompt_with_pads)
        if (t == kIdImagePad) ++n_pads;
    if (n_pads != images.size()) {
        err = "multimodal prompt: " + std::to_string(n_pads) + " <|image_pad|> tokens vs " +
              std::to_string(images.size()) + " images";
        return false;
    }
    expanded_ids.reserve(prompt_with_pads.size() + images.size() * 1024);
    mm.token_pos3.reserve(prompt_with_pads.size() * 3 + images.size() * 3072);
    size_t img_idx = 0;
    int text_pos = 0;
    for (uint32_t tok : prompt_with_pads) {
        if (tok == kIdImagePad) {
            const PreparedVisionImage* im = images[img_idx++];
            if (im == nullptr) {
                err = "multimodal prompt: null image entry";
                return false;
            }
            const int R = im->nx * im->ny;
            if (R <= 0 || im->embd.size() != size_t(R) * 2048) {
                err = "multimodal prompt: image has invalid embedding shape";
                return false;
            }
            const int p0 = text_pos;
            MmImageSpan span;
            span.token_start = int(expanded_ids.size());
            span.n_tokens = R;
            span.nx = im->nx;
            span.ny = im->ny;
            span.p0 = p0;
            span.embd = im->embd;
            for (int i = 0; i < R; ++i) {
                expanded_ids.push_back(kIdImagePad);
                mm.token_pos3.push_back(p0);
                mm.token_pos3.push_back(p0 + i / im->nx);
                mm.token_pos3.push_back(p0 + i % im->nx);
            }
            mm.images.push_back(std::move(span));
            text_pos += (im->nx > im->ny) ? im->nx : im->ny;
        } else {
            expanded_ids.push_back(tok);
            mm.token_pos3.push_back(text_pos);
            mm.token_pos3.push_back(text_pos);
            mm.token_pos3.push_back(text_pos);
            ++text_pos;
        }
    }
    mm.next_text_pos = text_pos;
    err.clear();
    return true;
}

bool build_multimodal_prompt(const std::vector<uint32_t>& prompt_with_pads,
                             const std::vector<PreparedVisionImage>& images,
                             std::vector<uint32_t>& expanded_ids, MultimodalInput& mm,
                             std::string& err) {
    std::vector<const PreparedVisionImage*> ptrs;
    ptrs.reserve(images.size());
    for (const auto& im : images) ptrs.push_back(&im);
    return build_multimodal_prompt_ptrs(prompt_with_pads, ptrs, expanded_ids, mm, err);
}

}  // namespace q4::vision
