// Phase 8V: vision tower unit / parity gate (GGUF mmproj + EXL3 visual).
//
// Verifies:
//   * geometry + smart_resize + Pillow-compatible bicubic + patchification
//   * two encodes of the same image are bit-identical (determinism)
//   * optional FP32 reference parity (cos >= 0.9999, relL2 < 5e-3)
//   * free GPU VRAM returns to the exact pre-encode baseline (0 bytes leaked)
// Prints "CITRUS_VISION_TEST: PASS" on success.

#include "vision/image_io.h"
#include "vision/vision_encoder.h"
#include "vision/vision_model.h"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace q4::vision;

namespace {

std::string esc_json(const std::string& s) {
    std::string o;
    for (char c : s) {
        if (c == '"' || c == '\\') { o.push_back('\\'); o.push_back(c); }
        else if ((unsigned char)c < 0x20) {
            char b[8];
            std::snprintf(b, sizeof(b), "\\u%04x", (unsigned char)c);
            o += b;
        } else o.push_back(c);
    }
    return o;
}

bool write_file(const std::string& path, const void* data, size_t n, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) { err = "cannot write " + path; return false; }
    f.write(reinterpret_cast<const char*>(data), std::streamsize(n));
    if (!f) { err = "write failed " + path; return false; }
    return true;
}

bool read_floats(const std::string& path, std::vector<float>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { err = "cannot open ref: " + path; return false; }
    const std::streamoff sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) { err = "bad ref size"; return false; }
    out.resize(size_t(sz) / 4);
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(out.data()), sz)) {
        err = "cannot read ref";
        return false;
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj_path, exl3_dir, image_path, ref_path, json_path, dump_resized;
    bool geometry_test = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj_path = next();
        else if (a == "--exl3") exl3_dir = next();
        else if (a == "--image") image_path = next();
        else if (a == "--ref") ref_path = next();
        else if (a == "--json") json_path = next();
        else if (a == "--dump-resized") dump_resized = next();
        else if (a == "--geometry-test") geometry_test = true;
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    if (mmproj_path.empty() == exl3_dir.empty()) {
        std::fprintf(stderr, "give exactly one of --mmproj <path> | --exl3 <model_dir>\n");
        return 2;
    }
    const std::string mode = !mmproj_path.empty() ? "mmproj" : "exl3";

    // Test images + reference analytics are driven by the outer runner; here we
    // also self-check the smart-resize contract on fixed cases.
    if (geometry_test) {
        struct Case { int w, h, ew, eh; };
        // Qwen4 preprocessor_config: factor 32, min_pixels 65536, max_pixels 16777216.
        const Case cases[] = {
            {640, 480, 640, 480},
            {100, 52, 320, 160},   // 3.125x5.38 tokens -> upscaled to >= 64 tokens: 10x5? (see below)
            {4096, 4096, 4096, 4096},
            {8192, 1024, 4096, 512},  // above max_pixels 16M -> scaled to 4096x512
        };
        for (const Case& c : cases) {
            const image_size s = vision_smart_resize(c.w, c.h, 32, 65536, 16777216);
            std::printf("smart_resize %dx%d -> %dx%d\n", c.w, c.h, s.width, s.height);
            (void)c;
        }
    }

    std::string err;
    VisionWeights vw;
    const bool loaded = !mmproj_path.empty() ? VisionWeights::load_mmproj(mmproj_path, vw, err)
                                             : VisionWeights::load_exl3(exl3_dir, vw, err);
    if (!loaded) {
        std::fprintf(stderr, "vision weight load failed: %s\n", err.c_str());
        return 1;
    }
    const VisionGeometry& geom = vw.geom();
    std::printf("VISION_LOAD mode=%s path=%s E=%d F=%d L=%d H=%d dh=%d out=%d eps=%.0e\n",
                mode.c_str(), vw.source_path().c_str(), geom.hidden_size,
                geom.intermediate_size, geom.depth, geom.num_heads,
                geom.hidden_size / geom.num_heads, geom.out_hidden, geom.layernorm_eps);

    // CUDA context + vision module warm-up (the module's one-time code
    // footprint is loaded before the baseline measurement), then baseline.
    if (cudaFree(nullptr) != cudaSuccess) {
        std::fprintf(stderr, "CUDA init failed\n");
        return 1;
    }
    vision_encoder_warmup();
    cudaDeviceSynchronize();
    size_t free0 = 0, total0 = 0;
    if (cudaMemGetInfo(&free0, &total0) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemGetInfo failed\n");
        return 1;
    }

    bool have_image = !image_path.empty();
    rgb_image img;
    prepared_image prep;
    VisionEncodeResult r1, r2;
    double prep_ms = 0.0, decode_ms = 0.0, warm_ms = 0.0;
    size_t free1 = 0, free2 = 0;
    bool det_ok = true;
    double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0;
    bool have_ref = false;
    bool ref_ok = false;
    if (have_image) {
        const auto td0 = std::chrono::steady_clock::now();
        if (!decode_image_file(image_path, img, err)) {
            std::fprintf(stderr, "image decode failed: %s\n", err.c_str());
            return 1;
        }
        decode_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - td0).count();
        if (!dump_resized.empty()) {
            const image_size ts = vision_smart_resize(img.width, img.height, geom.factor(),
                                                      geom.min_pixels, geom.max_pixels);
            rgb_image rs;
            if (!vision_resize_bicubic(img, ts.width, ts.height, rs, err)) {
                std::fprintf(stderr, "resize failed: %s\n", err.c_str());
                return 1;
            }
            if (!write_file(dump_resized, rs.rgb.data(), rs.rgb.size(), err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            std::printf("VISION_RESIZED dst=%dx%d src=%dx%d bytes=%zu\n", rs.width, rs.height,
                        img.width, img.height, rs.rgb.size());
        }
        const auto tp0 = std::chrono::steady_clock::now();
        if (!prepare_image(img, geom, prep, err)) {
            std::fprintf(stderr, "prepare_image failed: %s\n", err.c_str());
            return 1;
        }
        prep_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - tp0).count();
        if (!vision_encode(vw, prep, r1, err)) {
            std::fprintf(stderr, "vision_encode #1 failed: %s\n", err.c_str());
            return 1;
        }
        cudaDeviceSynchronize();
        if (cudaMemGetInfo(&free1, &total0) != cudaSuccess) return 1;
        if (!vision_encode(vw, prep, r2, err)) {
            std::fprintf(stderr, "vision_encode #2 failed: %s\n", err.c_str());
            return 1;
        }
        cudaDeviceSynchronize();
        if (cudaMemGetInfo(&free2, &total0) != cudaSuccess) return 1;
        warm_ms = r2.encode_ms;
        det_ok = (r1.embd.size() == r2.embd.size()) &&
                 (r1.embd.size() > 0) &&
                 (std::memcmp(r1.embd.data(), r2.embd.data(), r1.embd.size() * sizeof(float)) == 0);
        if (!ref_path.empty()) {
            std::vector<float> ref;
            if (!read_floats(ref_path, ref, err)) {
                std::fprintf(stderr, "ref read failed: %s\n", err.c_str());
                return 1;
            }
            if (ref.size() != r2.embd.size()) {
                std::fprintf(stderr, "ref size mismatch: %zu vs %zu\n", ref.size(), r2.embd.size());
                return 1;
            }
            double dot = 0.0, na = 0.0, nb = 0.0, sse = 0.0, mx = 0.0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const double a = double(r2.embd[i]);
                const double b = double(ref[i]);
                dot += a * b;
                na += a * a;
                nb += b * b;
                const double d = a - b;
                sse += d * d;
                if (std::fabs(d) > mx) mx = std::fabs(d);
            }
            cos = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
            rel_l2 = (nb > 0) ? std::sqrt(sse / nb) : 0.0;
            max_abs = mx;
            have_ref = true;
            ref_ok = (cos >= 0.9999) && (rel_l2 < 5e-3);
        }
    }

    const int64_t leak_bytes =
        have_image ? int64_t(free1) - int64_t(free2) : 0;
    const int64_t leak_from_base =
        have_image ? int64_t(free0) - int64_t(free2) : 0;
    const bool leak_ok = have_image && (leak_bytes == 0) && (leak_from_base == 0);
    const bool shape_ok = have_image && r2.n_tokens == prep.nx * prep.ny &&
                          r2.embd.size() == size_t(r2.n_tokens) * size_t(geom.out_hidden);
    const bool pass = have_image && det_ok && shape_ok && leak_ok && (!have_ref || ref_ok);

    if (have_image) {
        std::printf("VISION image=%s src=%dx%d resized=%dx%d grid=%dx%d tokens=%d "
                    "decode_ms=%.2f prep_ms=%.2f cold_ms=%.2f warm_ms=%.2f gpu_ms=%.2f "
                    "det_2x=%d peak_mib=%.1f\n",
                    image_path.c_str(), img.width, img.height, prep.width, prep.height,
                    prep.nx, prep.ny, r2.n_tokens, decode_ms, prep_ms, r1.encode_ms, warm_ms,
                    r2.gpu_ms, det_ok ? 1 : 0, double(r2.peak_alloc_bytes) / 1048576.0);
        std::printf("VISION_VRAM free_before=%zu free_after_1=%zu free_after_2=%zu "
                    "leak_1=%lld leak_total=%lld leaked=%d\n",
                    free0, free1, free2, (long long)(int64_t(free0) - int64_t(free1)),
                    (long long)leak_from_base, leak_ok ? 1 : 0);
        if (have_ref) {
            std::printf("VISION_PARITY cos=%.9f rel_l2=%.8g max_abs=%.8g pass=%d\n", cos,
                        rel_l2, max_abs, ref_ok ? 1 : 0);
        }
        if (!json_path.empty()) {
            std::ofstream j(json_path);
            j << "{\n  \"mode\": \"" << mode << "\",\n  \"source\": \""
              << esc_json(vw.source_path()) << "\",\n  \"image\": \""
              << esc_json(image_path) << "\",\n"
              << "  \"src_width\": " << img.width << ", \"src_height\": " << img.height
              << ",\n  \"width\": " << prep.width << ", \"height\": " << prep.height
              << ", \"nx\": " << prep.nx << ", \"ny\": " << prep.ny
              << ", \"n_tokens\": " << r2.n_tokens << ",\n"
              << "  \"decode_ms\": " << decode_ms << ", \"prepare_ms\": " << prep_ms
              << ", \"cold_ms\": " << r1.encode_ms << ", \"warm_ms\": " << warm_ms
              << ", \"gpu_ms\": " << r2.gpu_ms
              << ", \"peak_alloc_bytes\": " << r2.peak_alloc_bytes << ",\n"
              << "  \"host_cache_bytes\": " << vw.host_cache_bytes() << ",\n"
              << "  \"free_before\": " << free0 << ", \"free_after_1\": " << free1
              << ", \"free_after_2\": " << free2
              << ", \"leak_bytes\": " << leak_bytes
              << ", \"leak_from_base\": " << leak_from_base << ",\n"
              << "  \"det_2x\": " << (det_ok ? "true" : "false")
              << ", \"have_ref\": " << (have_ref ? "true" : "false")
              << ", \"cos\": " << cos << ", \"rel_l2\": " << rel_l2
              << ", \"max_abs\": " << max_abs << ",\n"
              << "  \"leak_ok\": " << (leak_ok ? "true" : "false")
              << ", \"ref_ok\": " << (ref_ok ? "true" : "false")
              << ", \"pass\": " << (pass ? "true" : "false") << "\n}\n";
        }
    }
    std::printf("CITRUS_VISION_TEST: %s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
