// Phase M5-4: standalone verification & benchmark binary for the M5 Pixtral
// vision encoder (Q8_0 + BF16 mmproj, 0 permanent VRAM).
//
// Examples:
//   citrus_m5_vision_test --mmproj PATH --validate
//   citrus_m5_vision_test --mmproj PATH --selftest
//   citrus_m5_vision_test --mmproj PATH --image ref.png --dump-emb out.f32
//   citrus_m5_vision_test --mmproj PATH --image-ref "data:image/png;base64,..."
//   citrus_m5_vision_test --mmproj PATH --w 224 --h 224 --vram --det2x
//   citrus_m5_vision_test --mmproj PATH --bench-suite
//   citrus_m5_vision_test --mmproj PATH --dump-resized ref.png --dump-raw PATH

#include "m5/m5_vision.h"
#include "vision/image_io.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

namespace {

double now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

size_t cuda_free_bytes() {
    size_t free_b = 0, total_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    return free_b;
}

void fill_gradient(std::vector<uint8_t>& rgb, int w, int h) {
    rgb.resize(size_t(w) * size_t(h) * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t* p = &rgb[(size_t(y) * size_t(w) + size_t(x)) * 3];
            p[0] = uint8_t((x * 255) / std::max(1, w - 1));
            p[1] = uint8_t((y * 255) / std::max(1, h - 1));
            p[2] = uint8_t((x * 3 + y * 7 + ((x * y) >> 5)) & 0xff);
        }
    }
}

bool write_file(const std::string& path, const void* data, size_t n, std::string& err) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open output file: " + path;
        return false;
    }
    f.write(reinterpret_cast<const char*>(data), std::streamsize(n));
    return bool(f);
}

void print_usage(const char* argv0) {
    std::fprintf(stderr,
                 "usage: %s --mmproj PATH [options]\n"
                 "  --validate                 validate mmproj metadata/tensors\n"
                 "  --selftest                 host unit checks (resize plan, prompt expansion)\n"
                 "  --image PATH               encode image file (PNG/JPEG/BMP/PNM)\n"
                 "  --image-ref REF            encode via decode_image_ref (path/data-URI/base64)\n"
                 "  --image-root DIR           allow local --image-ref paths strictly inside DIR\n"
                 "  --w N --h N                synthetic RGB image dimensions\n"
                 "  --dump-emb PATH            write F32 embeddings [rows][3072]\n"
                 "  --dump-meta PATH           write JSON metadata (dims/grid/rows/peak)\n"
                 "  --dump-resized SRC         decode SRC and write Pillow resize reference raw\n"
                 "  --dump-resized-raw PATH    raw RGB destination for --dump-resized\n"
                 "  --f32ref                   run CUDA F32 reference path\n"
                 "  --borrow-scratch           verify encode with caller-provided device scratch\n"
                 "  --vram                     measure cudaMemGetInfo deltas + monitor peak\n"
                 "  --det2x                    run twice and check bit-identical output\n"
                 "  --bench-suite              benchmark standard resolutions\n"
                 "  --bench-res WxH            benchmark one synthetic resolution\n"
                 "  --warm-runs N              warm runs before measured run (default 1)\n"
                 "  --json                     emit one JSON result line\n"
                 "  --verbose                  verbose encoder output\n",
                 argv0);
}

bool selftest() {
    struct PlanCase { int w, h, ew, eh; };
    const PlanCase cases[] = {
        {2560, 1462, 1540, 896}, {3840, 2160, 1540, 868}, {1540, 1540, 1540, 1540},
        {1920, 1080, 1540, 868}, {1024, 1024, 1036, 1036}, {280, 280, 280, 280},
        {224, 224, 224, 224},    {800, 600, 812, 616},    {1, 2000, 28, 1540},
    };
    int fails = 0;
    for (const auto& c : cases) {
        int w = 0, h = 0;
        std::string err;
        if (!m5::m5_vision_resize_plan(c.w, c.h, w, h, err) || w != c.ew || h != c.eh) {
            std::fprintf(stderr, "FAIL resize_plan %dx%d -> %dx%d (expected %dx%d) %s\n",
                         c.w, c.h, w, h, c.ew, c.eh, err.c_str());
            ++fails;
        }
    }
    // Worked grid/row counts from the blueprint.
    struct GridCase { int gh, gw; int64_t rows, slots; };
    const GridCase grids[] = {
        {32, 55, 1791, 1792}, {31, 55, 1735, 1736}, {55, 55, 3079, 3080},
        {31, 55, 1735, 1736}, {3, 4, 14, 15},
    };
    for (const auto& g : grids) {
        const int64_t r = m5::M5VisionEncoder::rows_for_grid(g.gh, g.gw);
        const int64_t s = m5::M5VisionEncoder::expanded_slots_for_grid(g.gh, g.gw);
        if (r != g.rows || s != g.slots) {
            std::fprintf(stderr, "FAIL rows_for_grid(%d,%d)=%lld/%lld expected %lld/%lld\n",
                         g.gh, g.gw, (long long)r, (long long)s, (long long)g.rows,
                         (long long)g.slots);
            ++fails;
        }
    }
    // Prompt expansion: tokens {1, [IMG], 5, [IMG], 2} with two 3x4-grid images.
    {
        std::vector<m5::M5ImageEmbedding> imgs(2);
        for (int k = 0; k < 2; ++k) {
            imgs[k].grid_h = 3;
            imgs[k].grid_w = 4;
            imgs[k].rows.resize(size_t(14) * 3072);
            for (size_t i = 0; i < imgs[k].rows.size(); ++i)
                imgs[k].rows[i] = float(k * 1000 + i);
        }
        const std::vector<uint32_t> in = {1, 10, 5, 10, 2};
        std::vector<uint32_t> out_tok;
        std::vector<m5::M5MmSpan> spans;
        std::string err;
        if (!m5::M5VisionEncoder::expand_image_tokens(in, imgs, out_tok, spans, err)) {
            std::fprintf(stderr, "FAIL expand: %s\n", err.c_str());
            ++fails;
        } else {
            const std::vector<uint32_t> expect = {1};
            // Build expected: 1, 14x0, 13, 5, 14x0, 13, 2
            std::vector<uint32_t> exp = {1};
            exp.insert(exp.end(), 14, 0u);
            exp.push_back(13);
            exp.push_back(5);
            exp.insert(exp.end(), 14, 0u);
            exp.push_back(13);
            exp.push_back(2);
            if (out_tok != exp || spans.size() != 2 || spans[0].start != 1 ||
                spans[0].count != 14 || spans[0].rows != imgs[0].rows.data() ||
                spans[1].start != 17 || spans[1].count != 14 ||
                spans[1].rows != imgs[1].rows.data()) {
                std::fprintf(stderr, "FAIL expand layout: len=%zu spans=%zu\n",
                             out_tok.size(), spans.size());
                ++fails;
            }
        }
        // Mismatched [IMG] count must fail cleanly.
        const std::vector<uint32_t> bad = {1, 10, 10};
        std::vector<m5::M5ImageEmbedding> one(1);
        one[0].grid_h = 3; one[0].grid_w = 4;
        one[0].rows.resize(size_t(14) * 3072);
        if (m5::M5VisionEncoder::expand_image_tokens(bad, one, out_tok, spans, err)) {
            std::fprintf(stderr, "FAIL expand accepted mismatched image count\n");
            ++fails;
        }
    }
    if (fails == 0) std::printf("SELFTEST_OK\n");
    return fails == 0;
}

struct EncodeOutcome {
    m5::M5VisionEncodeResult res;
    double wall_ms = 0.0;
    uint64_t peak_alloc_bytes = 0;
};

bool run_encode(m5::M5VisionEncoder& enc, const std::vector<uint8_t>& rgb, int w, int h,
                EncodeOutcome& out, std::string& err, bool monitor_vram = false,
                uint64_t* observed_peak_drop = nullptr) {
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> max_drop{0};
    size_t base_free = 0;
    std::thread mon;
    if (monitor_vram) {
        base_free = cuda_free_bytes();
        mon = std::thread([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                const size_t f = cuda_free_bytes();
                const uint64_t drop = (f < base_free) ? uint64_t(base_free - f) : 0;
                uint64_t cur = max_drop.load(std::memory_order_relaxed);
                if (drop > cur) max_drop.store(drop, std::memory_order_relaxed);
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        });
    }
    const double t0 = now_ms();
    bool ok = enc.encode_rgb_image_ex(rgb.data(), w, h, out.res, err);
    out.wall_ms = now_ms() - t0;
    if (monitor_vram) {
        stop.store(true);
        mon.join();
        *observed_peak_drop = max_drop.load();
    }
    if (ok) {
        size_t bad = 0;
        for (float v : out.res.emb_rows) {
            if (!std::isfinite(v)) ++bad;
        }
        if (bad != 0) {
            err = "encoder output contains " + std::to_string(bad) + " non-finite values";
            ok = false;
        }
    }
    out.peak_alloc_bytes = out.res.peak_device_bytes;
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    std::string mmproj;
    bool do_validate = false, do_selftest = false, do_vram = false, do_det2x = false;
    bool do_bench_suite = false, json_out = false, verbose = false, f32ref = false;
    bool borrow_scratch = false;
    std::string image_path, image_ref, image_root, dump_emb, dump_meta;
    std::string dump_resized, dump_resized_raw;
    int w = 0, h = 0;
    int warm_runs = 1;
    int bench_w = 0, bench_h = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mmproj") mmproj = need("--mmproj");
        else if (a == "--validate") do_validate = true;
        else if (a == "--selftest") do_selftest = true;
        else if (a == "--image") image_path = need("--image");
        else if (a == "--image-ref") image_ref = need("--image-ref");
        else if (a == "--image-root") image_root = need("--image-root");
        else if (a == "--w") w = std::atoi(need("--w").c_str());
        else if (a == "--h") h = std::atoi(need("--h").c_str());
        else if (a == "--dump-emb") dump_emb = need("--dump-emb");
        else if (a == "--dump-meta") dump_meta = need("--dump-meta");
        else if (a == "--dump-resized") dump_resized = need("--dump-resized");
        else if (a == "--dump-resized-raw") dump_resized_raw = need("--dump-resized-raw");
        else if (a == "--f32ref") f32ref = true;
        else if (a == "--borrow-scratch") borrow_scratch = true;
        else if (a == "--vram") do_vram = true;
        else if (a == "--det2x") do_det2x = true;
        else if (a == "--bench-suite") do_bench_suite = true;
        else if (a == "--bench-res") {
            const std::string s = need("--bench-res");
            const size_t x = s.find('x');
            if (x == std::string::npos) {
                std::fprintf(stderr, "bad --bench-res %s\n", s.c_str());
                return 2;
            }
            bench_w = std::atoi(s.substr(0, x).c_str());
            bench_h = std::atoi(s.substr(x + 1).c_str());
        } else if (a == "--warm-runs") warm_runs = std::atoi(need("--warm-runs").c_str());
        else if (a == "--json") json_out = true;
        else if (a == "--verbose") verbose = true;
        else if (a == "--help" || a == "-h") { print_usage(argv[0]); return 0; }
        else {
            std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (do_selftest) {
        if (!selftest()) return 1;
        if (mmproj.empty()) return 0;
    }
    if (mmproj.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    // Optional Pillow-resize reference dump (uses image_io directly).
    if (!dump_resized.empty()) {
        q4::vision::rgb_image src;
        std::string err;
        if (!q4::vision::decode_image_file(dump_resized, src, err)) {
            std::fprintf(stderr, "decode failed: %s\n", err.c_str());
            return 1;
        }
        int rw = 0, rh = 0;
        if (!m5::m5_vision_resize_plan(src.width, src.height, rw, rh, err)) {
            std::fprintf(stderr, "plan failed: %s\n", err.c_str());
            return 1;
        }
        q4::vision::rgb_image dst;
        if (!q4::vision::vision_resize_bicubic(src, rw, rh, dst, err)) {
            std::fprintf(stderr, "resize failed: %s\n", err.c_str());
            return 1;
        }
        if (dump_resized_raw.empty()) dump_resized_raw = dump_resized + ".resized.rgb";
        if (!write_file(dump_resized_raw, dst.rgb.data(), dst.rgb.size(), err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        std::printf("RESIZED src=%dx%d dst=%dx%d bytes=%zu path=%s\n", src.width,
                    src.height, rw, rh, dst.rgb.size(), dump_resized_raw.c_str());
        if (image_path.empty() && image_ref.empty() && w == 0 && !do_validate &&
            !do_bench_suite && bench_w == 0 && !do_vram && !do_det2x)
            return 0;
    }

    size_t free_before_warmup = 0, free_after_warmup = 0;
    bool have_cuda = false;
    if (cudaFree(0) == cudaSuccess) {
        have_cuda = true;
        free_before_warmup = cuda_free_bytes();
        m5::m5_vision_cuda_warmup();
        free_after_warmup = cuda_free_bytes();
    }

    m5::M5VisionOptions opts;
    opts.f32_reference = f32ref;
    opts.verbose = verbose;
    m5::M5VisionEncoder enc;
    std::string err;
    const size_t free_pre_init = have_cuda ? cuda_free_bytes() : 0;
    if (!enc.init(mmproj, opts, err)) {
        std::fprintf(stderr, "init failed: %s\n", err.c_str());
        return 1;
    }
    const size_t free_post_init = have_cuda ? cuda_free_bytes() : 0;
    const long long init_delta =
        have_cuda ? (long long)free_post_init - (long long)free_pre_init : 0;

    const m5::M5VisionMeta& meta = enc.meta();
    const char* fmt = meta.matrix_format == m5::M5VisionMatrixFormat::Q8_0 ? "Q8_0"
                    : meta.matrix_format == m5::M5VisionMatrixFormat::BF16 ? "BF16"
                    : "F32";
    if (do_validate || (image_path.empty() && image_ref.empty() && w == 0 &&
                        !do_bench_suite && bench_w == 0)) {
        std::printf("VALIDATE_OK path=%s fmt=%s file_type=%u bytes=%llu tensors=%d kvs=%d "
                    "eps=%.9g rope=%.1f\n",
                    meta.path.c_str(), fmt, meta.file_type,
                    (unsigned long long)meta.file_bytes, meta.n_tensors, meta.n_kvs,
                    meta.rms_eps, meta.rope_base);
        if (have_cuda) {
            std::printf("VRAM warmup_module_bytes=%lld init_delta_bytes=%lld\n",
                        (long long)free_after_warmup - (long long)free_before_warmup,
                        init_delta);
        }
    }

    auto load_rgb = [&](std::vector<uint8_t>& rgb, int& iw, int& ih) -> bool {
        if (!image_path.empty()) {
            q4::vision::rgb_image im;
            if (!q4::vision::decode_image_file(image_path, im, err)) {
                std::fprintf(stderr, "decode file failed: %s\n", err.c_str());
                return false;
            }
            rgb = std::move(im.rgb);
            iw = im.width;
            ih = im.height;
            return true;
        }
        if (!image_ref.empty()) {
            q4::vision::rgb_image im;
            // Standalone CLI test: if a local --image-ref file is given without
            // --image-root, scope an explicit root to that file's parent dir.
            if (image_root.empty() && image_ref.rfind("data:", 0) != 0 &&
                image_ref.rfind("http://", 0) != 0 && image_ref.rfind("https://", 0) != 0) {
                std::string p = image_ref.rfind("file://", 0) == 0 ? image_ref.substr(7) : image_ref;
                std::error_code ec;
                const auto parent = std::filesystem::path(p).parent_path();
                if (!p.empty() && std::filesystem::is_regular_file(
                                      std::filesystem::canonical(p, ec), ec)) {
                    const auto root = parent.empty() ? std::filesystem::path(".") : parent;
                    image_root = std::filesystem::canonical(root, ec).string();
                }
            }
            if (!q4::vision::decode_image_ref(image_ref, im, err, image_root)) {
                std::fprintf(stderr, "decode ref failed: %s\n", err.c_str());
                return false;
            }
            rgb = std::move(im.rgb);
            iw = im.width;
            ih = im.height;
            return true;
        }
        if (w > 0 && h > 0) {
            fill_gradient(rgb, w, h);
            iw = w;
            ih = h;
            return true;
        }
        return false;
    };

    auto emit_result = [&](const EncodeOutcome& oc, const char* label, int iw, int ih,
                           long long enc_delta, uint64_t observed_peak) {
        const auto& r = oc.res;
        if (json_out) {
            std::printf(
                "{\"label\":\"%s\",\"fmt\":\"%s\",\"src\":\"%dx%d\",\"resized\":\"%dx%d\","
                "\"grid\":\"%dx%d\",\"np\":%d,\"merged\":%d,\"rows\":%d,"
                "\"preprocess_ms\":%.3f,\"cuda_ms\":%.3f,\"total_ms\":%.3f,"
                "\"wall_ms\":%.3f,\"peak_mib\":%.3f,\"observed_peak_mib\":%.3f,"
                "\"vram_delta_bytes\":%lld,\"f32ref\":%s}\n",
                label, fmt, iw, ih, r.resized_width, r.resized_height, r.grid_h, r.grid_w,
                r.n_patches, r.n_merged, r.n_rows, r.preprocess_ms, r.cuda_ms,
                r.total_ms, oc.wall_ms,
                double(r.peak_device_bytes) / (1024.0 * 1024.0),
                double(observed_peak) / (1024.0 * 1024.0), enc_delta,
                f32ref ? "true" : "false");
        } else {
            std::printf(
                "ENCODE fmt=%s src=%dx%d resized=%dx%d grid=%dx%d np=%d merged=%d rows=%d "
                "pre_ms=%.2f cuda_ms=%.2f total_ms=%.2f peak_mib=%.2f observed_peak_mib=%.2f "
                "vram_delta_bytes=%lld f32ref=%d\n",
                fmt, iw, ih, r.resized_width, r.resized_height, r.grid_h, r.grid_w,
                r.n_patches, r.n_merged, r.n_rows, r.preprocess_ms, r.cuda_ms,
                r.total_ms, double(r.peak_device_bytes) / (1024.0 * 1024.0),
                double(observed_peak) / (1024.0 * 1024.0), enc_delta, f32ref ? 1 : 0);
        }
    };

    if (do_bench_suite || bench_w > 0) {
        std::vector<std::pair<int, int>> res_list;
        if (bench_w > 0) {
            res_list.push_back({bench_w, bench_h});
        } else {
            res_list = {{512, 512}, {1280, 960}, {2560, 1462}, {3840, 2160}, {1540, 1540}};
        }
        int fails = 0;
        for (const auto& rc : res_list) {
            std::vector<uint8_t> rgb;
            fill_gradient(rgb, rc.first, rc.second);
            EncodeOutcome warm;
            for (int i = 0; i < warm_runs; ++i) {
                if (!run_encode(enc, rgb, rc.first, rc.second, warm, err)) {
                    std::fprintf(stderr, "warm encode failed %dx%d: %s\n", rc.first,
                                 rc.second, err.c_str());
                    ++fails;
                    continue;
                }
            }
            EncodeOutcome oc;
            uint64_t observed_peak = 0;
            if (!run_encode(enc, rgb, rc.first, rc.second, oc, err, do_vram,
                            &observed_peak)) {
                std::fprintf(stderr, "encode failed %dx%d: %s\n", rc.first, rc.second,
                             err.c_str());
                ++fails;
                continue;
            }
            const long long enc_delta =
                have_cuda ? (long long)cuda_free_bytes() - (long long)free_post_init : 0;
            if (have_cuda && enc_delta != 0) {
                std::fprintf(stderr, "FAIL VRAM leak after %dx%d: delta=%lld bytes\n",
                             rc.first, rc.second, enc_delta);
                ++fails;
            }
            emit_result(oc, "bench", rc.first, rc.second, enc_delta, observed_peak);
        }
        if (have_cuda) {
            std::printf("VRAM_SUMMARY warmup_module_bytes=%lld init_delta_bytes=%lld "
                        "post_encode_delta_bytes=%lld\n",
                        (long long)free_after_warmup - (long long)free_before_warmup,
                        init_delta,
                        (long long)cuda_free_bytes() - (long long)free_post_init);
        }
        return fails ? 1 : 0;
    }

    std::vector<uint8_t> rgb;
    int iw = 0, ih = 0;
    if (!load_rgb(rgb, iw, ih)) {
        if (!do_vram && !do_det2x) return 0;
        if (w == 0 || h == 0) {
            std::fprintf(stderr, "no image provided\n");
            return 2;
        }
    }

    EncodeOutcome oc;
    uint64_t observed_peak = 0;
    if (!run_encode(enc, rgb, iw, ih, oc, err, do_vram, &observed_peak)) {
        std::fprintf(stderr, "encode failed: %s\n", err.c_str());
        return 1;
    }
    const long long enc_delta =
        have_cuda ? (long long)cuda_free_bytes() - (long long)free_post_init : 0;
    emit_result(oc, "single", iw, ih, enc_delta, observed_peak);
    if (have_cuda) {
        std::printf("VRAM warmup_module_bytes=%lld init_delta_bytes=%lld "
                    "post_encode_delta_bytes=%lld\n",
                    (long long)free_after_warmup - (long long)free_before_warmup,
                    init_delta, enc_delta);
    }
    if (have_cuda && init_delta != 0) {
        std::fprintf(stderr, "FAIL init VRAM delta=%lld bytes (expected 0)\n", init_delta);
        return 1;
    }
    if (have_cuda && enc_delta != 0) {
        std::fprintf(stderr, "FAIL post-encode VRAM delta=%lld bytes (expected 0)\n",
                     enc_delta);
        return 1;
    }
    if (do_vram && oc.res.peak_device_bytes > 300ull * 1024 * 1024) {
        std::fprintf(stderr, "FAIL peak transient VRAM %.2f MiB > 300 MiB\n",
                     double(oc.res.peak_device_bytes) / (1024.0 * 1024.0));
        return 1;
    }

    if (borrow_scratch) {
        if (!have_cuda) {
            std::fprintf(stderr, "FAIL borrow-scratch requires CUDA\n");
            return 1;
        }
        size_t need = 0;
        if (!m5::M5VisionEncoder::scratch_bytes_for_image(iw, ih, f32ref, need, err)) {
            std::fprintf(stderr, "FAIL scratch_bytes_for_image: %s\n", err.c_str());
            return 1;
        }
        void* dev = nullptr;
        cudaError_t ce = cudaMalloc(&dev, need);
        if (ce != cudaSuccess) {
            (void)cudaGetLastError();
            std::fprintf(stderr, "FAIL cudaMalloc scratch %zu: %s\n", need,
                         cudaGetErrorString(ce));
            return 1;
        }
        EncodeOutcome oc2;
        bool ok2 = enc.encode_rgb_image_ex_scratch(rgb.data(), iw, ih, dev, need,
                                                   oc2.res, err);
        ce = cudaDeviceSynchronize();
        cudaFree(dev);
        if (ce != cudaSuccess) (void)cudaGetLastError();
        if (!ok2) {
            std::fprintf(stderr, "FAIL borrow-scratch encode: %s\n", err.c_str());
            return 1;
        }
        const bool same_shape = oc2.res.grid_h == oc.res.grid_h &&
                                oc2.res.grid_w == oc.res.grid_w &&
                                oc2.res.n_rows == oc.res.n_rows &&
                                oc2.res.emb_rows.size() == oc.res.emb_rows.size();
        const bool bit_exact = same_shape &&
                               std::memcmp(oc2.res.emb_rows.data(),
                                           oc.res.emb_rows.data(),
                                           oc.res.emb_rows.size() * sizeof(float)) == 0;
        if (!bit_exact) {
            std::fprintf(stderr,
                         "FAIL borrow-scratch parity: shape=%d bytes_equal=%d\n",
                         int(same_shape), int(bit_exact));
            return 1;
        }
        std::printf("BORROW_SCRATCH_OK need_bytes=%zu grid=%dx%d rows=%d bit_exact=1\n",
                    need, oc2.res.grid_h, oc2.res.grid_w, oc2.res.n_rows);
    }

    if (!dump_emb.empty()) {
        if (!write_file(dump_emb, oc.res.emb_rows.data(),
                        oc.res.emb_rows.size() * sizeof(float), err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        std::printf("DUMP_EMB path=%s rows=%d cols=%d bytes=%zu\n", dump_emb.c_str(),
                    oc.res.n_rows, m5::kM5VisionProjection,
                    oc.res.emb_rows.size() * sizeof(float));
    }
    if (!dump_meta.empty()) {
        char buf[1024];
        std::snprintf(buf, sizeof(buf),
                      "{\"fmt\":\"%s\",\"src\":\"%dx%d\",\"resized\":\"%dx%d\","
                      "\"patch_grid\":\"%dx%d\",\"grid\":\"%dx%d\",\"np\":%d,"
                      "\"merged\":%d,\"rows\":%d,\"cols\":3072,\"preprocess_ms\":%.3f,"
                      "\"cuda_ms\":%.3f,\"total_ms\":%.3f,\"peak_device_bytes\":%llu,"
                      "\"f32_reference\":%s}\n",
                      fmt, iw, ih, oc.res.resized_width, oc.res.resized_height,
                      oc.res.patch_grid_h, oc.res.patch_grid_w, oc.res.grid_h,
                      oc.res.grid_w, oc.res.n_patches, oc.res.n_merged, oc.res.n_rows,
                      oc.res.preprocess_ms, oc.res.cuda_ms, oc.res.total_ms,
                      (unsigned long long)oc.res.peak_device_bytes,
                      f32ref ? "true" : "false");
        if (!write_file(dump_meta, buf, std::strlen(buf), err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
    }

    if (do_det2x) {
        EncodeOutcome oc2;
        if (!run_encode(enc, rgb, iw, ih, oc2, err)) {
            std::fprintf(stderr, "second encode failed: %s\n", err.c_str());
            return 1;
        }
        const bool same = oc2.res.emb_rows.size() == oc.res.emb_rows.size() &&
                          std::memcmp(oc2.res.emb_rows.data(), oc.res.emb_rows.data(),
                                      oc.res.emb_rows.size() * sizeof(float)) == 0;
        const long long delta2 =
            have_cuda ? (long long)cuda_free_bytes() - (long long)free_post_init : 0;
        std::printf("DET2X %s rows=%d bytes=%zu delta_bytes=%lld\n",
                    same ? "BIT_IDENTICAL" : "MISMATCH", oc.res.n_rows,
                    oc.res.emb_rows.size() * sizeof(float), delta2);
        if (!same || delta2 != 0) return 1;
    }
    return 0;
}
