// Phase 8V: image decode (stb_image) + Qwen4 preprocessing.
#include "vision/image_io.h"

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string_view>
#include <system_error>

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO 1
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_PNM
#include "vision/stb_image.h"

namespace q4::vision {

namespace {

std::string fmt(const char* f, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, f);
    std::vsnprintf(buf, sizeof(buf), f, ap);
    va_end(ap);
    return buf;
}

// floor(v / 2^s) for any sign (resampler arithmetic shift).
int32_t shr_floor(int32_t v, int s) {
    const int64_t q = v;
    return int32_t(q >= 0 ? q >> s : -((-q + ((int64_t(1) << s) - 1)) >> s));
}

uint8_t clip8(int32_t v) { return uint8_t(v < 0 ? 0 : (v > 255 ? 255 : v)); }

double bicubic_filter(double x) {
    constexpr double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

constexpr int kPrecisionBits = 32 - 8 - 2;  // 22

int precompute_weights(int in_size, int out_size, std::vector<int>& bounds,
                       std::vector<int32_t>& weights) {
    const double filter_support = 2.0;
    double filterscale = double(in_size) / double(out_size);
    const double scale = filterscale;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = filter_support * filterscale;
    const int ksize = int(std::ceil(support)) * 2 + 1;
    std::vector<double> pre(size_t(out_size) * size_t(ksize));
    bounds.resize(size_t(out_size) * 2);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        double* k = pre.data() + size_t(xx) * size_t(ksize);
        int x = 0;
        for (; x < xmax; ++x) {
            const double w = bicubic_filter((double(x + xmin) - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; ++x) {
            if (ww != 0.0) k[x] /= ww;
        }
        for (; x < ksize; ++x) k[x] = 0.0;
        bounds[size_t(xx) * 2 + 0] = xmin;
        bounds[size_t(xx) * 2 + 1] = xmax;
    }
    weights.resize(pre.size());
    const double fxp_scale = std::ldexp(1.0, kPrecisionBits);
    for (size_t i = 0; i < pre.size(); ++i) {
        weights[i] = int32_t(pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5));
    }
    return ksize;
}

std::vector<uint8_t> resample_horizontal(const uint8_t* src, int in_nx, int in_ny, int out_nx,
                                         int ksize, const std::vector<int>& bounds,
                                         const std::vector<int32_t>& weights) {
    std::vector<uint8_t> out(size_t(out_nx) * size_t(in_ny) * 3);
    for (int yy = 0; yy < in_ny; ++yy) {
        const uint8_t* src_row = src + size_t(yy) * size_t(in_nx) * 3;
        uint8_t* dst_row = out.data() + size_t(yy) * size_t(out_nx) * 3;
        for (int xx = 0; xx < out_nx; ++xx) {
            const int xmin = bounds[size_t(xx) * 2 + 0];
            const int xcnt = bounds[size_t(xx) * 2 + 1];
            const int32_t* k = weights.data() + size_t(xx) * size_t(ksize);
            const uint8_t* p = src_row + size_t(xmin) * 3;
            int32_t ss0 = 1 << (kPrecisionBits - 1);
            int32_t ss1 = 1 << (kPrecisionBits - 1);
            int32_t ss2 = 1 << (kPrecisionBits - 1);
            for (int x = 0; x < xcnt; ++x) {
                ss0 += p[0] * k[x];
                ss1 += p[1] * k[x];
                ss2 += p[2] * k[x];
                p += 3;
            }
            dst_row[size_t(xx) * 3 + 0] = clip8(shr_floor(ss0, kPrecisionBits));
            dst_row[size_t(xx) * 3 + 1] = clip8(shr_floor(ss1, kPrecisionBits));
            dst_row[size_t(xx) * 3 + 2] = clip8(shr_floor(ss2, kPrecisionBits));
        }
    }
    return out;
}

std::vector<uint8_t> resample_vertical(const uint8_t* src, int in_nx, int out_ny, int ksize,
                                       const std::vector<int>& bounds,
                                       const std::vector<int32_t>& weights) {
    const size_t row_elems = size_t(in_nx) * 3;
    std::vector<uint8_t> out(row_elems * size_t(out_ny));
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_ny; ++yy) {
        const int ymin = bounds[size_t(yy) * 2 + 0];
        const int ycnt = bounds[size_t(yy) * 2 + 1];
        const int32_t* k = weights.data() + size_t(yy) * size_t(ksize);
        std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t* src_row = src + size_t(ymin + y) * row_elems;
            const int32_t w = k[y];
            for (size_t i = 0; i < row_elems; ++i) acc[i] += src_row[i] * w;
        }
        uint8_t* dst_row = out.data() + size_t(yy) * row_elems;
        for (size_t i = 0; i < row_elems; ++i) dst_row[i] = clip8(shr_floor(acc[i], kPrecisionBits));
    }
    return out;
}

int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool looks_like_local_path(std::string_view r) {
    if (r.empty()) return false;
    if (r.rfind("file://", 0) == 0) return true;
    if (r.front() == '/' || r.front() == '\\' || r.front() == '~') return true;
    if (r == "." || r == "..") return true;
    if (r.size() >= 2 && r[0] == '.' && (r[1] == '/' || r[1] == '\\')) return true;
    if (r.rfind("..\\", 0) == 0) return true;
    if (r.find('\\') != std::string_view::npos) return true;
    // Any character outside the base64 alphabet (plus whitespace) is a strong
    // path signal: extensions ('.'), drive colons, '-' in names, etc.
    for (unsigned char c : r) {
        const bool b64 = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                         (c >= '0' && c <= '9') || c == '+' || c == '/' ||
                         c == '=' || c == '-' || c == '_' || c == ' ' ||
                         c == '\n' || c == '\r' || c == '\t';
        if (!b64) return true;
    }
    return false;
}

bool path_strictly_inside(const std::filesystem::path& root,
                          const std::filesystem::path& target) {
    std::error_code ec;
    const std::filesystem::path rel = target.lexically_relative(root);
    if (ec || rel.empty() || rel.is_absolute()) return false;
    bool first = true;
    for (const auto& comp : rel) {
        const std::string s = comp.string();
        if (s.empty() || s == ".") continue;
        if (s == "..") return false;
        first = false;
    }
    return !first;
}

}  // namespace

bool decode_image_memory(const uint8_t* data, size_t len, rgb_image& out, std::string& err) {
    if (!data || len == 0) {
        err = "image: empty buffer";
        return false;
    }
    int w = 0, h = 0, comp = 0;
    unsigned char* px = stbi_load_from_memory(data, int(len), &w, &h, &comp, 3);
    if (!px) {
        const char* why = stbi_failure_reason();
        err = std::string("image decode failed: ") + (why ? why : "unknown");
        return false;
    }
    if (w <= 0 || h <= 0) {
        stbi_image_free(px);
        err = "image decode: bad dimensions";
        return false;
    }
    out.width = w;
    out.height = h;
    out.rgb.assign(px, px + size_t(w) * size_t(h) * 3);
    stbi_image_free(px);
    return true;
}

bool decode_image_file(const std::string& path, rgb_image& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "cannot open image file";
        return false;
    }
    const std::streamoff sz = f.tellg();
    if (sz <= 0) {
        err = "empty image file";
        return false;
    }
    std::vector<uint8_t> bytes(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) {
        err = "cannot read image file";
        return false;
    }
    return decode_image_memory(bytes.data(), bytes.size(), out, err);
}

bool base64_decode(const std::string& in, std::vector<uint8_t>& out, std::string& err) {
    out.clear();
    uint32_t acc = 0;
    int nbits = 0;
    bool pad = false;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') {
            pad = true;
            continue;
        }
        const int v = b64_val(c);
        if (v < 0) {
            err = "base64: invalid character";
            return false;
        }
        if (pad) {
            err = "base64: data after padding";
            return false;
        }
        acc = (acc << 6) | uint32_t(v);
        nbits += 6;
        if (nbits >= 8) {
            nbits -= 8;
            out.push_back(uint8_t((acc >> nbits) & 0xFF));
        }
    }
    if (nbits >= 6) {
        err = "base64: truncated input";
        return false;
    }
    return true;
}

bool resolve_image_ref_bytes(const std::string& ref, std::vector<uint8_t>& bytes,
                             std::string& err, const std::string& image_root) {
    bytes.clear();
    err.clear();
    const std::string& r = ref;
    if (r.empty()) {
        err = "image reference is empty";
        return false;
    }
    if (r.find('\0') != std::string::npos) {
        err = "invalid image reference";
        return false;
    }
    if (r.rfind("data:", 0) == 0) {
        const size_t comma = r.find(',');
        if (comma == std::string::npos) {
            err = "data URI has no comma";
            return false;
        }
        const std::string meta = r.substr(5, comma - 5);
        if (meta.find(";base64") == std::string::npos) {
            err = "data URI is not base64-encoded";
            return false;
        }
        return base64_decode(r.substr(comma + 1), bytes, err);
    }
    if (r.rfind("http://", 0) == 0 || r.rfind("https://", 0) == 0) {
        err = "http(s) image_url is not supported; pass a data: URI";
        return false;
    }
    const bool file_url = r.rfind("file://", 0) == 0;
    const bool local_path = file_url || looks_like_local_path(r);
    if (local_path) {
        if (image_root.empty()) {
            err = "local image paths are disabled (pass --image-root <dir> to allow)";
            return false;
        }
        std::error_code ec;
        const std::filesystem::path root = std::filesystem::canonical(image_root, ec);
        if (ec || !std::filesystem::is_directory(root, ec) || ec) {
            err = "image root is not accessible";
            return false;
        }
        const std::string cand = file_url ? r.substr(7) : r;
        if (cand.empty()) {
            err = "invalid image path";
            return false;
        }
        const std::filesystem::path raw_path(cand);
        const std::filesystem::path target =
            raw_path.is_absolute() ? raw_path : (root / raw_path);
        const std::filesystem::path ctarget = std::filesystem::canonical(target, ec);
        if (ec) {
            err = "image file not accessible under --image-root";
            return false;
        }
        if (!path_strictly_inside(root, ctarget)) {
            err = "image path outside allowed --image-root";
            return false;
        }
        if (!std::filesystem::is_regular_file(ctarget, ec) || ec) {
            err = "image path is not a regular file";
            return false;
        }
        std::ifstream f(ctarget, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "cannot open image file";
            return false;
        }
        const std::streamoff sz = f.tellg();
        if (sz <= 0) {
            err = "empty image file";
            return false;
        }
        bytes.resize(static_cast<size_t>(sz));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(bytes.data()), sz)) {
            bytes.clear();
            err = "cannot read image file";
            return false;
        }
        return true;
    }
    // Fall back to raw base64 payload.
    if (base64_decode(ref, bytes, err) && bytes.size() >= 8) return true;
    err = "cannot resolve image reference (not a data URI, allowed file, or base64 image)";
    return false;
}

bool decode_image_ref(const std::string& ref, rgb_image& out, std::string& err,
                      const std::string& image_root) {
    std::vector<uint8_t> bytes;
    if (!resolve_image_ref_bytes(ref, bytes, err, image_root)) return false;
    return decode_image_memory(bytes.data(), bytes.size(), out, err);
}

image_size vision_smart_resize(int width, int height, int factor, int min_pixels,
                               int max_pixels) {
    if (factor <= 0 || width <= 0 || height <= 0) return {0, 0};
    const double f = double(factor);
    auto round_by_factor = [f](double x) -> int64_t {
        return int64_t(std::nearbyint(x / f) * f);
    };
    auto floor_by_factor = [f](double x) -> int64_t {
        return int64_t(std::floor(x / f) * f);
    };
    auto ceil_by_factor = [f](double x) -> int64_t {
        return int64_t(std::ceil(x / f) * f);
    };
    int64_t h_bar = std::max<int64_t>(factor, round_by_factor(double(height)));
    int64_t w_bar = std::max<int64_t>(factor, round_by_factor(double(width)));
    if (max_pixels > 0 && h_bar * w_bar > (int64_t)max_pixels) {
        const double beta = std::sqrt(double(height) * double(width) / double(max_pixels));
        h_bar = std::max<int64_t>(factor, floor_by_factor(double(height) / beta));
        w_bar = std::max<int64_t>(factor, floor_by_factor(double(width) / beta));
    } else if (min_pixels > 0 && h_bar * w_bar < (int64_t)min_pixels) {
        const double beta = std::sqrt(double(min_pixels) / (double(height) * double(width)));
        h_bar = ceil_by_factor(double(height) * beta);
        w_bar = ceil_by_factor(double(width) * beta);
    }
    if (h_bar > INT32_MAX || w_bar > INT32_MAX) return {0, 0};
    return {int(w_bar), int(h_bar)};
}

bool vision_resize_bicubic(const rgb_image& src, int width, int height, rgb_image& dst,
                           std::string& err) {
    if (src.width <= 0 || src.height <= 0 ||
        src.rgb.size() != size_t(src.width) * size_t(src.height) * 3) {
        err = "resize: invalid source image";
        return false;
    }
    if (width <= 0 || height <= 0 || width > 65536 || height > 65536) {
        err = fmt("resize: target %dx%d out of range", width, height);
        return false;
    }
    dst.width = width;
    dst.height = height;
    if (width == src.width && height == src.height) {
        dst.rgb = src.rgb;
        return true;
    }
    const bool need_h = width != src.width;
    const bool need_v = height != src.height;
    std::vector<int> bounds_h, bounds_v;
    std::vector<int32_t> weights_h, weights_v;
    int ksize_h = 0, ksize_v = 0;
    if (need_h) ksize_h = precompute_weights(src.width, width, bounds_h, weights_h);
    if (need_v) ksize_v = precompute_weights(src.height, height, bounds_v, weights_v);
    if (need_h && need_v) {
        // Pillow's resample pass order: vertical first when the width upscales
        // while the height downscales; horizontal first otherwise (verified
        // byte-exact against Pillow 13.0.0 across scale combinations).
        const bool vertical_first = (width > src.width) && (height < src.height);
        if (vertical_first) {
            const std::vector<uint8_t> tmp = resample_vertical(
                src.rgb.data(), src.width, height, ksize_v, bounds_v, weights_v);
            dst.rgb = resample_horizontal(tmp.data(), src.width, height, width, ksize_h,
                                          bounds_h, weights_h);
        } else {
            const std::vector<uint8_t> tmp = resample_horizontal(
                src.rgb.data(), src.width, src.height, width, ksize_h, bounds_h, weights_h);
            dst.rgb = resample_vertical(tmp.data(), width, height, ksize_v, bounds_v,
                                        weights_v);
        }
    } else if (need_h) {
        dst.rgb = resample_horizontal(src.rgb.data(), src.width, src.height, width, ksize_h,
                                      bounds_h, weights_h);
    } else {
        dst.rgb = resample_vertical(src.rgb.data(), src.width, height, ksize_v, bounds_v,
                                    weights_v);
    }
    return true;
}

bool prepare_image(const rgb_image& src, const VisionGeometry& geom, prepared_image& out,
                   std::string& err) {
    if (src.width <= 0 || src.height <= 0 ||
        src.rgb.size() != size_t(src.width) * size_t(src.height) * 3) {
        err = "prepare_image: invalid source image";
        return false;
    }
    const image_size tgt = vision_smart_resize(src.width, src.height, geom.factor(),
                                               geom.min_pixels, geom.max_pixels);
    if (tgt.width <= 0 || tgt.height <= 0) {
        err = "prepare_image: smart_resize failed";
        return false;
    }
    rgb_image resized;
    if (!vision_resize_bicubic(src, tgt.width, tgt.height, resized, err)) return false;
    const int ps = geom.patch_size;
    const int gx = resized.width / ps;
    const int gy = resized.height / ps;
    if (resized.width % geom.factor() != 0 || resized.height % geom.factor() != 0 || gx < 2 ||
        gy < 2 || (gx & 1) || (gy & 1)) {
        err = fmt("prepare_image: resized %dx%d is not a valid patch grid", resized.width,
                  resized.height);
        return false;
    }
    const int nx = gx / 2, ny = gy / 2;
    const int N = gx * gy;
    const int K = 3 * ps * ps;
    out = prepared_image{};
    out.src_width = src.width;
    out.src_height = src.height;
    out.width = resized.width;
    out.height = resized.height;
    out.gx = gx;
    out.gy = gy;
    out.nx = nx;
    out.ny = ny;
    out.n_patches = N;
    out.patches.assign(size_t(N) * size_t(K), 0.0f);
    const int W = resized.width;
    // 2x2 merge order: i = 4*(by*nx + bx) + 2*dy + dx.
    for (int py = 0; py < gy; ++py) {
        for (int px = 0; px < gx; ++px) {
            const int bx = px / 2, dx = px % 2, by = py / 2, dy = py % 2;
            const int i = ((by * nx + bx) * 2 + dy) * 2 + dx;
            float* row = out.patches.data() + size_t(i) * size_t(K);
            for (int c = 0; c < 3; ++c) {
                for (int kh = 0; kh < ps; ++kh) {
                    const uint8_t* sp = resized.rgb.data() +
                                        (size_t(py * ps + kh) * size_t(W) + size_t(px * ps)) * 3 +
                                        size_t(c);
                    float* dp = row + (size_t(c) * size_t(ps) + size_t(kh)) * size_t(ps);
                    for (int kw = 0; kw < ps; ++kw) {
                        const float v = float(sp[size_t(kw) * 3]) / 255.0f;
                        dp[kw] = (v - geom.image_mean[c]) / geom.image_std[c];
                    }
                }
            }
        }
    }
    return true;
}

}  // namespace q4::vision
