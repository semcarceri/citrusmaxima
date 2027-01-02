#pragma once
// Muse Glimmer 1.5 30B GSQ-RCO dynamic vision encoder (Q8_0 mmproj).
//
// Design contract (owner requirement: "vision included but dynamic in case we
// choose no vision to make use of the extra VRAM"):
//   * --no-vision mode: MgVisionEncoder is never loaded (0 host RAM, 0 VRAM).
//   * Dynamic mode: load() mmaps the mmproj GGUF in host RAM only (validates
//     the 24 KV keys and 810 tensors, zero CUDA calls, 0 MiB GPU).
//     encode_*() allocates a bounded transient device workspace (<= 96 MiB
//     for 896x896), streams Q8_0 weight slabs through one small device buffer,
//     returns the [N_merged, 6656] F32 embeddings to host RAM and frees every
//     transient device allocation before returning (0 MiB idle VRAM).
//     A caller may pass an external device scratch buffer (e.g. a borrowed
//     slice of the KV VMM free pool) to make the net extra VRAM exactly 0.
//   * Host RAM SHA-256 LRU embedding cache: multi-turn questions about the
//     same image re-encode in 0 ms.
//
// All geometry / math helpers in this header are pure C++17 and are exercised
// by bench/test_mg_vision.cpp --cpu-only on a CPU-only host.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace mg {
namespace vision {

// ---------------------------------------------------------------------------
// Muse Glimmer 1.5 vision geometry (verified against the Q8_0 mmproj GGUF).
// ---------------------------------------------------------------------------
constexpr int kHidden = 1536;
constexpr int kFfn = 8960;
constexpr int kLayers = 50;
constexpr int kHeads = 16;
constexpr int kHeadDim = 96;
constexpr int kPatch = 14;
constexpr int kTemporalPatch = 2;
constexpr int kMerge = 2;
constexpr int kPatchDim = kPatch * kPatch * 3;  // 588
constexpr int kPosSide = 32;
constexpr int kPosCount = kPosSide * kPosSide;   // 1024
constexpr int kImageSize = 896;
constexpr int kAlign = kPatch * kMerge;         // 28 px per merged (2x2) cell
constexpr int kMergedDim = kHidden * kMerge * kMerge;  // 6144
constexpr int kAdapterMid = 4096;
constexpr int kProjection = 6656;
constexpr int kMaxImageTokens = 4096;  // processor_config max_image_tokens
constexpr int kWindowPatches = 32;     // 32x32-patch window attention tiles
constexpr int kMmVisionKvs = 24;
constexpr int kMmVisionTensors = 810;
constexpr float kLayerNormEps = 1e-5f;
constexpr float kPerceptionNormEps = 1e-5f;
constexpr float kRopeTheta = 10000.0f;
constexpr float kImageMean = 0.5f;
constexpr float kImageStd = 0.5f;
// Full (global) attention layers: 3,7,...,47 and the final layer 49.
inline constexpr bool vis_full_attention(int layer) {
    return layer >= 0 && layer < kLayers && ((layer % 4 == 3) || layer == kLayers - 1);
}

// 2D "ij" vision RoPE frequencies for each 48-dim half (pairs j = 0..23):
//   inv_freq[j] = 10000^(-2*j/48).
// Head dim 96 is split: dims [0,48) rotate with pos_w, dims [48,96) with
// pos_h (1-based row/column indices from the raster patch grid), adjacent
// pairs (2j, 2j+1) within each half.
inline constexpr float kRopeInvFreq[24] = {
    1.0f,          0.681292069f, 0.464158883f, 0.316227766f,
    0.215443469f,  0.146779927f, 0.1f,         0.0681292069f,
    0.0464158883f, 0.0316227766f, 0.0215443469f, 0.0146779927f,
    0.01f,         0.00681292069f, 0.00464158883f, 0.00316227766f,
    0.00215443469f, 0.00146779927f, 0.001f,    0.000681292069f,
    0.000464158883f, 0.000316227766f, 0.000215443469f, 0.000146779927f,
};

// ---------------------------------------------------------------------------
// Small pure helpers
// ---------------------------------------------------------------------------
inline float normalize_pixel(uint8_t v) {
    const float f = float(v) / 255.0f;
    return (f - kImageMean) / kImageStd;
}

// Index inside one patch vector (588 floats) for channel c, kernel row kh,
// kernel col kw. Matches GGUF conv2d kernel dims (kw=14 fastest, kh=14, c=3).
inline int patch_index(int c, int kh, int kw) {
    return (c * kPatch + kh) * kPatch + kw;
}

// Interleaved 6144-dim adapter input coordinate: the GGML merge graph emits
// [hidden, 4, n_merged] -> permute(1,0,2,3) -> reshape(6144) so for each
// hidden channel h the 4 merge-order tokens are adjacent (c = 4*h + r).
inline int merged_index(int h, int r) { return 4 * h + r; }

// ---------------------------------------------------------------------------
// SHA-256 (FIPS 180-4, clean-room compact implementation)
// ---------------------------------------------------------------------------
inline uint32_t sha256_rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

inline std::array<uint8_t, 32> sha256(const uint8_t* data, size_t len) {
    static const uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
        0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
        0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
        0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
        0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
        0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
        0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
        0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
        0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t H[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    const uint64_t bitlen = uint64_t(len) * 8u;
    size_t total = len + 9;
    total = (total + 63) & ~size_t(63);
    std::vector<uint8_t> buf(total, 0);
    if (len) std::memcpy(buf.data(), data, len);
    buf[len] = 0x80;
    for (int i = 0; i < 8; ++i) buf[total - 1 - size_t(i)] = uint8_t(bitlen >> (8 * i));
    for (size_t off = 0; off < total; off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const uint8_t* p = buf.data() + off + size_t(i) * 4;
            w[i] = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) |
                   (uint32_t(p[2]) << 8) | uint32_t(p[3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = sha256_rotr(w[i - 15], 7) ^ sha256_rotr(w[i - 15], 18) ^
                                (w[i - 15] >> 3);
            const uint32_t s1 = sha256_rotr(w[i - 2], 17) ^ sha256_rotr(w[i - 2], 19) ^
                                (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3];
        uint32_t e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = sha256_rotr(e, 6) ^ sha256_rotr(e, 11) ^ sha256_rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = sha256_rotr(a, 2) ^ sha256_rotr(a, 13) ^ sha256_rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    }
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[size_t(i) * 4 + 0] = uint8_t(H[i] >> 24);
        out[size_t(i) * 4 + 1] = uint8_t(H[i] >> 16);
        out[size_t(i) * 4 + 2] = uint8_t(H[i] >> 8);
        out[size_t(i) * 4 + 3] = uint8_t(H[i]);
    }
    return out;
}

inline std::string sha256_hex(const uint8_t* data, size_t len) {
    static const char* hex = "0123456789abcdef";
    const auto d = sha256(data, len);
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[i * 2 + 0] = hex[d[i] >> 4];
        s[i * 2 + 1] = hex[d[i] & 15];
    }
    return s;
}

// ---------------------------------------------------------------------------
// Image grid / resize plan (aspect-preserving, multiples of 28 px, token cap)
// ---------------------------------------------------------------------------
// Returns resized pixel dims as multiples of 28 such that
//   (rw/28)*(rh/28) <= max_merged_tokens, rw/14 and rh/14 are even.
// max_merged_tokens = 1024 corresponds to 32x32 merged cells = 64x64 patches
// (896x896 canonical resolution). Mirrors the reference
// muse_glimmer_grid_size algorithm (floor/ceil candidates, |nph/npw - H/W|
// objective, largest-area tie break, round/clamp fallback).
inline bool grid_size(int width, int height, int max_merged_tokens, int& out_w,
                      int& out_h, std::string& err) {
    if (width <= 0 || height <= 0) {
        err = "vision: invalid image dimensions";
        return false;
    }
    if (max_merged_tokens < 1) {
        err = "vision: max_merged_tokens must be >= 1";
        return false;
    }
    const double patch_hw = double(kAlign);
    double i_nph = double(height) / patch_hw;
    double i_npw = double(width) / patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
    if (i_nph * i_npw > double(max_merged_tokens)) {
        i_nph = std::sqrt(double(max_merged_tokens) / ratio);
        i_npw = i_nph * ratio;
    }
    const int hs[2] = {int(std::floor(i_nph)), int(std::ceil(i_nph))};
    const int ws[2] = {int(std::floor(i_npw)), int(std::ceil(i_npw))};
    const double target_ar = double(height) / double(width);
    int best_nph = -1;
    int best_npw = -1;
    double best_d = 0.0;
    for (int a = 0; a < 2; ++a) {
        for (int b = 0; b < 2; ++b) {
            const int nph = hs[a];
            const int npw = ws[b];
            if (nph < 1 || npw < 1 ||
                long(nph) * long(npw) > long(max_merged_tokens))
                continue;
            const double d = std::fabs(double(nph) / double(npw) - target_ar);
            const long n_tokens = long(nph) * long(npw);
            const long best_n_tokens = long(best_nph) * long(best_npw);
            if (best_nph < 0 || d < best_d ||
                (d == best_d && n_tokens > best_n_tokens)) {
                best_nph = nph;
                best_npw = npw;
                best_d = d;
            }
        }
    }
    if (best_nph < 0) {  // no candidate fit under the cap: round and clamp
        best_nph = std::max(1, int(std::lround(i_nph)));
        best_npw = std::max(1, int(std::lround(i_npw)));
    }
    out_w = best_npw * kAlign;
    out_h = best_nph * kAlign;
    return true;
}

// ---------------------------------------------------------------------------
// Patch token permutations (32x32-patch window tiling)
// ---------------------------------------------------------------------------
// sp_perm: raster patch index -> position in the ViT sequence, listed in
// tile order: 32x32-patch tiles row-major, within a tile row-major.
inline void tile_perm(int grid_w, int grid_h, int tile,
                      std::vector<int>& sp_perm, std::vector<int>& inv_perm) {
    const int n = grid_w * grid_h;
    sp_perm.clear();
    sp_perm.reserve(size_t(n));
    for (int ty = 0; ty < grid_h; ty += tile) {
        const int y1 = std::min(grid_h, ty + tile);
        for (int tx = 0; tx < grid_w; tx += tile) {
            const int x1 = std::min(grid_w, tx + tile);
            for (int y = ty; y < y1; ++y) {
                for (int x = tx; x < x1; ++x) {
                    sp_perm.push_back(y * grid_w + x);
                }
            }
        }
    }
    inv_perm.assign(size_t(n), -1);
    for (int i = 0; i < n; ++i) inv_perm[size_t(sp_perm[size_t(i)])] = i;
}

// 1-based ij positions for each ViT-sequence token (pos_w = x+1, pos_h = y+1).
inline void pos_hw_from_perm(const std::vector<int>& sp_perm, int grid_w,
                             std::vector<int>& pos_w, std::vector<int>& pos_h) {
    const size_t n = sp_perm.size();
    pos_w.resize(n);
    pos_h.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const int r = sp_perm[i];
        const int y = r / grid_w;
        const int x = r - y * grid_w;
        pos_w[i] = x + 1;
        pos_h[i] = y + 1;
    }
}

// Per-token attention window key range [win_start, win_end) in ViT order.
// Each 32x32-patch tile is a contiguous span in sp_perm.
inline void window_ranges(const std::vector<int>& sp_perm, int grid_w, int grid_h,
                          int tile, std::vector<int>& win_start,
                          std::vector<int>& win_end) {
    const int n = grid_w * grid_h;
    win_start.assign(size_t(n), 0);
    win_end.assign(size_t(n), n);
    const int tiles_x = (grid_w + tile - 1) / tile;
    // sp_perm is grouped by tile; walk runs of identical tile id.
    int i = 0;
    while (i < n) {
        const int r = sp_perm[size_t(i)];
        const int y = r / grid_w;
        const int x = r - y * grid_w;
        const int tid = (y / tile) * tiles_x + (x / tile);
        int j = i + 1;
        while (j < n) {
            const int r2 = sp_perm[size_t(j)];
            const int y2 = r2 / grid_w;
            const int x2 = r2 - y2 * grid_w;
            const int tid2 = (y2 / tile) * tiles_x + (x2 / tile);
            if (tid2 != tid) break;
            ++j;
        }
        for (int k = i; k < j; ++k) {
            win_start[size_t(k)] = i;
            win_end[size_t(k)] = j;
        }
        i = j;
    }
}

// ---------------------------------------------------------------------------
// 2x2 spatial merge (raster patch grid -> merged tokens)
// ---------------------------------------------------------------------------
// For each merged token (my, mx), emits 4 raster patch indices in order
// r = 0..3: TL, TR, BL, BR. Merged tokens are ordered row-major (my, mx).
inline void merge2x2_indices(int grid_w, int grid_h, std::vector<int>& idx) {
    const int mw = grid_w / 2;
    const int mh = grid_h / 2;
    idx.clear();
    idx.reserve(size_t(mw) * size_t(mh) * 4);
    for (int my = 0; my < mh; ++my) {
        for (int mx = 0; mx < mw; ++mx) {
            const int x = mx * 2;
            const int y = my * 2;
            idx.push_back(y * grid_w + x);               // TL
            idx.push_back(y * grid_w + x + 1);           // TR
            idx.push_back((y + 1) * grid_w + x);         // BL
            idx.push_back((y + 1) * grid_w + x + 1);     // BR
        }
    }
}

// ---------------------------------------------------------------------------
// Learned position embedding bilinear interpolation (align_corners = false)
// ---------------------------------------------------------------------------
// Source table layout is GGUF [hidden, pos_x, pos_y] flattened as
//   table[h + kHidden * (x + 32 * y)], x fastest.
// out_row receives kHidden interpolated values for target (gx_patch, gy_patch)
// on a target grid of (grid_w, grid_h) patches.
inline void bilinear_pos_row(const float* table, int grid_w, int grid_h, int gx,
                             int gy, float* out_row) {
    const double scale_x = double(kPosSide) / double(grid_w);
    const double scale_y = double(kPosSide) / double(grid_h);
    const double fx = (double(gx) + 0.5) * scale_x - 0.5;
    const double fy = (double(gy) + 0.5) * scale_y - 0.5;
    const int x0 = int(std::floor(fx));
    const int y0 = int(std::floor(fy));
    const double wx = fx - double(x0);
    const double wy = fy - double(y0);
    auto clampx = [](int v) { return v < 0 ? 0 : (v >= kPosSide ? kPosSide - 1 : v); };
    auto clampy = [](int v) { return v < 0 ? 0 : (v >= kPosSide ? kPosSide - 1 : v); };
    const int xa = clampx(x0), xb = clampx(x0 + 1);
    const int ya = clampy(y0), yb = clampy(y0 + 1);
    const float* p00 = table + size_t(xa + kPosSide * ya) * kHidden;
    const float* p10 = table + size_t(xb + kPosSide * ya) * kHidden;
    const float* p01 = table + size_t(xa + kPosSide * yb) * kHidden;
    const float* p11 = table + size_t(xb + kPosSide * yb) * kHidden;
    const float w00 = float((1.0 - wx) * (1.0 - wy));
    const float w10 = float(wx * (1.0 - wy));
    const float w01 = float((1.0 - wx) * wy);
    const float w11 = float(wx * wy);
    for (int h = 0; h < kHidden; ++h) {
        out_row[h] = w00 * p00[h] + w10 * p10[h] + w01 * p01[h] + w11 * p11[h];
    }
}

// Full interpolated position table for a target patch grid (row-major raster).
inline void bilinear_pos_table(const float* table, int grid_w, int grid_h,
                               std::vector<float>& out) {
    out.assign(size_t(grid_w) * size_t(grid_h) * kHidden, 0.0f);
    for (int gy = 0; gy < grid_h; ++gy) {
        for (int gx = 0; gx < grid_w; ++gx) {
            const size_t p = (size_t(gy) * size_t(grid_w) + size_t(gx)) * kHidden;
            bilinear_pos_row(table, grid_w, grid_h, gx, gy, out.data() + p);
        }
    }
}

// ---------------------------------------------------------------------------
// 2D "ij" RoPE (CPU reference; GPU kernel uses the same constants)
// ---------------------------------------------------------------------------
// Applies the two 48-dim half rotations to one 96-dim head vector in place.
// dc = cosine delta on Q/K (pass +1.0f for row 0, +1.0f with sign parameter
// "reverse" = false for forward RoPE).
inline void rope2d_head(float* v, int pos_w, int pos_h, bool reverse) {
    // First 48 dims use pos_w, second 48 dims use pos_h.
    for (int half = 0; half < 2; ++half) {
        const int base = half * 48;
        const int pos = half == 0 ? pos_w : pos_h;
        for (int j = 0; j < 24; ++j) {
            const float ang = float(pos) * kRopeInvFreq[j];
            const float c = std::cos(ang);
            const float s = std::sin(ang) * (reverse ? -1.0f : 1.0f);
            const float x0 = v[base + 2 * j];
            const float x1 = v[base + 2 * j + 1];
            v[base + 2 * j] = x0 * c - x1 * s;
            v[base + 2 * j + 1] = x0 * s + x1 * c;
        }
    }
}

// ---------------------------------------------------------------------------
// Host RAM LRU embedding cache
// ---------------------------------------------------------------------------
struct MkVisionEmbedding {
    int grid_h = 0;  // merged grid rows
    int grid_w = 0;  // merged grid cols
    int n_merged = 0;
    std::vector<float> rows;  // [n_merged][6656] row-major F32
    int dim() const { return kProjection; }
};

struct MkVisionCacheStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t evictions = 0;
    size_t entries = 0;
    size_t bytes = 0;
    size_t max_entries = 0;
    size_t max_bytes = 0;
};

class MkVisionEmbeddingCache {
public:
    void configure(size_t max_entries, size_t max_bytes) {
        max_entries_ = max_entries ? max_entries : 1;
        max_bytes_ = max_bytes ? max_bytes : 1;
        evict();
    }
    void clear() {
        map_.clear();
        lru_.clear();
        bytes_ = 0;
    }
    size_t bytes() const { return bytes_; }
    size_t entries() const { return map_.size(); }
    MkVisionCacheStats stats() const {
        MkVisionCacheStats s;
        s.hits = hits_;
        s.misses = misses_;
        s.evictions = evictions_;
        s.entries = map_.size();
        s.bytes = bytes_;
        s.max_entries = max_entries_;
        s.max_bytes = max_bytes_;
        return s;
    }
    // Returns a pointer to the cached embedding (valid until next put/clear).
    bool get(const std::string& key, const MkVisionEmbedding*& out) {
        auto it = map_.find(key);
        if (it == map_.end()) {
            ++misses_;
            out = nullptr;
            return false;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        out = &it->second->value;
        return true;
    }
    void put(const std::string& key, MkVisionEmbedding&& value) {
        auto it = map_.find(key);
        if (it != map_.end()) {
            bytes_ -= it->second->bytes;
            lru_.erase(it->second);
            map_.erase(it);
        }
        const size_t b = value.rows.size() * sizeof(float);
        if (b > max_bytes_) return;  // too large to cache
        lru_.push_front(Item{key, std::move(value), b});
        map_[key] = lru_.begin();
        bytes_ += b;
        evict();
    }
    bool erase(const std::string& key) {
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        bytes_ -= it->second->bytes;
        lru_.erase(it->second);
        map_.erase(it);
        return true;
    }

private:
    struct Item {
        std::string key;
        MkVisionEmbedding value;
        size_t bytes = 0;
    };
    void evict() {
        while (!lru_.empty() &&
               (lru_.size() > max_entries_ || bytes_ > max_bytes_)) {
            const auto& f = lru_.back();
            bytes_ -= f.bytes;
            ++evictions_;
            map_.erase(f.key);
            lru_.pop_back();
        }
    }
    std::list<Item> lru_;
    std::unordered_map<std::string, std::list<Item>::iterator> map_;
    size_t bytes_ = 0;
    size_t max_entries_ = 16;
    size_t max_bytes_ = 256ull << 20;
    uint64_t hits_ = 0, misses_ = 0, evictions_ = 0;
};

// ---------------------------------------------------------------------------
// Transient scratch layout (single contiguous device workspace)
// ---------------------------------------------------------------------------
// Everything the encoder needs on the device lives inside one buffer of
// total_bytes. For 896x896 (4096 patches, 1024 merged tokens) total_bytes is
// ~83 MiB (< 96 MiB target). The caller may supply this buffer explicitly.
//
// Dataflow matches the reference Muse Glimmer ViT numerics:
//   * residual stream x_f32 [N,1536] F32,
//   * Q/K/V F16 buffers (attention output written in place over Q),
//   * quantized activation buffer q8 (int8 rows + per-32-block F32 scales)
//     fed to the Q8_0 x Q8 integer-dot GEMMs,
//   * work arena reused across QKV, chunked-FFN GELU-q8, encoder_out F32 and
//     projected F32 phases.
struct MkVisionScratchLayout {
    int n_patches = 0;
    int n_merged = 0;
    int grid_w = 0;
    int grid_h = 0;
    int ffn_chunk = 0;

    // Persistent F32 residual stream [N,1536].
    size_t x_f32_off = 0, x_f32_bytes = 0;

    // Reused work arena (phase-aliased sub-buffers).
    size_t arena_off = 0, arena_bytes = 0;
    size_t q_f16_off = 0, q_f16_bytes = 0;        // [N,1536] F16 (Q/attn out)
    size_t k_f16_off = 0, k_f16_bytes = 0;        // [N,1536] F16
    size_t v_f16_off = 0, v_f16_bytes = 0;        // [N,1536] F16
    size_t enc_f32_off = 0, enc_f32_bytes = 0;    // [nm,6144] F32 merge out
    size_t proj_f32_off = 0, proj_f32_bytes = 0;  // [nm,6656] F32 projected
    size_t ffn_q8_off = 0, ffn_q8_bytes = 0;      // [C,8960] int8 + scales
    size_t ffn_q8_data_bytes = 0;
    size_t ffn_q8_scale_off = 0;                  // relative to arena_off
    size_t vit_end = 0;   // max extent of QKV/FFN-arena sub-buffers
    size_t proj_end = 0;

    // Quantized activation buffer: [rows,cols] int8 rows + F32 per-32 scales.
    // Holds LN outputs [N,1536], attention output [N,1536], merged encoder
    // input [nm,6144] and adapter intermediates [nm,4096].
    size_t q8_off = 0, q8_bytes = 0;
    size_t q8_data_bytes = 0;
    size_t q8_scale_off = 0;  // relative to q8_off

    size_t pos_off = 0, pos_bytes = 0;   // [1024,1536] F32 pos table
    size_t raw_off = 0, raw_bytes = 0;   // weight slab / patch staging
    size_t small_off = 0, small_bytes = 0;  // int arrays + F32 norm/bias blob
    size_t total_bytes = 0;

    // Small-area sub-offsets.
    size_t tok_dst_off = 0;      // [N] int32 raster -> ViT seq index
    size_t pos_w_off = 0;        // [N] int32
    size_t pos_h_off = 0;        // [N] int32
    size_t win_start_off = 0;    // [N] int32
    size_t win_end_off = 0;      // [N] int32
    size_t merge_src_off = 0;    // [nm*4] int32 ViT-seq src indices
    size_t weights_off = 0;      // F32 weight/bias staging blob
    size_t weights_bytes = 0;
};

// GEMM weight slab height in output rows.
constexpr int kGemmSlabRows = 1024;
constexpr int kGemmSlabMaxRawBytes = kGemmSlabRows * 9520;  // K=8960 Q8_0
constexpr int kPatchChunk = 512;
constexpr int kSmallWeightsFloats =
    2 * (2 * kHidden) + 4 * kHidden + kFfn + kHidden;  // 22,784 floats/layer
// Q8_1 block bytes per token for a feature width K: K int8 + (K/32)*4 scale.
constexpr size_t kQ8BytesPerElem = 1;  // int8 payload
constexpr int kQ8Block = 32;

inline size_t align256(size_t v) { return (v + 255) & ~size_t(255); }

inline MkVisionScratchLayout scratch_layout(int grid_w, int grid_h) {
    MkVisionScratchLayout L;
    const int n = grid_w * grid_h;
    const int nm = n / 4;
    L.n_patches = n;
    L.n_merged = nm;
    L.grid_w = grid_w;
    L.grid_h = grid_h;

    L.x_f32_off = 0;
    L.x_f32_bytes = size_t(n) * kHidden * 4;

    // Work-arena phase sizes (all at arena offset 0).
    L.q_f16_bytes = size_t(n) * kHidden * 2;
    L.k_f16_bytes = L.q_f16_bytes;
    L.v_f16_bytes = L.q_f16_bytes;
    L.q_f16_off = 0;
    L.k_f16_off = L.q_f16_bytes;  // multiples of 3072*n, already 256-aligned
    L.v_f16_off = L.k_f16_off + L.k_f16_bytes;
    L.vit_end = L.v_f16_off + L.v_f16_bytes;
    L.enc_f32_off = 0;
    L.enc_f32_bytes = size_t(nm) * kMergedDim * 4;
    L.proj_f32_off = 0;
    L.proj_f32_bytes = size_t(nm) * kProjection * 4;
    L.proj_end = std::max(L.enc_f32_bytes, L.proj_f32_bytes);

    size_t arena_need = std::max(L.vit_end, L.proj_end);
    // Chunked FFN GELU-q8 tile [chunk, 8960] int8 + [chunk, 280] F32 scales.
    int chunk = int(arena_need / size_t(kFfn + (kFfn / 32) * 4));
    if (chunk > 2048) chunk = 2048;
    if (chunk > n) chunk = n;
    if (chunk < 1) chunk = 1;
    if (chunk >= 64) chunk = (chunk / 64) * 64;
    if (chunk < 1) chunk = 1;
    L.ffn_chunk = chunk;
    L.ffn_q8_off = 0;
    L.ffn_q8_data_bytes = size_t(chunk) * kFfn;
    L.ffn_q8_scale_off = align256(L.ffn_q8_data_bytes);
    L.ffn_q8_bytes = align256(L.ffn_q8_scale_off +
                              size_t(chunk) * (kFfn / 32) * 4);
    arena_need = std::max(arena_need, L.ffn_q8_bytes);
    L.arena_off = align256(L.x_f32_off + L.x_f32_bytes);
    L.arena_bytes = align256(arena_need);
    // Rebase all arena-relative offsets onto arena_off.
    L.q_f16_off += L.arena_off;
    L.k_f16_off += L.arena_off;
    L.v_f16_off += L.arena_off;
    L.enc_f32_off += L.arena_off;
    L.proj_f32_off += L.arena_off;
    L.ffn_q8_off += L.arena_off;
    L.ffn_q8_scale_off += L.arena_off;

    // Q8 activation buffer: int8 payload + per-32-block F32 scales.
    const size_t q8_elems_act = size_t(n) * kHidden;      // [N,1536]
    const size_t q8_elems_ad = size_t(nm) * kAdapterMid;  // [nm,4096]
    const size_t q8_max_elems = std::max(q8_elems_act, size_t(nm) * kMergedDim);
    const size_t q8_scale_max =
        std::max<size_t>(size_t(n) * (kHidden / kQ8Block),
                         std::max<size_t>(size_t(nm) * (kMergedDim / kQ8Block),
                                          q8_elems_ad / kQ8Block));
    (void)q8_elems_ad;
    L.q8_off = L.arena_off + L.arena_bytes;
    L.q8_data_bytes = q8_max_elems;  // 1 byte per element
    L.q8_scale_off = L.q8_off + align256(L.q8_data_bytes);
    L.q8_bytes = align256(L.q8_data_bytes) + align256(q8_scale_max * 4);
    (void)kQ8BytesPerElem;

    L.pos_off = L.q8_off + L.q8_bytes;
    L.pos_bytes = size_t(kPosCount) * kHidden * 4;
    L.raw_off = align256(L.pos_off + L.pos_bytes);
    const size_t patch_w_bytes = size_t(kHidden) * kPatchDim * 4;
    const size_t patch_in_bytes = size_t(kPatchChunk) * kPatchDim * 4;
    size_t raw_need = std::max<size_t>(kGemmSlabMaxRawBytes,
                                       align256(patch_w_bytes) + patch_in_bytes);
    raw_need = std::max<size_t>(raw_need, size_t(kPatchChunk) * kPatchDim * 4);
    L.raw_bytes = align256(raw_need);
    L.small_off = L.raw_off + L.raw_bytes;

    // Small sub-layout.
    size_t so = 0;
    L.tok_dst_off = so; so += align256(size_t(n) * 4);
    L.pos_w_off = so; so += align256(size_t(n) * 4);
    L.pos_h_off = so; so += align256(size_t(n) * 4);
    L.win_start_off = so; so += align256(size_t(n) * 4);
    L.win_end_off = so; so += align256(size_t(n) * 4);
    L.merge_src_off = so; so += align256(size_t(nm) * 4 * 4);
    L.weights_off = so;
    L.weights_bytes = align256(size_t(kSmallWeightsFloats) * 4);
    so += L.weights_bytes;
    L.small_bytes = align256(so);
    L.total_bytes = L.small_off + L.small_bytes;
    return L;
}

// ---------------------------------------------------------------------------
// Public encoder interface (implemented in mg_vision.cu)
// ---------------------------------------------------------------------------
struct MkVisionOptions {
    bool verbose = false;
    int max_merged_tokens = 1024;  // 1024 => 896x896 square (4096 patches)
    size_t cache_max_entries = 16;
    size_t cache_max_bytes = 256ull << 20;
    bool apply_perception_norm = true;
    bool use_cache = true;
};

struct MkVisionMeta {
    std::string path;
    uint64_t file_bytes = 0;
    uint64_t data_base = 0;
    int n_kvs = 0;
    int n_tensors = 0;
    uint32_t file_type = 0;
    int hidden = kHidden;
    int ffn = kFfn;
    int layers = kLayers;
    int heads = kHeads;
    int head_dim = kHeadDim;
    int patch = kPatch;
    int merge = kMerge;
    int projection = kProjection;
    int image_size = kImageSize;
    float layer_norm_eps = kLayerNormEps;
    float rope_theta = kRopeTheta;
    float image_mean[3] = {0.5f, 0.5f, 0.5f};
    float image_std[3] = {0.5f, 0.5f, 0.5f};
};

struct MkVisionEncodeResult {
    int src_w = 0, src_h = 0;
    int resized_w = 0, resized_h = 0;
    int grid_w = 0, grid_h = 0;      // merged grid
    int patch_grid_w = 0, patch_grid_h = 0;
    int n_patches = 0;
    int n_merged = 0;
    MkVisionEmbedding embedding;
    bool cache_hit = false;
    double preprocess_ms = 0.0;
    double cuda_ms = 0.0;
    double total_ms = 0.0;
    uint64_t peak_device_bytes = 0;
    size_t scratch_bytes = 0;
};

class MgVisionEncoder {
public:
    MgVisionEncoder();
    ~MgVisionEncoder();
    MgVisionEncoder(MgVisionEncoder&&) noexcept;
    MgVisionEncoder& operator=(MgVisionEncoder&&) noexcept;
    MgVisionEncoder(const MgVisionEncoder&) = delete;
    MgVisionEncoder& operator=(const MgVisionEncoder&) = delete;

    // Host-only: mmap + validate the 24 KVs and 810 mmproj tensors. Performs
    // no CUDA calls (0 MiB VRAM after load).
    bool load(const std::string& mmproj_path, std::string& err);
    bool load(const std::string& mmproj_path, const MkVisionOptions& opts,
              std::string& err);

    bool ready() const;
    const MkVisionMeta& meta() const;
    const MkVisionOptions& options() const;

    // Direct RGB8 encode (no cache). Optional external device scratch replaces
    // the transient cudaMalloc workspace.
    bool encode_rgb_image(const uint8_t* rgb, int width, int height,
                          MkVisionEmbedding& out, std::string& err);
    bool encode_rgb_image_ex(const uint8_t* rgb, int width, int height,
                             MkVisionEncodeResult& out, std::string& err);
    bool encode_rgb_image_ex_scratch(const uint8_t* rgb, int width, int height,
                                     void* external_scratch,
                                     size_t external_scratch_bytes,
                                     MkVisionEncodeResult& out, std::string& err);

    // Encoded image bytes (PNG/JPEG/BMP/PNM) -> cached encode.
    bool encode_image_bytes(const uint8_t* data, size_t len,
                            MkVisionEncodeResult& out, std::string& err);
    // data URI / file:// / local path / raw base64 -> cached encode.
    bool encode_image_ref(const std::string& ref, MkVisionEncodeResult& out,
                          std::string& err, const std::string& image_root = "");

    // Required external scratch bytes for an RGB image (0 if image invalid).
    static bool scratch_bytes_for_image(int width, int height,
                                        const MkVisionOptions& opts,
                                        size_t& out_bytes, std::string& err);

    MkVisionCacheStats cache_stats() const;
    void cache_clear();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Host helper: decode PNG/JPEG/BMP/PNM bytes to RGB8 (delegates to the shared
// CitrusMaxima image decoder in src/vision/image_io.cpp).
bool decode_image_rgb(const uint8_t* data, size_t len, int& width, int& height,
                      std::vector<uint8_t>& rgb, std::string& err);

// Host helper: decode an image reference (data URI / file:// / path / base64)
// to raw encoded bytes (for cache keying) and RGB8.
bool resolve_image_ref(const std::string& ref, std::vector<uint8_t>& raw_bytes,
                       std::string& err, const std::string& image_root = "");

// Allocate/initialize the CUDA context so memory measurements are stable.
void mg_vision_cuda_warmup();

}  // namespace vision
}  // namespace mg
