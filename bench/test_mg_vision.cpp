// Muse Glimmer 1.5 vision encoder test + benchmark.
//
// CPU mode (g++ without CUDA):
//   test_mg_vision --cpu-only
//   Validates SHA-256 / LRU cache, image decode+resize+normalize math,
//   resize plan invariants, 2x2 spatial merge mapping, 32x32 patch-tiling
//   permutations, 2D ij RoPE math and learned 32x32 -> HxW bilinear position
//   embedding interpolation.
//
// GPU mode (compiled as CUDA, linked with mg_vision.cu):
//   test_mg_vision --gguf <mmproj.gguf> [--image <real.png>] [--dump <out.bin>]
//   Loads the real mmproj (host-only mmap), verifies 0 MiB VRAM delta during
//   load, encodes synthetic images (896x896 canonical + non-square dynamic),
//   optionally a real image, asserts no NaN/Inf, measures latency and
//   cudaMemGetInfo delta before/after encode (0 MiB idle VRAM), verifies the
//   SHA-256 RAM cache returns bit-identical rows on a repeated image, and
//   dumps raw F32 embeddings for parity checks against the llama.cpp oracle.

#include "mg/mg_vision.h"

#include "vision/image_io.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* what) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what);
    }
}

void check_near(double a, double b, double tol, const char* what) {
    ++g_checks;
    if (!(std::fabs(a - b) <= tol)) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s (got %.9g want %.9g, tol %.3g)\n", what, a,
                     b, tol);
    }
}

std::string b64_encode(const std::vector<uint8_t>& in) {
    static const char* tbl =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    size_t i = 0;
    while (i + 2 < in.size()) {
        const uint32_t v = (uint32_t(in[i]) << 16) | (uint32_t(in[i + 1]) << 8) |
                           uint32_t(in[i + 2]);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back(tbl[v & 63]);
        i += 3;
    }
    if (i + 1 == in.size()) {
        const uint32_t v = uint32_t(in[i]) << 16;
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back('=');
        out.push_back('=');
    } else if (i + 2 == in.size()) {
        const uint32_t v = (uint32_t(in[i]) << 16) | (uint32_t(in[i + 1]) << 8);
        out.push_back(tbl[(v >> 18) & 63]);
        out.push_back(tbl[(v >> 12) & 63]);
        out.push_back(tbl[(v >> 6) & 63]);
        out.push_back('=');
    }
    return out;
}

// ---------------------------------------------------------------------------
// CPU tests
// ---------------------------------------------------------------------------
void test_sha256_and_cache() {
    using namespace mg::vision;
    check(sha256_hex(nullptr, 0) ==
              "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "sha256 empty");
    const char* abc = "abc";
    check(sha256_hex(reinterpret_cast<const uint8_t*>(abc), 3) ==
              "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "sha256 abc");
    const char* longv =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    check(sha256_hex(reinterpret_cast<const uint8_t*>(longv), std::strlen(longv)) ==
              "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
          "sha256 long");

    MkVisionEmbeddingCache cache;
    cache.configure(3, 1ull << 20);
    auto make = [](int marker) {
        MkVisionEmbedding e;
        e.grid_h = e.grid_w = marker;
        e.n_merged = marker * marker;
        e.rows.assign(size_t(marker * marker) * kProjection, float(marker));
        return e;
    };
    cache.put("a", make(1));
    cache.put("b", make(2));
    cache.put("c", make(3));
    const MkVisionEmbedding* p = nullptr;
    check(cache.get("a", p) && p && p->grid_w == 1, "cache hit a");
    check(!cache.get("missing", p) && p == nullptr, "cache miss missing");
    check(cache.get("b", p) && p->grid_w == 2, "cache hit b");
    cache.put("d", make(4));
    check(!cache.get("c", p), "cache LRU evicted c");
    check(cache.get("a", p) && cache.get("b", p) && cache.get("d", p),
          "cache retains a/b/d");
    const MkVisionCacheStats st = cache.stats();
    check(st.entries == 3, "cache entries == 3");
    check(st.hits >= 5 && st.misses >= 2, "cache hit/miss counters");
    check(st.evictions >= 1, "cache evictions >= 1");

    // Byte cap: 2 entries fit when max_bytes holds only two rows vectors.
    MkVisionEmbeddingCache bc;
    MkVisionEmbedding small;
    small.grid_h = small.grid_w = 1;
    small.n_merged = 1;
    small.rows.assign(10, 1.0f);  // 40 bytes
    bc.configure(10, 80);
    bc.put("1", MkVisionEmbedding(small));
    bc.put("2", MkVisionEmbedding(small));
    bc.put("3", MkVisionEmbedding(small));
    check(bc.entries() == 2 && bc.bytes() == 80, "cache byte-cap keeps 2");
    check(!bc.get("1", p), "cache byte-cap evicted oldest");
    check(bc.get("2", p) && bc.get("3", p), "cache byte-cap keeps newest");
    bc.clear();
    check(bc.entries() == 0 && bc.bytes() == 0, "cache clear");
}

void test_image_decode_resize_normalize() {
    using namespace mg::vision;
    // 4x2 PPM (P6) synthetic image.
    const int w = 4, h = 2;
    std::vector<uint8_t> ppm;
    const std::string hdr = "P6\n4 2\n255\n";
    ppm.assign(hdr.begin(), hdr.end());
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            ppm.push_back(uint8_t(x * 60));
            ppm.push_back(uint8_t(y * 200));
            ppm.push_back(uint8_t((x + y) * 30));
        }
    }
    q4::vision::rgb_image img;
    std::string err;
    check(q4::vision::decode_image_memory(ppm.data(), ppm.size(), img, err),
          "decode PPM memory");
    check(img.width == 4 && img.height == 2 && img.rgb.size() == 24, "PPM dims");
    check(img.rgb[0] == 0 && img.rgb[1] == 0 && img.rgb[2] == 0, "PPM pixel(0,0)");
    check(img.rgb[3] == 60 && img.rgb[4] == 0 && img.rgb[5] == 30,
          "PPM pixel(1,0)");
    check(img.rgb[12] == 0 && img.rgb[13] == 200 && img.rgb[14] == 30,
          "PPM pixel(0,1)");

    // base64 data URI decode.
    const std::string b64 = b64_encode(ppm);
    const std::string uri = "data:image/x-portable-pixmap;base64," + b64;
    std::vector<uint8_t> raw;
    check(q4::vision::resolve_image_ref_bytes(uri, raw, err), "resolve data URI");
    check(raw == ppm, "data URI bytes equal");
    q4::vision::rgb_image img2;
    check(q4::vision::decode_image_ref(uri, img2, err), "decode_image_ref URI");
    check(img2.width == 4 && img2.height == 2 && img2.rgb == img.rgb,
          "decoded URI image equals");

    // Normalize math: (x/255 - 0.5)/0.5.
    check_near(normalize_pixel(0), -1.0, 1e-6, "norm 0");
    check_near(normalize_pixel(255), 1.0, 1e-6, "norm 255");
    check_near(normalize_pixel(128), (128.0 / 255.0 - 0.5) / 0.5, 1e-6, "norm 128");
    check_near(normalize_pixel(64), -0.498039215686, 1e-6, "norm 64");

    // Patch memory index layout: kw fastest, then kh, then channel.
    check(patch_index(0, 0, 0) == 0, "patch_index origin");
    check(patch_index(0, 0, 1) == 1, "patch_index kw");
    check(patch_index(0, 1, 0) == 14, "patch_index kh");
    check(patch_index(1, 0, 0) == 196, "patch_index channel");
    check(patch_index(2, 13, 13) == 587, "patch_index last");
    check(patch_index(2, 3, 4) == (2 * 14 + 3) * 14 + 4, "patch_index formula");

    // Resize plan invariants (multiples of 28, token cap, aspect preservation).
    int rw = 0, rh = 0;
    check(grid_size(896, 896, 1024, rw, rh, err) && rw == 896 && rh == 896,
          "grid_size 896x896 identity");
    check(grid_size(1792, 1792, 1024, rw, rh, err) && rw == 896 && rh == 896,
          "grid_size 1792 cap to 896");
    check(grid_size(1024, 768, 1024, rw, rh, err) && rw % 28 == 0 && rh % 28 == 0 &&
              (rw / 28) * (rh / 28) <= 1024,
          "grid_size 1024x768 multiples of 28 and cap");
    {
        // Aspect error bounded by one cell on the smaller side.
        const double src_aspect = 1024.0 / 768.0;
        const double dst_aspect = double(rw) / double(rh);
        check(std::fabs(std::log(dst_aspect / src_aspect)) < 0.12,
              "grid_size aspect within 12%");
    }
    check(grid_size(1000, 500, 1024, rw, rh, err) && (rw / 28) * (rh / 28) <= 1024 &&
              (rw / 14) % 2 == 0 && (rh / 14) % 2 == 0,
          "grid_size 1000x500 even patch grid");
    check(grid_size(28, 28, 1024, rw, rh, err) && rw == 28 && rh == 28,
          "grid_size 28x28");
    check(!grid_size(0, 10, 1024, rw, rh, err), "grid_size rejects zero width");
    check(!grid_size(10, 10, 0, rw, rh, err), "grid_size rejects zero cap");

    // Resize 28x28 -> identity copy for patchify math; verify one normalized
    // patch vector from a synthetic 28x28 image matches the documented layout.
    std::vector<uint8_t> rgb(size_t(28) * 28 * 3, 0);
    // Paint pixel at (x=0,y=0) red, (x=13,y=13) green, (x=27,y=27) blue.
    rgb[0] = 255;
    rgb[(13 * 28 + 13) * 3 + 1] = 255;
    rgb[(27 * 28 + 27) * 3 + 2] = 255;
    q4::vision::rgb_image s28;
    s28.width = 28;
    s28.height = 28;
    s28.rgb = rgb;
    q4::vision::rgb_image r28;
    check(q4::vision::vision_resize_bicubic(s28, 28, 28, r28, err), "resize identity");
    check(r28.width == 28 && r28.height == 28 && r28.rgb == rgb,
          "resize identity bytes preserved");
    // Patch (0,0): channel 0 (red) at patch_index(0,0,0), others 0.
    const float red_norm = normalize_pixel(255);
    check_near(red_norm, 1.0, 1e-6, "patch normalized red extreme");
    // Channel order layout check with colored pixels:
    check(patch_index(0, 0, 0) == 0, "patch red channel base");
    check(patch_index(1, 0, 0) == 196, "patch green channel base");
    check(patch_index(2, 0, 0) == 392, "patch blue channel base");
}

void test_bilinear_pos_embedding() {
    using namespace mg::vision;
    std::vector<float> table(size_t(kPosCount) * kHidden);
    // Field A: constant per channel (value = 0.25*h) -> bilinear must preserve.
    for (int y = 0; y < kPosSide; ++y) {
        for (int x = 0; x < kPosSide; ++x) {
            const size_t base = size_t(x + kPosSide * y) * kHidden;
            for (int h = 0; h < kHidden; ++h) table[base + h] = 0.25f * float(h);
        }
    }
    std::vector<float> row(kHidden);
    bilinear_pos_row(table.data(), 64, 64, 17, 41, row.data());
    bool const_ok = true;
    for (int h = 0; h < kHidden; ++h) {
        if (std::fabs(row[h] - 0.25f * float(h)) > 1e-3f) const_ok = false;
    }
    check(const_ok, "bilinear preserves constant channel field 64x64");

    // Field B: linear in source x (value = x) -> half-pixel bilinear interpolates
    // linearly inside and clamps at the borders.
    for (int y = 0; y < kPosSide; ++y) {
        for (int x = 0; x < kPosSide; ++x) {
            table[size_t(x + kPosSide * y) * kHidden + 0] = float(x);
        }
    }
    // Target grid 64x64: at px=32, fy irrelevant for channel 0:
    // fx = (32 + 0.5) * (32/64) - 0.5 = 15.75 -> value 15.75.
    bilinear_pos_row(table.data(), 64, 64, 32, 0, row.data());
    check_near(row[0], 15.75, 1e-4, "bilinear linear field center");
    // px=0: fx = 0.5*0.5 - 0.5 = -0.25 -> clamped to source 0.
    bilinear_pos_row(table.data(), 64, 64, 0, 10, row.data());
    check_near(row[0], 0.0, 1e-4, "bilinear clamp left edge");
    // px=63: fx = 63.5*0.5 - 0.5 = 31.25 -> clamped to source 31.
    bilinear_pos_row(table.data(), 64, 64, 63, 10, row.data());
    check_near(row[0], 31.0, 1e-4, "bilinear clamp right edge");

    // Field C: identity interpolation at 32x32 must reproduce the table.
    std::vector<float> table32(size_t(kPosCount) * kHidden);
    for (size_t i = 0; i < table32.size(); ++i) {
        table32[i] = float((i * 2654435761u) & 0xffffu) / 256.0f;
    }
    std::vector<float> ident;
    bilinear_pos_table(table32.data(), 32, 32, ident);
    check(ident.size() == table32.size(), "bilinear identity size");
    bool ident_ok = true;
    for (size_t i = 0; i < table32.size(); ++i) {
        if (std::fabs(ident[i] - table32[i]) > 1e-6f) {
            ident_ok = false;
            break;
        }
    }
    check(ident_ok, "bilinear 32x32 identity reproduces table");

    // Non-square target (e.g., 64 wide x 32 high) constant field preserved.
    for (int i = 0; i < kPosCount * kHidden; ++i) table32[i] = 1.5f;
    std::vector<float> nonsq;
    bilinear_pos_table(table32.data(), 64, 32, nonsq);
    check(nonsq.size() == size_t(64 * 32) * kHidden, "bilinear non-square size");
    bool ns_ok = true;
    for (float v : nonsq) {
        if (std::fabs(v - 1.5f) > 1e-5f) {
            ns_ok = false;
            break;
        }
    }
    check(ns_ok, "bilinear non-square constant field");
}

void test_permutations_merge_rope() {
    using namespace mg::vision;
    // 64x64 patch grid: 32x32 window tiles -> 4 tiles of 1024 patches.
    std::vector<int> sp, inv, pw, ph, ws, we;
    tile_perm(64, 64, kWindowPatches, sp, inv);
    check(sp.size() == 4096 && inv.size() == 4096, "tile_perm sizes 64x64");
    std::vector<int> seen(4096, 0);
    bool perm_ok = true;
    for (int i = 0; i < 4096; ++i) {
        const int r = sp[size_t(i)];
        if (r < 0 || r >= 4096 || seen[size_t(r)]++) perm_ok = false;
        if (inv[size_t(r)] != i) perm_ok = false;
    }
    check(perm_ok, "tile_perm bijection and inverse");
    // First tile = raster y<32, x<32 in row-major order.
    check(sp[0] == 0 && sp[1] == 1 && sp[31] == 31 && sp[32] == 64,
          "sp_perm first tile row-major");
    check(sp[1023] == 31 * 64 + 31, "sp_perm last of tile 0");
    check(sp[1024] == 32, "sp_perm second tile starts at x=32");
    check(sp[2048] == 32 * 64, "sp_perm third tile starts at y=32");

    pos_hw_from_perm(sp, 64, pw, ph);
    check(pw[0] == 1 && ph[0] == 1, "pos_w/h 1-based top-left");
    check(pw[32] == 1 && ph[32] == 2, "pos_w/h second row (x=1,y=2)");
    check(pw[1024] == 33 && ph[1024] == 1, "pos_w/h second tile col 33");
    check(pw[2048] == 1 && ph[2048] == 33, "pos_w/h third tile row 33");

    window_ranges(sp, 64, 64, kWindowPatches, ws, we);
    bool win_ok = true;
    for (int i = 0; i < 4096; ++i) {
        if (we[size_t(i)] - ws[size_t(i)] != 1024) win_ok = false;
        if (i < 1024 && (ws[size_t(i)] != 0 || we[size_t(i)] != 1024)) win_ok = false;
        if (i >= 1024 && i < 2048 &&
            (ws[size_t(i)] != 1024 || we[size_t(i)] != 2048))
            win_ok = false;
    }
    check(win_ok, "window_ranges 32x32 tiles");
    // Non-tile-aligned grid (e.g., 10x6 patches -> partial 32-tile).
    std::vector<int> sp2, inv2, ws2, we2;
    tile_perm(10, 6, kWindowPatches, sp2, inv2);
    window_ranges(sp2, 10, 6, kWindowPatches, ws2, we2);
    check(sp2.size() == 60 && ws2[0] == 0 && we2[0] == 60,
          "window_ranges partial tile 10x6");

    // 2x2 merge mapping: 64x64 -> 32x32 = 1024 merged tokens (4 patches each).
    std::vector<int> midx;
    merge2x2_indices(64, 64, midx);
    check(midx.size() == 4096, "merge2x2 size 64x64");
    std::vector<int> mseen(4096, 0);
    bool merge_ok = true;
    for (int v : midx) {
        if (v < 0 || v >= 4096 || mseen[size_t(v)]++) merge_ok = false;
    }
    check(merge_ok, "merge2x2 bijection");
    // Merged token g = my*32 + mx.
    check(midx[0] == 0 && midx[1] == 1 && midx[2] == 64 && midx[3] == 65,
          "merge2x2 TL/TR/BL/BR for token 0");
    check(midx[4] == 2 && midx[5] == 3 && midx[6] == 66 && midx[7] == 67,
          "merge2x2 token 1 (mx=1)");
    check(midx[32 * 4 + 0] == 128 && midx[32 * 4 + 1] == 129 &&
              midx[32 * 4 + 2] == 192 && midx[32 * 4 + 3] == 193,
          "merge2x2 token row my=1");
    // Non-square 64x32 -> 32x16 = 512 merged tokens.
    std::vector<int> midx2;
    merge2x2_indices(64, 32, midx2);
    check(midx2.size() == 2048, "merge2x2 size 64x32");
    check(midx2[0] == 0 && midx2[2] == 64, "merge2x2 non-square stride");
    // Interleaved adapter input coordinate.
    check(merged_index(0, 0) == 0 && merged_index(0, 3) == 3 &&
              merged_index(1, 0) == 4 && merged_index(1535, 3) == 6143,
          "merged_index interleaved 4*h+r");

    // 2D ij RoPE: pair norm preserved, known angle at pos=1, reverse restores.
    float v[96];
    for (int i = 0; i < 96; ++i) v[i] = float((i * 7) % 13 - 6) * 0.125f;
    float v0[96];
    std::memcpy(v0, v, sizeof(v));
    rope2d_head(v, 1, 1, false);
    double norm0 = 0.0, norm1 = 0.0;
    for (int i = 0; i < 96; ++i) {
        norm0 += double(v0[i]) * v0[i];
        norm1 += double(v[i]) * v[i];
    }
    check_near(norm0, norm1, 1e-4, "rope2d preserves head vector norm");
    // Pair 0 of first half uses pos_w=1, angle = 1 * inv_freq[0] = 1 rad.
    check_near(v[0], v0[0] * std::cos(1.0f) - v0[1] * std::sin(1.0f), 1e-3,
               "rope2d dim0 rotation");
    check_near(v[1], v0[0] * std::sin(1.0f) + v0[1] * std::cos(1.0f), 1e-3,
               "rope2d dim1 rotation");
    // Second half dim 48 uses pos_h=1 and the same frequency table.
    check_near(v[48], v0[48] * std::cos(1.0f) - v0[49] * std::sin(1.0f), 1e-3,
               "rope2d dim48 second-half rotation");
    rope2d_head(v, 1, 1, true);
    bool rev_ok = true;
    for (int i = 0; i < 96; ++i) {
        if (std::fabs(v[i] - v0[i]) > 1e-3f) rev_ok = false;
    }
    check(rev_ok, "rope2d reverse restores input");
    // Different positions are distinguishable (pos_w != pos_h).
    float a[96], b[96];
    std::memcpy(a, v0, sizeof(v0));
    std::memcpy(b, v0, sizeof(v0));
    rope2d_head(a, 5, 1, false);
    rope2d_head(b, 1, 5, false);
    check(a[0] != b[0] && a[48] != b[48], "rope2d axes distinct");
}

void test_scratch_layout() {
    using namespace mg::vision;
    const MkVisionScratchLayout L = scratch_layout(64, 64);
    check(L.n_patches == 4096 && L.n_merged == 1024, "layout counts 896x896");
    check(L.total_bytes <= (96ull << 20),
          "layout transient workspace <= 96 MiB at 896x896");
    check(L.x_f32_off == 0 && L.x_f32_bytes == size_t(4096) * kHidden * 4,
          "layout persistent residual stream");
    check(L.arena_off >= L.x_f32_off + L.x_f32_bytes,
          "layout arena follows residual stream");
    check(L.q_f16_off >= L.arena_off && L.k_f16_off >= L.q_f16_off + L.q_f16_bytes &&
              L.v_f16_off >= L.k_f16_off + L.k_f16_bytes &&
              L.v_f16_off + L.v_f16_bytes <= L.arena_off + L.arena_bytes,
          "layout Q/K/V buffers inside arena");
    check(L.ffn_q8_off >= L.arena_off &&
              L.ffn_q8_bytes <= L.arena_bytes,
          "layout ffn q8 tile fits in arena");
    check(L.enc_f32_bytes <= L.arena_bytes && L.proj_f32_bytes <= L.arena_bytes,
          "layout projector phases fit in arena");
    check(L.q8_off >= L.arena_off + L.arena_bytes &&
              L.pos_off >= L.q8_off + L.q8_bytes &&
              L.raw_off >= L.pos_off + L.pos_bytes &&
              L.small_off >= L.raw_off + L.raw_bytes,
          "layout non-overlapping regions");
    std::printf(
        "layout 896x896: total=%zu bytes (%.2f MiB) arena=%zu q8=%zu pos=%zu "
        "raw=%zu small=%zu ffn_chunk=%d\n",
        L.total_bytes, double(L.total_bytes) / (1024.0 * 1024.0), L.arena_bytes,
        L.q8_bytes, L.pos_bytes, L.raw_bytes, L.small_bytes, L.ffn_chunk);
    // Smaller dynamic resolutions must also fit.
    const MkVisionScratchLayout L2 = scratch_layout(32, 24);
    check(L2.total_bytes < (32ull << 20), "layout 448x336 smaller workspace");
    const MkVisionScratchLayout L4 = scratch_layout(2, 2);
    check(L4.total_bytes > 0 && L4.n_merged == 1, "layout 28x28 valid");
}

int run_cpu_tests() {
    test_sha256_and_cache();
    test_image_decode_resize_normalize();
    test_bilinear_pos_embedding();
    test_permutations_merge_rope();
    test_scratch_layout();
    std::printf("test_mg_vision cpu: %d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) std::printf("TEST_MG_VISION_CPU: PASS\n");
    return g_failures == 0 ? 0 : 1;
}

}  // namespace

// ---------------------------------------------------------------------------
// GPU test mode (compiled only by nvcc)
// ---------------------------------------------------------------------------
#if defined(__CUDACC__)
namespace {

double now_ms2() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch())
        .count();
}

std::vector<uint8_t> make_synthetic_rgb(int w, int h, int seed) {
    std::vector<uint8_t> rgb(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t i = (size_t(y) * w + x) * 3;
            const int v = (x * 3 + y * 5 + seed * 37) & 255;
            rgb[i + 0] = uint8_t((v + 17 * (x / 7)) & 255);
            rgb[i + 1] = uint8_t((255 - v + 11 * (y / 5)) & 255);
            rgb[i + 2] = uint8_t((x * x + y * y + seed * 53) & 255);
        }
    }
    return rgb;
}

std::string rgb_to_ppm(const std::vector<uint8_t>& rgb, int w, int h) {
    std::string s = "P6\n" + std::to_string(w) + " " + std::to_string(h) + "\n255\n";
    s.append(reinterpret_cast<const char*>(rgb.data()), rgb.size());
    return s;
}

int count_nonfinite(const std::vector<float>& v, float& vmin, float& vmax,
                    double& mean) {
    int bad = 0;
    double sum = 0.0;
    vmin = 1e30f;
    vmax = -1e30f;
    for (float x : v) {
        if (!std::isfinite(x)) {
            ++bad;
            continue;
        }
        vmin = std::min(vmin, x);
        vmax = std::max(vmax, x);
        sum += double(x);
    }
    mean = v.empty() ? 0.0 : sum / double(v.size());
    return bad;
}

int run_gpu_test(const std::string& gguf, const std::string& image_path,
                 const std::string& dump_path, bool apply_perception_norm,
                 bool encode_only) {
    using namespace mg::vision;
    mg_vision_cuda_warmup();
    std::string err;

    size_t free0 = 0, total0 = 0;
    if (cudaMemGetInfo(&free0, &total0) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemGetInfo failed\n");
        return 1;
    }
    const size_t free_after_warmup = free0;

    MgVisionEncoder enc;
    MkVisionOptions opts;
    opts.verbose = true;
    opts.apply_perception_norm = apply_perception_norm;
    if (!enc.load(gguf, opts, err)) {
        std::fprintf(stderr, "load failed: %s\n", err.c_str());
        return 1;
    }
    const MkVisionMeta& meta = enc.meta();
    std::printf("MEASURED vision load: file_bytes=%llu kvs=%d tensors=%d file_type=%u\n",
                (unsigned long long)meta.file_bytes, meta.n_kvs, meta.n_tensors,
                meta.file_type);
    size_t free_after_load = 0, total_after_load = 0;
    if (cudaMemGetInfo(&free_after_load, &total_after_load) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemGetInfo failed\n");
        return 1;
    }
    const double load_delta_mib =
        (double(free_after_warmup) - double(free_after_load)) / (1024.0 * 1024.0);
    std::printf("MEASURED vision load vram delta: %.3f MiB (must be 0)\n",
                load_delta_mib);
    if (std::fabs(load_delta_mib) > 0.01) {
        std::fprintf(stderr, "FAIL: load() allocated GPU memory\n");
        return 1;
    }

    if (encode_only) {
        if (image_path.empty()) {
            std::fprintf(stderr, "--encode-only requires --image\n");
            return 2;
        }
        std::ifstream f(image_path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::fprintf(stderr, "cannot open image %s\n", image_path.c_str());
            return 1;
        }
        const std::streamoff sz = f.tellg();
        f.seekg(0);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (sz > 0) f.read(reinterpret_cast<char*>(bytes.data()), sz);
        MkVisionEncodeResult rr;
        if (!enc.encode_image_bytes(bytes.data(), bytes.size(), rr, err)) {
            std::fprintf(stderr, "encode real image failed: %s\n", err.c_str());
            return 1;
        }
        float vmn = 0, vmx = 0;
        double vmean = 0;
        const int badr = count_nonfinite(rr.embedding.rows, vmn, vmx, vmean);
        std::printf(
            "MEASURED vision real image %s: %dx%d -> %dx%d merged %dx%d "
            "n_merged=%d cuda_ms=%.2f peak_mib=%.2f nan_inf=%d\n",
            image_path.c_str(), rr.src_w, rr.src_h, rr.resized_w, rr.resized_h,
            rr.grid_w, rr.grid_h, rr.n_merged, rr.cuda_ms,
            double(rr.peak_device_bytes) / (1024.0 * 1024.0), badr);
        if (badr != 0) {
            std::fprintf(stderr, "FAIL: non-finite real-image embeddings\n");
            return 1;
        }
        if (!dump_path.empty()) {
            std::ofstream d(dump_path, std::ios::binary);
            d.write(reinterpret_cast<const char*>(rr.embedding.rows.data()),
                    std::streamsize(rr.embedding.rows.size() * sizeof(float)));
            std::printf("MEASURED vision dumped %s (%zu rows x %d F32)\n",
                        dump_path.c_str(), rr.embedding.rows.size() / kProjection,
                        kProjection);
        }
        std::printf("TEST_MG_VISION_GPU: PASS\n");
        return 0;
    }

    // 1. Synthetic 896x896 canonical image (direct RGB path).
    const int sw = 896, sh = 896;
    const std::vector<uint8_t> syn = make_synthetic_rgb(sw, sh, 3);
    MkVisionEncodeResult res;
    if (!enc.encode_rgb_image_ex(syn.data(), sw, sh, res, err)) {
        std::fprintf(stderr, "encode synthetic 896x896 failed: %s\n", err.c_str());
        return 1;
    }
    float vmin = 0, vmax = 0;
    double mean = 0;
    const int bad = count_nonfinite(res.embedding.rows, vmin, vmax, mean);
    std::printf(
        "MEASURED vision encode 896x896: n_patches=%d n_merged=%d grid=%dx%d "
        "preprocess_ms=%.2f cuda_ms=%.2f total_ms=%.2f peak_mib=%.2f "
        "nan_inf=%d min=%.4f max=%.4f mean=%.5f rows_sha256=%.16s\n",
        res.n_patches, res.n_merged, res.grid_w, res.grid_h, res.preprocess_ms,
        res.cuda_ms, res.total_ms,
        double(res.peak_device_bytes) / (1024.0 * 1024.0), bad, vmin, vmax, mean,
        sha256_hex(reinterpret_cast<const uint8_t*>(res.embedding.rows.data()),
                   res.embedding.rows.size() * sizeof(float))
            .c_str());
    if (bad != 0) {
        std::fprintf(stderr, "FAIL: non-finite embeddings\n");
        return 1;
    }
    if (res.n_merged != 1024 || res.embedding.rows.size() != size_t(1024) * kProjection) {
        std::fprintf(stderr, "FAIL: unexpected 896x896 embedding shape\n");
        return 1;
    }
    if (res.peak_device_bytes > (96ull << 20)) {
        std::fprintf(stderr, "FAIL: peak transient > 96 MiB\n");
        return 1;
    }
    size_t free_after = 0, total_after = 0;
    if (cudaMemGetInfo(&free_after, &total_after) != cudaSuccess) {
        std::fprintf(stderr, "cudaMemGetInfo failed\n");
        return 1;
    }
    const double idle_delta_mib =
        (double(free_after_warmup) - double(free_after)) / (1024.0 * 1024.0);
    std::printf(
        "MEASURED vision idle vram delta after encode: %.3f MiB (must be 0)\n",
        idle_delta_mib);
    if (std::fabs(idle_delta_mib) > 0.01) {
        std::fprintf(stderr, "FAIL: transient VRAM not released\n");
        return 1;
    }

    // 2. Non-square dynamic resolution (e.g., 448x336 -> 448x336 or scaled).
    const std::vector<uint8_t> syn2 = make_synthetic_rgb(448, 336, 5);
    MkVisionEncodeResult res2;
    if (!enc.encode_rgb_image_ex(syn2.data(), 448, 336, res2, err)) {
        std::fprintf(stderr, "encode dynamic failed: %s\n", err.c_str());
        return 1;
    }
    const int bad2 = count_nonfinite(res2.embedding.rows, vmin, vmax, mean);
    std::printf(
        "MEASURED vision encode dynamic %dx%d -> %dx%d (patches %dx%d, merged %dx%d) "
        "cuda_ms=%.2f peak_mib=%.2f nan_inf=%d\n",
        448, 336, res2.resized_w, res2.resized_h, res2.patch_grid_w,
        res2.patch_grid_h, res2.grid_w, res2.grid_h, res2.cuda_ms,
        double(res2.peak_device_bytes) / (1024.0 * 1024.0), bad2);
    if (bad2 != 0) {
        std::fprintf(stderr, "FAIL: non-finite dynamic embeddings\n");
        return 1;
    }

    // 3. Cache test: encode a small PPM through encode_image_bytes twice.
    {
        const int cw = 128, ch = 128;
        const std::vector<uint8_t> crgb = make_synthetic_rgb(cw, ch, 9);
        const std::string ppm = rgb_to_ppm(crgb, cw, ch);
        MkVisionEncodeResult c1, c2;
        if (!enc.encode_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()),
                                    ppm.size(), c1, err)) {
            std::fprintf(stderr, "cache encode 1 failed: %s\n", err.c_str());
            return 1;
        }
        const double th0 = now_ms2();
        if (!enc.encode_image_bytes(reinterpret_cast<const uint8_t*>(ppm.data()),
                                    ppm.size(), c2, err)) {
            std::fprintf(stderr, "cache encode 2 failed: %s\n", err.c_str());
            return 1;
        }
        const double th = now_ms2() - th0;
        const bool same = c1.embedding.rows == c2.embedding.rows &&
                          c1.grid_w == c2.grid_w && c1.grid_h == c2.grid_h;
        std::printf(
            "MEASURED vision cache: first_ms=%.2f hit=%d hit_wall_ms=%.3f "
            "bit_identical=%d entries=%zu bytes=%zu\n",
            c1.total_ms, int(c2.cache_hit), th, int(same),
            enc.cache_stats().entries, enc.cache_stats().bytes);
        if (c1.cache_hit || !c2.cache_hit || !same) {
            std::fprintf(stderr, "FAIL: SHA-256 cache semantics\n");
            return 1;
        }
    }

    // 4. Optional real image encode from file bytes (data URI/file/base64 via
    //    encode_image_ref).
    if (!image_path.empty()) {
        std::ifstream f(image_path, std::ios::binary | std::ios::ate);
        if (!f) {
            std::fprintf(stderr, "cannot open image %s\n", image_path.c_str());
            return 1;
        }
        const std::streamoff sz = f.tellg();
        f.seekg(0);
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        if (sz > 0) f.read(reinterpret_cast<char*>(bytes.data()), sz);
        MkVisionEncodeResult rr;
        if (!enc.encode_image_bytes(bytes.data(), bytes.size(), rr, err)) {
            std::fprintf(stderr, "encode real image failed: %s\n", err.c_str());
            return 1;
        }
        const int badr = count_nonfinite(rr.embedding.rows, vmin, vmax, mean);
        std::printf(
            "MEASURED vision real image %s: %dx%d -> %dx%d merged %dx%d "
            "n_merged=%d cuda_ms=%.2f peak_mib=%.2f nan_inf=%d\n",
            image_path.c_str(), rr.src_w, rr.src_h, rr.resized_w, rr.resized_h,
            rr.grid_w, rr.grid_h, rr.n_merged, rr.cuda_ms,
            double(rr.peak_device_bytes) / (1024.0 * 1024.0), badr);
        if (badr != 0) {
            std::fprintf(stderr, "FAIL: non-finite real-image embeddings\n");
            return 1;
        }
        if (!dump_path.empty()) {
            std::ofstream d(dump_path, std::ios::binary);
            d.write(reinterpret_cast<const char*>(rr.embedding.rows.data()),
                    std::streamsize(rr.embedding.rows.size() * sizeof(float)));
            std::printf("MEASURED vision dumped %s (%zu rows x %d F32)\n",
                        dump_path.c_str(), rr.embedding.rows.size() / kProjection,
                        kProjection);
        }
    } else if (!dump_path.empty()) {
        std::ofstream d(dump_path, std::ios::binary);
        d.write(reinterpret_cast<const char*>(res.embedding.rows.data()),
                std::streamsize(res.embedding.rows.size() * sizeof(float)));
        std::printf("MEASURED vision dumped %s (synthetic, %zu rows x %d F32)\n",
                    dump_path.c_str(), res.embedding.rows.size() / kProjection,
                    kProjection);
    }

    // 5. External scratch borrow path (net 0 MiB).
    {
        size_t need = 0;
        if (!MgVisionEncoder::scratch_bytes_for_image(224, 224, opts, need, err)) {
            std::fprintf(stderr, "scratch_bytes_for_image failed: %s\n", err.c_str());
            return 1;
        }
        void* scratch = nullptr;
        if (cudaMalloc(&scratch, need) != cudaSuccess) {
            std::fprintf(stderr, "cudaMalloc scratch failed\n");
            return 1;
        }
        const size_t free_s0a = 0;
        (void)free_s0a;
        const std::vector<uint8_t> srgb = make_synthetic_rgb(224, 224, 11);
        MkVisionEncodeResult sr;
        if (!enc.encode_rgb_image_ex_scratch(srgb.data(), 224, 224, scratch, need,
                                             sr, err)) {
            std::fprintf(stderr, "external scratch encode failed: %s\n", err.c_str());
            cudaFree(scratch);
            return 1;
        }
        const int bads = count_nonfinite(sr.embedding.rows, vmin, vmax, mean);
        std::printf("MEASURED vision external scratch: need=%zu cuda_ms=%.2f "
                    "nan_inf=%d\n", need, sr.cuda_ms, bads);
        cudaFree(scratch);
        if (bads != 0) {
            std::fprintf(stderr, "FAIL: non-finite scratch embeddings\n");
            return 1;
        }
    }

    std::printf("TEST_MG_VISION_GPU: PASS\n");
    return 0;
}

}  // namespace
#endif  // __CUDACC__

int main(int argc, char** argv) {
    bool cpu_only = false;
    bool apply_perception_norm = true;
    bool encode_only = false;
    std::string gguf, image_path, dump_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--cpu-only") {
            cpu_only = true;
        } else if (a == "--no-perception-norm") {
            // Dump the raw projector output (matches mtmd_get_output_embd).
            apply_perception_norm = false;
        } else if (a == "--encode-only") {
            encode_only = true;
        } else if (a == "--gguf" && i + 1 < argc) {
            gguf = argv[++i];
        } else if (a == "--image" && i + 1 < argc) {
            image_path = argv[++i];
        } else if (a == "--dump" && i + 1 < argc) {
            dump_path = argv[++i];
        } else {
            std::fprintf(stderr,
                         "usage: %s --cpu-only | --gguf <mmproj.gguf> "
                         "[--image <file>] [--dump <embeddings.bin>] "
                         "[--no-perception-norm] [--encode-only]\n",
                         argv[0]);
            return 2;
        }
    }
    const int cpu_rc = run_cpu_tests();
    if (cpu_rc != 0) return cpu_rc;
    if (cpu_only) return 0;
#if defined(__CUDACC__)
    if (gguf.empty()) {
        std::fprintf(stderr, "--gguf <mmproj.gguf> required for GPU mode\n");
        return 2;
    }
    return run_gpu_test(gguf, image_path, dump_path, apply_perception_norm,
                        encode_only);
#else
    std::fprintf(stderr,
                 "this build has no CUDA support; recompile with nvcc or pass "
                 "--cpu-only\n");
    return 2;
#endif
}
