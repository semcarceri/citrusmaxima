#pragma once
// Phase M5-4: Pixtral vision tower for Mistral 5 Nano (NemoChonk 95B-A7B).
//
// Self-contained, zero-permanent-VRAM implementation:
//   * Host-only mmap GGUF mmproj loader (Q8_0 1.83 GB default / BF16 3.38 GB),
//     strict validation of the exact 28 KVs and 277 tensors.
//   * Exact preprocessing: Pixtral longest_edge=1540 resize rule, Pillow-
//     compatible bicubic (reuses src/vision/image_io.cpp), CLIP normalize,
//     patch-14 patchify with conv2d input order [c][kh][kw].
//   * Layer-streamed CUDA tensor-core encoder (F16 activations + F32
//     accumulation; runtime F32 reference path for exactness verification).
//     Streams weights through a double-buffered pinned H2D ring; every device
//     allocation is transient and released before encode returns (0 B VRAM).
//   * Prompt expansion for [IMG]=10 -> embedding span (merged tokens +
//     [IMG_BREAK] rows) followed by literal [IMG_END]=13.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace m5 {

// Fixed architecture constants (validated against mmproj metadata at init).
constexpr int kM5VisionHidden      = 2048;
constexpr int kM5VisionLayers      = 30;
constexpr int kM5VisionHeads       = 16;
constexpr int kM5VisionHeadDim     = 128;
constexpr int kM5VisionFfn         = 6144;
constexpr int kM5VisionPatch       = 14;
constexpr int kM5VisionMerge       = 2;
constexpr int kM5VisionLongestEdge = 1540;  // 55 * 28
constexpr int kM5VisionProjection  = 3072;  // text hidden size
constexpr int kM5VisionPatchDim    = 3 * kM5VisionPatch * kM5VisionPatch;  // 588
constexpr uint32_t kM5TokenImg      = 10;   // [IMG]
constexpr uint32_t kM5TokenImgBreak = 12;   // [IMG_BREAK]
constexpr uint32_t kM5TokenImgEnd   = 13;   // [IMG_END]

// Weight streaming ring: raw H2D slot capacity (double-buffered, 2 slots).
constexpr size_t kM5VisionRawTileBytes = 8ull * 1024ull * 1024ull;

// Exact transient device scratch layout for a patch grid (gx, gy) in either
// production F16 or F32 reference mode. Mirrors the EncoderResources
// allocations in m5_vision.cu (256-byte aligned): arena + double-buffered raw
// weight ring + weight stage + small buffers. The same layout is used when the
// caller lends a contiguous device scratch buffer (e.g. the server borrowing
// the decode expert-pool low prefix when free VRAM is tight at long context).
struct M5VisionScratchLayout {
    size_t arena_off = 0, arena_bytes = 0;
    size_t raw_ring_off = 0, raw_ring_bytes = 0;
    size_t stage_off = 0, stage_bytes = 0;
    size_t small_off = 0, small_bytes = 0;
    size_t total_bytes = 0;
};

inline M5VisionScratchLayout m5_vision_scratch_layout(int gx, int gy,
                                                      bool f32_reference) {
    auto al = [](size_t v) { return (v + 255) & ~size_t(255); };
    const size_t es = f32_reference ? 4 : 2;
    const size_t np = size_t(gx) * size_t(gy);
    const size_t S2 = np * 2048 * es;
    const int maxdim = gx > gy ? gx : gy;
    const size_t n_small_base = size_t(2048) * 62 + size_t(128) * size_t(maxdim);
    const size_t n_small_floats = n_small_base + (f32_reference ? 0 : np);
    M5VisionScratchLayout L;
    L.arena_off = 0;
    L.arena_bytes = 5 * S2;
    L.raw_ring_off = al(L.arena_bytes);
    L.raw_ring_bytes = 2 * kM5VisionRawTileBytes;
    L.stage_off = L.raw_ring_off + al(L.raw_ring_bytes);
    L.stage_bytes = f32_reference ? (32ull << 20) : (16ull << 20);
    L.small_off = L.stage_off + al(L.stage_bytes);
    L.small_bytes = ((n_small_floats * 4 + 255) / 256) * 256;
    L.total_bytes = L.small_off + al(L.small_bytes);
    return L;
}

enum class M5VisionMatrixFormat : uint8_t {
    F32 = 0,
    BF16 = 1,
    Q8_0 = 2,
};

// Host view of one matrix inside the read-only mmap'd GGUF. Logical layout is
// row-major: `rows` output channels (GGUF ne1 / ne3 for conv weights) by
// `cols` input channels (GGUF ne0, contiguous within a row).
struct M5VisionMatrixView {
    const uint8_t* data = nullptr;
    int64_t rows = 0;
    int64_t cols = 0;
    uint64_t row_bytes = 0;
    M5VisionMatrixFormat format = M5VisionMatrixFormat::F32;
};

struct M5VisionModelView {
    M5VisionMatrixView patch_embd;     // [2048, 588] F32 (conv 14x14x3)
    const float* pre_ln = nullptr;     // [2048] F32 RMSNorm weight
    const float* img_break = nullptr;  // [3072] F32 [IMG_BREAK] embedding
    struct Layer {
        M5VisionMatrixView q, k, v, o; // [2048,2048]
        const float* ln1 = nullptr;    // [2048] F32
        const float* ln2 = nullptr;    // [2048] F32
        M5VisionMatrixView gate, up;   // [6144,2048] (ne0=2048, ne1=6144)
        M5VisionMatrixView down;       // [2048,6144]
    };
    Layer layers[kM5VisionLayers];
    const float* input_norm = nullptr;  // [2048] F32 (mm.input_norm)
    M5VisionMatrixView patch_merger;    // [2048, 8192] F32
    M5VisionMatrixView mm1;             // [3072, 2048] Q8_0/BF16
    M5VisionMatrixView mm2;             // [3072, 3072] Q8_0/BF16
    float image_mean[3] = {0, 0, 0};
    float image_std[3] = {0, 0, 0};
    float rms_eps = 1e-5f;
    double rope_base = 10000.0;
};

struct M5VisionMeta {
    std::string path;
    M5VisionMatrixFormat matrix_format = M5VisionMatrixFormat::F32;
    uint32_t file_type = 0;
    uint64_t file_bytes = 0;
    int n_tensors = 0;
    int n_kvs = 0;
    float rms_eps = 1e-5f;
    double rope_base = 10000.0;
    float image_mean[3] = {0, 0, 0};
    float image_std[3] = {0, 0, 0};
};

// Embedding substitution span: `count` placeholder tokens at expanded-token
// index `start` are replaced by `rows` ([count][3072] row-major F32).
struct M5MmSpan {
    int start = 0;
    int count = 0;
    const float* rows = nullptr;
};

// One encoded image: projected merged rows interleaved with [IMG_BREAK] rows.
struct M5ImageEmbedding {
    int grid_h = 0;  // merged grid rows (p_y = gy/2)
    int grid_w = 0;  // merged grid cols (p_x = gx/2)
    std::vector<float> rows;  // [n_rows][3072]
    int n_rows() const {
        return rows.empty() ? 0 : int(rows.size() / kM5VisionProjection);
    }
};

struct M5VisionOptions {
    // CUDA-core FP32 reference path (verification only; larger scratch).
    bool f32_reference = false;
    bool verbose = false;
};

struct M5VisionEncodeResult {
    int src_width = 0, src_height = 0;
    int resized_width = 0, resized_height = 0;
    int patch_grid_h = 0, patch_grid_w = 0;  // gy, gx
    int grid_h = 0, grid_w = 0;              // merged p_y, p_x
    int n_patches = 0;
    int n_merged = 0;
    int n_rows = 0;  // embedding rows incl. [IMG_BREAK]
    std::vector<float> emb_rows;  // [n_rows][3072] F32
    double preprocess_ms = 0.0;
    double cuda_ms = 0.0;
    double total_ms = 0.0;
    uint64_t peak_device_bytes = 0;
    bool f32_reference = false;
};

// Pixtral resize plan: longest_edge=1540 then align up to 28 (=14*2).
bool m5_vision_resize_plan(int width, int height, int& out_w, int& out_h,
                           std::string& err);

class M5VisionEncoder {
public:
    M5VisionEncoder();
    ~M5VisionEncoder();
    M5VisionEncoder(M5VisionEncoder&&) noexcept;
    M5VisionEncoder& operator=(M5VisionEncoder&&) noexcept;
    M5VisionEncoder(const M5VisionEncoder&) = delete;
    M5VisionEncoder& operator=(const M5VisionEncoder&) = delete;

    // mmap + validate mmproj (host-only; performs no CUDA calls).
    bool init(const std::string& mmproj_path, std::string& err);
    bool init(const std::string& mmproj_path, const M5VisionOptions& opts,
              std::string& err);

    bool ready() const;
    const M5VisionMeta& meta() const;
    const M5VisionModelView& view() const;
    const M5VisionOptions& options() const;

    // Full RGB8 image (width*height*3) -> embedding rows with breaks.
    bool encode_rgb_image(const uint8_t* rgb, int width, int height,
                          std::vector<float>& out_emb, int& out_grid_h,
                          int& out_grid_w, std::string& err);
    bool encode_rgb_image(const uint8_t* rgb, int width, int height,
                          M5ImageEmbedding& out, std::string& err);
    bool encode_rgb_image_ex(const uint8_t* rgb, int width, int height,
                             M5VisionEncodeResult& out, std::string& err);
    // Same as encode_rgb_image_ex, but uses a caller-provided contiguous
    // device scratch buffer (256-byte aligned, >= scratch_bytes_for_image())
    // instead of transient cudaMalloc allocations. Used by the server to
    // borrow the decode expert-pool low prefix when free VRAM is insufficient
    // at long context; the encoder performs no ownership claim on `scratch`.
    bool encode_rgb_image_ex_scratch(const uint8_t* rgb, int width, int height,
                                     void* scratch, size_t scratch_bytes,
                                     M5VisionEncodeResult& out, std::string& err);
    // Exact device scratch bytes required to encode an RGB image of width x
    // height (matches m5_vision_scratch_layout for the resized patch grid).
    static bool scratch_bytes_for_image(int width, int height, bool f32_reference,
                                        size_t& out_bytes, std::string& err);

    // Expand each [IMG] token into `n_emb` placeholder slots (token id 0)
    // followed by literal [IMG_END] token id 13. out_spans point into
    // img_spans[i].rows; the caller must keep img_spans alive while spans are
    // consumed by prefill/decode.
    // When expected_positions is non-null it must list the exact token indices
    // of the real image content parts (as returned by tokenize_chat); the call
    // fails if the [IMG] tokens in `tokens` do not match that exact list, so
    // literal "[IMG]" text can never be mistaken for an image.
    static bool expand_image_tokens(const std::vector<uint32_t>& tokens,
                                    const std::vector<M5ImageEmbedding>& img_spans,
                                    std::vector<uint32_t>& out_tokens,
                                    std::vector<M5MmSpan>& out_spans,
                                    std::string& err,
                                    const std::vector<int>* expected_positions = nullptr);
    // Zero-copy overload for shared/pointer-held embeddings.
    static bool expand_image_tokens(const std::vector<uint32_t>& tokens,
                                    const std::vector<const M5ImageEmbedding*>& img_spans,
                                    std::vector<uint32_t>& out_tokens,
                                    std::vector<M5MmSpan>& out_spans,
                                    std::string& err,
                                    const std::vector<int>* expected_positions = nullptr);

    static int64_t rows_for_grid(int grid_h, int grid_w);
    static int64_t expanded_slots_for_grid(int grid_h, int grid_w);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    bool encode_rgb_image_ex_impl(const uint8_t* rgb, int width, int height,
                                  void* scratch, size_t scratch_bytes,
                                  M5VisionEncodeResult& out, std::string& err);
};

// Load CUDA module / initialize context so cudaMemGetInfo baselines are stable.
void m5_vision_cuda_warmup();

// Internal: host-prepared image + model view passed to the CUDA translation unit.
struct M5VisionPrepared {
    int src_w = 0, src_h = 0;
    int resized_w = 0, resized_h = 0;
    int gx = 0, gy = 0;  // patch grid (both even)
    int np = 0;          // gx * gy
    int patch_kpad = 0;  // padded patch input row width (multiple of 32)
    bool patch_f32 = false;
    // np rows of patch_kpad elements (F16 bits or F32), zero padded columns.
    std::vector<uint8_t> patch_data;
};

namespace detail {
struct M5VisionCudaResult {
    std::vector<float> merged_rows;  // [grid_h*grid_w][3072] F32
    int grid_h = 0, grid_w = 0;
    double cuda_ms = 0.0;
    uint64_t peak_device_bytes = 0;
};

bool m5_vision_cuda_encode(const M5VisionModelView& model,
                           const M5VisionPrepared& prep, bool f32_reference,
                           bool verbose, void* scratch_borrow,
                           size_t scratch_borrow_bytes, M5VisionCudaResult& out,
                           std::string& err);
}  // namespace detail

}  // namespace m5
