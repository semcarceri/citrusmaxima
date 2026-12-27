#pragma once
// Phase 8V: Qwen4-35B-A3B vision tower weights (dual-format, host-mapped).
//
// Two lossless loaders with identical logical layout:
//   * GGUF mmproj (clip.vision.* keys, v.* / mm.* tensors, BF16/F16/F32):
//     zero-copy pointers into the mmap'd GGUF shard (no duplicate files).
//   * EXL3 safetensors (model.visual.* in the model directory): K=6 EXL3
//     trellis matrices decoded with the checkpoint's mul1 codebook + normalized
//     128-point FWHT (dense layout), F16/BF16 dense tensors converted to FP32.
//
// Nothing here allocates GPU memory: all weights stay host-side (mmap or a
// lazily decoded host cache) and are streamed to the GPU per layer on demand.

#include "vision/image_io.h"

#include <cstdint>
#include <memory>
#include <string>

namespace q4::vision {

// Row-major [O][I] matrix on the host: either BF16 bits directly from an
// mmap'd GGUF tensor or decoded FP32 (EXL3 / F16 / F32).
struct HostMatrix {
    const float* f32 = nullptr;
    const uint16_t* bf16 = nullptr;
    int O = 0;
    int I = 0;
    bool is_bf16() const { return bf16 != nullptr; }
};

struct VisionLayerWeights {
    const float* ln1_w = nullptr;
    const float* ln1_b = nullptr;
    const float* ln2_w = nullptr;
    const float* ln2_b = nullptr;
    HostMatrix qkv;  // [3E][E], fused q|k|v
    const float* qkv_b = nullptr;
    HostMatrix o;    // [E][E]
    const float* o_b = nullptr;
    HostMatrix fc1;  // [F][E]
    const float* fc1_b = nullptr;
    HostMatrix fc2;  // [E][F]
    const float* fc2_b = nullptr;
};

struct VisionMergerWeights {
    const float* norm_w = nullptr;
    const float* norm_b = nullptr;
    HostMatrix fc1;  // [merger_hidden=4E][4E]
    const float* fc1_b = nullptr;
    HostMatrix fc2;  // [out_hidden=2048][4E]
    const float* fc2_b = nullptr;
};

class VisionWeights {
public:
    enum class Source { None, MmprojGGUF, Exl3Safetensors };

    VisionWeights();
    ~VisionWeights();
    VisionWeights(VisionWeights&&) noexcept;
    VisionWeights& operator=(VisionWeights&&) noexcept;
    VisionWeights(const VisionWeights&) = delete;
    VisionWeights& operator=(const VisionWeights&) = delete;

    static bool load_mmproj(const std::string& path, VisionWeights& out, std::string& err);
    static bool load_exl3(const std::string& model_dir, VisionWeights& out, std::string& err);
    // Resolves the vision weights for a model argument: explicit --mmproj wins;
    // otherwise an EXL3 directory uses its model.visual.* safetensors, and a
    // GGUF model path/directory auto-detects mmproj*.gguf beside the model.
    static bool load_auto(const std::string& model_arg, const std::string& mmproj_arg,
                          VisionWeights& out, std::string& err);

    const VisionGeometry& geom() const;
    Source source() const;
    const std::string& source_path() const;

    // Combined temporal patch kernel [E][3*ps*ps] FP32 (w0 + w1 for stills).
    const float* patch_w() const;
    const float* patch_b() const;    // [E]
    const float* pos_embed() const;  // [pos_count][E] FP32

    // Per-block weights (EXL3 matrices are decoded + cached on first use).
    bool layer(int il, VisionLayerWeights& out, std::string& err) const;
    bool merger(VisionMergerWeights& out, std::string& err) const;

    size_t host_cache_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace q4::vision
