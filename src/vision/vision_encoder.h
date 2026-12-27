#pragma once
// Phase 8V: Qwen4 vision tower CUDA encoder (sm_86, 0 spills).
//
// Runs the full 27-block ViT + 2x2 spatial merger for one prepared still image
// in FP32 (cuBLAS SGEMM + custom exact kernels) while streaming the weights
// layer-by-layer from the host (mmap'd mmproj or decoded EXL3) into one
// transient GPU weight buffer. Every device allocation is freed before
// vision_encode() returns, leaving 0 MiB of permanent VRAM footprint.

#include "vision/image_io.h"
#include "vision/vision_model.h"

#include <cuda_runtime.h>
#include <string>
#include <vector>

namespace q4::vision {

struct VisionEncodeResult {
    int width = 0, height = 0;
    int nx = 0, ny = 0;
    int n_tokens = 0;
    std::vector<float> embd;  // [n_tokens][out_hidden] FP32
    double encode_ms = 0.0;   // wall time of the encode call
    double gpu_ms = 0.0;      // GPU-only span (events) if available
    uint64_t peak_alloc_bytes = 0;
};

// Encodes one prepared image. Returns false with err on failure (all device
// memory is released on both success and failure paths).
bool vision_encode(const VisionWeights& weights, const prepared_image& img,
                   VisionEncodeResult& out, std::string& err);

// Phase 12C: exact peak GPU scratch bytes vision_encode() will allocate for
// `n_patches` patches (x + K/V full-sequence state + shared chunk scratch +
// per-call constants + EXL3 weight staging), for transient VRAM reservation.
uint64_t vision_encode_peak_bytes(const VisionWeights& weights, int n_patches);

// Loads this translation unit's CUDA module (one-time ~2 MiB code footprint
// under CUDA lazy module loading) so a caller can establish a stable
// cudaMemGetInfo baseline before the first encode.
void vision_encoder_warmup();

}  // namespace q4::vision
