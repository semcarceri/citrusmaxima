# Vision stack

Pure C++20 + CUDA implementation of the Qwen4 vision encoder for both GGUF BF16 `mmproj` and EXL3 native 6-bit `model.visual.*` weights.

Architecture: Qwen4 ViT — 27 blocks, hidden 1152, 16 heads × 72, FFN 4304, GELU tanh, patch 16, temporal 2, spatial merge 2, 48×48 learned position grid, merger 4E → 4E → 2048.

## Components

| File | Role |
|---|---|
| `stb_image.h` | Vendored stb_image v2.30 (public domain / MIT dual license, see header) for PNG/JPEG/BMP/PNM decode with zero external dependencies |
| `image_io.{h,cpp}` | Image decode, base64/data-URI parsing, Qwen2-VL smart resize (factor 32, min_pixels 65536, max_pixels 16777216), Pillow-compatible bicubic resampling, normalize `(v/255 - 0.5) / 0.5`, patchify in 2×2 merge order |
| `vision_model.{h,cpp}` | Dual host loader: (a) GGUF mmproj (`v.*`/`mm.*`, BF16/F16/F32, zero-copy mmap where possible); (b) EXL3 `model.visual.*` safetensors (K=6 trellis decode with normalized H128 + suh/svh, lazily decoded FP32 host cache) |
| `vision_encoder.{h,cu}` | FP32 CUDA ViT: patch GEMM, align-corners bilinear position interpolation, vision RoPE, LayerNorm, online-softmax multi-head attention, GELU tanh, 2×2 merger; weights streamed through a small reusable buffer; all GPU allocations are freed before return |
| `multimodal.{h,cpp}` | Encodes image references, expands `<|image_pad|>` into `nx*ny` tokens, and creates M-RoPE position triples `(t,h,w)` for text and image tokens |

## Engine integration

- `CitrusEngine::run_gen_mm(prompt, MultimodalInput, ...)` replaces text embeddings at `<|image_pad|>` positions with projector rows and supplies per-cell `(t,h,w)` positions to QSA.
- Text-only runs use the same QSA kernels with `mrope_pos3 == nullptr` and perform identical arithmetic to the non-vision path.
- QSA M-RoPE uses interleaved sections `[11, 11, 10, 0]`; pooled indexer keys rotate at the first member cell's triple while cell/pool indexing remains linear.
- Vision weights are loaded lazily on the first image request and consume zero permanent VRAM; temporary working memory is released after encoding.
