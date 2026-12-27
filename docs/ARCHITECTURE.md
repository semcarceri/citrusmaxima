# Architecture

CitrusMaxima is a self-contained C++20/CUDA inference engine for the hybrid Qwen4-35B-A3B architecture. It does not use PyTorch, cuBLAS or an external inference runtime; CUDA runtime/driver libraries, the C++ standard library and a small vendored image decoder (`stb_image`) are the only dependencies.

## High-level pipeline

```mermaid
flowchart LR
    A[Prompt / image] --> B[Qwen4 chat encoder & tokenizer]
    B --> C[Prefill engine]
    C --> D[Qwen4 40-layer forward]
    D --> E[Speculative decode tree]
    E --> F[Sampling & output parser]
    F --> G[OpenAI streaming response]
    C --> H[Elastic KV VMM]
    D --> I[VRAM planner & hot/cold experts]
    E --> J[DFlash2 / MTP drafters]
```

## Qwen4-35B-A3B model shape

| Property | Value |
|---|---:|
| Total parameters (A7B active) | ~35B total / ~3B active |
| Layers | 40 |
| Hidden size | 2,048 |
| Attention pattern | 30 GDN (gated DeltaNet, state 32×128²) + 10 QSA (full attention) |
| QSA heads | 16 heads, 2 KV heads, head dim 256 |
| QSA indexer | 4 heads, dim 128, pooled budget 2,048, ratio 4 |
| Routed experts | 256 per MoE layer, top-8 routed per token |
| Shared expert | 1 per MoE layer, intermediate 512 |
| Router | FP32 exact-order top-k with bias |
| Hyper-connections (HC) | 4 streams, rank 256, 8,192-wide residual |
| PLE / n-gram | Layer-1 3-gram table, 16 heads × 128-dim, 160M rows |
| Vocabulary | 248,320 tokens (EOS 248,044) |
| RoPE | partial-rotary, theta 1e7, sections `[11, 11, 10, 0]` |

A layer runs HC attention/MLP mixing around either a **GDN recurrence** or **QSA indexed full attention**, then a routed+shared **MoE block**. The final head produces logits through the Qwen4 token embedding/output projection; PLE n-gram embeddings are injected at layer 1.

## Execution engine

- **Prefill**: chunked long-context prefill (default chunk 2048, capped at 1024 for cold-capable paths) with fused kernels for dense projections, GDN recurrence, QSA attention/indexer, HC mixing, MoE gate/up/down and shared expert. Writes directly into paged/elastic KV state and GDN recurrence state.
- **Decode**: token-by-token path, optionally CUDA-graphed for T=1 and speculative verify sizes (T=4/T=8/T=16), with warm KV/state access and hot expert weights resident in VRAM.
- **Batching**: speculative verification runs a tree of draft tokens in one forward pass and commits the winning path exactly.
- **CPU fallback**: the runtime dispatches host-side packing/dequant and cold-expert fallback across AVX-512 VNNI, AVX2+FMA+F16C and scalar implementations at startup via CPUID (`Q4_CPU_ISA=auto|avx512|avx2|scalar`). AVX-512 instructions are confined to dispatched regions; the baseline binary has zero stray AVX-512 functions.

## Weight formats and loaders

### GGUF (GSQ-RCO)

- Zero-dependency multi-shard GGUF v3 mmap reader (`src/format/gguf_loader.*`).
- Supports the tensor types used by Qwen4 GSQ-RCO checkpoints: `F32`, `F16`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `BF16` and `Q2_0`.
- Validates split shard counts and required model metadata; maps tensors zero-copy where possible.
- Hot experts are repacked at load time into a cache-friendly SoA layout (`src/kernels/cuda/moe_gguf_layout.h`) while preserving exact dequantization arithmetic.
- The shared Q8_0 n-gram/PLE table is accepted as shard 2 (`per_layer_token_embd.weight`) so the same loading path covers all model tensors.

### EXL3

- Native trellis loader for `4.17bpw_h5_ng8` safetensors (`K=8` trellis decode, 6-bit `model.visual.*`, MTP block, `ngram_embedding.safetensors`).
- On-the-fly trellis dequantization and matrix-vector kernels written specifically for Ampere (`sm_86`) and the wider multi-arch fatbin target set.
- Host dequantizers for embedding rows and PLE n-gram rows keep large tables out of VRAM until needed.

## Memory management

### VRAM planner

At startup, the planner reserves fixed VRAM for:

1. Hot-expert arena (placement driven by the expert profile or automatic planning)
2. Dense weights (GDN/QSA/shared/router, quantized to the locked dense layout)
3. Paged KV cache / GDN state / PLE state / LM head / workspace / rollback buffers
4. CUDA graph and runtime headroom

The locked planning rules keep `free_after_init >= 64 MiB` and choose the maximum hot-expert count that fits. For Q3_K on 16 GB this is **256/256 hot experts** at 8K, 128K and 256K. For EXL3 4.17bpw it is 228/256 at 8K and 224/256 at 128K with the 131K-context configuration.

### Elastic KV via CUDA VMM

`src/memory/elastic_kv.{h,cpp}` implements a virtual-memory-backed KV arena:

- KV pages are mapped on demand through `cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`.
- When VRAM is tight, unused tail hot-expert arena chunks can be lent to KV; cold experts fall back to a lazy engine and are restored deterministically when KV is reclaimed.
- `Q4_ELASTIC_KV=1` enables it (default). The allocator can grow to the requested context and reclaim back to the initial mapped token count between requests without leaking VRAM.
- Q3_K reaches **238,592 mapped tokens** in the 240K NIAH test and reclaims cleanly to 16,384 tokens after the sequence is reset.
- Vision requests can temporarily borrow VRAM (`vision-yield` / `vision-restore`) so high-resolution screenshots fit on tight-VRAM EXL3 while restoring the hot-expert set before LLM prefill.

### KV formats

`--kv-mode` supports zero-loss rotated formats and compatibility modes:

| Mode | Notes |
|---|---|
| `k6v4rot` | Default; zero-loss rotated 6/4-bit KV (848 B/token/layer accounting) |
| `k8v4rot`, `k8v2rot`, `k6v2rot`, `k6v3rot`, `k5v3rot`, `q4rot`, `int8` | Additional quantized paged KV layouts for memory/speed trade-offs |

The reference benchmark used `k6v4rot` for both quality and speed measurements.

## CUDA kernel stack

Custom kernels live under `src/kernels/cuda/`:

- **`moe_gguf.cu` / `moe_exl3.cu` / `hybrid_moe.cu`**: routed and shared expert GEMMs, router, bucketize/combine, EXL3 trellis decode, INT8 hot-expert path and CPU cold-expert fallback.
- **`dense_ops.cu`**: quantized dense projections (`Q4`, `Q5`, `Q6`, `Q8` layouts), LM head top-k shortlist/argmax, QA/projection helpers and exact sampling support.
- **`qsa.cu`**: QSA indexed full attention, paged KV/indexer access, prefill split-attention, pool-score/select, M-RoPE for vision.
- **`gdn.cu`**: gated DeltaNet conv/L2-norm, recurrence, chunked prefill prep/recurrence, rollback snapshots.
- **`hc_norm.cu`** (also mirrored at `src/runtime/hc_norm.cu`): hyper-connection norm/mix/inject kernels for decode and prefill.
- **`ple_gpu.cu`**: PLE n-gram table lookups and projection on GPU/host.
- **`dflash2.cu` / `src/runtime/dflash2.cpp`**: draft model forward, K/V ring buffer, tap projection, host selector.
- **`src/kernels/cuda/`** also includes tree metadata, sub-profiling hooks and tree-verification helpers.

All kernels are compiled with `-O3`, `--expt-relaxed-constexpr` and `ptxas -O3 -v`; spill diagnostics are part of the test/build discipline. The reference `sm_86` build has **0 bytes of spill stores/loads** across all compiled functions.

## Speculative decoding

- **Tree-DFlash2 + suffix** (`--drafter dflash2+suffix`):
  - Draft model produces a tree of candidate continuations conditioned on hidden taps captured from target layers.
  - Suffix matcher proposes exact copies from the current context when a long enough suffix match exists; an online gate avoids spending draft budget on low-value rounds.
  - The target verifies the tree in a batched CUDA graph; a deterministic selector chooses the winning path; GDN/PLE state rollback restores the exact state of the rejected branches.
  - Exact stochastic sampling uses GPU radix top-K plus Leviathan/Chen rejection sampling, so speculative outputs match non-speculative outputs bit-for-bit.
- **Native MTP** (`--drafter mtp`, `--mtp-steps 1..3`): EXL3 only; layer-40 MoE cold engine + dense draft block.
- **Greedy path**: `temperature: 0` forces exact bit-identical greedy decoding and bypasses stochastic rejection sampling.

## Multimodal vision

`src/vision/` implements the Qwen4 vision tower from scratch:

- Loads either GGUF BF16 `mmproj` (with M-RoPE) or EXL3 native 6-bit `model.visual.*`.
- Qwen2-VL-style smart resize (factor 32, Pillow-compatible bicubic resampling), patchify, learned position grid and 2×2 merger.
- CUDA ViT encoder with online-softmax attention and no cuBLAS; weights are streamed through a small reusable buffer so permanent VRAM cost is zero.
- Image placeholders expand into M-RoPE 3D position triples and are injected at QSA layers for both text and image tokens.
- Vision feature parity verification reports `cos = 1.000000000`, relative L2 `4.1e-6 … 8.05e-6`, and 0 B VRAM leak on the reference cases.

## Server and API layer

`src/server/` contains a POSIX-socket, dependency-free HTTP server:

- OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`.
- SSE streaming with usage, `reasoning_content`, `tool_calls`, stop strings and strict `tool_choice` handling.
- Qwen4 chat template encoder matching the reference tokenizer/template semantics (reasoning effort, tools, system prompts, multimodal placeholders, tool-result ordering).
- Prefix anchor cache (`O8`): snapshots GDN/PLE state at periodic positions (default 2,048-token stride, up to 4 anchors) and restores the longest matching prefix for repeated requests. Default anchor budget is host memory only; no permanent VRAM cost.
- `/stats`, `/v1/stats` and `/metrics` expose live throughput, queue, KV usage, expert residency, prefix cache and GPU/system telemetry.

See [SERVER.md](SERVER.md) for endpoint and flag details.

## Roadmap

- Mistral 5 Nano (NemoChonk 95B-A7B) support and IQ3_S/MXFP4 paths.
- Further EXL3 prefill/decode kernel tuning and long-context robustness.
- Expanded model/quantization compatibility and public reproducible benchmark scripts.

## Repository map

| Path | Responsibility |
|---|---|
| `src/format/` | GGUF, safetensors, EXL3 and Qwen4 model schema/loaders |
| `src/memory/` | VRAM planner and elastic KV VMM allocator |
| `src/kernels/cuda/` | CUDA kernels for dense, MoE, GDN, QSA, HC, PLE, vision support |
| `src/kernels/cpu/` | AVX-512/AVX2/scalar CPU kernels and cold-expert backends |
| `src/runtime/` | Engine lifecycle, forward pass orchestration, sampling, speculative decoding |
| `src/vision/` | Image decode, resize, vision model and CUDA encoder |
| `src/server/` | HTTP server, tokenizer/chat encoder, prefix cache |
| `src/spec/` | Suffix matcher and tree builder |
| `src/common/` | CPU dispatch, half helpers, doorbell, shared primitives |
