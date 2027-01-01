# Architecture

CitrusMaxima is a self-contained C++20/CUDA inference engine for two hybrid
Mixture-of-Experts model families: **Qwen4-35B-A3B** and **Mistral 5 Nano /
NemoChonk-95B-A7B**. It does not use PyTorch, cuBLAS or an external inference
runtime; CUDA runtime/driver libraries, the C++ standard library and a small
vendored image decoder (`stb_image`) are the only dependencies.

## High-level pipelines

```mermaid
flowchart LR
    A[Prompt / image] --> B[Qwen4 chat encoder & tokenizer]
    B --> C[Prefill engine]
    C --> D[Qwen4 40-layer forward: GDN / QSA / HC / MoE]
    D --> E[Speculative decode tree]
    E --> F[Sampling & output parser]
    F --> G[OpenAI streaming response]
    C --> H[Elastic KV VMM]
    D --> I[VRAM planner & hot/cold experts]
    E --> J[DFlash2 / EXL3 MTP drafters]
```

```mermaid
flowchart LR
    A[Prompt / image] --> B[Mistral 5 Tekken encoder / Pixtral]
    B --> C[M5 prefill module]
    C --> D[M5 40-layer forward: GDP / DSA attention / latent MoE]
    D --> E[MTP-3 + suffix speculative decode]
    E --> F[Sampling & output parser]
    F --> G[OpenAI streaming response]
    C --> H[Host-down sidecar & expert cache]
    D --> I[KV VMM & session snapshot ring]
    E --> J[MXFP4 MTP drafter]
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

A layer runs HC attention/MLP mixing around either a **GDN recurrence** or
**QSA indexed full attention**, then a routed+shared **MoE block**. The final
head produces logits through the Qwen4 token embedding/output projection; PLE
n-gram embeddings are injected at layer 1.

## Mistral 5 Nano / NemoChonk-95B-A7B model shape

| Property | Value |
|---|---:|
| Layers | 40 (32 GDP + 8 attention; 28 latent MoE + 4 dense FFN) |
| Hidden size / vocabulary | 3,072 / 262,144 |
| Attention layers | Blocks 3, 7, 12, 17, 22, 27, 32, 36 |
| Attention | 16 query heads (dim 256), 1 KV head |
| DSA indexer | 4 heads × 128-dim, top-k 2,048 |
| GDP recurrence | 24 heads, k-dim 128, v-dim 64, 3 Householder updates, conv kernel 4 |
| Routed experts | 512 per MoE layer, top-10 per token |
| Latent / expert hidden / dense FFN | 768 / 4,096 / 12,288 |
| Residual streams | 3 (hyper-connection count) |
| Output head | Q4_K `[3072, 262144]` |
| Tokenizer | Tekken, read from GGUF metadata (not bundled) |
| Weight formats | GSQ-RCO `IQ3_S` (3.357 bpw) / `IQ3_XXS` (3.109 bpw) GGUF; MXFP4 MTP drafter |

## Execution engines

### Qwen4-35B-A3B

- **Prefill:** chunked long-context prefill (default chunk 2048, capped at 1024
  for cold-capable paths) with fused kernels for dense projections, GDN
  recurrence, QSA attention/indexer, HC mixing, MoE gate/up/down and shared
  expert. Writes directly into paged/elastic KV state and GDN recurrence state.
- **Decode:** token-by-token path, optionally CUDA-graphed for T=1 and
  speculative verify sizes (T=4/T=8/T=16), with warm KV/state access and hot
  expert weights resident in VRAM.
- **Speculative tree:**
  - Wave 7A adds a deterministic static T=8 score-margin gate below 96K
    (`t8_margin=1.16`, `min_ctx=8192`; env `Q4_T8_MARGIN`,
    `Q4_T8_MARGIN_MIN_CTX`): the T=8 candidate is skipped when its predicted
    tokens/ms score is below `s4 × t8_margin`. The forced-T8 `[96K,192K]` and
    adaptive `≥192K` paths are untouched. The policy is scoped to GGUF unless
    `Q4_T8_MARGIN` is explicitly set (EXL3 keeps its tuned adaptive path).
  - Wave 7B makes `ElasticKvAllocator` deterministic by resetting eviction and
    yield cursors in both reclaim fast/full paths (32K/64K `det_2x=True`).
  - EXL3 cold-expert path: PLE n-gram table mlock/prefetch (`Q4_PLE_MLOCK`,
    ~20.8 GB host span), cold-engine batch 16→32, FP16 `x_host` PCIe transfers
    and FP16 cold partial outputs (`Q4_EXL3_XHOST_FP16`,
    `Q4_EXL3_PARTIAL_FP16`), runtime decode partial-format policy (FP16
    partials for P ≥ 8192; `Q4_EXL3_PARTIAL_FP16_DECODE`), small-prompt FP32
    prefill restore (T ≤ 512), blocking-sync prefill event waits, prefill
    Elastic-KV clamp for the decode window, and async cold-pack repack on
    eviction through the armed worker pool.
- **Batching:** speculative verification runs a tree of draft tokens in one
  forward pass and commits the winning path exactly.
- **CPU fallback:** the runtime dispatches host-side packing/dequant and
  cold-expert fallback across AVX-512 VNNI, AVX2+FMA+F16C and scalar
  implementations at startup via CPUID (`Q4_CPU_ISA=auto|avx512|avx2|scalar`).
  AVX-512 instructions are confined to dispatched regions; the baseline binary
  has zero stray AVX-512 functions.

### Mistral 5 Nano

- **Prefill module (`m5_prefill`):** chunked prefill with tensor-core GEMM for
  dense/mixer projections, batched GDP recurrence, DSA attention/indexer, and
  MoE expert streaming with host pre-staging (`M5PF_*` knobs; Wave 6B defaults:
  1400 MiB pre-staging buffer ultimately sized to `min(M/105, experts) × max
  stride`, `M5_PF_KEEP_MB=768`, `M5PF_CPU_SAFETY=1.15` server-only,
  `M5PF_IDX_FAST` opt-in). Prefill host weights can be resident (sidecar) or
  streamed, with a 96 MiB survivor/remat scratch cap at ≥100K tokens.
- **Decode (`m5_gpu`):** CUDA-graphed decode with vectorized `k8v4rot` KV and
  Q8 indexer rows, persistent `M5Gpu`/shared expert pool, low-confidence
  hot-cache blend (`0.75×4-domain prior rank ensemble + full-prompt rank +
  recent-32 rank²`), merged DSA top-k and an adaptive verify cost model.
- **MTP-3 + suffix:** MXFP4 MTP drafter produces up to 3 draft tokens per step
  (`--draft-tokens 3 --draft-p-min 0.5`), combined with an exact suffix/N-gram
  drafter (`M5_MTP_SUFFIX`, default 6; `--gpu-suffix-max 64` from the launcher).
  Exact stochastic rejection sampling keeps outputs lossless.
- **Host worker pool:** `m5_host_avx512` dispatches AVX-512 VNNI / AVX2 / scalar
  cold-expert workers; server defaults `OMP_NUM_THREADS=8`, `M5_HOST_POOL=0`,
  `M5_TWO_STREAM=1`, `M5_HOST_PIN=1`, `M5_HOST_SPIN_US=0`. Idle workers back
  off with a pause/nanosleep pattern during GPU-only stretches.

## Weight formats and loaders

### GGUF (GSQ-RCO, Qwen4)

- Zero-dependency multi-shard GGUF v3 mmap reader (`src/format/gguf_loader.*`).
- Supports the tensor types used by Qwen4 GSQ-RCO checkpoints: `F32`, `F16`,
  `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `BF16` and `Q2_0`.
- Validates split shard counts and required model metadata; maps tensors
  zero-copy where possible.
- Hot experts are repacked at load time into a cache-friendly SoA layout
  (`src/kernels/cuda/moe_gguf_layout.h`) while preserving exact dequantization
  arithmetic.
- The shared Q8_0 n-gram/PLE table is accepted as shard 2
  (`per_layer_token_embd.weight`) so the same loading path covers all model
  tensors.

### EXL3 (Qwen4)

- Native trellis loader for `4.17bpw_h5_ng8` safetensors (`K=8` trellis decode,
  6-bit `model.visual.*`, MTP block, `ngram_embedding.safetensors`).
- On-the-fly trellis dequantization and matrix-vector kernels written
  specifically for Ampere (`sm_86`) and the wider multi-arch fatbin target set.
- Host dequantizers for embedding rows and PLE n-gram rows keep large tables out
  of VRAM until needed; the PLE span is mlocked/prefetched in the loader
  background thread (Wave 7B).

### Mistral 5 GGUF

- `M5Model` reads `nemochonk.*` GGUF metadata and tensor layout directly
  (`src/m5/m5_model.*` + `src/format/gguf_loader.*`) for IQ3_S/IQ3_XXS weights,
  the MXFP4 MTP drafter and the Tekken tokenizer.
- Host-down sidecar (`*.down_sidecar.bin`) is produced locally by the portable
  host-only generator `m5_host_down_sidecar` (baseline x86-64 build, no AVX-512
  required) and is consumed by both the CLI and server.

## Memory management

### Qwen4 VRAM planner and Elastic KV

The Qwen4 planner reserves fixed VRAM for:

1. Hot-expert arena (placement driven by `configs/expert_freq_balanced.bin` or
   automatic planning)
2. Dense weights (GDN/QSA/shared/router, quantized to the locked dense layout)
3. Paged KV cache / GDN state / PLE state / LM head / workspace / rollback buffers
4. CUDA graph and runtime headroom

The locked planning rules keep `free_after_init >= 64 MiB` and choose the
maximum hot-expert count that fits. For Q3_K on 16 GB this is **256/256 hot
experts** with the 256K configuration. For EXL3 4.17bpw, the final locked CLI
gates loaded **223/256** hot experts at `max_seq_len=8192` and **220/256** at
the 131K-context configuration, with Elastic KV covering the remaining context.

`src/memory/elastic_kv.{h,cpp}` implements a virtual-memory-backed KV arena:

- KV pages are mapped on demand through `cuMemAddressReserve` / `cuMemCreate`
  / `cuMemMap`.
- When VRAM is tight, unused tail hot-expert arena chunks can be lent to KV;
  cold experts fall back to a lazy engine and are restored deterministically
  when KV is reclaimed.
- `Q4_ELASTIC_KV=1` enables it (default). The allocator grows to the requested
  context and reclaims back to the initial mapped token count between requests
  without leaking VRAM.
- In the final locked benchmark, Q3_K completed 261,760 prompt + 128 generated
  tokens at 256K context (`max_seq_len=262144`, 256/256 hot experts) and
  reclaims cleanly between requests without leaking VRAM.
- Vision requests can temporarily borrow VRAM (`vision-yield` /
  `vision-restore`) so high-resolution screenshots fit on tight-VRAM EXL3 while
  restoring the hot-expert set before LLM prefill.

### KV formats

Qwen4 `--kv-mode` supports zero-loss rotated formats and compatibility modes:

| Mode | Notes |
|---|---|
| `k6v4rot` | Qwen4 default; zero-loss rotated 6/4-bit KV (848 B/token/layer accounting) |
| `k8v4rot`, `k8v2rot`, `k6v2rot`, `k6v3rot`, `k5v3rot`, `q4rot`, `int8` | Additional quantized paged KV layouts for memory/speed trade-offs |

The Qwen4 reference benchmark used `k6v4rot` for both quality and speed
measurements.

Mistral 5 `--kv-mode` supports:

| Mode | Notes |
|---|---|
| `k8v4rot` | Mistral 5 default (Wave 6B); 416 B KV rows + 136 B Q8 indexer rows |
| `fp16` | 1024 B/row |
| `fp32` | 2048 B/row |

`k8v4rot` frees ~1.5 GiB, allowing 3,470 hot slots at 64K–128K and
3,328/3,392 at 200K; it is a compressed KV mode, so greedy tokens can differ
from an fp16-KV run (top-1 matches; bit-exactness vs fp16 is not claimed).

Mistral 5 also maintains a bounded host session-snapshot ring (default
`M5_SESSION_SLOTS=8`, `M5_SESSION_MAX_GB=10`) and prompt-end anchors with
exact-prefix fingerprint validation.

## CUDA kernel stack

Custom kernels live under `src/kernels/cuda/` (Qwen4/shared) and `src/m5/*.cu`
(Mistral 5):

- **`moe_gguf.cu` / `moe_exl3.cu` / `hybrid_moe.cu`**: routed and shared
  expert GEMMs, router, bucketize/combine, EXL3 trellis decode, INT8
  hot-expert path and CPU cold-expert fallback (with Wave 7B FP16 `x_host` /
  partial-output paths).
- **`dense_ops.cu`**: quantized dense projections (`Q4`, `Q5`, `Q6`, `Q8`
  layouts), LM head top-k shortlist/argmax, QA/projection helpers and exact
  sampling support.
- **`qsa.cu`**: QSA indexed full attention, paged KV/indexer access, prefill
  split-attention, pool-score/select, M-RoPE for vision.
- **`gdn.cu`**: gated DeltaNet conv/L2-norm, recurrence, chunked prefill
  prep/recurrence, rollback snapshots.
- **`hc_norm.cu`** (also mirrored at `src/runtime/hc_norm.cu`): hyper-connection
  norm/mix/inject kernels for decode and prefill.
- **`ple_gpu.cu`**: PLE n-gram table lookups and projection on GPU/host.
- **`dflash2.cu` / `src/runtime/dflash2.cpp`**: draft model forward, K/V ring
  buffer, tap projection, host selector.
- **Mistral 5 (`src/m5/`)**: `m5_gpu.cu`, `m5_prefill.cu`, `m5_fast_*.cuh`
  (heads, attention, GDP, packed GEMM, KV, quant), `m5_mtp.cu`,
  `m5_vision.cu`, `m5_host_avx512.cpp` and `m5_kv_vmm.cpp`.
- `src/kernels/cuda/` also includes tree metadata, sub-profiling hooks and
  tree-verification helpers.

All kernels are compiled with `-O3`, `--expt-relaxed-constexpr` and
`ptxas -O3 -v`; spill diagnostics are part of the build discipline. The final
v1.0 builds (Wave 6B/7A/7B) have **0 bytes of spill stores/loads** across all
compiled functions.

## Speculative decoding

- **Tree-DFlash2 + suffix** (`--drafter dflash2+suffix`):
  - Draft model produces a tree of candidate continuations conditioned on
    hidden taps captured from target layers.
  - Suffix matcher proposes exact copies from the current context when a long
    enough suffix match exists; an online gate avoids spending draft budget on
    low-value rounds.
  - The target verifies the tree in a batched CUDA graph; a deterministic
    selector chooses the winning path; GDN/PLE state rollback restores the
    exact state of the rejected branches.
  - Exact stochastic sampling uses GPU radix top-K plus Leviathan/Chen
    rejection sampling, so speculative outputs match non-speculative outputs
    bit-for-bit.
- **Qwen4 native MTP** (`--drafter mtp`, `--mtp-steps 1..3`): EXL3 only;
  layer-40 MoE cold engine + dense draft block.
- **Mistral 5 MTP-3 + suffix**: MXFP4 draft head + suffix/N-gram proposals;
  exact rejection sampling; `--draft-tokens`, `--draft-p-min`,
  `--gpu-suffix-max` and `M5_MTP_SUFFIX` control the budget.
- **Greedy path:** `temperature: 0` forces exact bit-identical greedy decoding
  and bypasses stochastic rejection sampling.

## Multimodal vision

- **Qwen4 (`src/vision/`):** loads either GGUF BF16 `mmproj` (with M-RoPE) or
  EXL3 native 6-bit `model.visual.*`; Qwen2-VL-style smart resize (factor 32),
  patchify, learned position grid and 2×2 merger; CUDA ViT encoder with
  online-softmax attention and no cuBLAS; weights streamed through a small
  reusable buffer so permanent VRAM cost is zero. Image placeholders expand
  into M-RoPE 3D position triples and are injected at QSA layers.
- **Mistral 5 (`src/m5/m5_vision.*`):** Pixtral vision encoder loading the
  Q8_0 (or BF16) mmproj with lazy load and temporary working-memory release;
  vision spans use content-hash synthetic token ids in the prefix cache so
  different images never collide.
- Shared: 16-entry / 256 MiB RAM-only content-hash vision embedding cache;
  remote `http(s)` image URLs rejected; `vision-yield`/`vision-restore` VRAM
  borrowing for high-resolution inputs on tight-VRAM EXL3.

## Server and API layer

`src/server/` contains a POSIX-socket, dependency-free HTTP server for Qwen4;
`src/m5/m5_server.cpp` implements the matching Mistral 5 server:

- `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
  `POST /v1/completions`, `GET /stats` + `GET /v1/stats`; Qwen4 also serves
  Prometheus `GET /metrics`.
- SSE streaming with usage, `reasoning_content`, `tool_calls`, stop strings and
  strict `tool_choice` handling; CORS preflight (`OPTIONS` → 204).
- Qwen4 chat template encoder matching the reference tokenizer/template
  semantics (reasoning effort, tools, system prompts, multimodal placeholders,
  tool-result ordering); Mistral 5 Tekken tokenizer/chat template and Pixtral
  multimodal preparation.
- Prefix anchor cache (`O8`): Qwen4 snapshots GDN/PLE state at periodic
  positions (default 2,048-token stride, default 8 anchors) and restores the
  longest matching prefix; Mistral 5 adds prompt-end anchors and a bounded host
  session-snapshot ring (8 slots / 10 GiB).
- Optional Bearer authentication for Mistral 5 (`M5_API_KEY` / `--api-key`);
  non-loopback launcher binds require a key. Qwen4 has no built-in auth and
  defaults to loopback.
- **Pomelo Terminal Cockpit Dashboard v2** (`tools/citrus_monitor.py`): a
  zero-dependency Python 3 stdlib TUI polling `/stats`, rendering a 24-bit
  Truecolor double-buffered cockpit with the pixel-art Pomelo emblem and warm
  espresso/gold palette; auto-attaches on interactive TTYs from both launchers
  (`q` detaches, `--no-dashboard` / `CITRUS_NO_DASHBOARD=1` disables).

See [SERVER.md](SERVER.md) for endpoint/flag details and [API.md](API.md) for
the full HTTP contract.

## Repository map

| Path | Responsibility |
|---|---|
| `src/format/` | GGUF, safetensors, EXL3 and Qwen4/Mistral model schema/loaders |
| `src/memory/` | VRAM planner and elastic KV VMM allocator |
| `src/kernels/cuda/` | CUDA kernels for dense, MoE, GDN, QSA, HC, PLE, vision support |
| `src/kernels/cpu/` | AVX-512/AVX2/scalar CPU kernels and cold-expert backends |
| `src/runtime/` | Qwen4 engine lifecycle, forward pass orchestration, sampling, speculative decoding |
| `src/m5/` | Mistral 5 Nano engine: model/quant, prefill, GPU decode, MTP, Pixtral vision, Tekken tokenizer, sampler, server, sidecar generator |
| `src/cli/` | Qwen4 CLI (`citrus_cli`) |
| `src/vision/` | Image decode, resize, Qwen4 vision model and CUDA encoder |
| `src/server/` | Qwen4 HTTP server, tokenizer/chat encoder, prefix cache |
| `src/spec/` | Suffix matcher and tree builder |
| `src/common/` | CPU dispatch, half helpers, doorbell, shared primitives |
| `src/reference/` | CPU reference paths used by tests |
| `tools/` | Pomelo Terminal Cockpit Dashboard v2 and brand-asset generators |
| `scripts/` | Build, download, launch/stop scripts and public hygiene checks |
| `configs/` | Calibrated expert placement profile (read-only asset) |
| `docs/` | Setup, architecture, benchmarks, quality, models, server and API guides |

## Known limits

- Single-sequence serving (`queue.max_queue: 1`); concurrent requests serialize
  (Mistral 5 fair FIFO admission queue).
- Qwen4 EXL3 caps at 131,072 context on 16 GB; Q3_K reaches 262,144 and
  Mistral 5 reaches 204,800.
- Mistral 5 `k8v4rot` is compressed KV (greedy parity guaranteed per config,
  not bit-exact vs fp16); IQ3_S PPL margin to the 6.050 gate is 0.0036.
- Vision cache is RAM-only (16 entries / 256 MiB) and resets on restart.
- Blackwell (`sm_120`) and Hopper (`sm_90`) are untested; 8–12 GB GPUs are not
  primary targets and 24 GB+ scaling is not separately benchmarked.
