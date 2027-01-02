# Architecture

CitrusMaxima is a self-contained C++20/CUDA inference engine for two hybrid
Mixture-of-Experts model families — **Qwen4-35B-A3B** and **Mistral 5 Nano /
NemoChonk-95B-A7B** — plus a third dense engine, **Muse Glimmer 1.5 30B**
(`src/mg/`, graduated in M7 / v1.1). It does not use PyTorch, cuBLAS or an
external inference runtime; CUDA runtime/driver libraries, the C++ standard
library and a small vendored image decoder (`stb_image`) are the only
dependencies.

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

```mermaid
flowchart LR
    A[Prompt / image] --> B[Muse Glimmer GGUF chat template & BPE]
    B --> C[mg prefill: blocked 128x256x32 FP16-TC]
    C --> D[Muse Glimmer 52 dense layers: 39 SWA-2048 + 13 Global-NoPE]
    D --> E[M=1 lane-16 dp4a decode / s8-TC verify]
    E --> F[DFlash-2 + suffix speculative decode]
    F --> G[OpenAI streaming response]
    C --> H[Hybrid KV: fp16 SWA ring + k8v4rot global]
    E --> I[CUDA graphs + IQ4_XS SoA head]
    F --> J[5-layer bidirectional DFlash-2 drafter]
    A --> K[Dynamic 0 MiB-idle Q8_0 mmproj vision]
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

## Muse Glimmer 1.5 30B model shape

| Property | Value |
|---|---:|
| Layers | 52 dense (no MoE) |
| Attention pattern | 39 SWA-2048 (local sliding window) + 13 Global-NoPE (0-indexed layers 3, 7, …, 51 = 1-indexed 4, 8, …, 52) |
| GQA | 32 query heads / 2 KV heads, head dim 128 |
| Hidden size / FFN | 6,656 / 19,968 |
| Vocabulary | 202,048 (GPT-2/Llama4 byte-level BPE read from GGUF) |
| Quantization | 13 mixed GGUF quant types (GSQ-RCO `IQ3_XXS` main GGUF) |
| Norms | Centered RMSNorm (`eps_pre=1e-5`, `eps_post=1e-8`); GGUF stored `w` used directly |
| RoPE | `theta=500000`, adjacent-pair ggml NORM layout, SWA layers only |
| Epilogues | Sigmoid attention gate, SwiGLU, `20*tanh(z*0.19611613513818404/20)` softcap |
| Vision | 50-layer ViT (`H=1536`, `F=8960`, 16 heads, head dim 96, patch 14, merge 2) + `6144→4096→4096→6656` projector; Q8_0 mmproj |
| Drafter | 5-layer bidirectional DFlash-2 (Q4_K/BF16/F32; taps at layers `[2,14,26,38,50]` 1-indexed) |

## Execution engines

### Muse Glimmer 1.5 30B (`src/mg/`) — Graduated (M7 / v1.1; M8 Live-Session Pack, server `0.1.0-m8`)

- **Hybrid KV:** 39 SWA layers use a fixed **fp16 2048-token ring** (78 MiB);
  the 13 global NoPE layers use **`k8v4rot`** (416 B/row/layer = **5,408
  B/token**; K int8 + V 4-bit + fp16 scales with FWHT-256 rotation; `fp16` mode
  is 1,024 B/row/layer for parity runs). NoPE is applied on global layers, RoPE
  on SWA layers.
- **Prefill (M5 default):** **W8A8 coarse-group INT8-TC GEMM**
  (`mg_tc_s8_coarse_gemm.cuh` + `mg_s8_coarse_kernels.cuh`), tile
  128(O)×256(tokens)×64(K), 8 warps, 3-stage `cp.async`, 78,336 B dynamic
  SMEM, 1 CTA/SM, 255 regs, 0 spills; blocked s8 weight/activation layouts
  with per-group symmetric scales (default **G=64 exact**, `int2float`
  conversion; `--s8-group 256|512` and `--s8-magic` are selectable but failed
  the teacher-forced 63/63 gate in M5). Each projection re-quantizes the GGUF
  weights into a 127 MB s8 scratch (one per projection, reused) and the
  preceding centered-RMSNorm / attention-gate-SwiGLU stage writes the blocked
  INT8 activation directly. `max_chunk` is auto-capped at **2048** when W8A8
  prefill is active (176 MiB scratch; keeps 128K/256K + DFlash-2 inside 16 GB).
  GQA 16:1 tensor-core FlashAttention (`mg_tc_attn.cuh`): 8 tokens × 16 query
  heads per CTA, `Bk=32`, exact FP32 online softmax, exact causal/SWA masks,
  `ldmatrix.x4.trans` for V^T. `--prefill-fp16` keeps the exact M2A blocked
  **128×256×32 FP16-TC GEMM** (`mg_tc_blocked_gemm.cuh`, 72 KiB SMEM, FP32
  accumulate) as the fallback and `--prefill-exact`/`--prefill-f16acc` remain
  diagnostic paths.
- **Decode:** `M=1` lane-16 `dp4a` quantized GEMV (`gemv16` for Q3_K,
  `gemv16c` for the other 12 quant types, 2 rows/warp, SMEM codebooks; small-N
  Q8_0 k/v projections keep the lane-8 split-K path) plus an IQ4_XS SoA
  `lm_head` GEMV; CUDA graphs cover the 52-layer body, head, softcap and
  argmax. Verify (`M=2..16`) uses an `mma.s8` (`m16n8k32` INT8 tensor-core)
  register-fed body GEMM with warp-private SMEM tiles and exact per-k32
  rescale (`mg_fast_verify_s8rf.cuh`, fsr; `head_s8tc_kernel`), with
  graph-on vs graph-off greedy tokens bit-identical.
- **Verify `k8v4rot` global attention (M6 Rank 1, default):**
  `mg_fast_kv_decode_v2.cuh` (`mg::kvv2`) replaces the 2-token/CTA verify
  attention with a 4-token/CTA token-shared kernel: 256 threads (8 warps =
  4 tokens × 2 head-halves), 2-stage double-buffered 32 KiB KV tiles, Q held
  in registers (`QREG=true`, 255 regs, 0 spills), KV amplification
  `ceil(T/4)` (1× T≤4, 2× T≤8, 4× T≤16; old kernel was `ceil(T/2)`) and 48
  CTAs (one full wave on 48 SM) for every T. It is numerically identical to
  the legacy kernel (same split count S per T, same per-tile arithmetic and
  combine; verify parity 16/16 unchanged) and measured faster at 32K–256K;
  `MG_ATTN_V2=0` selects the legacy kernel for A/B.
- **Verify GEMM (fsr only, M7 cleanup):** the M6 locked-profile A/B measured
  the alternate zero-SMEM 16-lane/row shuffle-fed fv16 verify GEMM **slower
  than fsr on all 13 quant types** (1.03–1.63×) and on whole-body M=16 verify
  (+8–15%), and an all-fv16 dispatch flipped near-tie verify parity (15/16 on
  two probes). fsr (`mg_fast_verify_s8rf.cuh`) is therefore the only shipped
  verify GEMM for all 13 types; in M7 the dead M5 Way-2 and M6 fv16 headers
  (`mg_fast_verify_w2.cuh`, `mg_fast_verify_v16shfl.cuh`), the
  `MG_VERIFY_IMPL` dispatch switch and the per-type winner table were removed
  entirely, cutting ptxas work and keeping 0 spills. The `K % 256 != 0` MMA
  ver2 fallback (`mg_fast_verify.cuh`) remains for non-multiple shapes.
- **DFlash-2 + suffix speculative decoding (live in CLI and server):**
  5-layer bidirectional DFlash-2 GGUF drafter (Q4_K/BF16/F32; 16-column
  block; 2048-token sliding window ring; target hidden taps from 1-indexed
  layers `[2,14,26,38,50]` captured into a `[2048][5][6656]` GPU ring;
  IQ4_XS 1-bit sign screen + top-16 shortlist with predecessor/successor
  codebooks in pinned host RAM) and an 8/4/2-gram suffix drafter over a 256K
  ring with an EMA DFlash/suffix/hybrid selector (`mg_suffix.h`,
  `override_min_match_len=12` + healthy-DFlash gating). Acceptance is exact
  greedy argmax (`temperature=0`) or exact lossless rejection sampling (`T>0`);
  rejected verify suffixes roll back the SWA ring from a per-batch snapshot.
  Live telemetry (`spec` blocks, `/metrics`, `last_request`) is exposed on
  `/stats` and `/v1/stats`. **M6 fast path (`mg_dflash_fast.cuh`):**
  register-prefetched UP=2 Q4_K 16-column GEMM (`q4k_gemm16_fast_kernel`,
  `.cs` streaming weight loads, identical MMA accumulation order), fused
  two-pass top-k over the 1-bit screen scores (`topk_fused_2pass_kernel`,
  replacing the partial+merge pair; exact tie-equivalent top-512), and
  FP64-precomputed RoPE cos/sin tables. The target engine sizes its table to
  `max_ctx + 16` rows and the drafter **shares it by pointer** (0 extra
  VRAM; the drafter's standalone default is a 4096-row internal table), used
  by both the draft RoPE and the context K/V commit kernels
  (`rope_neox_f64tab_kernel`, `ctx_kv_store_f64tab_kernel`) — eliminating the
  FP32 `sincosf` phase drift (~2.4e-3 rad at 128K, ~4.7e-3 rad at 256K).
- **Adaptive verify length (M6 Rank 4, default on):** `mg_adaptive_spec.h`
  (`mg::spec::MgAdaptiveVerifyController`) tracks per-position conditional
  acceptance with a de-biased asymmetric EWMA and picks `n_draft =
  min{n : prod q[i] < eps}` clamped to `[3, 15]` (`eps=0.01`, periodic
  full-length probe every 12 rounds, all-accepted optimism step). The spec
  loop rounds the chosen verify length up to the bucket set
  **T ∈ {4, 6, 8, 10, 12, 16}**, so at most 6 verify CUDA graphs are ever
  captured (all pre-captured in warmup; tail rounds with fewer than 4 tokens
  of room use the exact M=1 path). The controller only chooses how many drafts
  to propose — every emitted token is still target-verified — and its
  decisions/telemetry (`verify_tokens`, `verify_rounds`) are exposed in the
  `spec` JSON. `--no-adaptive-t` (CLI/server; `MG_ADAPTIVE_T=0` in the
  launcher) restores the fixed T=16 M5 loop for A/B.
- **Dynamic vision:** 50-layer ViT + `muse-glimmer-1.5` projector
  (`mg_vision.cu`), host-only `mmap` validation (zero CUDA calls) and
  layer-streamed Q8_0 slabs through one bounded transient workspace:
  **0.000 MiB idle / load delta**, **82.23 MiB transient peak** at 896×896
  (1,024 merged tokens; 27.92 MiB at 448×336); `--no-vision` never constructs
  the encoder. Image parts are SHA-256 cached in a 16-entry / 256 MiB RAM LRU,
  `<|patch|>` placeholders expand into `n_merged` consecutive `200092` tokens,
  and spans (`MgVisionSpan`) replace the normalized text embeddings in both the
  plain and speculative prefill paths. The server exposes live vision/cache
  counters in `/health`, `/stats` and `/v1/stats`, and `last_request.vision_*`.
- **Server:** `src/mg/mg_server.cpp` — loopback `127.0.0.1:8090` default,
  optional Bearer `--api-key`, GGUF chat template renderer (`assistant to=self`
  reasoning, tool XML), `GET /health`, `/v1/models`, `/stats`, `/v1/stats`,
  `/metrics`, `POST /v1/chat/completions`, `/v1/completions`; `/health` reports
  `prefill` (default `w8a8-g64-exact`), `adaptive_t`, drafter, vision/cache
  and version `0.1.0-m8`; M8 `/stats last_request` adds sampling parameters and
  truthful `prefill_mode`/`cached_tokens`/`prefix_hit_pct`/`effective_prefill_tok_s`.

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

### Muse Glimmer 1.5 GGUF (`src/mg/`)

- `mg_loader` is a clean GGUF v3 `mmap` parser with align-16 data base and
  bounds validation; `mg_model` validates 731 main tensors / 42 KV keys and
  `mg_dflash` 81 tensors / 44 KV keys. `mg_quant`/`mg_quant.cuh` cover all 15
  GGUF tensor types (13 quantized types + F32/BF16) with exact CPU==GPU dequant
  (max_abs 0.0, 0 NaN/Inf); `token_embd` (BF16, 2.690 GB) stays host `mmap`.
- `mg_tokenizer` implements the GPT-2/Llama4 byte-level BPE directly from GGUF
  metadata (202,048 vocab, 439,802 merges) with the embedded chat template.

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

Muse Glimmer 1.5 `--kv-mode` supports `k8v4rot` (default: 416 B/row on the 13
global layers, 5,408 B/token; fixed 78 MiB fp16 SWA ring) and `fp16` (1,024
B/row on global layers). `k8v4rot` is lossy vs fp16 (measured PPL 6.9929 vs
6.9860 with the W8A8 G=64 default prefill; FP16 fallback 6.9932 vs 6.9880);
greedy determinism is guaranteed within a fixed KV/config.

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
- **`hc_norm.cu`**: hyper-connection norm/mix/inject kernels for decode and prefill.
- **`ple_gpu.cu`**: PLE n-gram table lookups and projection on GPU/host.
- **`dflash2.cu` / `src/runtime/dflash2.cpp`**: draft model forward, K/V ring
  buffer, tap projection, host selector.
- **Mistral 5 (`src/m5/`)**: `m5_gpu.cu`, `m5_prefill.cu`, `m5_fast_*.cuh`
  (heads, attention, GDP, packed GEMM, KV, quant), `m5_mtp.cu`,
  `m5_vision.cu`, `m5_host_avx512.cpp` and `m5_kv_vmm.cpp`.
- **Muse Glimmer 1.5 (`src/mg/`)**: `mg_tc_s8_coarse_gemm.cuh` +
  `mg_s8_coarse_kernels.cuh` (W8A8 coarse-group INT8-TC prefill default),
  `mg_tc_blocked_gemm.cuh` (blocked 128×256×32 FP16-TC GEMM fallback),
  `mg_tc_attn.cuh` (GQA 16:1 TC FlashAttention), `mg_fast_decode*.cuh`
  (lane-16 `dp4a` M=1 GEMV), `mg_fast_verify_s8rf.cuh` (fsr s8 MMA verify,
  the only shipped M=2..16 verify GEMM; Way-2/fv16 headers removed in M7),
  `mg_fast_kv_decode_v2.cuh` (kvv2 4-token/CTA token-shared `k8v4rot`
  attention, default; `MG_ATTN_V2=0` = legacy `mg_fast_kv_decode.cuh`),
  `mg_dflash_fast.cuh` (DFlash-2 fast Q4_K GEMM, fused 2-pass topk, FP64
  RoPE kernels), `mg_adaptive_spec.h` (adaptive verify-T controller),
  `mg_head.cuh` (IQ4_XS SoA head), `mg_dflash.cu` (DFlash-2 drafter),
  `mg_vision.cu` (dynamic Q8_0 ViT), `mg_kernels.cuh` and `mg_gpu.cu`.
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
- **Muse Glimmer 1.5 DFlash-2 + suffix (live in CLI and server):** 5-layer
  bidirectional DFlash-2 GGUF drafter drafts a 16-column block from target
  hidden taps (`[2,14,26,38,50]` 1-indexed, captured into a `[2048][5][6656]`
  F32 GPU ring); suffix proposals (M8: 16/8/4/2-gram, 256K ring) and the EMA
  hybrid selector live in `mg_suffix.h` (`override_min_match_len=12`,
  healthy-DFlash gating); exact greedy argmax / exact sparse-`q` rejection
  sampling with SWA-ring snapshot rollback (`MgGpu::rollback_to`) is wired
  through `mg_spec.h` and the server (M3/M4/M8). Measured speeds and the documented
  M=16-verify vs M=1-decode near-tie note are in BENCHMARKS.md/QUALITY.md.
- **Greedy path:** `temperature: 0` forces exact bit-identical greedy decoding
  and bypasses stochastic rejection sampling.
- **M8 stochastic DFlash-2 + exact sparse `p/q` rejection:** for
  `temperature > 0`, `selector_chain_host` turns each column's top-16 selector
  candidates into a proposal distribution `q` (temperature / top_k; full
  top-16 support retained; deterministic request-seeded splitmix64 sampling),
  samples the draft token from `q`, and returns the exact sparse `(ids, q)`
  table. `MgSpecRunner::run` verifies each draft against the target top-k /
  top-p distribution `p` with exact lossless speculative rejection: accept
  with probability `min(1, p(d)/q(d))`; on rejection sample the exact
  normalized residual `max(0, p - q)` (`mg_reject_sample_sparse` in
  `mg_suffix.h`). Hybrid suffix slots are represented as one-hot `q` so
  exactness holds for suffix/hybrid rounds too. The `temperature <= 0` path
  keeps the original greedy argmax chain bit-identical.
- **M8 incremental prefix reuse (0 MiB extra VRAM):** `MgSpecPrefixCache`
  keeps the exact token sequence in GPU KV plus a single prompt-end anchor
  snapshot in **pinned host RAM** (SWA fp16 ring 78 MiB + DFlash context
  rings 40 MiB = 118 MiB host; no device allocation). A new request computes
  the longest common prefix `L` and selects `warm` (exact continuation,
  prefill only the delta), `partial_swa` (restore the prompt-end SWA+DFlash
  anchor snapshot, e.g. after `pi` strips assistant reasoning, then prefill
  from the anchor) or `cold` (reset + full prefill). TC prefill attention
  aligns CTA grouping to the absolute 8-token grid (`q_skip = p0 & 7`), making
  `partial_swa` final logits bit-identical to a cold prefill (max_abs 0) and
  `warm` greedy output tokens bit-identical (the cached generated-token span
  was written by the verify path, so warm final logits can differ in the low
  bits from a cold W8A8 prefill; set `MG_PREFIX_FORCE_ANCHOR=1` to force the
  exact-logit anchor restore). Multimodal requests invalidate the text KV
  anchor and always run cold.
- **M8 persistent order-16 suffix ring:** `MgSuffixDrafter` hashes orders
  `{16, 8, 4, 2}`; the server persists the ring + token history across warm
  turns when the stored history is an exact prefix of the new prompt.
- **`/stats` telemetry:** `last_request` now records request
  `temperature/top_p/top_k` and truthful `prefill_mode`
  (`warm|partial_swa|cold`), `cached_tokens`, `prefix_hit_pct`,
  `prefill_tok_s` (fresh delta tokens/time) and `effective_prefill_tok_s`
  (full prompt tokens/time).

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
- **Muse Glimmer 1.5 (`src/mg/mg_vision.*`):** host-only `mmap`
  Q8_0 mmproj (24 KV keys / 810 tensors, 0 CUDA calls at load), layer-streamed
  Q8_0 slabs through one bounded transient workspace (**0.000 MiB idle/load
  delta**, **82.23 MiB transient peak** at 896×896), 32×32-patch window tiling,
  2D ij RoPE, 2×2 merge and 3-layer adapter; `--no-vision` loads nothing and
  image requests return HTTP 400 `unsupported_content`. Integrated end-to-end
  in `citrus_mg_server` (M4): data URI / raw-base64 image refs, opt-in
  `--image-root` canonical path containment (fail-closed default),
  16-entry / 256 MiB RAM SHA-256 cache, `<|patch|>`→`200092` span
  expansion, live vision/cache telemetry. Visual-answer oracle parity against
  `llama.cpp b13735 llama-mtmd-cli` matched on title text, object class,
  colors and shape (ambiguous pixel-art lime/lemon wording differs); vision
  embedding numeric parity vs the libmtmd CPU graph is relL2 ≈ 0.064
  (pre-existing from M4 Step 2).
- Shared: 16-entry / 256 MiB RAM-only content-hash vision embedding cache;
  remote `http(s)` image URLs rejected; `vision-yield`/`vision-restore` VRAM
  borrowing for high-resolution inputs on tight-VRAM EXL3.

## Server and API layer

All three model families share one dependency-free POSIX-socket serving stack
under `src/server/`:

- `q4::HttpServer` (`http_server.{h,cpp}`) — HTTP/1.1 transport, chunked SSE,
  `OPTIONS`/CORS, `Host` header DNS-rebinding guard, constant-time Bearer auth
  hooks and route dispatch.
- `q4::CitrusServer` — endpoint routing, single-sequence request loop, tokenizer
  integration, prefix-anchor cache/restore, stop/tool/reasoning parsing, usage
  and timing assembly, `/stats` + Prometheus `/metrics` generation.
- `IGenerationBackend` (`http_server.h`) — family engine adapter interface
  (`generate`, multimodal preparation, capabilities, stats snapshot,
  `requires_auth`, prefix-state bridge). `ChatDialect` (`chat_dialect.{h,cpp}`)
  declares each family's reasoning efforts, EOS/control markers, reasoning/tool
  markers, prefix-anchor support and vision flag; request-boundary
  `ITokenizer` / `IChatProtocol` contracts unify BPE (Qwen4) and Tekken
  (Mistral 5) encoding, chat rendering and tool parsing.
- `RuntimeOptions` (`src/common/runtime_options.{h,cpp}`) — typed option
  registry (name, type, default, env var + legacy aliases, CLI flag, validation,
  stability tier, secret redaction, config hash) shared by all three servers;
  no direct `getenv` calls outside the options module.
- `citrus serve <model>` (`citrus_serve.{h,cpp}`, `citrus_serve_main.cpp`) —
  host-only unified front door. It auto-detects `qwen4` / `mistral5` /
  `muse_glimmer` from GGUF `general.architecture` (`qwen4*`, `nemochonk` /
  `mistral*`, `muse*` / `gemma*`), safetensors `config.json`, or directory scan,
  then `execv`s the family binary with translated argv/env (including
  `--vram-cap-mib` / `--vram-budget-mib` → `CITRUS_VRAM_CAP_MIB` /
  `CITRUS_VRAM_BUDGET_MIB`; `--dry-run-dispatch` prints the JSON plan).
- The three family binaries remain as thin CLI entry points
  (`citrus_server`, `citrus_m5_server` 324 lines, `citrus_mg_server` 311 lines)
  that resolve options via `RuntimeOptions`, initialize their `IGenerationBackend`
  and run the shared `q4::HttpServer` + `q4::CitrusServer`.

HTTP surface shared by all three families:

- `GET /health`, `GET /v1/models`, `POST /v1/chat/completions`,
  `POST /v1/completions`, `GET /stats` + `GET /v1/stats`, and Prometheus
  `GET /metrics` (`text/plain; version=0.0.4`, unified `citrusmaxima_*`
  gauges/counters across Qwen4, Mistral 5 and Muse Glimmer 1.5).
- SSE streaming with usage, `reasoning_content`, `tool_calls`, stop strings and
  strict `tool_choice` handling; opt-in CORS headers (`--cors-origin`,
  default off) and `OPTIONS` preflight (`204`); shared `Host` header
  DNS-rebinding validation (foreign/missing `Host` → `403`, `--allow-host`)
  from `src/common/http_security.h`.
- Qwen4 chat template encoder matching the reference tokenizer/template
  semantics (reasoning effort, tools, system prompts, multimodal placeholders,
  tool-result ordering); `preserve_thinking` defaults to `true` matching the
  GGUF `chat_template` so historical assistant reasoning is retained across
  user turns (explicit `preserve_thinking: false` strips it before the last
  user turn). Mistral 5 Tekken tokenizer/chat template and Pixtral
  multimodal preparation.
- Prefix anchor cache (`O8`): Qwen4 snapshots GDN/PLE state at periodic
  positions (default 2,048-token stride, default 8 anchors) and restores the
  longest matching prefix; Mistral 5 adds prompt-end anchors and a bounded host
  session-snapshot ring (8 slots / 10 GiB); Muse Glimmer 1.5 (M8) adds a
  single prompt-end pinned-host anchor snapshot (SWA + DFlash rings, 118 MiB
  host / 0 MiB VRAM) with `warm` / `partial_swa` / `cold` modes and truthful
  cache fields in `/stats`.
- Optional constant-time Bearer authentication on all three servers:
  Qwen4 (`Q4_API_KEY` / `--api-key`, protecting `/v1/*` and `/stats`),
  Mistral 5 (`M5_API_KEY` / `--api-key`, protecting `/v1/*` and `/metrics`;
  `/health`, `/stats`, `/v1/stats` stay public) and Muse Glimmer 1.5
  (`MG_API_KEY` / `--api-key`, protecting generation routes; `/health`,
  `/stats`, `/v1/stats`, `/metrics`, `/v1/models` stay public); `/health`
  stays public on all, and non-loopback M5/MG launcher binds require a key.
  Qwen4 defaults to loopback. `--vram-cap-mib` (committed `cudaMalloc` +
  `cudaMemset` pad) and `--vram-budget-mib` (planner budget) are accepted by
  every family server and forwarded by `citrus serve`.
- Local image file paths and `file://` URLs are refused by default in
  `q4::vision::resolve_image_ref_bytes`; `--image-root <dir>` enables a
  canonicalized, symlink-resolved containment check and errors never echo
  filesystem paths.
- **Pomelo Terminal Cockpit Dashboard v2** (`tools/citrus_monitor.py`): a
  zero-dependency Python 3 stdlib TUI polling `/stats`, rendering a 24-bit
  Truecolor double-buffered cockpit with the pixel-art Pomelo emblem and warm
  espresso/gold palette; auto-attaches on interactive TTYs from all three
  launchers — Qwen4, Mistral 5 and Muse Glimmer 1.5 (`q` detaches,
  `--no-dashboard` / `CITRUS_NO_DASHBOARD=1` disables). With no explicit
  target the monitor auto-probes localhost `8080 → 8088 → 8090`.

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
| `src/mg/` | Muse Glimmer 1.5 30B engine (isolated, graduated M7/v1.1, M8 live-session pack): GGUF loader/quant, W8A8 coarse-group INT8-TC prefill (+ blocked FP16 fallback, q_skip CTA alignment), GQA TC attention, lane-16 decode, fsr verify, live DFlash-2 stochastic/greedy + persistent order-16 suffix speculation, host-RAM incremental prefix cache, dynamic zero-idle vision, `mg_server` (`:8090`, `0.1.0-m8`) |
| `src/cli/` | Qwen4 CLI (`citrus_cli`) |
| `src/vision/` | Image decode, resize, Qwen4 vision model and CUDA encoder |
| `src/server/` | Unified `q4::HttpServer` + `q4::CitrusServer`, `IGenerationBackend`/`ChatDialect`, tokenizer/chat contracts, `citrus serve` front door, prefix anchor cache |
| `src/spec/` | Suffix matcher and tree builder |
| `src/common/` | Typed `RuntimeOptions` registry, CPU dispatch, half helpers, doorbell, shared HTTP security helpers (`http_security.h`), shared primitives |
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
- Muse Glimmer 1.5 30B is **graduated (M7 / v1.1, M8 live-session pack,
  server `0.1.0-m8`)**: default `max_ctx` is 65,536; 128K and 256K contexts
  are measured (256K DFlash-2 + Suffix peak **15,545 MiB / 15.18 GiB**; plain
  13,401 MiB; see BENCHMARKS.md); DFlash-2 + suffix speculation (M8 exact
  stochastic top-16 `p/q` + greedy bit-identical path) and dynamic
  zero-idle vision are live in the server; M8 adds single-slot prompt-end
  host-RAM incremental prefix reuse (`warm`/`partial_swa`/`cold`, 118 MiB host,
  0 MiB VRAM) and a persistent order-16 suffix ring, but still no
  multi-anchor ring, disk anchors or full session snapshots;
  `k8v4rot` PPL is 6.9929 vs 6.9860 fp16 (W8A8 G=64 default prefill; FP16
  fallback 6.9932 / 6.9880); M=16 verify vs M=1 decode logits differ by
  ~0.2–0.6 max_abs (FP reduction order), which can flip near-tie greedy tokens
  in long speculative runs (documented in QUALITY.md); `--prefill-fp16`
  restores the exact M2A FP16 prefill. The commit path is not CUDA-graph
  captured: M7 measured its host enqueue at ~0.035 ms vs 1.13–1.40 ms of GPU
  weight streaming per call, so graph capture cannot meet the 0.4 ms bar.
- Vision cache is RAM-only (16 entries / 256 MiB) and resets on restart.
- Blackwell (`sm_120`) and Hopper (`sm_90`) are untested; 8–12 GB GPUs are not
  primary targets and 24 GB+ scaling is not separately benchmarked.
