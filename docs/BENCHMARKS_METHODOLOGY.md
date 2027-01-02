# Benchmark Methodology

This page defines how CitrusMaxima benchmarks were measured, labeled and compared. Every published table in [BENCHMARKS.md](BENCHMARKS.md) and every published number in the top-level [README.md](../README.md) comes from the **final locked v1.0 Wave 6B + Wave 7A + Wave 7B runs plus the v1.1 Qwen4 `Q3_K` Wave 8 locked run** under a single paired thermal-locked profile. **Projected or estimated values are never mixed with measured values, and capped and uncapped profiles are never mixed in the same table.**

Related references: [BENCHMARKS.md](BENCHMARKS.md) (result tables), [QUALITY.md](QUALITY.md) (quality gates), [MODELS.md](MODELS.md) (checkpoints/downloads), [SETUP.md](SETUP.md) (setup), [RELEASE_NOTES_v1.0.md](../RELEASE_NOTES_v1.0.md) (release summary) and `docs/assets/charts/` (six context-scaling charts: Track 1/2 v1.0 + Track 3 Muse Glimmer 1.5 M7 graduation).

## 1. Reference hardware and software

| Item | Value |
|---|---|
| CPU | Intel Xeon W-11955M (8 cores / 16 threads, AVX-512 VNNI) |
| GPU | NVIDIA RTX A5000 Laptop GPU, 16 GB GDDR6, 48 SMs, Ampere `sm_86` |
| Host RAM | 128 GB DDR4-3200 |
| OS / kernel | Ubuntu 24.04, kernel 7.0.0-44-generic |
| CUDA / driver | CUDA 12.8 runtime, CUDA driver 13.2 (595.99.02), 13.x driver generation |
| Concurrency | Batch 1; single sequence; queue `max_queue: 1` |
| Telemetry | Continuous 0.5 s CPU/GPU/NVML sampling during every run |
| Thermal discipline | 12 s cooldown between engines, 2 s between sessions; hard abort at CPU ≥ 91 °C for ≥ 2 s (never fired in the final recorded runs; the Qwen4 `Q3_K` Wave 8 locked 256K server run peaked at 91.0 °C, below the 2 s abort, and the 256K public cell uses the locked CLI run) |
| Result timestamp | Track 1/2 v1.0 `generated_utc 2026-12-31T22:36:22Z`; Qwen4 `Q3_K` Wave 8 `generated_utc 2027-01-02T14:49:04Z`; Track 3 M7 graduation `generated_utc 2027-01-02` (measurements 2027-01-01/02) |

## 2. Measurement profile (single profile for the final release)

All tables and all six charts in `docs/assets/charts/` (Track 1, Track 2 and Track 3 M7) use one **paired thermal-locked profile**:

> **Paired thermal-locked profile: GPU 1,335 MHz / 115 W, CPU 64% (RAPL 45/65 W) · RTX A5000 Laptop 16 GB `sm_86`**

| Knob | Value |
|---|---|
| GPU graphics clock cap | 1,335 MHz (`nvidia-smi -lgc 1335`) |
| GPU power limit | 115 W |
| Platform profile | `performance` |
| CPU energy/performance preference | `balance_performance` |
| CPU max performance | 64% (`intel_pstate/no_turbo=0`, `max_perf_pct=64`) |
| CPU RAPL limits | PL1 45 W / PL2 65 W |

Every number in a labeled table or chart comes from a fresh run under this exact profile; no uncapped or `no_turbo=1` numbers are reused. The profile is **non-default** and is repeated in the caption/footer of every table or figure that uses it.

**Superseded profiles:** earlier development runs used stock/uncapped clocks or `no_turbo=1`; those results are superseded and are not published in the current README or `docs/BENCHMARKS.md`. Capped and uncapped numbers must never be combined or compared across profiles.

Why profiles are never mixed:

- a 1,335 MHz / 115 W GPU cap and 64% CPU cap change both GPU compute/memory clocks and host offload throughput, and therefore change relative engine rankings;
- thermal headroom and power draw differ between profiles;
- a table mixing profiles would misattribute a clock/power effect to an engine change.

Each result table carries exactly one profile label. If future releases add another profile, both must be labeled and never merged into one table.

## 3. Workload and prompt discipline

- **Greedy timing:** `temperature=0`, `top_p=1`, streaming chat completions, single sequence, batch 1.
- **Cache discipline:** every task has a unique prompt; `cached_tokens=0` / `cache_zero_ok=true` is verified on every recorded cell; no prefix-anchor or session-cache reuse is counted in a timed measurement. `essay512` runs in a fresh server session so it cannot reuse `essay128`; llama.cpp uses `cache_prompt=false`; QEngine uses `--no-prefix-share`.
- **Disjoint prompts:** prompts are unique per task/engine/session and never shared across engines; the benchmark manifest records the SHA-256 of every rendered prompt and token stream.
- **Track 3 (Muse Glimmer 1.5 30B `IQ3_XXS`, M7):** CitrusMaxima and the `llama.cpp b13735` baseline consume the **exact same raw token-id sequences** (WikiText-2 slices 4,096 / 16,384 / 32,768 / 65,536 / 131,072 / 262,144 for CitrusMaxima; 4K–128K for llama.cpp; plus the 4K prose 3,950 / code 5,062 prompts). CitrusMaxima uses `--tokens-file`; llama.cpp uses `/completion` with the token-id array, a **fresh `llama-server` per cell** (`-np 1`, `--no-warmup`, `cache_prompt=false`, `temperature=0`, `seed=0`, `ignore_eos=true`, `n_predict=128`, `prompt_n` = expected, `predicted_n` = 128, `cache_n=0` verified on all 35 cells). CitrusMaxima prefill = `prompt_n / prefill_s`; CitrusMaxima decode = `emitted / decode_s` (gen 256); llama.cpp uses its server timing fields (`prompt_per_second`, and `predicted_per_second = (predicted_n−1)/predicted_ms`). Every cell records 0.5 s nvidia-smi peak VRAM and telemetry; exact commands, KV modes and peak VRAM are in BENCHMARKS.md §8.11.
- **Track 1 context prompts:** Qwen4 chat-template-rendered, disjoint WikiText-2 slices (`reasoning_effort=off`) at **4,096 / 16,384 / 32,768 / 65,536 / 130,560 / 261,760** prompt tokens; 128 generated tokens are produced in the same request. The 256K task is only defined for engines that can admit 262,144 context under their own configuration; engines without a 256K cell are marked `—`.
- **Track 2 context prompts:** canonical Mistral 5 prompt set at nominal **1K / 4K / 8K / 16K / 32K / 64K / 128K / 200K**. The canonical 128K prompt is 122,000 Tekken tokens so it fits every 131,072-context engine under each engine's own tokenizer/template; the 200K prompt is a disjoint 200,000-raw-token slice. Actual prefilled prompt counts are recorded per engine (CitrusMaxima/llama.cpp render 4,111 at the 4K task while Seppia/NInfer/Basalt/QEngine render 4,261; at 128K the counts are 122,014 vs 128,133).
- **Short/medium workloads:** canonical `essay.txt` (`essay128` = 128 generated, `essay512` = 512 generated) and `code.txt` (`code512` = 512 generated), sent as one user message with `temperature=0`, `top_p=1`, `ignore_eos=true`.
- **Same-request generation:** context-scaling measurements report prefill and decode from the same request with a fixed 128-token generation budget.
- **Throughput formulas:** `prefill_tok_s = prompt_n / server prompt_ms`; `decode_tok_s = (completion_tokens − 1) / server predicted_ms`. Server timing fields are used (llama.cpp-compatible fields for QEngine and Basalt-Ampere); Strata uses its engine-reported `strata generate: prefill …` and `decode …` lines. Client first→last token wall is only a fallback if the engine exposes no server timing. TTFT is wall-clock time to first token including queue/vision.
- **Thermal guard:** continuous 0.5 s telemetry; abort at CPU ≥ 91 °C for ≥ 2 s; tasks re-run after `--task-cool` where needed; any thermal exceedance or retry is reported verbatim (see Section 5).
- **Telemetry checks:** GPU clocks/power sampled; idle throttle bits checked; any abort, throttle anomaly or failed run is noted with the result.

## 4. Engine configuration, tiers and checkpoint separation

The final launch benchmark reports each engine at its **best documented public configuration** and labels the drafting/speculative mode on every row. Speculative and plain configurations are never silently merged:

- **Speculative rows:** CitrusMaxima Qwen4 DFlash2+suffix, CitrusMaxima M5 MTP-3+suffix, QEngine A-KF MTP/DFlash2, Seppia DFlash2/MTP, Strata spec 4, NInfer MTP-2+lookup-8, Basalt-Ampere DFlash2 (Track 1) and plain `--spec 0` (Track 2, because its converted MTP accepted 0 drafts), QEngine M5 `--drafts auto` (MTP-5+lookup).
- **Plain rows:** QEngine A-KF plain, stock llama.cpp (both tracks), Basalt-Ampere M5 `--spec 0`, QEngine M5 `--drafts off`.
- **Identical-weights comparisons:** only rows built from the same checkpoint are directly comparable:
  - Track 1: **GSQ-RCO Q3_K** across CitrusMaxima Q3_K, Seppia v0.8.5, llama.cpp b13735 and the Basalt-Ampere conversion source.
  - Track 2: **GSQ-RCO IQ3_S** across CitrusMaxima M5 IQ3_S, Seppia v0.8.5, llama.cpp b13735 and the Basalt-Ampere conversion source.
- **Different checkpoints (labeled, no cross-quantization claim):**
  - Track 1: QEngine 2.7.3 A-KF (4.125 bpw routed experts), Strata 0.1.94 UD-Q4_K_XL `.pack` (5.507 bpw shard 1), CitrusMaxima EXL3 4.17bpw.
  - Track 2: NInfer-all MXFP4 (4.25 bpw), QEngine 2.7.3 Mistral official MXFP4 checkpoint (rev `8b1fcd46`; 4.25 bpw experts, 5.056 bpw overall), and CitrusMaxima IQ3_XXS (3.109 bpw) vs IQ3_S (3.357 bpw).
- **Basalt-Ampere conversion:** the Q3_K and IQ3_S `.basalt` packs were converted from the identical GSQ-RCO GGUFs with `--compat-bf16` (dense/hc rounded to BF16; routed experts keep GGUF quant types) and preserve the Q8_0 n-gram/PLE table. Track 2's pack also carries the MTP sidecar, but converted MTP acceptance was 0%, so plain decode was used.

## 5. Quantization / bpw accounting

bpw values are not interchangeable across layouts. Every table names the accounting used; this is the canonical table for the final release:

| Checkpoint / format | Reported bpw accounting |
|---|---|
| Qwen4 GSQ-RCO Q3_K (GGUF) | **3.700 bpw** main Q3_K shard payload; shard 2 is the shared **21.76 GB** Q8_0 n-gram/PLE table (not included in the Q3_K payload figure) |
| Qwen4 EXL3 `4.17bpw_h5_ng8` | **4.17 bpw** nominal EXL3 revision (3 model shards + `ngram_embedding.safetensors` + `mtp4.safetensors`) |
| Qwen4 Basalt-Ampere `.basalt` | **3.700 bpw** source Q3_K routed experts; dense projections/hyper-connections rounded to BF16 by `--compat-bf16`; +20.27 GiB Q8_0 n-gram/PLE |
| Qwen4 QEngine A-KF | **4.125 bpw routed experts** (KF4, fp16 group-128 scales); BF16 base/layers/MTP; INT8 n-gram 8.0 bpw; backbone 5.475 bpw; all found files **6.363 bpw** (42.97 GiB; loaded set excluding unused mtp-int4 = 42.54 GiB, **6.30 bpw**) |
| Qwen4 Strata 0.1.94 UD-Q4_K_XL `.pack` | **5.507 bpw** shard-1 payload + PLE shard 2 at 4.5 bpw (33.75 GiB total shards) |
| Mistral 5 GSQ-RCO IQ3_S (GGUF) | **3.357 bpw** GGUF payload (3.359 bpw file including metadata) |
| Mistral 5 GSQ-RCO IQ3_XXS (GGUF) | **3.109 bpw** GGUF payload (3.11 bpw file including metadata) |
| Mistral 5 MXFP4 MTP drafter | 5.72 bpw payload / 5.751 bpw including metadata; separate auxiliary file |
| Mistral 5 NInfer-all MXFP4 | **4.25 bpw** documented effective (MXFP4 experts + 8/16-bit non-expert; file 61,109,582,336 B = 56.91 GiB); different checkpoint |
| Mistral 5 QEngine 2.7.3 MXFP4 | **4.25 bpw routed experts** (MXFP4, 4-bit + E8M0 scale per 32); non-expert BF16/F32; overall **5.056 bpw** over 100.20B logical params (63.29 GB / 58.98 GiB); different checkpoint |

For Mistral 5, host-down sidecars, Pixtral `mmproj` files and MTP drafters are auxiliary files and are not folded into the model GGUF bpw unless explicitly stated. Memory measurements distinguish GPU VRAM peak from host RSS.

## 6. Baselines, versions and binary provenance

Public baselines are unmodified stock upstream releases (or source builds of them) with no CitrusMaxima-specific patches. Identifiers recorded in the final launch benchmark:

| Baseline | Version / identifier | Tracks | Checkpoint / notes |
|---|---|---|---|
| CitrusMaxima (subject) | v1.1 Qwen4 Q3_K Wave 8 clean 5-target build (`citrus_server` sha256 `0a1b4ddecb8c296e…`, 3,691 ptxas records, 0 B spills); v1.0 Wave 7B Qwen4 EXL3 build (`citrus_server` sha256 `6255cad0409e51b0…`); Wave 6B M5 build (`citrus_m5_server` sha256 `9b3c6cd7e4343a23458b75da59f0dbcea0b6f8a99ef30e34412496c46cef2dc5`) | 1 & 2 | Qwen4 Q3_K, EXL3; M5 IQ3_S, IQ3_XXS |
| Stock Seppia | v0.8.5 (stock public release, `seppia-linux-x86_64-cu128`) | 1 & 2 | Qwen4 Q3_K (DFlash2), M5 IQ3_S (MTP); M5 128K KV refusal |
| Stock llama.cpp | 1.2.0-dev build `13735` (commit `fd36a77cf`), stock Linux CUDA 12.8 x64 | 1 & 2 | Qwen4 Q3_K (plain, `-fa on`, KV q8_0), M5 IQ3_S (plain) |
| Stock Strata | `q4-lite 0.1.94` (stock public release, CUDA 12.9, `sm_60..120`) | 1 | UD-Q4_K_XL `.pack` + MTP spec 4; token generation only |
| QEngine | 2.7.3 (git `f5d940ad8a86535e42a49d8abb2c9e17c1a83ccd`), CUDA 13.1 build | 1 & 2 | Track 1 A-KF plain/MTP/DFlash2; Track 2 official Mistral MXFP4 rev `8b1fcd46` |
| Basalt-Ampere | v0.12.0 (git `e3d51bc9c5e3d0c938d11771b758807db5c4d583`, `sm_86` source build, CUDA 13.1; binary sha256 `75253db8c226cf3f…`) | 1 & 2 | `.basalt` packs converted from identical GSQ-RCO Q3_K / IQ3_S GGUFs |
| Public NInfer-all | `2026-12-22.4+212fa94` (`ninfer-linux-x64-cuda13.4-sm75-80-86-89-120a`) | 2 | MXFP4 layout; MTP-2 + lookup-8, host experts, FP8 KV |
| CitrusMaxima Muse Glimmer 1.5 (Track 3) | v1.1 / M7 final build, M8 live-session pack (`citrus_mg_server` `0.1.0-m8`; clean rebuild 7 MG targets, 1,542 ptxas records, 0 spills) | 3 | GSQ-RCO `IQ3_XXS` (3.00 bpw); W8A8 G=64 exact prefill; `k8v4rot` KV; DFlash-2 (M8 exact stochastic top-16 p/q + greedy) + persistent suffix; host-RAM incremental prefix anchor; confidence-gated adaptive verify-T |
| Stock llama.cpp (Track 3) | 1.2.0-dev build `13735` (commit `fd36a77cf`), stock Linux CUDA 12.8 x64 | 3 | Identical GSQ-RCO `IQ3_XXS` GGUF; plain fp16 / q8_0 / q4_0 KV; DFlash-2 draft (`-md dflash-…-Q4_K.gguf --spec-type draft-dflash2 --spec-draft-n-max 15`); 4K–128K fits 16 GB |

**Required provenance before publishing any table:**

1. Subject binary commit and SHA-256; every baseline version/commit and binary SHA-256 where available.
2. Exact profile label (paired thermal-locked profile) repeated in the table caption and chart footer; no mixing with uncapped/other profiles.
3. Prompt-manifest SHA-256, generation budget, and `temperature=0` / `cached=0` confirmation.
4. Checkpoint filenames and quant/bpw accounting per row; label any different-checkpoint comparison explicitly.
5. Any thermal abort, throttle observation, failed run, or retry reported verbatim (never silently dropped).

## 7. Final quality gates tied to this release

Final quality results are recorded in [QUALITY.md](QUALITY.md) and summarized here for cross-reference:

| Gate | Measured | Requirement | Status |
|---|---:|---|---|
| Qwen4 Q3_K WikiText-2 matched-slice PPL (8×2048, stride 1024) | **2.90975489** (chunk 2048 & 4096) | ≤ 2.9112 | PASS |
| Qwen4 Q3_K `det_2x` | True at essay128 / code256 / 64K | True | PASS |
| Qwen4 EXL3 WikiText-2 matched-slice PPL (8×2048, stride 1024) | **2.91097674** | ≤ 2.9196 | PASS |
| Qwen4 EXL3 `det_2x` | True at essay128 / 32K / 64K | True | PASS |
| M5 IQ3_S WikiText-2 PPL (32×2048) | **6.0463524317** | ≤ 6.050 | PASS |
| M5 IQ3_S eval7 PPL | **2.8325186403** | exact | PASS |
| M5 IQ3_XXS WikiText-2 PPL (32×2048) | **6.0805354221** | ≤ 6.0806 | PASS |
| M5 NIAH `k8v4rot` (4K/64K/128K × d10/50/90) | **9/9 PASS** | 9/9 | PASS |
| Muse Glimmer 1.5 Track 3 WikiText-2 PPL `fp16` / `k8v4rot` | **6.986003** / **6.992948** (oracle 6.9891) | ≤ 7.0091 | PASS |
| Muse Glimmer 1.5 Track 3 teacher-forced (prose128) | **63/63** (`fp16` protocol; `k8v4rot` 62/63 at one uncertain row) | 63/63 | PASS (documented) |
| Muse Glimmer 1.5 Track 3 `det_2x` / NIAH `k8v4rot` | **True** / **9/9 PASS** | True / 9/9 | PASS |
| Zero-spill CUDA kernels (all final builds) | **0 bytes spill stores/loads** (Track 3 M7/M8: 1,542 records, 7 targets; Qwen4 Q3_K Wave 8: 3,691 records, 5 targets) | 0 B | PASS |

## 8. Reproducing a table

Run the benchmark scripts/client against the same hardware and paired thermal-locked profile, verify the prompt manifest and `cached=0` checks, then render charts with the repository chart generator so subtitles are computed from the results JSON rather than hand-edited (`experiments/launch_bench_.../scripts/make_charts.py` for Track 1/2; `scripts/make_track3_charts.py --results <track3_results.json>` for Track 3). For deterministic quality gates (PPL, NIAH, determinism, vision parity, anchor/snapshot parity), follow [QUALITY.md](QUALITY.md) and [BUILDING.md](BUILDING.md). Values that were not measured are written `—` (or `fail` for a recorded engine failure), never estimated. Track 3 baseline commands, KV modes and peak VRAM: BENCHMARKS.md §8.11; M7 UX E2E: BENCHMARKS.md §8.10; M8 live-session A/B, prefix-reuse and 5-turn live tables: BENCHMARKS.md §8.12 (cold-forced unique prefixes for Rank 2 A/B; warm/partial tables use the prefix cache deliberately and report `cached_tokens`/`prefill_mode`).
