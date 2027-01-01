# Benchmarks

This document contains the **final locked CitrusMaxima v1.0 benchmark results** (Wave 6B + Wave 7A + Wave 7B). Every number below is a fresh measurement under one reproducible profile; **no projected, estimated or uncapped value is mixed into these tables**. Measurement protocol, prompt discipline, bpw accounting and provenance rules are defined in [BENCHMARKS_METHODOLOGY.md](BENCHMARKS_METHODOLOGY.md); final quality gates are in [QUALITY.md](QUALITY.md).

### Paired thermal-locked profile (all tables and charts)

| Item | Value |
|---|---|
| GPU | NVIDIA RTX A5000 Laptop, 16 GB GDDR6, 48 SMs, `sm_86` |
| GPU limits | **1,335 MHz** graphics clock cap (`nvidia-smi -lgc`), **115 W** power limit |
| CPU | Intel Xeon W-11955M, 8C/16T, AVX-512 VNNI; `platform_profile=performance`, EPP `balance_performance`, `no_turbo=0`, `max_perf_pct=64`, RAPL PL1 45 W / PL2 65 W |
| Host RAM / OS | 128 GB DDR4-3200 · Ubuntu 24.04 (kernel 7.0.0-44-generic) |
| CUDA / driver | CUDA 12.8 runtime · CUDA driver 13.2 (595.99.02), 13.x driver generation |
| Sampling | Greedy `temperature=0`, `top_p=1`, streaming chat completions; batch 1; `cached=0` verified on every task |
| Telemetry | 0.5 s CPU/GPU/NVML sampling during every run; GPU temperature/power/SM clock and CPU package/core temperatures |
| Thermal discipline | 12 s cooldown between engines, 2 s between sessions; hard abort at CPU ≥ 91 °C for ≥ 2 s (never fired); peak CPU ≤ 87 °C across all four CitrusMaxima curves |
| Workloads | Context sweeps (`1K`–`256K` nominal, 128 generated tokens in the same request); `essay128` / `essay512` / `code512`; WikiText-2 matched-slice PPL; M5 NIAH `k8v4rot` |
| Result provenance | Charts in `docs/assets/charts/` and every table below were generated from the same locked benchmark results JSON (`generated_utc 2026-12-31T22:36:22Z`) |

### Charts (paired thermal-locked profile)

- [Qwen4-35B-A3B decode throughput vs context](assets/charts/track1_qwen4_decode_ctx.png)
- [Qwen4-35B-A3B prefill throughput vs context](assets/charts/track1_qwen4_prefill_ctx.png)
- [Mistral 5 Nano decode throughput vs context](assets/charts/track2_m5_decode_ctx.png)
- [Mistral 5 Nano prefill throughput vs context](assets/charts/track2_m5_prefill_ctx.png)

### Final locked binaries and reference flags

- **CitrusMaxima Qwen4 `Q3_K` (Wave 7A, 2026-12-31):** clean-build `build/citrus_server` sha256 `0797523eea87470f…`; `build/citrus_cli` sha256 `d638c1c9db723aed…`. Reference flags: `--hybrid-mode int8 --kv-mode k6v4rot --cuda-graph --drafter dflash2+suffix --dflash2-dir models/dflash2 --dynamic-hot 0 --chunk 2048 --prefix-anchors 8 --expert-profile configs/expert_freq_balanced.bin Q4_ELASTIC_KV=1`.
- **CitrusMaxima Qwen4 `EXL3` (Wave 7B, 2026-12-31/2027-01-01):** clean-build `build/citrus_server` sha256 `6255cad0409e51b0…`; `citrus_cli` `21d8da067535a0f2…`; `citrus_gguf_test` `8837da85cde2f9bb…`; `citrus_qsa_g1_test` `9a8c12f03db97b4e…`; `citrus_server_host_test` `f7ce5c8bde88bf17…`. Same reference flags, `--max-seq-len 131072`.
- **CitrusMaxima Mistral 5 (Wave 6B, 2026-12-31):** `build_m5/citrus_m5_server` sha256 `9b3c6cd7e4343a23458b75da59f0dbcea0b6f8a99ef30e34412496c46cef2dc5`; `citrus_m5` `edcfd5e199fa366ec452aebbd5fa5a857ec9ab4382c304d9db49245cd7336d82`. Reference flags: `--max-ctx 204800 --kv-mode k8v4rot --drafter mtp --draft-tokens 3 --draft-p-min 0.5 --gpu-suffix-max 64 --batch-prefill-max 256 --default-max-tokens 16384`, int8 host-down sidecar, `OMP_NUM_THREADS=8 M5_HOST_POOL=0 M5_TWO_STREAM=1`.
- **Zero spills:** all final builds report **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads** per compiled CUDA kernel in `ptxas -v` output (see [QUALITY.md](QUALITY.md)).

---

## 1. Prompt suite and fairness contract

- **Track 1 context prompts:** deterministic, disjoint WikiText-2 slices rendered through the Qwen4 chat template (`reasoning_effort=off`) to **4,096 / 16,384 / 32,768 / 65,536 / 130,560 / 261,760** prompt tokens (+128 generated in the same request). The 256K task (262,144-token capacity) was run by CitrusMaxima Q3_K and Basalt-Ampere v0.12.0; both completed 261,760 prompt + 128 generated tokens cleanly.
- **Short/medium workloads:** canonical `essay.txt` (`essay128` 128 gen, `essay512` 512 gen) and `code.txt` (`code512` 512 gen), one user message, `temperature=0`, `top_p=1`, `ignore_eos=true`. `essay512` was run in a fresh server session so it could not reuse `essay128`.
- **Track 2 context prompts:** canonical decay prompts plus a disjoint 200,000-raw-token slice: nominal **1K / 4K / 8K / 16K / 32K / 64K / 128K / 200K**. The canonical 128K prompt is 122,000 Tekken tokens so it fits each 131,072-context engine under its own tokenizer/template. Actual prefilled token counts are recorded per engine (Section 4.2) because tokenizer/template differences change token counts (~4% at 4K; 122,014 vs 128,133 at 128K).
- **Cache policy:** every task uses a unique prompt; `cached_tokens=0` / `cache_zero_ok=true` is verified on every recorded cell; llama.cpp used `cache_prompt=false`; QEngine used `--no-prefix-share`; fresh sessions were used where needed.
- **Throughput definitions:** `prefill_tok_s = prompt_n / server prompt_ms`; `decode_tok_s = (completion_tokens − 1) / server predicted_ms` (llama.cpp-compatible timing fields; Strata uses its own engine timing lines). TTFT is wall-clock time to first token including queue/vision.
- **Stock variants:** each engine is reported with its documented best public configuration; drafting/speculative mode is labeled on every row (e.g. DFlash2, MTP, spec 4, MTP+lookup, or plain). No unlabeled cross-config mixing.
- **Checkpoint separation:** only GSQ-RCO Q3_K rows on Track 1 (CitrusMaxima, Seppia, llama.cpp, Basalt-Ampere conversion source) and GSQ-RCO IQ3_S rows on Track 2 (CitrusMaxima, Seppia, llama.cpp, Basalt-Ampere conversion source) share identical weights. QEngine A-KF, QEngine Mistral MXFP4, Strata UD-Q4_K_XL, NInfer-all MXFP4 and CitrusMaxima EXL3 are explicitly labeled different checkpoints; no cross-quantization claim is made.

---

## 2. Engine roster, weights, bpw and spec configs

GGUF bpw is computed from exact tensor payload bytes and element counts in the GGUF headers. EXL3 bpw is the nominal checkpoint revision (`4.17bpw_h5_ng8`). QEngine Track 1 bpw uses safetensors logical-parameter accounting (routed 4-bit KF4 tensors count 8 weights per int32; scales excluded). QEngine Track 2 uses Mistral's official checkpoint as published (MXFP4 routed experts = 4.25 bpw incl. one E8M0 scale per 32 weights; non-expert BF16/F32; 5.056 bpw overall). Basalt-Ampere effective bpw is the source GGUF payload bpw (routed experts preserved; dense projections/hyper-connections rounded to BF16 by `--compat-bf16`).

### Track 1 — Qwen4-35B-A3B

| Engine (version) | Primary weight file(s) | Size GiB | Effective bpw | Spec / drafting config | Max ctx @16 GB |
|---|---|---:|---|---|---:|
| **CitrusMaxima v1.0 (Wave 7A)** Q3_K | `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` + `…-00002-of-00002.gguf` (Q8_0 ngram/PLE) | 35.740 | **3.700 bpw** main Q3_K shard payload; + shared 21.76 GB Q8_0 n-gram/PLE table | DFlash2 + suffix (`--drafter dflash2+suffix --dflash2-dir dflash2 --prefix-anchors 8`); hybrid int8 KV `k6v4rot`; expert profile | **262,144** |
| **CitrusMaxima v1.0 (Wave 7B)** EXL3 4.17bpw | `qwen4-exl3-4.17bpw` (model-00001..00003 + `ngram_embedding` + `mtp4`) | 38.199 | **4.17 bpw** nominal EXL3 `h5_ng8` (3 model shards + ngram/PLE + mtp4) | DFlash2 + suffix; hybrid int8 KV `k6v4rot`; expert profile; Elastic KV | **131,072** |
| QEngine 2.7.3 — A-KF plain | `Qwen4-35B-A3B-KF4-DenseINT8-QEngine` (base + experts-00..39 + layer-00..39 + mtp + ngram_int8) | 42.967 | **4.125 bpw** routed experts (KF4, fp16 group-128 scales); BF16 base/layers/MTP; INT8 ngram 8.0 bpw; backbone 5.475 bpw; all files **6.363 bpw** (loaded excl. unused mtp-int4 6.30 bpw) | plain, no drafts | 131,072 |
| QEngine 2.7.3 — A-KF MTP | same A-KF checkpoint | 42.967 | same as above | MTP head drafts | 131,072 |
| QEngine 2.7.3 — A-KF DFlash2 | same A-KF checkpoint | 42.967 | same as above | DFlash2 drafter (auto draft widths) | 131,072 |
| Stock Seppia v0.8.5 (DFlash2) | GSQ-RCO Q3_K shards 1+2 (Q8_0 ngram/PLE) | 35.740 | **3.700 bpw** main Q3_K payload; + shared 21.76 GB Q8_0 n-gram/PLE | DFlash2 drafter; `--quant kv=seal2 --no-vision` | 131,072 |
| Stock Strata q4-lite 0.1.94 (spec 4) | UD-Q4_K_XL shards 1+2 + `.pack` (`dense.bin`, `expert-profile.bin`) + MTP Q8_0 | 36.374 | **5.507 bpw** UD-Q4_K_XL shard-1 payload + PLE shard 2 at 4.5 bpw (33.75 GiB total shards) | native pack `--spec 4`, `--prefill auto`, `--expert-profile`, `--expert-cache auto` | 131,072 |
| Stock llama.cpp 1.2.0-dev b13735 (commit `fd36a77cf`) | GSQ-RCO Q3_K shard 1 (+ split shard 2 ngram sidecar) | 35.740 | **3.700 bpw** main Q3_K payload; + shared 21.76 GB Q8_0 n-gram/PLE | plain; `-ngl 99 --moe-cache-fit -c 131072 -fa on -ctk q8_0 -ctv q8_0` | 131,072 |
| Basalt-Ampere v0.12.0 (git `e3d51bc9…`) | `Qwen4-35B-A3B-GSQ-RCO-Q3_K.basalt` (converted from identical Q3_K shards 1+2, `--compat-bf16 --no-vision`) + DFlash2 section | 37.789 | **3.700 bpw** source Q3_K payload; routed experts keep GGUF quant types; +20.27 GiB Q8_0 ngram/PLE; dense/hc rounded to BF16 | DFlash2 block drafter; `--kv int8 --ple-io direct --max-context 262144` | **262,144** |

### Track 2 — Mistral 5 Nano / NemoChonk-95B-A7B

| Engine (version) | Primary weight file(s) | Size GiB | Aux GiB | Effective bpw | Spec / drafting config | Max ctx @16 GB |
|---|---|---:|---:|---|---|---:|
| **CitrusMaxima v1.0 (Wave 6B)** IQ3_S | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` | 37.220 | 25.929 | **3.357 bpw** IQ3_S GGUF payload | MTP-3 + suffix (`--drafter mtp --draft-tokens 3 --draft-p-min 0.5 --gpu-suffix-max 64`); int8 host-down sidecar; KV `k8v4rot` | **204,800** |
| **CitrusMaxima v1.0 (Wave 6B)** IQ3_XXS | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` | 34.468 | 25.929 | **3.109 bpw** IQ3_XXS GGUF payload | MTP-3 + suffix; shared MXFP4 drafter; int8 host-down sidecar; KV `k8v4rot` | **204,800** |
| Stock llama.cpp 1.2.0-dev b13735 (`fd36a77cf`) | GSQ-RCO IQ3_S GGUF | 37.220 | 0.000 | **3.357 bpw** IQ3_S payload | plain; `-ngl 99 --moe-cache-fit -c 131072 -fa on` | 131,072 |
| Stock Seppia v0.8.5 (MTP) | GSQ-RCO IQ3_S GGUF + `mtp-NemoChonk-…-MXFP4.gguf` | 37.220 | 3.288 | **3.357 bpw** IQ3_S payload; MTP drafter 5.72 bpw payload / 5.751 bpw incl. metadata | MTP sidecar (`--drafter mtp --drafter-path mtp-MXFP4.gguf`) | 131,072 (**128K fails**) |
| Public NInfer-all `2026-12-22.4+212fa94` | `NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer` | 56.913 | — | **4.25 bpw** documented effective (MXFP4 experts + 8/16-bit non-expert; different checkpoint) | MTP-2 + lookup-8 (`--spec mtp --draft-tokens 2 --lookup-ngram 8`); host experts/embeddings; FP8 KV; prefill chunk 4096 | 131,072 |
| Basalt-Ampere v0.12.0 (git `e3d51bc9…`) | `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.basalt` (converted from identical IQ3_S GGUF + MTP sidecar) | 40.575 | — | **3.357 bpw** source IQ3_S payload | plain `--spec 0` (pack's converted MTP accepted 0 drafts); `--kv fp8 --max-context 262144` | **262,144** (200K prompt tested) |
| QEngine 2.7.3 — M5 MXFP4 (MTP-5+lookup) | Official Mistral checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46` (4 safetensors + `tekken.json` + `params.json`) | 58.980 | 0.036 | **4.25 bpw** routed experts (MXFP4 + E8M0/32); non-expert BF16/F32; overall **5.056 bpw** over 100.20B logical params; different checkpoint | `--drafts auto` (MTP up to 5/step + lookup); one card; M5_GDP=int8; K/V FP8 in host RAM; host-RAM expert tier | 131,072 |
| QEngine 2.7.3 — M5 MXFP4 (plain) | same official Mistral checkpoint | 58.980 | 0.036 | same as above | plain `--drafts off` (MTP layer not loaded) | 131,072 |

---

## 3. Track 1 — Qwen4-35B-A3B results

### 3.1 Short/medium canonical workloads (greedy, cached = 0)

| Engine | Task | P tok | Gen | Prefill tok/s | Decode tok/s | TTFT s | CPU °C | GPU °C | SM MHz | Cache |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CitrusMaxima Q3_K (DFlash2+suffix) | essay128 | 60 | 128 | 761.5 | 125.8 | 0.079 | 62 | 62 | 1,335 | 0 |
| CitrusMaxima Q3_K (DFlash2+suffix) | essay512 | 60 | 512 | 759.7 | 122.9 | 0.079 | 60 | 60 | 1,335 | 0 |
| CitrusMaxima Q3_K (DFlash2+suffix) | code512 | 61 | 512 | 776.7 | 239.2 | 0.079 | 63 | 62 | 1,335 | 0 |
| CitrusMaxima EXL3 4.17bpw (DFlash2+suffix) | essay128 | 60 | 128 | 829.0 | 96.0 | 0.072 | 72 | 58 | 1,335 | 0 |
| CitrusMaxima EXL3 4.17bpw (DFlash2+suffix) | essay512 | 60 | 512 | 823.8 | 91.7 | 0.073 | 71 | 57 | 1,335 | 0 |
| CitrusMaxima EXL3 4.17bpw (DFlash2+suffix) | code512 | 61 | 512 | 960.9 | 221.7 | 0.063 | 68 | 60 | 1,335 | 0 |
| QEngine A-KF plain | essay128 | 60 | 128 | 197.3 | 76.0 | 0.304 | 60 | 56 | 1,335 | 0 |
| QEngine A-KF plain | essay512 | 60 | 512 | 198.0 | 87.0 | 0.303 | 66 | 61 | 1,335 | 0 |
| QEngine A-KF plain | code512 | 61 | 512 | 205.9 | 77.1 | 0.296 | 62 | 57 | 1,335 | 0 |
| QEngine A-KF MTP | essay128 | 60 | 128 | 199.3 | 82.5 | 0.301 | 60 | 57 | 1,335 | 0 |
| QEngine A-KF MTP | essay512 | 60 | 512 | 196.0 | 98.5 | 0.306 | 65 | 61 | 1,335 | 0 |
| QEngine A-KF MTP | code512 | 61 | 512 | 207.1 | 107.8 | 0.295 | 62 | 58 | 1,335 | 0 |
| QEngine A-KF DFlash2 | essay128 | 60 | 128 | 182.8 | 83.0 | 0.328 | 62 | 57 | 1,335 | 0 |
| QEngine A-KF DFlash2 | essay512 | 60 | 512 | 184.4 | 97.9 | 0.325 | 65 | 61 | 1,335 | 0 |
| QEngine A-KF DFlash2 | code512 | 61 | 512 | 200.4 | 128.5 | 0.304 | 62 | 58 | 1,335 | 0 |
| Stock Seppia v0.8.5 (DFlash2) | essay128 | 60 | 128 | 430.6 | 118.1 | 0.139 | 62 | 59 | 1,335 | 0 |
| Stock Seppia v0.8.5 (DFlash2) | essay512 | 60 | 512 | 428.0 | 128.1 | 0.140 | 66 | 63 | 1,335 | 0 |
| Stock Seppia v0.8.5 (DFlash2) | code512 | 61 | 512 | 475.7 | 215.3 | 0.128 | 63 | 60 | 1,335 | 0 |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | essay128 | 59 | 128 | 195.0 | 72.0 | 0.551 | 66 | 60 | 1,335 | 0 |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | essay512 | 59 | 512 | 196.6 | 79.0 | 0.522 | 70 | 62 | 1,335 | 0 |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | code512 | 60 | 512 | 186.6 | 77.9 | 0.545 | 71 | 63 | 1,335 | 0 |
| Stock llama.cpp b13735 (plain, KV q8_0) | essay128 | 59 | 128 | 100.0 | 60.8 | 0.590 | 64 | 60 | 1,335 | 0 |
| Stock llama.cpp b13735 (plain, KV q8_0) | essay512 | 59 | 512 | 105.2 | 62.6 | 0.561 | 70 | 65 | 1,335 | 0 |
| Stock llama.cpp b13735 (plain, KV q8_0) | code512 | 60 | 512 | 112.4 | 62.4 | 0.534 | 64 | 61 | 1,335 | 0 |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | essay128 | 60 | 128 | 230.7 | 88.0 | 0.260 | 59 | 57 | 1,335 | 0 |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | essay512 | 60 | 512 | 228.4 | 84.4 | 0.263 | 71 | 66 | 1,335 | 0 |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | code512 | 61 | 512 | 227.8 | 144.7 | 0.268 | 63 | 59 | 1,335 | 0 |

### 3.2 Context scaling — prompt tokens actually prefilled per engine

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima Q3_K (DFlash2+suffix) | 4,096 | 16,384 | 32,768 | 65,536 | 130,560 | 261,760 |
| CitrusMaxima EXL3 4.17bpw (DFlash2+suffix) | 4,096 | 16,384 | 32,768 | 65,536 | 130,560 | — |
| QEngine A-KF plain | 4,095 | 16,384 | 32,768 | 65,536 | 130,560 | — |
| QEngine A-KF MTP | 4,095 | 16,384 | 32,768 | 65,536 | 130,560 | — |
| QEngine A-KF DFlash2 | 4,095 | 16,384 | 32,768 | 65,536 | 130,560 | — |
| Stock Seppia v0.8.5 (DFlash2) | 4,095 | 16,384 | 32,768 | 65,536 | 130,560 | — |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | 4,095 | 16,383 | 32,767 | 65,535 | 130,559 | — |
| Stock llama.cpp b13735 (plain, KV q8_0) | 4,094 | 16,383 | 32,767 | 65,535 | 130,559 | — |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | 4,096 | 16,384 | 32,768 | 65,536 | 130,560 | 261,760 |

### 3.3 Context scaling — Prefill tok/s (generation 128 in the same request)

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima Q3_K (DFlash2+suffix)** | 2,779.3 | 2,772.8 | 2,804.9 | 2,791.5 | 2,736.2 | 2,494.9 |
| **CitrusMaxima EXL3 4.17bpw (DFlash2+suffix)** | 2,203.1 | 2,208.1 | 2,154.7 | 2,085.4 | 1,956.0 | — |
| QEngine A-KF plain | 3,694.3 | 3,586.9 | 3,488.2 | 3,331.4 | 3,040.9 | — |
| QEngine A-KF MTP | 3,606.3 | 3,534.9 | 3,446.6 | 3,300.2 | 3,019.6 | — |
| QEngine A-KF DFlash2 | 3,438.7 | 3,373.7 | 3,294.1 | 3,164.6 | 2,904.0 | — |
| Stock Seppia v0.8.5 (DFlash2) | 3,565.2 | 3,566.9 | 2,169.4 | 914.8 | 669.4 | — |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | 2,056.1 | 2,208.5 | 1,913.5 | 1,804.1 | 1,645.2 | — |
| Stock llama.cpp b13735 (plain, KV q8_0) | 1,676.5 | 2,154.9 | 2,161.9 | 2,110.5 | 1,980.8 | — |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | 2,921.5 | 3,373.5 | 3,391.6 | 3,618.5 | 3,593.1 | 3,478.1 |

### 3.4 Context scaling — Decode tok/s (128 generated tokens)

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima Q3_K (DFlash2+suffix)** | 155.3 | 167.0 | 157.2 | 147.7 | 166.2 | 120.0 |
| **CitrusMaxima EXL3 4.17bpw (DFlash2+suffix)** | 138.3 | 137.7 | 120.1 | 104.0 | 120.7 | — |
| QEngine A-KF plain | 61.7 | 73.9 | 66.9 | 58.8 | 51.2 | — |
| QEngine A-KF MTP | 77.8 | 93.1 | 70.9 | 78.3 | 62.9 | — |
| QEngine A-KF DFlash2 | 72.7 | 93.6 | 73.2 | 74.0 | 55.0 | — |
| Stock Seppia v0.8.5 (DFlash2) | 153.4 | 137.3 | 149.0 | 158.5 | 138.3 | — |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | 66.6 | 65.7 | 62.6 | 61.0 | 57.8 | — |
| Stock llama.cpp b13735 (plain, KV q8_0) | 58.9 | 57.0 | 57.5 | 55.5 | 52.5 | — |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | 91.6 | 99.3 | 101.1 | 88.1 | 83.4 | 99.3 |

### 3.5 Context scaling — TTFT s

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima Q3_K (DFlash2+suffix) | 1.47 | 5.91 | 11.68 | 23.48 | 47.71 | 104.92 |
| CitrusMaxima EXL3 4.17bpw (DFlash2+suffix) | 1.86 | 7.42 | 15.21 | 31.43 | 66.75 | — |
| QEngine A-KF plain | 1.11 | 4.57 | 9.39 | 19.67 | 42.93 | — |
| QEngine A-KF MTP | 1.14 | 4.63 | 9.51 | 19.86 | 43.24 | — |
| QEngine A-KF DFlash2 | 1.19 | 4.86 | 9.95 | 20.71 | 44.96 | — |
| Stock Seppia v0.8.5 (DFlash2) | 1.15 | 4.59 | 15.10 | 71.64 | 195.03 | — |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | 2.58 | 8.17 | 17.89 | 37.11 | 80.16 | — |
| Stock llama.cpp b13735 (plain, KV q8_0) | 2.44 | 7.60 | 15.16 | 31.05 | 65.91 | — |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | 1.40 | 4.86 | 9.66 | 18.11 | 36.34 | 75.26 |

### 3.6 Speed retention over context (relative to each engine's own 4K cell)

| Engine | Decode 64K / 4K | Decode 128K / 4K | Decode 256K / 4K | Prefill 64K / 4K | Prefill 128K / 4K | Prefill 256K / 4K |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima Q3_K (DFlash2+suffix) | 95.1% | 107.0% | 77.3% | 100.4% | 98.4% | 89.8% |
| CitrusMaxima EXL3 4.17bpw (DFlash2+suffix) | 75.2% | 87.3% | — | 94.7% | 88.8% | — |
| QEngine A-KF plain | 95.2% | 83.1% | — | 90.2% | 82.3% | — |
| QEngine A-KF MTP | 100.7% | 80.9% | — | 91.5% | 83.7% | — |
| QEngine A-KF DFlash2 | 101.7% | 75.7% | — | 92.0% | 84.5% | — |
| Stock Seppia v0.8.5 (DFlash2) | 103.4% | 90.2% | — | 25.7% | 18.8% | — |
| Stock Strata 0.1.94 (UD-Q4_K_XL, spec 4) | 91.7% | 86.8% | — | 87.7% | 80.0% | — |
| Stock llama.cpp b13735 (plain, KV q8_0) | 94.3% | 89.1% | — | 125.9% | 118.2% | — |
| Basalt-Ampere v0.12.0 (Q3_K→.basalt, DFlash2) | 96.2% | 91.0% | 108.4% | 123.9% | 123.0% | 119.1% |

### 3.7 Quality gates (final locked builds)

| Checkpoint | WikiText-2 matched-slice PPL (8×2048, stride 1024) | Mean NLL | Gate | Determinism | ptxas spills |
|---|---:|---:|---|---|---|
| **Qwen4 Q3_K (Wave 7A)** | **2.90975489** | 1.06806885 | ≤ 2.9112 · PASS | `det_2x=True` (essay128 sha `307140f1c4212912`, code256 `b01f68a94156a24d`, 64K `aaba81c399f9313b`) | 0 B |
| **Qwen4 EXL3 (Wave 7B)** | **2.91097674** | 1.06848867 | ≤ 2.9196 · PASS | `det_2x=True` at essay128 (`2750866aedb9ffff`), 32K (`3fd40e41254f98d4`), 64K (`a678878528373dbd`) | 0 B |

---

## 4. Track 2 — Mistral 5 Nano results

### 4.1 Short/medium canonical workloads (greedy, cached = 0)

| Engine | Task | P tok | Gen | Prefill tok/s | Decode tok/s | TTFT s | CPU °C | GPU °C | SM MHz | Cache |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CitrusMaxima M5 IQ3_S (MTP-3+suffix) | essay128 | 49 | 128 | 20.9 | 107.2 | 2.344 | 68 | 63 | 1,335 | 0 |
| CitrusMaxima M5 IQ3_S (MTP-3+suffix) | essay512 | 49 | 512 | 20.8 | 91.2 | 2.351 | 71 | 64 | 1,335 | 0 |
| CitrusMaxima M5 IQ3_S (MTP-3+suffix) | code512 | 53 | 512 | 20.8 | 89.8 | 2.552 | 76 | 63 | 1,335 | 0 |
| CitrusMaxima M5 IQ3_XXS (MTP-3+suffix) | essay128 | 49 | 128 | 23.3 | 107.2 | 2.101 | 71 | 62 | 1,335 | 0 |
| CitrusMaxima M5 IQ3_XXS (MTP-3+suffix) | essay512 | 49 | 512 | 23.3 | 89.9 | 2.104 | 74 | 63 | 1,335 | 0 |
| CitrusMaxima M5 IQ3_XXS (MTP-3+suffix) | code512 | 53 | 512 | 22.6 | 88.3 | 2.345 | 75 | 63 | 1,335 | 0 |
| Stock llama.cpp b13735 (plain) | essay128 | 49 | 128 | 32.6 | 38.2 | 1.503 | 63 | 57 | 1,335 | 0 |
| Stock llama.cpp b13735 (plain) | essay512 | 49 | 512 | 33.0 | 40.8 | 1.483 | 64 | 62 | 1,335 | 0 |
| Stock llama.cpp b13735 (plain) | code512 | 53 | 512 | 31.3 | 40.7 | 1.691 | 62 | 60 | 1,335 | 0 |
| Stock Seppia v0.8.5 (MTP) | essay128 | 49 | 128 | 49.5 | 33.9 | 0.990 | 65 | 60 | 1,335 | 0 |
| Stock Seppia v0.8.5 (MTP) | essay512 | 49 | 512 | 52.9 | 36.1 | 0.926 | 65 | 62 | 1,335 | 0 |
| Stock Seppia v0.8.5 (MTP) | code512 | 53 | 512 | 47.6 | 34.6 | 1.114 | 66 | 62 | 1,335 | 0 |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | essay128 | 49 | 128 | 43.5 | 50.6 | 1.127 | 79 | 60 | 1,335 | 0 |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | essay512 | 49 | 512 | 43.0 | 44.6 | 1.141 | 80 | 64 | 1,335 | 0 |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | code512 | 53 | 512 | 38.8 | 49.0 | 1.366 | 77 | 63 | 1,335 | 0 |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | essay128 | 49 | 128 | 334.0 | 67.9 | 0.147 | 67 | 61 | 1,335 | 0 |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | essay512 | 49 | 512 | 333.8 | 68.3 | 0.147 | 72 | 67 | 1,335 | 0 |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | code512 | 53 | 512 | 341.5 | 68.3 | 0.155 | 67 | 64 | 1,335 | 0 |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | essay128 | 49 | 128 | 136.4 | 34.0 | 0.359 | 76 | 57 | 1,335 | 0 |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | essay512 | 49 | 512 | 141.2 | 27.8 | 0.347 | 80 | 59 | 1,335 | 0 |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | code512 | 53 | 512 | 147.8 | 29.0 | 0.359 | 77 | 59 | 1,335 | 0 |
| QEngine 2.7.3 M5 MXFP4 (plain) | essay128 | 49 | 128 | 139.5 | 27.7 | 0.351 | 76 | 57 | 1,335 | 0 |
| QEngine 2.7.3 M5 MXFP4 (plain) | essay512 | 49 | 512 | 145.9 | 30.3 | 0.336 | 79 | 60 | 1,335 | 0 |
| QEngine 2.7.3 M5 MXFP4 (plain) | code512 | 53 | 512 | 151.6 | 29.7 | 0.350 | 77 | 60 | 1,335 | 0 |

### 4.2 Context scaling — prompt tokens actually prefilled per engine

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CitrusMaxima M5 IQ3_S (MTP-3+suffix) | 1,039 | 4,111 | 8,207 | 16,399 | 32,783 | 65,550 | 122,014 | 200,015 |
| CitrusMaxima M5 IQ3_XXS (MTP-3+suffix) | 1,039 | 4,111 | 8,207 | 16,399 | 32,783 | 65,550 | 122,014 | 200,015 |
| Stock llama.cpp b13735 (plain) | 1,039 | 4,111 | 8,207 | 16,399 | 32,783 | 65,550 | 122,014 | — |
| Stock Seppia v0.8.5 (MTP) | 1,076 | 4,261 | 9,005 | 17,240 | 34,730 | 68,964 | fail | — |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | 1,076 | 4,261 | 9,005 | 17,240 | 34,730 | 68,964 | 128,133 | — |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | 1,076 | 4,261 | 9,005 | 17,240 | 34,730 | 68,964 | 128,133 | 209,824 |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | 1,076 | 4,261 | 9,005 | 17,240 | 34,730 | 68,964 | 128,133 | — |
| QEngine 2.7.3 M5 MXFP4 (plain) | 1,076 | 4,261 | 9,005 | 17,240 | 34,730 | 68,964 | 128,133 | — |

### 4.3 Context scaling — Prefill tok/s

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima M5 IQ3_S (MTP-3+suffix)** | 381.3 | 1,186.6 | 1,630.2 | 1,992.3 | 2,178.3 | 2,368.0 | 2,248.0 | 2,046.5 |
| **CitrusMaxima M5 IQ3_XXS (MTP-3+suffix)** | 402.5 | 1,172.1 | 1,641.4 | 1,999.7 | 2,209.4 | 2,372.4 | 2,256.6 | 2,062.1 |
| Stock llama.cpp b13735 (plain) | 236.4 | 579.8 | 607.6 | 618.2 | 606.0 | 581.9 | 539.5 | — |
| Stock Seppia v0.8.5 (MTP) | 379.1 | 820.6 | 883.9 | 977.2 | 1,011.7 | 1,054.4 | fail | — |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | 387.2 | 1,208.0 | 2,250.8 | 1,890.5 | 2,213.1 | 2,344.4 | 2,424.7 | — |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | 257.6 | 930.9 | 1,596.7 | 1,878.2 | 1,988.0 | 1,879.9 | 1,962.5 | 1,886.9 |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | 369.5 | 642.0 | 653.9 | 837.2 | 978.3 | 1,082.6 | 1,120.6 | — |
| QEngine 2.7.3 M5 MXFP4 (plain) | 381.5 | 654.3 | 663.3 | 848.4 | 993.8 | 1,084.5 | 1,121.7 | — |

### 4.4 Context scaling — Decode tok/s (128 generated tokens)

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima M5 IQ3_S (MTP-3+suffix)** | 84.9 | 76.8 | 72.5 | 82.6 | 74.2 | 72.2 | 70.4 | 67.8 |
| **CitrusMaxima M5 IQ3_XXS (MTP-3+suffix)** | 91.1 | 80.6 | 76.8 | 70.3 | 75.2 | 73.6 | 67.1 | 63.2 |
| Stock llama.cpp b13735 (plain) | 37.1 | 35.0 | 37.0 | 35.9 | 35.6 | 36.1 | 32.1 | — |
| Stock Seppia v0.8.5 (MTP) | 33.1 | 32.7 | 30.3 | 31.8 | 36.2 | 32.3 | fail | — |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | 47.2 | 44.4 | 44.9 | 47.3 | 44.8 | 44.8 | 39.0 | — |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | 67.5 | 67.0 | 66.6 | 65.9 | 65.0 | 63.6 | 62.9 | 61.3 |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | 27.7 | 32.6 | 28.2 | 44.5 | 26.9 | 27.2 | 30.1 | — |
| QEngine 2.7.3 M5 MXFP4 (plain) | 28.9 | 25.6 | 29.8 | 27.6 | 27.1 | 24.9 | 24.2 | — |

### 4.5 Context scaling — TTFT s

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CitrusMaxima M5 IQ3_S (MTP-3+suffix) | 2.72 | 3.46 | 5.03 | 8.23 | 15.05 | 27.68 | 54.28 | 97.74 |
| CitrusMaxima M5 IQ3_XXS (MTP-3+suffix) | 2.58 | 3.51 | 5.00 | 8.20 | 14.84 | 27.63 | 54.07 | 96.99 |
| Stock llama.cpp b13735 (plain) | 4.40 | 7.09 | 13.51 | 26.53 | 54.09 | 112.65 | 226.15 | — |
| Stock Seppia v0.8.5 (MTP) | 2.84 | 5.19 | 10.19 | 17.64 | 34.33 | 65.40 | fail | — |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | 2.78 | 3.53 | 4.00 | 9.12 | 15.69 | 29.42 | 52.85 | — |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | 4.18 | 4.58 | 5.64 | 9.18 | 17.47 | 36.69 | 65.29 | 111.20 |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | 2.91 | 6.64 | 13.77 | 20.59 | 35.50 | 63.70 | 114.35 | — |
| QEngine 2.7.3 M5 MXFP4 (plain) | 2.82 | 6.51 | 13.58 | 20.32 | 34.95 | 63.59 | 114.23 | — |

### 4.6 Speed retention over context (relative to each engine's own 4K cell)

| Engine | Decode 64K / 4K | Decode 128K / 4K | Decode 200K / 4K | Prefill 64K / 4K | Prefill 128K / 4K | Prefill 200K / 4K |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima M5 IQ3_S (MTP-3+suffix) | 93.9% | 91.6% | 88.2% | 199.6% | 189.5% | 172.5% |
| CitrusMaxima M5 IQ3_XXS (MTP-3+suffix) | 91.3% | 83.3% | 78.4% | 202.4% | 192.5% | 175.9% |
| Stock llama.cpp b13735 (plain) | 103.1% | 91.7% | — | 100.4% | 93.1% | — |
| Stock Seppia v0.8.5 (MTP) | 98.9% | fail | — | 128.5% | fail | — |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | 100.9% | 87.9% | — | 194.1% | 200.7% | — |
| Basalt-Ampere v0.12.0 (M5 IQ3_S→.basalt, plain) | 95.0% | 93.9% | 91.5% | 201.9% | 210.8% | 202.7% |
| QEngine 2.7.3 M5 MXFP4 (MTP-5+lookup) | 83.5% | 92.3% | — | 168.6% | 174.5% | — |
| QEngine 2.7.3 M5 MXFP4 (plain) | 97.5% | 94.7% | — | 165.8% | 171.4% | — |

*Prefill ratios above 100% are normal for Mistral 5: 4K prefill is dominated by per-request fixed overhead; throughput peaks at 64K and stays near 1.9–2.1K tok/s at 128K/200K.*

### 4.7 Quality gates (final locked builds, Mistral 5)

| Gate | Measured | Requirement | Status |
|---|---:|---|---|
| IQ3_S WikiText-2 PPL (32×2048) | **6.0463524317** | ≤ 6.050 | PASS |
| IQ3_S eval7 PPL | **2.8325186403** | exact 2.8325186403 | PASS |
| IQ3_XXS WikiText-2 PPL (32×2048) | **6.0805354221** | ≤ 6.0806 | PASS |
| NIAH `k8v4rot` (4K/64K/128K × d10/50/90) | **9/9 PASS** | 9/9 | PASS |
| `m5_prefill_bench --selftest` | 15 checks, 0 failures | PASS | PASS |
| `citrus_m5_sampler_test` | failures = 0 | PASS | PASS |
| ptxas spill audit (Wave 6B builds) | 0 nonzero spill records | 0 B | PASS |

---

## 5. Thermal / clock compliance

All peak values below are sampled at 0.5 s across every recorded task. Every sample stayed on the 1,335 MHz SM cap; the CPU ≥ 91 °C-for-2 s abort never fired. The NInfer-all 128K cell exceeded the 88 °C CPU target at 90 °C (flagged); every CitrusMaxima cell peaked at ≤ 87 °C.

| Engine | Tasks OK / total | Peak CPU °C | Peak GPU °C | Max SM MHz | Max GPU W | Errors / warnings |
|---|---:|---:|---:|---:|---:|---|
| CitrusMaxima v1.0 · Q3_K (DFlash2+suffix) | 9/9 | 87 | 76 | 1,335 | 115.3 | none |
| CitrusMaxima v1.0 · EXL3 (DFlash2+suffix) | 8/8 | 87 | 72 | 1,335 | 106.7 | none |
| QEngine 2.7.3 · A-KF plain | 8/8 | 72 | 68 | 1,335 | 93.6 | none |
| QEngine 2.7.3 · A-KF MTP | 8/8 | 72 | 68 | 1,335 | 92.8 | none |
| QEngine 2.7.3 · A-KF DFlash2 | 8/8 | 74 | 69 | 1,335 | 92.5 | none |
| Stock Seppia v0.8.5 · Q3_K (DFlash2) | 8/8 | 70 | 67 | 1,335 | 106.9 | none |
| Stock Strata 0.1.94 · UD-Q4_K_XL (spec 4) | 8/8 | 75 | 68 | 1,335 | 95.4 | none |
| Stock llama.cpp b13735 · Q3_K (plain) | 8/8 | 74 | 72 | 1,335 | 111.8 | none |
| Basalt-Ampere v0.12.0 · Q3_K (.basalt, DFlash2) | 9/9 | 85 | 75 | 1,335 | 115.1 | none |
| CitrusMaxima v1.0 · M5 IQ3_S | 11/11 | 87 | 76 | 1,335 | 114.8 | none |
| CitrusMaxima v1.0 · M5 IQ3_XXS | 11/11 | 87 | 76 | 1,335 | 115.0 | none |
| Stock llama.cpp b13735 · M5 IQ3_S (plain) | 10/10 | 72 | 68 | 1,335 | 87.6 | none |
| Stock Seppia v0.8.5 · M5 IQ3_S (MTP) | 9/10 | 73 | 66 | 1,335 | 86.8 | 32K short gen 117/128; 1 error (128K KV refusal) |
| Public NInfer-all MXFP4 (MTP-2+lookup-8) | 10/10 | 90 | 73 | 1,335 | 114.6 | **CPU > 88 °C: ctx128K = 90 °C** |
| Basalt-Ampere v0.12.0 · M5 IQ3_S (.basalt, plain) | 11/11 | 75 | 72 | 1,335 | 111.8 | none |
| QEngine 2.7.3 · M5 MXFP4 (MTP-5+lookup) | 10/10 | 80 | 64 | 1,335 | 71.1 | none |
| QEngine 2.7.3 · M5 MXFP4 (plain) | 10/10 | 79 | 64 | 1,335 | 72.5 | none |

Notes:
- The 88 °C CPU ceiling was exceeded only by NInfer-all 128K (90 °C in this final recorded table). Earlier uncooled development passes were replaced by the cooled, `--task-cool` measurements reported here; final CitrusMaxima cells record `cpu_ge91_s=0.0` on every task.
- 256K Q3_K peaked at 87 °C CPU under the locked profile; schedule 256K/200K sweeps in a cool window and monitor package temperature.
- All GPU SM clock samples maxed at exactly 1,335 MHz; maximum GPU power sample was 115.3 W (Q3_K 256K), within ~0.3% of the 115 W cap.

---

## 6. Engine capability notes and caveats

- **QEngine 2.7.3 (git `f5d940ad8a86535e42a49d8abb2c9e17c1a83ccd`, CUDA 13.1 build):** loads only its own safetensors layouts (no GGUF). Track 1 used the public A-KF checkpoint (42.97 GiB) on one 16 GB card in small-VRAM mode (routed experts in pinned host RAM + GPU expert cache; 131,072 ctx; `--max-seqs 1`, `--think 0`, `--no-prefix-share`) with plain, MTP and DFlash2 rows. Track 2 used its `mistral5` engine with the official Mistral checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` rev `8b1fcd46` (58.98 GiB, 4 shards, sha256-verified): fast mode `M5_GDP=int8`, K/V FP8 in host RAM, `--cards 0 --max-ctx 131072 --max-seqs 1`, 4,106 of 29,696 routed-expert halves on card (6.39 GiB) and 29,824 pinned host homes (46.42 GiB), 8 CPU AVX-512 VNNI lane workers. Its `mistral5` engine does not read the GSQ-RCO IQ3_S GGUF, so Track 2 rows are explicitly a different checkpoint. Measured modes: `--drafts auto` (MTP up to 5/step + lookup) and `--drafts off` (plain). Mistral 5 has no thinking-off mode; short caps can return reasoning-only text with `finish_reason=length`.
- **Stock Seppia v0.8.5 (Qwen4 Q3_K):** best public config uses DFlash2 (`--quant kv=seal2`, `--no-vision`); `--drafter mtp` with the official Qwen4 Q8_0 MTP sidecar is rejected (`requested drafter unavailable: incompatible native weights`).
- **Stock Seppia v0.8.5 (Mistral 5 IQ3_S):** exact GGUF supported; MTP sidecar mode (`--drafter mtp --drafter-path mtp-…-MXFP4.gguf`) was used for the sweep. At 128K the server returns an SSE error and zero tokens: `engine::Loop::admit_one: prompt exceeds KV pool capacity after growth refusal` (128,133 prompt tokens); the cell is recorded as `fail`, not a number. At 32K it generated 117/128 tokens then stopped naturally (decode computed on the 117-token run).
- **Stock Strata q4-lite 0.1.94:** CLI-only (`strata generate`), one fresh process per task (load time 10–15 s is included in wall time but not in engine-reported prefill/decode), native `ud-q4_k_xl` `.pack` plus `--native` shard 1, `--ple-gguf` shard 2, `--spec 4`, `--prefill auto`, `--expert-profile`, `--expert-cache auto`. Prompt tokens are exact Qwen4 chat-token IDs; no 256K task.
- **Basalt-Ampere v0.12.0 (git `e3d51bc9c5e3d0c938d11771b758807db5c4d583`, `sm_86` source build, CUDA 13.1; binary sha256 `75253db8c226cf3f…`):** standalone NVIDIA Ampere fork of Basalt. Its loader reads only the native `.basalt` format; `.basalt` packs were converted via `tools/convert/convert.py` from the identical GSQ-RCO Q3_K / IQ3_S GGUFs. Track 1 used `--compat-bf16 --no-vision` + attached DFlash2 section (37.789 GiB) with `--kv int8 --max-context 262144 --ple-io direct --drafter dflash2 --reasoning-effort none --max-running 1`; it loaded 13.8 GiB VRAM + 12.7 GiB host RAM and completed 261,760 + 128 tokens cleanly. Track 2 converted IQ3_S plus its MTP sidecar into a 40.575 GiB pack; the converted MTP accepted 0/257 (essay128) and 0/641 (code512) drafts, so plain `--spec 0` (`--kv fp8 --max-context 262144`) was measured. Default 204,800 max context refused the 200K prompt because Basalt's tokenizer renders it as 209,824 tokens; raising `--max-context 262144` admitted it cleanly. The converted mixed-quant pack logs two advisory fallbacks (`device-planned MoE tail is off`; `dense_tc projection on native_mmvq`); measured rates are for that converted pack, not published NVFP4/STQ packs.
- **Stock llama.cpp build 13735 (1.2.0-dev, commit `fd36a77cf`, stock Linux CUDA 12.8 x64):** Qwen4 Q3_K plain with `-ngl 99 --moe-cache-fit -c 131072 -fa on -ctk q8_0 -ctv q8_0` and `cache_prompt=false`; Mistral 5 IQ3_S plain with `-ngl 99 --moe-cache-fit -c 131072 -fa on` (MTP sidecar smoke was slower than plain: 26.0 vs 35.8 tok/s decode at 4K, so plain is reported).
- **Public NInfer-all `2026-12-22.4+212fa94`:** different quant/layout (MXFP4 4.25 bpw, file 61,109,582,336 B = 56.91 GiB) measured with `--spec mtp --draft-tokens 2 --lookup-ngram 8`, host expert+embedding residency, FP8 KV, prefill chunk 4096, 131,072 ctx.
- **CitrusMaxima Q3_K (Wave 7A):** adds the static deterministic T=8 score-margin policy below 96K (`t8_margin=1.16`, `min_ctx=8192`; env `Q4_T8_MARGIN`, `Q4_T8_MARGIN_MIN_CTX`), recovering +1.30% 64K decode with bit-identical tokens; other kernel experiments were reverted after regressions or spill-gate rejection. Quality gates: WikiText-2 matched-slice PPL 2.90975489, `det_2x=True`, 0 spills.
- **CitrusMaxima EXL3 (Wave 7B):** Elastic KV cursor reset fixes 32K/64K determinism; PLE n-gram mlock (20.8 GB span, `Q4_PLE_MLOCK=0` disables); cold-expert batch 16→32; FP16 `x_host` PCIe transfers and FP16 cold partial outputs (decode FP16 partials only for P ≥ 8192; env `Q4_EXL3_XHOST_FP16`, `Q4_EXL3_PARTIAL_FP16`, `Q4_EXL3_PARTIAL_FP16_DECODE`); blocking-sync prefill event waits; T=8 margin policy scoped to GGUF unless explicitly set. Results vs Wave 6A: 4K/16K/32K/64K/128K prefill +13.3%/+10.6%/+9.4%/+9.8%/+10.4%; 32K/64K/128K decode +17.9%/+16.7%/+38.5%; 4K −0.4%, 16K −1.0% (prefill-numerics trajectory shift; FP16 decode partials are +3.3% faster than FP32 on the same build); PPL 2.91097674; `det_2x=True` at essay128/32K/64K; 0 spills.
- **CitrusMaxima Mistral 5 (Wave 6B):** default KV `k8v4rot` (416 B KV rows + 136 B Q8 indexer rows; ~1.5 GiB freed → 3,470 hot slots at 64K–128K, 3,328/3,392 at 200K); persistent `M5Gpu`/shared expert pool; vectorized `k8v4rot` attention/indexer; merged DSA top-k + adaptive verify cost model; low-confidence hot-cache blend rework; prefill host-pre-staging 1400 MiB, `M5_PF_KEEP_MB=768`, `M5PF_CPU_SAFETY=1.15` server default (CLI keeps 0.75 for exact PPL/eval7), MTP tail observe window 1024 / threshold 2048, prefetch buffer sized to `min(M/105, experts) × max stride`; MTP-3 + suffix; int8 host-down sidecar. `k8v4rot` greedy tokens can drift from fp16 (top-1 same, logits max_abs 0.308; bit-exactness vs fp16 is not claimed). IQ3_XXS is faster than IQ3_S decode at 1K/4K/8K/32K/64K but slower at 16K/128K/200K (lower MXFP4-MTP draft acceptance at long context outweighs smaller weights). Quality gates: IQ3_S PPL 6.0463524317 ≤ 6.050 (thin 0.0036 margin), eval7 2.8325186403 exact, IQ3_XXS PPL 6.0805354221 ≤ 6.0806, NIAH `k8v4rot` 9/9, selftest 15/15, sampler PASS, 0 spills.
- **Prompt tokenizer differences:** Track 2 actual prompt tokens differ by tokenizer/template (see Section 4.2): CitrusMaxima and llama.cpp render 4,111 tokens at the 4K task while Seppia/NInfer/Basalt/QEngine render 4,261; at 128K, 122,014 vs 128,133. Throughput is computed from each engine's actual prompt token count.
- **Different checkpoints:** QEngine Track 1 (A-KF), QEngine Track 2 (official Mistral MXFP4), Strata (UD-Q4_K_XL), NInfer-all (MXFP4) and CitrusMaxima EXL3 (EXL3 4.17bpw) are different checkpoints; no cross-quantization speed or quality claim is derived from them.

---

## 7. Reproducing measurements

The CLI produces JSON reports with timing, token counts, load stats, MoE hit rate and determinism checks. Run from the repository root on an idle GPU.

```bash
# Qwen4 64K prefill + 128-token decode with DFlash2+suffix
./build/citrus_cli \
  --model models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --tokens-file <prompt_tokens.u32> --gen 128 \
  --hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --cuda-graph \
  --expert-profile configs/expert_freq_balanced.bin \
  --drafter dflash2+suffix --dflash2-dir models/dflash2 \
  --dynamic-hot 0 --max-seq-len 131072 --json report.json

# Qwen4 deterministic greedy PPL (8 x 2048 matched-slice gate)
./build/citrus_cli \
  --model models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --tokens-file <eval_tokens.u32> --ppl \
  --window 2048 --stride 1024 --chunks 8 \
  --hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --cuda-graph \
  --expert-profile configs/expert_freq_balanced.bin \
  --dynamic-hot 0 --max-seq-len 8192 --json ppl.json

# Mistral 5 WikiText-2 NLL gate (32 x 2048)
./build/citrus_m5 \
  --model models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --nll-tokens-file <wikitext2_tokens.u32> \
  --nll-window 2048 --nll-stride 1024 --nll-chunks 32 --nll-out nll.json
```

The stock-engine matrix is reproducible with the same hardware profile, identical prompt manifest, quantization files, context flags, sampling settings and timing formulas. Charts are generated from the results JSON (never hand-edited subtitles). For deterministic quality gates, NIAH, vision parity and zero-spill verification, follow [QUALITY.md](QUALITY.md) and [BUILDING.md](BUILDING.md).

<details>
<summary><strong>Exact benchmark command lines for all 17 engine configurations (Track 1 &amp; Track 2)</strong></summary>

Paths are normalized to `<MODELS>/...` and `<BIN>/...`; all other flags, KV modes, drafter configs, and context limits are verbatim from the benchmark runs. Every engine was evaluated under the same paired thermal-locked profile (`GPU 1,335 MHz / 115 W`, `CPU 64% / RAPL 45/65 W`), greedy `temperature=0`, `top_p=1`, `cached=0`, `ignore_eos=true`.

#### Track 1 — Qwen4-35B-A3B (9 configurations)

```bash
# 1. CitrusMaxima v1.0 · Q3_K (256K ctx, DFlash2+suffix, vision mmproj loaded)
Q4_ELASTIC_KV=1 ./build/citrus_server \
  --host 127.0.0.1 --port 18301 \
  --model <MODELS>/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --mmproj <MODELS>/gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --max-seq-len 262144 --tokenizer bench/tiktoken.model \
  --expert-profile configs/expert_freq_balanced.bin \
  --hybrid-mode int8 --kv-mode k6v4rot --cuda-graph \
  --dflash2-dir <MODELS>/dflash2 --drafter dflash2+suffix \
  --dynamic-hot 0 --chunk 2048 --prefix-anchors 8 \
  --served-model-name qwen4-35b-a3b

# 2. CitrusMaxima v1.0 · EXL3 4.17bpw (128K ctx, DFlash2+suffix)
Q4_ELASTIC_KV=1 ./build/citrus_server \
  --host 127.0.0.1 --port 18302 \
  --model <MODELS>/qwen4-exl3-4.17bpw \
  --max-seq-len 131072 --tokenizer bench/tiktoken.model \
  --expert-profile configs/expert_freq_balanced.bin \
  --hybrid-mode int8 --kv-mode k6v4rot --cuda-graph \
  --dflash2-dir <MODELS>/dflash2 --drafter dflash2+suffix \
  --dynamic-hot 0 --chunk 2048 --prefix-anchors 8 \
  --served-model-name qwen4-35b-a3b-exl3

# 3. Basalt-Ampere v0.12.0 · Q3_K -> .basalt (256K ctx, DFlash2, --no-vision)
basalt serve <MODELS>/basalt-qwen4-q3k.basalt \
  --host 127.0.0.1 --port 18320 --alias qwen4-35b-a3b \
  --kv int8 --max-context 262144 --max-running 1 \
  --health-loading 503 --log-colors off --ple-io direct \
  --drafter dflash2 --reasoning-effort none

# 4–6. QEngine 2.7.3 · A-KF (128K ctx: plain / MTP / DFlash2)
QE_FETCH_ASSETS=0 bash server/run.sh \
  --model <MODELS>/Qwen4-35B-A3B-KF4-DenseINT8-QEngine \
  --port 18305 --host 127.0.0.1 --max-ctx 131072 --max-seqs 1 \
  --think 0 --drafts off|mtp|dflash --no-prefix-share

# 7. Stock Seppia v0.8.5 · Q3_K (128K ctx, DFlash2, --quant kv=seal2, --no-vision)
seppia serve <MODELS>/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --ctx 131072 --quant kv=seal2 --no-vision \
  --drafter dflash2 --drafter-path <MODELS>/dflash2 \
  --host 127.0.0.1 --port 18306 --log-level INFO --model-id qwen4-35b-a3b

# 8. Stock Strata q4-lite 0.1.94 · UD-Q4_K_XL (CLI, MTP --spec 4)
strata --pack <MODELS>/strata-pack/ud-q4_k_xl \
  --ple-gguf <MODELS>/UD-Q4_K_XL-00002-of-00002.gguf \
  --native <MODELS>/UD-Q4_K_XL-00001-of-00002.gguf \
  --spec 4 --prefill auto \
  --expert-profile <MODELS>/strata-pack/ud-q4_k_xl/expert-profile.bin \
  --expert-cache auto --max-context <task_ctx> \
  --tokens-file <task_ids.txt> --max-new <gen>

# 9. Stock llama.cpp b13735 · Q3_K (128K ctx, plain, FlashAttn + Q8_0 KV)
llama-server -m <MODELS>/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  -ngl 99 --moe-cache-fit -c 131072 -fa on -ctk q8_0 -ctv q8_0 \
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 18307
```

#### Track 2 — Mistral 5 Nano / NemoChonk-95B-A7B (8 configurations)

```bash
# 10. CitrusMaxima v1.0 · M5 IQ3_S (200K ctx, MTP-3+suffix, Pixtral mmproj, k8v4rot KV)
OMP_NUM_THREADS=8 M5_HOST_POOL=0 M5_TWO_STREAM=1 ./build/citrus_m5_server \
  --model <MODELS>/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --mtp-model <MODELS>/nemochonk-iq3s/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --host-down-sidecar <MODELS>/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.down_sidecar.bin \
  --mmproj <MODELS>/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --host 127.0.0.1 --port 18311 --max-ctx 204800 --batch-prefill-max 256 \
  --gpu-suffix-max 64 --drafter mtp --draft-tokens 3 --draft-p-min 0.5 \
  --api-key <key> --default-max-tokens 16384

# 11. CitrusMaxima v1.0 · M5 IQ3_XXS (200K ctx, MTP-3+suffix, Pixtral mmproj, k8v4rot KV)
OMP_NUM_THREADS=8 M5_HOST_POOL=0 M5_TWO_STREAM=1 ./build/citrus_m5_server \
  --model <MODELS>/nemochonk-iq3xxs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf \
  --mtp-model <MODELS>/nemochonk-iq3s/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --host-down-sidecar <MODELS>/nemochonk-iq3xxs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.down_sidecar.bin \
  --mmproj <MODELS>/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --host 127.0.0.1 --port 18312 --max-ctx 204800 --batch-prefill-max 256 \
  --gpu-suffix-max 64 --drafter mtp --draft-tokens 3 --draft-p-min 0.5 \
  --api-key <key> --default-max-tokens 16384

# 12. Basalt-Ampere v0.12.0 · M5 IQ3_S -> .basalt (200K tested, plain --spec 0, FP8 KV)
basalt serve <MODELS>/basalt-m5-iq3s.basalt \
  --host 127.0.0.1 --port 18321 --alias nemochonk \
  --kv fp8 --max-context 262144 --max-running 1 \
  --health-loading 503 --log-colors off --spec 0

# 13. Public NInfer-all 2026-12-22.4 · MXFP4 (128K ctx, MTP-2 + lookup-8, FP8 KV)
ninfer-serve <MODELS>/NemoChonk-Nano-95B-A7B-Preview-MXFP4-ninferall-v4.ninfer \
  --model-id nemochonk --host 127.0.0.1 --port 18315 --api-key <key> \
  --max-context 131072 --max-concurrency 1 \
  --expert-residency host --embedding-residency host \
  --expert-dma-share auto --expert-cpu-threads 8 \
  --kv-dtype fp8 --prefill-chunk 4096 \
  --spec mtp --draft-tokens 2 --lookup-ngram 8

# 14–15. QEngine 2.7.3 · Official M5 MXFP4 (128K ctx: --drafts auto / --drafts off)
QE_FETCH_ASSETS=0 bash server/run.sh \
  --model <MODELS>/NemoChonk-Nano-95B-A7B-Preview \
  --port 18316 --host 127.0.0.1 --cards 0 --max-ctx 131072 --max-seqs 1 \
  --drafts auto|off

# 16. Stock Seppia v0.8.5 · M5 IQ3_S (128K ctx requested, MTP sidecar; 128K KV refusal)
seppia serve <MODELS>/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --ctx 131072 --drafter mtp \
  --drafter-path <MODELS>/nemochonk-iq3s/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --host 127.0.0.1 --port 18314 --model-id nemochonk

# 17. Stock llama.cpp b13735 · M5 IQ3_S (128K ctx, plain, FlashAttn)
llama-server -m <MODELS>/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  -ngl 99 --moe-cache-fit -c 131072 -fa on \
  --alias nemochonk --host 127.0.0.1 --port 18313
```

</details>
