<p align="center">
  <img src="docs/assets/pomelo.png" alt="CitrusMaxima pixel-art pomelo emblem" width="96" height="96">
</p>

<h1 align="center">CitrusMaxima — C++20 / CUDA LLM Inference Engine</h1>

<p align="center">
  <strong>CitrusMaxima is a from-scratch C++20 + CUDA local LLM inference engine for Qwen4-35B-A3B (256K context), Mistral 5 Nano 95B-A7B (200K context) and Muse Glimmer 1.5 30B (256K measured) on 16 GB+ NVIDIA Ampere GPUs.</strong><br>
  Tuned &amp; verified on Ampere (<code>sm_86</code>), multi-arch buildable (<code>sm_80/86/89/90/120</code>) · No PyTorch · No cuBLAS · No Python in the inference path.
</p>

<p align="center">
  <a href="RELEASE_NOTES_v1.1.md"><img alt="Release v1.1" src="https://img.shields.io/badge/release-v1.1-e2ae48?style=flat-square"></a>
  <a href="docs/ROADMAP.md"><img alt="Roadmap" src="https://img.shields.io/badge/roadmap-Ampere%20specialist-58a6ff?style=flat-square"></a>
  <a href="https://github.com/semcarceri/citrusmaxima/actions/workflows/host-tests.yml"><img alt="Host tests" src="https://github.com/semcarceri/citrusmaxima/actions/workflows/host-tests.yml/badge.svg"></a>
</p>

<p align="center">
  <img src="docs/assets/dashboard_v2_overview.png" alt="Pomelo Terminal Cockpit Dashboard v2 — live Overview view" width="880">
</p>

<p align="center"><sub>Pomelo Terminal Cockpit Dashboard v2 — live telemetry, hot-expert residency and request flow, bundled as <code>tools/citrus_monitor.py</code> (stdlib-only).</sub></p>

<p align="center">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square">
  <img alt="CUDA 12.8+" src="https://img.shields.io/badge/CUDA-12.8%2B%2F13.x-76B900?style=flat-square">
  <img alt="16 GB+ Ampere+" src="https://img.shields.io/badge/GPU-16%20GB%2B%20sm__86%2B-3fb950?style=flat-square">
  <img alt="Zero-spill kernels" src="https://img.shields.io/badge/ptxas-spills%200%20B-1F6FEB?style=flat-square">
  <img alt="License Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square">
</p>

---

## Why CitrusMaxima

- **Three specialized engines, five checkpoints.** `Qwen4-35B-A3B` (`Q3_K`, EXL3 `4.17bpw_h5_ng8`), `Mistral 5 Nano 95B-A7B` (`IQ3_S`, `IQ3_XXS`) and `Muse Glimmer 1.5 30B` (`IQ3_XXS`, graduated v1.1) — text + multimodal vision across all three on one OpenAI-compatible stack.
- **Native long context on 16 GB.** **262,144** context on Qwen4 `Q3_K` and Muse Glimmer 1.5 30B (65,536 default, 256K measured), **204,800** on Mistral 5 `IQ3_S` / `IQ3_XXS`, and **131,072** on Qwen4 `EXL3` via CUDA VMM Elastic KV, rotated compressed KV (`k6v4rot` / `k8v4rot`), and host-down expert tiers.
- **v1.1 live-session & speculative features.** Exact sparse `p/q` stochastic DFlash-2 plus greedy DFlash-2 / MTP-3 / persistent suffix drafting; zero-extra-VRAM host-RAM incremental prefix KV reuse (**35–40.7K effective tok/s** multi-turn TTFT on Muse Glimmer 1.5); dynamic **0-MiB-idle** vision streaming; and a concurrent live **Pomelo TUI cockpit dashboard**.
- **Engine-built, not wrapped.** Original GGUF / EXL3 loaders, CUDA kernels for GDN / QSA / GDP / indexed attention / MoE / dense SWA-global / vision, W8A8 coarse-group INT8-TC prefill, lossless speculative decoding (Tree-DFlash2 + suffix, 5-layer DFlash-2 + suffix, MXFP4 MTP-3 + suffix) and built-in HTTP servers.
- **Zero-spill CUDA discipline & Ampere specialist roadmap.** Every kernel in the final `sm_86` builds reports **0 B spill stores / 0 B spill loads** with `-Xptxas=-O3,-v` (1,542 ptxas records across the M7/M8 Muse Glimmer clean builds, verified on Waves 6B/7A/7B); long-term direction is in [docs/ROADMAP.md](docs/ROADMAP.md).
- **Measured, not estimated.** All benchmark and quality numbers below are from the final locked **Wave 6B + Wave 7A + Wave 7B** runs plus the **M7 Track 3 graduation** and **M8 live-session pack** measurements, all under one reproducible thermal-locked profile.

---

## Quick start

```bash
# Requirements: Linux x86-64 · NVIDIA 16 GB GPU (sm_86 reference) · CUDA 12.8+ · CMake ≥ 3.24 · Ninja · C++20
git clone https://github.com/semcarceri/citrusmaxima.git
cd citrusmaxima

./scripts/build.sh                  # Release CMake + Ninja build into build/
./scripts/download_models.sh q3k    # Qwen4-35B-A3B GSQ-RCO Q3_K + BF16 mmproj + DFlash2 (~40 GB)
./scripts/start_citrus_server.sh q3k  # http://127.0.0.1:8088 · served id: qwen4-35b-a3b
```

```bash
curl -fsS http://127.0.0.1:8088/health && echo
curl -fsS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "max_tokens": 64,
    "reasoning_effort": "off",
    "temperature": 0
  }'
```

Other checkpoints launch the same way:

```bash
./scripts/download_models.sh exl3                          # Qwen4 EXL3 4.17bpw (~42 GB)
./scripts/start_citrus_server.sh exl3                      # served id: qwen4-35b-a3b-exl3

./scripts/download_models.sh m5-iq3s m5-extras             # Mistral 5 IQ3_S + MTP + Pixtral (~70 GB)
./scripts/start_m5_server.sh                               # http://127.0.0.1:8080 · served id: nemochonk

./scripts/download_models.sh m5-iq3xxs m5-extras           # Mistral 5 IQ3_XXS
M5_QUANT=iq3xxs ./scripts/start_m5_server.sh               # served id: nemochonk

./scripts/download_models.sh mg                            # Muse Glimmer 1.5 30B IQ3_XXS + DFlash-2 + Q8_0 vision (~17 GB)
./scripts/start_mg_server.sh                               # http://127.0.0.1:8090 · served id: muse-glimmer-1.5-30b
```

All server launchers bind loopback `127.0.0.1` by default, wait for `/health`, and auto-attach the **Pomelo TUI dashboard** on interactive TTYs (press `q` to detach; `--no-dashboard` or `CITRUS_NO_DASHBOARD=1` to disable). Build **before** downloading so `build/m5_host_down_sidecar` exists and the Mistral 5 host-down sidecar is generated automatically.

Full setup, agent automation contract, dashboard keys and client configs: **[docs/SETUP.md](docs/SETUP.md)**.

---

## Hardware & software requirements

### Minimum VRAM + Host RAM by context window (`64K / 128K / 200K / 256K`)

The two MoE engines intentionally fill available GPU VRAM with **hot routed experts** and use Elastic KV / pool borrowing as context grows — so measured peak VRAM stays near 15.3–15.95 GiB on a 16 GB card while KV grows smoothly (`k6v4rot` on Qwen4: `451 / 903 / 1,805 MiB` at `64K / 128K / 256K`; `k8v4rot` on Mistral 5: `277 / 514 / ~842 MiB` at `64K / 128K / 200K`). Muse Glimmer 1.5 is a dense 9.93 GB model with a 78 MiB SWA ring + `k8v4rot` global KV (5,408 B/token); its 256K DFlash-2+Suffix peak is **15,545 MiB (15.18 GiB)**. On 24 GB+ GPUs, extra VRAM automatically increases hot-expert and KV headroom.

| Checkpoint | 64K (VRAM / RAM) | 128K (VRAM / RAM) | 200K (VRAM / RAM) | 256K (VRAM / RAM) | Primary Host RAM consumers |
|---|---|---|---|---|---|
| **Qwen4-35B-A3B `Q3_K`** | **16 GB** *(15.35 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** *(15.78 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** / **32 GB** min *(48–64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB mmap · 64 GB rec)* | `20.3 GiB` Q8_0 n-gram/PLE + `8.9 GiB` cold pool/runtime (`~33–36 GiB` HWM) |
| **Qwen4-35B-A3B `EXL3 4.17bpw`** | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB w/ `Q4_PLE_MLOCK=0` · 64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB w/ `Q4_PLE_MLOCK=0` · 64 GB rec)* | **24 GB+** *(16 GB caps @ 128K; untested)* | **24 GB+** *(16 GB caps @ 128K; untested)* | `19.4 GiB` mlocked PLE table + `6.3 GiB` INT8 cold experts + runtime |
| **Mistral 5 Nano `IQ3_S`** | **16 GB** *(15.27 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.80 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max configured)* | `37.2 GiB` GGUF mmap + `22.6 GiB` prewarmed sidecar + snapshots (`0.8 / 1.3 / ≤10 GiB`) |
| **Mistral 5 Nano `IQ3_XXS`** | **16 GB** *(15.26 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.79 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max configured)* | `34.5 GiB` GGUF mmap + `22.6 GiB` prewarmed sidecar + snapshots (`0.8 / 1.3 / ≤10 GiB`) |
| **Muse Glimmer 1.5 30B `IQ3_XXS`** | **16 GB** *(11.16 GiB prefill · 13.92 GiB DFlash-2+Suffix decode)* / **8 GB** min *(16 GB rec)* | **16 GB** *(11.57 GiB prefill · 14.33 GiB decode)* / **8 GB** min *(16 GB rec)* | — | **16 GB** *(12.41 GiB prefill · 15.18 GiB decode)* / **8 GB** min *(16 GB rec)* | `2.69 GB` host-mmap `token_embd` + `0.21 GB` DFlash selector codebooks (+ `2.06 GB` host-mmap `mmproj` when vision on; 0 MiB idle vision VRAM) |

*VRAM figures in parentheses are exact measured `gpu_max_vram_mib` on the reference 16 GB RTX A5000 Laptop (`sm_86`) with full vision projectors and drafters loaded.*

### Disk & software stack

| | Qwen4 `Q3_K` | Qwen4 `EXL3` 4.17bpw | Mistral 5 `IQ3_S` | Mistral 5 `IQ3_XXS` | Muse Glimmer 1.5 `IQ3_XXS` |
|---|---|---|---|---|---|
| **Disk (incl. aux)** | ~40 GB | ~42 GB | ~70 GB | ~67 GB | ~17 GB |
| **CPU SIMD** | AVX-512 VNNI optimal; AVX2+FMA+F16C and scalar fallbacks built in | same | same | same | same |
| **OS / toolchain** | Linux x86-64 (Ubuntu 24.04 reference) · CUDA 12.8+/13.x · CMake ≥ 3.24 · Ninja · C++20 GCC/Clang | same | same | same | same |
| **Runtime helpers** | `curl` or `python3` for launcher health; Python 3.10+ for the Pomelo dashboard (stdlib only); Hugging Face CLI (`hf`) for downloads | same | same | same | same |

Notes: the default build targets `sm_86`; pass `CITRUS_CUDA_ARCHS="80;86;89;90;120"` for a multi-architecture fatbin. Hopper (`sm_90`) and Blackwell (`sm_120`) are build-supported but untested; 8–12 GB GPUs are not primary targets. The reference build/benchmark machine is an RTX A5000 Laptop 16 GB with a Xeon W-11955M and 128 GB DDR4-3200.

---

## Benchmarks — v1.1 (Tracks 1–3, locked 16 GB Ampere profile)

> **Paired thermal-locked laptop profile.** NVIDIA RTX A5000 Laptop 16 GB (`sm_86`, 48 SMs), GPU capped at **1,335 MHz / 115 W**; Intel Xeon W-11955M (8C/16T, AVX-512 VNNI) at **64% performance cap** with RAPL **45 / 65 W**; Ubuntu 24.04, CUDA 12.8 runtime / 13.x driver, 128 GB DDR4-3200. Every cell is freshly measured with greedy decoding (`temperature=0`, `top_p=1`, streaming chat), `cached=0` verified on every task, batch 1, 0.5 s CPU/GPU/NVML telemetry, 12 s cooldown between engines. **Peak CPU stayed ≤ 87 °C across all four CitrusMaxima benchmark curves**; the CPU ≥ 91 °C-for-2 s abort never fired and the GPU SM clock never exceeded 1,335 MHz.
>
> Full tables, exact CLI commands for all 17 engine configs, per-task TTFT/thermals, provenance and caveats: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md#7-reproducing-measurements)** · **[docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md)**.
>
> **v1.1 benchmark suite (Tracks 1–3):** Track 1 (Qwen4-35B-A3B) and Track 2 (Mistral 5 Nano) rows are the locked Wave 6B / 7A / 7B measurements; Track 3 (**Muse Glimmer 1.5 30B `IQ3_XXS`**, graduated v1.1 / M7, M8 live-session pack `0.1.0-m8`) rows are locked M7 / M8 measurements under the same profile. Track 3 is reported in its own section below with two published charts, a measured **`llama.cpp b13735`** baseline across 4K–128K (fp16/q8_0/q4_0 KV, plain + DFlash-2), and the M8 stochastic DFlash + incremental prefix-reuse tables (§8.12).

<details>
<summary><strong>Benchmark fairness &amp; disclosure notes (setup symmetry + cross-engine nuances)</strong></summary>

- **Vision loaded on CitrusMaxima, disabled on other engines:** CitrusMaxima kept full vision projectors loaded (`903 MB` Qwen4 BF16 `mmproj`; `1.83 GB` Mistral 5 Pixtral Q8_0 `mmproj`), while Seppia and Basalt-Ampere ran `--no-vision` on Track 1 and llama.cpp / NInfer-all / QEngine ran text-only.
- **Larger allocated context pools:** CitrusMaxima initialized **262K** (`Q3_K`) and **204.8K** (`M5`) upfront on 16 GB VRAM, while Seppia, llama.cpp, QEngine, and NInfer-all allocated **131K** (and Strata sized `--max-context` tightly per task).
- **Best verified flags per engine:** Every baseline engine ran its fastest working public setup (Seppia DFlash2 + `kv=seal2` / MTP; Basalt DFlash2 + `kv=int8`/`fp8`; NInfer `MTP-2 + lookup-8 + FP8 KV + chunk 4096`; QEngine `plain`/`MTP`/`DFlash2`; Strata native `.pack` + `--spec 4`; llama.cpp `-fa on --moe-cache-fit` + `q8_0` KV, plain on M5 after verifying llama.cpp MTP was slower).
- **Disclosed nuances:** Engines that don't load GGUF use their own checkpoints (`QEngine A-KF 4.13 bpw` / `MXFP4`, `NInfer MXFP4 4.25 bpw`, `Strata UD-Q4_K_XL 5.51 bpw`, `CitrusMaxima EXL3 4.17 bpw`) — exact `bpw` and versions appear on every chart and table. Basalt-Ampere `.basalt` packs were converted from the identical `Q3_K` / `IQ3_S` GGUFs (Track 2 converted MTP accepted `0%` drafts, so plain `--spec 0` ran). KV compression (`k6v4rot` / `k8v4rot` vs `seal2` / `int8` / `fp8` / `q8_0`), lossless suffix lookup (0 hits on Q3_K 32K–128K), and Track 2 template token-count deltas (`4,111 vs 4,261`) are all disclosed verbatim in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [RELEASE_NOTES_v1.0.md](RELEASE_NOTES_v1.0.md) and [RELEASE_NOTES_v1.1.md](RELEASE_NOTES_v1.1.md).

</details>

### Headline results on 16 GB

| Checkpoint | Context | Prefill tok/s | Decode tok/s | Upstream retention (publisher card) | CitrusMaxima measured gate |
|---|---:|---|---|---|---|
| **Qwen4 `Q3_K`** (`3.70 bpw`) | 262,144 | **2,779.3** @4K · **2,791.5** @64K · **2,736.2** @128K · **2,494.9** @256K | **155.3** @4K · **167.0** @16K · **166.2** @128K · **120.0** @256K · **239.2** `code512` | **99.8%** 4-bench avg vs BF16 ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)) | PPL **2.909755** (≤ 2.9112) · `det_2x=True` · 0 spills |
| **Qwen4 `EXL3`** (`4.17 bpw`) | 131,072 | **2,203.1** @4K · **2,085.4** @64K · **1,956.0** @128K | **138.3** @4K · **104.0** @64K · **120.7** @128K · **221.7** `code512` | **KLD 0.0471** · PPL `1.4637` vs BF16 `1.43985` ([turboderp](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)) | PPL **2.910977** (≤ 2.9196) · `det_2x=True` · 0 spills |
| **Mistral 5 `IQ3_S`** (`3.36 bpw`) | 204,800 | **2,368.0** @64K · **2,248.0** @128K · **2,046.5** @200K | **76.8** @4K · **72.2** @64K · **70.4** @128K · **67.8** @200K · **107.2** `essay128` | **99.9%** 5-bench avg vs original MXFP4 ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)) | PPL **6.046352** (≤ 6.050) · eval7 **2.832519** · NIAH **9/9** · 0 spills |
| **Mistral 5 `IQ3_XXS`** (`3.11 bpw`) | 204,800 | **2,372.4** @64K · **2,256.6** @128K · **2,062.1** @200K | **91.1** @1K · **73.6** @64K · **67.1** @128K · **63.2** @200K · **107.2** `essay128` | **99.8%** 5-bench avg vs original MXFP4 ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)) | PPL **6.080535** (≤ 6.0806) · 0 spills |
| **Muse Glimmer 1.5 `IQ3_XXS`** (`3.00 bpw`, graduated v1.1) | 262,144 *(default 65,536)* | **1,185.6** @4K · **953.0** @64K · **797.5** @128K · **602.4** @256K | **111.1** @4K code · **111.7** @32K · **101.8** @64K · **35.9** @128K · **27.7** @256K · plain **28.0** @4K | **99.7%** AIME25/GPQA-D/LCB-v6 task avg vs BF16 ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)) | PPL **6.9860** (`fp16`) / **6.9929** (`k8v4rot`) ≤ 7.0091 · teacher **63/63** · NIAH **9/9** · 0 spills |

### Context-window advantage

**256K native context on Qwen4 `Q3_K` and Muse Glimmer 1.5 30B, and 200K on both Mistral 5 checkpoints, on one 16 GB laptop GPU.** In the locked benchmark CitrusMaxima completed the full **261,760-token** Qwen4 prompt (+128 generated), the **261,760-token** Muse Glimmer 1.5 prompt (256K prefill table) and the **200,015-token** Mistral 5 prompt (+128 generated). Most stock engines cap at **≤ 128K** (including `llama.cpp b13735`'s 128K Track 3 baseline); stock Seppia v0.8.5 refuses the Mistral 5 128K prompt outright (`prompt exceeds KV pool capacity after growth refusal`). Basalt-Ampere v0.12.0 also reached 256K/200K using converted `.basalt` packs. Full 256K/200K cells and failures are reported verbatim in the tables below.

---

### Track 1 — Qwen4-35B-A3B

<p align="center">
  <img src="docs/assets/charts/track1_qwen4_decode_ctx.png" alt="Qwen4-35B-A3B decode throughput vs context" width="49%">
  <img src="docs/assets/charts/track1_qwen4_prefill_ctx.png" alt="Qwen4-35B-A3B prefill throughput vs context" width="49%">
</p>

**Engine roster, bpw and maximum context @ 16 GB**

| Engine / version | Checkpoint and bpw accounting | Max context | Drafting / spec config |
|---|---|---:|---|
| **CitrusMaxima v1.0** | GSQ-RCO `Q3_K`, **3.700 bpw** main shard payload (+ shared Q8_0 n-gram/PLE table) | **262,144** | DFlash2 + suffix (`--drafter dflash2+suffix`); hybrid int8 KV `k6v4rot`; expert profile |
| **CitrusMaxima v1.0** | EXL3 `4.17bpw_h5_ng8`, **4.17 bpw** nominal (3 shards + ngram/PLE + mtp4) | **131,072** | DFlash2 + suffix; hybrid int8 KV `k6v4rot`; expert profile; Elastic KV |
| QEngine 2.7.3 (A-KF plain) | A-KF, **4.125 bpw** routed experts (KF4); backbone 5.475 bpw; **6.363 bpw** all files (42.97 GiB; 6.30 loaded) | 131,072 | plain, no drafts |
| QEngine 2.7.3 (A-KF MTP) | same A-KF checkpoint | 131,072 | MTP head drafts |
| QEngine 2.7.3 (A-KF DFlash2) | same A-KF checkpoint | 131,072 | DFlash2 drafter (auto widths) |
| Stock Seppia v0.8.5 | GSQ-RCO `Q3_K`, **3.700 bpw** main payload (+ Q8_0 n-gram/PLE) | 131,072 | DFlash2 drafter; `--quant kv=seal2` |
| Stock Strata 0.1.94 | UD-Q4_K_XL `.pack`, **5.507 bpw** shard-1 payload + PLE shard 4.5 bpw | 131,072 | native pack, MTP spec 4; `--prefill auto` |
| Stock llama.cpp b13735 | GSQ-RCO `Q3_K`, **3.700 bpw** main payload (+ Q8_0 n-gram/PLE) | 131,072 | plain; `-fa on`, KV q8_0, `--moe-cache-fit` |
| Basalt-Ampere v0.12.0 | Q3_K → `.basalt` (source **3.700 bpw** payload; dense/hc rounded to BF16, +20.27 GiB Q8_0 n-gram/PLE) | **262,144** | DFlash2 drafter; `--kv int8` |

*QEngine uses its own 4-bit A-KF checkpoint (no GGUF support); Strata uses its native `.pack` built from UD-Q4_K_XL; Basalt-Ampere loads a `.basalt` converted from the identical Q3_K GGUF shards. Only GSQ-RCO Q3_K rows share identical weights; no cross-quantization claim is made.*

**Decode throughput vs context (tok/s, batch 1, 128 generated tokens)**

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · Q3_K** | **155.3** | **167.0** | **157.2** | 147.7 | **166.2** | **120.0** |
| **CitrusMaxima v1.0 · EXL3** | 138.3 | 137.7 | 120.1 | 104.0 | 120.7 | — |
| QEngine 2.7.3 · A-KF plain | 61.7 | 73.9 | 66.9 | 58.8 | 51.2 | — |
| QEngine 2.7.3 · A-KF MTP | 77.8 | 93.1 | 70.9 | 78.3 | 62.9 | — |
| QEngine 2.7.3 · A-KF DFlash2 | 72.7 | 93.6 | 73.2 | 74.0 | 55.0 | — |
| Stock Seppia v0.8.5 · DFlash2 | 153.4 | 137.3 | 149.0 | **158.5** | 138.3 | — |
| Stock Strata 0.1.94 · UD-Q4_K_XL | 66.6 | 65.7 | 62.6 | 61.0 | 57.8 | — |
| Stock llama.cpp b13735 | 58.9 | 57.0 | 57.5 | 55.5 | 52.5 | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 91.6 | 99.3 | 101.1 | 88.1 | 83.4 | 99.3 |

**Prefill throughput vs context (tok/s, same request as decode)**

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · Q3_K** | 2,779.3 | 2,772.8 | 2,804.9 | 2,791.5 | 2,736.2 | 2,494.9 |
| **CitrusMaxima v1.0 · EXL3** | 2,203.1 | 2,208.1 | 2,154.7 | 2,085.4 | 1,956.0 | — |
| QEngine 2.7.3 · A-KF plain | 3,694.3 | 3,586.9 | 3,488.2 | 3,331.4 | 3,040.9 | — |
| QEngine 2.7.3 · A-KF MTP | 3,606.3 | 3,534.9 | 3,446.6 | 3,300.2 | 3,019.6 | — |
| QEngine 2.7.3 · A-KF DFlash2 | 3,438.7 | 3,373.7 | 3,294.1 | 3,164.6 | 2,904.0 | — |
| Stock Seppia v0.8.5 · DFlash2 | 3,565.2 | 3,566.9 | 2,169.4 | 914.8 | 669.4 | — |
| Stock Strata 0.1.94 · UD-Q4_K_XL | 2,056.1 | 2,208.5 | 1,913.5 | 1,804.1 | 1,645.2 | — |
| Stock llama.cpp b13735 | 1,676.5 | 2,154.9 | 2,161.9 | 2,110.5 | 1,980.8 | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 2,921.5 | 3,373.5 | 3,391.6 | **3,618.5** | **3,593.1** | **3,478.1** |

**Speed retention over context (relative to each engine's own 4K cell)**

| Engine | Decode 64K | Decode 128K | Decode 256K | Prefill 64K | Prefill 128K | Prefill 256K |
|---|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · Q3_K** | 95.1% | 107.0% | **77.3%** | 100.4% | 98.4% | **89.8%** |
| **CitrusMaxima v1.0 · EXL3** | 75.2% | 87.3% | — | 94.7% | 88.8% | — |
| QEngine 2.7.3 · A-KF plain | 95.2% | 83.1% | — | 90.2% | 82.3% | — |
| QEngine 2.7.3 · A-KF MTP | 100.7% | 80.9% | — | 91.5% | 83.7% | — |
| QEngine 2.7.3 · A-KF DFlash2 | 101.7% | 75.7% | — | 92.0% | 84.5% | — |
| Stock Seppia v0.8.5 · DFlash2 | 103.4% | 90.2% | — | 25.7% | 18.8% | — |
| Stock Strata 0.1.94 · UD-Q4_K_XL | 91.7% | 86.8% | — | 87.7% | 80.0% | — |
| Stock llama.cpp b13735 | 94.3% | 89.1% | — | 125.9% | 118.2% | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 96.2% | 91.0% | 108.4% | 123.9% | 123.0% | 119.1% |

**Short/medium workloads — decode and prefill tok/s (`essay512` = 60 prompt / 512 gen; `code512` = 61 / 512)**

| Engine | `essay512` decode | `code512` decode | `essay512` prefill | `code512` prefill |
|---|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · Q3_K** | 122.9 | **239.2** | 759.7 | 776.7 |
| **CitrusMaxima v1.0 · EXL3** | 91.7 | 221.7 | 823.8 | **960.9** |
| QEngine 2.7.3 · A-KF plain | 87.0 | 77.1 | 198.0 | 205.9 |
| QEngine 2.7.3 · A-KF MTP | 98.5 | 107.8 | 196.0 | 207.1 |
| QEngine 2.7.3 · A-KF DFlash2 | 97.9 | 128.5 | 184.4 | 200.4 |
| Stock Seppia v0.8.5 · DFlash2 | **128.1** | 215.3 | 428.0 | 475.7 |
| Stock Strata 0.1.94 · UD-Q4_K_XL | 79.0 | 77.9 | 196.6 | 186.6 |
| Stock llama.cpp b13735 | 62.6 | 62.4 | 105.2 | 112.4 |
| Basalt-Ampere v0.12.0 · `.basalt` | 84.4 | 144.7 | 228.4 | 227.8 |

**Quality gates (final locked builds) & upstream publisher retention**

| Checkpoint | WikiText-2 matched-slice PPL (8×2048, stride 1024) | Gate | Determinism | ptxas spills |
|---|---:|---|---|---|
| **Qwen4 `Q3_K`** | **2.909755** (mean NLL 1.06806885) | ≤ 2.9112 · PASS | `det_2x=True` (essay128, code256, 64K) | 0 B |
| **Qwen4 `EXL3`** | **2.910977** (mean NLL 1.06848867) | ≤ 2.9196 · PASS | `det_2x=True` (essay128, 32K, 64K) | 0 B |

<details>
<summary><strong>Track 1 upstream quantization retention vs BF16 (as published by each checkpoint's original author)</strong></summary>

*Verbatim figures from each upstream publisher's card/docs (fetched 2027-01-01). Evaluation corpora, metrics and reasoning efforts differ across publishers, so these are reported per publisher rather than ranked directly against one another.*

| Checkpoint (`bpw`) | Original publisher | Reported metric vs BF16 | Exact published value |
|---|---|---|---|
| **GSQ-RCO `Q3_K`** (`3.700 bpw` payload / `3.50 bpw` upstream) *(CitrusMaxima, Seppia, llama.cpp; Basalt source)* | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | 4-benchmark task-avg recovery at `xhigh` (AIME25, GPQA-D, LCB v6, DeepSWE 1.1) | **99.8%** (`79.26` vs BF16 `79.44`: `94.33 / 87.37 / 71.62 / 63.7`) |
| **EXL3 `4.17bpw_h5_ng8`** (`4.17 bpw`) *(CitrusMaxima)* | [turboderp](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) | In-domain trace mean KLD & PPL (23.3K in + 60.9K out tokens; `HF BF16: 1.43985`, noise floor `0.02378`) | **KLD 0.0471** · **PPL 1.4637** *(% retention not published)* |
| **QEngine `A-KF`** (`4.125 bpw` routed / `6.363 bpw` all) | [bpx03](https://huggingface.co/bpx03/Qwen4-35B-A3B-KF4-DenseINT8-QEngine) | Next-token KL vs BF16 & top-1 agreement | **KL 0.072** (`0.0717` orig / `0.0771` loop-fix rev) · **top-1 90.0%** *(% retention not published)* |
| **Unsloth `UD-Q4_K_XL`** (`5.507 bpw` shard 1) *(Strata)* | [Unsloth docs](https://unsloth.ai/docs/models/qwen4.md) | 11-set mean KLD, top-1, PPL vs BF16, 4-bench accuracy (GSM8K/MATH-500/CRUXEval-O/MMLU-Pro) | **Mean KLD 0.0375** · **top-1 93.20%** · **PPL +3.49%** · **95.0% vs BF16 95.3%** |

</details>

<details>
<summary><strong>Track 1 caveats & engine notes</strong></summary>

- **QEngine A-KF** is a different checkpoint (`4.125 bpw` routed experts, 42.97 GiB safetensors) with no GGUF support. It leads Track-1 prefill at 4K–32K (3,488.2–3,694.3 tok/s) but is host-bandwidth-bound on decode (51.2–93.6 tok/s).
- **Seppia v0.8.5** leads 64K decode (158.5 tok/s) but its prefill collapses from 3,565.2 tok/s at 4K to 914.8 at 64K and 669.4 at 128K (18.8% of its 4K rate). Stock Seppia rejects the official Qwen4 MTP sidecar; DFlash2 is used.
- **Basalt-Ampere v0.12.0** loads only `.basalt`; its Track-1 pack was converted from the identical Q3_K GGUF shards with `--compat-bf16 --no-vision` and carries the DFlash2 section. The converted mixed-quant pack logs advisory fallback warnings; measured rates are for that converted pack, not the published NVFP4 pack. It is the fastest 64K–256K prefill engine (3,618.5 / 3,593.1 / 3,478.1 tok/s).
- **Strata 0.1.94** is CLI-only (fresh process per task, 10–15 s load included in wall time), uses a different UD-Q4_K_XL `.pack` (5.507 bpw shard 1), and has no 256K task.
- **llama.cpp b13735** (1.2.0-dev, commit `fd36a77cf`) is stock Linux CUDA 12.8 x64 with `-ngl 99 --moe-cache-fit -c 131072 -fa on -ctk q8_0 -ctv q8_0` and `cache_prompt=false`.
- **Qwen4 Q3_K thermal note:** 256K was completed in a fresh cooled session after earlier attempts hit the CPU thermal guard; the reported 256K cell peaked at 87 °C CPU / 76 °C GPU with 2,494.9 tok/s prefill / 120.0 tok/s decode.
- **EXL3 thermal note:** 128K was re-measured in a separate cooled session (`--task-cool`), peaking at 87 °C CPU / 72 °C GPU.

</details>

---

### Track 2 — Mistral 5 Nano / NemoChonk-95B-A7B

<p align="center">
  <img src="docs/assets/charts/track2_m5_decode_ctx.png" alt="Mistral 5 Nano decode throughput vs context" width="49%">
  <img src="docs/assets/charts/track2_m5_prefill_ctx.png" alt="Mistral 5 Nano prefill throughput vs context" width="49%">
</p>

**Engine roster, bpw and maximum context @ 16 GB**

| Engine / version | Checkpoint and bpw accounting | Max context | Drafting / spec config |
|---|---|---:|---|
| **CitrusMaxima v1.0** | GSQ-RCO `IQ3_S`, **3.357 bpw** payload (37.22 GiB + 25.93 GiB aux: sidecar/MTP/Pixtral) | **204,800** | MTP-3 + suffix (`--draft-tokens 3 --draft-p-min 0.5 --gpu-suffix-max 64`); int8 host-down sidecar; KV `k8v4rot` |
| **CitrusMaxima v1.0** | GSQ-RCO `IQ3_XXS`, **3.109 bpw** payload (34.47 GiB + 25.93 GiB aux) | **204,800** | MTP-3 + suffix; shared MXFP4 drafter; KV `k8v4rot` |
| Stock llama.cpp b13735 | GSQ-RCO `IQ3_S`, **3.357 bpw** payload (37.22 GiB) | 131,072 | plain; `-ngl 99 --moe-cache-fit -c 131072 -fa on` |
| Stock Seppia v0.8.5 | GSQ-RCO `IQ3_S`, **3.357 bpw** + MXFP4 MTP sidecar (3.288 GiB) | 131,072 (128K fails) | MTP sidecar (`--drafter mtp`); `seal2` KV |
| Public NInfer-all 2026-12-22.4 | MXFP4, **4.25 bpw** documented effective (different checkpoint; file 56.91 GiB) | 131,072 | MTP-2 + lookup-8; host experts + embeddings; FP8 KV |
| Basalt-Ampere v0.12.0 | IQ3_S → `.basalt`, source **3.357 bpw** payload (40.58 GiB pack) | **262,144** (200K prompt tested) | plain `--spec 0` (pack's converted MTP accepted 0 drafts); FP8 KV |
| QEngine 2.7.3 (MTP-5+lookup) | Official Mistral MXFP4 checkpoint (different; rev `8b1fcd46`): **4.25 bpw** routed experts, **5.056 bpw** overall (58.98 GiB) | 131,072 | `--drafts auto`: MTP up to 5/step + lookup; host-RAM expert tier |
| QEngine 2.7.3 (plain) | same official Mistral MXFP4 checkpoint | 131,072 | plain `--drafts off` |

*NInfer-all MXFP4 and QEngine's official Mistral checkpoint are different quantizations from the GSQ-RCO IQ3_S GGUF and are labeled as such throughout; no cross-quantization claim is made. Basalt-Ampere converts the identical IQ3_S GGUF + MTP sidecar into a `.basalt` pack. GSQ-RCO IQ3_S is identical across CitrusMaxima, Seppia, llama.cpp and the Basalt conversion source.*

**Decode throughput vs context (tok/s, batch 1, 128 generated tokens)**

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · IQ3_S** | 84.9 | 76.8 | 72.5 | **82.6** | 74.2 | 72.2 | **70.4** | **67.8** |
| **CitrusMaxima v1.0 · IQ3_XXS** | **91.1** | **80.6** | **76.8** | 70.3 | **75.2** | **73.6** | 67.1 | 63.2 |
| Stock llama.cpp b13735 · IQ3_S | 37.1 | 35.0 | 37.0 | 35.9 | 35.6 | 36.1 | 32.1 | — |
| Stock Seppia v0.8.5 · IQ3_S (MTP) | 33.1 | 32.7 | 30.3 | 31.8 | 36.2 | 32.3 | fail | — |
| NInfer-all 2026-12-22.4 · MXFP4 | 47.2 | 44.4 | 44.9 | 47.3 | 44.8 | 44.8 | 39.0 | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 67.5 | 67.0 | 66.6 | 65.9 | 65.0 | 63.6 | 62.9 | 61.3 |
| QEngine 2.7.3 · M5 MXFP4 (MTP-5+lookup) | 27.7 | 32.6 | 28.2 | 44.5 | 26.9 | 27.2 | 30.1 | — |
| QEngine 2.7.3 · M5 MXFP4 (plain) | 28.9 | 25.6 | 29.8 | 27.6 | 27.1 | 24.9 | 24.2 | — |

**Prefill throughput vs context (tok/s, same request as decode)**

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · IQ3_S** | 381.3 | 1,186.6 | 1,630.2 | **1,992.3** | 2,178.3 | **2,368.0** | 2,248.0 | **2,046.5** |
| **CitrusMaxima v1.0 · IQ3_XXS** | **402.5** | 1,172.1 | 1,641.4 | **1,999.7** | 2,209.4 | **2,372.4** | 2,256.6 | **2,062.1** |
| Stock llama.cpp b13735 · IQ3_S | 236.4 | 579.8 | 607.6 | 618.2 | 606.0 | 581.9 | 539.5 | — |
| Stock Seppia v0.8.5 · IQ3_S (MTP) | 379.1 | 820.6 | 883.9 | 977.2 | 1,011.7 | 1,054.4 | fail | — |
| NInfer-all 2026-12-22.4 · MXFP4 | 387.2 | **1,208.0** | **2,250.8** | 1,890.5 | **2,213.1** | 2,344.4 | **2,424.7** | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 257.6 | 930.9 | 1,596.7 | 1,878.2 | 1,988.0 | 1,879.9 | 1,962.5 | 1,886.9 |
| QEngine 2.7.3 · M5 MXFP4 (MTP-5+lookup) | 369.5 | 642.0 | 653.9 | 837.2 | 978.3 | 1,082.6 | 1,120.6 | — |
| QEngine 2.7.3 · M5 MXFP4 (plain) | 381.5 | 654.3 | 663.3 | 848.4 | 993.8 | 1,084.5 | 1,121.7 | — |

**Speed retention over context (relative to each engine's own 4K cell)**

| Engine | Decode 64K | Decode 128K | Decode 200K | Prefill 64K | Prefill 128K | Prefill 200K |
|---|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · IQ3_S** | 93.9% | 91.6% | **88.2%** | 199.6% | 189.5% | 172.5% |
| **CitrusMaxima v1.0 · IQ3_XXS** | 91.3% | 83.3% | 78.4% | 202.4% | 192.5% | 175.9% |
| Stock llama.cpp b13735 · IQ3_S | 103.1% | 91.7% | — | 100.4% | 93.1% | — |
| Stock Seppia v0.8.5 · IQ3_S (MTP) | 98.9% | fail | — | 128.5% | fail | — |
| NInfer-all 2026-12-22.4 · MXFP4 | 100.9% | 87.9% | — | 194.1% | 200.7% | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 95.0% | 93.9% | 91.5% | 201.9% | 210.8% | 202.7% |
| QEngine 2.7.3 · M5 MXFP4 (MTP-5+lookup) | 83.5% | 92.3% | — | 168.6% | 174.5% | — |
| QEngine 2.7.3 · M5 MXFP4 (plain) | 97.5% | 94.7% | — | 165.8% | 171.4% | — |

*Track 2 prefill ratios above 100% are expected: long prompts amortize the per-request fixed overhead, so prefill throughput rises from 4K to 64K before declining slightly at 128K/200K.*

**Short/medium workloads — decode and prefill tok/s (`essay128` = 49 prompt / 128 gen; `essay512` = 49 / 512)**

| Engine | `essay128` decode | `essay512` decode | `essay128` prefill | `essay512` prefill |
|---|---:|---:|---:|---:|
| **CitrusMaxima v1.0 · IQ3_S** | **107.2** | **91.2** | 20.9 | 20.8 |
| **CitrusMaxima v1.0 · IQ3_XXS** | **107.2** | 89.9 | 23.3 | 23.3 |
| Stock llama.cpp b13735 · IQ3_S | 38.2 | 40.8 | 32.6 | 33.0 |
| Stock Seppia v0.8.5 · IQ3_S (MTP) | 33.9 | 36.1 | 49.5 | 52.9 |
| NInfer-all 2026-12-22.4 · MXFP4 | 50.6 | 44.6 | 43.5 | 43.0 |
| Basalt-Ampere v0.12.0 · `.basalt` | 67.9 | 68.3 | **334.0** | **333.8** |
| QEngine 2.7.3 · M5 MXFP4 (MTP-5+lookup) | 34.0 | 27.8 | 136.4 | 141.2 |
| QEngine 2.7.3 · M5 MXFP4 (plain) | 27.7 | 30.3 | 139.5 | 145.9 |

**Quality gates (final locked builds, Mistral 5)**

| Gate | Measured | Requirement | Status |
|---|---:|---|---|
| `IQ3_S` WikiText-2 PPL (32×2048) | **6.0463524317** | ≤ 6.050 | PASS |
| `IQ3_S` eval7 PPL | **2.8325186403** | exact match | PASS |
| `IQ3_XXS` WikiText-2 PPL (32×2048) | **6.0805354221** | ≤ 6.0806 | PASS |
| NIAH `k8v4rot` (4K / 64K / 128K × depths 10 / 50 / 90%) | **9/9 PASS** | 9/9 | PASS |
| `m5_prefill_bench --selftest` | 15 checks, 0 failures | PASS | PASS |
| `citrus_m5_sampler_test` | failures = 0 | PASS | PASS |
| ptxas spills (Wave 6B builds) | 0 spill stores / 0 spill loads | 0 B | PASS |

<details>
<summary><strong>Track 2 upstream quantization retention vs original (as published by each checkpoint's original author)</strong></summary>

*Verbatim figures from each upstream publisher's card (fetched 2027-01-01). Mistral's official `NemoChonk-Nano-95B-A7B-Preview` release is natively MXFP4.*

| Checkpoint (`bpw`) | Original publisher | Reported metric vs official release | Exact published value |
|---|---|---|---|
| **GSQ-RCO `IQ3_S`** (`3.357 bpw` payload / `3.25 bpw` upstream) *(CitrusMaxima, Seppia, llama.cpp; Basalt source)* | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 5-benchmark task-avg recovery at `high` (AIME25, GPQA-D, LCB v6, TB 2.1, DeepSWE 1.1) | **99.9%** (`85.76` vs base `85.88`: `92.71 / 89.39 / 89.14 / 87.64 / 69.91`) |
| **GSQ-RCO `IQ3_XXS`** (`3.109 bpw` payload / `3.00 bpw` upstream) *(CitrusMaxima)* | [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) | 5-benchmark task-avg recovery at `high` | **99.8%** (`85.69` vs base `85.88`: `92.08 / 90.91 / 89.90 / 86.52 / 69.03`) |
| **Official `MXFP4`** (`4.25 bpw` routed / `5.056 bpw` overall) *(QEngine)* | [Mistral AI](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | Native release precision (no BF16 comparison published) | **Baseline release (100% reference)** |
| **NInfer-all `MXFP4`** (`4.25 bpw` effective) | [WaveCut / NInfer-all](https://huggingface.co/WaveCut/NemoChonk-Nano-95B-A7B-Preview-MXFP4-NInfer-all) | Bit-preserving repack of official MXFP4 routed experts (no separate quality table published) | **Preserves original MXFP4 codes & E8M0 scales** |

</details>

<details>
<summary><strong>Track 2 caveats & engine notes</strong></summary>

- **Decode leadership:** CitrusMaxima holds the highest measured Track-2 decode at every context — `IQ3_XXS` at 1K, 4K, 8K, 32K and 64K; `IQ3_S` at 16K, 128K and 200K. `IQ3_XXS` is **not** faster than `IQ3_S` at 16K (70.3 vs 82.6), 128K (67.1 vs 70.4) or 200K (63.2 vs 67.8): its lower MXFP4-MTP draft acceptance at long context outweighs its smaller weight footprint (measured in Wave 6B).
- **Prefill vs NInfer:** CitrusMaxima beats Basalt-Ampere prefill at every context 1K–200K, and both checkpoints beat NInfer at 16K and 64K (`IQ3_XXS` also leads at 1K, 402.5 vs 387.2); NInfer-all (4.25 bpw MXFP4, different checkpoint) leads 4K, 8K, 32K and 128K prefill (2,424.7 tok/s at 128K).
- **Seppia v0.8.5** fails the Mistral 5 128K prompt with `engine::Loop::admit_one: prompt exceeds KV pool capacity after growth refusal` (128,133 rendered tokens). At 32K it stopped after 117/128 tokens; decode is computed on that run.
- **Basalt-Ampere M5:** `.basalt` converted from the exact IQ3_S GGUF + MTP sidecar; the converted MTP accepted 0/257 (essay128) and 0/641 (code512) drafts, so plain `--spec 0` was measured. Its default 204,800-token ceiling refused the 200K prompt (209,824 rendered tokens), so `--max-context 262144` was used.
- **QEngine 2.7.3 M5** runs the official Mistral MXFP4 checkpoint (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, rev `8b1fcd46`), not the GSQ-RCO GGUF. On the 16 GB card it keeps 4,106/29,696 routed-expert halves in VRAM with host-RAM centrality and 8 CPU AVX-512 workers, so decode is host-bound. Mistral 5 has no thinking-off mode; short caps can return reasoning-only text with `finish_reason=length`.
- **Prompt token counts** differ slightly by tokenizer/template: at the nominal 4K task, CitrusMaxima/llama.cpp prefill 4,111 tokens while Seppia/NInfer/Basalt/QEngine prefill 4,261; at 128K, 122,014 vs 128,133. Tables compare measured throughput at each engine's own actual token count (full per-engine prompt counts are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md)).

</details>

---

### Track 3 — Muse Glimmer 1.5 30B (`IQ3_XXS`) — graduated v1.1 (M7 final build; M8 live-session pack)

<p align="center">
  <img src="docs/assets/charts/track3_mg_decode_ctx.png" alt="Muse Glimmer 1.5 30B decode throughput vs context" width="49%">
  <img src="docs/assets/charts/track3_mg_prefill_ctx.png" alt="Muse Glimmer 1.5 30B prefill throughput vs context" width="49%">
</p>

**Engine roster, bpw and maximum context @ 16 GB**

| Engine / version | Checkpoint and KV | Max context | Drafting / spec config |
|---|---|---:|---|
| **CitrusMaxima v1.1 (M7/M8)** | GSQ-RCO `IQ3_XXS`, **3.00 bpw**; `k8v4rot` KV; W8A8 G=64 exact prefill | **262,144** (default 65,536) | DFlash-2 (M8 stochastic exact p/q + greedy) + persistent suffix (default on); host-RAM incremental prefix reuse; confidence-gated adaptive verify-T |
| Stock llama.cpp b13735 | identical GSQ-RCO `IQ3_XXS` GGUF; fp16 / q8_0 / q4_0 KV | 128K fits 16 GB | plain; DFlash-2 (`-md dflash-…-Q4_K.gguf --spec-type draft-dflash2 --spec-draft-n-max 15`) |

**Prefill throughput vs context (tok/s, identical WikiText-2 token slices, fresh server per cell)**

| Engine / config | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima v1.1 · W8A8 G=64 · `k8v4rot`** | **1,185.6** | **1,125.7** | **1,059.3** | **953.0** | **797.5** | **602.4** |
| llama.cpp b13735 · plain · fp16 KV | 795.3 | 784.5 | 751.0 | 704.0 | 626.1 | — |
| llama.cpp b13735 · plain · q8_0 KV | 781.3 | 767.7 | 739.9 | 694.8 | 618.1 | — |
| llama.cpp b13735 · plain · q4_0 KV | 784.7 | 768.3 | 741.4 | 695.6 | 618.6 | — |
| llama.cpp b13735 · DFlash-2 · fp16 KV | 773.5 | 764.1 | 737.7 | 691.9 | 616.6 | — |
| llama.cpp b13735 · DFlash-2 · q8_0 KV | 772.8 | 758.6 | 730.8 | 684.1 | 609.2 | — |

*CitrusMaxima prefill peaks (no head SoA): 11,073 / 11,145 / 11,239 / 11,423 / 11,845 / 12,713 MiB at 4K–256K. llama.cpp peak VRAM 4K→128K: plain fp16 10,233→11,969 MiB; plain q8_0 10,167→11,215; plain q4_0 10,129→10,775; DFlash fp16 12,717→14,329; DFlash q8_0 12,653→13,509 MiB.*

**Decode throughput — CitrusMaxima v1.1 locked matrix (tok/s, greedy, gen 256, `k8v4rot`)**

| Mode | 4K prose | 4K code | 32K wt2 | 64K wt2 | 128K wt2 | 256K wt2 |
|---|---:|---:|---:|---:|---:|---:|
| **DFlash-2 + Suffix (std prose/wt2)** | **82.75** | **111.10** | **111.69** | **101.78** | **35.94** | **27.73** |
| **DFlash-2 + Suffix (same-tail code)** | — | 111.10 | **116.78** | **115.83** | **95.27** | **82.82** |
| **Plain `M=1`** | 28.04 | 27.68 | 26.66 | 25.87 | 24.82 | 23.05 |

**Decode throughput — `llama.cpp b13735` baseline (tok/s, greedy, gen 128, identical prompts)**

| Config | 4K wt2 | 16K wt2 | 32K wt2 | 64K wt2 | 128K wt2 | 4K prose / code |
|---|---:|---:|---:|---:|---:|---:|
| plain · fp16 KV | 25.34 | 24.63 | 24.08 | 23.50 | 22.37 | 24.66 / 24.69 |
| plain · q8_0 KV | 23.61 | 22.26 | 20.75 | 18.32 | 14.84 | 23.58 / 23.45 |
| plain · q4_0 KV | 23.60 | 22.25 | 20.78 | 18.33 | 14.81 | 23.57 / 23.52 |
| DFlash-2 · fp16 KV | 29.93 | 35.07 | 27.19 | 32.84 | 29.23 | 59.80 / **151.81** |
| DFlash-2 · q8_0 KV | 34.26 | 35.20 | 25.57 | 31.37 | 25.52 | 59.22 / 135.58 |

**Quality and graduation gates (final M8 clean build; greedy locks unchanged from M7; details in [docs/QUALITY.md](docs/QUALITY.md) / [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §8)**

| Gate | Measured | Requirement / oracle | Status |
|---|---:|---|---|
| WikiText-2 PPL `fp16` / `k8v4rot` (W8A8 G=64) | **6.986003** / **6.992948** | ≤ 7.0091 (oracle `llama.cpp b13735` 6.9891) | PASS |
| Teacher-forced prose128 `fp16` / `k8v4rot` | **63/63** / 62/63 (one uncertain row) | 63/63 (`fp16` protocol) | PASS (documented) |
| Greedy determinism `det_2x` / NIAH `k8v4rot` | **True** / **9/9** | True / 9/9 | PASS |
| MG test suites (loader/s8/dflash/suffix/vision CPU+GPU; all 7 MG targets linked) | **PASS** (15/15 types, 95 checks, 22 checks, 73 checks, 92 checks + GPU) | PASS | PASS |
| Live `:8090` UX E2E (multi-turn, 4 efforts + invalid 400, cancel, stop/max_tokens/include_usage, vision MISS/HIT + `--no-vision`, monitor) | **54/54 checks PASS** | PASS | PASS |
| ptxas spills (final M8 clean build, 7 targets) | **1,542 records — 0 B stack / 0 B spill stores / 0 B spill loads** | 0 B | PASS |
| M8 stochastic DFlash exact sparse `p/q` (T=0.7/1.0, 100k draws) | TVD **0.00516** / **0.00514** | TVD < 0.01 | PASS |
| M8 incremental prefix reuse (host 118 MiB, 0 MiB VRAM) | selftest `partial_swa` logits bit-identical max_abs 0 / tokens equal; `warm` tokens equal; live greedy warm/partial response text byte-identical to cold; 5-turn 18.3–18.9K T=1.0 TTFT 16.68 s → 0.455–0.538 s (34,957–40,705 effective tok/s), idle VRAM constant 14,249 MiB | 0 MiB extra VRAM; bit-identical greedy | PASS |
| 256K fit (16 GB) | plain 13,401 MiB; M=16 verify 13,423 MiB; DFlash-2+Suffix **15,545 MiB (15.18 GiB)** | ≤ 15.6 GiB | PASS |

**Caveats & limitations (measured / open):**
- **llama.cpp DFlash-2 comparison is prompt-dependent:** on the 4K code prompt llama.cpp's DFlash-2 is faster (151.81 vs 111.10 tok/s), while CitrusMaxima leads the 4K prose prompt (82.75 vs 59.80) and every wt2 context 32K–128K (e.g. 128K 35.94 vs 29.23 tok/s fp16 KV); llama.cpp's wt2 draft acceptance is 11–15%.
- **Single-slot host-RAM incremental prefix reuse (M8)** is active (no multi-slot named prefix anchors or disk session snapshots yet); default `max_ctx` is 65,536 (128K/256K measured); 128K wt2 near-tie drift (@125 adaptive verify-T, @185 FP64 RoPE draft change); `k8v4rot` teacher-forced 62/63 at one uncertain row (`fp16` 63/63); `--vision-resident` is a no-op (dynamic streaming always); `max_merged_tokens` 1024 (896×896).
- Commit-path CUDA-graph capture was evaluated and **not shipped** (host enqueue 0.035 ms vs 1.13–1.40 ms GPU streaming per call, far below the 0.4 ms target); the dead M5 Way-2 / M6 fv16 verify headers were removed in M7 (1,758 → 1,542 ptxas records, ptxas compile-time sum −41%).
- Exact Track 3 baseline commands, KV modes, peak VRAM, commit-timing breakdown and E2E details: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §8.10–§8.11; methodology: [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md).

---

## Supported models & downloads

All five checkpoints are downloaded by [`scripts/download_models.sh`](scripts/download_models.sh) (use `--list` for exact repositories, byte sizes and SHA-256, no network). Exact file tables and licenses: **[docs/MODELS.md](docs/MODELS.md)**.

<details>
<summary><strong>Qwen4-35B-A3B — GSQ-RCO Q3_K</strong> · 256K context · 3.700 bpw · recommended Qwen4 default</summary>

- **Base model / tokenizer:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0; bundled tokenizer `bench/tiktoken.model`)
- **Quantized GGUF:** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **Files:** `Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` (16,614,736,160 B) · `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21,760,487,616 B, wired as shard 2 via symlink) · `mmproj-Qwen4-35B-A3B-BF16.gguf` (902,822,048 B, vision)
- **Direct files:** [shard 1](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf) · [Q8_0 n-gram/PLE](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf) · [BF16 mmproj](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf)
- **DFlash2 drafter:** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) — `config.json` (2,072 B) + `model.safetensors` (790,326,352 B) · [direct weights](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/model.safetensors) · [config](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/resolve/main/config.json)

```bash
./scripts/download_models.sh q3k
./scripts/start_citrus_server.sh q3k    # http://127.0.0.1:8088 · qwen4-35b-a3b · 262,144 ctx
```

Disk ≈ 40 GB · served model id `qwen4-35b-a3b` · launcher uses `--hybrid-mode int8 --kv-mode k6v4rot --drafter dflash2+suffix --prefix-anchors 8 --expert-profile configs/expert_freq_balanced.bin --max-seq-len 262144`.
</details>

<details>
<summary><strong>Qwen4-35B-A3B — EXL3 4.17bpw_h5_ng8</strong> · 128K context · 4.17 bpw · native 6-bit vision</summary>

- **Checkpoint:** [turboderp/Qwen4-35B-A3B-exl3 @ `4.17bpw_h5_ng8`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/4.17bpw_h5_ng8)
- **Files:** full snapshot ~41 GB — `model-00001..00003-of-00003.safetensors` (8,261,653,898 / 8,296,307,522 / 3,186,181,240 B), `ngram_embedding.safetensors` (20,800,491,544 B), `mtp4.safetensors` (471,453,567 B), `tiktoken.model` (4,827,458 B), native `model.visual.*` vision weights
- **Direct files (revision `4.17bpw_h5_ng8`):** [shard 1](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/resolve/4.17bpw_h5_ng8/model-00001-of-00003.safetensors) · [shard 2](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/resolve/4.17bpw_h5_ng8/model-00002-of-00003.safetensors) · [shard 3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/resolve/4.17bpw_h5_ng8/model-00003-of-00003.safetensors) · [ngram_embedding](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/resolve/4.17bpw_h5_ng8/ngram_embedding.safetensors) · [mtp4](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/resolve/4.17bpw_h5_ng8/mtp4.safetensors)
- **Shared extras:** DFlash2 drafter + Qwen4 BF16 `mmproj` (fetched by the downloader for consistency)

```bash
./scripts/download_models.sh exl3
./scripts/start_citrus_server.sh exl3   # http://127.0.0.1:8088 · qwen4-35b-a3b-exl3 · 131,072 ctx
```

Disk ≈ 42 GB · served model id `qwen4-35b-a3b-exl3` · launcher uses `--max-seq-len 131072` with the same `k6v4rot` + DFlash2+suffix configuration.
</details>

<details>
<summary><strong>Mistral 5 Nano / NemoChonk-95B-A7B — GSQ-RCO IQ3_S</strong> · 200K context · 3.357 bpw</summary>

- **Base model:** [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
- **Quantized GGUF:** [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
- **Files:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf` (39,965,122,144 B) · `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (3,530,486,464 B, shared) · `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (1,827,190,720 B, shared; BF16 optional 3,375,478,720 B)
- **Direct files:** [IQ3_S GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf) · [MXFP4 MTP](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) · [Pixtral Q8_0 mmproj](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf)
- **Local generated file:** `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.down_sidecar.bin` (~24–26 GB, ~45 s on the reference CPU; generated by `build/m5_host_down_sidecar`)

```bash
./scripts/download_models.sh m5-iq3s m5-extras
./scripts/start_m5_server.sh            # http://127.0.0.1:8080 · nemochonk · 204,800 ctx
```

Disk ≈ 70 GB · served model id `nemochonk` · launcher passes `--max-ctx 204800 --kv-mode k8v4rot --drafter mtp --draft-tokens 3 --draft-p-min 0.5 --gpu-suffix-max 64 --default-max-tokens 16384`, `OMP_NUM_THREADS=8`, `M5_HOST_POOL=0`, `M5_TWO_STREAM=1`.
</details>

<details>
<summary><strong>Mistral 5 Nano / NemoChonk-95B-A7B — GSQ-RCO IQ3_XXS</strong> · 200K context · 3.109 bpw</summary>

- **Quantized GGUF:** [ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) — `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf` (37,009,231,456 B)
- **Direct files:** [IQ3_XXS GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf) · shared [MXFP4 MTP](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf) · shared [Pixtral Q8_0 mmproj](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/resolve/main/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf)
- **Shared extras:** same MXFP4 MTP drafter and Pixtral Q8_0 mmproj as IQ3_S (auto-discovered from `models/nemochonk-iq3s/`); generated host-down sidecar `…-IQ3_XXS.down_sidecar.bin`

```bash
./scripts/download_models.sh m5-iq3xxs m5-extras
M5_QUANT=iq3xxs ./scripts/start_m5_server.sh   # http://127.0.0.1:8080 · nemochonk · 204,800 ctx
```

Disk ≈ 67 GB (shares MTP + Pixtral with IQ3_S) · served model id `nemochonk`.
</details>

<details>
<summary><strong>Muse Glimmer 1.5 30B — GSQ-RCO IQ3_XXS</strong> · 256K measured (65,536 default) · 3.00 bpw · graduated v1.1</summary>

- **Base model:** [meta-models/Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (Apache-2.0)
- **Quantized GGUF:** [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
- **Files:** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` (12,627,774,976 B) · `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (1,883,988,992 B) · optional `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` (2,055,298,080 B, dynamic 0 MiB idle)
- **Direct files:** [IQ3_XXS GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf) · [DFlash-2 Q4_K](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf) · [Q8_0 mmproj](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/resolve/main/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf)

```bash
./scripts/download_models.sh mg mg-vision
./scripts/start_mg_server.sh              # http://127.0.0.1:8090 · muse-glimmer-1.5-30b · 65,536 default ctx
./scripts/start_mg_server.sh --no-vision  # text-only (0 MiB / 0 host RAM vision)
```

Disk ≈ 17 GB · served model id `muse-glimmer-1.5-30b` · launcher passes `--kv-mode k8v4rot --max-ctx 65536`, W8A8 G=64 prefill default, DFlash-2 + suffix auto-discovered (`--no-dflash` / `--no-suffix` disable), optional dynamic Q8_0 `mmproj`, confidence-gated adaptive verify-T default (`--no-adaptive-t` restores fixed T=16). Server build `0.1.0-m8`.
</details>

> **Build first:** `./scripts/build.sh` creates `build/m5_host_down_sidecar`. If it is missing, the downloader warns and the Mistral 5 server falls back to `--no-sidecar` (slower host offload). `download_models.sh all` fetches every bundle once; `HF_TOKEN` and `HF_ENDPOINT` are supported.

---

## API & agent harness compatibility

Both servers are dependency-free OpenAI-compatible HTTP endpoints on `/v1`:

- `POST /v1/chat/completions` (JSON + SSE streaming), `POST /v1/completions`, `GET /v1/models`, `GET /health`, `GET /stats` / `/v1/stats`; Qwen4 also serves Prometheus `GET /metrics`.
- `reasoning_content` thinking tokens, OpenAI `tools` / `tool_choice` calling, strict tool-call parsing, `stop` strings, seed sampling, client-disconnect cancellation, and CORS preflight (`OPTIONS` → 204).
- Vision input via `image_url` (data URIs, server-side local paths, `file://`, raw base64; remote `http(s)` URLs rejected).
- Prefix KV anchors (Qwen4) and prompt-end anchors + host session-snapshot ring (Mistral 5), exact-prefix validated; multimodal requests participate.

| Server | Base URL | Served model IDs | Context | Auth |
|---|---|---|---|---|
| Qwen4 (`citrus_server`) | `http://127.0.0.1:8088/v1` | `qwen4-35b-a3b` (Q3_K), `qwen4-35b-a3b-exl3` (EXL3) | 262,144 / 131,072 | None (loopback default) |
| Mistral 5 (`citrus_m5_server`) | `http://127.0.0.1:8080/v1` | `nemochonk` (IQ3_S / IQ3_XXS) | 204,800 | Optional Bearer `M5_API_KEY`; **required for non-loopback binds** |

<details>
<summary><strong>OpenCode</strong> — ready-to-paste <code>opencode.json</code> provider config</summary>

`provider` entries use `@ai-sdk/openai-compatible`; `attachment: true` + `modalities.input: ["text", "image"]` enables vision.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "citrusmaxima": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "CitrusMaxima Qwen4 (local)",
      "options": { "baseURL": "http://127.0.0.1:8088/v1", "apiKey": "not-needed" },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B GSQ-RCO Q3_K + DFlash2",
          "reasoning": true, "tool_call": true, "attachment": true,
          "limit": { "context": 262144, "input": 229376, "output": 16384 },
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "variants": {
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" }
          }
        },
        "qwen4-35b-a3b-exl3": {
          "name": "Qwen4-35B-A3B EXL3 4.17bpw + DFlash2",
          "reasoning": true, "tool_call": true, "attachment": true,
          "limit": { "context": 131072, "input": 98304, "output": 16384 },
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "variants": {
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" }
          }
        }
      }
    },
    "nemochonk": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "CitrusMaxima Mistral 5 Nano (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "not-needed" },
      "models": {
        "nemochonk": {
          "name": "Mistral 5 Nano / NemoChonk 95B-A7B (IQ3_S, MTP)",
          "reasoning": true, "tool_call": true, "attachment": true,
          "limit": { "context": 204800, "input": 190000, "output": 16384 },
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "variants": {
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "max": { "reasoningEffort": "max" }
          }
        }
      }
    }
  }
}
```

Qwen4 accepts `reasoning_effort` `off|low|high|xhigh`; Mistral 5 accepts `low|high|max` only; Muse Glimmer 1.5 30B (`http://127.0.0.1:8090/v1`, model `muse-glimmer-1.5-30b`) accepts `low|medium|high|xhigh` (default `xhigh`, reasoning rendered as `assistant to=self` and streamed as `reasoning_content`). Keep `limit.output` ≤ 16,384 (reasoning tokens count toward it) and `limit.input` below `limit.context` (Muse Glimmer default context 65,536). For Mistral 5 with `M5_API_KEY` or Muse Glimmer with `MG_API_KEY`, set `apiKey` to that key. Long agent sessions on Mistral 5: `"compaction": { "background": false }` avoids overlapping long prefills.
</details>

<details>
<summary><strong>Claude Code / OpenAI-compatible bridges</strong> — LiteLLM proxy example</summary>

CitrusMaxima exposes the OpenAI Chat Completions API, not the Anthropic `/v1/messages` endpoint. Point Claude Code at an Anthropic↔OpenAI translation proxy (e.g. LiteLLM) that forwards streaming, `tools`/`tool_choice` and `reasoning_content`. This proxy path is standard but not exercised by this repository's test suite; verify against your proxy version.

```yaml
# litellm_config.yaml
model_list:
  - model_name: citrus-qwen4
    litellm_params:
      model: openai/qwen4-35b-a3b
      api_base: http://127.0.0.1:8088/v1
      api_key: not-needed
  - model_name: citrus-mistral5
    litellm_params:
      model: openai/nemochonk
      api_base: http://127.0.0.1:8080/v1
      api_key: not-needed   # or your M5_API_KEY
```

```bash
litellm --config litellm_config.yaml --port 4000
export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
export ANTHROPIC_AUTH_TOKEN=sk-local-proxy
claude
```
</details>

<details>
<summary><strong>Cline / Roo Code (VS Code)</strong> — OpenAI-compatible provider settings</summary>

Choose **OpenAI Compatible** in provider settings:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8088/v1` (Qwen4) or `http://127.0.0.1:8080/v1` (Mistral 5) |
| API Key | `not-needed` (Qwen4) or your `M5_API_KEY` if set (Mistral 5) |
| Model ID | `qwen4-35b-a3b`, `qwen4-35b-a3b-exl3`, or `nemochonk` |
| Context window | `262144` (Q3_K) / `131072` (EXL3) / `204800` (Mistral 5) |
| Max output tokens | `16384` |
| Image support | Enable (Cline: "Supports Images"; Roo Code: model info → Image Support) |
| Streaming | Keep enabled |

Tool calling uses standard OpenAI `tools`/`tool_choice`. If a request is rejected, check `/v1/models` returns the exact model id.
</details>

<details>
<summary><strong>Continue</strong> — OpenAI-compatible <code>config.yaml</code> models</summary>

Add to `~/.continue/config.yaml` (or a workspace config; provider/schema details vary slightly by Continue release — verify on your installed version):

```yaml
name: CitrusMaxima
version: 1.0.0
schema: v1
models:
  - name: Qwen4-35B-A3B Q3_K (local)
    provider: openai
    model: qwen4-35b-a3b
    apiBase: http://127.0.0.1:8088/v1
    apiKey: not-needed
    roles: [chat, edit, apply]
    capabilities: [image_input]
    defaultCompletionOptions:
      contextLength: 262144
      maxTokens: 16384
  - name: Qwen4-35B-A3B EXL3 (local)
    provider: openai
    model: qwen4-35b-a3b-exl3
    apiBase: http://127.0.0.1:8088/v1
    apiKey: not-needed
    roles: [chat, edit, apply]
    capabilities: [image_input]
    defaultCompletionOptions:
      contextLength: 131072
      maxTokens: 16384
  - name: Mistral 5 Nano IQ3_S (local)
    provider: openai
    model: nemochonk
    apiBase: http://127.0.0.1:8080/v1
    apiKey: not-needed   # or your M5_API_KEY
    roles: [chat, edit, apply]
    capabilities: [image_input]
    defaultCompletionOptions:
      contextLength: 204800
      maxTokens: 16384
```
</details>

<details>
<summary><strong>curl / Python OpenAI SDK</strong> — raw requests and vision</summary>

```bash
# Streaming (SSE) with usage accounting
curl -N -sS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Count from 1 to 10."}],
    "max_tokens": 128,
    "stream": true,
    "stream_options": {"include_usage": true},
    "reasoning_effort": "off",
    "temperature": 0
  }'

# Mistral 5 Nano (add Authorization: Bearer $M5_API_KEY when the server was started with a key)
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk",
    "messages": [{"role": "user", "content": "Write a one-line haiku about limes."}],
    "max_tokens": 128,
    "reasoning_effort": "low",
    "temperature": 0
  }'
```

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="not-needed")
resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Explain Elastic KV in two sentences."}],
    max_tokens=256,
    temperature=0,
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)

client_m5 = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key=os.environ.get("M5_API_KEY", "not-needed"),
)
```

Vision: send an `image_url` content part with `data:image/png;base64,...`; see [docs/SETUP.md](docs/SETUP.md) and [docs/API.md](docs/API.md) for complete request/response, `/stats`, `/metrics` and error schemas.
</details>

Full client guides (including Aider and Open WebUI): **[docs/SETUP.md](docs/SETUP.md)** · full HTTP reference: **[docs/API.md](docs/API.md)** · server flags and auth: **[docs/SERVER.md](docs/SERVER.md)**.

---

## Documentation

| Document | What it covers |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | Human + AI-agent setup, model downloads, launchers, Pomelo dashboard, client/harness configs, troubleshooting |
| [docs/BUILDING.md](docs/BUILDING.md) | Build options, CUDA architectures, build outputs, host/GPU tests, zero-spill verification |
| [docs/SERVER.md](docs/SERVER.md) | Server flags, defaults, launchers, env knobs, auth/ports, feature behavior, dashboard, limits |
| [docs/API.md](docs/API.md) | Full HTTP/OpenAI contract, streaming, tools, reasoning, vision, `/stats` and `/metrics` |
| [docs/MODELS.md](docs/MODELS.md) | Exact checkpoint files/sizes/SHA-256, download layout, drafter/projector/sidecar details, licensing |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | v1.1 locked benchmark tables across Tracks 1–3 (Qwen4, Mistral 5, Muse Glimmer 1.5), llama.cpp baseline, charts and E2E |
| [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md) | Profiles, prompt/fairness contract, bpw accounting, baseline versions, provenance rules |
| [docs/QUALITY.md](docs/QUALITY.md) | Final PPL gates, determinism, NIAH, selftests, zero-spill audit, limitations |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine architecture, kernels, memory/Elastic KV, speculative decoding, vision, servers |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Product roadmap: current release status, phased milestones and planned work |
| [AGENTS.md](AGENTS.md) | Contributor & coding-agent contract: build/test commands, acceptance gates, clean-room and hygiene rules |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Contribution rules, PR expectations, clean-room and zero-spill policy |
| [SECURITY.md](SECURITY.md) | Security model, loopback defaults, API keys, private vulnerability reporting |
| [RELEASE_NOTES_v1.1.md](RELEASE_NOTES_v1.1.md) | v1.1 release notes: Muse Glimmer 1.5 30B graduation (M7), M8 live-session pack, dashboard telemetry and Ampere roadmap |
| [RELEASE_NOTES_v1.0.md](RELEASE_NOTES_v1.0.md) | v1.0 release notes with measured results, provenance and known limitations |
| [LICENSE](LICENSE) · [NOTICE](NOTICE) · [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Apache-2.0 license and third-party attributions |

---

## Repository layout

```text
src/                     C++20/CUDA engine: Qwen4 runtime, Mistral 5 (src/m5/), Muse Glimmer 1.5 (src/mg/), kernels, loaders, vision, servers
configs/                 Calibrated expert placement profile (expert_freq_balanced.bin — read-only asset)
bench/                   Unit tests, self-checks, bundled Qwen4 tokenizer and eval sample
scripts/                 Build, model download, server launchers, hygiene checks, smoke test, Track 3 chart generator
tools/                   Pomelo Terminal Cockpit Dashboard v2 + brand-asset generators
docs/                    Setup, architecture, benchmark, quality, model, server and API guides
docs/assets/             Pomelo brand assets, dashboard preview, Track 1/2/3 benchmark charts
CMakeLists.txt           CMake build (CLI, servers, tests)
```

Brand assets (`docs/assets/pomelo.png`, [docs/assets/social_preview.png](docs/assets/social_preview.png), dashboard preview and charts) are reproducible via `python3 tools/make_brand_assets.py --generate` and `python3 tools/citrus_monitor.py`.

---

## Limitations & notes

- **Single-sequence serving:** queueing is single-sequence oriented (`queue.max_queue: 1`); concurrent requests serialize (Mistral 5 uses a fair FIFO admission queue).
- **Mistral 5 quality margins:** `IQ3_S` WikiText-2 PPL `6.046352` sits just below the `6.050` gate (margin 0.0036); `k8v4rot` greedy tokens can drift from an fp16-KV run (top-1 matches, logits max abs 0.308; bit-exactness vs fp16 is not claimed).
- **Mistral 5 quant trade-off:** `IQ3_XXS` is smaller (3.109 bpw) and faster at 1K/4K/8K/32K/64K, but slower than `IQ3_S` at 16K/128K/200K due to lower MTP draft acceptance at long context.
- **Qwen4 EXL3:** max 131,072 context on 16 GB (Q3_K reaches 262,144). EXL3 16K decode measured −1.0% vs the pre-Wave-7B build as a prefill-numerics trajectory shift, while prefill gained +10.6% and 32K/64K/128K decode gained +17.9% / +16.7% / +38.5%.
- **Thermal margin:** 256K Qwen4 and 128K/200K long prefills run near the 88 °C CPU target under the locked 64%/115 W profile; peak recorded 87 °C on the final CitrusMaxima curves. Schedule long-context runs in a cool window and monitor temperatures.
- **Vision cache:** RAM-only, bounded at 16 entries / 256 MiB, not persisted across restarts. Remote `http(s)` image URLs are rejected; use data URIs or local paths.
- **Mistral 5 host-down sidecar:** generated locally (~24–26 GB); without it the launcher warns and runs `--no-sidecar` (slower host offload). Session snapshots default to 8 slots / 10 GiB host RAM; 128 GB RAM recommended at 200K context.
- **Platform scope:** reference and verified on Ampere `sm_86` 16 GB (RTX A5000 Laptop). Hopper (`sm_90`) and Blackwell (`sm_120`) are untested; 8–12 GB cards are not primary targets. 24 GB+ Ampere cards add KV headroom and are not separately benchmarked.
- **API scope:** no Anthropic `/v1/messages` endpoint (Claude Code needs an OpenAI-compatible bridge); Qwen4 has no built-in auth (loopback default); Mistral 5 requires `M5_API_KEY` for non-loopback binds; Muse Glimmer 1.5 requires `MG_API_KEY` for non-loopback binds.
- **Muse Glimmer 1.5 30B (graduated v1.1 / M7; M8 live-session pack, server `0.1.0-m8`):** default `max_ctx` 65,536 (128K/256K measured; 256K DFlash-2+Suffix peak 15,545 MiB / 15.18 GiB); M8 adds exact stochastic DFlash-2 top-16 proposal + sparse `p/q` rejection (`T>0`; `T=0` greedy chain bit-identical, 128/128 oracle 5.2917/12.7000) and single prompt-end host-RAM prefix reuse (`warm`/`partial_swa`/`cold`; 118 MiB host / 0 MiB VRAM; `partial_swa` logits bit-identical max_abs 0, `warm` greedy output tokens bit-identical with final-logit caveat) + persistent order-16 suffix ring; `/stats` reports `temperature/top_p/top_k`, `cached_tokens`, `prefix_hit_pct`, `prefill_mode`, `effective_prefill_tok_s`. Measured 5-turn 18.3–18.9K T=1.0 session TTFT 16.68 s → 0.455–0.538 s (34,957–40,705 effective tok/s); Rank 2 A/B T=1.0 4K prose 20.77→29.95, 4K code 99.08, ~19K chat 26.79→31.42 tok/s (general prose/chat remains below 60 tok/s; no projection claimed). Remaining limits: single-slot host anchor only (no multi-anchor/disk/session snapshot ring), `k8v4rot` teacher-forced 62/63 (`fp16` protocol 63/63), 128K wt2 near-tie drift (@125 adaptive verify-T, @185 FP64 RoPE draft change), M=16 verify vs M=1 decode logits differ by FP reduction order (documented), `--vision-resident` is a no-op (dynamic streaming), `max_merged_tokens` 1024 (896×896), OPT-Tree and fsr UP=2 not implemented. Commit-path CUDA-graph capture was measured and not shipped (host enqueue 0.035 ms vs 1.13–1.40 ms GPU streaming).
- **Strategy coverage:** Qwen4 `Q3_K` uses DFlash2+suffix; native MTP (`--drafter mtp`) is available for EXL3 weights. `configs/expert_freq_balanced.bin` is a calibrated placement asset — keep it read-only.

---

## Acknowledgements

Built from scratch in C++20 and CUDA. Thanks to the open model and tooling communities:

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- [ISTA-DASLab Qwen4 GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and [turboderp Qwen4 EXL3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)
- [RadixArk Qwen4 DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- [Mistral 5 Nano / NemoChonk-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) and [ISTA-DASLab NemoChonk GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and [ISTA-DASLab Muse Glimmer GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)
- [stb_image](https://github.com/nothings/stb) (public domain / MIT) for image decoding

## License

CitrusMaxima engine source code is released under the **Apache License 2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights, tokenizers and third-party components remain under their upstream licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
