<p align="center">
  <img src="docs/assets/pomelo.png" alt="CitrusMaxima pixel-art pomelo emblem" width="96" height="96">
</p>

<h1 align="center">CitrusMaxima — C++20 / CUDA LLM Inference Engine</h1>

<p align="center">
  <strong>From-scratch C++20 + CUDA local LLM inference for Qwen4-35B-A3B (256K context), Mistral 5 Nano 95B-A7B (200K context) and Muse Glimmer 1.5 30B (256K measured) on 16 GB+ NVIDIA Ampere GPUs.</strong><br>
  Tuned &amp; verified on Ampere (<code>sm_86</code>), multi-arch buildable · No PyTorch · No cuBLAS · No Python in the inference path.
</p>

<p align="center">
  <a href="RELEASE_NOTES_v1.1.md"><img alt="Release v1.1" src="https://img.shields.io/badge/release-v1.1-e2ae48?style=flat-square"></a>
  <a href="https://github.com/semcarceri/citrusmaxima/actions/workflows/host-tests.yml"><img alt="Host tests" src="https://github.com/semcarceri/citrusmaxima/actions/workflows/host-tests.yml/badge.svg"></a>
  <a href="docs/BUILDING.md"><img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square"></a>
  <a href="docs/BUILDING.md"><img alt="CUDA 12.8+" src="https://img.shields.io/badge/CUDA-12.8%2B%2F13.x-76B900?style=flat-square"></a>
  <a href="#requirements"><img alt="GPU 16 GB+ sm_86+" src="https://img.shields.io/badge/GPU-16%20GB%2B%20sm__86%2B-3fb950?style=flat-square"></a>
  <a href="docs/QUALITY.md"><img alt="Zero-spill kernels" src="https://img.shields.io/badge/ptxas-spills%200%20B-1F6FEB?style=flat-square"></a>
  <a href="docs/ROADMAP.md"><img alt="Roadmap" src="https://img.shields.io/badge/roadmap-Ampere%20specialist-58a6ff?style=flat-square"></a>
  <a href="LICENSE"><img alt="License Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square"></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> · <a href="#results">Results</a> · <a href="#requirements">Requirements</a> · <a href="#models">Models</a> · <a href="#api">API</a> · <a href="#docs">Docs</a>
</p>

| Model (16 GB GPU) | Max context | Decode @64K | Prefill @64K |
|---|---:|---:|---:|
| Qwen4-35B-A3B `Q3_K` | 256K | 159 tok/s | 2,860 tok/s |
| Mistral 5 Nano `IQ3_S` | 200K | 72 tok/s | 2,368 tok/s |
| Muse Glimmer 1.5 30B `IQ3_XXS` | 256K *(64K def)* | 102 tok/s | 953 tok/s |

*Locked 16 GB RTX A5000 Laptop `sm_86`, 1,335 MHz / 115 W, greedy `temperature=0`, `cached=0` — see [Results](#results) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).*

<p align="center">
  <img src="docs/assets/dashboard_v2_overview.png" alt="Pomelo Terminal Cockpit Dashboard v2 — live Overview view" width="880">
</p>

<p align="center"><sub>Pomelo Terminal Cockpit Dashboard v2 — live telemetry, hot-expert residency and request flow, bundled as <code>tools/citrus_monitor.py</code> (stdlib-only).</sub></p>

## Why CitrusMaxima

- **Three specialized engines, five checkpoints.** Qwen4-35B-A3B (`Q3_K`, EXL3 `4.17bpw_h5_ng8`), Mistral 5 Nano 95B-A7B (`IQ3_S`, `IQ3_XXS`) and Muse Glimmer 1.5 30B (`IQ3_XXS`, graduated v1.1) — text + multimodal vision on one OpenAI-compatible stack.
- **Native long context on 16 GB.** 262,144 on Qwen4 `Q3_K` and Muse Glimmer 1.5 30B (65,536 default, 256K measured), 204,800 on Mistral 5, 131,072 on Qwen4 `EXL3` — via CUDA VMM Elastic KV, rotated compressed KV (`k6v4rot` / `k8v4rot`) and host-down expert tiers.
- **v1.1 live-session & speculative features.** Exact sparse `p/q` stochastic DFlash-2 plus greedy DFlash-2 / MTP-3 / persistent order-16 suffix drafting; zero-extra-VRAM host-RAM prefix reuse (35–40.7K effective tok/s multi-turn TTFT); dynamic 0-MiB-idle vision; live Pomelo TUI dashboard.
- **Engine-built, measured, zero-spill.** Original GGUF/EXL3 loaders and CUDA kernels (GDN/QSA/MoE/dense SWA-global/vision), W8A8 coarse-group INT8-TC prefill, built-in HTTP servers, and 0 B ptxas spill stores/loads in final `sm_86` builds.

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
./scripts/download_models.sh mg mg-vision                  # Muse Glimmer 1.5 30B IQ3_XXS + DFlash-2 + Q8_0 vision (~17 GB)
./scripts/start_mg_server.sh                               # http://127.0.0.1:8090 · served id: muse-glimmer-1.5-30b
```

All server launchers bind loopback `127.0.0.1` by default, wait for `/health`, and auto-attach the **Pomelo TUI dashboard** on interactive TTYs (press `q` to detach; `--no-dashboard` or `CITRUS_NO_DASHBOARD=1` disables it). Build **before** downloading so `build/m5_host_down_sidecar` exists and the Mistral 5 host-down sidecar is generated automatically. Full setup, agent automation contract, dashboard keys and client configs: **[docs/SETUP.md](docs/SETUP.md)**.

## Results

Locked paired profile: RTX A5000 Laptop 16 GB (`sm_86`), GPU 1,335 MHz / 115 W, CPU 64% (RAPL 45/65 W), greedy `temperature=0`, `cached=0` verified on every task. Full tables, 17 engine commands and thermals live in [docs/BENCHMARKS.md](docs/BENCHMARKS.md) and [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md).

<details>
<summary><strong>Benchmark fairness &amp; disclosure notes</strong></summary>

- **Vision loaded on CitrusMaxima, disabled elsewhere:** CitrusMaxima kept full vision projectors loaded (`903 MB` Qwen4 BF16 `mmproj`; `1.83 GB` Mistral 5 Pixtral Q8_0 `mmproj`); Seppia and Basalt-Ampere ran `--no-vision` on Track 1, and llama.cpp / NInfer-all / QEngine ran text-only.
- **Larger allocated context pools:** CitrusMaxima initialized 262K (`Q3_K`) and 204.8K (`M5`) upfront on 16 GB VRAM; Seppia, llama.cpp, QEngine and NInfer-all allocated 131K (Strata sized `--max-context` tightly per task).
- **Best verified flags per engine:** Seppia DFlash2 + `kv=seal2` / MTP; Basalt DFlash2 + `kv=int8`/`fp8`; NInfer `MTP-2 + lookup-8 + FP8 KV + chunk 4096`; QEngine `plain`/`MTP`/`DFlash2`; Strata native `.pack` + `--spec 4`; llama.cpp `-fa on --moe-cache-fit` + `q8_0` KV, plain on M5 after verifying MTP was slower.
- **Different checkpoints are labeled:** QEngine A-KF 4.13 bpw / MXFP4, NInfer MXFP4 4.25 bpw, Strata UD-Q4_K_XL 5.51 bpw and CitrusMaxima EXL3 4.17 bpw use their own checkpoints; Basalt-Ampere `.basalt` packs were converted from the identical `Q3_K` / `IQ3_S` GGUFs (Track 2 converted MTP accepted 0% drafts, so plain `--spec 0` ran). Full KV modes, template token-count deltas and provenance: [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md), [RELEASE_NOTES_v1.1.md](RELEASE_NOTES_v1.1.md).

</details>

### Track 1 — Qwen4-35B-A3B

<p align="center">
  <img src="docs/assets/charts/track1_qwen4_decode_ctx.png" alt="Qwen4-35B-A3B decode throughput vs context" width="760">
</p>

**Decode vs context (tok/s, batch 1, 128 generated tokens)**

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima v1.1 · Q3_K | **167.8** | **179.9** | **170.1** | **159.1** | **179.2** | **150.2** |
| CitrusMaxima v1.0 · EXL3 | 138.3 | 137.7 | 120.1 | 104.0 | 120.7 | — |
| Stock Seppia v0.8.5 · DFlash2 | 153.4 | 137.3 | 149.0 | 158.5 | 138.3 | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 91.6 | 99.3 | 101.1 | 88.1 | 83.4 | 99.3 |
| QEngine 2.7.3 · A-KF best (MTP/DFlash2) | 77.8 | 93.6 | 73.2 | 78.3 | 62.9 | — |
| Stock llama.cpp b13735 | 58.9 | 57.0 | 57.5 | 55.5 | 52.5 | — |

*Q3_K 256K cell: locked CLI run (server 256K run peaked at 91.0 °C ThermalGuard: 2,527.3 / 137.7 tok/s).*

**Prefill vs context (tok/s, same request as decode)**

| Engine | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima v1.1 · Q3_K | 2,922.3 | 2,908.0 | 2,880.3 | 2,860.3 | 2,794.9 | 2,532.5 |
| CitrusMaxima v1.0 · EXL3 | 2,203.1 | 2,208.1 | 2,154.7 | 2,085.4 | 1,956.0 | — |
| Stock Seppia v0.8.5 · DFlash2 | 3,565.2 | 3,566.9 | 2,169.4 | 914.8 | 669.4 | — |
| Basalt-Ampere v0.12.0 · `.basalt` | 2,921.5 | 3,373.5 | 3,391.6 | **3,618.5** | **3,593.1** | **3,478.1** |
| QEngine 2.7.3 · A-KF plain | **3,694.3** | **3,586.9** | **3,488.2** | 3,331.4 | 3,040.9 | — |
| Stock llama.cpp b13735 | 1,676.5 | 2,154.9 | 2,161.9 | 2,110.5 | 1,980.8 | — |

<details>
<summary><strong>Track 1 — prefill chart, roster, short workloads &amp; caveats</strong></summary>

<p align="center">
  <img src="docs/assets/charts/track1_qwen4_prefill_ctx.png" alt="Qwen4-35B-A3B prefill throughput vs context" width="760">
</p>

**Roster &amp; short workloads @ 16 GB:** CitrusMaxima v1.1 `Q3_K` (Wave 8, 262,144 ctx, DFlash2+suffix, `k6v4rot`) / v1.0 `EXL3` (131,072 ctx, DFlash2+suffix, `k6v4rot`); QEngine 2.7.3 A-KF (131,072, own 4.125 bpw-routed checkpoint); Seppia v0.8.5 (131,072, DFlash2, `kv=seal2`); Strata 0.1.94 (131,072, UD-Q4_K_XL `.pack`, spec 4); Basalt-Ampere v0.12.0 (262,144, converted `.basalt`, DFlash2, `kv=int8`); llama.cpp b13735 (131,072, plain, `q8_0` KV). `essay512` / `code512` decode: 132.6 / 257.8 Q3_K, 91.7 / 221.7 EXL3; Q3_K leads short decode (`essay128` 136.1, `essay512` 132.6, `code512` 257.8), EXL3 leads both short prefill cells (823.8 / 960.9).

- **QEngine A-KF** leads 4K–32K prefill (3,694.3 / 3,586.9 / 3,488.2) but is host-bound on decode (51.2–93.6); **Basalt-Ampere** leads 64K–256K prefill (3,618.5 / 3,593.1 / 3,478.1) on the converted pack (Q3_K edges Basalt at 4K: 2,922.3 vs 2,921.5).
- **CitrusMaxima v1.1 Q3_K** leads decode at every context 4K–256K (167.8 / 179.9 / 170.1 / 159.1 / 179.2 / 150.2 tok/s; 64K beats Seppia 158.5), while Seppia prefill collapses from 3,565.2 at 4K to 669.4 at 128K. Q3_K 256K cell is the locked CLI run (150.19 / 2,532.5 tok/s); the locked server 256K run peaked at 91.0 °C ThermalGuard (2,527.3 / 137.7 tok/s). Full retention, thermals and engine notes: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §2–§6.

</details>

### Track 2 — Mistral 5 Nano 95B-A7B

<p align="center">
  <img src="docs/assets/charts/track2_m5_decode_ctx.png" alt="Mistral 5 Nano decode throughput vs context" width="760">
</p>

**Decode vs context (tok/s, batch 1, 128 generated tokens)**

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CitrusMaxima v1.0 · IQ3_S | 84.9 | 76.8 | 72.5 | **82.6** | 74.2 | 72.2 | **70.4** | **67.8** |
| CitrusMaxima v1.0 · IQ3_XXS | **91.1** | **80.6** | **76.8** | 70.3 | **75.2** | **73.6** | 67.1 | 63.2 |
| Basalt-Ampere v0.12.0 · `.basalt` | 67.5 | 67.0 | 66.6 | 65.9 | 65.0 | 63.6 | 62.9 | 61.3 |
| Public NInfer-all · MXFP4 | 47.2 | 44.4 | 44.9 | 47.3 | 44.8 | 44.8 | 39.0 | — |
| Stock Seppia v0.8.5 · MTP | 33.1 | 32.7 | 30.3 | 31.8 | 36.2 | 32.3 | fail | — |
| Stock llama.cpp b13735 | 37.1 | 35.0 | 37.0 | 35.9 | 35.6 | 36.1 | 32.1 | — |

**Prefill vs context (tok/s, same request as decode)**

| Engine | 1K | 4K | 8K | 16K | 32K | 64K | 128K | 200K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CitrusMaxima v1.0 · IQ3_S | 381.3 | 1,186.6 | 1,630.2 | 1,992.3 | 2,178.3 | 2,368.0 | 2,248.0 | 2,046.5 |
| CitrusMaxima v1.0 · IQ3_XXS | **402.5** | 1,172.1 | 1,641.4 | **1,999.7** | 2,209.4 | **2,372.4** | 2,256.6 | **2,062.1** |
| Basalt-Ampere v0.12.0 · `.basalt` | 257.6 | 930.9 | 1,596.7 | 1,878.2 | 1,988.0 | 1,879.9 | 1,962.5 | 1,886.9 |
| Public NInfer-all · MXFP4 | 387.2 | **1,208.0** | **2,250.8** | 1,890.5 | **2,213.1** | 2,344.4 | **2,424.7** | — |
| Stock Seppia v0.8.5 · MTP | 379.1 | 820.6 | 883.9 | 977.2 | 1,011.7 | 1,054.4 | fail | — |
| Stock llama.cpp b13735 | 236.4 | 579.8 | 607.6 | 618.2 | 606.0 | 581.9 | 539.5 | — |

<details>
<summary><strong>Track 2 — prefill chart, roster, short workloads &amp; caveats</strong></summary>

<p align="center">
  <img src="docs/assets/charts/track2_m5_prefill_ctx.png" alt="Mistral 5 Nano prefill throughput vs context" width="760">
</p>

**Roster &amp; short workloads @ 16 GB:** CitrusMaxima v1.0 `IQ3_S` / `IQ3_XXS` (204,800 ctx, MTP-3 + suffix, int8 host-down sidecar, `k8v4rot`); llama.cpp b13735 (131,072, plain); Seppia v0.8.5 (131,072, MTP sidecar; 128K prompt fails); NInfer-all MXFP4 (131,072, 4.25 bpw checkpoint, MTP-2 + lookup-8, FP8 KV); Basalt-Ampere v0.12.0 (262,144, converted `.basalt`, plain, FP8 KV); QEngine 2.7.3 (131,072, official Mistral MXFP4, plain / MTP-5 + lookup). `essay128` / `essay512` decode: 107.2 / 91.2 IQ3_S, 107.2 / 89.9 IQ3_XXS; short prefill leader is Basalt-Ampere at 334.0 / 333.8.

- **Decode &amp; prefill:** CitrusMaxima leads decode at every context (`IQ3_XXS` 1K/4K/8K/32K/64K; `IQ3_S` 16K/128K/200K, as XXS's lower long-context MTP acceptance outweighs smaller weights); NInfer-all MXFP4 leads prefill 4K/8K/32K/128K, while CitrusMaxima beats it at 16K and 64K (no NInfer 200K cell).
- **Caveats:** Seppia v0.8.5 fails the 128K prompt (`prompt exceeds KV pool capacity after growth refusal`); Basalt's converted MTP accepted 0 drafts (plain `--spec 0`); prompt token counts differ by tokenizer/template (4,111 vs 4,261 at nominal 4K). Full retention, tables and notes: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §2–§6.

</details>

### Track 3 — Muse Glimmer 1.5 30B (`IQ3_XXS`, graduated v1.1)

<p align="center">
  <img src="docs/assets/charts/track3_mg_decode_ctx.png" alt="Muse Glimmer 1.5 30B decode throughput vs context" width="760">
</p>

**Decode vs context (tok/s, greedy, gen 256 CitrusMaxima / 128 llama.cpp)**

| Engine / config | 4K prose | 4K code | 32K wt2 | 64K wt2 | 128K wt2 | 256K wt2 |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima v1.1 · DFlash-2+Suffix | **82.75** | 111.10 | **111.69** | **101.78** | **35.94** | **27.73** |
| CitrusMaxima v1.1 · plain `M=1` | 28.04 | 27.68 | 26.66 | 25.87 | 24.82 | 23.05 |
| llama.cpp b13735 · plain fp16 KV | 24.66 | 24.69 | 24.08 | 23.50 | 22.37 | — |
| llama.cpp b13735 · plain q8_0 KV | 23.58 | 23.45 | 20.75 | 18.32 | 14.84 | — |
| llama.cpp b13735 · plain q4_0 KV | 23.57 | 23.52 | 20.78 | 18.33 | 14.81 | — |
| llama.cpp b13735 · DFlash-2 fp16 KV | 59.80 | **151.81** | 27.19 | 32.84 | 29.23 | — |
| llama.cpp b13735 · DFlash-2 q8_0 KV | 59.22 | 135.58 | 25.57 | 31.37 | 25.52 | — |

**Prefill vs context (tok/s, identical WikiText-2 token slices)**

| Engine / config | 4K | 16K | 32K | 64K | 128K | 256K |
|---|---:|---:|---:|---:|---:|---:|
| CitrusMaxima v1.1 · W8A8 G=64 · `k8v4rot` | **1,185.6** | **1,125.7** | **1,059.3** | **953.0** | **797.5** | **602.4** |
| llama.cpp b13735 · plain fp16 KV | 795.3 | 784.5 | 751.0 | 704.0 | 626.1 | — |
| llama.cpp b13735 · plain q8_0 KV | 781.3 | 767.7 | 739.9 | 694.8 | 618.1 | — |
| llama.cpp b13735 · plain q4_0 KV | 784.7 | 768.3 | 741.4 | 695.6 | 618.6 | — |
| llama.cpp b13735 · DFlash-2 fp16 KV | 773.5 | 764.1 | 737.7 | 691.9 | 616.6 | — |
| llama.cpp b13735 · DFlash-2 q8_0 KV | 772.8 | 758.6 | 730.8 | 684.1 | 609.2 | — |

**M8 live-session callout:** host-RAM incremental prefix reuse (118 MiB host / 0 MiB extra VRAM) cuts 5-turn 18.3–18.9K `T=1.0` TTFT from 16.68 s (cold) to 0.455–0.538 s (`34,957–40,705` effective tok/s), with greedy output byte-identical. Exact sparse `p/q` stochastic DFlash-2 lifts 4K prose `T=1.0` from 20.77 → 29.95 tok/s and `T=0.7` from 20.78 → 35.71 tok/s; full table: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §8.12.

<details>
<summary><strong>Track 3 — prefill chart, same-tail code decode, roster &amp; caveats</strong></summary>

<p align="center">
  <img src="docs/assets/charts/track3_mg_prefill_ctx.png" alt="Muse Glimmer 1.5 30B prefill throughput vs context" width="760">
</p>

**Same-tail code decode (DFlash-2+Suffix, tok/s):** 111.10 @4K · 116.78 @32K · 115.83 @64K · 95.27 @128K · 82.82 @256K. **Roster @ 16 GB:** CitrusMaxima v1.1 (M7/M8) `IQ3_XXS`, 3.00 bpw, `k8v4rot`, W8A8 G=64 exact prefill, 262,144 ctx (65,536 default), DFlash-2 + suffix + incremental prefix reuse; llama.cpp b13735 on the identical GGUF (128K fits 16 GB, fp16/q8_0/q4_0 KV, plain and DFlash-2).

- **llama.cpp DFlash-2 is prompt-dependent:** faster on the 4K code prompt (151.81 vs 111.10 tok/s), while CitrusMaxima leads 4K prose (82.75 vs 59.80) and every wt2 context 32K–128K (e.g. 128K 35.94 vs 29.23 tok/s fp16 KV); llama.cpp wt2 draft acceptance is 11–15%.
- **Measured limits &amp; references:** single prompt-end host-RAM anchor (no multi-anchor/disk/session ring); 128K wt2 near-tie drift (@125 adaptive verify-T, @185 FP64 RoPE draft); `k8v4rot` teacher 62/63 (`fp16` 63/63); baseline commands, KV modes, peak VRAM, commit timing and E2E: [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §8.10–§8.12.

</details>

<details>
<summary><strong>Quality gates &amp; upstream retention</strong></summary>

**Quality gates (final locked builds; full audit in [docs/QUALITY.md](docs/QUALITY.md))**

| Checkpoint / gate | Measured | Requirement | Status |
|---|---|---|---|
| Qwen4 `Q3_K` / `EXL3` WikiText-2 PPL (8×2048, stride 1024) | 2.909755 / 2.910977 | ≤ 2.9112 / ≤ 2.9196 | PASS |
| Mistral 5 `IQ3_S` / `IQ3_XXS` WikiText-2 PPL (32×2048) | 6.046352 / 6.080535 | ≤ 6.050 / ≤ 6.0806 | PASS |
| Mistral 5 `IQ3_S` eval7 · NIAH `k8v4rot` · selftest · sampler | 2.832519 · 9/9 · 15/15 · 0 failures | exact · 9/9 · PASS | PASS |
| Muse Glimmer 1.5 `IQ3_XXS` PPL `fp16`/`k8v4rot` · teacher `fp16`/`k8v4rot` | 6.986003 / 6.992948 · 63/63 / 62/63 | ≤ 7.0091 · 63/63 (`fp16` protocol) | PASS (documented) |
| Greedy `det_2x` · NIAH `k8v4rot` · live `:8090` E2E · ptxas spills | True · 9/9 · 54/54 · 0 B stack/stores/loads | True · 9/9 · PASS · 0 B | PASS |

**Upstream quantization retention (as published by each checkpoint author; metrics differ per publisher)**

| Checkpoint (`bpw`) | Publisher | Reported metric vs original | Exact value |
|---|---|---|---|
| Qwen4 GSQ-RCO `Q3_K` (3.700) | ISTA-DASLab | 4-bench task-avg recovery vs BF16 (`xhigh`) | 99.8% (`79.26` vs `79.44`) |
| Qwen4 EXL3 `4.17bpw_h5_ng8` (4.17) | turboderp | In-domain trace mean KLD & PPL | KLD 0.0471 · PPL 1.4637 |
| Qwen4 `A-KF` (4.125 routed / 6.363 all) | bpx03 | Next-token KL vs BF16 & top-1 agreement | KL 0.072 · top-1 90.0% |
| Mistral 5 GSQ-RCO `IQ3_S` / `IQ3_XXS` (3.357 / 3.109) | ISTA-DASLab | 5-bench task-avg recovery vs MXFP4 (`high`) | 99.9% (`85.76` vs `85.88`) / 99.8% (`85.69` vs `85.88`) |
| Muse Glimmer 1.5 GSQ-RCO `IQ3_XXS` (3.00) | ISTA-DASLab | AIME25 / GPQA-D / LCB-v6 task avg vs BF16 | 99.7% |

Full publisher cards, metrics and caveats: [docs/QUALITY.md](docs/QUALITY.md), [docs/MODELS.md](docs/MODELS.md#upstream-quality-retention-vs-original-as-reported-by-each-publisher) and [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

</details>

## Requirements

| Model | GPU VRAM (16 GB ref) | Host RAM (min / rec) | Disk (incl. aux) |
|---|---:|---|---:|
| Qwen4-35B-A3B `Q3_K` | 16 GB (`15.35–15.95 GiB`) | 32 GB / 48–64 GB (`48 GB` min @ 256K) | ~40 GB |
| Qwen4-35B-A3B `EXL3 4.17bpw` | 16 GB (`15.95 GiB`, ≤ 128K); 24 GB+ for 200K+ | 48 GB / 64 GB (`32 GB` w/ `Q4_PLE_MLOCK=0`) | ~42 GB |
| Mistral 5 Nano `IQ3_S` | 16 GB (`15.27–15.80 GiB`) | 64 GB / 96–128 GB (`48 GB` `--no-sidecar`) | ~70 GB |
| Mistral 5 Nano `IQ3_XXS` | 16 GB (`15.26–15.79 GiB`) | 64 GB / 96–128 GB (`48 GB` `--no-sidecar`) | ~67 GB |
| Muse Glimmer 1.5 30B `IQ3_XXS` | 16 GB (`11.16–15.18 GiB`) | 8 GB / 16 GB | ~17 GB |

**Software stack:** Linux x86-64 · CUDA 12.8+/13.x · CMake ≥ 3.24 · Ninja · C++20 (GCC/Clang) · Python 3.10+ stdlib dashboard; default `sm_86`, multi-arch buildable (`CITRUS_CUDA_ARCHS="80;86;89;90;120"`). Reference host: RTX A5000 Laptop 16 GB, Xeon W-11955M, 128 GB DDR4-3200.

<details>
<summary><strong>Per-context VRAM &amp; RAM breakdown (64K–256K)</strong></summary>

| Checkpoint | 64K (VRAM / RAM) | 128K (VRAM / RAM) | 200K (VRAM / RAM) | 256K (VRAM / RAM) | Primary host-RAM consumers |
|---|---|---|---|---|---|
| Qwen4 `Q3_K` | 15.35 GiB / 32 GB min (48 GB rec) | 15.78 GiB / 32 GB min (48 GB rec) | 16 GB / 32 GB min (48–64 GB rec) | 15.95 GiB / 48 GB min (64 GB rec) | 20.3 GiB Q8_0 n-gram/PLE + 8.9 GiB cold pool/runtime |
| Qwen4 `EXL3 4.17bpw` | 15.95 GiB / 48 GB min (32 GB w/ `Q4_PLE_MLOCK=0`, 64 GB rec) | 15.95 GiB / same | 24 GB+ (untested) | 24 GB+ (untested) | 19.4 GiB mlocked PLE + 6.3 GiB INT8 cold experts + runtime |
| Mistral 5 `IQ3_S` | 15.27 GiB / 64 GB min (48 GB `--no-sidecar`, 96 GB rec) | 15.48 GiB / 64 GB min (96–128 GB rec) | 15.80 GiB / 64 GB min (128 GB rec) | — (204.8K max) | 37.2 GiB mmap + 22.6 GiB sidecar + snapshots (≤10 GiB) |
| Mistral 5 `IQ3_XXS` | 15.26 GiB / 64 GB min (48 GB `--no-sidecar`, 96 GB rec) | 15.48 GiB / 64 GB min (96–128 GB rec) | 15.79 GiB / 64 GB min (128 GB rec) | — (204.8K max) | 34.5 GiB mmap + 22.6 GiB sidecar + snapshots (≤10 GiB) |
| Muse Glimmer 1.5 `IQ3_XXS` | 11.16 GiB prefill · 13.92 GiB DFlash+Suffix / 8 GB min (16 GB rec) | 11.57 · 14.33 GiB / 8 GB min | — | 12.41 · 15.18 GiB / 8 GB min | 2.69 GB host-mmap `token_embd` + 0.21 GB DFlash codebooks (+2.06 GB mmap vision; 0 MiB idle VRAM) |

*Measured `gpu_max_vram_mib` on the reference 16 GB RTX A5000 Laptop with full vision projectors and drafters loaded. MoE engines fill available VRAM with hot routed experts; 24 GB+ GPUs automatically gain expert and KV headroom.*

</details>

## Models

| Model | Checkpoint & bpw | Served model id | Max ctx (16 GB) | Vision & drafters | Upstream retention |
|---|---|---|---|---:|---|---|
| Qwen4-35B-A3B | `Q3_K` · 3.700 bpw | `qwen4-35b-a3b` | 262,144 | BF16 mmproj · DFlash2 + suffix | 99.8% 4-bench avg vs BF16 |
| Qwen4-35B-A3B | EXL3 `4.17bpw_h5_ng8` | `qwen4-35b-a3b-exl3` | 131,072 | native vision · DFlash2 + suffix | KLD 0.0471 · PPL 1.4637 |
| Mistral 5 Nano | `IQ3_S` · 3.357 bpw | `nemochonk` | 204,800 | Pixtral Q8_0 · MTP-3 + suffix | 99.9% 5-bench avg vs MXFP4 |
| Mistral 5 Nano | `IQ3_XXS` · 3.109 bpw | `nemochonk` | 204,800 | Pixtral Q8_0 · MTP-3 + suffix | 99.8% 5-bench avg vs MXFP4 |
| Muse Glimmer 1.5 30B | `IQ3_XXS` · 3.00 bpw | `muse-glimmer-1.5-30b` | 262,144 *(65,536 def)* | dynamic Q8_0 vision · DFlash-2 + suffix | 99.7% task avg vs BF16 |

*Download with `./scripts/download_models.sh` (`--list` for exact file sizes and SHA-256). Full file tables, direct Hugging Face links and licenses: [docs/MODELS.md](docs/MODELS.md) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).*

## API

Dependency-free OpenAI-compatible HTTP servers: `citrus_server` (Qwen4, `:8088`), `citrus_m5_server` (Mistral 5, `:8080`) and `citrus_mg_server` (Muse Glimmer 1.5, `:8090`).

- `POST /v1/chat/completions` (JSON + SSE streaming), `POST /v1/completions`, `GET /v1/models`, `GET /health`, `GET /stats` / `/v1/stats`; Qwen4 also serves Prometheus `GET /metrics`.
- `reasoning_content` thinking tokens, OpenAI `tools` / `tool_choice`, strict tool-call parsing, `stop`, seed sampling, cancellation, CORS preflight.
- Vision via `image_url` (data URIs, local paths, `file://`, raw base64; remote `http(s)` rejected).
- `reasoning_effort`: Qwen4 `off|low|high|xhigh`; Mistral 5 `low|high|max`; Muse Glimmer 1.5 `low|medium|high|xhigh`.

| Server | Base URL | Served model IDs | Context | Auth |
|---|---|---|---:|---|
| Qwen4 | `http://127.0.0.1:8088/v1` | `qwen4-35b-a3b`, `qwen4-35b-a3b-exl3` | 262,144 / 131,072 | None (loopback default) |
| Mistral 5 | `http://127.0.0.1:8080/v1` | `nemochonk` | 204,800 | `M5_API_KEY` optional; required off-loopback |
| Muse Glimmer 1.5 | `http://127.0.0.1:8090/v1` | `muse-glimmer-1.5-30b` | 65,536 default (256K measured) | `MG_API_KEY` optional; required off-loopback |

Client guides (OpenCode, Claude Code bridges, Cline/Roo, Continue, curl/Python SDK): [docs/SETUP.md](docs/SETUP.md) · HTTP contract: [docs/API.md](docs/API.md) · server flags, env knobs and auth: [docs/SERVER.md](docs/SERVER.md).

## Limitations

- **Single-sequence serving:** concurrent requests serialize (`queue.max_queue: 1`); Mistral 5 uses a fair FIFO admission queue.
- **Platform scope:** verified on Ampere `sm_86` 16 GB (RTX A5000 Laptop); Hopper `sm_90` / Blackwell `sm_120` untested; 8–12 GB GPUs are not primary targets; 24 GB+ is not separately benchmarked.
- **Mistral 5 margins & quant trade-off:** `IQ3_S` PPL 6.046352 vs the 6.050 gate (0.0036 margin); `k8v4rot` greedy tokens can drift from fp16 (top-1 matches, logits max_abs 0.308); `IQ3_XXS` is faster at 1K–8K/32K–64K but slower at 16K/128K/200K.
- **Vision, sidecar & auth:** vision cache is RAM-only (16 entries / 256 MiB, not persisted; no remote URLs); Mistral 5 sidecar is generated locally (~24–26 GB; `--no-sidecar` is slower); no Anthropic `/v1/messages` endpoint; non-loopback binds require `M5_API_KEY` / `MG_API_KEY` (Qwen4 has no built-in auth).
- **Muse Glimmer 1.5 (M8, server `0.1.0-m8`):** single prompt-end host-RAM prefix anchor only (118 MiB host / 0 MiB VRAM; no multi-anchor, disk or session-snapshot ring); `k8v4rot` teacher-forced 62/63 (`fp16` 63/63); 128K wt2 near-tie drift (@125 adaptive verify-T, @185 FP64 RoPE draft); general prose/chat `T=1.0` decode ~30–35 tok/s (below 60); OPT-Tree and fsr UP=2 not implemented; commit-path CUDA-graph capture measured and not shipped.
- **Thermals & EXL3:** 256K Qwen4 / 200K Mistral sweeps run near the 88 °C CPU target under the locked profile; Qwen4 EXL3 caps at 131,072 context on 16 GB.

## Docs

| Document | What it covers |
|---|---|
| [docs/SETUP.md](docs/SETUP.md) | Human + agent setup, model downloads, launchers, Pomelo dashboard, client/harness configs, troubleshooting |
| [docs/BUILDING.md](docs/BUILDING.md) | Build options, CUDA architectures, build outputs, host/GPU tests, zero-spill verification |
| [docs/MODELS.md](docs/MODELS.md) | Exact checkpoint files/sizes/SHA-256, download layout, drafters/projectors/sidecars, licenses, upstream retention |
| [docs/SERVER.md](docs/SERVER.md) | Server flags, defaults, launchers, env knobs, auth/ports, feature behavior, limits |
| [docs/API.md](docs/API.md) | Full HTTP/OpenAI contract, streaming, tools, reasoning, vision, `/stats` and `/metrics` |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | v1.1 locked benchmark tables across Tracks 1–3, llama.cpp baseline, charts, E2E |
| [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md) | Profiles, prompt/fairness contract, bpw accounting, baseline versions, provenance rules |
| [docs/QUALITY.md](docs/QUALITY.md) | Final PPL gates, determinism, NIAH, selftests, zero-spill audit, limitations |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine architecture, kernels, memory/Elastic KV, speculative decoding, vision, servers |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Current release status, phased milestones and planned work |
| [RELEASE_NOTES_v1.1.md](RELEASE_NOTES_v1.1.md) | v1.1: Muse Glimmer 1.5 30B graduation (M7), M8 live-session pack, dashboard telemetry, Ampere roadmap |
| [RELEASE_NOTES_v1.0.md](RELEASE_NOTES_v1.0.md) | v1.0 release notes with measured results, provenance and known limitations |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Third-party components and upstream model/tokenizer licenses |

Also: [AGENTS.md](AGENTS.md) (contributor/coding-agent contract), [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md).

**Repo layout**

```text
src/          C++20/CUDA engine: Qwen4 runtime, Mistral 5 (src/m5/), Muse Glimmer 1.5 (src/mg/), kernels, loaders, vision, servers
configs/      Calibrated expert placement profile (expert_freq_balanced.bin — read-only asset)
bench/        Unit tests, self-checks, bundled Qwen4 tokenizer, eval sample
scripts/      Build, model download, server launchers, hygiene/smoke checks, Track 3 chart generator
tools/        Pomelo Terminal Cockpit Dashboard v2 + brand-asset generators
docs/ + docs/assets/  Guides, Pomelo/dashboard preview and Track 1/2/3 benchmark charts
```

## License & acknowledgements

CitrusMaxima engine source code is **Apache License 2.0** — see [LICENSE](LICENSE), [NOTICE](NOTICE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Model weights, tokenizers and third-party components remain under their upstream licenses.

Thanks to [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [ISTA-DASLab Qwen4 GSQ-RCO](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [turboderp Qwen4 EXL3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3), [RadixArk DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), [Mistral 5 Nano / NemoChonk-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), [ISTA-DASLab NemoChonk GSQ-RCO](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF), [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B), [ISTA-DASLab Muse Glimmer GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) and [stb_image](https://github.com/nothings/stb) (public domain / MIT).
