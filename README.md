# CitrusMaxima

**A from-scratch C++20 + CUDA inference engine for Qwen4-35B-A3B that fits 128K–256K context on a 16 GB GPU.**

CitrusMaxima is a purpose-built inference engine for the hybrid GDN/QSA Mixture-of-Experts **Qwen4-35B-A3B** model family. It implements its own GGUF, EXL3 and safetensors loaders, custom CUDA/CPU kernels, speculative decoding, paged/elastic KV management, multimodal vision and an OpenAI-compatible server — with **no PyTorch or cuBLAS dependency**.

<p align="center">
  <img alt="C++20" src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square">
  <img alt="CUDA" src="https://img.shields.io/badge/CUDA-12.8%2B-76B900?style=flat-square">
  <img alt="SMs" src="https://img.shields.io/badge/sm__80%20%7C%2086%20%7C%2089%20%7C%2090%20%7C%20120-fatbin-1F6FEB?style=flat-square">
  <img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue?style=flat-square">
  <a href="https://github.com/semcarceri/citrusmaxima/actions/workflows/host-tests.yml"><img alt="Host tests" src="https://github.com/semcarceri/citrusmaxima/actions/workflows/host-tests.yml/badge.svg"></a>
</p>

## Why CitrusMaxima?

| | What CitrusMaxima does |
|---|---|
| **Fits a 35B MoE model on 16 GB** | Elastic KV via CUDA VMM keeps **256/256 hot experts** on GGUF Q3_K through 197K+ tokens and runs **256K context** on a 16 GB laptop/workstation GPU. |
| **Fast long-prompt prefill** | **2,600 tok/s** Q3_K and **1,829 tok/s** EXL3 on a 63,874-token prompt. |
| **Lossless speculative decoding** | Exact stochastic sampling with **Tree-DFlash2 + suffix** verification; bit-identical outputs with and without speculation. |
| **Quality-first validation** | **2.91107904** eval PPL, **15/15** NIAH up to 240K, **152/164 (92.68%)** HumanEval pass@1 at **386.86 tok/s** on Q3_K. |
| **Zero-copy multimodal + agent server** | OpenAI-compatible `/v1/chat/completions`, streaming, tools, `reasoning_content`, vision `image_url`, prefix caching and Prometheus metrics. |
| **Small, fast-starting binary** | Cold load in **3.4 s** (Q3_K) / **4.4 s** (EXL3); custom loaders and kernels, no Python runtime in the inference path. |

## Supported Models & Upstream Links

CitrusMaxima currently targets **Qwen4-35B-A3B** in two complementary formats:

| Model / Format | Size | Where to get it | Notes |
|---|---:|---|---|
| **Qwen4-35B-A3B** (base) | — | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Base model, tokenizer and license (Apache-2.0). |
| **Qwen4-35B-A3B GSQ-RCO Q3_K** | ~38.4 GB + 0.9 GB mmproj | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | GGUF mixed-precision Q3_K (3.25–3.5 bpw class); includes shared Q8_0 n-gram/PLE table and BF16 mmproj. **Recommended default.** |
| **Qwen4-35B-A3B EXL3 4.17bpw_h5_ng8** | ~41.1 GB | [turboderp/Qwen4-35B-A3B-exl3 @ 4.17bpw_h5_ng8](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/4.17bpw_h5_ng8) | Native EXL3 trellis weights with 6-bit visual tower and MTP block. |
| **DFlash2 drafter** | 0.79 GB | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | Optional draft model for Tree-DFlash2 + suffix speculative decoding. |

**Planned / in progress:** Mistral 5 Nano (NemoChonk 95B-A7B) support is on the roadmap, targeting the [GSQ-RCO IQ3_S GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) quantized from [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). Not yet supported by the engine.

More details, file lists and licensing: **[docs/MODELS.md](docs/MODELS.md)**.

## Performance

### Latest 64K prefill (reference RTX A5000 Laptop 16 GB, CPU turbo off)

Prompt: 63,874-token `agent_long` workload, chunk 2048, `hybrid-mode int8`, `kv-mode k6v4rot`, expert profile enabled.

| Model | Prefill time | Prefill throughput | Decode (16-token run) | Verification |
|---|---:|---:|---:|---|
| **GSQ-RCO Q3_K** | **24.56 s** | **2,600.5 tok/s** | 119.2 tok/s | Bit-identical tokens; eval PPL exact `2.91107904` |
| **EXL3 4.17bpw** | **34.93 s** | **1,828.8 tok/s** | 140.9 tok/s | Bit-identical tokens vs. locked reference; eval PPL exact `2.90470696` at 8K |

Both runs use DFlash2+suffix for decode and the quantization's verified kernel path. Q3_K prefill improved from 32.06 s / 1,992 tok/s to **24.56 s / 2,600.5 tok/s (+30.6% tok/s)** with identical tokens.

### Plain Tier A benchmark vs. stock engines

Plain non-speculative decode (`--drafter none`), batch 1, greedy, identical weights, CPU turbo on, single RTX A5000 Laptop 16 GB. See **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** for the full 2-track table, protocol and caveats.

| Engine | Weights | 128K fit | `pp4096` | `pp65536` | `tg512@8K` | `tg512@128K` | Cold load | WikiText-2 PPL | HumanEval 40 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **CitrusMaxima** | GSQ-RCO Q3_K | **Yes** | 2,039.7 | **1,978.1** | **101.0** | 76.7 | **3.4 s** | 6.55007 | **38/40** |
| Seppia v0.8.5 | GSQ-RCO Q3_K | Yes | **3,701.3** | 919.8 | 97.5 | 89.2 | 25.5 s | 6.50507 | **38/40** |
| llama.cpp v1.2.0 *(Tier-2 ref)* | GSQ-RCO Q3_K | Yes | 750.5 | n/a | n/a | n/a | 7.0 s | 6.50050 | 29/40 |
| **CitrusMaxima** | EXL3 4.17bpw | **Yes** | **1,793.0** | **1,642.4** | **92.3** | **68.9** | **4.4 s** | 6.51206 | **37/40** |
| ExLlamaV3 v1.7.6 | EXL3 4.17bpw | No (8K) | 1,184.7 | n/a | 60.1 | n/a | 12.0 s | 6.50926 | **37/40** |

- CitrusMaxima fits 128K in 16 GB with EXL3 while stock ExLlamaV3 v1.7.6 falls back to 8K; Citrus leads EXL3 prefill **1.51×**, decode **1.54×**, cold load **2.8×** and 128K NIAH **3/3 vs 0/3**.
- On Q3_K, Citrus leads 64K prefill **2.15×** and 128K-prompt prefill **2.85×** vs stock Seppia, plus cold load **7.4×**; Seppia leads short-context prefill and 128K decode via its 2-bit KV mode.
- **Speculative Tier B:** Q3_K with Tree-DFlash2 + suffix reaches **129.7 tok/s** `tg512@8K` and **131.4 tok/s** `tg512@128K` (plain: 101.0 / 76.7). Speculative numbers are kept separate from Tier A.

### Quality evidence

| Benchmark | GSQ-RCO Q3_K | EXL3 4.17bpw |
|---|---:|---:|
| Eval PPL (8K / 64K / 128K / 256K) | **2.91107904** at all four | 2.90470696 / 2.90558549 / 2.90698355 / — |
| Token KLD vs. BF16-KV reference | mean 0.057045; Top-1 **90.34%** | mean 0.031253; Top-1 92.91% |
| WikiText-2 PPL (32-chunk slice) | 6.55007 | 6.50523 |
| WikiText-2 PPL (full 153.6K split) | 6.28170 | 6.26010 |
| NIAH multi-needle (8K–240K) | **15/15 (100%)** | 12/12 up to 128K |
| HumanEval full 164 tasks | **152/164 = 92.68%** @ **386.86 tok/s** | 149/164 = 90.85% @ 329.33 tok/s |
| Vision parity (4 cases) | cos **1.000000000**, relL2 4.10e-6–8.05e-6, 0 B leak | same |
| 10-min continuous soak | 23/23 identical SHAs, VRAM Δ **+0 MiB**, drift **−0.03%** | — |
| Determinism & spec invariance | `det_2x=true`; `dflash2 == dflash2+suffix` SHA | same contract |

Full results and limitations: **[docs/QUALITY.md](docs/QUALITY.md)** and **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)**.

## Features

- **Hybrid Qwen4-35B-A3B runtime** — 40 layers: 30 GDN (gated DeltaNet) + 10 QSA (indexed full attention), 256-expert MoE with top-8 routed experts + shared expert, 4-stream hyper-connections (HC), PLE 3-gram n-gram table, 248,320-vocab output head.
- **Two first-class weight formats**
  - **GGUF** mixed-precision (GSQ-RCO Q3_K) with load-time hot-expert SoA repack.
  - **EXL3 trellis** 4.17bpw (`h5_ng8`) with native 6-bit `model.visual.*` vision weights and MTP block.
- **Elastic KV via CUDA VMM** — on-demand KV mapping, hot-expert tail lending/reclaim, lazy cold-expert engine and transient `vision-yield`/`vision-restore`, keeping full 256/256 hot residency on Q3_K through long context.
- **Exact lossless stochastic sampling & speculative decoding** — Tree-DFlash2 + suffix + MTP options, GPU radix top-K, Leviathan/Chen exact rejection sampling, deterministic greedy path (`temperature: 0`).
- **O8 Hybrid Prefix State Anchors** — up to 4 pinned host anchors (63 MiB each), up to **53.8×** lower repeated-turn TTFT, bit-identical completions.
- **Zero-compromise vision** — from-scratch CUDA Qwen4 ViT for GGUF BF16 mmproj and EXL3 6-bit weights; exact M-RoPE; 0 B permanent VRAM.
- **OpenAI-compatible server** — `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/stats`, `/metrics`; SSE streaming, tools, reasoning, vision data URIs, and prefix anchor caching.
- **Portable build** — configurable CUDA fatbin (`sm_80;86;89;90;120`), runtime CPU dispatch across AVX-512 VNNI / AVX2+FMA+F16C / scalar; verified **0 bytes of ptxas spill stores/loads** on the reference build.

## Quick Start

### 1. Requirements

- Linux x86-64, NVIDIA GPU with **16 GB VRAM** recommended for Qwen4-35B-A3B (Ampere or newer; `sm_80/86/89/90/120` fatbin support).
- CUDA Toolkit **12.8+** with `nvcc` (`CUDA_HOME` or `CMAKE_CUDA_COMPILER`).
- CMake **3.24+**, a C++20 compiler, Ninja (recommended), Python 3 only for helper scripts.
- Disk: ~40 GB for Q3_K, ~41 GB for EXL3, plus ~1 GB for DFlash2.
- For downloading models: `pip install -U "huggingface_hub[cli]"` (`hf` or `huggingface-cli` on `PATH`).

### 2. Clone and download a model

```bash
git clone https://github.com/semcarceri/citrusmaxima.git
cd citrusmaxima

# Default: Q3_K (~38 GB) — or use `exl3`, `dflash2`, or `all`
./scripts/download_models.sh q3k
./scripts/download_models.sh dflash2   # optional speculative drafter
```

`download_models.sh` places files under `models/` and wires the shared Q8_0 n-gram/PLE shard as the second Q3_K GGUF shard automatically. See [docs/MODELS.md](docs/MODELS.md) for manual download commands and checksums.

### 3. Build

```bash
./scripts/build.sh
# Optional: multi-architecture fatbin
# CITRUS_CUDA_ARCHS="80;86;89;90;120" ./scripts/build.sh
```

Outputs:

- `build/citrus_cli` — direct inference, PPL, benchmarking and batch generation.
- `build/citrus_server` — OpenAI-compatible HTTP server.
- Unit test binaries (`build/citrus_server_host_test`, `build/citrus_elastic_kv_test`, `build/citrus_portability_test`, …).

### 4. Run a quick CLI prompt

```bash
./build/citrus_cli \
  --model models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --prompt "Explain why MoE architectures are efficient for local inference." \
  --gen 64 \
  --expert-profile configs/expert_freq_balanced.bin \
  --drafter dflash2+suffix --dflash2-dir models/dflash2 \
  --hybrid-mode int8 --kv-mode k6v4rot \
  --max-seq-len 32768 --chunk 2048 --cuda-graph
```

### 5. Start the OpenAI-compatible server

```bash
./scripts/start_citrus_server.sh q3k
```

The server listens on `0.0.0.0:8088`:

```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role":"user","content":"Write a short greeting."}],
    "max_tokens": 64,
    "reasoning_effort": "off"
  }'
```

Switch to EXL3 with `./scripts/start_citrus_server.sh exl3` (served model id `qwen4-35b-a3b-exl3`). All model paths and port settings can be overridden via environment variables; see [docs/SERVER.md](docs/SERVER.md).

## Model & CLI configuration

The locked high-performance configuration used for the published numbers:

```text
--hybrid-mode int8
--kv-mode k6v4rot
--chunk 2048
--elastic-kv 1
--dynamic-hot 0
--expert-profile configs/expert_freq_balanced.bin
--cuda-graph
--drafter dflash2+suffix --dflash2-dir models/dflash2
```

- `hybrid-mode int8`: 256-level dense projection quantization + INT8/SoA hot-expert MoE layout.
- `kv-mode k6v4rot`: zero-loss rotated KV format (other supported modes: `int8`, `q4rot`, `k8v4rot`, `k8v2rot`, `k6v2rot`, `k6v3rot`, `k5v3rot`).
- `--elastic-kv 1` (default): enable VMM-backed elastic KV and hot-expert lending.
- `--dynamic-hot 1` (default): dynamic hot-expert promotion during generation; `0` for reproducible static evaluation/PPL.
- `--drafter none`: plain decode (Tier A). `dflash2+suffix`: speculative decode (Tier B). `mtp`: EXL3 MTP drafter.

Run `./build/citrus_cli --help` and `./build/citrus_server --help` for the full flag reference.

## Documentation

| Document | What it covers |
|---|---|
| [docs/MODELS.md](docs/MODELS.md) | Model cards, exact HF files/sizes, download layout, licenses, runtime requirements |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Hardware, protocol, full stock-engine comparison tables, Tier B speculation, limitations |
| [docs/QUALITY.md](docs/QUALITY.md) | PPL/KLD, WikiText-2, NIAH, HumanEval, vision parity, determinism, thermal soak |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Engine architecture, kernels, memory planner, speculative decoding, server |
| [docs/SERVER.md](docs/SERVER.md) | OpenAI API endpoints, streaming, tools/reasoning/vision, prefix anchors, stats/metrics |
| [docs/BUILDING.md](docs/BUILDING.md) | Build options, CUDA architectures, tests, troubleshooting |

## Repository layout

```text
src/                     C++20/CUDA engine, loaders, kernels, runtime, vision, server
configs/                 Calibrated expert placement profile
bench/                   Unit tests, microbenchmarks and bundled tokenizer
scripts/                 Build, model download and server launcher
docs/                    Architecture, model, benchmark, quality and server guides
CMakeLists.txt           CMake build (CLI, server, tests)
```

## Limitations & Notes

- **Q3_K WikiText-2 PPL gap:** 6.55007 vs. ~6.50–6.51 for EXL3/other Q3_K paths on the 32-chunk WikiText slice (+~0.045); on the matched `eval_corpus` Q3_K measures 2.911079 vs. 2.925468 for stock Seppia. Reported verbatim; chunk-size diagnostics showed it is quantization/path-specific, not chunking.
- **EXL3 drift check:** one public-benchmark A-B-A run on EXL3 `tg512@8K` measured −4.09% repeat drift (outside the ±3% gate); prefill stayed stable (−0.4%). Full quality/determinism gates passed; thermal/endurance sensitivity is tracked in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
- **EXL3 hot-expert boundary:** EXL3 4.17bpw uses 224–228/256 hot experts at 8K/128K depending on VRAM headroom; Q3_K holds 256/256 hot at 8K, 128K and 256K context.
- **Native MTP:** available for EXL3 weights only; GGUF models use DFlash2+suffix speculative decoding.
- **Mistral 5 Nano:** planned; not implemented in this release.

## Acknowledgements

Built from scratch on CUDA and C++20. Thanks to the open model and tooling communities:

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Apache-2.0)
- [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- [turboderp Qwen4 EXL3](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)
- [RadixArk Qwen4 DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
- [stb_image](https://github.com/nothings/stb) (public domain / MIT) for image decoding

## License

CitrusMaxima source code is released under the **Apache License 2.0** — see [LICENSE](LICENSE). Third-party model weights and tokenizer assets remain under their respective upstream licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
