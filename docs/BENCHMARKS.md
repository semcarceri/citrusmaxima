# Benchmarks

All numbers below are measured on a single reference laptop/workstation configuration unless marked otherwise. No projected or estimated values are mixed into tables.

## Reference system and protocol

| Item | Value |
|---|---|
| CPU | Intel Xeon W-11955M (8 cores / 16 threads, AVX-512 VNNI) |
| GPU | NVIDIA RTX A5000 Laptop GPU, 16 GB GDDR6, 48 SMs, `sm_86` |
| RAM | 128 GB DDR4-3200 |
| OS | Ubuntu 24.04 |
| CUDA | 12.8 runtime / 13.x driver |
| Batch / concurrency | 1 sequence; greedy (`temperature=0`) for timing tasks |
| Workloads | `pp512`, `pp4096`, `pp16384`, `pp65536` prompt processing; `tg128@8K`, `tg512@8K`, `tg128@128K`, `tg512@128K` decode; `agent_long` 63,874-token prefill; WikiText-2 PPL; NIAH; HumanEval |
| Timing discipline | Separate cold/warm phases, cooldown to baseline+3 °C between engines, stock GPU power/clocks never modified |
| Public benchmark CPU policy | CPU turbo **on** (`no_turbo=0`) during the Phase 10 stock-engine comparison; restored afterward. CPU turbo **off** (`no_turbo=1`) for quality, soak and final 64K prefill measurements. |

### CitrusMaxima flags

Reference configuration for Qwen4-35B-A3B:

```text
--hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --elastic-kv 1 --dynamic-hot 0
--expert-profile configs/expert_freq_balanced.bin --cuda-graph
```

Tier A (plain decode) uses `--drafter none`; Tier B (speculative) uses `--drafter dflash2+suffix --dflash2-dir models/dflash2` (or `--drafter mtp` on EXL3 where supported). Speculative and non-speculative results are never mixed.

## 1. Latest 64K prefill performance (CPU turbo off)

Workload: a 63,874-token agent prompt, chunk 2048, 16 generated tokens, DFlash2+suffix drafter, expert profile enabled. Both models passed token-SHA and PPL gates after the final prefill optimization pass.

| Model | Prefill time | Prefill throughput | Decode (16-token run) | Token/PPL verification |
|---|---:|---:|---:|---|
| GSQ-RCO Q3_K | **24.56 s** | **2,600.5 tok/s** | 119.2 tok/s | Bit-identical tokens; eval PPL 2.91107904 |
| EXL3 4.17bpw_h5_ng8 | **34.93 s** | **1,828.8 tok/s** | 140.9 tok/s | Bit-identical tokens vs. locked reference; eval PPL 2.90470696 at 8K |

Q3_K prefill improved from the 32.06 s / 1,992 tok/s baseline to 24.56 s / 2,600.5 tok/s (**+30.6% tok/s**) across the optimization pass, with identical generated tokens and exact PPL.

## 2. Public benchmark vs. stock upstream engines

A 2 h 47 min uncapped benchmark run measured CitrusMaxima and unmodified stock upstream engines on the same machine, prompts and model files. Every competitor is an unmodified upstream release. `n/a` means not measured, not zero.

### Track 1 — Identical-weights head-to-head (Tier A plain)

#### 1a. Qwen4-35B-A3B GSQ-RCO Q3_K

| Engine | 128K fit @16 GB | `pp512` | `pp4096` | `pp16384` | `pp65536` | `tg128@8K` | `tg512@8K` | `tg128@128K` | `tg512@128K` | Cold load | Host RSS | VRAM peak | Hot experts / residency | WikiText-2 PPL | NIAH 4K/64K | HumanEval 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **CitrusMaxima** | **Yes** | 1,579.1 | 2,039.7 | 2,020.5 | **1,978.1** | 101.2 | 101.0 | 76.8 | 76.7 | **3.4 s** | 14.82 GiB | 14.87 GiB | 256/256 | 6.55007 | 3/3 · 3/3 | **38/40 (95.0%)** |
| Stock Seppia v0.8.5 | Yes | 1,849.9 | **3,701.3** | **3,681.8** | 919.8 | 95.2 | 97.5 | **95.9** | **89.2** | 25.5 s | 34.31 GiB | 15.49 GiB | 239/256 MoE slots | 6.50507 | 3/3 · 3/3 | **38/40 (95.0%)** |
| llama.cpp v1.2.0 *(Tier-2 ref)* | Yes | 532.8 | 750.5 | 763.3 | n/a | 53.6 | n/a | n/a | n/a | 7.0 s | 15.39 GiB | 14.69 GiB | n/a | 6.50050 | 3/3 · 3/3 | 29/40 (72.5%) |

- **vs. Seppia Q3_K:** Citrus leads `pp65536` **2.15×**, 128K-prompt prefill (`tg128@128K` 1,934 vs. 679 tok/s) **2.85×**, cold load **7.4×** (3.4 s vs. 25.5 s) and host RSS (14.8 vs. 34.3 GiB). Seppia leads short/medium prefill (`pp4096` 1.8×) and 128K decode via its 2-bit KV path (`tg512@128K` 89.2 vs. 76.7 tok/s).
- **vs. llama.cpp Q3_K (Tier-2 reference):** Citrus leads `tg128@8K` **1.89×**, `pp4096` **2.72×**, `pp16384` **2.65×**, cold load **2.0×**. llama.cpp was timed on its fast subset only; `n/a` cells are unmeasured.

#### 1b. Qwen4-35B-A3B EXL3 4.17bpw_h5_ng8

| Engine | 128K fit @16 GB | `pp512` | `pp4096` | `pp16384` | `pp65536` | `tg128@8K` | `tg512@8K` | `tg128@128K` | `tg512@128K` | Cold load | Host RSS | VRAM peak | Hot experts / residency | WikiText-2 PPL | NIAH 4K/64K | HumanEval 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **CitrusMaxima** | **Yes** | **1,909.6** | **1,793.0** | **1,762.6** | **1,642.4** | **90.5** | **92.3** | **69.5** | **68.9** | **4.4 s** | 21.53 GiB | 15.56 GiB | 228/256 @8K; 224/256 @128K | 6.51206 | 3/3 · 3/3 | **37/40 (92.5%)** |
| Stock ExLlamaV3 v1.7.6 | **No (8K fallback)** | 129.7 | 1,184.7 | n/a | n/a | 59.6 | 60.1 | n/a | n/a | 12.0 s | 2.27 GiB* | 14.36 GiB | 160/256 GPU (split 96) | 6.50926 | 3/3 · **0/3** | **37/40 (92.5%)** |

- ExLlamaV3 v1.7.6 fails 128K startup with `Insufficient VRAM in split for model and cache` under stock fp16 KV + `EXL3_MOE_CPU_SPLIT=96` and falls back to 8K, so its 128K columns and 64K NIAH (0/3 on the 8K server) are not comparable.
- Citrus leads EXL3 steady prefill **1.51×** (`pp4096`), decode **1.52–1.54×**, cold load **2.76×**, and fits 128K in the same 16 GB.
- `*` ExLlamaV3 host RSS was sampled at server start and may omit lazily mapped CPU pages.

### Track 2 — 16 GB consumer-GPU Pareto frontier

Tier A plain unless noted.

| Engine | Weights | 128K fit | `pp4096` | `pp65536` | `tg512@8K` | `tg512@128K` | Cold load | Host RSS | VRAM peak | Residency | WikiText-2 PPL | NIAH 4K/64K | HumanEval 40 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| Stock Strata 0.1.94 | UD-Q4_K_XL `.pack` | Yes | 2,192.2 | 1,846.9 | 73.9 | 68.4 | 13.8 s | n/a | n/a | 5,607 slots / 10.91 GiB cache | n/a | n/a | n/a |
| **CitrusMaxima** | GSQ-RCO Q3_K | Yes | 2,039.7 | **1,978.1** | **101.0** | 76.7 | **3.4 s** | **14.82 GiB** | 14.87 GiB | 256/256 @8K & 128K | 6.55007 | 3/3 · 3/3 | **38/40** |
| **CitrusMaxima** | EXL3 4.17bpw | Yes | 1,793.0 | 1,642.4 | 92.3 | 68.9 | 4.4 s | 21.53 GiB | 15.56 GiB | 228/256 @8K; 224/256 @128K | **6.51206** | 3/3 · 3/3 | 37/40 |
| Stock Seppia v0.8.5 | UD-Q4_K_XL | Yes | **2,856.3** | 899.1 | 85.3 | **85.0** | 27.0 s | 32.00 GiB | 15.49 GiB | spilled (22/40 VRAM, embed host) | 6.47514 | 3/3 · 3/3 | **38/40** |
| Stock ExLlamaV3 v1.7.6 | EXL3 4.17bpw | No (8K) | 1,184.7 | n/a | 60.1 | n/a | 12.0 s | 2.27 GiB* | 14.36 GiB | 160/256 GPU | 6.50926 | 3/3 · 0/3 | 37/40 |
| llama.cpp v1.2.0 *(Tier-2)* | UD-Q4_K_XL | Yes | 315.6 | n/a | n/a | n/a | 7.1 s | 23.69 GiB | 14.62 GiB | n/a | 6.47380 | 3/3 · 3/3 | 30/40 (75.0%) |

- Stock Strata 0.1.94 exposes token generation only (no serve/PPL/chat API); PPL/NIAH/HumanEval are `n/a` rather than estimated. Its cold-load value is wall-derived.
- Fresh Q3_K WikiText-2 PPL 6.55007 sits +0.038 to +0.050 above the 6.50–6.51 comparison cluster; see [QUALITY.md](QUALITY.md) and the limitations below.

### Tier B — speculative decoding (separate)

| Configuration | `tg512@8K` | `tg512@128K` | Draft acceptance | Mean accepted tokens/round | Notes |
|---|---:|---:|---:|---:|---|
| CitrusMaxima Q3_K — Tree-DFlash2 + suffix | **129.7 tok/s** | **131.4 tok/s** | 0.186 | 1.487 | Exact SHA parity vs. plain decode |
| CitrusMaxima EXL3 — Tree-DFlash2 + suffix (8-min soak) | 95.6 tok/s (first 5 min) | — | — | — | Drift +0.39% over 8 min |
| CitrusMaxima Q3_K — native MTP | — | — | — | — | Not supported for GGUF; use DFlash2+suffix |

Speculative decode is reported separately and never folded into Tier A cells.

## 3. Quality snapshot

See **[QUALITY.md](QUALITY.md)** for methodology and full tables.

| Metric | GSQ-RCO Q3_K | EXL3 4.17bpw |
|---|---:|---:|
| Eval PPL (8K / 64K / 128K / 256K) | **2.91107904** all four | 2.90470696 / 2.90558549 / 2.90698355 / — |
| Token KLD vs. BF16-KV ref | mean 0.057045, Top-1 90.34% | mean 0.031253, Top-1 92.91% |
| WikiText-2 PPL (32-chunk slice, 8K/128K) | 6.55007 | 6.50523 / 6.50360 |
| WikiText-2 PPL (full 153.6K split) | 6.28170 | 6.26010 |
| NIAH (8K–120K / 240K) | **15/15 (12/12 + 3/3)** | 12/12 up to 128K |
| HumanEval full 164 tasks | **152/164 (92.68%)**, 386.86 tok/s | 149/164 (90.85%), 329.33 tok/s |
| Vision parity (4 cases) | cos 1.000000000, relL2 4.10e-6–8.05e-6, 0 B leak | same |
| 10-min soak | 23 iters, drift −0.03%, VRAM Δ +0 MiB, max 73.0 °C | — |

## 4. Caveats and anomalies

- **EXL3 drift gate:** one public-benchmark A-B-A drift check on CitrusMaxima EXL3 `tg512@8K` measured **−4.09%** repeat drift (first 92.3 → repeat 88.5 tok/s), outside the ≤3% gate; prefill stayed stable (1,752.8 → 1,746.1 tok/s, −0.4%). The 8-minute EXL3 soak showed +0.39% drift. The failed A-B-A check is reported verbatim; no data was hidden or retried. Long-session thermal/clock sensitivity on EXL3 decode remains an open area to monitor.
- **Q3_K WikiText-2 PPL gap:** 6.55007 on the 32-chunk slice vs. 6.50507 for stock Seppia Q3_K and 6.50523 for Citrus EXL3. On the matched `eval_corpus`, Q3_K measures 2.911079 vs. 2.925468 for Seppia. Chunk-512 vs. chunk-2048 diagnostics showed 0.0 delta, indicating a weight/quantization-path difference, not prefill chunking.
- **EXL3 128K fit vs. stock:** ExLlamaV3 v1.7.6 under its stock configuration cannot start at 128K on 16 GB; its table entries are 8K-fallback values and not 128K-comparable. CitrusMaxima fits 128K using Elastic KV (224/256 hot with 131K max-seq-len).
- **Tier-2 engines:** llama.cpp v1.2.0 was timed on its fast subset only; cells not run are `n/a`. Strata 0.1.94 has no serve/PPL API and is reported only where measured.
- **PPL accounting for stock engines:** Seppia v0.8.5 main-run PPL timed out at 1800 s in PPL mode (8/256 expert slots resident); the reused value was measured on the identical 32-chunk token slice on the same stock binary. llama.cpp PPL was measured with its accepted `llama-perplexity` flags in supplemental runs; its native text flow scores all 2048 tokens/chunk rather than the 1024-token JSON-corpus window.
- **Prompt tokenization:** stock servers can differ by 1–2 prompt tokens due to their own chat templates; benchmark records store actual usage token counts.
- **Telemetry:** `nvidia-smi` sampling includes idle throttle bits; rechecking non-idle bits showed 0 samples for all engines except 1 isolated sample in one stock Seppia run.
- **VRAM / host RSS:** host RSS is process peak where available; ExLlamaV3's start-time RSS may omit lazily mapped CPU expert pages.

## 5. Reproducing measurements

The engine's CLI produces JSON reports with timing, tokens, load stats, MoE hit rate and determinism checks:

```bash
# 64K prefill with DFlash2+suffix
./build/citrus_cli \
  --model models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --tokens-file <prompt_tokens.u32> --gen 16 \
  --hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --cuda-graph \
  --expert-profile configs/expert_freq_balanced.bin \
  --drafter dflash2+suffix --dflash2-dir models/dflash2 \
  --dynamic-hot 0 --max-seq-len 131072 --json report.json

# Deterministic greedy PPL (8K context)
./build/citrus_cli \
  --model models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --tokens-file <eval_tokens.u32> --ppl \
  --window 2048 --stride 1024 --chunks 8 \
  --hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --cuda-graph \
  --expert-profile configs/expert_freq_balanced.bin \
  --dynamic-hot 0 --max-seq-len 8192 --json ppl.json
```

The stock-engine matrix is reproducible with the same prompts and models on equivalent hardware; use identical quantization files, context flags, sampling settings and timing methodology when comparing across engines.
