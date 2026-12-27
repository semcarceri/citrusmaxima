# Quality Validation

CitrusMaxima treats quality as a release gate alongside speed: exact token/PPL locks, deterministic replay, long-context retrieval, coding tasks, multimodal parity, and sustained thermal/VRAM stability are all checked on the reference build.

## Reference environment

| Item | Value |
|---|---|
| Host CPU | Intel Xeon W-11955M (8C/16T, AVX-512 VNNI), CPU turbo off (`no_turbo=1`) |
| GPU | NVIDIA RTX A5000 Laptop GPU, 16 GB, `sm_86`, 48 SMs |
| Build | `citrus_cli` / `citrus_server`, 0 bytes ptxas spill stores/loads |
| Sampling | greedy (`temperature=0`) unless noted; `dynamic-hot 0`; `k6v4rot` KV; `int8` hybrid; chunk 2048; expert profile enabled |
| Reference quant | GGUF GSQ-RCO Q3_K (16,614,736,160 B main shard + shared Q8_0 n-gram/PLE shard) |

## 1. Multi-context eval PPL and KLD

Matched-span PPL over `eval_corpus` (16,718 tokens; 8 chunks × 2048-token window, stride 1024 → **8,192 scored tokens**).

Reference: BF16-KV top-64 QKLD reference (mean PPL **2.908535**, mean NLL 1.067650) from ExLlamaV3 4.17bpw weights + unquantized fp16 KV.

| Context | Elastic KV | PPL | Mean NLL | Hot experts | MoE hot routes | Mean KLD | p95 KLD | p99 KLD | Top-1 match |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | off | **2.91107904** | 1.06852382 | 256/256 | 100.00% (5,240,320/5,240,320) | 0.057045 | 0.238050 | 0.543405 | 90.3442% |
| 65,536 | on (init=16384) | **2.91107904** | 1.06852382 | 256/256 | 100.00% | 0.057045 | 0.238050 | 0.543405 | 90.3442% |
| 131,072 | on (init=16384) | **2.91107904** | 1.06852382 | 256/256 | 100.00% | 0.057045 | 0.238050 | 0.543405 | 90.3442% |
| 262,144 | on (init=16384) | **2.91107904** | 1.06852382 | 256/256 | 100.00% | 0.057045 | 0.238050 | 0.543405 | 90.3442% |

- PPL is identical to 8 decimals at 8K, 64K, 128K and 256K (`Δ = -0.00002096` vs. the 2.9111 gate).
- Against the BF16-KV reference, ΔPPL is +0.002544 (+0.087%).
- 256/256 hot experts with 0 cold routes at every context; Elastic KV starts at 16,384 mapped tokens and grows on demand.

### EXL3 4.17bpw eval PPL reference

| Context | EXL3 PPL | Notes |
|---:|---:|---|
| 8,192 | 2.90470696 | hot=223 |
| 65,536 | 2.90558549 | hot=216 flat-KV reference configuration |
| 131,072 | 2.90698355 | hot=207 flat-KV reference configuration |

EXL3 PPL is sensitive to the hot-expert boundary, so comparisons must use matched hot sets/planner configurations.

## 2. Public WikiText-2 PPL

Matched 32-chunk slice (32 × 2048, stride 1024 → 32,768 scored tokens) and full test split (153,600 scored tokens).

| Model / config | 32-chunk PPL | Full 153.6K PPL | Mean NLL (full) |
|---|---:|---:|---:|
| **CitrusMaxima GSQ-RCO Q3_K** (8K and 128K identical) | **6.55007** | **6.28170** | 1.837640 |
| CitrusMaxima EXL3 4.17bpw | 6.50523 (8K) / 6.50360 (128K) | 6.26010 (8K) / 6.25436 (128K) | — |
| ExLlamaV3 4.17bpw fp16-KV reference | 6.50468 | — | — |
| Stock Seppia v0.8.5 Q3_K | 6.50507 | — | — |
| Stock Seppia v0.8.5 UD-Q4_K_XL | 6.47514 | — | — |
| llama.cpp v1.2.0 Q3_K (supplemental) | 6.50050 | — | — |

- Q3_K 32-chunk PPL is +0.045 above EXL3 / ~6.50 cluster (+0.70%) on this public slice.
- On the matched `eval_corpus`, Q3_K measures 2.911079 vs. stock Seppia 2.925468. The difference is weight/quantization-path specific; chunk-512 vs. chunk-2048 diagnostics showed 0.0 delta.
- Q3_K full-split PPL is 6.28170 at both 8K and 128K context.

## 3. Multi-needle NIAH (8K–240K, single model load)

15 deterministic probes: lengths 8,192 / 32,768 / 65,536 / 120,000 / 240,000 tokens × depths 10% / 50% / 90%. Haystack is contiguous WikiText-2 tokens; the needle is inserted at the target token index; output is checked for the exact 7-digit passkey.

| Context | Passed | Mean prompt tokens | Mean prefill tok/s | Mean decode tok/s |
|---:|---:|---:|---:|---:|
| 8,192 | **3/3** | 8,192 | 1,857.3 | 191.4 |
| 32,768 | **3/3** | 32,768 | 1,818.3 | 115.1 |
| 65,536 | **3/3** | 65,536 | 1,795.3 | 119.0 |
| 120,000 | **3/3** | 120,000 | 1,763.3 | 114.4 |
| 240,000 | **3/3** | 240,000 | 1,605.3 | 100.5 |
| **Total** | **15/15 (100%)** | exact prompt lengths | — | — |

Elastic KV during the single-load run:

- Max mapped tokens: **238,592**; max KV chunks: 820/880
- Grow events: 44; reclaim events: 11; lazy cold activations: 1
- Reclaim after 240K growth: mapped tokens returned to **16,384**, free VRAM restored to 1,202.1 MiB
- Zero OOM/CUDA errors; GPU VRAM returned to baseline after exit

## 4. HumanEval (full 164 tasks)

Single model load, batch generation, greedy decoding, deterministic fenced-code extraction, isolated subprocess tests (5 s timeout, 2 GiB address-space limit).

| Metric | GSQ-RCO Q3_K | EXL3 4.17bpw | Δ |
|---|---:|---:|---:|
| **pass@1** | **152/164 = 92.68%** | 149/164 = 90.85% | +3 tasks (+1.83 pp) |
| Mean decode tok/s | **386.86** | 329.33 | +57.53 (1.175×) |
| Token-weighted decode tok/s | 389.59 | 326.52 | +63.07 |
| Mean prefill tok/s | 1,136.50 | 1,161.07 | −24.57 |
| Mean generated tokens | 200.76 | 201.34 | −0.58 |
| Batch CLI wall time | 118.71 s | 154.74 s | −36.03 s |

HumanEval used DFlash2+suffix speculative decoding (`reasoning_effort=off`, `max_tokens=512`).

## 5. Speculative invariance, determinism and cross-context stability

| Run | Context | Gen | `det_2x` | Decode tok/s | Prefill tok/s | Token SHA-256 |
|---|---:|---:|---|---:|---:|---|
| essay128, dflash2 | 8,192 | 128 | True | 135.32 | 678.2 | `7417bc04…d729834` |
| essay128, dflash2+suffix | 8,192 | 128 | True | 135.34 | 677.9 | `7417bc04…d729834` |
| code256, dflash2 | 8,192 | 256 | True | 216.54 | 690.5 | `4fff987d…50fd9f2` |
| code256, dflash2+suffix | 8,192 | 256 | True | 216.53 | 690.2 | `4fff987d…50fd9f2` |
| code256, 128K context | 131,072 | 256 | True | 216.59 | 691.4 | `4fff987d…50fd9f2` |
| code256, 256K context | 262,144 | 256 | True | 216.20 | 690.6 | `4fff987d…50fd9f2` |

- `dflash2` and `dflash2+suffix` produce bit-identical tokens.
- `det_2x=true` across repeated runs.
- `code256` token SHA is identical at 8K, 128K and 256K context.

## 6. Vision quality

Vision stack: GGUF BF16 `mmproj` (M-RoPE, 32-px resize) and EXL3 6-bit `model.visual.*`. Feature parity is measured against reference feature dumps on chart and diagram images; live QA checks exact chart numbers.

| Case | cos | relL2 | max_abs | det_2x | VRAM leak | Warm ms | Result |
|---|---:|---:|---:|---|---:|---:|---|
| gguf_chart | 1.000000000 | 4.10182e-06 | 6.10203e-06 | True | 0 B | 413.3 | PASS |
| gguf_diagram | 1.000000000 | 6.98550e-06 | 1.51917e-05 | True | 0 B | 562.2 | PASS |
| exl3_chart | 1.000000000 | 5.26571e-06 | 1.09971e-05 | True | 0 B | 549.9 | PASS |
| exl3_diagram | 1.000000000 | 8.04723e-06 | 1.58697e-05 | True | 0 B | 709.4 | PASS |

- All four cases: `cos = 1.000000000`, `relL2 = 4.10e-6…8.05e-6`, `det_2x=true`, **0 B VRAM leak**.
- Live chart Q&A returns the exact numbers **42 / 7 / 9** for both Q3_K + mmproj and EXL3 + `model.visual.*`.
- High-resolution `2560×1462` and `4K` screenshots are supported through transient VRAM borrowing (`vision-yield` / `vision-restore`) with 0 B leak.

## 7. 10-minute continuous soak

23 iterations / 627.0 s / 99.9% decode duty; each iteration loads the model once and runs one batch of essay (512), code (2048), edit (1024) and agent_short (779) with the reference flags and speculative decoding.

| Metric | Measured |
|---|---|
| Iterations / wall / duty | 23 / 627.0 s / 99.9% |
| Crashes / nonzero exits | 0 |
| GPU temp min / mean / max | 55.0 / 69.6 / **73.0 °C** |
| GPU power min / mean / max | 28.9 / 91.2 / 112.9 W |
| SM clock min / mean / max | 1335 / 1335 / 1335 MHz |
| GPU utilization mean / max | 90.2% / 100.0% |
| VRAM used baseline → final | 15 → 15 MiB (**Δ +0 MiB**) |
| `free_after_init` min / max | 1398.1 / 1398.1 MiB |
| Unique token SHA per workload | 1 each (23/23 baseline-equal) |
| Aggregate decode drift | **−0.03%** (first 3 vs. last 3 iterations) |
| Result | **PASS** |

Per-workload mean decode throughput during soak:

| Workload | Decode tok/s (min–max) | Drift |
|---|---:|---:|
| essay | 130.5 (130.4–130.6) | −0.01% |
| code | 251.0 (250.7–251.1) | −0.02% |
| edit | 360.3 (359.7–360.5) | −0.09% |
| agent_short | 186.7 (186.4–186.8) | −0.02% |

## 8. Build and unit gates

- **0 bytes of spill stores/loads** across all ptxas-reported CUDA functions on the reference `sm_86` build.
- No stray AVX-512 instructions outside runtime-dispatched host regions; AVX-512 VNNI / AVX2 / scalar parity checks pass.
- Unit and integration binaries in the repository:
  - `citrus_elastic_kv_test` (Elastic KV / VMM behavior)
  - `citrus_portability_test` (CPU dispatch and digest parity)
  - `citrus_server_host_test` (HTTP framing, tokenizer, chat template, tools, streaming)
  - `citrus_gguf_test` (GGUF loader/dequant/parity; requires downloaded GGUF + EXL3 models)
  - `citrus_p2a_test` (kernel/dense/MoE unit checks; requires EXL3 model)
  - `citrus_vision_test` (vision parity; requires mmproj or EXL3 visual weights)
  - `citrus_p5e1a_test`, `citrus_p5e1b_test` (MTP/EXL3 schema checks; require EXL3 model)

## 9. Limitations and open checks

- **EXL3 drift:** a separate public-benchmark A-B-A drift check on EXL3 `tg512@8K` measured −4.09% repeat drift (outside the ±3% gate), while the 8-minute EXL3 soak showed +0.39% drift. See [BENCHMARKS.md](BENCHMARKS.md).
- **Q3_K WikiText-2 PPL:** 6.55007 vs. ~6.50–6.51 cluster; reported verbatim above.
- **EXL3 hot-expert sensitivity:** PPL and outputs can shift at hot-expert boundaries; keep the planner profile consistent when comparing runs.
- **Coverage:** the listed checks are from the reference Qwen4-35B-A3B release. Broader third-party model/quantization coverage is on the roadmap.
