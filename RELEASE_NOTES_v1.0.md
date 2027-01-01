# CitrusMaxima v1.0 — Release Notes

**Release date:** 2027-01-01
**Engine:** CitrusMaxima v1.0 — original C++20 + CUDA inference engine (no PyTorch, no cuBLAS, no Python in the inference path)
**Reference hardware:** NVIDIA RTX A5000 Laptop 16 GB (`sm_86`, 48 SMs) · Intel Xeon W-11955M (8C/16T, AVX-512 VNNI) · 128 GB DDR4-3200 · Ubuntu 24.04 · CUDA 12.8 runtime / 13.x driver
**Benchmark profile:** paired thermal-locked laptop profile — GPU 1,335 MHz / 115 W, CPU 64% (RAPL 45/65 W), greedy `temperature=0`, `cached=0` verified, 12 s cooldown between engines — see [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md).

**Subject binaries (final locked builds):**

| Component | Build / SHA-256 |
|---|---|
| Qwen4 Q3_K (`citrus_server`, Wave 7A clean build) | sha256 `0797523eea87470f…`; `citrus_cli` sha256 `d638c1c9db723aed…` |
| Qwen4 EXL3 (`citrus_server`, Wave 7B clean build) | sha256 `6255cad0409e51b0…`; `citrus_cli` `21d8da067535a0f2…`; `citrus_gguf_test` `8837da85cde2f9bb…`; `citrus_qsa_g1_test` `9a8c12f03db97b4e…`; `citrus_server_host_test` `f7ce5c8bde88bf17…` |
| Mistral 5 (`citrus_m5_server`, Wave 6B + E2E stop-telemetry fix) | sha256 `8ba4b683e7ad1a563c216a0ce2c0408656b015f9f29f428d92354f3c487ca639` (benchmark run `9b3c6cd7…`; post-fix telemetry-only patch); `citrus_m5` `edcfd5e199fa366ec452aebbd5fa5a857ec9ab4382c304d9db49245cd7336d82`; `m5_prefill_bench` `07fae7388104bc243e5d3080d79c61829b0c4c73758c527cb1fa398b47589ad6`; `citrus_m5_sampler_test` `e38ab780e82cd70c2d1171f32eaadade62fa109fc1e6287d87c6fb0dfbac4082` |

## Highlights

- **Qwen4-35B-A3B on 16 GB VRAM**
  - `Q3_K` (3.700 bpw): **256K context** completed (261,760 prompt + 128 generated); **2,779.3 / 2,772.8 / 2,804.9 / 2,791.5 / 2,736.2 / 2,494.9 tok/s** prefill and **155.3 / 167.0 / 157.2 / 147.7 / 166.2 / 120.0 tok/s** decode at 4K / 16K / 32K / 64K / 128K / 256K; **239.2 tok/s** decode on `code512`.
  - `EXL3 4.17bpw`: **128K context** on 16 GB; **2,203.1 / 2,208.1 / 2,154.7 / 2,085.4 / 1,956.0 tok/s** prefill and **138.3 / 137.7 / 120.1 / 104.0 / 120.7 tok/s** decode at 4K / 16K / 32K / 64K / 128K.
- **Mistral 5 Nano / NemoChonk-95B-A7B on 16 GB VRAM**
  - `IQ3_S` (3.357 bpw): **200K context** completed (200,015 prompt + 128 generated); **2,368.0 / 2,248.0 / 2,046.5 tok/s** prefill and **72.2 / 70.4 / 67.8 tok/s** decode at 64K / 128K / 200K; **107.2 tok/s** decode on `essay128`.
  - `IQ3_XXS` (3.109 bpw): **200K context**; **2,372.4 / 2,256.6 / 2,062.1 tok/s** prefill and **73.6 / 67.1 / 63.2 tok/s** decode at 64K / 128K / 200K.
- **Context-window advantage:** 256K native context on Qwen4 `Q3_K` and 200K on both Mistral 5 checkpoints on a single 16 GB GPU. Most stock baselines cap at ≤ 128K; stock Seppia v0.8.5 refuses the Mistral 5 128K prompt with a KV-pool growth error. Basalt-Ampere v0.12.0 also reached 256K/200K using converted `.basalt` packs.
- **Quality gates PASS on the final locked binaries:**
  - Qwen4 `Q3_K`: WikiText-2 matched-slice PPL **2.90975489** (≤ 2.9112), `det_2x=True`, 0 ptxas spills.
  - Qwen4 `EXL3`: PPL **2.91097674** (≤ 2.9196), `det_2x=True` at essay128/32K/64K, 0 ptxas spills.
  - Mistral 5 `IQ3_S`: WikiText-2 PPL **6.0463524317** (≤ 6.050), eval7 PPL **2.8325186403** exact, NIAH `k8v4rot` **9/9 PASS**, selftest 15/15, sampler PASS, 0 ptxas spills.
  - Mistral 5 `IQ3_XXS`: WikiText-2 PPL **6.0805354221** (≤ 6.0806), 0 ptxas spills.
- **No PyTorch, no cuBLAS, no Python in the inference path.** Original loaders, kernels, speculative decoding, multimodal vision, OpenAI-compatible servers and the Pomelo Terminal Cockpit Dashboard v2.

## Four flagship checkpoints & memory requirements

| Family | Checkpoint | Served model id | Max ctx (16 GB) | Upstream retention (publisher card) | Disk | Vision & Drafters |
|---|---|---|---:|---|---:|---|
| Qwen4-35B-A3B | GSQ-RCO `Q3_K` (`3.70 bpw`) | `qwen4-35b-a3b` | 262,144 | **99.8%** 4-bench avg vs BF16 ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)) | ~40 GB | BF16 `mmproj` · DFlash2+suffix |
| Qwen4-35B-A3B | EXL3 `4.17bpw_h5_ng8` | `qwen4-35b-a3b-exl3` | 131,072 | **KLD 0.0471**, PPL `1.4637` vs BF16 `1.43985` ([turboderp](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3)) | ~42 GB | Native 6-bit vision · DFlash2+suffix |
| Mistral 5 Nano | GSQ-RCO `IQ3_S` (`3.36 bpw`) | `nemochonk` | 204,800 | **99.9%** 5-bench avg vs official MXFP4 ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)) | ~70 GB | Pixtral Q8_0 `mmproj` · MXFP4 MTP-3+suffix |
| Mistral 5 Nano | GSQ-RCO `IQ3_XXS` (`3.11 bpw`) | `nemochonk` | 204,800 | **99.8%** 5-bench avg vs official MXFP4 ([ISTA-DASLab](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)) | ~67 GB | Shared Pixtral `mmproj` · MXFP4 MTP-3+suffix |

**Minimum VRAM + Host RAM by context window (`64K / 128K / 200K / 256K`):**

| Checkpoint | 64K (VRAM / RAM) | 128K (VRAM / RAM) | 200K (VRAM / RAM) | 256K (VRAM / RAM) |
|---|---|---|---|---|
| **Qwen4 `Q3_K`** | **16 GB** *(15.35 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** *(15.78 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** / **32 GB** min *(48–64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB mmap · 64 GB rec)* |
| **Qwen4 `EXL3`** | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB `Q4_PLE_MLOCK=0` · 64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB `Q4_PLE_MLOCK=0` · 64 GB rec)* | **24 GB+** *(16 GB caps @ 128K)* | **24 GB+** *(16 GB caps @ 128K)* |
| **Mistral 5 `IQ3_S`** | **16 GB** *(15.27 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.80 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max)* |
| **Mistral 5 `IQ3_XXS`** | **16 GB** *(15.26 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.79 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max)* |

Exact download URLs, file sizes, SHA-256 checksums and licenses: [docs/MODELS.md](docs/MODELS.md). Quick download: `./scripts/download_models.sh q3k`, `exl3`, `m5-iq3s m5-extras`, or `m5-iq3xxs m5-extras`.

## Measured performance (final locked profile)

All values below are fresh measurements under the paired thermal-locked profile (GPU 1,335 MHz / 115 W, CPU 64%, greedy `temperature=0`, `cached=0`, batch 1); full tables, TTFT, workloads, per-engine roster and thermal records are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Context | Qwen4 Q3_K prefill / decode (tok/s) | Qwen4 EXL3 prefill / decode (tok/s) | M5 IQ3_S prefill / decode (tok/s) | M5 IQ3_XXS prefill / decode (tok/s) |
|---:|---:|---:|---:|---:|
| 1K | — | — | 381.3 / 84.9 | 402.5 / 91.1 |
| 4K | 2,779.3 / 155.3 | 2,203.1 / 138.3 | 1,186.6 / 76.8 | 1,172.1 / 80.6 |
| 8K | — | — | 1,630.2 / 72.5 | 1,641.4 / 76.8 |
| 16K | 2,772.8 / 167.0 | 2,208.1 / 137.7 | 1,992.3 / 82.6 | 1,999.7 / 70.3 |
| 32K | 2,804.9 / 157.2 | 2,154.7 / 120.1 | 2,178.3 / 74.2 | 2,209.4 / 75.2 |
| 64K | 2,791.5 / 147.7 | 2,085.4 / 104.0 | 2,368.0 / 72.2 | 2,372.4 / 73.6 |
| 128K | 2,736.2 / 166.2 | 1,956.0 / 120.7 | 2,248.0 / 70.4 | 2,256.6 / 67.1 |
| 200K | — | — | 2,046.5 / 67.8 | 2,062.1 / 63.2 |
| 256K | 2,494.9 / 120.0 | — | — | — |

**Cross-engine summary (same profile; see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for all 17 configurations and exact versions):**

- **Track 1** (`Qwen4-35B-A3B`): CitrusMaxima `Q3_K` has the highest measured decode at 4K, 16K, 32K, 128K and 256K; Seppia v0.8.5 leads 64K decode (158.5 vs 147.7 tok/s) but its prefill collapses from 3,565.2 tok/s at 4K to 669.4 at 128K. Basalt-Ampere v0.12.0 leads 64K–256K prefill (3,618.5 / 3,593.1 / 3,478.1 tok/s); QEngine 2.7.3 A-KF leads 4K–32K prefill (3,488.2–3,694.3 tok/s) on a different checkpoint. CitrusMaxima `EXL3` beats Strata 0.1.94 at every context and beats llama.cpp b13735 at 4K/16K, while remaining 0.3–1.3% below llama.cpp at 32K/64K/128K prefill.
- **Track 2** (`Mistral 5 Nano`): CitrusMaxima holds the highest measured decode at every context 1K–200K (`IQ3_XXS` at 1K/4K/8K/32K/64K; `IQ3_S` at 16K/128K/200K). Both checkpoints beat Basalt-Ampere prefill at every context 1K–200K and beat NInfer-all at 16K (1,992.3/1,999.7 vs 1,890.5 tok/s) and 64K (2,368.0/2,372.4 vs 2,344.4 tok/s); NInfer-all (4.25 bpw MXFP4, different checkpoint) leads 4K/8K/32K/128K prefill (2,424.7 tok/s at 128K). Seppia v0.8.5 fails the 128K prompt (KV pool growth refused); only CitrusMaxima and Basalt-Ampere complete the 200K prompt.

### Benchmark fairness & disclosure notes

Every baseline engine ran under the identical locked thermal/clock profile (`1,335 MHz / 115 W` GPU, `64%` CPU cap, `temperature=0`, `cached=0`), with all 17 exact verbatim command lines published in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#7-reproducing-measurements).

**Where peer engines had extra VRAM/config headroom:**
- **Vision projectors loaded on CitrusMaxima, disabled on other engines:** CitrusMaxima kept full multimodal projectors resident (`903 MB` Qwen4 BF16 `mmproj`; `1.83 GB` Mistral 5 Pixtral Q8_0 `mmproj`) during benchmarks, whereas Seppia and Basalt-Ampere ran with `--no-vision` on Track 1 and llama.cpp / NInfer-all / QEngine ran text-only.
- **Larger allocated context windows on CitrusMaxima:** CitrusMaxima initialized **262K** (`Q3_K`) and **204.8K** (`M5`) upfront on 16 GB VRAM, while Seppia, llama.cpp, QEngine, and NInfer-all allocated **131K** (and Strata sized `--max-context` per task).
- **Best verified drafter & KV config per engine:** Every baseline engine ran with its fastest working public settings (Seppia DFlash2 + `kv=seal2` / MTP sidecar; Basalt-Ampere DFlash2 + `kv=int8`/`fp8`; NInfer-all `MTP-2 + lookup-8 + FP8 KV + prefill-chunk 4096`; QEngine `plain`, `MTP`, and `DFlash2`/`auto`; Strata native `.pack` + `--spec 4 --prefill auto`; llama.cpp `-ngl 99 --moe-cache-fit -fa on -ctk q8_0 -ctv q8_0`, and plain on M5 after verifying llama.cpp MTP was slower at `26.0 vs 35.8 tok/s`).
- **Strict zero-PPL-loss guardrails on CitrusMaxima:** Qwen4 retains exact 2-pass hi/lo FP16 MoE MMA (`PPL 2.9098 / 2.9110`, `det_2x=True`) rather than lower-precision single-pass shortcuts; Mistral 5 passes `NIAH 9/9` and bit-exact `eval7`.

**Disclosed cross-engine nuances:**
- **Distinct checkpoints where GGUF is unsupported:** QEngine Track 1 (`A-KF 4.13 bpw`), QEngine Track 2 (official `MXFP4 4.25/5.06 bpw`), NInfer-all (`MXFP4 4.25 bpw`), Strata (`UD-Q4_K_XL 5.51 bpw`), and CitrusMaxima `EXL3` (`4.17 bpw`) use distinct weight formats; exact `bpw` and versions are labeled on every chart legend and table.
- **Basalt-Ampere `.basalt` packs:** Converted from the identical GSQ-RCO `Q3_K` / `IQ3_S` GGUF files via Basalt's converter (`--compat-bf16` on Track 1; Track 2's converted MTP accepted `0%` drafts, so plain `--spec 0` was measured).
- **KV compression & suffix drafting:** CitrusMaxima uses `k6v4rot` (Qwen4) and `k8v4rot` (Mistral 5, PPL + NIAH `9/9` verified) alongside Seppia `seal2`, Basalt `int8`/`fp8`, NInfer `fp8`, and llama.cpp `q8_0`. CitrusMaxima's lossless prompt-suffix drafter (`dflash2+suffix` / `mtp+suffix`, analogous to NInfer `--lookup-ngram 8` and QEngine `MTP+lookup`) contributes `0` hits on Q3_K 32K–128K random contexts and accelerates repetitive/code tasks.
- **Tokenizer rendering differences (Track 2):** Mistral 5 chat-template token counts differ slightly by engine (`4,111 vs 4,261` at 4K; `122,014 vs 128,133` at 128K); each engine's `tok/s` is computed from its own actual prompt token count.

## What's new in v1.0

- **Qwen4-35B-A3B engine:** GGUF GSQ-RCO `Q3_K` and EXL3 `4.17bpw_h5_ng8` loaders, custom GDN/QSA/HC/MoE kernels, Elastic KV via CUDA VMM, Tree-DFlash2 + suffix and native MTP drafting, BF16 `mmproj` and native EXL3 vision, prefix anchors.
- **Wave 7A (Qwen4 Q3_K):** static deterministic T=8 score-margin policy below 96K (`t8_margin=1.16`, `min_ctx=8192`; env `Q4_T8_MARGIN`, `Q4_T8_MARGIN_MIN_CTX`) — +1.30% 64K decode with bit-identical tokens; PPL 2.90975489, `det_2x=True`, 0 spills.
- **Wave 7B (Qwen4 EXL3):** Elastic KV cursor determinism, PLE n-gram mlock/prefetch (`Q4_PLE_MLOCK`), cold-expert batch 16→32, FP16 `x_host` PCIe transfers and FP16 cold partial outputs (`Q4_EXL3_XHOST_FP16`, `Q4_EXL3_PARTIAL_FP16`, `Q4_EXL3_PARTIAL_FP16_DECODE`), blocking-sync prefill waits, Elastic prefill clamp, GGUF-scoped T=8 margin, worker idle backoff. Net vs Wave 6A: 4K/16K/32K/64K/128K prefill +13.3/+10.6/+9.4/+9.8/+10.4%; 32K/64K/128K decode +17.9/+16.7/+38.5%; PPL 2.91097674; `det_2x=True` at essay32K/64K; 0 spills.
- **Mistral 5 Nano engine:** first-class GSQ-RCO `IQ3_S`/`IQ3_XXS` support, MXFP4 MTP-3 + suffix decoding, Pixtral Q8_0/BF16 vision, Tekken tokenizer from GGUF, `k8v4rot` KV default, host-down sidecar, prefix anchors and session snapshots up to 204,800 context.
- **Wave 6B (Mistral 5):** vectorized `k8v4rot` attention/indexer, persistent `M5Gpu`/shared expert pool, merged DSA top-k + adaptive verify model, low-confidence hot-cache blend rework, prefill host pre-staging (1400 MiB, `M5_PF_KEEP_MB=768`, `M5PF_CPU_SAFETY=1.15` server), MTP tail observe window 1024. Quality gates: IQ3_S PPL 6.0463524317, eval7 2.8325186403, IQ3_XXS 6.0805354221, NIAH 9/9, selftest 15/15, sampler PASS, 0 spills.
- **Servers & tooling:** dependency-free OpenAI-compatible HTTP servers (Qwen4 :8088, Mistral 5 :8080) with SSE streaming, tool calling, `reasoning_content`, vision data URIs, CORS preflight, prefix KV caching, Prometheus `/metrics` (Qwen4), optional Bearer auth (`M5_API_KEY`, required for non-loopback Mistral 5 binds), accurate `stop`-sequence telemetry (`status:"ok"` / `prefill_tok_s` preserved on stop hits), and the **Pomelo Terminal Cockpit Dashboard v2** (`tools/citrus_monitor.py`, auto-attach on TTY, `q` detach, `--no-dashboard` disable).
- **4-Model End-to-End Verification:** All four flagship checkpoints (`Qwen4 Q3_K`, `Qwen4 EXL3`, `Mistral 5 IQ3_S`, `Mistral 5 IQ3_XXS`) verified end-to-end with OpenCode across multimodal vision, multi-tool code inspection, pure code generation, real session compaction (non-empty summaries, 0 `(none)` template failures), post-compaction recall + tool execution, CORS/auth/SSE/stop-sequence API smoke, and live Pomelo dashboard telemetry (`0` HTTP 5xx, `0` tool errors, `0` spills).
- **Documentation & brand:** rewritten [README.md](README.md), [docs/SETUP.md](docs/SETUP.md) (human + agent contract), [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md), [docs/MODELS.md](docs/MODELS.md), [docs/SERVER.md](docs/SERVER.md), [docs/API.md](docs/API.md), [docs/BUILDING.md](docs/BUILDING.md), [docs/QUALITY.md](docs/QUALITY.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [AGENTS.md](AGENTS.md); unified Pomelo brand assets (`docs/assets/pomelo.png`, `social_preview.png`, `dashboard_v2_overview.png`, four charts) and `scripts/make_social_preview.py` now delegates to `tools/make_brand_assets.py`.
- **Harness configs:** copy-paste configurations for OpenCode, Claude Code / OpenAI-compatible proxies, Cline / Roo Code, Continue, Aider, Open WebUI, `curl`, and the Python OpenAI SDK in [README.md](README.md) and [docs/SETUP.md](docs/SETUP.md).

## Install and verify in 30 seconds

**Build first** so the Mistral 5 host-down sidecar generator exists before downloading models. On Ubuntu 24.04, install the Hugging Face CLI inside a virtual environment (system `pip` is PEP 668-managed):

```bash
git clone https://github.com/semcarceri/citrusmaxima.git && cd citrusmaxima
./scripts/build.sh

python3 -m venv .venv && . .venv/bin/activate
pip install -U "huggingface_hub[cli]"

# Pick one or more bundles
./scripts/download_models.sh q3k                  # Qwen4 Q3_K (~40 GB)
./scripts/download_models.sh exl3                 # Qwen4 EXL3 (~42 GB)
./scripts/download_models.sh m5-iq3s m5-extras    # Mistral 5 IQ3_S + sidecar
./scripts/download_models.sh m5-iq3xxs m5-extras  # Mistral 5 IQ3_XXS

# Start a server (loopback 127.0.0.1 by default; --no-dashboard for automation)
./scripts/start_citrus_server.sh q3k              # http://127.0.0.1:8088
# ./scripts/start_m5_server.sh                    # http://127.0.0.1:8080

curl -fsS http://127.0.0.1:8088/health && echo
curl -fsS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":64,"reasoning_effort":"off","temperature":0}'
```

Verify the checkout and toolchain with:

```bash
./scripts/smoke_fresh_clone.sh --with-host-tests     # SMOKE_FRESH_CLONE: PASS
python3 scripts/check_public_hygiene.py              # markers + cmake-closure + markdown-links PASS
./build/citrus_server_host_test --tiktoken bench/tiktoken.model   # SERVER_HOST_TEST: PASS
./build/citrus_m5_sampler_test                       # failures=0
```

See [docs/SETUP.md](docs/SETUP.md) for client integrations and the agent setup contract, [docs/SERVER.md](docs/SERVER.md) for flags/defaults, and [docs/BUILDING.md](docs/BUILDING.md) for build options and self-tests.

## Known limitations

- Serving is single-sequence oriented (`queue.max_queue: 1`); concurrent requests serialize (Mistral 5 uses a fair FIFO admission queue).
- The vision embedding cache is RAM-only (16 entries / 256 MiB) and resets on restart; remote `http(s)` image URLs are rejected (use data URIs or server-side paths).
- Mistral 5 host-down sidecar is generated locally (~24–26 GB, ~45 s on the reference CPU) and is not hosted on Hugging Face; without it the server runs `--no-sidecar` (slower host offload).
- Mistral 5 session snapshots live in host RAM; 128 GB RAM is recommended for 200K context multi-session use.
- Mistral 5 IQ3_S PPL passes the 6.050 gate with a thin 0.0036 margin; `k8v4rot` is compressed KV (greedy parity per config, but tokens can drift vs fp16: top-1 matches, logits max_abs 0.308; bit-exactness vs fp16 not claimed). IQ3_XXS is faster than IQ3_S decode at 1K/4K/8K/32K/64K but slower at 16K/128K/200K.
- Qwen4 EXL3 caps at 131,072 context on 16 GB (Q3_K reaches 262,144). EXL3 16K decode is 137.7 tok/s vs 139.1 in the pre-Wave-7B build (−1.0%) due to a prefill-numerics trajectory shift; FP16 decode partials are +3.3% faster than FP32 on the same build.
- Long-context long-prefill tasks run near the 88 °C CPU target under the locked 64% profile (peak 87 °C on the final CitrusMaxima curves); schedule 256K/200K sweeps in a cool window and monitor temperatures.
- Default bind is loopback `127.0.0.1`. Qwen4 has no built-in authentication; Mistral 5 requires `M5_API_KEY` for non-loopback launcher binds. See [SECURITY.md](SECURITY.md).
- RTX 3090 / 24 GB scaling is not separately benchmarked in this release: 24 GB provides more KV headroom, while Qwen4 Q3_K with speculative decoding and `k6v4rot` already keeps 256/256 experts hot on 16 GB.
- Blackwell (`sm_120`) and Hopper (`sm_90`) are untested; 8–12 GB GPUs are not primary targets.
- No Anthropic `/v1/messages` endpoint: Claude Code requires an Anthropic↔OpenAI proxy.

## Reproducibility and provenance

Charts and measurements follow [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md). Every table carries the paired thermal-locked profile and exact engine/checkpoint version; final quality gates and golden hashes are recorded in [docs/QUALITY.md](docs/QUALITY.md). Raw benchmark JSON (`generated_utc 2026-12-31T22:36:22Z`) is archived with the release artifacts; values not measured are shown as `—` or `fail`, never estimated.

CitrusMaxima source code is licensed under Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); third-party notices and model licenses are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/MODELS.md](docs/MODELS.md).
