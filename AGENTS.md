# AGENTS.md — Contributor & Coding-Agent Guardrails

Operational contract for humans and coding agents working in this repository.
Read this file first, then the task-specific doc (`docs/SETUP.md`,
`docs/API.md`, `docs/BUILDING.md`, `docs/SERVER.md`, `docs/MODELS.md`,
`docs/BENCHMARKS.md`, `docs/QUALITY.md`).

## Project at a glance

CitrusMaxima v1.0 is an original, clean-room C++20 + CUDA inference engine for
two flagship model families:

1. **Qwen4-35B-A3B** (hybrid GDN/QSA Mixture-of-Experts) — checkpoints:
   GSQ-RCO `Q3_K` (262,144 ctx) and EXL3 `4.17bpw_h5_ng8` (131,072 ctx).
2. **Mistral 5 Nano / NemoChonk-95B-A7B-Preview** — checkpoints:
   GSQ-RCO `IQ3_S` and `IQ3_XXS` (204,800 ctx each).

Target hardware: **NVIDIA Ampere `sm_86`, 16 GB+ VRAM** (reference build and
verification on RTX A5000 Laptop 16 GB). On 24 GB+ Ampere cards (RTX 3090,
RTX A5000 Desktop) the engine scales via larger hot-expert residency and
Elastic KV; 24 GB+ is not separately benchmarked. Smaller 8–12 GB cards are
not primary targets; Blackwell (`sm_120`) and Hopper (`sm_90`) are untested.
No PyTorch, no cuBLAS, no Python in the inference path.

## Repository map

| Path | Role |
|---|---|
| `src/runtime/` | Qwen4-35B-A3B engine: `citrus_engine.{h,cu}`, DFlash2 drafter, MTP drafter, HC norm |
| `src/m5/` | Mistral 5 Nano engine: model/quant, prefill module, GPU decode, MTP drafter, Pixtral vision, Tekken tokenizer, sampler, `m5_server.cpp`, host-down sidecar generator |
| `src/server/` | Dependency-free HTTP server + OpenAI-compatible API, Qwen4 tokenizer, prefix-anchor cache, JSON utilities, host tests |
| `src/vision/` | Shared image decode (`stb_image`) and Qwen4 vision tower / multimodal preparation |
| `src/format/` | GGUF and EXL3/safetensors loaders |
| `src/kernels/` | CUDA kernels (GDN, QSA, dense/GEMM, MoE, etc.) + CPU AVX-512/AVX2/scalar backends |
| `src/memory/` | Elastic KV VMM allocator and VRAM planner |
| `src/spec/`, `src/common/`, `src/cli/`, `src/reference/` | Speculative-decoding helpers, shared utilities, Qwen4 CLI, CPU reference paths |
| `scripts/` | `build.sh`, `download_models.sh`, `start_citrus_server.sh`, `start_m5_server.sh`, `stop_m5_server.sh`, `check_public_hygiene.py`, `smoke_fresh_clone.sh`, `make_social_preview.py` (delegates to `tools/make_brand_assets.py`) |
| `tools/` | `citrus_monitor.py` (Pomelo Terminal Cockpit Dashboard v2), `make_brand_assets.py`, `render_ansi_to_png.py` |
| `configs/` | `expert_freq_balanced.bin` — calibrated expert placement asset (read-only) |
| `bench/` | Tests, self-checks, bundled tokenizer (`tiktoken.model`) and eval sample |
| `docs/` | `SETUP.md`, `API.md`, `BUILDING.md`, `SERVER.md`, `MODELS.md`, `ARCHITECTURE.md`, `QUALITY.md`, `BENCHMARKS.md`, `BENCHMARKS_METHODOLOGY.md`, `assets/` |

## Agent setup contract (exact commands)

Run from the repository root. Build first so `build/m5_host_down_sidecar`
exists before Mistral 5 downloads.

```bash
./scripts/build.sh
./scripts/download_models.sh --list
./scripts/download_models.sh q3k                     # Qwen4 Q3_K (~40 GB): + mmproj + DFlash2
# or: ./scripts/download_models.sh exl3              # Qwen4 EXL3 (~42 GB)
# or: ./scripts/download_models.sh m5-iq3s m5-extras # Mistral 5 IQ3_S + sidecar + MTP + Pixtral (~70 GB)
# or: ./scripts/download_models.sh m5-iq3xxs m5-extras

./scripts/start_citrus_server.sh q3k --no-dashboard  # 127.0.0.1:8088 · qwen4-35b-a3b
curl -fsS http://127.0.0.1:8088/health
# or: ./scripts/start_m5_server.sh --no-dashboard    # 127.0.0.1:8080 · nemochonk
#     curl -fsS http://127.0.0.1:8080/health
```

- **Non-interactive automation:** always pass `--no-dashboard` or set
  `CITRUS_NO_DASHBOARD=1`. Launchers also skip the dashboard automatically when
  stdin/stdout are not TTYs; they return after `/health` returns HTTP 200
  (up to ~4 min Qwen4 / ~3 min M5).
- **Stop:** Mistral 5 → `./scripts/stop_m5_server.sh` (`--pidfile`, `--port`
  fallback). Qwen4 → `kill "$(cat logs/citrus_server_live.pid)"` (launcher
  replaces a previous `citrus_server` on the same port automatically).
- **Logs / PIDs:** under `<repo>/logs/` (`citrus_server_live.log`,
  `citrus_server_live.pid`, `m5_server.log`, `m5_server.pid`).
- **Default bind is `127.0.0.1`** for both servers. `--host 0.0.0.0` exposes the
  endpoint: Qwen4 has no built-in auth; Mistral 5 requires an explicit
  `M5_API_KEY` for non-loopback binds (launcher refuses without one). Clients
  send `Authorization: Bearer <key>` on `/v1/*`; `/health` and `/stats` remain
  unauthenticated.
- **Final locked launcher defaults:**
  - Qwen4: `--hybrid-mode int8 --kv-mode k6v4rot --cuda-graph --dynamic-hot 0
    --chunk 2048 --elastic-kv 1 --prefix-anchors 8
    --expert-profile configs/expert_freq_balanced.bin
    --drafter dflash2+suffix --dflash2-dir models/dflash2`,
    `--max-seq-len 262144` (q3k) / `131072` (exl3).
  - Mistral 5: `--max-ctx 204800 --kv-mode k8v4rot --batch-prefill-max 256
    --gpu-suffix-max 64 --default-max-tokens 16384`, MTP-3 + suffix
    (`--drafter mtp --draft-tokens 3 --draft-p-min 0.5`), int8 host-down
    sidecar, `OMP_NUM_THREADS=8 M5_HOST_POOL=0 M5_TWO_STREAM=1 M5_HOST_PIN=1
    M5_HOST_SPIN_US=0`.
- **Download targets:** `models/gsq-rco-q3-k/` (Q3_K + mmproj),
  `models/qwen4-exl3-4.17bpw/`, `models/dflash2/`, `models/nemochonk-iq3s/`
  (IQ3_S + shared MTP/mmproj/Pixtral), `models/nemochonk-iq3xxs/` (IQ3_XXS +
  sidecar). Use `--models-dir DIR` or `CITRUS_MODELS_DIR` to relocate; see
  `docs/MODELS.md` for exact file names/SHA-256 and `docs/SETUP.md` for the full
  env table.

## Build

```bash
./scripts/build.sh
```

- Release CMake + Ninja into `build/` (or `CITRUS_BUILD_DIR`); default
  `CITRUS_CUDA_ARCHS=86`.
- Overrides: `CITRUS_BUILD_DIR`, `CITRUS_BUILD_TYPE`, `CITRUS_CUDA_ARCHS`,
  `CUDA_HOME`.
- `CITRUS_ENABLE_TEST_HOOKS=0` is the default. Only a build with
  `CITRUS_ENABLE_TEST_HOOKS=1` compiles the M5 deterministic test hook
  (`M5_SERVER_ENABLE_TEST_HOOK=1` + `m5_test_scripted_text` request field) into
  `citrus_m5_server` for regression tests. Never enable it in release builds.
- Primary outputs: `build/citrus_server`, `build/citrus_m5_server`,
  `build/citrus_cli`, `build/citrus_m5`, `build/m5_host_down_sidecar`,
  `build/citrus_server_host_test`, `build/citrus_m5_sampler_test`,
  `build/m5_prefill_bench`, `build/citrus_m5_vision_test`, plus the Qwen4 GPU
  test targets (`docs/BUILDING.md`).

### Zero-spill rule (hard requirement)

Every CUDA kernel compiled for CitrusMaxima must report **0 bytes stack frame,
0 bytes spill stores, 0 bytes spill loads** in `ptxas -v` output. Builds use
`-Xptxas=-O3,-v`; inspect the build log and reject any kernel with non-zero
spills. Do not hide spills by disabling `-v` output or lowering optimization
flags. Final v1.0 builds (Wave 6B/7A/7B) pass with 0 nonzero spill records.

## Tests and acceptance gates

### Host-only (no GPU required)

```bash
./build/citrus_server_host_test --tiktoken bench/tiktoken.model
# expected: SERVER_HOST_TEST: PASS

./build/citrus_m5_sampler_test
# expected: all checks passed, failures=0
```

CI (`.github/workflows/host-tests.yml`) compiles and runs both with
`g++ -std=c++20` (no CUDA). These must pass on every change.

### Zero-GPU smoketest and public hygiene

```bash
./scripts/smoke_fresh_clone.sh --with-host-tests   # SMOKE_FRESH_CLONE: PASS
python3 scripts/check_public_hygiene.py             # markers + cmake-closure + markdown-links PASS
python3 tools/make_brand_assets.py --check          # BRAND_ASSET_CHECK: PASS (Pillow + NumPy)
```

### GPU self-checks (run only on an idle GPU)

```bash
./build/m5_prefill_bench --model models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --selftest
# expected: selftest: PASS (15 checks, 0 failures on Wave 6B)

./build/citrus_m5_vision_test --mmproj models/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --validate
./build/citrus_m5_vision_test --mmproj models/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --selftest

./build/citrus_gguf_test \
  --gguf models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --exl3 models/qwen4-exl3-4.17bpw \
  --tokens bench/eval_corpus.tokens.u32

./build/citrus_qsa_g1_test
./build/citrus_vision_test --mmproj models/gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf --geometry-test
./build/citrus_elastic_kv_test
./build/citrus_portability_test
./build/citrus_p2a_test --model models/qwen4-exl3-4.17bpw
```

### Final locked v1.0 quality gates (must not regress)

| Model / gate | Measured | Requirement |
|---|---:|---|
| Qwen4 Q3_K WikiText-2 matched-slice PPL (8×2048, stride 1024) | **2.90975489** | ≤ 2.9112 |
| Qwen4 EXL3 WikiText-2 matched-slice PPL (8×2048, stride 1024) | **2.91097674** | ≤ 2.9196 |
| Qwen4 `det_2x` | True (Q3_K essay128/code256/64K; EXL3 essay128/32K/64K) | True |
| M5 IQ3_S WikiText-2 PPL (32×2048) | **6.0463524317** | ≤ 6.050 (thin 0.0036 margin) |
| M5 IQ3_S eval7 PPL | **2.8325186403** | exact |
| M5 IQ3_XXS WikiText-2 PPL (32×2048) | **6.0805354221** | ≤ 6.0806 |
| M5 NIAH `k8v4rot` (4K/64K/128K × d10/50/90) | **9/9 PASS** | 9/9 |
| M5 `m5_prefill_bench --selftest` | 15 checks, 0 failures | PASS |
| ptxas spill stores / loads (all final builds) | **0 B / 0 B** | 0 B |

### Exactness / parity gates

These invariants must stay green whenever kernels, samplers, anchor/snapshot
caches, vision paths or server code change:

- **Deterministic greedy parity** (`temperature: 0`): cold vs warm/prefix-restored
  requests produce bit-identical completions. Golden token SHAs and probes:
  `docs/QUALITY.md`.
- **Lossless speculation**: DFlash2, MTP and suffix drafting use exact greedy
  argmax / exact stochastic rejection sampling; deterministic text probes must
  match non-speculative output.
- **Prefix anchors and M5 session snapshots**: restore must produce
  bit-identical completions vs a cold prefill.
- **Server vs CLI**: deterministic server output matches the CLI engine output.
- **Vision**: encoder parity checks pass; repeated images hit the vision cache
  with identical tokens; multimodal prefix reuse is exact.
- **Sampling determinism**: fixed seed / greedy behavior is reproducible.
- **M5 `k8v4rot`:** compressed KV; greedy tokens can drift vs fp16 (top-1
  matches, logits max_abs 0.308; bit-exactness vs fp16 is not claimed).
  Determinism is required within a fixed KV/config.

Never weaken, skip, or fake a correctness or quality check. Report **measured**
numbers strictly separated from projections or estimates, and record the
binary/commit/profile context for any benchmark claim.

## Benchmark and documentation contract

- Canonical final v1.0 numbers live in `docs/BENCHMARKS.md`; quality gates in
  `docs/QUALITY.md`; profile/provenance rules in
  `docs/BENCHMARKS_METHODOLOGY.md`; release summary in `RELEASE_NOTES_v1.0.md`.
- All v1.0 benchmark tables use the **paired thermal-locked profile**:
  RTX A5000 Laptop 16 GB (`sm_86`), GPU 1,335 MHz / 115 W, CPU 64% (RAPL
  45/65 W), greedy `temperature=0`, `cached=0` verified on every task, 12 s
  cooldown between engines. Capped and uncapped profiles are never mixed in one
  table; no stale/older-wave numbers may replace the final locked numbers.
- Stock baselines and versions: Seppia v0.8.5, llama.cpp 1.2.0-dev b13735
  (commit `fd36a77cf`), Strata q4-lite 0.1.94, QEngine 2.7.3 (git `f5d940ad`),
  Basalt-Ampere v0.12.0 (git `e3d51bc9`), Public NInfer-all
  `2026-12-22.4+212fa94`. Label different checkpoints explicitly and never make
  a cross-quantization claim.
- Do not edit `docs/assets/charts/*.png` by hand; regenerate charts from the
  results JSON. Brand assets are reproducible via
  `python3 tools/make_brand_assets.py --generate --ansi <frame>`; the legacy
  `scripts/make_social_preview.py` delegates to that tool.

## Launchers and runtime contract

| Model | Launch | Default endpoint | Served model id | Context | Default KV |
|---|---|---|---|---|---|
| Qwen4 Q3_K | `./scripts/start_citrus_server.sh q3k` | `127.0.0.1:8088` | `qwen4-35b-a3b` | 262144 | `k6v4rot` |
| Qwen4 EXL3 | `./scripts/start_citrus_server.sh exl3` | `127.0.0.1:8088` | `qwen4-35b-a3b-exl3` | 131072 | `k6v4rot` |
| Mistral 5 IQ3_S | `./scripts/start_m5_server.sh` | `127.0.0.1:8080` | `nemochonk` | 204800 | `k8v4rot` |
| Mistral 5 IQ3_XXS | `M5_QUANT=iq3xxs ./scripts/start_m5_server.sh` | `127.0.0.1:8080` | `nemochonk` | 204800 | `k8v4rot` |

- **Readiness check:** `curl -fsS http://127.0.0.1:8088/health` (Qwen4) or
  `curl -fsS http://127.0.0.1:8080/health` (Mistral 5). Both launchers block
  only until `/health` returns 200 (up to ~4 min Qwen4 / ~3 min M5) and then
  return.
- **Dashboard:** the **Pomelo Terminal Cockpit Dashboard v2**
  (`tools/citrus_monitor.py`, Python 3.10+ stdlib) auto-attaches on
  interactive TTYs; press `q` to detach (server keeps running);
  `--no-dashboard` or `CITRUS_NO_DASHBOARD=1` disables it. See
  `docs/SETUP.md` and `docs/SERVER.md`.

### Launcher environment overrides

- **Qwen4 (`start_citrus_server.sh`):** `CITRUS_ROOT`, `CITRUS_MODELS_DIR`,
  `CITRUS_BUILD_DIR`, `CITRUS_BIN`, `CITRUS_LOG_DIR`, `CITRUS_HOST`,
  `CITRUS_PORT`, `CITRUS_DRAFTER` (`none|dflash2|dflash2+suffix|mtp`),
  `CITRUS_DFLASH2_DIR`, `CITRUS_TOKENIZER`, `CITRUS_EXPERT_PROFILE`,
  `CITRUS_Q3K_MODEL`, `CITRUS_Q3K_MMPROJ`, `CITRUS_EXL3_MODEL`,
  `CITRUS_MAX_SEQ_LEN`, `CITRUS_NO_DASHBOARD`.
- **Mistral 5 (`start_m5_server.sh`):** `M5_QUANT` (`iq3s`/`iq3_s` or
  `iq3xxs`/`iq3_xxs`), `M5_MODEL`, `M5_SIDECAR`, `M5_MTP`, `M5_MMPROJ`,
  `M5_HOST`, `M5_PORT`, `M5_MAX_CTX`, `M5_KV_MODE` (`fp32|fp16|k8v4rot`),
  `M5_BATCH_PREFILL_MAX`, `M5_GPU_SUFFIX_MAX`, `M5_API_KEY`,
  `M5_OMP_NUM_THREADS`, `M5_HOST_POOL`, `M5_HOST_SPIN_US`, `M5_HOST_PIN`,
  `M5_TWO_STREAM`, `M5_DRAFT_TOKENS`, `M5_DRAFT_P_MIN`,
  `M5_DEFAULT_MAX_TOKENS`, `M5_BIN`, `M5_PIDFILE`, `M5_LOG`; shared
  `CITRUS_ROOT`, `CITRUS_MODELS_DIR`, `CITRUS_BUILD_DIR`, `CITRUS_LOG_DIR`,
  `CITRUS_NO_DASHBOARD`.
- **Engine env knobs (documented in `docs/SERVER.md`):** `Q4_CPU_ISA`,
  `Q4_ELASTIC_KV`, `Q4_T8_MARGIN`, `Q4_T8_MARGIN_MIN_CTX`, `Q4_PLE_MLOCK`,
  `Q4_EXL3_XHOST_FP16`, `Q4_EXL3_PARTIAL_FP16`, `Q4_EXL3_PARTIAL_FP16_DECODE`;
  `M5_SESSION_SLOTS`, `M5_SESSION_MAX_GB`, `M5_PROMPT_END_SLOTS`,
  `M5_MTP_SUFFIX`, `M5_HOST_POOL`, `M5_TWO_STREAM`, `M5_HOST_SPIN_US`,
  `M5_HOST_PIN`, `OMP_NUM_THREADS`, `M5_NO_MODULE_WARMUP`.
- Model files live under `<repo>/models/` by default.

## Known limits (do not silently change these contracts)

- Queueing is single-sequence oriented (`queue.max_queue: 1`); concurrent
  requests serialize (Mistral 5 uses a fair FIFO admission queue).
- Vision embedding cache is **RAM-only**, bounded at 16 entries / 256 MiB, and
  not persisted across restarts.
- Vision `image_url` accepts data URIs, server-side local paths, `file://` and
  raw base64; remote `http(s)` URLs are rejected.
- Mistral 5 host-down sidecar is optional: without it the launcher falls back
  to `--no-sidecar` (slower host offload).
- Mistral 5 session snapshot ring defaults to 8 slots / 10 GiB host RAM
  (`M5_SESSION_SLOTS`, `M5_SESSION_MAX_GB`); 128 GB host RAM is recommended at
  200K context.
- Qwen4 multimodal requests participate in the prefix-anchor machinery (same as
  text requests); Mistral 5 multimodal prompts use content-hash synthetic image
  span ids so anchors/snapshots never collide across different images.
- `reasoning_effort`: Qwen4 `off|low|high|xhigh`; Mistral 5 `low|high|max`.
- Mistral 5 IQ3_S PPL is 6.046352 vs the 6.050 gate (thin margin); IQ3_XXS is
  faster than IQ3_S decode at 1K/4K/8K/32K/64K but slower at 16K/128K/200K.
- No Anthropic `/v1/messages` endpoint; Claude Code requires an
  Anthropic↔OpenAI proxy. Qwen4 has no built-in auth (loopback default);
  Mistral 5 requires `M5_API_KEY` for non-loopback binds.
- Blackwell and Hopper are untested; 8–12 GB GPUs are not primary targets.

## DO NOT

- Do not run GPU benchmarks, GPU tests, or a second model server while a live
  production server is using the same GPU.
- Do not change CPU turbo (`no_turbo`), GPU clocks, or power caps unless
  explicitly instructed; if a measurement was taken under non-default caps,
  label it as such.
- Do not edit `configs/expert_freq_balanced.bin` — it is a calibrated placement
  asset; treat it as read-only.
- Do not run `git add`, `git commit`, `git push`, force-push, or rewrite
  history without explicit owner approval.
- Do not delete files or directories without explicit approval (audit first:
  list exactly what would be removed, then act).
- Do not add private markers (LAN IPs, home-directory paths, usernames,
  internal hostnames/codenames, temp/scratch paths, API tokens) to public
  docs, scripts, code, or configs. `python3 scripts/check_public_hygiene.py`
  must report 0 hits.
- Do not weaken, skip, or fake correctness/quality checks, and do not present
  projected numbers as measured.
- Do not copy code from third-party inference engines (see Clean-room policy).
- Do not commit `models/`, `logs/`, `build/`, `experiments/`, or generated
  sidecar files to the repository.

## Clean-room policy & third-party licenses

- The engine, CUDA kernels, loaders, servers and tools are original
  implementations. Do not copy, vendor, or link code from llama.cpp/ggml,
  ExLlamaV3, Seppia, Strata, NInfer, PyTorch, or other inference engines.
- Disclosed third-party components: `src/vision/stb_image.h` (public
  domain/MIT) and generated Unicode tables in
  `src/m5/m5_tokenizer_unicode.inc` (MIT, generated from llama.cpp
  `src/unicode-data.cpp`; attributed in `THIRD_PARTY_NOTICES.md`).
- Any new third-party asset or dependency requires a license review plus an
  entry in `THIRD_PARTY_NOTICES.md` and, when applicable, `NOTICE`.
- Referencing external engines by name/version for benchmark comparison is
  fine; copying their code is not.

## Machine-checkable acceptance (before handing off a change)

```bash
./scripts/build.sh
./scripts/smoke_fresh_clone.sh --with-host-tests
python3 scripts/check_public_hygiene.py
# if a CUDA GPU is free:
./build/m5_prefill_bench --model \
  models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --selftest
```

- Confirm the build log shows zero ptxas spill stores/loads for every kernel.
- For documentation or script changes, run `python3 scripts/check_public_hygiene.py`
  (private markers, CMake closure, Markdown links) and require all three PASS.
- Keep `scripts/make_social_preview.py` delegating to `tools/make_brand_assets.py`;
  verify `python3 tools/make_brand_assets.py --check` remains PASS if brand
  assets or the dashboard emblem change.
- Report results as: files modified, exact commands run, measured results,
  remaining limitations, and decisions needed.
