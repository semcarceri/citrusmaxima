# AGENTS.md — Contributor & Coding-Agent Guardrails

Compact operational contract for humans and coding agents working in CitrusMaxima.
Read this first, then consult only the task-specific doc under `docs/` (`SETUP.md`, `BUILDING.md`, `MODELS.md`, `SERVER.md`, `API.md`, `BENCHMARKS.md`, `BENCHMARKS_METHODOLOGY.md`, `QUALITY.md`, `ARCHITECTURE.md`, `ROADMAP.md`).

## Project at a glance

Clean-room C++20 + CUDA LLM inference engine (Apache-2.0; no PyTorch, no cuBLAS, no Python in the inference path) targeting **NVIDIA Ampere (`sm_86`, 16 GB+ primary reference)** across **three isolated model families / five checkpoints**:

1. **Qwen4-35B-A3B** (`src/runtime/`, `src/kernels/`, `src/server/`) — GSQ-RCO `Q3_K` (`262,144` ctx, `:8088`, `qwen4-35b-a3b`) & EXL3 `4.17bpw_h5_ng8` (`131,072` ctx, `qwen4-35b-a3b-exl3`).
2. **Mistral 5 Nano / NemoChonk-95B-A7B** (`src/m5/`) — GSQ-RCO `IQ3_S` & `IQ3_XXS` (`204,800` ctx, `:8080`, `nemochonk`).
3. **Muse Glimmer 1.5 30B** (`src/mg/`, graduated v1.1 M7/M8) — GSQ-RCO `IQ3_XXS` (`262,144` measured / `65,536` default ctx, `:8090`, `muse-glimmer-1.5-30b`, `0.1.0-m8`).

## Repository map

| Path | Role |
|---|---|
| `src/runtime/`, `src/kernels/`, `src/memory/`, `src/spec/` | Qwen4 runtime, CUDA kernels (GDN, QSA, dense, MoE), CPU AVX-512/AVX2/scalar backends, Elastic KV VMM, speculation |
| `src/m5/` | Isolated Mistral 5 Nano engine, MTP drafter, Pixtral vision, Tekken tokenizer, `m5_server.cpp`, sidecar tool |
| `src/mg/` | Isolated Muse Glimmer 1.5 engine, W8A8 prefill, DFlash-2 + suffix, host-RAM prefix reuse, dynamic vision, `mg_server.cpp` |
| `src/server/`, `src/vision/`, `src/format/`, `src/cli/`, `src/common/`, `src/reference/` | Qwen4 HTTP server & host tests, shared image decode & Qwen4 vision, GGUF/EXL3 loaders, CLI, utilities, CPU references |
| `scripts/`, `tools/`, `configs/`, `bench/`, `docs/` | Build/download/launch/hygiene scripts, Pomelo dashboard (`tools/citrus_monitor.py`) & brand generator, read-only `configs/expert_freq_balanced.bin`, tests & tokenizer (`bench/tiktoken.model`), documentation |

Keep model families strictly isolated: do not entangle `src/m5/` or `src/mg/` with Qwen4 edits unless the task explicitly spans families, and never add cross-family `#include` leaks.

## Hard quality & build gates (must not regress)

- **Zero-spill CUDA rule:** Every `sm_86` kernel must compile with **0 bytes spill stores / 0 bytes spill loads** under `-Xptxas=-O3,-v`. Run a **clean rebuild** of modified targets before certifying (incremental builds can hide spills in untouched TUs).
- **Locked quality gates (see `docs/QUALITY.md`):**
  - **Qwen4 `Q3_K`:** WikiText-2 matched-slice `8×2048` PPL `≤ 2.9112` (locked `2.90975489`), `det_2x=True`, NIAH `9/9`, `citrus_gguf_test` 215/215, `citrus_qsa_g1_test` 0 failures.
  - **Qwen4 `EXL3`:** WikiText-2 PPL `≤ 2.9196` (locked `2.910977` / `2.905330`), `det_2x=True`, NIAH `9/9`.
  - **Mistral 5 `IQ3_S` / `IQ3_XXS`:** WikiText-2 `32×2048` PPL `≤ 6.050` (`6.046352`) / `≤ 6.0806` (`6.080535`), `eval7` `2.832519`, NIAH `k8v4rot` `9/9`, `m5_prefill_bench --selftest` 15/15, `citrus_m5_sampler_test` 0 failures.
  - **Muse Glimmer 1.5 `IQ3_XXS`:** WikiText-2 PPL `≤ 7.0091` (`6.986003` fp16 / `6.992948` `k8v4rot`), teacher-forced `63/63` (`fp16`), `det_2x=True`, NIAH `9/9`, M8 stochastic TVD `< 0.01`, 0 MiB idle vision & prefix-cache VRAM delta, all 5 `citrus_mg_*_test` PASS.
- **Locked benchmark discipline (`docs/BENCHMARKS_METHODOLOGY.md`):** Greedy `temperature=0`, `cached=0` verified per cell, thermal-locked profile, never present projections as measured results, and use **bold only for best-in-column** in public comparison tables. Keep public docs community-friendly and neutral toward other engines.

## DO NOT

- Do not run GPU benchmarks, GPU tests, or a second model server while a live server or another job is using the GPU.
- Do not change CPU turbo (`no_turbo`), GPU clocks, or power caps unless explicitly instructed; label any non-default caps.
- Do not edit `configs/expert_freq_balanced.bin` (read-only calibrated asset).
- Do not run `git add`, `git commit`, `git push`, force-push, or rewrite history without explicit owner approval.
- Do not delete files or directories without auditing and confirming first.
- Do not commit `models/`, `logs/`, `build/`, `experiments/`, `.modulator/`, or generated sidecars, and never leak private markers (LAN IPs, home paths, usernames, hostnames, API tokens) into public files.
- Do not weaken, skip, or fake correctness/quality/spill checks.
- **Clean-room rule:** Never copy, vendor, or link code from `llama.cpp`/`ggml`, ExLlamaV3, Seppia, Strata, Basalt, QEngine, NInfer, or PyTorch. Disclosed exceptions (`stb_image.h`, generated Unicode tables in `src/m5/m5_tokenizer_unicode.inc`) are documented in `THIRD_PARTY_NOTICES.md`.

## Machine-checkable acceptance (before handoff)

```bash
./scripts/build.sh                             # verify 0 B spill stores / 0 B spill loads in ptxas -v
./scripts/smoke_fresh_clone.sh --with-host-tests
python3 scripts/check_public_hygiene.py        # markers + cmake-closure + markdown-links (all 3 PASS)
```

- Keep `scripts/make_social_preview.py` delegating to `tools/make_brand_assets.py`; run `python3 tools/make_brand_assets.py --check` if brand assets or the cockpit emblem change.
- Report handoffs concisely as: files modified, exact commands run, measured results, remaining limitations, and decisions needed.
