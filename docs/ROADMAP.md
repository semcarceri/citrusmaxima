# CitrusMaxima Roadmap — The Ampere-Native Specialist

**Status:** Living roadmap · **Last updated:** 2027-01-02  
**Positioning:** CitrusMaxima is **not** a general-purpose "run every model on every vendor" runtime. It is a **purpose-built, zero-spill CUDA inference engine engineered to be the engine of choice for NVIDIA Ampere (`sm_80` / `sm_86`) owners** — from 8 GB and 12 GB consumer cards up through 16 GB laptops and 24 GB+ workstations.

---

## 1. Why Ampere Is Our Moat

Modern peer engines increasingly optimize around **FP8** (Ada `sm_89`, Hopper `sm_90`) and **NVFP4 / MXFP4** (Blackwell `sm_100` / `sm_120`). NVIDIA Ampere (`sm_80` / `sm_86` — RTX 3060 / 3060 Ti / 3070 / 3070 Ti / 3080 / 3080 Ti / 3090 / 3090 Ti, RTX A2000 / A4000 / A4500 / A5000 / A6000, A30, A100) has **no native FP8 or FP4 Tensor Cores**. Instead, Ampere's hardware strengths are:

- **2× INT8 Tensor Cores** (`mma.m16n8k32.s32.s8.s8.s32`) and **4× INT4 Tensor Cores** (`mma.m16n8k64.s32.s4.s4.s32`) over FP16 TC
- High-throughput **`dp4a`** integer dot products and **`cp.async`** shared-memory staging
- Mature CUDA Virtual Memory Management (`cuMemCreate` / `cuMemMap`) on consumer cards

General-purpose FP8/FP4-first engines either emulate those formats on Ampere or leave substantial throughput and context headroom unused. CitrusMaxima leans directly into Ampere's actual silicon: native 2–4 bit quantized GEMV/GEMM (`Q3_K`, `IQ3_S`, `IQ3_XXS`, `EXL3`), rotated sub-byte KV caches (`k6v4rot` / `k8v4rot`), CUDA VMM Elastic KV, lossless speculation, and zero-idle-VRAM dynamic vision — all enforced with a strict **zero-register-spill `sm_86` release gate**.

---

## 2. Six Specialized Lanes (What We Build)

Every engineering investment in CitrusMaxima must deepen one of these six lanes:

| Lane | Focus | Why It Matters for Ampere Owners |
|---|---|---|
| **L1 — High Decode & Prefill Speed** | Leading single-user decode tok/s and prefill throughput (TTFT) across 4K–256K contexts via `sm_86` CUDA graphs, blocked FP16/INT8-TC GEMM, `Bk=64` FlashAttention, and zero-SMEM register-fed verify kernels | Delivers top-tier interactive generation speed and fast long-prompt ingestion on GA104/GA102 hardware |
| **L2 — Ampere-Native Extreme Quantization** | Hand-tuned, zero-spill `sm_86` `dp4a`, INT8-TC, and INT4-TC kernels for 2–4 bit MoE & dense formats (`Q3_K`, `IQ3_S`, `IQ3_XXS`, `EXL3`, 13-type GSQ-RCO) | Extracts maximum tokens/sec per watt on Ampere without needing FP8/FP4 Tensor Cores |
| **L3 — Long Context on Consumer VRAM** | Elastic KV VMM (with hot-expert tail lending), FWHT-rotated compressed KV (`k6v4rot` / `k8v4rot`), exact prefix anchors, and session snapshots | Delivers 64K–256K native context on 16 GB today and 32K–128K on 8 GB / 12 GB tiers |
| **L4 — Lossless Speculative Decoding** | Target-verified heterogeneous drafters (Tree-DFlash2, MXFP4 MTP-3, 5-layer bidirectional DFlash-2, Suffix n-gram) with exact greedy/rejection sampling & dynamic verify width `T` | 3–4.6× decode speedups with zero output-distribution compromise |
| **L5 — Zero-Idle-VRAM Dynamic Multimodal** | Host-mmap `mmproj` encoders streamed layer-by-layer through a single transient GPU workspace + SHA-256 host-RAM embedding LRU cache | Full vision capability with `0 MiB` permanent weight residency so VRAM stays reserved for weights and KV |
| **L6 — Host-Down / PCIe-Tiered MoE** | Frequency-calibrated hot-expert GPU arenas + AVX-512/AVX2/scalar host-down sidecars + pinned two-stream overlap | Runs 35B–95B sparse MoE models cleanly on 8–16 GB GPUs paired with 32–128 GB system RAM |

### Explicit Non-Goals (What We Refuse to Chase)

Staying the best engine for Ampere owners requires saying **no** to scope that turns CitrusMaxima into an "overall" engine:

- **No generic 200-model graph interpreter or compiler IR** — flagship model families keep concrete, hand-tuned execution paths.
- **No HIP / SYCL / Metal / multi-vendor backends** — CUDA-only, Ampere-first (`sm_80` / `sm_86` reference; `sm_89`+ compiles cleanly as a multi-arch fatbin without diluting Ampere optimization).
- **No distributed / multi-node / tensor-parallel execution** — single-GPU, single-workstation focus.
- **No Blackwell NVFP4-first or FP8-first kernel track** — we only claim support for architectures we validate on real hardware.
- **No dynamic plugin ABI, continuous batching, or multi-model server processes** — preserving single-sequence determinism, zero decode allocations, and exact prefix/snapshot guarantees.

---

## 3. Architecture Evolution: Preserve the Kernels, Clean the Seams

Having now shipped **three structurally distinct model families** cleanly isolated from one another — **Qwen4 35B-A3B** (hybrid MoE + GDN + PLE), **Mistral 5 / NemoChonk 95B-A7B** (hybrid MoE + GDP + indexed attention), and **Muse Glimmer 1.5 30B** (dense SWA + global NoPE + 13-type GSQ-RCO + DFlash-2 + dynamic vision) — we have real empirical evidence of what to share and what to keep model-specific:

- **Keep model-owned (never flatten):** attention/recurrent state equations (GDN, QSA, GDP, SWA), custom quantized GEMV/GEMM schedules, hidden-tap/KV rollback logic, drafter internals, and tokenizers/chat templates.
- **Extract incrementally (math-neutral host & codec seams only):**
  1. `RuntimeOptions` + read-only preflight manifest validator — single validated config & memory plan before any `cudaMalloc` (NVCC-free).
  2. Unified `/health`, `/stats`, `/metrics`, and `--api-key` auth contract across all three servers, fronted by a single `citrus serve <model>` CLI.
  3. `citrus_suffix_host` + exact rejection sampler — one shared n-gram suffix ring and lossless verification sampler.
  4. `citrus_kv_codec` + shared `VramBudget` / VMM arena — one verified `k8v4rot` / FWHT-256 codec and budget-aware allocator across all families (with full `citrus_http_host` transport consolidation deferred until telemetry and `citrus serve` stabilize).

Rule of thumb: **zero virtual dispatch or indirection inside the token decode loop**, and every extraction must pass bit-identical golden output checks and zero new ptxas spills.

---

## 4. Targeting 8 GB, 12 GB, 16 GB, and 24 GB+ Ampere GPUs

Over half of active desktop/laptop NVIDIA GPUs sit in the **8 GB** and **12 GB** VRAM tiers (RTX 3060 12 GB, RTX 3060 Ti / 3070 / 3070 Ti 8 GB, RTX 3080 10/12 GB, RTX 3080 Ti 12 GB, RTX A2000 12 GB). Expanding CitrusMaxima from its 16 GB reference to first-class 8 GB and 12 GB support is a top priority.

### 4.1 Physical VRAM-Capping Reference Harness

Our 16 GB RTX A5000 Laptop (`sm_86`, GA104, 48 SM, 4 MiB L2, 433–448 GB/s) can serve as a rigorous physical reference for smaller Ampere cards using a **two-layer capping harness**:

1. **Hard physical VRAM pad (`--vram-cap-mib 8192 | 12288`):** At process startup before engine initialization, reserve `free_idle - target_usable` via `cudaMalloc` + `cudaMemset` (forcing physical page commitment) so the CUDA driver physically enforces real 8 GB (`~7.4 GiB` usable) or 12 GB (`~11.2 GiB` usable) memory limits, catching hidden graph, workspace, or driver-pool allocations.
2. **Soft planner budget (`--vram-budget-mib <N>`):** Wired into every family's memory planner (removing the current 15,970 MiB fallback in Qwen4's planner) so the engine automatically sizes hot-expert arenas, KV limits, prefill chunk sizes, drafter residency, and vision resolution caps instead of OOMing.

**Hardware fidelity & honest disclosure contract:**

| Target Ampere GPU | Specs vs 16 GB A5000 Reference | What a VRAM-Capped A5000 Validates |
|---|---|---|
| **RTX 3070 8 GB** | 46 SM, 4 MiB L2, 448 GB/s (~1:1 silicon & BW match) | Memory fit, KV/expert residency, OOM safety, **and near-1:1 throughput** |
| **RTX 3060 Ti 8 GB** | 38 SM, 4 MiB L2, 448 GB/s (same BW, 0.79× SM) | Exact memory fit + near-1:1 decode bandwidth; conservative prefill disclosure |
| **RTX 3070 Ti / 3080 / 3080 Ti** | 48–80 SM, 608–912 GB/s (1.4–2.1× faster) | Exact memory fit + **conservative lower bound** on throughput |
| **RTX 3060 12 GB** | 28 SM, 3 MiB L2, 360 GB/s (0.58× SM, 0.80–0.83× BW) | Exact memory fit, KV sizing, host-down traffic, OOM safety; **throughput disclosed as A5000-capped upper bound** (never labelled as measured RTX 3060) |
| **RTX 3090 / 3090 Ti / A5000 Desktop / A6000 (24 GB+)** | 64–84 SM, 768–1,008 GB/s | Upside tier: full residency unlock, higher context & vision resolution caps |

### 4.2 Planned Ampere VRAM Tier Matrix

| VRAM Tier | Usable Budget | Supported / Planned Flagship Configurations |
|---|---|---|
| **8 GB** (`RTX 3060 Ti / 3070 / 3070 Ti`) | `~7.4 GiB` | • **Mistral 5 IQ3_XXS** via host-down sidecar (~1.0–1.5 GiB hot arena, 32K–64K `k8v4rot` KV, MTP off)<br>• **New 8 GB Lightweight Lane:** smaller same-family / 2-bit dense & MoE checkpoints (~3–5.5 GiB weights) with 32K–128K `k8v4rot` KV + lossless speculation<br>• *(Optional)* Qwen4 host-down expert sidecar |
| **12 GB** (`RTX 3060 12G / 3080 12G / 3080 Ti / A2000 12G`) | `~11.2 GiB` | • **Mistral 5 IQ3_XXS / IQ3_S** (~2.0–2.5 GiB hot arena, 64K–128K `k8v4rot`, dynamic vision, optional MTP)<br>• **Muse Glimmer 1.5 30B IQ3_XXS** (9.32 GiB weights+SWA; ≤64K without DFlash or ≤8K with DFlash, dynamic vision capped at ≤512 merged tokens)<br>• **Qwen4 35B Q3_K** once host-down expert tier lands (~7–8 GiB hot arena, 64K+ `k6v4rot`) |
| **16 GB** *(Primary Reference)* | `~15.6 GiB` | • **Qwen4 35B Q3_K** (256K `k6v4rot`, DFlash2+Suffix, dynamic vision) & **EXL3 4.17** (128K)<br>• **Mistral 5 IQ3_S / IQ3_XXS** (200K `k8v4rot`, MTP-3+Suffix, dynamic Pixtral)<br>• **Muse Glimmer 1.5 30B IQ3_XXS** (128K–256K `k8v4rot`, DFlash-2+Suffix, dynamic zero-idle vision) |
| **24 GB+** (`RTX 3090 / 3090 Ti / A5000 Desktop / A6000`) | `~23+ GiB` | • Full-resident unlocks across all three families (expanded hot-expert arenas, larger M5 session-snapshot rings, 256K+ DFlash headroom, higher dynamic vision `max_merged_tokens`) |

---

## 5. Phased Release Roadmap

Every release phase enforces the same non-negotiable release gates: **0 ptxas register spills on `sm_86`**, **locked-profile paired benchmarks**, **PPL / NIAH / parity quality gates**, **`smoke_fresh_clone.sh --with-host-tests` PASS**, and **`check_public_hygiene.py` 3× PASS**.

### v1.1 — Muse Glimmer 1.5 Graduation & Long-Context Throughput Pack *(L1 + L2 + L3 + L4)* — **complete (M7; M8 live-session pack)**
- **Ship Muse Glimmer 1.5 30B `IQ3_XXS` out of preview:**
  - W8A8 coarse-group INT8-TC prefill (`G=64` lossless default; higher groups only if PPL ≤ 7.0091, 63/63 top-1, and NIAH 9/9 pass).
  - Token-shared FP16-TC `M=16` `k8v4rot` global verify attention (eliminating the 8× KV over-read at 64K–256K).
  - Zero-SMEM 16-lane/row shuffle-fed MMA verify GEMM (closing the gap toward the M=1 bandwidth floor).
  - Confidence-gated dynamic verify width `T ∈ {4..16}` + DFlash-2 draft/commit graph fusion + FP64 precomputed RoPE table.
  - Controlled same-tail 32K/64K/128K acceptance evaluation + HiDraft-style distant-page injection if long-context acceptance drop persists.
  - Resolve the 128K `M=16`-vs-`M=1` verify FP near-tie parity item and publish Track 3 benchmarks (4K → 256K).

  **Milestone 6 measured status:** kvv2 token-shared verify attention **shipped default** (16/16 bit-identical parity; −2.6% verify step at 128K T=16, −4.1% at 256K; 5–9% attention gain — the kernel is instruction-bound, not KV-bandwidth bound). fv16 shuffle verify GEMM **not shipped and removed in M7** (slower than fsr on all 13 types, 1.05–1.59×). DFlash-2 fast path + shared FP64 RoPE + fused topk **shipped** (draft 8.607 ms test / 10.5–11.3 ms spec; 128-gen oracle 5.2917 prose / 12.7000 code exact). Confidence-gated adaptive verify-T **shipped default** (buckets {4,6,8,10,12,16}; byte-identical to fixed T=16 at 4K–64K and 256K; +16.2% at 128K wt2, +8.1% at 256K wt2). Controlled same-tail evaluation **done**: code-tail acceptance flat (10.2→11.1) across 4K–256K, prose-tail non-monotone (2.6–3.1 at 32K–128K, 10.2 at 256K) — no 2048-window length cliff, acceptance follows generated-text repetition; HiDraft-style distant-page injection **not needed for this effect / still open**.

  **Milestone 7 graduation status (complete):** Muse Glimmer 1.5 30B `IQ3_XXS` graduated out of preview in v1.1. Track 3 charts (`track3_mg_prefill_ctx.png`, `track3_mg_decode_ctx.png`) and a locked-profile `llama.cpp b13735` baseline (plain fp16/q8_0/q4_0 KV + DFlash-2 fp16/q8_0 KV, 4K–128K, fits 16 GB) are published in BENCHMARKS.md §8; the dead Way-2/fv16 verify headers and `MG_VERIFY_IMPL` switch were removed (0 ptxas spills retained); the commit path graph-capture experiment was measured and **not shipped** (host enqueue 0.035 ms vs 1.13–1.40 ms GPU streaming per call — cannot reach the 0.4 ms target); live `:8090` UX E2E passed (multi-turn, all reasoning efforts + invalid 400, mid-stream cancellation, stop/max_tokens/include_usage, dynamic vision MISS/HIT + `--no-vision` parity, monitor headless probe). Still open: persistent multi-anchor/disk session snapshots, 128K wt2 near-tie (@125 adaptive T / @185 FP64 RoPE), bit-exact M=16-vs-M=1 alignment, `k8v4rot` teacher 62/63 (fp16 protocol 63/63).

  **Milestone 8 live-session pack status (complete; server `0.1.0-m8`):** exact stochastic DFlash-2 top-16 proposal + sparse `min(1,p/q)` rejection/residual (T=0.7/1.0 TVD 0.00516/0.00514; greedy path bit-identical, 128/128 oracle 5.2917/12.7000); single prompt-end host-RAM anchor snapshot (SWA+DFlash rings, 118 MiB host / 0 MiB VRAM) with `warm`/`partial_swa`/`cold` incremental prefix reuse (`q_skip` CTA alignment; `partial_swa` logits bit-identical max_abs 0, `warm` greedy tokens bit-identical); persistent order-16 suffix ring (92 checks PASS); `/stats` records `temperature/top_p/top_k` + truthful cache fields. Measured locked profile: Rank 2 A/B 4K prose T=1.0 20.77→29.95 tok/s / T=0.7 20.78→35.71 tok/s; 4K code T=1.0 99.08 tok/s (mean_len 11.545); ~19K chat T=1.0 26.79→31.42 tok/s; 5-turn 18.3–18.9K T=1.0 live session TTFT cold 16.68 s → 0.455–0.538 s (34,957–40,705 effective tok/s), idle VRAM constant 14,249 MiB, `/stats` 0 timeouts, E2E 54/54; clean build 1,542 records 0 spills; all greedy PPL/teacher/verify/NIAH/oracle gates unchanged. Remaining open: general prose/chat T=1.0 remains ~28–35 tok/s (proposal TV limit), single-slot host anchor only, warm final-logit caveat, OPT-Tree (Rank 3) and fsr UP=2 (Rank 4) not implemented.

### v1.2 — Physical VRAM Cap Harness, 8 GB / 12 GB Ampere Support & Unified Preflight *(L3 + L6)*
- Implement `--vram-cap-mib` (committed `cudaMalloc`+`cudaMemset` pad) + unified `--vram-budget-mib` auto-planner across Qwen4, Mistral 5, and Muse Glimmer.
- **Single NVCC-free `RuntimeOptions` parser + read-only preflight manifest validator:** validate flags, checkpoint metadata, and VRAM fit across all three families before any `cudaMalloc` (with `--dry-run` support).
- **Consistent server contract across all three engines:** align `/health`, `/stats`, `/metrics` (adding Prometheus `/metrics` to Mistral 5), constant-time `--api-key` auth (adding to Qwen4), and `finish_reason: "cancelled"`.
- Wire adaptive hot-expert caps, auto context/chunk clamping, auto drafter toggling, and low-headroom vision caps (`max_merged_tokens ≤ 512`).
- Port Mistral 5's host-down expert sidecar & pinned two-stream prefetch to **Qwen4 Q3_K** so 12 GB (and optionally 8 GB) Ampere owners can run Qwen4 35B-A3B.
- Qualify an **8 GB Lightweight Tier** (smaller same-family / 2-bit checkpoints reusing existing kernels — no 4th architecture needed) and publish clearly labelled `A5000-capped 8 GB / 12 GB` reference tables.

### v1.3 — Unified CLI, Clean CMake Seams & Automated Zero-Spill CI *(Architecture & Operability, Zero Hot-Loop Regression)*
- **`citrus serve <model>` unified front-door CLI:** single command auto-detecting Qwen4, Mistral 5, and Muse Glimmer checkpoints with consistent flags (`--host`, `--port`, `--ctx`, `--vram-budget-mib`, `--api-key`, `--no-vision`, `--drafter`), keeping existing server binaries as backwards-compatible entry points.
- **Static-library CMake refactor + `CMakePresets.json` + `CTest`:** separate true CUDA-free host libraries (`citrus_runtime_host`, `citrus_suffix_host`) from CUDA targets (`citrus_q4`, `citrus_m5`, `citrus_mg`), replace duplicated `-Xptxas=-O3,-v` blocks with a single `INTERFACE` target, support `-DCITRUS_ENABLE_CUDA=OFF` CPU-only builds, and register all host tests under `CTest`.
- **Extract `citrus_suffix_host` + exact rejection sampler** with bit-identical golden token SHAs across all three models.
- **Automated PR CI gates:** run all host tests (adding `citrus_mg_suffix_test`), add an **ASan + UBSan + LSan** host-test job, and add an automated `sm_86` CUDA compile + **0-spill ptxas parser gate** on PRs.

### v1.5 — Prefill, Vision, Codec Seams & Contributor Readiness *(L1 + L2 + L5)*
- Prefill upgrades: vectorized W8A8 dequant (`cvt.rni.sat.s8.f32`), `Bk=64` FlashAttention with pre-folded `log2(e)` for 64K–256K prefill.
- **Extract `citrus_kv_codec` (`k8v4rot` / FWHT-256) + shared `VramBudget` / VMM arena** (POD host seams only; model-owned attention kernels untouched) and evaluate consolidating `citrus_http_host` once `citrus serve` and unified telemetry are battle-tested.
- Consistent dynamic zero-idle-VRAM vision telemetry, SHA-256 RAM LRU caching, and `vision-yield`/`vision-restore` policies across all three families.
- **Project & onboarding hygiene:** add `CHANGELOG.md` and a concise 1-page model-onboarding checklist (probe/prompt contract, golden SHA, PPL/NIAH/0-spill gates) so onboarding a future model family is repeatable without heavy boilerplate.
- Full-residency unlocks and dedicated qualification for **24 GB+ Ampere** cards (RTX 3090 / 3090 Ti / A5000 Desktop / A6000) when hardware-tested.

### v2.0 — Ampere Specialist Milestone & Pre-Built Releases *(All 6 Lanes Complete)*
- Unified, battle-tested **8 GB / 12 GB / 16 GB / 24 GB+ Ampere** tier matrix with automatic hardware-aware defaults, locked paired benchmarks per tier, zero-spill verification, and clean CMake/host-test separation.
- **Ampere distribution packaging:** CI-built `sm_86` Linux release tarballs with `SHA256SUMS.txt` on GitHub Releases and a one-command installer script (`scripts/install.sh`) — making CitrusMaxima effortless to install as the default local inference engine for Ampere GPUs.

---

## 6. Related Documentation

- [MODELS.md](MODELS.md) — Supported checkpoints, SHA-256 hashes, and VRAM/RAM footprint tables
- [ARCHITECTURE.md](ARCHITECTURE.md) — Current engine internals across Qwen4, Mistral 5, and Muse Glimmer 1.5
- [BENCHMARKS.md](BENCHMARKS.md) — Locked-profile measured throughput across contexts
- [QUALITY.md](QUALITY.md) — PPL, NIAH, determinism, and zero-spill verification gates
