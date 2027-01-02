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

- **No generic 200-model graph interpreter, model description language, or compiler IR** — flagship model families keep concrete, hand-tuned execution paths.
- **No shared attention kernel that branches on model family at runtime** — kernels, state equations, and drafter internals stay statically instantiated and model-owned.
- **No HIP / SYCL / Metal / multi-vendor backends** — CUDA-only, Ampere-first (`sm_80` / `sm_86` reference; `sm_89`+ compiles cleanly as a multi-arch fatbin without diluting Ampere optimization).
- **No distributed / multi-node / tensor-parallel execution** — single-GPU, single-workstation focus.
- **No Blackwell NVFP4-first or FP8-first kernel track** — we only claim support for architectures we validate on real hardware.
- **No public C++ plugin ABI, continuous batching, or multi-model server processes** — preserving single-sequence determinism, zero decode allocations, and exact prefix/snapshot guarantees.

---

## 3. Architecture Evolution: Preserve the Kernels, Clean the Seams

Having shipped **three structurally distinct model families** cleanly isolated from one another — **Qwen4 35B-A3B** (hybrid MoE + GDN + PLE), **Mistral 5 / NemoChonk 95B-A7B** (hybrid MoE + GDP + indexed attention), and **Muse Glimmer 1.5 30B** (dense SWA + global NoPE + 13-type GSQ-RCO + DFlash-2 + dynamic vision) — our kernels are our strength while duplicated model-independent host code (three HTTP servers, duplicate GGUF parsers, three tokenizers, two VMM arenas, cross-family header includes, and scattered `getenv` reads) is the main friction when adding the next family.

- **Keep model-owned (never flatten):** attention/recurrent state equations (GDN, QSA, GDP, SWA), custom quantized GEMV/GEMM schedules, hidden-tap/KV rollback logic, and drafter kernels.
- **Consolidate host & contract seams (in order):**
  1. **Security & golden baselines first (`v1.1.1`)** — close local-file/CORS/Host-rebinding exposure across all three servers and record reproducible golden baselines before refactoring.
  2. **Safety net & one serving host (`v1.2`)** — put CTest, CUDA-free host builds, and the `sm_86` spill ratchet on PRs *before* refactoring; port Mistral 5 and Muse Glimmer behind the existing `IGenerationBackend` with per-family `ChatDialect`, unified tokenizer contracts, typed options (no direct `getenv` outside the options module), and `citrus serve` as the single front door (consolidating HTTP transport first rather than wrapping three servers behind a fourth layer).
  3. **Compile-time model contracts, state registry & one VMM (`v1.3`)** — one GGUF/safetensors reader, tensor catalog & codec table with FP64 host oracles, a typed state registry (`Growing KV`, `Ring`, `Recurrent`, `Derived index`, `Host table`, `Drafter state`), one VMM arena (folding `m5_kv_vmm` into `elastic_kv`), logical layer schedules separate from stored layers, and declaration-driven preflight / `--dry-run`.
  4. **Onboarding kit & speculative round driver (`v1.4`)** — templated `run_rounds<Engine, Drafter>`, `citrus probe`, `citrus diff-layers`, `scripts/new_model.py`, synthetic `<2 GB` GPU checkpoints, and `MODEL_ONBOARDING.md`.

### 3.1 Model Family Contract

Every family declares, in host code: its tensors (name, shape, codec, residency), its state (class, size per token, rollback rule), its logical layer schedule, its memory plan, and its chat dialect. Shared host code derives loading, preflight, VMM mapping, snapshots, and serving from these declarations.

Family selection happens once at load (`std::variant` dispatch at startup); decode and prefill are statically instantiated per family. Kernels, state equations, and drafter internals stay model-owned. Virtual calls are allowed **only** at the request boundary (`IGenerationBackend`), and families never include each other's headers.

### 3.2 Performance-Preservation Release Rules

Every architecture refactor must pass these non-negotiable gates before merge (migrate one family at a time, keeping the old path until parity holds):

| Guarantee | Hard Gate |
|---|---|
| **Exactness** | Greedy token & logit hashes unchanged per family; CUDA graph and eager paths agree (`det_2x=True`) |
| **Zero spills** | `0 B` spill stores / `0 B` spill loads across all `sm_86` kernels; per-kernel registers, stack, and shared memory tracked by automated ratchet |
| **Zero hot-loop overhead** | No virtual call, `std::function`, or `getenv` added inside the token/round decode loop |
| **Zero decode allocations** | Zero device or host memory allocation during decode |
| **Memory** | Peak VRAM within 16 MiB of baseline at each context |
| **Throughput** | Median of locked-profile runs within 2% of the paired baseline (zero silent regression) |
| **Build hygiene** | Per-family incremental compile time tracked; zero cross-family `#include` leaks |

---

## 4. Targeting 8 GB, 12 GB, 16 GB, and 24 GB+ Ampere GPUs

Over half of active desktop/laptop NVIDIA GPUs sit in the **8 GB** and **12 GB** VRAM tiers (RTX 3060 12 GB, RTX 3060 Ti / 3070 / 3070 Ti 8 GB, RTX 3080 10/12 GB, RTX 3080 Ti 12 GB, RTX A2000 12 GB). Expanding CitrusMaxima from its 16 GB reference to first-class 8 GB and 12 GB support is built cleanly on the unified VMM and declaration-driven planner (so 8/12 GB planning is implemented once rather than three times).

### 4.1 Physical VRAM-Capping Reference Harness

Our 16 GB RTX A5000 Laptop (`sm_86`, GA104, 48 SM, 4 MiB L2, 433–448 GB/s) serves as a rigorous physical reference for smaller Ampere cards using a **two-layer capping harness**:

1. **Hard physical VRAM pad (`--vram-cap-mib 8192 | 12288`):** At process startup before engine initialization, reserve `free_idle - target_usable` via `cudaMalloc` + `cudaMemset` (forcing physical page commitment) so the CUDA driver physically enforces real 8 GB (`~7.4 GiB` usable) or 12 GB (`~11.2 GiB` usable) memory limits, catching hidden graph, workspace, or driver-pool allocations.
2. **Soft planner budget (`--vram-budget-mib <N>`):** Wired into every family's memory planner (removing hardcoded 16 GB fallbacks) so the engine automatically sizes hot-expert arenas, KV limits, prefill chunk sizes, drafter residency, and vision resolution caps instead of OOMing.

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
| **8 GB** (`RTX 3060 Ti / 3070 / 3070 Ti`) | `~7.4 GiB` | • **Mistral 5 IQ3_XXS** via host-down sidecar (~1.0–1.5 GiB hot arena, 32K–64K `k8v4rot` KV, MTP off)<br>• **New 8 GB Lightweight Lane:** smaller same-family / 2-bit dense & MoE checkpoints (~3–5.5 GiB weights) with 32K–128K `k8v4rot` KV + lossless speculation (also doubles as the `v1.4` onboarding pilot)<br>• *(Optional)* Qwen4 host-down expert sidecar |
| **12 GB** (`RTX 3060 12G / 3080 12G / 3080 Ti / A2000 12G`) | `~11.2 GiB` | • **Mistral 5 IQ3_XXS / IQ3_S** (~2.0–2.5 GiB hot arena, 64K–128K `k8v4rot`, dynamic vision, optional MTP)<br>• **Muse Glimmer 1.5 30B IQ3_XXS** (9.32 GiB weights+SWA; ≤64K without DFlash or ≤8K with DFlash, dynamic vision capped at ≤512 merged tokens)<br>• **Qwen4 35B Q3_K** once host-down expert tier lands (~7–8 GiB hot arena, 64K+ `k6v4rot`) |
| **16 GB** *(Primary Reference)* | `~15.6 GiB` | • **Qwen4 35B Q3_K** (256K `k6v4rot`, DFlash2+Suffix, dynamic vision) & **EXL3 4.17** (128K)<br>• **Mistral 5 IQ3_S / IQ3_XXS** (200K `k8v4rot`, MTP-3+Suffix, dynamic Pixtral)<br>• **Muse Glimmer 1.5 30B IQ3_XXS** (128K–256K `k8v4rot`, DFlash-2+Suffix, dynamic zero-idle vision) |
| **24 GB+** (`RTX 3090 / 3090 Ti / A5000 Desktop / A6000`) | `~23+ GiB` | • Full-resident unlocks across all three families (expanded hot-expert arenas, larger M5 session-snapshot rings, 256K+ DFlash headroom, higher dynamic vision `max_merged_tokens`) |

---

## 5. Phased Release Roadmap

Every release phase enforces the same non-negotiable release gates: **0 ptxas register spills on `sm_86`**, **locked-profile paired benchmarks**, **PPL / NIAH / parity quality gates**, **`smoke_fresh_clone.sh --with-host-tests` PASS**, and **`check_public_hygiene.py` 3× PASS**.

### v1.1 — Muse Glimmer 1.5 Graduation & Long-Context Throughput Pack *(L1 + L2 + L3 + L4)* — **complete (M7; M8 live-session pack; Qwen4 Q3_K Wave 8)**
- **Shipped:** Muse Glimmer 1.5 30B `IQ3_XXS` graduated out of preview with W8A8 `G=64` exact prefill, `kvv2` token-shared verify attention, fast DFlash-2 + FP64 RoPE + fused top-k, confidence-gated adaptive verify-T, dynamic zero-idle-VRAM Q8_0 vision, Track 3 charts + `llama.cpp b13735` baseline, concurrent live `/stats` telemetry, and the M8 live-session pack (`0.1.0-m8`: exact sparse `p/q` stochastic DFlash-2 TVD `0.0051` + 118 MiB host-RAM / `0 MiB` VRAM incremental prefix reuse cutting 5-turn 18.3–18.9K `T=1.0` TTFT `16.68 s → 0.455–0.538 s`). Clean build: `1,542` ptxas records, `0 B` spills; `54/54` live `:8090` E2E PASS.

- **Qwen4-35B-A3B `Q3_K` Wave 8 update (v1.1):** locked Track 1 decode **167.8 / 179.9 / 170.1 / 159.1 / 179.2 tok/s** at 4K–128K (+7.7–8.2% vs v1.0) and **150.2 tok/s @256K** (+25.2%, locked CLI); prefill **2,922.3 / 2,908.0 / 2,880.3 / 2,860.3 / 2,794.9 / 2,532.5 tok/s** (edges Basalt 2,921.5 at 4K; QEngine leads 4K–32K, Basalt leads 64K–256K). #1 Track 1 decode at every context including 64K (159.1 vs Seppia 158.5). Clean 5-target rebuild, 0 B ptxas spills, PPL 2.90975489 (chunk 2048 & 4096), all four locked greedy SHAs bit-exact, NIAH 9/9; updated Track 1 charts.

### v1.1.1 — Security Hardening & Golden Baselines *(Ships First — Zero Architecture Risk)*
- **Close local-file & cross-origin exposure across all three servers (`citrus_server`, `citrus_m5_server`, `citrus_mg_server`):**
  - Deny local file paths and `file://` URLs in `resolve_image_ref_bytes` (`src/vision/image_io.cpp`) unless `--image-root <dir>` is explicitly set, resolving symlinks before the containment check and stopping error responses from echoing full filesystem paths.
  - Emit no `Access-Control-Allow-Origin` header unless `--cors-origin <origin>` is explicitly configured.
  - Validate the HTTP `Host` header against DNS rebinding on all three servers.
  - Add constant-time `--api-key` authentication (`Q4_API_KEY`) to Qwen4 `citrus_server` (matching Mistral 5 and Muse Glimmer).
- **Housekeeping & golden safety baselines:**
  - Remove the byte-identical dead duplicate `src/runtime/hc_norm.cu` (keeping `src/kernels/cuda/hc_norm.cu`) and sync [ARCHITECTURE.md](ARCHITECTURE.md).
  - Record reproducible per-family golden token hashes, logit digests, and SSE transcripts as the baseline for `v1.2–v1.4` refactors.
- **Accept:** automated refusal tests prove local paths, symlink escapes, foreign `Origin` headers, and foreign `Host` headers are rejected on all three servers; golden baselines reproduce bit-identically across two runs.

### v1.2 — Safety Net & One Serving Host *(Architecture Foundation — Before Deep Refactors)* — **complete (certified on Dell `sm_86`)**
- **Shipped & verified:** unified `q4::HttpServer` + `q4::CitrusServer` serving layer behind `IGenerationBackend`, per-family `ChatDialect`, request-boundary tokenizer/chat contracts, and the typed `RuntimeOptions` registry (`server_version`/`config_hash` in `/stats`); `mg_server.cpp` **3,019 → 311 lines** and `m5_server.cpp` **6,971 → 324 lines**; Qwen4 `preserve_thinking` now defaults to `true` matching the GGUF `chat_template`; `citrus serve <model>` live-dispatches all four checkpoints (`qwen4` Q3_K/EXL3, `mistral5` IQ3_S, `muse_glimmer` IQ3_XXS) with `--vram-cap-mib` / `--vram-budget-mib` forwarding; `GET /metrics` Prometheus exposition on all three families (43 metrics, valid text/plain 0.0.4). Clean Dell `sm_86` rebuild: **10,318 ptxas records, 0 B spill stores / 0 B spill loads**; **7/7** `ctest -L cpu` on host-only and ASan+UBSan+LSan presets; **3/3** v1.1.1 golden output SHA-256 parity (two-run reproducible) and **96/96** live 3-family E2E checks PASS.
- **Build, test, and CI safety net (pulled forward ahead of memory refactors):**
  - Static-library CMake refactor + `CMakePresets.json` + `CTest` with `cpu` / `gpu_synth` / `gpu_weights` labels; true CUDA-free host library (`-DCITRUS_ENABLE_CUDA=OFF`) and single `INTERFACE` target for `-Xptxas=-O3,-v`.
  - Automated PR CI: all host tests (including `citrus_mg_suffix_test`), ASan + UBSan + LSan host job, and `sm_86` CUDA compile + **0-spill & resource ratchet** gate.
- **One serving host (`IGenerationBackend`) + `citrus serve`:**
  - Port Mistral 5 and Muse Glimmer onto the existing `IGenerationBackend` interface; extract per-family `ChatDialect` (chat rendering, reasoning efforts, tool parsing, stop tokens), unified tokenizer encode/decode contract (BPE + Tekken), and generic stats/metrics (`/health`, `/stats`, Prometheus `/metrics`, `finish_reason: "cancelled"`).
  - Delete duplicated HTTP server stacks (`m5_server.cpp`, `mg_server.cpp`) and expose `citrus serve <model>` as the unified front door (keeping legacy binary names as thin aliases).
- **Typed options registry & VRAM capping flags:**
  - Replace scattered `getenv` reads with a single typed `RuntimeOptions` registry (name, type, default, stability tier `user | tuning | debug`; resolved config hash logged in `/stats` and benchmark JSON; legacy env aliases retained for one release).
  - Ship `--vram-cap-mib` (committed `cudaMalloc`+`cudaMemset` pad) and `--vram-budget-mib` hooks.
- **Accept:** one HTTP server implementation; recorded SSE transcripts and golden token hashes unchanged across all three families; zero `getenv` calls outside the options module; `ctest -L cpu` and `sm_86` spill ratchet pass on PRs.

### v1.3 — Model Contracts, Unified VMM & 8 GB / 12 GB Ampere Tiers *(L3 + L6)*
- **Tensor catalog & weight codecs:**
  - Unify GGUF and safetensors loading into one reader (removing duplicate `MgGgufFile` and cross-family `mg_tables.h -> m5_tables.h` coupling).
  - Per-family tensor declarations (name pattern, shape, allowed codecs, residency `vram | hot_expert | host_mmap | host_locked`) backed by a central codec table with FP64 host reference decoders.
- **State registry, one VMM arena & logical layer schedules:**
  - Typed state registry (`Growing KV`, `Ring/SWA`, `Recurrent/GDN`, `Derived index`, `Host table/PLE`, `Drafter state`) driving planning, mapping, reset, snapshots, and rollback; fold `m5_kv_vmm` into `elastic_kv` with hot-expert lending callback and shared `citrus_kv_codec` (`k8v4rot` / FWHT-256).
  - Separate logical layer visit schedules from stored physical layers (supporting hybrid and looped-layer architectures cleanly) and derive preflight / `--dry-run` directly from declarations.
- **8 GB / 12 GB Ampere tiers (built once on the unified planner):**
  - Port Mistral 5's host-down expert sidecar & pinned two-stream prefetch to **Qwen4 Q3_K**; wire adaptive hot-expert caps, context/chunk clamping, auto drafter toggling, and low-headroom vision caps (`max_merged_tokens ≤ 512`), and publish clearly labelled `A5000-capped 8 GB / 12 GB` reference tables.
- **Accept:** one GGUF parser and one VMM implementation; identical tensor bytes uploaded and snapshot round-trip identical for all three families; planned VRAM within 3% of measured; `0 B` spills.

### v1.4 — Onboarding Kit & Speculative Round Driver *(L4 + Contributor Velocity)*
- **Compile-time `ModelFamily` concept & registry** (`std::variant` dispatch at startup; zero hot-loop virtual calls).
- **Templated speculative round driver (`run_rounds<Engine, Drafter>`):** unify propose / verify / accept / commit / rollback host state machine alongside shared `citrus_suffix_host` and exact rejection sampler while keeping model-owned kernels and on-GPU accept graphs.
- **Automated bring-up tooling:** `citrus probe <checkpoint>`, `citrus diff-layers` (per-layer GPU vs host-reference diff), `scripts/new_model.py <name>` scaffold, `<2 GB` synthetic-checkpoint GPU test tier, and `MODEL_ONBOARDING.md` (with calibrated new-code budgets: `<500` lines new dimensions, `<5,000` lines new layer schedule, `<3,000` lines + kernels/oracle for a new mechanism).
- **Pilot onboarding:** add a small same-family / lightweight checkpoint (doubling as the **8 GB Lightweight Lane**) with zero edits under `src/server/` or `src/memory/`, passing PPL, NIAH, determinism, snapshot round-trip, and the spill ratchet.

### v1.5 — Prefill, Vision Polish & 24 GB+ Ampere Unlocks *(L1 + L2 + L5)*
- Prefill upgrades: vectorized W8A8 dequant (`cvt.rni.sat.s8.f32`), `Bk=64` FlashAttention with pre-folded `log2(e)` for 64K–256K prefill.
- Consistent dynamic zero-idle-VRAM vision telemetry, SHA-256 RAM LRU caching, and `vision-yield`/`vision-restore` policies across all three families.
- `CHANGELOG.md` and full-residency unlocks + qualification for **24 GB+ Ampere** cards (RTX 3090 / 3090 Ti / A5000 Desktop / A6000) when hardware-tested.

### v2.0 — Ampere Specialist Milestone & Pre-Built Releases *(All 6 Lanes Complete)*
- Unified, battle-tested **8 GB / 12 GB / 16 GB / 24 GB+ Ampere** tier matrix with automatic hardware-aware defaults, locked paired benchmarks per tier, zero-spill verification, and clean CMake/host-test separation.
- **Onboarding proof:** a supported-mechanism model variant can be onboarded with **no new kernels**, with its measured line count and bring-up effort published.
- **Ampere distribution packaging:** CI-built `sm_86` Linux release tarballs with `SHA256SUMS.txt` on GitHub Releases and a one-command installer script (`scripts/install.sh`).

---

## 6. Related Documentation

- [MODELS.md](MODELS.md) — Supported checkpoints, SHA-256 hashes, and VRAM/RAM footprint tables
- [ARCHITECTURE.md](ARCHITECTURE.md) — Current engine internals across Qwen4, Mistral 5, and Muse Glimmer 1.5
- [BENCHMARKS.md](BENCHMARKS.md) — Locked-profile measured throughput across contexts
- [QUALITY.md](QUALITY.md) — PPL, NIAH, determinism, and zero-spill verification gates
