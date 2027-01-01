# Quality Validation

CitrusMaxima treats quality as a release gate alongside speed. The final locked v1.0 builds (Wave 6B + Wave 7A + Wave 7B) were validated with exact PPL locks, deterministic greedy replay, long-context NIAH retrieval, self-tests and a zero-spill kernel audit. This page records the **final locked release gates** and the regression contract that every future change must keep green.

## Reference environment and final locked builds

| Item | Value |
|---|---|
| Host CPU / RAM | Intel Xeon W-11955M (8C/16T, AVX-512 VNNI), 128 GB DDR4-3200 |
| GPU | NVIDIA RTX A5000 Laptop GPU, 16 GB, `sm_86`, 48 SMs |
| Measurement profile | Paired thermal-locked profile: GPU 1,335 MHz / 115 W, CPU 64% (RAPL 45/65 W), `no_turbo=0` — see [BENCHMARKS_METHODOLOGY.md](BENCHMARKS_METHODOLOGY.md) |
| Qwen4 Q3_K build | Wave 7A clean build: `build/citrus_server` sha256 `0797523eea87470f…`, `citrus_cli` sha256 `d638c1c9db723aed…` |
| Qwen4 EXL3 build | Wave 7B clean build: `citrus_server` sha256 `6255cad0409e51b0…`, `citrus_cli` `21d8da067535a0f2…`, `citrus_gguf_test` `8837da85cde2f9bb…`, `citrus_qsa_g1_test` `9a8c12f03db97b4e…`, `citrus_server_host_test` `f7ce5c8bde88bf17…` |
| Mistral 5 build | Wave 6B: `build_m5/citrus_m5_server` sha256 `9b3c6cd7e4343a23458b75da59f0dbcea0b6f8a99ef30e34412496c46cef2dc5`, `citrus_m5` `edcfd5e199fa366ec452aebbd5fa5a857ec9ab4382c304d9db49245cd7336d82`, `m5_prefill_bench` `07fae7388104bc243e5d3080d79c61829b0c4c73758c527cb1fa398b47589ad6`, `citrus_m5_sampler_test` `e38ab780e82cd70c2d1171f32eaadade62fa109fc1e6287d87c6fb0dfbac4082` |
| Reference flags | Qwen4: `--hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --cuda-graph --dynamic-hot 0 --expert-profile configs/expert_freq_balanced.bin --drafter dflash2+suffix`. Mistral 5: `--kv-mode k8v4rot --drafter mtp --draft-tokens 3 --draft-p-min 0.5`, int8 host-down sidecar. |

## 1. Final locked release gates

### 1.1 Qwen4-35B-A3B (Wave 7A Q3_K / Wave 7B EXL3)

Matched-slice WikiText-2 PPL: 8 chunks × 2048-token window, stride 1024 → **8,192 scored tokens**, greedy (`temperature=0`), `dynamic-hot 0`, `k6v4rot`, chunk 2048, expert profile.

| Gate | Qwen4 Q3_K | Qwen4 EXL3 4.17bpw | Requirement |
|---|---:|---:|---|
| WikiText-2 matched-slice PPL | **2.90975489** | **2.91097674** | Q3_K ≤ 2.9112 · EXL3 ≤ 2.9196 |
| Mean NLL | 1.06806885 | 1.06848867 | — |
| `det_2x` | **True** (essay128, code256, 64K) | **True** (essay128, 32K, 64K) | True on every probed task |
| Golden greedy token SHA | essay128 `307140f1c4212912`; code256 `b01f68a94156a24d`; 64K `aaba81c399f9313b` | essay128 `2750866aedb9ffff`; 32K `3fd40e41254f98d4`; 64K `a678878528373dbd` | Exact repeat match |
| ptxas spills (stores / loads) | **0 B / 0 B** | **0 B / 0 B** | 0 bytes |
| Status | **PASS** | **PASS** | |

- **Q3_K Wave 7A** added the deterministic T=8 score-margin policy below 96K (`t8_margin=1.16`, `min_ctx=8192`); PPL and token hashes are bit-identical to the prior locked build, 64K decode gained +1.30%, and 256K prefill improved to 2,494.9 tok/s with 0 spills.
- **EXL3 Wave 7B** added Elastic KV cursor reset for determinism, PLE n-gram mlock, cold-expert batch 32, FP16 `x_host` / FP16 cold partials (decode FP16 partials for P ≥ 8192), blocking-sync prefill waits, and GGUF-scoped T=8 margin. PPL 2.91097674 PASS; `det_2x=True` at essay128/32K/64K; 0 spills.

### 1.2 Mistral 5 Nano (Wave 6B)

| Gate | Measured | Requirement | Status |
|---|---:|---|---|
| IQ3_S WikiText-2 PPL (32×2048) | **6.0463524317** | ≤ 6.050 | PASS |
| IQ3_S eval7 PPL | **2.8325186403** | exact 2.8325186403 | PASS |
| IQ3_XXS WikiText-2 PPL (32×2048) | **6.0805354221** | ≤ 6.0806 | PASS |
| NIAH `k8v4rot` (4K/64K/128K × depths 10/50/90%) | **9/9 PASS** | 9/9 | PASS |
| `m5_prefill_bench --selftest` | 15 checks, 0 failures | PASS | PASS |
| `citrus_m5_sampler_test` | failures = 0 | PASS | PASS |
| ptxas spills (Wave 6B builds) | 0 nonzero spill records | 0 B | PASS |

- PPL/eval7 are bit-exact to the preceding locked Mistral 5 build (CLI uses library `M5PF_CPU_SAFETY=0.75`; the server sets `M5PF_CPU_SAFETY=1.15` for speed and quality gates are measured on the CLI path).
- `IQ3_S` PPL 6.046352 sits **0.0036 below** the 6.050 gate — a thin margin that must be re-checked after any kernel, KV or sampler change.
- `k8v4rot` (the Wave 6B default KV mode) is a compressed KV layout: greedy tokens can drift relative to an fp16-KV run (top-1 matches, logits `max_abs 0.308`; bit-exactness vs fp16 is **not** claimed). Greedy token parity is guaranteed for a fixed KV mode/config.

## 2. Determinism, greedy parity and speculative invariance

Final locked gates:

- **Greedy determinism:** `det_2x=True` on every probed task for Q3_K (essay128, code256, 64K), EXL3 (essay128, 32K, 64K) and the Mistral 5 quality suite (PPL/eval7/NIAH exact).
- **Lossless speculation:** DFlash2, MTP and suffix drafting use exact greedy argmax or exact stochastic rejection sampling; deterministic text probes must match non-speculative output bit-for-bit. Speculative rows in [BENCHMARKS.md](BENCHMARKS.md) are never folded into plain rows without a label.
- **Golden hashes:** `det_2x` repeats must produce identical token SHA-256 for the probed tasks (Q3_K essay128 `307140f1c4212912`, code256 `b01f68a94156a24d`, 64K `aaba81c399f9313b`; EXL3 essay128 `2750866aedb9ffff`, 32K `3fd40e41254f98d4`, 64K `a678878528373dbd`).

Regression invariants that must stay green on any change (run on an idle GPU when the relevant path changes; see [BUILDING.md](BUILDING.md) and [AGENTS.md](../AGENTS.md)):

- **Deterministic greedy parity** (`temperature: 0`): cold vs warm/prefix-restored requests produce bit-identical completions.
- **Prefix anchors and M5 session snapshots:** restore produces bit-identical completions vs a cold prefill.
- **Server vs CLI:** deterministic server output matches the CLI engine output.
- **Vision:** encoder parity checks pass; repeated images hit the vision cache with identical tokens; multimodal prefix reuse is exact.
- **Sampling determinism:** fixed seed / greedy behavior is reproducible.

## 3. Behavioral quality contracts

These capabilities are part of the v1.0 contract and have dedicated test binaries in [BUILDING.md](BUILDING.md). Any change touching their paths must re-run the corresponding checks:

- **Long-context retrieval (NIAH):** deterministic multi-needle probes at 4K, 64K and 128K contexts × 10% / 50% / 90% depths under `k8v4rot` pass **9/9** on the final M5 build. Qwen4 retrieval and 256K long-context behavior are exercised by the CLI `ctx*K` tasks and the NIAH regression suite.
- **Multimodal vision:** Qwen4 BF16 `mmproj` and native EXL3 `model.visual.*`; Mistral 5 Pixtral Q8_0 (or BF16) `mmproj`. Vision weights load lazily, temporary CUDA working memory is released after encoding, and a RAM-only content-hash embedding cache (16 entries / 256 MiB) reuses identical images. Remote `http(s)` image URLs are rejected (HTTP 400).
- **Prefix anchors / session snapshots:** Qwen4 host anchors (`--prefix-anchors`, default 8, stride 2048) and Mistral 5 prompt-end/periodic anchors + bounded host snapshot ring (default 8 slots / 10 GiB). Multimodal prompts participate without cross-image collisions (Mistral 5 uses content-hash synthetic image span ids).
- **Cancellation:** client disconnects stop queued/prefill/decode work promptly; partial results are not published as reusable anchors (Mistral 5 reports `finish_reason: "cancelled"`; Qwen4 records `status: "cancelled"` in `/stats`).
- **Sampling / rejection:** `citrus_m5_sampler_test` passes with 0 failures; Qwen4 exact sampling is covered by server/CLI deterministic probes.

## 4. Zero-spill audit and build gates

- **Hard rule:** every CUDA kernel compiled with `-Xptxas=-O3,-v` must report **0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads**. Do not hide spills by removing `-v` or lowering optimization flags.
- **Wave 7A audit (`build_clean_w7a.log`):** 3,631 entry-kernel records and 3,691 ptxas property records; **0 records with non-zero spill stores/loads** (255 pre-existing non-zero stack-frame records contain local arrays with 0 spill bytes).
- **Wave 7B audit (`build_clean_w7b.log`, 157 targets):** 8,716 kernel compile entries and 8,776 ptxas function-property records (2,158 unique symbols); **0 records with non-zero spill stores or spill loads**; 65 unique pre-existing non-zero stack-frame functions, identical set to Wave 7A (0 new).
- **Wave 6B audit:** builds 16/21 produced 1,333 and 2,201 ptxas records with **0 bad records**; subsequent builds were C++-only (0 CUDA recompiles).
- **Unit/integration tests on final builds:** `citrus_server_host_test --tiktoken bench/tiktoken.model` PASS; `citrus_qsa_g1_test` PASS (0 failures); `citrus_gguf_test` PASS; `m5_prefill_bench --selftest` 15/15 PASS; `citrus_m5_sampler_test` failures=0.
- **CPU portability:** host code compiles with AVX2 + FMA + F16C baseline; AVX-512 kernels are confined to runtime-dispatched regions (`Q4_CPU_ISA=auto|avx512|avx2|scalar`). Parity checks live in `citrus_portability_test`.

## 5. Known limitations and open checks

- **Thin Mistral 5 IQ3_S PPL margin:** 6.0463524317 vs the 6.050 gate (margin 0.0036). Re-check after any M5 kernel/KV/sampler change.
- **`k8v4rot` vs fp16:** compressed KV rows can change greedy tokens relative to an fp16-KV run (top-1 same, logits `max_abs 0.308`); determinism is guaranteed within the same KV configuration.
- **IQ3_XXS decode is not uniformly faster than IQ3_S:** final locked measurements show XXS faster at 1K (91.1 vs 84.9), 4K (80.6 vs 76.8), 8K (76.8 vs 72.5), 32K (75.2 vs 74.2) and 64K (73.6 vs 72.2), but slower at 16K (70.3 vs 82.6), 128K (67.1 vs 70.4) and 200K (63.2 vs 67.8) because its MXFP4-MTP draft acceptance is lower at long context. Lowering `--draft-p-min` is not a win (measured ~0.54 acceptance and 64.4 tok/s at 128K in Wave 6B diagnostics); better XXS acceptance or quant-specific decode kernels remain open work.
- **Thermal margin at long context:** 256K Q3_K and 128K/200K long prefills reach 87 °C CPU peak under the locked 64% profile (88 °C target, 91 °C abort). NInfer-all 128K reached 90 °C in the reference comparison. Schedule long-context sweeps in a cool window and monitor temperatures.
- **EXL3 16K decode trajectory:** final EXL3 16K decode is 137.7 tok/s vs 139.1 in the pre-Wave-7B build (−1.0%) due to a prefill-numerics trajectory shift; FP16 decode partials are +3.3% faster than FP32 on the same build (16K A/B 137.74 vs 133.36 tok/s), so this trade-off is kept.
- **Q3_K vs EXL3 quality:** on the matched WikiText-2 slice, Q3_K measures 2.90975489 and EXL3 2.91097674 — both pass their gates; no claim is made that either checkpoint is universally more accurate.
- **Scope of final release gates:** the final v1.0 locked gates cover PPL, determinism, NIAH, self-tests, unit tests and zero spills. Vision parity, anchor/snapshot restore parity, server-vs-CLI deterministic parity and long-duration soak remain mandatory regression gates when their paths change; older milestone numbers are not carried into this release table. Re-run the commands in [BUILDING.md](BUILDING.md) for your checkout before making new claims.
- **Hardware coverage:** verification is on RTX A5000 Laptop 16 GB (`sm_86`). Hopper/Blackwell are untested; 8–12 GB GPUs and 24 GB+ cards are not separately quality-gated in v1.0.

## 6. Reproducing the gates

Run from the repository root on an idle GPU (paths are placeholders for your downloaded files).

```bash
# Qwen4 matched-slice PPL (8 x 2048, stride 1024 -> 8,192 scored tokens)
./build/citrus_cli \
  --model models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --tokens-file <eval_tokens.u32> --ppl \
  --window 2048 --stride 1024 --chunks 8 \
  --hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --cuda-graph \
  --expert-profile configs/expert_freq_balanced.bin \
  --dynamic-hot 0 --max-seq-len 8192 --json ppl_q3k.json

# Same command with --model models/qwen4-exl3-4.17bpw for the EXL3 gate

# Qwen4 deterministic repeat (det_2x) probe
./build/citrus_cli \
  --model models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --ids <prompt_token_ids> --gen 128 --repeats 2 \
  --hybrid-mode int8 --kv-mode k6v4rot --chunk 2048 --cuda-graph \
  --expert-profile configs/expert_freq_balanced.bin --dynamic-hot 0 \
  --max-seq-len 8192 --json det_q3k.json

# Mistral 5 WikiText-2 NLL gate (32 x 2048)
./build/citrus_m5 \
  --model models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --nll-tokens-file <wikitext2_tokens.u32> \
  --nll-window 2048 --nll-stride 1024 --nll-chunks 32 \
  --kv-mode k8v4rot --nll-out nll_iq3s.json

# Host-only and self-test gates
./build/citrus_server_host_test --tiktoken bench/tiktoken.model
./build/citrus_m5_sampler_test
./build/citrus_qsa_g1_test
./build/m5_prefill_bench \
  --model models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --selftest
```

Expected final-locked values: Q3_K PPL `2.90975489` (`det_2x=True`), EXL3 PPL `2.91097674` (`det_2x=True`), IQ3_S PPL `6.0463524317`, IQ3_XXS PPL `6.0805354221`, M5 selftest 15 checks/0 failures, sampler `failures=0`, M5 NIAH `9/9`, 0 ptxas spill bytes.
