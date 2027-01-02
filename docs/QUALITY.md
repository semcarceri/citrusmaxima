# Quality Validation

CitrusMaxima treats quality as a release gate alongside speed. The final locked v1.0 builds (Wave 6B + Wave 7A + Wave 7B) and the v1.1 Qwen4 `Q3_K` Wave 8 clean rebuild were validated with exact PPL locks, deterministic greedy replay, long-context NIAH retrieval, self-tests and a zero-spill kernel audit. This page records the **final locked release gates** and the regression contract that every future change must keep green. A third engine — **Muse Glimmer 1.5 30B (`IQ3_XXS`)** — is tracked as **Track 3 (graduated v1.1 / M7, M8 live-session pack, server `0.1.0-m8`)**; its measured gates are in Section 1.3 and remaining limitations are marked explicitly.

## Reference environment and final locked builds

| Item | Value |
|---|---|
| Host CPU / RAM | Intel Xeon W-11955M (8C/16T, AVX-512 VNNI), 128 GB DDR4-3200 |
| GPU | NVIDIA RTX A5000 Laptop GPU, 16 GB, `sm_86`, 48 SMs |
| Measurement profile | Paired thermal-locked profile: GPU 1,335 MHz / 115 W, CPU 64% (RAPL 45/65 W), `no_turbo=0` — see [BENCHMARKS_METHODOLOGY.md](BENCHMARKS_METHODOLOGY.md) |
| Qwen4 Q3_K build | Wave 8 clean 5-target rebuild (`logs/qwen4_wave8/build_w8b_i2.log`, 3,691 ptxas records, 0 B spills): `build/citrus_server` sha256 `0a1b4ddecb8c296e…` |
| Qwen4 EXL3 build | Wave 7B clean build: `citrus_server` sha256 `6255cad0409e51b0…`, `citrus_cli` `21d8da067535a0f2…`, `citrus_gguf_test` `8837da85cde2f9bb…`, `citrus_qsa_g1_test` `9a8c12f03db97b4e…`, `citrus_server_host_test` `f7ce5c8bde88bf17…` |
| Mistral 5 build | Wave 6B: `build_m5/citrus_m5_server` sha256 `9b3c6cd7e4343a23458b75da59f0dbcea0b6f8a99ef30e34412496c46cef2dc5`, `citrus_m5` `edcfd5e199fa366ec452aebbd5fa5a857ec9ab4382c304d9db49245cd7336d82`, `m5_prefill_bench` `07fae7388104bc243e5d3080d79c61829b0c4c73758c527cb1fa398b47589ad6`, `citrus_m5_sampler_test` `e38ab780e82cd70c2d1171f32eaadade62fa109fc1e6287d87c6fb0dfbac4082` |
| Reference flags | Qwen4: `--hybrid-mode int8 --kv-mode k6v4rot --chunk 4096 --cuda-graph --dynamic-hot 0 --expert-profile configs/expert_freq_balanced.bin --drafter dflash2+suffix` (`--chunk 2048` at 256K / cold contexts). Mistral 5: `--kv-mode k8v4rot --drafter mtp --draft-tokens 3 --draft-p-min 0.5`, int8 host-down sidecar. |

## 1. Final locked release gates

### 1.1 Qwen4-35B-A3B (Wave 8 Q3_K / Wave 7B EXL3)

Matched-slice WikiText-2 PPL: 8 chunks × 2048-token window, stride 1024 → **8,192 scored tokens**, greedy (`temperature=0`), `dynamic-hot 0`, `k6v4rot`, chunk 2048, expert profile. Qwen4 Q3_K Wave 8 verified at both chunk 2048 and chunk 4096 (identical 2.90975489).

| Gate | Qwen4 Q3_K | Qwen4 EXL3 4.17bpw | Requirement |
|---|---:|---:|---|
| WikiText-2 matched-slice PPL | **2.90975489** | **2.91097674** | Q3_K ≤ 2.9112 · EXL3 ≤ 2.9196 |
| Mean NLL | 1.06806885 | 1.06848867 | — |
| `det_2x` | **True** (essay128, code256, 64K) | **True** (essay128, 32K, 64K) | True on every probed task |
| Golden greedy token SHA | essay128 `307140f1c4212912`; code256 `b01f68a94156a24d`; 64K `aaba81c399f9313b` | essay128 `2750866aedb9ffff`; 32K `3fd40e41254f98d4`; 64K `a678878528373dbd` | Exact repeat match |
| ptxas spills (stores / loads) | **0 B / 0 B** | **0 B / 0 B** | 0 bytes |
| Status | **PASS** | **PASS** | |

- **Q3_K Wave 8 (v1.1)** clean 5-target rebuild (`build_w8b_i2.log`): shared-expert prefill aux-stream overlap (+1.1–1.6% prefill, bit-identical), `--chunk 4096` runtime large-M arena sizing (≤128K), decode `.L2::256B` loads + MoE/QSA/GDN/HC decode tuning, `kColdModeFp16Split` 7-worker FP16 cold split (256K), SSE per-round buffering/flush. PPL **2.90975489** at both chunk 2048 and chunk 4096; `det_2x=True`; all four locked greedy SHAs bit-exact (Q3_K essay128 `307140f1c4212912`, code256 `b01f68a94156a24d`, 64K `aaba81c399f9313b`; EXL3 essay128 `2750866aedb9ffff`); NIAH **9/9**; `citrus_gguf_test` **215/215**; `citrus_qsa_g1_test` **0 failures**; `citrus_server_host_test` **PASS**; 256K VRAM peak 16,335.9 MiB; 0 B ptxas spills. Retains the Wave 7A deterministic T=8 score-margin policy below 96K (`t8_margin=1.16`, `min_ctx=8192`).
- **EXL3 Wave 7B** added Elastic KV cursor reset for determinism, PLE n-gram mlock, cold-expert batch 32, FP16 `x_host` / FP16 cold partials (decode FP16 partials for P ≥ 8192), blocking-sync prefill waits, and GGUF-scoped T=8 margin. PPL 2.91097674 PASS; `det_2x=True` at essay128/32K/64K; 0 spills. Wave 8 re-verified EXL3 chunk-2048 PPL 2.90533049, `det_2x=True`, essay128 SHA `2750866aedb9ffff`.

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

### 1.3 Muse Glimmer 1.5 30B (`IQ3_XXS`) — Track 3 (Graduated v1.1 / M7; M8 Live-Session Pack)

Locked profile (`--clk 1335 --cpu-pct 64`, RTX A5000 Laptop 16 GB, `sm_86`,
greedy), **final M8 clean rebuild** of all 7 MG targets (`-O3 -Xptxas=-O3,-v`;
0 bytes stack frame / 0 spill stores / 0 spill loads across every ptxas record;
1,542 records / 92.3 s wall / 0 errors, `logs/muse_glimmer/build_m8.log`; the
dead M5 Way-2 and M6 fv16 verify headers remain removed from M7).
Default prefill is W8A8 coarse-group **G=64 exact** (`--prefill-fp16` restores
the exact M2A blocked FP16 path); default decode uses kvv2 token-shared
`k8v4rot` verify attention, fsr verify GEMM, DFlash-2 fast path + shared FP64
RoPE tables and confidence-gated adaptive verify-T (buckets {4,6,8,10,12,16}).
Protocol for WikiText-2 PPL matches the oracle: `8×2048` chunks, stride 1024
(effective window 2,560, 8,192 scored tokens), compared against `llama.cpp
b13735` oracle **6.9891**; gate ≤ **7.0091** (+0.02).

| Gate | Measured (final M8 build) | Requirement / oracle | Status |
|---|---:|---|---|
| WikiText-2 PPL `fp16` (W8A8 G=64 default) | **6.986002716** (NLL 15924.498720; identical to M5) | ≤ 7.0091 (oracle 6.9891, Δ −0.0031) | PASS |
| WikiText-2 PPL `k8v4rot` (W8A8 G=64 default) | **6.992948445** (NLL 15932.639448; identical to M5) | ≤ 7.0091 (Δ +0.0039) | PASS |
| WikiText-2 PPL `fp16` / `k8v4rot` (`--prefill-fp16`) | **6.988018** / **6.993212** | ≤ 7.0091 | PASS (M2A; unchanged) |
| Teacher-forced prose128 (63 rows) `fp16` | **63/63** top-1, max logprob diff 0.817654, mean 0.076645 (n=245,145) | 63/63 | PASS (bit-identical to M5) |
| Teacher-forced prose128 (63 rows) `k8v4rot` | 62/63 top-1 (row 81 uncertain near-tie; max diff 0.946011, mean 0.107698) | 63/63 | documented anomaly (identical to M5/M6) |
| W8A8 candidate gates (G=256 exact / G=256 MAGIC / G=512 exact) | PPL pass; teacher **61/63**, **62/63**, **62/63** | all 4 gates | FAIL → not shipped |
| Greedy determinism `det_2x` | **True** (`fp16` + `k8v4rot` gen 64; PPL repeats=2 `k8v4rot` 6.992948445 both reps) | True | PASS |
| NIAH `k8v4rot` (4K/64K/128K × d10/50/90%, W8A8 default) | **9/9 PASS** | 9/9 | PASS |
| CPU==GPU dequant (15 types) | **15/15**, max_abs 0.0, 0 NaN/Inf | exact | PASS |
| `M=2`/`M=8`/`M=16` verify parity (prose128 + wt2_4096, both KV) | see §1.3a below | M/M argmax | PASS |
| kvv2 verify attention A/B (`MG_ATTN_V2=1` default vs `0`) | bit-identical outputs (prose128 16/16 `max_abs` 5.683e-1, wt2_4096 16/16 3.849e-1); 5–9% attn_global gain at 32K–256K | parity 16/16 | PASS → default |
| fv16 verify GEMM A/B | 13/13 verify-GEMM parity; 1.05–1.59× slower on all 13 types; all-fv16 probe parity 15/16 on 2 of 4 probes | faster + 16/16 | not shipped; dead Way-2/fv16 headers + `MG_VERIFY_IMPL` switch removed in M7 |
| DFlash-2 fast path (fast Q4_K GEMM, fused topk, shared FP64 RoPE) | 128-gen oracle prose **5.2917** / code **12.7000** (exact M3 match, 128/128 tokens); W8A8 prose 5.0800 / code 14.1111; draft 8.607 ms test / 10.5–11.3 ms spec (M5 11.5–12.2) | exact vs M5/M3 | PASS |
| Adaptive verify-T (default) | **256/256 byte-identical** to fixed T=16 at 4K prose/code, 32K, 64K and 256K; 128K wt2 131/256 (near-tie @125) with +16.2% tok/s; 256K peak VRAM **15,545 MiB (15.18 GiB)** | ≤ 15.6 GiB; target-verified | PASS (documented near-tie) |
| DFlash-2 + suffix live decode | Exact greedy/rejection sampling vs target verify kernel; default byte-identical to M5 spec at 4K prose/code, 32K, 64K, 256K | lossless vs verify | PASS (limitation below) |
| Vision GPU + 0 MiB-idle runtime | **0.000 MiB** load/idle delta; 82.23 MiB transient; cache hit bit-identical; live E2E | 0 MiB idle | PASS |
| 256K context (plain + M=16 verify + DFlash-2 fit) | PASS — plain 13,401 MiB; M=16 verify 124.01 ms/step / 13,423 MiB; DFlash-2+Suffix 27.73 tok/s / **15,545 MiB (15.18 GiB)** | fits 16 GB | PASS |
| M8 stochastic DFlash exact sparse `p/q` rejection (`T=0.7` / `T=1.0`, 100k draws) | TVD **0.00516** / **0.00514** (max token dev 0.00258 / 0.00282; chi-square 18.53 df 7 / 18.64 df 10) | TVD < 0.01 | PASS |
| M8 greedy lossless invariants | DFlash 128-gen oracle prose **5.2917** / code **12.7000**, 128/128 tokens identical to M7/M6/M3; `det_2x=True`; PPL 6.986002716 / 6.992948445; teacher 63/63 fp16 / 62/63 k8v4rot; verify parity M=16/8/4 16/16; NIAH 9/9 | unchanged | PASS |
| M8 incremental prefix reuse selftest (cold vs warm/partial) | `partial_swa` (reasoning-stripped): **logits bit-identical max_abs 0**, tokens equal, cached 3,950/3,998 (98.80%); `warm` (exact continuation): **tokens equal**, cached 3,973/4,022 (98.78%), final logits max_abs 0.3874 (verify-step vs W8A8 prefill KV arithmetic; isolated prefill-only warm probe max_abs 0) | tokens bit-identical; `partial_swa` logits bit-identical | PASS (warm logits caveat documented) |
| M8 live server greedy warm/cold | `warm` (17,023 cached) & `partial_swa` (17,000 cached) response text **byte-identical** to cold process; TTFT 0.456–0.478 s vs 15.68–15.75 s cold; 35,686–37,439 effective tok/s | bit-identical vs cold prefill | PASS |
| M8 5-turn 18.3–18.9K T=1.0 live session | TTFT cold 16.68 s → 0.455 / 0.479 / 0.538 / 0.485 s (turns 2–5), 34,957–40,705 effective tok/s; idle VRAM constant **14,249 MiB** (0 MiB extra); `/stats` 340 samples, 0 errors/timeouts, max latency 44.97 ms; phases prefill/thinking/content observed | 0 MiB extra VRAM; responsive `/stats` | PASS |
| ptxas spills (7 targets, final M8 clean build) | **1,542 records — 0 B stack / 0 B stores / 0 B loads** (clean build 92.3 s, 30,123 ms compile sum, 0 errors; see §4) | 0 bytes | PASS |
| Track 3 charts | **Published** — `track3_mg_prefill_ctx.png` + `track3_mg_decode_ctx.png` (Track 1/2 style; engine versions on every series) | — | PASS |
| Track 3 baseline | `llama.cpp b13735` locked-profile plain + DFlash-2 across 4K–128K (fp16/q8_0/q4_0 KV; fits 16 GB) — see BENCHMARKS.md §8 | measured | PASS |
| Server UX E2E (live `:8090`) | multi-turn, all 4 reasoning efforts + invalid 400, mid-stream cancel, stop/max_tokens/include_usage, dynamic vision MISS/HIT + 0 MiB idle delta, `--no-vision` parity, monitor probe | 54/54 | PASS (M8) |

**§1.3a Verify-parity probes (final M8 build, default kernels):** M=16
prose128 fp16 16/16 (`max_abs` 6.058e-1) / k8v4rot 16/16 (5.683e-1); M=16
wt2_4096 fp16 16/16 (2.880e-1) / k8v4rot 16/16 (3.849e-1); M=8 and M=4 probes
are 8/8 and 4/4 on the same four probes (values identical to M7/M6; see
`logs/muse_glimmer/m8/gates/vp_*`). The M=16-vs-M=1
logit `max_abs` remains 0.2–0.6 (FP reduction order); graph-on vs graph-off
greedy tokens are identical.

- **`k8v4rot` vs `fp16`:** compressed global KV changes PPL by +0.0069
  (6.992948 vs 6.986003 with W8A8 G=64); determinism is guaranteed within a
  fixed KV/config. Teacher-forced top-1 is 63/63 in `fp16` and 62/63 in
  `k8v4rot` (row 81: oracle top `1772` at −1.62 logprob vs `433` at −2.19).
- **M6 kernel decisions (measured):** kvv2 token-shared `k8v4rot` verify
  attention is the default (bit-identical parity, −2.6% verify step at 128K,
  −4.1% at 256K T=16, attention −5–9% at 32K–256K; KV-amplification halving
  yields only 5–9% because the kernel is instruction-bound, not KV-bandwidth
  bound). fv16 zero-SMEM shuffle verify lost on all 13 quant types (1.05–1.59×)
  and whole-body verify (+12.7–14.8%) and flipped two near-tie probes
  (15/16) — fsr is the only shipped verify GEMM for all 13 types; the dead
  M5 Way-2 and M6 fv16 headers plus the `MG_VERIFY_IMPL` dispatch switch
  were removed in M7.
- **M7 commit-path graph-capture decision (measured):** `commit_target_hidden`
  takes 1.13–1.40 ms of GPU streaming per call (T=1..16) while host enqueue is
  only ~0.035 ms (`citrus_mg_dflash_test --bench-commit`); CUDA-graph capture
  can save at most the host launch + inter-kernel gaps (~0.05 ms), far below
  the 0.4 ms target, so it was not shipped (no commit-path code change).
- **M8 final-build gate confirmation (measured):** all 7 MG test binaries PASS
  (loader 15/15; s8 0 failures; dflash 22 checks incl. `--window-test`; suffix
  **92 checks** incl. sparse-`q` TVD; vision CPU 92 checks + GPU); PPL `fp16` **6.986002716** /
  `k8v4rot` **6.992948445** (repeats=2, `det_2x=true`); teacher-forced via
  `m5/cmp_logits.py`: `fp16` **63/63** (max 0.817654 / mean 0.076645),
  `k8v4rot` **62/63** (row 81; max 0.946011 / mean 0.107698); verify parity
  M=16/8/4 all pass on prose128 + wt2_4096 in both KV (max_abs identical to
  M6); NIAH `k8v4rot` **9/9**; DFlash 128-gen oracle prose **5.2917** / code
  **12.7000** with **128/128** tokens identical to M7/M6/M3; clean build
  **1,542 records, 0 spills**; live `:8090` E2E **54/54** PASS; sparse-`q`
  statistical exactness TVD 0.00516 (T=0.7) / 0.00514 (T=1.0). M8 Rank 2 A/B
  (cold, same prompts/seeds): prose T=1.0 20.77→29.95 tok/s (mean_len
  1.789→2.702), T=0.7 20.78→35.71 tok/s (mean_len 3.432); 4K code T=1.0
  100.18→99.08 tok/s (mean_len 11.545); ~19K chat T=1.0 26.79→31.42 tok/s
  (mean_len 2.442→3.098), T=0.7 38.91→43.28 tok/s; T=0 general chat mean_len
  8.467→9.769 from the order-16 persistent suffix ring with unchanged output.
- **M8 Rank 2 stochastic drafting is lossless** by construction (accept
  `min(1, p/q)`, residual `max(0, p-q)`), with one-hot `q` for suffix/hybrid
  overrides; the `temperature=0` greedy chain is untouched bit-for-bit.
- **DFlash-2 fast path:** `q4k_gemm16_fast_kernel` (UP=2 register prefetch,
  `.cs` loads, identical accumulation order), fused `topk_fused_2pass_kernel`
  (tie-equivalent top-512), and FP64-precomputed RoPE tables shared by pointer
  with the target engine (target table `max_ctx + 16` rows = +8 KiB; 0 extra
  drafter VRAM). Draft 8.607 ms/round (213.0 GB/s, M5 9.342 ms / 196.2 GB/s);
  spec-loop draft 10.5–11.3 ms, commit 1.23–1.43 ms (M5 1.56–1.81). The FP64
  RoPE removes the ~2.4e-3 rad (128K) / ~4.7e-3 rad (256K) `sincosf` phase
  drift; 4K 128-gen oracle tokens are 128/128 identical to M3; at 128K wt2
  the draft trajectory is near-tie-sensitive (M6 off mean len 3.542 vs M5
  3.228, M6 off vs M5 spec tokens 185/256 @185).
- **Adaptive verify-T:** `MgAdaptiveVerifyController` tracks per-position
  survival with a de-biased asymmetric EWMA (`eps=0.01`, `n_draft ∈ [3,15]`,
  periodic full-length probe every 12 rounds) and is confidence-gated: only
  after ≥24 verified rounds with cumulative natural-scale acceptance < 0.25
  does it shorten the verify batch, rounded to T ∈ {4,6,8,10,12,16} (≤6 CUDA
  verify graphs, pre-captured in warmup; tail rounds with <3 drafts use the
  exact M=1 path). Every emitted token stays target-verified. Measured
  default vs `--no-adaptive-t`: byte-identical tokens at 4K prose/code, 32K,
  64K and 256K (gate closed); at 128K wt2 the gate opens (meanT 15.69→12.12,
  verify 102.76→93.74 ms, +16.2% tok/s, 131/256 near-tie @125) and at 256K wt2
  (meanT 15.61→10.71, verify 123.09→105.01 ms, +8.1% tok/s, 256/256 identical).
  Earlier ungated/prep-controller variants showed that early T changes can
  flip near-tie greedy paths and change acceptance (archived under
  `logs/muse_glimmer/m6/ungated/`); the 24-round gate removes that
  instability at 4K–64K. PPL/NIAH are unaffected (plain path).
- **Controlled same-tail scaling (M6 diagnostic):** identical prose/code tails
  at 32K/64K/128K/256K (BENCHMARKS.md §8.4): code-tail mean accepted length is
  flat 10.2/11.6/12.1/10.6/11.1 from 4K to 256K; prose-tail acceptance is
  ~2.6–3.1 at 32K–128K and 10.2 at 256K — non-monotone and driven by the
  generated continuation's repetition structure, not by the 2048 drafter
  window. No context-length acceptance cliff is supported by the controlled
  data.
- **Remaining M=16 verify vs M=1 decode near-tie drift:** the two kernels
  differ in FP reduction order (logit `max_abs` ~0.2–0.6). Speculative
  acceptance is exact with respect to the target *verify* kernel, but
  plain-vs-spec greedy sequences can diverge where a near-tie is flipped
  (M5-measured 4K prose 256/256, 4K code 227/256 @109, 32K 14/256 @11, 64K
  62/256 @42, 128K 43/256 @42, 256K 51/256 @47 with W8A8 prefill; the M6
  default spec sequence is byte-identical to the M5 spec sequence at 4K
  prose/code, 32K, 64K and 256K). Documented, not a bug in
  DFlash/suffix/rollback.
- **W8A8 prefill gates:** only **G=64 exact** cleared PPL (both KV), teacher
  63/63, NIAH 9/9 and 0 spills; G=256 exact/MAGIC and G=512 exact passed PPL
  but failed teacher-forced 63/63 (61/62/62 of 63), so they are not shipped.
- **Vision parity:** M4 oracle visual answers match on title (`CitrusMaxima`),
  object class, colors and shape (pixel-art lime/lemon wording differs);
  embedding parity vs the libmtmd CPU graph is relL2 ≈ 0.064 (pre-existing).
- **Remaining open items (not claimed):** single-slot prompt-end prefix anchor
  only (no multi-anchor ring, disk anchors or full session snapshots); warm
  path final logits differ from cold prefill on a cached generated span
  (verify-vs-prefill KV arithmetic; greedy output tokens bit-identical,
  `partial_swa` logits bit-identical, `MG_PREFIX_FORCE_ANCHOR=1` forces the
  exact-logit anchor path); general prose/chat T=1.0 decode ~28–35 tok/s
  (proposal TV limit; code ~99 tok/s); OPT-Tree/rank 3 and fsr UP=2/rank 4 not
  implemented; bit-exact M=16-vs-M=1 numeric alignment; 128K wt2 near-tie
  (@125 adaptive T, @185 FP64 RoPE); `k8v4rot` teacher-forced 62/63 at one
  uncertain row (fp16 protocol 63/63); commit-path graph capture not shipped
  (measured host launch 0.035 ms vs 1.13–1.40 ms GPU streaming).
- **Muse Glimmer 1.5 30B is graduated in v1.1 (M7), with the M8 live-session
  pack (server `0.1.0-m8`)**; its Track 3 charts and `llama.cpp b13735`
  baseline are published in BENCHMARKS.md §8.

## 2. Determinism, greedy parity and speculative invariance

Final locked gates:

- **Greedy determinism:** `det_2x=True` on every probed task for Q3_K (essay128, code256, 64K), EXL3 (essay128, 32K, 64K) and the Mistral 5 quality suite (PPL/eval7/NIAH exact).
- **Lossless speculation:** DFlash2, MTP and suffix drafting use exact greedy argmax or exact stochastic rejection sampling; deterministic text probes must match non-speculative output bit-for-bit. Speculative rows in [BENCHMARKS.md](BENCHMARKS.md) are never folded into plain rows without a label. (Muse Glimmer 1.5 is lossless with respect to its target verify kernel; its M=16-verify vs M=1-decode FP-order near-tie drift and the 128K adaptive-T near-tie are documented in §1.3.)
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
- **Wave 8 Qwen4 Q3_K audit (`logs/qwen4_wave8/build_w8b_i2.log`, clean 5-target rebuild of `citrus_cli`, `citrus_server`, `citrus_gguf_test`, `citrus_qsa_g1_test`, `citrus_server_host_test`):** 3,691 ptxas function-property records (1,059 unique symbols); **0 records with non-zero spill stores or spill loads** (0 B / 0 B); 255 legacy non-zero stack-frame records (65 unique functions, identical set to Wave 7A); 70 build edges; 0 errors.
- **Wave 6B audit:** builds 16/21 produced 1,333 and 2,201 ptxas records with **0 bad records**; subsequent builds were C++-only (0 CUDA recompiles).
- **Muse Glimmer M7 audit (`logs/muse_glimmer/build_m7.log`, all 7 MG targets):** clean `ninja -t clean` rebuild (45 build edges, 91.4 s wall) after removing the dead M5 Way-2 / M6 fv16 verify headers: **1,542 ptxas function records — all 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads**; summed ptxas compile time **30,180.9 ms vs 51,148.6 ms in M6 (−41.0%)**; 0 errors; 2 pre-existing benign warnings (`kConvSideStride`, `cur_h`).
- **Muse Glimmer M8 audit (`logs/muse_glimmer/build_m8.log`, all 7 MG targets):** clean rebuild (45 build edges, **92.3 s** wall) of the M8 live-session pack: **1,542 ptxas function records — all 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads**; summed ptxas compile time **30,123.3 ms**; 0 errors; 0 warnings. All M8 quality/live gates re-ran on these binaries.
- **Unit/integration tests on final builds:** `citrus_server_host_test --tiktoken bench/tiktoken.model` PASS; `citrus_qsa_g1_test` PASS (0 failures); `citrus_gguf_test` PASS; `m5_prefill_bench --selftest` 15/15 PASS; `citrus_m5_sampler_test` failures=0.
- **CPU portability:** host code compiles with AVX2 + FMA + F16C baseline; AVX-512 kernels are confined to runtime-dispatched regions (`Q4_CPU_ISA=auto|avx512|avx2|scalar`). Parity checks live in `citrus_portability_test`.

## 5. Known limitations and open checks

- **Muse Glimmer 1.5 30B limitations (graduated v1.1, M8):** single prompt-end
  host-RAM anchor only (no multi-anchor ring, disk anchors or full session
  snapshots); warm path final logits differ from cold prefill on a cached
  generated span (greedy output tokens bit-identical, `partial_swa` logits
  bit-identical, `MG_PREFIX_FORCE_ANCHOR=1` for exact logits); general
  prose/chat T=1.0 decode ~28–35 tok/s (proposal TV limit; code ~99 tok/s);
  `k8v4rot` teacher-forced is 62/63 at
  one uncertain row (fp16 protocol 63/63; `--prefill-fp16` + `k8v4rot` 63/63);
  M=16 verify vs M=1 decode FP-order near-tie drift can flip greedy tokens in
  some long speculative runs (default spec is byte-identical to M5 spec at
  4K prose/code, 32K, 64K and 256K; 128K wt2 flips @125 with adaptive
  verify-T engaged; see §1.3); W8A8 G=256/512 and MAGIC candidates failed
  teacher-forced 63/63 and are not shipped; the slower fv16 verify GEMM and
  M5 Way-2 kernels were removed in M7; adaptive verify-T
  only shortens T after 24 sustained low-acceptance rounds (buckets
  {4,6,8,10,12,16}, ≤6 verify CUDA graphs); `k8v4rot` PPL 6.992948 vs
  6.986003 fp16 (W8A8 G=64 default; fallback 6.993212 / 6.988018).
- **`>2K` SWA verify parity (fixed in M2D):** the earlier M=16 verify-vs-decode
  10/16 gap at a 4K prefix (SWA ring overwrite) is fixed; M=16 verify parity is
  16/16 on prose128 and wt2_4096 in both KV modes.
- **Thin Mistral 5 IQ3_S PPL margin:** 6.0463524317 vs the 6.050 gate (margin 0.0036). Re-check after any M5 kernel/KV/sampler change.
- **`k8v4rot` vs fp16:** compressed KV rows can change greedy tokens relative to an fp16-KV run (top-1 same, logits `max_abs 0.308`); determinism is guaranteed within the same KV configuration.
- **IQ3_XXS decode is not uniformly faster than IQ3_S:** final locked measurements show XXS faster at 1K (91.1 vs 84.9), 4K (80.6 vs 76.8), 8K (76.8 vs 72.5), 32K (75.2 vs 74.2) and 64K (73.6 vs 72.2), but slower at 16K (70.3 vs 82.6), 128K (67.1 vs 70.4) and 200K (63.2 vs 67.8) because its MXFP4-MTP draft acceptance is lower at long context. Lowering `--draft-p-min` is not a win (measured ~0.54 acceptance and 64.4 tok/s at 128K in Wave 6B diagnostics); better XXS acceptance or quant-specific decode kernels remain open work.
- **Thermal margin at long context:** v1.0 256K Q3_K and 128K/200K long prefills reached 87 °C CPU peak under the locked 64% profile (88 °C target, 91 °C abort). The Wave 8 Q3_K 256K locked server run peaked at **91.0 °C** (`cpu_ge91_s=1.0`, below the 2 s abort threshold; 2,527.3 / 137.7 tok/s), so the 256K public cell uses the authoritative locked CLI run (`2,532.5` / `150.19` tok/s). NInfer-all 128K reached 90 °C in the reference comparison. Schedule long-context sweeps in a cool window (CPU <50 °C start) and monitor temperatures.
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

Expected final-locked values: Q3_K PPL `2.90975489` at chunk 2048 & 4096 (`det_2x=True`, all four locked greedy SHAs bit-exact), EXL3 PPL `2.91097674` / `2.90533049` (`det_2x=True`), IQ3_S PPL `6.0463524317`, IQ3_XXS PPL `6.0805354221`, M5 selftest 15 checks/0 failures, sampler `failures=0`, M5 NIAH `9/9`, Qwen4 NIAH `9/9`, 0 ptxas spill bytes.

Muse Glimmer 1.5 30B gates (Track 3, graduated v1.1, final M7 build): W8A8 G=64 default PPL `6.986003` (`fp16`) / `6.992948` (`k8v4rot`) vs oracle `6.9891` (`--prefill-fp16` fallback `6.988018` / `6.993212`), teacher-forced `63/63` (`fp16` protocol; `k8v4rot` 62/63 at one uncertain row), `det_2x=True`, NIAH `9/9`, kvv2 verify attention default (16/16 parity), fsr the only shipped verify GEMM (Way-2/fv16 headers removed in M7), DFlash-2 fast path + shared FP64 RoPE (128-gen oracle prose 5.2917 / code 12.7000 exact), confidence-gated adaptive verify-T (bit-identical to fixed T=16 at 4K–64K and 256K; 128K near-tie @125), live DFlash-2 + suffix decode (`82.75 / 111.10 / 111.69 / 101.78 / 35.94 / 27.73 tok/s`), dynamic zero-idle vision and live `:8090` UX E2E measured, 4K–256K context measured (256K peak 15,545 MiB), 0 ptxas spill bytes (7 targets, M7 clean build); Track 3 charts and the `llama.cpp b13735` baseline are published.
