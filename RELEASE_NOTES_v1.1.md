# CitrusMaxima v1.1 — Release Notes

**Release date:** 2027-01-02
**Engine:** CitrusMaxima v1.1 — original C++20 + CUDA inference engine (no PyTorch, no cuBLAS, no Python in the inference path)
**Focus:** Muse Glimmer 1.5 30B graduation (Track 3, M7) + M8 live-session pack + Qwen4-35B-A3B Q3_K Wave 8 update + live dashboard telemetry + long-term Ampere roadmap
**Reference hardware:** NVIDIA RTX A5000 Laptop 16 GB (`sm_86`, 48 SMs) · Intel Xeon W-11955M (8C/16T, AVX-512 VNNI) · 128 GB DDR4-3200 · Ubuntu 24.04 · CUDA 12.8 runtime / 13.x driver
**Benchmark profile:** paired thermal-locked laptop profile — GPU 1,335 MHz / 115 W, CPU 64% (RAPL 45/65 W), greedy `temperature=0`, `cached=0` verified, 12 s cooldown between engines — see [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md).

**Subject build:** Muse Glimmer 1.5 30B (`build/citrus_mg`, `build/citrus_mg_server`, server version `0.1.0-m8`) — final M8 clean build of all 7 MG targets, **1,542 ptxas records with 0 B stack frame / 0 B spill stores / 0 B spill loads**. Qwen4-35B-A3B `Q3_K` Wave 8 build (`build/citrus_server`, `build/citrus_cli`, `citrus_gguf_test`, `citrus_qsa_g1_test`, `citrus_server_host_test`) — clean 5-target rebuild, **3,691 ptxas records with 0 B spill stores / 0 B spill loads**, `citrus_server` sha256 `0a1b4ddecb8c296e…`.

## Highlights

- **Qwen4-35B-A3B `Q3_K` — Wave 8 update (v1.1)**
  - **Decode (tok/s, locked server 4K–128K, 150.19 @256K locked CLI):** **167.8 / 179.9 / 170.1 / 159.1 / 179.2** (+7.7–8.2% vs v1.0; **#1 at every Track 1 decode context**, including 64K 159.1 vs Seppia 158.5) and **150.2 @256K** (+25.2% vs 120.0; the locked server 256K run peaked at 91.0 °C ThermalGuard and measured 2,527.3 / 137.7 tok/s).
  - **Prefill (tok/s, same requests):** **2,922.3 / 2,908.0 / 2,880.3 / 2,860.3 / 2,794.9 / 2,532.5** at 4K / 16K / 32K / 64K / 128K / 256K (edges Basalt 2,921.5 at 4K; QEngine leads 4K–32K, Basalt leads 64K–256K). Short workloads `essay128` / `essay512` / `code512` decode **136.1 / 132.6 / 257.8**, prefill **759.6 / 754.5 / 766.4** tok/s.
  - **Retained changes:** shared-expert prefill GEMMs on `aux_stream` (bit-identical fork/join), `--chunk 4096` runtime large-M arena sizing (≤128K), decode `ld.global.nc.L2::256B` weight/state load hints, two-row-pair MoE batch reuse, QSA tree/merge/pool updates, GDN tree per-warp ancestor table + WY L2 hints, fused `lm_head_forward_argmax_launch`, `kColdModeFp16Split` 7-worker cooperative FP16 cold-expert split (256K), SSE per-round buffering/flush + JSON escape fast path.
  - **Quality:** WikiText-2 PPL **2.90975489** at chunk 2048 & 4096; EXL3 chunk-2048 PPL 2.90533049; `det_2x=True`; all four locked greedy SHAs bit-exact (`307140f1c4212912` / `b01f68a94156a24d` / `aaba81c399f9313b` / `2750866aedb9ffff`); NIAH 9/9; `citrus_gguf_test` 215/215; `citrus_qsa_g1_test` 0 failures; `citrus_server_host_test` PASS; 0 B ptxas spills. Updated Track 1 charts (`docs/assets/charts/track1_qwen4_{decode,prefill}_ctx.png`).

- **Muse Glimmer 1.5 30B (`IQ3_XXS`, `3.00 bpw`, `src/mg/`) graduates in v1.1 (M7)**
  - Isolated dense 52-layer hybrid SWA/global engine: GSQ-RCO GGUF loader/quantization, W8A8 coarse-group `G=64` INT8-TC prefill default (`--prefill-fp16` exact blocked FP16 fallback), kvv2 token-shared `k8v4rot` GQA attention, zero-SMEM register-fed `fsr` verify GEMM, DFlash-2 + persistent suffix speculation, confidence-gated adaptive verify-T (`--no-adaptive-t` restores fixed `T=16`), and dynamic zero-idle-VRAM Q8_0 vision.
  - **Prefill (tok/s, W8A8 G=64, `k8v4rot`):** **1,185.6 / 1,125.7 / 1,059.3 / 953.0 / 797.5 / 602.4** at 4K / 16K / 32K / 64K / 128K / 256K.
  - **Decode (tok/s, DFlash-2 + Suffix, greedy, gen 256):** **82.75** @4K prose, **111.10** @4K code, **111.69** @32K, **101.78** @64K, **35.94** @128K, **27.73** @256K; plain `M=1`: 28.04 / 27.68 / 26.66 / 25.87 / 24.82 / 23.05 at 4K prose / 4K code / 32K / 64K / 128K / 256K.
  - **Quality gates:** WikiText-2 PPL **6.9860** (`fp16`) / **6.9929** (`k8v4rot`) vs `llama.cpp b13735` oracle 6.9891 (gate ≤ 7.0091); teacher-forced **63/63** (`fp16` protocol; `k8v4rot` 62/63 at one uncertain row); `det_2x=True`; NIAH `k8v4rot` **9/9**; live `:8090` UX E2E **54/54** checks PASS.
  - **Context & vision:** 256K context fits 16 GB at **15,545 MiB (15.18 GiB)** peak with DFlash-2 + Suffix; dynamic Q8_0 vision streams from host mmap with **0 MiB idle VRAM** (`--no-vision` supported for 0 MiB / 0 host RAM vision).
  - **Published:** Track 3 charts (`docs/assets/charts/track3_mg_prefill_ctx.png`, `docs/assets/charts/track3_mg_decode_ctx.png`) and a locked-profile `llama.cpp b13735` baseline across 4K–128K (plain and DFlash-2, fp16/q8_0/q4_0 KV; fits 16 GB, max 14,329 MiB).

- **M8 Live-Session Pack (`0.1.0-m8`)**
  - **Exact stochastic DFlash-2:** top-16 selector proposal with exact sparse `min(1, p/q)` rejection + residual (unit-tested TVD **0.00516** at `T=0.7` / **0.00514** at `T=1.0`; the `T=0` greedy chain is bit-identical, 128/128 DFlash oracle 5.2917 prose / 12.7000 code). Measured cold-forced A/B: 4K prose `T=0.7` **20.8 → 35.7 tok/s**, `T=1.0` **20.8 → 30.0 tok/s**; 4K code `T=1.0` **99.1 tok/s**.
  - **Zero-extra-VRAM incremental prefix KV reuse:** single prompt-end host-RAM anchor snapshot (SWA + DFlash rings, **118 MiB host / 0 MiB VRAM**) with `warm` / `partial_swa` / `cold` modes; 5-turn 18.3–18.9K `T=1.0` live session TTFT **16.68 s → 0.455–0.538 s** (**34,957–40,705 effective tok/s**), idle VRAM constant 14,249 MiB; greedy `partial_swa` logits bit-identical (`max_abs=0`) and `warm` greedy output tokens bit-identical.
  - **Persistent order-16 suffix ring** and truthful `/stats` fields (`temperature/top_p/top_k`, `cached_tokens`, `prefix_hit_pct`, `prefill_mode`, `effective_prefill_tok_s`) plus `/metrics` `citrusmaxima_prefix_hit_pct`.

- **Dashboard & Server Telemetry**
  - Concurrent thread-per-connection `MgHttpServer` with 1 Hz live `/stats` telemetry, so the Pomelo dashboard shows **0 OFFLINE** polls during thinking/prefill.
  - Updated `tools/citrus_monitor.py` for Muse Glimmer 1.5 (engine/model/quant badges, dense no-MoE panel, drafter labels, and `8080 → 8088 → 8090` auto-probe).

- **Long-Term Ampere Roadmap**
  - New [docs/ROADMAP.md](docs/ROADMAP.md) covering the six Ampere (`sm_80` / `sm_86`) specialist lanes, explicit non-goals, 8 / 12 / 16 / 24 GB+ VRAM tier plan, and phased milestones (v1.1 → v2.0).

## Muse Glimmer 1.5 30B at a glance

| Item | Measured / detail |
|---|---|
| Checkpoint / KV / prefill | GSQ-RCO `IQ3_XXS` (`3.00 bpw`), `k8v4rot` global KV, W8A8 `G=64` exact prefill |
| Served id / endpoint | `muse-glimmer-1.5-30b` · `http://127.0.0.1:8090` (`./scripts/start_mg_server.sh`) |
| Context | 65,536 default; 262,144 measured on 16 GB |
| Disk / host RAM | ~17 GB disk (incl. DFlash-2 Q4_K + optional Q8_0 mmproj); 8 GB min / 16 GB recommended host RAM |
| Speculation | DFlash-2 + persistent order-16 suffix; confidence-gated adaptive verify-T default (`--no-adaptive-t` fixed `T=16`) |
| Vision | Dynamic host-mmap Q8_0 `mmproj`, 0 MiB idle VRAM, 16-entry / 256 MiB RAM cache; `--no-vision` = 0 MiB / 0 host RAM vision |
| Zero-spill audit | 1,542 ptxas records across 7 MG targets — 0 B stack / 0 B spill stores / 0 B spill loads |
| Live `:8090` UX E2E | 54/54 checks PASS (multi-turn, 4 reasoning efforts + invalid 400, cancel, stop/max_tokens/include_usage, vision MISS/HIT + `--no-vision`, monitor probe) |

## Install and verify in 30 seconds

```bash
./scripts/build.sh
./scripts/download_models.sh mg mg-vision   # ~17 GB: main IQ3_XXS + DFlash-2 + optional Q8_0 mmproj

./scripts/start_mg_server.sh --no-dashboard   # http://127.0.0.1:8090
curl -fsS http://127.0.0.1:8090/health
```

Static / host verification:

```bash
./scripts/smoke_fresh_clone.sh --with-host-tests   # SMOKE_FRESH_CLONE: PASS
python3 scripts/check_public_hygiene.py            # markers + cmake-closure + markdown-links PASS
```

## Known limitations (measured / open)

- Single prompt-end host-RAM prefix anchor only (no multi-slot named prefix anchors, disk anchors or full session snapshots); `warm` final logits differ from cold prefill due to verify-step vs W8A8 KV arithmetic (greedy output tokens bit-identical; `partial_swa` logits bit-identical `max_abs=0`).
- General prose/chat `T=1.0` decode measures ~28–35 tok/s (proposal TV limit); code reaches ~99 tok/s. No projection is claimed.
- `k8v4rot` teacher-forced 62/63 at one uncertain row (`fp16` protocol 63/63); W8A8 `G=256` / `G=512` and MAGIC candidates failed the 63/63 gate and are not shipped.
- 128K wt2 near-tie drift (@125 adaptive verify-T, @185 FP64 RoPE draft); M=16 verify vs M=1 decode logits differ by FP reduction order (documented).
- `--vision-resident` is a no-op (dynamic streaming always); `max_merged_tokens` 1024 (896×896); OPT-Tree (rank 3) and `fsr` UP=2 (rank 4) not implemented; commit-path CUDA-graph capture measured and not shipped (host enqueue 0.035 ms vs 1.13–1.40 ms GPU streaming).
- Mistral 5 v1.0 tables and the Qwen4 EXL3 v1.0 row are unchanged by v1.1; Qwen4 `Q3_K` is updated by the Wave 8 results above (Track 3 measurements remain separate from the Qwen4/Mistral 5 locks). The 256K Qwen4 `Q3_K` public cell uses the locked CLI run (server 256K run peaked at 91.0 °C ThermalGuard); 4K–32K prefill still trails QEngine and 64K–256K prefill trails Basalt-Ampere. See [RELEASE_NOTES_v1.0.md](RELEASE_NOTES_v1.0.md).

## Reproducibility and provenance

Charts: Track 3 charts were generated by `scripts/make_track3_charts.py` from `logs/muse_glimmer/m7/track3_results.json` (locked CitrusMaxima rows + fresh M7 `llama.cpp b13735` baseline); Track 1 charts were regenerated for the Qwen4 Q3_K Wave 8 lock (only the `CitrusMaxima v1.1 · Q3_K` curve/data updated; all other engines unchanged), with the 256K point explicitly labeled as locked CLI. Locked methodology and provenance: [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md), [docs/BENCHMARKS.md](docs/BENCHMARKS.md) §3/§8, and [docs/QUALITY.md](docs/QUALITY.md) §1.1/§1.3. Values not measured are shown as `—` or `fail`, never estimated.

CitrusMaxima source code is licensed under Apache-2.0 ([LICENSE](LICENSE), [NOTICE](NOTICE)); third-party notices and model licenses are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [docs/MODELS.md](docs/MODELS.md).
