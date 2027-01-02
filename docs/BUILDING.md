# Building & Testing

## Requirements

- Linux x86-64 (developed on Ubuntu 24.04)
- NVIDIA GPU: **Ampere `sm_86`, 16 GB+ VRAM is the primary target** (reference
  build and verification on RTX A5000 Laptop 16 GB). 24 GB+ Ampere cards
  (RTX 3090 / RTX A5000 Desktop) add KV headroom but are not separately
  benchmarked here; Qwen4 Q3_K with speculative decoding and `k6v4rot`
  already keeps 256/256 hot experts resident on 16 GB. Smaller 8–12 GB cards
  can run with reduced context and resident-expert budgets but are not
  primary targets. Blackwell and Hopper are untested.
- CUDA Toolkit **12.8+ / 13.x** (`nvcc`; set `CUDA_HOME` if it is not on `PATH`) — **only required for GPU targets**. CUDA-free host builds/tests work with just a C++20 compiler (`-DCITRUS_ENABLE_CUDA=OFF`).
- CMake **3.24+**, Ninja (recommended) or Make, and a C++20-capable GCC/Clang
- Python **3.10+** (model downloader + `tools/citrus_monitor.py` dashboard; CTest also runs `scripts/check_ptxas_spills.py --self-test`; dashboard and helper scripts are stdlib-only; `tools/make_brand_assets.py` optionally requires Pillow + NumPy for asset regeneration)
- Host RAM: **32 GB+ for Qwen4 Q3_K**; **64 GB+ recommended for EXL3 and Mistral 5** (PLE table + host-mapped weights/host-down sidecar); **128 GB recommended for Mistral 5 at 200K context** (default session snapshot ring is 8 slots / 10 GiB); **16 GB+ recommended (8 GB minimum) for Muse Glimmer 1.5 30B** (host-mmap embedding/selector tables + optional 2.06 GB vision projector; 118 MiB prompt-end prefix anchor)
- Disk space (see [MODELS.md](MODELS.md)):
  - Qwen4 Q3_K: ~40 GB (incl. BF16 mmproj + DFlash2)
  - Qwen4 EXL3: ~42 GB
  - Mistral 5 Nano IQ3_S: ~70 GB (incl. host-down sidecar, MTP, Pixtral mmproj)
  - Mistral 5 Nano IQ3_XXS: ~67 GB (incl. generated sidecar + shared MTP/mmproj)
  - Muse Glimmer 1.5 30B IQ3_XXS: ~17 GB (incl. DFlash-2 Q4_K + optional Q8_0 mmproj)

## Quick build

```bash
./scripts/build.sh
```

The script runs a Release CMake configure into `build/` (Ninja when available)
and builds with all available cores. It targets `sm_86` by default; pass a
semicolon-separated list for a multi-architecture fatbin:

```bash
CITRUS_CUDA_ARCHS="80;86;89;90;120" ./scripts/build.sh
```

Or invoke CMake directly:

```bash
cmake -S . -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCITRUS_CUDA_ARCHS="86" \
  -DCMAKE_CUDA_COMPILER="${CUDA_HOME:-/usr/local/cuda}/bin/nvcc"
cmake --build build -j "$(nproc)"
```

### CMake presets and CUDA-free host builds

`CMakePresets.json` provides three ready-to-use presets (Ninja generator):

```bash
# CUDA-free host static libraries + all host tests (no nvcc / cudart needed)
cmake --preset host-only
cmake --build --preset host-only
ctest --test-dir build/host-only -L cpu --output-on-failure

# CUDA-free host build with ASan + UBSan + LSan (hard-fail on any finding)
cmake --preset host-asan
cmake --build --preset host-asan
ctest --test-dir build/host-asan -L cpu --output-on-failure

# Full CUDA sm_86 Release build (equivalent to ./scripts/build.sh)
cmake --preset cuda-sm86
cmake --build --preset cuda-sm86 -j "$(nproc)"
```

`ctest -L cpu` runs all seven host tests: `citrus_server_host_test`,
`citrus_m5_sampler_test`, `citrus_mg_suffix_test`,
`citrus_runtime_options_test`, `citrus_chat_dialect_test`, `citrus_serve_test`,
and `citrus_ptxas_spill_tool_test` (the Python spill-checker self-test).
CUDA-free host builds also expose the static host libraries `citrus_http_host`,
`citrus_m5_sampler_host`, and the header-only `citrus_mg_suffix_host`, reused
by both host tests and the GPU server/CLI binaries.

### Build outputs

| Target | Description |
|---|---|
| `build/citrus` | Unified `citrus serve <model>` front door (family auto-detection + argv/env dispatch; `--dry-run-dispatch`, `--vram-cap-mib`, `--vram-budget-mib`) |
| `build/citrus_cli` | Qwen4-35B-A3B CLI: generation, PPL, batch generation, microbenchmarks |
| `build/citrus_server` | Qwen4-35B-A3B OpenAI-compatible HTTP server (shared `q4::HttpServer` host) |
| `build/citrus_m5` | Mistral 5 Nano / NemoChonk CLI (prefill/decode, MTP, vision, NLL) |
| `build/citrus_m5_server` | Mistral 5 Nano OpenAI-compatible HTTP server |
| `build/m5_host_down_sidecar` | Host-only CPU generator for the Mistral 5 `*.down_sidecar.bin` |
| `build/citrus_server_host_test` | Host-only Qwen4 server/HTTP/tokenizer test (no GPU to run) |
| `build/citrus_m5_sampler_test` | Host-only Mistral 5 sampler/rejection self-test |
| `build/citrus_m5_vision_test` | Mistral 5 Pixtral vision validation/parity/benchmark |
| `build/m5_prefill_bench` | Mistral 5 prefill `--selftest` / micro / profile |
| `build/citrus_mg` | Muse Glimmer 1.5 30B CLI: prefill/decode benchmarks, PPL, NLL, verify parity, DFlash-2 |
| `build/citrus_mg_server` | Muse Glimmer 1.5 30B OpenAI-compatible HTTP server (`:8090`, `0.1.0-m8`) |
| `build/citrus_mg_loader_test` | Muse Glimmer GGUF loader / 15-type dequant parity test |
| `build/citrus_mg_s8_test` | Muse Glimmer W8A8 coarse-group prefill and verify-GEMM self-test / benchmark |
| `build/citrus_mg_dflash_test` | Muse Glimmer DFlash-2 drafter parity, latency and commit benchmark |
| `build/citrus_mg_suffix_test` | Host-only Muse Glimmer suffix drafter / exact rejection-sampling test |
| `build/citrus_runtime_options_test` | Host-only typed runtime options registry / strict validation / secret-redaction test |
| `build/citrus_chat_dialect_test` | Host-only `ChatDialect` / tokenizer contract / `/metrics` host test |
| `build/citrus_serve_test` | Host-only `citrus serve` family detection / argv+env translation test |
| `build/citrus_mg_vision_test` | Muse Glimmer dynamic vision parity / 0-MiB-idle gate |
| `build/citrus_elastic_kv_test` | Elastic KV VMM allocator tests (GPU) |
| `build/citrus_portability_test` | CPU dispatch / digest parity checks |
| `build/citrus_gguf_test` | GGUF loader/dequant/parity integration test |
| `build/citrus_qsa_g1_test` | QSA grid kernel test |
| `build/citrus_p2a_test` | Core kernel/dense/MoE unit checks |
| `build/citrus_vision_test` | Qwen4 vision encoder parity checks |
| `build/citrus_p5e1a_test`, `build/citrus_p5e1b_test` | EXL3/MTP schema and unit checks |
| `build/citrus_bench_draft` | DFlash2 draft microbenchmark |
| `build/citrus_p1_micro` | Kernel microbenchmark |

For a minimal build of the primary deliverables only:

```bash
cmake --build build --target citrus citrus_server citrus_m5_server citrus_mg_server -j "$(nproc)"
```

Launch any checkpoint through the unified front door (`--dry-run-dispatch`
prints the detected family and resolved argv/env without touching the GPU):

```bash
./build/citrus serve models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8088 --vram-cap-mib 12288 --dry-run-dispatch
./build/citrus serve models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --host 127.0.0.1 --port 8080 -- --mmproj <mmproj.gguf> --drafter mtp
```
`--vram-cap-mib N` forwards a committed `cudaMalloc`+`cudaMemset` VRAM pad
(`CITRUS_VRAM_CAP_MIB`); `--vram-budget-mib N` forwards the planner budget
(`CITRUS_VRAM_BUDGET_MIB`).

> Building the full target set compiles Qwen4, Mistral 5 and Muse Glimmer 1.5
> binaries plus all self-test tools. A fresh clone configures with no
> externally supplied files.

## Build flags and options

| Option / environment | Default | Meaning |
|---|---|---|
| `-DCITRUS_ENABLE_CUDA=ON\|OFF` | `ON` | Build CUDA GPU targets. Set `OFF` for CUDA-free host libraries and CPU/CTest tests (no CUDA Toolkit or `nvcc` dependency). |
| `-DCITRUS_CUDA_ARCHS="..."` | `86` | CUDA architectures embedded in the fatbin. Multi-arch builds take longer. |
| `-DCITRUS_ENABLE_TEST_HOOKS=ON` | `OFF` | Compiles the Mistral 5 deterministic test hook (`M5_SERVER_ENABLE_TEST_HOOK=1`) into `citrus_m5_server` for regression tests only. Never enable release builds. |
| `CITRUS_BUILD_DIR` | `<repo>/build` | Build directory used by `scripts/build.sh` and the launchers. |
| `CITRUS_BUILD_TYPE` | `Release` | CMake build type used by `scripts/build.sh`. |
| `CUDA_HOME` | detected | CUDA toolkit root used by `scripts/build.sh` if `nvcc` is not on `PATH`. |
| `Q4_CPU_ISA=auto\|avx512\|avx2\|scalar` | `auto` | Runtime host backend override for CPU-side kernels and fallback paths. |
| `Q4_ELASTIC_KV=0` | enabled | Disable Elastic KV if needed (not recommended for 128K+ on 16 GB). |
| `Q4_L2_PERSIST=1` | off | Opt-in L2 persisting window for the first QSA layer; neutral/slightly slower in reference tests. |
| `Q4_TOKENIZER` / `Q4_MODEL_DIR` | — | Default tokenizer / model paths for the Qwen4 CLI and server. |
| `Q4_T8_MARGIN`, `Q4_T8_MARGIN_MIN_CTX` | `1.16`, `8192` | Wave 7A T=8 score-margin policy (GGUF); `Q4_T8_MARGIN=1.0` restores exact pre-7A behavior. |
| `Q4_PLE_MLOCK`, `Q4_EXL3_XHOST_FP16`, `Q4_EXL3_PARTIAL_FP16`, `Q4_EXL3_PARTIAL_FP16_DECODE` | `1`, `1`, `1`, auto | Wave 7B EXL3/PLE runtime knobs; see [SERVER.md](SERVER.md#engine-environment-knobs-final-locked-defaults). |

Host code is compiled with AVX2 + FMA + F16C baseline flags; AVX-512 code is
isolated in runtime-dispatched regions, so binaries run on CPUs without
AVX-512 and select AVX-512 VNNI automatically when available. The
`m5_host_down_sidecar` tool is a build-time host helper compiled as portable
baseline x86-64 code (no AVX-512/AVX2 flags), so it also runs on AVX2-only
hosts without `SIGILL`; it is not part of the serving path.

### Zero-spill rule

Every CitrusMaxima CUDA kernel is expected to compile with **0 bytes stack
frame, 0 bytes spill stores, 0 bytes spill loads** in `ptxas -v` output
(`-Xptxas=-O3,-v` is enabled for all CUDA targets). Inspect the build log and
treat any non-zero spill entry as a regression; do not silence the check by
removing `-v` or lowering optimization flags.

Final locked v1.0 builds (Wave 6B / 7A / 7B) and the final M7/M8 Muse Glimmer 1.5
clean builds all passed this audit with **0 nonzero spill records** — the final
M7/M8 Muse Glimmer builds report **1,542 ptxas records with 0 B stack frame /
0 B spill stores / 0 B spill loads across all 7 MG targets** (details in
[QUALITY.md](QUALITY.md)).

The automated spill/resource ratchet parses `ptxas -v` build logs (stdlib-only
Python 3.10+):

```bash
# Hard fail on any non-zero spill store/load; require at least one ptxas record
python3 scripts/check_ptxas_spills.py build.log --require-records

# Optional per-kernel register / shared-memory / stack-frame ratchet
python3 scripts/check_ptxas_spills.py build.log --write-baseline ptxas_baseline.json
python3 scripts/check_ptxas_spills.py build.log \
  --baseline ptxas_baseline.json --require-records \
  --max-reg-delta 0 --max-smem-delta 0

# Synthetic self-test (also run by ctest -L cpu)
python3 scripts/check_ptxas_spills.py --self-test
```

Spills always hard-fail. With `--baseline`, any newly introduced or increased
stack frame and any register/shared-memory regression above the configured
deltas also fail until the baseline is deliberately refreshed.

## Tests

Run tests from the repository root so relative paths (`bench/tiktoken.model`,
`models/...`) resolve.

### Zero-GPU fresh-clone smoke test

From any directory on a fresh checkout:

```bash
./scripts/smoke_fresh_clone.sh --with-host-tests
# expected: SMOKE_FRESH_CLONE: PASS
```

This runs `bash -n scripts/*.sh`, Python compile checks, launcher/downloader
dry-runs, optional `shellcheck` on public scripts, CMake source/include-closure
checking, the private-marker and Markdown-link guards,
`scripts/check_ptxas_spills.py --self-test`, and the host test suite
(`citrus_server_host_test`, `citrus_m5_sampler_test`, `citrus_mg_suffix_test`,
`citrus_runtime_options_test`, `citrus_chat_dialect_test`, `citrus_serve_test`).
The individual hygiene checks can also be run
directly:

```bash
python3 scripts/check_public_hygiene.py            # markers + cmake-closure + markdown-links
python3 scripts/check_public_hygiene.py markers
python3 tools/make_brand_assets.py --check         # Pomelo brand asset sync check (Pillow + NumPy)
```

### Host-only tests (no GPU required)

Fastest path (CMake preset, no CUDA dependency):

```bash
cmake --preset host-only
cmake --build --preset host-only
ctest --test-dir build/host-only -L cpu --output-on-failure
```

Or run the binaries directly after a CUDA build/preset:

```bash
# Qwen4 server/HTTP/tokenizer self-test
./build/citrus_server_host_test --tiktoken bench/tiktoken.model
# expected: SERVER_HOST_TEST: PASS

# Mistral 5 sampler/rejection self-test
./build/citrus_m5_sampler_test
# expected: all checks passed, failures=0

# Muse Glimmer suffix drafter/selector/rejection self-test
./build/citrus_mg_suffix_test
# expected: TEST_MG_SUFFIX: PASS

# Typed runtime options registry self-test
./build/citrus_runtime_options_test
# expected: RUNTIME_OPTIONS_TEST: PASS

# ChatDialect / tokenizer contract / host HTTP metrics self-test
./build/citrus_chat_dialect_test --tiktoken bench/tiktoken.model
# expected: CHAT_DIALECT_TEST: PASS

# Unified citrus serve detection + argv/env dispatch self-test
./build/citrus_serve_test --citrus ./build/citrus
# expected: CITRUS_SERVE_TEST: PASS
```

CI (`.github/workflows/host-tests.yml`) runs all seven `ctest -L cpu` tests in
a CUDA-free job and repeats them in an ASan + UBSan + LSan job via
`cmake --preset host-asan`. `.github/workflows/cuda-sm86-check.yml` is a
manual (`workflow_dispatch`) CUDA sm_86 compile + zero-spill check because
free GitHub runners have tight disk/time budgets for a full CUDA toolkit
image; activate it manually or attach a self-hosted CUDA runner.

### Mistral 5 GPU self-checks

```bash
# Prefill module self-test (requires an IQ3_S or IQ3_XXS GGUF)
./build/m5_prefill_bench \
  --model models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --selftest
# expected: selftest: PASS (15 checks, 0 failures on the final build)

# Pixtral vision validation / self-test (requires the Pixtral mmproj)
./build/citrus_m5_vision_test \
  --mmproj models/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --validate
./build/citrus_m5_vision_test \
  --mmproj models/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --selftest
```

Final locked M5 quality gates (see [QUALITY.md](QUALITY.md)):
`IQ3_S` WikiText-2 PPL `6.0463524317` (≤ 6.050), eval7 `2.8325186403` exact,
`IQ3_XXS` WikiText-2 PPL `6.0805354221` (≤ 6.0806), NIAH `k8v4rot` `9/9 PASS`.

```bash
# Mistral 5 WikiText-2 NLL gate (32 x 2048)
./build/citrus_m5 \
  --model models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  --nll-tokens-file <wikitext2_tokens.u32> \
  --nll-window 2048 --nll-stride 1024 --nll-chunks 32 \
  --kv-mode k8v4rot --nll-out nll_iq3s.json
```

### Muse Glimmer 1.5 GPU self-checks

Run on an idle GPU from the repository root (five test binaries; `vision` takes
`--cpu-only` or a Q8_0 `mmproj` for GPU mode):

```bash
./build/citrus_mg_loader_test \
  --model models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
./build/citrus_mg_s8_test \
  --model models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
./build/citrus_mg_dflash_test \
  --gguf models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --main-gguf models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --context-rows 48 --bench-iters 10 --window-test
./build/citrus_mg_suffix_test
./build/citrus_mg_vision_test --cpu-only
./build/citrus_mg_vision_test \
  --gguf models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
```

Final locked Muse Glimmer 1.5 quality gates (see [QUALITY.md](QUALITY.md)):
WikiText-2 PPL `6.986003` (`fp16`) / `6.992948` (`k8v4rot`) ≤ `7.0091`
(oracle `llama.cpp b13735` 6.9891), teacher-forced `63/63` (`fp16` protocol;
`k8v4rot` 62/63 at one uncertain row), NIAH `k8v4rot` `9/9`, `det_2x=True`,
M8 stochastic DFlash exact sparse `p/q` TVD `0.00516` (`T=0.7`) / `0.00514`
(`T=1.0`) (< 0.01), 54/54 live `:8090` UX E2E checks PASS, and 0 ptxas spills
(1,542 records across 7 targets).

### Qwen4 GPU and model-dependent tests

```bash
./build/citrus_elastic_kv_test
./build/citrus_portability_test
./build/citrus_qsa_g1_test

./build/citrus_gguf_test \
  --gguf models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --exl3 models/qwen4-exl3-4.17bpw \
  --tokens bench/eval_corpus.tokens.u32 \
  --json /tmp/gguf_units.json

./build/citrus_p2a_test --model models/qwen4-exl3-4.17bpw \
  --json /tmp/p2a_units.json

./build/citrus_vision_test \
  --mmproj models/gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --geometry-test
```

Final locked Qwen4 quality gates (see [QUALITY.md](QUALITY.md)): Q3_K
WikiText-2 matched-slice PPL `2.90975489` (≤ 2.9112), `det_2x=True`; EXL3 PPL
`2.91097674` (≤ 2.9196), `det_2x=True` at essay128/32K/64K; 0 ptxas spill bytes.

`bench/eval_corpus.tokens.u32` is a small bundled sample of token IDs used for
deterministic unit checks; full PPL gates need the full eval token stream
(8×2048 matched slice for Qwen4; 32×2048 for Mistral 5) — pass `--tokens-file`
/ `--nll-tokens-file` accordingly.

### Building the host-only tests manually

If you do not have CUDA available on a development machine, use
`cmake --preset host-only` as above, or compile the host tests with a normal
C++20 compiler:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  src/server/test_server_host.cpp src/server/tokenizer.cpp \
  src/server/prefix_anchor_cache.cpp src/server/http_server.cpp \
  src/vision/image_io.cpp src/common/runtime_options.cpp \
  -o /tmp/citrus_server_host_test
/tmp/citrus_server_host_test --tiktoken bench/tiktoken.model

g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  src/m5/m5_sampler.cpp bench/test_m5_sampler.cpp \
  -o /tmp/citrus_m5_sampler_test
/tmp/citrus_m5_sampler_test

g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  bench/test_mg_suffix.cpp -o /tmp/citrus_mg_suffix_test
/tmp/citrus_mg_suffix_test

g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  src/common/runtime_options.cpp bench/test_runtime_options.cpp \
  -o /tmp/citrus_runtime_options_test
/tmp/citrus_runtime_options_test
```

## Troubleshooting

### `nvcc` not found / CMake cannot find CUDAToolkit

- Export `CUDA_HOME` to your CUDA installation and add `$CUDA_HOME/bin` to `PATH`.
- Pass `-DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME"`.
- Verify with `nvcc --version` and `nvidia-smi`.

### GPU architecture mismatch / no kernel image available

- Build with the architecture matching your GPU: default `86` covers Ampere
  (RTX A5000/A4000/3090/3080/3070/3060). For other targets set
  `CITRUS_CUDA_ARCHS` (e.g. `"89"` for RTX 4090) — note Blackwell/Hopper are
  untested by the project.
- Check with `nvidia-smi --query-gpu=name,compute_cap --format=csv`.

### Qwen4 model fails to load

- Confirm all required files are present; for Q3_K, the shared Q8_0
  n-gram/PLE shard must exist as `...-00002-of-00002.gguf` beside shard 1
  (use `scripts/download_models.sh` or the manual symlink in [MODELS.md](MODELS.md)).
- For EXL3, download the complete `4.17bpw_h5_ng8` revision including
  `ngram_embedding.safetensors`, `mtp4.safetensors` and the tokenizer files.
- Check free VRAM; close other GPU processes or lower `--max-seq-len`.

### Mistral 5 model fails to start or is slow

- `--model` is required; the launcher resolves
  `models/nemochonk-iq3s/...IQ3_S.gguf` (or `nemochonk-iq3xxs/` for
  `M5_QUANT=iq3xxs`). Download with `./scripts/download_models.sh m5-iq3s` or
  `m5-iq3xxs`.
- If the host-down sidecar is missing, the server falls back to
  `--no-sidecar` (slower host offload). Generate it after building:
  `./build/m5_host_down_sidecar <model.gguf> <model.down_sidecar.bin> --threads 8 --verify`.
- If the MTP model is missing, the launcher falls back to `--drafter none`.
- If the Pixtral mmproj is missing, the server starts text-only (vision
  requests return HTTP 400 `unsupported_content`).

### Muse Glimmer 1.5 fails to start or vision/prefix notes

- Model files live in `models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/`
  (`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` + optional DFlash-2
  `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` + optional vision
  `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`); download with
  `./scripts/download_models.sh mg` (add `mg-vision` for the projector).
- `./scripts/start_mg_server.sh` serves `http://127.0.0.1:8090` with default
  `--max-ctx 65536` (up to `--max-ctx 262144` on 16 GB; 256K DFlash-2+Suffix
  peak 15,545 MiB / 15.18 GiB) and `--kv-mode k8v4rot`.
- Pass `--no-vision` for text-only serving: 0 MiB vision VRAM and 0 host RAM
  vision allocation (the Q8_0 `mmproj` is otherwise host-mapped and streamed
  dynamically with 0 MiB idle VRAM).
- Prefix reuse is a single prompt-end host-RAM anchor snapshot (M8; 118 MiB
  host / 0 MiB VRAM); there are no named multi-slot prefix anchors or disk
  session snapshots yet. `MG_PREFIX_FORCE_ANCHOR=1` forces the bit-identical
  `partial_swa` logits path.

### Tokenizer not found (Qwen4)

- Run from the repository root (the bundled `bench/tiktoken.model` is found
  automatically), pass `--tokenizer <path-to-tiktoken.model-or-tokenizer.json>`,
  or set `Q4_TIKTOKEN_MODEL`. Mistral 5 reads its Tekken tokenizer from the
  model GGUF metadata and does not use `bench/tiktoken.model`.

### OOM / CUDA allocation failures

- Qwen4: use `--kv-mode k6v4rot` and keep `--elastic-kv 1` enabled; lower
  `--max-seq-len` (e.g. 32768 or 131072) and/or `--chunk`. On 16 GB, EXL3
  should use `--max-seq-len 131072`; Q3_K supports 262144 with Elastic KV.
- Mistral 5: lower `M5_MAX_CTX` (default 204800) or `M5_BATCH_PREFILL_MAX`.
- Ensure no other process is using significant VRAM (`nvidia-smi`).

### Slow prefill / decode

- Qwen4: enable `--cuda-graph` and `--drafter dflash2+suffix --dflash2-dir models/dflash2`
  for speculative decoding; pass `--expert-profile configs/expert_freq_balanced.bin`.
- Mistral 5: keep the MTP drafter (`--mtp-model ... --drafter mtp`) and the
  host-down sidecar enabled; the launcher wires both automatically.
- On laptops, ensure the GPU is powered/clocked normally and no thermal
  throttling is active.

### Host RAM pressure on Mistral 5 long sessions

- The session snapshot ring defaults to 8 slots / 10 GiB host RAM. Lower
  `M5_SESSION_SLOTS` or `M5_SESSION_MAX_GB` for smaller machines; 128 GB RAM
  is recommended for 200K context multi-session use.

### Dashboard did not attach / no colors

- The Pomelo dashboard attaches only on interactive TTYs and requires Python
  3.10+; use `python3 tools/citrus_monitor.py --port <port>` manually, or pass
  `--no-dashboard` / `CITRUS_NO_DASHBOARD=1` to silence it in automation.
- It uses 24-bit Truecolor ANSI; a terminal without Truecolor support may show
  incorrect colors. Use `--snapshot-ansi` for non-interactive captures.
