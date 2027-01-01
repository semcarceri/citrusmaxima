# Contributing to CitrusMaxima

Thanks for helping improve CitrusMaxima. This repository is an original,
clean-room C++20 + CUDA inference engine for Ampere (`sm_86`, 16 GB+) GPUs.
Please read these rules before opening an issue or pull request.

## Ground rules

### Clean-room originality

- All engine, kernel, loader, server, tool and test code in this repository is
  an original implementation. Do **not** copy, vendor, translate or link code
  from llama.cpp/ggml, ExLlamaV3, Seppia, Strata, NInfer, PyTorch or any other
  inference engine.
- Referring to external engines by name and version for benchmark comparison is
  fine. Copying their implementation is not.
- Any new third-party asset or dependency requires an explicit license review,
  an entry in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and, when
  applicable, an entry in [NOTICE](NOTICE). Disclosed components currently live
  in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Model weights are never committed to this source repository.

### Zero-spill CUDA kernels

Every CUDA kernel compiled for CitrusMaxima must report **0 bytes stack frame,
0 bytes spill stores, 0 bytes spill loads** in `ptxas -v` output. Builds pass
`-Xptxas=-O3,-v` for all CUDA targets. Inspect the build log and reject any
kernel with a non-zero spill entry — do not hide spills by disabling `-v` or
lowering optimization flags.

### Never weaken a check

Correctness and quality gates are part of the product. Do not skip, disable,
loosen or fake a check to make a change pass. If a gate is genuinely affected
by a new feature, document the measurement and open the discussion in the PR.

### Keep private data out of the public tree

- Do not add LAN IPs, absolute home-directory paths, hostnames, scratch/temp
  directories, API tokens, model paths outside the repo, or internal developer
  notes to public files, scripts, docs or configs.
- Do not edit `configs/expert_freq_balanced.bin`; it is a calibrated placement
  asset. Treat it as read-only unless a change is explicitly justified with
  calibration evidence.
- Redact tokens, prompts and local paths from issue logs.

## Development workflow

### Build

```bash
./scripts/build.sh
```

Requirements and build options are in [docs/BUILDING.md](docs/BUILDING.md).

### Zero-GPU smoke checks

Run from any directory on a fresh clone:

```bash
./scripts/smoke_fresh_clone.sh --with-host-tests
```

This runs shell syntax checks, Python compilation, launcher/downloader
dry-runs, the private-marker and Markdown link guards, the CMake
source/include-closure check, and both host-only tests.

### Host-only tests (no GPU required)

```bash
# Qwen4 server/HTTP/tokenizer self-test
g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  src/server/test_server_host.cpp \
  src/server/tokenizer.cpp \
  src/server/prefix_anchor_cache.cpp \
  src/server/http_server.cpp \
  -o citrus_server_host_test
./citrus_server_host_test --tiktoken bench/tiktoken.model
# expected: SERVER_HOST_TEST: PASS

# Mistral 5 sampler/rejection self-test
g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  src/m5/m5_sampler.cpp bench/test_m5_sampler.cpp \
  -o citrus_m5_sampler_test
./citrus_m5_sampler_test
# expected: all checks passed, failures=0
```

CI runs the same two commands in [.github/workflows/host-tests.yml](.github/workflows/host-tests.yml).
GPU self-checks and model-dependent tests are listed in
[docs/BUILDING.md](docs/BUILDING.md#tests) and are expected when a change
touches kernels, loaders, samplers, caches, vision or server paths.

## Pull request expectations

Please keep PRs focused and include:

1. **Summary** — what problem this solves and why the approach was chosen.
2. **Scope** — files/subsystems changed and any user-visible behavior changes.
3. **Validation** — exact commands run and their measured results. Say
   explicitly what you did not run (for example, GPU-only tests on a
   host-only machine).
4. **Correctness gates** — when relevant, confirm deterministic greedy parity
   (`temperature=0`, cold vs warm/restored requests), speculative-decoding
   behavior on deterministic probes, prefix-anchor/snapshot restore parity,
   vision parity/cache reuse, and sampling determinism. Never claim a check
   passed unless you ran it.
5. **Zero-spill check** — if CUDA kernels changed, confirm every kernel in the
   build log shows 0 bytes stack frame and 0 bytes spill stores/loads.
6. **Benchmarks** — report measured numbers separately from projections.
   Include the binary commit/SHA and the exact measurement profile (including
   any clock, power or CPU caps). Never mix capped and uncapped results in the
   same table. See [docs/BENCHMARKS_METHODOLOGY.md](docs/BENCHMARKS_METHODOLOGY.md).
7. **Documentation** — update relevant docs under `docs/` when behavior,
   flags, defaults, routes or model requirements change.
8. **Licensing** — confirm the change is clean-room and that any new
   third-party asset or dependency has its license reviewed and notices
   updated.

Automated coding agents must not run `git add`, `git commit`, `git push` or
history rewrites without explicit maintainer approval.

By contributing, you agree that your contributions are licensed under the
repository's [Apache-2.0 License](LICENSE).
