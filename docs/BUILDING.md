# Building & Testing

## Requirements

- Linux x86-64
- NVIDIA GPU with CUDA support (`sm_80`, `sm_86`, `sm_89`, `sm_90` or `sm_120`; RTX A5000 Laptop `sm_86` is the reference target)
- CUDA Toolkit 12.8 or newer (includes `nvcc`; set `CUDA_HOME` if it is not on `PATH`)
- CMake 3.24+, Ninja (recommended) or Make, and a C++20-capable GCC/Clang
- Python 3 + `huggingface_hub` CLI only for model downloads
- Disk space: ~40 GB (Q3_K), ~41 GB (EXL3), ~1 GB (DFlash2)

## Quick build

```bash
./scripts/build.sh
```

The script runs a Release CMake configure (`build/`, Ninja) and builds with all available cores. It targets `sm_86` by default; override the architecture list for a multi-arch fatbin:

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

Outputs:

| Target | Description |
|---|---|
| `build/citrus_cli` | CLI: generation, PPL, batch generation, microbenchmarks |
| `build/citrus_server` | OpenAI-compatible HTTP server |
| `build/citrus_server_host_test` | Host-only server/HTTP/tokenizer test (no GPU needed to run) |
| `build/citrus_elastic_kv_test` | Elastic KV VMM allocator tests (GPU) |
| `build/citrus_portability_test` | CPU dispatch / digest parity checks |
| `build/citrus_gguf_test` | GGUF loader/dequant/parity integration test |
| `build/citrus_p2a_test` | Core kernel/dense/MoE unit checks |
| `build/citrus_vision_test` | Vision encoder parity checks |
| `build/citrus_p5e1a_test`, `build/citrus_p5e1b_test` | EXL3/MTP schema and unit checks |
| `build/citrus_bench_draft` | DFlash2 draft microbenchmark |

For a minimal build of the primary deliverables only:

```bash
cmake --build build --target citrus_cli citrus_server -j "$(nproc)"
```

## Build flags and options

| Option / environment | Default | Meaning |
|---|---|---|
| `-DCITRUS_CUDA_ARCHS="..."` | `86` | CUDA architectures embedded in the fatbin. Multi-arch builds take longer. |
| `CUDA_HOME` | detected | CUDA toolkit root used by `scripts/build.sh` if `nvcc` is not on `PATH`. |
| `Q4_CPU_ISA=auto\|avx512\|avx2\|scalar` | `auto` | Runtime host backend override for CPU-side kernels and fallback paths. |
| `Q4_ELASTIC_KV=0` | enabled | Disable Elastic KV if needed (not recommended for 128K+ on 16 GB). |
| `Q4_L2_PERSIST=1` | off | Opt-in L2 persisting window for the first QSA layer; neutral/slightly slower in reference tests. |
| `Q4_TOKENIZER` / `Q4_MODEL_DIR` | — | Default tokenizer / model paths for CLI and server. |

Host code is compiled with AVX2 + FMA + F16C baseline flags; AVX-512 code is isolated in runtime-dispatched regions, so binaries run on CPUs without AVX-512 and select AVX-512 VNNI automatically when available.

## Tests

Run tests from the repository root so relative paths (`bench/tiktoken.model`, `models/...`) resolve:

```bash
# Host-only (no GPU model needed)
./build/citrus_server_host_test

# GPU tests
./build/citrus_elastic_kv_test
./build/citrus_portability_test

# Model-dependent integration tests (download models first)
./build/citrus_gguf_test \
  --gguf models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --exl3 models/qwen4-exl3-4.17bpw \
  --tokens bench/eval_corpus.tokens.u32 \
  --json /tmp/gguf_units.json

./build/citrus_p2a_test --model models/qwen4-exl3-4.17bpw \
  --json /tmp/p2a_units.json

./build/citrus_vision_test --mmproj models/gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --geometry-test
```

`bench/eval_corpus.tokens.u32` is a small bundled sample of token IDs used for deterministic unit checks; integration tests that need more data accept `--tokens <path>`.

### Building the host-only server test manually

If you do not have CUDA available on a development machine, the server host test can be built with a normal C++20 compiler:

```bash
g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  src/server/test_server_host.cpp src/server/tokenizer.cpp \
  src/server/prefix_anchor_cache.cpp src/server/http_server.cpp \
  -o /tmp/citrus_server_host_test
/tmp/citrus_server_host_test --tiktoken bench/tiktoken.model
```

## Troubleshooting

### `nvcc` not found / CMake cannot find CUDAToolkit

- Export `CUDA_HOME` to your CUDA installation and add `$CUDA_HOME/bin` to `PATH`.
- Pass `-DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" -DCUDAToolkit_ROOT="$CUDA_HOME"`.
- Verify with `nvcc --version` and `nvidia-smi`.

### GPU architecture mismatch / no kernel image available

- Build with the architecture matching your GPU; e.g. `CITRUS_CUDA_ARCHS="89"` for RTX 4090, `"120"` for Blackwell, or `"80;86;89;90;120"` for distribution.
- Check with `nvidia-smi --query-gpu=name,compute_cap --format=csv`.

### Model fails to load

- Confirm all required files are present; for Q3_K, remember the shared Q8_0 n-gram/PLE shard must exist as `...-00002-of-00002.gguf` beside shard 1 (use `scripts/download_models.sh` or the manual symlink in [MODELS.md](MODELS.md)).
- For EXL3, download the complete `4.17bpw_h5_ng8` revision including `ngram_embedding.safetensors` and `mtp4.safetensors`.
- Check free VRAM; close other GPU processes or lower `--max-seq-len`.

### Tokenizer not found

- Run from the repository root (the bundled `bench/tiktoken.model` is found automatically), or pass `--tokenizer <path-to-tiktoken.model-or-tokenizer.json>`, or set `Q4_TIKTOKEN_MODEL`.

### OOM / CUDA allocation failures

- Use `--kv-mode k6v4rot` and keep `--elastic-kv 1` enabled.
- Lower `--max-seq-len` (e.g. 32768 or 131072) and/or `--chunk`.
- On 16 GB, EXL3 should use `--max-seq-len 131072`; Q3_K supports 262144 with Elastic KV.
- Ensure no other process is using significant VRAM (`nvidia-smi`).

### Slow prefill / decode

- Enable `--cuda-graph` for decode and ensure `--drafter dflash2+suffix --dflash2-dir models/dflash2` if you want speculative decoding.
- Pass `--expert-profile configs/expert_freq_balanced.bin`.
- Use the reference flags in [README.md](../README.md#model--cli-configuration).
- On laptops, ensure the GPU is powered/clocked normally and no thermal throttling is active.
