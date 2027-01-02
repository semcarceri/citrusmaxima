# Setup & Client Integration

CitrusMaxima is a from-scratch C++20 + CUDA inference engine specialized for
**NVIDIA Ampere (`sm_86`, 16 GB+) GPUs**. It is built and verified on an
RTX A5000 Laptop 16 GB. The v1.0 release ships four first-class checkpoints:
Qwen4-35B-A3B (`Q3_K`, EXL3 `4.17bpw_h5_ng8`) and Mistral 5 Nano /
NemoChonk-95B-A7B (`IQ3_S`, `IQ3_XXS`). A third engine, **Muse Glimmer 1.5 30B**
(GSQ-RCO `IQ3_XXS`, served id `muse-glimmer-1.5-30b`, default `:8090`), is
graduated in **v1.1** (M7 final build; M8 live-session pack, server `0.1.0-m8`) (`start_mg_server.sh`).

This guide covers installation, model downloads, all three servers, the
**Pomelo Terminal Cockpit Dashboard v2**, copy-paste client configurations,
and a machine-friendly **agent setup contract**.

---

## 1. Requirements

| Component | Requirement |
|---|---|
| GPU | NVIDIA Ampere `sm_86` or newer, **16 GB VRAM minimum**. Reference: RTX A5000 Laptop 16 GB. 24 GB+ Ampere cards (RTX 3090 / RTX A5000 Desktop) add KV headroom and are not separately benchmarked; Qwen4 Q3_K with speculative decoding + `k6v4rot` keeps 256/256 hot experts resident on 16 GB. Blackwell (`sm_120`) and Hopper (`sm_90`) are untested. |
| OS / CPU | Linux x86-64 (developed on Ubuntu 24.04); AVX-512 VNNI auto-selected when available, AVX2+FMA+F16C baseline and scalar fallback built in. |
| Host RAM | **32 GB+ for Qwen4 Q3_K**; **64 GB+ recommended for EXL3 and Mistral 5** (PLE n-gram table + host-mapped weights/host-down sidecar); **128 GB recommended for Mistral 5 at 200K context** (session snapshot ring defaults to 8 slots / 10 GiB host RAM); **8 GB+ for Muse Glimmer 1.5 30B** (16 GB recommended; 16 GB VRAM min; M8 prefix anchor uses 118 MiB pinned host RAM). |
| CUDA | CUDA Toolkit **12.8+ / 13.x** (`nvcc`; export `CUDA_HOME` if not on `PATH`). |
| Build tools | CMake **3.24+**, Ninja (recommended), a C++20-capable GCC/Clang. |
| Runtime helpers | Python **3.10+** for the Pomelo dashboard (stdlib only) and helper scripts; `curl` or `python3` for launcher health checks; `ss` (iproute2) optional. |
| Model downloads | Hugging Face CLI (`hf` or `huggingface-cli`). Ubuntu 24.04 system `pip` is PEP 668-managed (`externally-managed-environment`); install in a virtual environment (`python3 -m venv .venv && . .venv/bin/activate && pip install -U "huggingface_hub[cli]"`) or with `pipx install "huggingface_hub[cli]"`. Set `HF_TOKEN` for authenticated/rate-limited access and `HF_ENDPOINT` for a mirror. |

### Minimum VRAM + Host RAM by context window (`64K / 128K / 200K / 256K`)

| Checkpoint | 64K (VRAM / RAM) | 128K (VRAM / RAM) | 200K (VRAM / RAM) | 256K (VRAM / RAM) |
|---|---|---|---|---|
| **Qwen4 `Q3_K`** | **16 GB** *(15.35 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** *(15.78 GiB)* / **32 GB** min *(48 GB rec)* | **16 GB** / **32 GB** min *(48–64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB mmap · 64 GB rec)* |
| **Qwen4 `EXL3`** | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB `Q4_PLE_MLOCK=0` · 64 GB rec)* | **16 GB** *(15.95 GiB)* / **48 GB** min *(32 GB `Q4_PLE_MLOCK=0` · 64 GB rec)* | **24 GB+** *(16 GB caps @ 128K)* | **24 GB+** *(16 GB caps @ 128K)* |
| **Mistral 5 `IQ3_S`** | **16 GB** *(15.27 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.80 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max)* |
| **Mistral 5 `IQ3_XXS`** | **16 GB** *(15.26 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96 GB rec)* | **16 GB** *(15.48 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 96–128 GB rec)* | **16 GB** *(15.79 GiB)* / **64 GB** min *(48 GB `--no-sidecar` · 128 GB rec)* | — *(204.8K max)* |
| **Muse Glimmer 1.5 `IQ3_XXS`** *(graduated v1.1)* | **16 GB** *(11.16 GiB prefill peak; 13.92 GiB DFlash-2+Suffix decode peak, `k8v4rot`)* / **8 GB** min *(16 GB rec)* | **16 GB** *(11.57 GiB prefill peak; 14.33 GiB DFlash-2+Suffix decode peak)* / **8 GB** min *(16 GB rec)* | — | **16 GB** *(12.41 GiB prefill peak; 15,545 MiB / 15.18 GiB DFlash-2+Suffix peak)* / **8 GB** min *(16 GB rec)* |

### Disk footprint per checkpoint

| Checkpoint | Served model id | Files / approximate disk |
|---|---|---|
| Qwen4-35B-A3B GSQ-RCO Q3_K | `qwen4-35b-a3b` | 38.4 GB GGUF (16.6 GB shard 1 + 21.8 GB n-gram shard 2) + 0.9 GB BF16 mmproj + 0.79 GB DFlash2 ≈ **40 GB** |
| Qwen4-35B-A3B EXL3 4.17bpw_h5_ng8 | `qwen4-35b-a3b-exl3` | ~41 GB snapshot + shared 0.9 GB mmproj + 0.79 GB DFlash2 ≈ **42 GB** |
| Mistral 5 Nano IQ3_S | `nemochonk` | 40.0 GB GGUF + ~24 GB (22.6 GiB) generated host-down sidecar + 3.5 GB MTP + 1.8 GB Pixtral mmproj ≈ **70 GB** |
| Mistral 5 Nano IQ3_XXS | `nemochonk` | 37.0 GB GGUF + locally generated host-down sidecar (~24–26 GB) + shared 3.5 GB MTP + 1.8 GB Pixtral mmproj ≈ **67 GB** |
| Muse Glimmer 1.5 30B *(graduated v1.1)* | `muse-glimmer-1.5-30b` | 12.63 GB `IQ3_XXS` GGUF + 1.88 GB DFlash-2 drafter + 2.06 GB Q8_0 mmproj ≈ **17 GB** |

---

## 2. Quickstart for humans

### Step 1 — Clone and build

```bash
git clone https://github.com/semcarceri/citrusmaxima.git
cd citrusmaxima
./scripts/build.sh
```

`build.sh` performs a Release CMake + Ninja build into `build/` with
`CITRUS_CUDA_ARCHS=86` by default (set `CITRUS_CUDA_ARCHS="80;86;89;90;120"`
for a multi-arch fatbin). See [BUILDING.md](BUILDING.md) for build options and
test targets.

> **Build before downloading.** Building first creates
> `build/m5_host_down_sidecar`, so the downloader can generate the Mistral 5
> host-down sidecar automatically in Step 2 (otherwise the downloader warns
> and the server falls back to the slower `--no-sidecar` path).

### Step 2 — Download one or more model bundles

On Ubuntu 24.04 the system Python rejects `pip install` with
`externally-managed-environment` (PEP 668). Install the Hugging Face CLI in a
virtual environment (or with `pipx`):

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -U "huggingface_hub[cli]"
# alternative: pipx install "huggingface_hub[cli]"
# optional: export HF_TOKEN=...   and/or   export HF_ENDPOINT=https://<mirror>
```

If you prefer not to use the CLI, `curl -L` can fetch the exact files from the
repository resolve URLs (`https://huggingface.co/<repo>/resolve/main/<file>`).

```bash
# Qwen4 Q3_K + BF16 vision mmproj + DFlash2 (~40 GB) — recommended default
./scripts/download_models.sh q3k

# Qwen4 EXL3 4.17bpw + DFlash2 + shared BF16 mmproj (~42 GB)
./scripts/download_models.sh exl3

# Mistral 5 Nano IQ3_S + Pixtral Q8_0 mmproj (+ sidecar if generator is built)
./scripts/download_models.sh m5-iq3s

# Mistral 5 Nano IQ3_XXS
./scripts/download_models.sh m5-iq3xxs

# Shared Mistral 5 extras: MXFP4 MTP drafter + Pixtral Q8_0 mmproj
./scripts/download_models.sh m5-extras

# Muse Glimmer 1.5 30B (IQ3_XXS main + DFlash-2 drafter; optional vision)
./scripts/download_models.sh mg
./scripts/download_models.sh mg-vision

# Everything above
./scripts/download_models.sh all
```

Useful downloader options:

```bash
./scripts/download_models.sh --list      # exact repos, filenames, sizes, SHA-256 (no network)
./scripts/download_models.sh --help
./scripts/download_models.sh --models-dir /fast/models q3k m5-iq3s
```

Notes:

- The Q3_K downloader creates the required shard-2 symlink
  (`Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf` →
  `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`) automatically.
- The Mistral 5 host-down sidecar (`*.down_sidecar.bin`) is generated locally
  from the quantized GGUF (not hosted on Hugging Face: ~24–26 GB on disk,
  ~45 s on the reference 8-core CPU). If the generator has not been built
  yet, the downloader prints the build-then-generate command; until then the
  server falls back to `--no-sidecar` with a warning. Manual run:

  ```bash
  ./build/m5_host_down_sidecar \
    models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
    models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.down_sidecar.bin \
    --threads 8 --verify
  ```

- Shared M5 extras (MTP + Pixtral mmproj) live in `models/nemochonk-iq3s/` and
  are auto-discovered by the M5 launcher for both IQ3_S and IQ3_XXS.
- Set `CITRUS_SKIP_SIDECAR=1` to skip sidecar generation during download.

### Step 3 — Start a server

```bash
# Qwen4-35B-A3B GSQ-RCO Q3_K on http://127.0.0.1:8088 (262,144 ctx)
./scripts/start_citrus_server.sh q3k

# Qwen4-35B-A3B EXL3 4.17bpw on http://127.0.0.1:8088 (131,072 ctx)
./scripts/start_citrus_server.sh exl3

# Mistral 5 Nano IQ3_S on http://127.0.0.1:8080 (204,800 ctx)
./scripts/start_m5_server.sh

# Mistral 5 Nano IQ3_XXS on http://127.0.0.1:8080 (204,800 ctx)
M5_QUANT=iq3xxs ./scripts/start_m5_server.sh

# Muse Glimmer 1.5 30B on http://127.0.0.1:8090 (65,536 default ctx)
./scripts/start_mg_server.sh --no-vision
```

Muse Glimmer 1.5 launcher options:

```bash
./scripts/start_mg_server.sh --no-vision          # text-only, 0 MiB vision VRAM
./scripts/start_mg_server.sh --no-dflash          # exact single-token decode
./scripts/start_mg_server.sh --kv-mode k8v4rot    # default; fp16 also available
./scripts/start_mg_server.sh --max-ctx 131072     # 64K default; 128K/256K measured
./scripts/start_mg_server.sh --prefill-fp16       # exact M2A blocked FP16 prefill
./scripts/start_mg_server.sh --mmproj models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf
```

The three launchers:

- Resolve the repository root from the script location (runnable from any directory).
- Bind **loopback `127.0.0.1` by default** (`--host 0.0.0.0` opts into LAN exposure).
- Wait for `GET /health` to return HTTP 200 before returning.
- Write logs/PIDs under `<repo>/logs/` and auto-attach the **Pomelo TUI dashboard** only on an interactive TTY (press `q` to detach while the server keeps running; `--no-dashboard` or `CITRUS_NO_DASHBOARD=1` disables it).
- Gracefully fall back when optional artifacts are missing (DFlash2 → `--drafter none`, M5 MTP → `--drafter none`, M5 mmproj → text-only, M5 sidecar → `--no-sidecar`; Muse Glimmer missing DFlash → `--no-dflash`, missing mmproj or `--no-vision` → text-only).

**Final locked defaults wired by the launchers:**

| | Qwen4 (`q3k` / `exl3`) | Mistral 5 (`IQ3_S` / `IQ3_XXS`) | Muse Glimmer 1.5 |
|---|---|---|---|
| KV mode | `--kv-mode k6v4rot` | `--kv-mode k8v4rot` (env `M5_KV_MODE`) | `--kv-mode k8v4rot` (env `MG_KV_MODE`) |
| Context | `--max-seq-len 262144` (`q3k`) / `131072` (`exl3`) | `--max-ctx 204800` | `--max-ctx 65536` (default; 128K/256K measured) |
| Drafting | `--drafter dflash2+suffix --dflash2-dir models/dflash2` | `--drafter mtp --draft-tokens 3 --draft-p-min 0.5 --gpu-suffix-max 64` | `--dflash-model <DFlash-2 GGUF>` (auto-discovered; DFlash-2 + suffix live, `--no-dflash`/`--no-suffix` disable) |
| Other | `--hybrid-mode int8 --cuda-graph --dynamic-hot 0 --chunk 2048 --elastic-kv 1 --prefix-anchors 8 --expert-profile configs/expert_freq_balanced.bin` | `--batch-prefill-max 256 --default-max-tokens 16384`, int8 host-down sidecar, `OMP_NUM_THREADS=8 M5_HOST_POOL=0 M5_TWO_STREAM=1` | `--default-max-tokens 4096`, W8A8 G=64 prefill default (`--prefill-fp16` fallback), `--no-vision` or dynamic `--mmproj`, CUDA graphs on by default |
| Auth | None (loopback default; do not expose untrusted) | Optional Bearer via `M5_API_KEY`; **required for non-loopback `--host`** | Optional Bearer via `MG_API_KEY`; **required for non-loopback `--host`** |

Stop commands:

```bash
# Mistral 5 Nano
./scripts/stop_m5_server.sh                # PID file: logs/m5_server.pid
./scripts/stop_m5_server.sh --port 8080    # fallback via 'ss' if PID file is stale

# Qwen4 (the launcher replaces a previous citrus_server on the same port automatically)
kill "$(cat logs/citrus_server_live.pid)"

# Muse Glimmer 1.5
kill "$(cat logs/mg_server.pid)"
```

### Step 4 — Verify in 30 seconds

```bash
# Qwen4 (:8088)
curl -fsS http://127.0.0.1:8088/health && echo
curl -fsS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "max_tokens": 64,
    "reasoning_effort": "off",
    "temperature": 0
  }'
```

```bash
# Mistral 5 Nano (:8080)
curl -fsS http://127.0.0.1:8080/health && echo
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "nemochonk",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "max_tokens": 64,
    "reasoning_effort": "low",
    "temperature": 0
  }'
```

```bash
# Muse Glimmer 1.5 30B (:8090; served model id muse-glimmer-1.5-30b)
curl -fsS http://127.0.0.1:8090/health && echo
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "max_tokens": 64,
    "reasoning_effort": "low",
    "temperature": 0
  }'
```

If the Mistral 5 server was started with `M5_API_KEY`, add
`-H "Authorization: Bearer $M5_API_KEY"` to `/v1/*` requests (Muse Glimmer
uses `MG_API_KEY` on the same pattern). `/health` and `/stats` stay
unauthenticated. Full endpoint reference: [API.md](API.md).

For a zero-GPU verification of a fresh checkout (shell/Python syntax,
launcher dry-runs, CMake/include closure, private-marker and Markdown-link
guards, plus both host-only tests), run:

```bash
./scripts/smoke_fresh_clone.sh --with-host-tests
# expected: SMOKE_FRESH_CLONE: PASS
```

---

## 3. Agent setup (machine-friendly contract)

This section is the deterministic setup/verification recipe for AI coding
agents and automation. Follow [AGENTS.md](../AGENTS.md) for repository rules.

### 3.1 Canonical command sequence (zero GPU for setup)

```bash
set -euo pipefail
cd <repo-root>

./scripts/build.sh
./scripts/download_models.sh --list
./scripts/download_models.sh q3k            # or: exl3 | m5-iq3s m5-extras | m5-iq3xxs m5-extras | mg mg-vision

# Start a server non-interactively (dashboard disabled automatically on non-TTY;
# pass --no-dashboard explicitly to guarantee it)
./scripts/start_citrus_server.sh q3k --no-dashboard
curl -fsS http://127.0.0.1:8088/health

# Or Mistral 5 (requires M5_API_KEY for non-loopback --host)
./scripts/start_m5_server.sh --no-dashboard
curl -fsS http://127.0.0.1:8080/health

# Or Muse Glimmer 1.5 30B (requires MG_API_KEY for non-loopback --host)
./scripts/start_mg_server.sh --no-vision --no-dashboard
curl -fsS http://127.0.0.1:8090/health
```

**Order matters:** build before downloading so `build/m5_host_down_sidecar`
exists and the M5 sidecar can be generated during download. Launchers return
only after `/health` returns HTTP 200 (up to ~4 min for Qwen4 / ~3 min for
Mistral 5) and print `ready: pid=… endpoint=… health=200`; on failure they
exit non-zero and print the log tail.

### 3.2 Model download targets

| Mode | Local target(s) under `$CITRUS_MODELS_DIR` (default `<repo>/models`) |
|---|---|
| `q3k` / `qwen4-q3k` | `gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf`, `...-00002-of-00002.gguf` (symlink), `gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf`, `dflash2/{config.json,model.safetensors}` |
| `exl3` / `qwen4-exl3` | `qwen4-exl3-4.17bpw/` (full revision snapshot + native `model.visual.*`), shared `dflash2/`, shared `gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf` |
| `m5-iq3s` | `nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf`, `...-IQ3_S.down_sidecar.bin`, `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` |
| `m5-iq3xxs` | `nemochonk-iq3xxs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf`, `...-IQ3_XXS.down_sidecar.bin`, shared mmproj |
| `m5-extras` | `nemochonk-iq3s/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, shared Pixtral Q8_0 mmproj, sidecars for downloaded M5 GGUFs |
| `mg` | `muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`, `.../dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` |
| `mg-vision` | `muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` |
| `all` | all of the above |

Environment knobs for downloads: `CITRUS_MODELS_DIR`, `CITRUS_BUILD_DIR`,
`CITRUS_FORCE_DOWNLOAD=1`, `CITRUS_SKIP_SIDECAR=1`, `CITRUS_SIDECAR_THREADS`
(default 8), `HF_TOKEN`, `HF_ENDPOINT`. Use `--models-dir DIR` to redirect.
The downloader skips files whose byte size matches exactly; `--list` is
network-free and machine-parseable.

### 3.3 Server endpoints, readiness, auth and logs

| Server | Launcher | Health URL | Base URL | Served model id(s) | Processes / log / PID | Auth |
|---|---|---|---|---|---|---|
| Qwen4 Q3_K | `scripts/start_citrus_server.sh q3k` | `http://127.0.0.1:8088/health` | `http://127.0.0.1:8088/v1` | `qwen4-35b-a3b` | `citrus_server` · `logs/citrus_server_live.log` · `.pid` | None (loopback default; `--host 0.0.0.0` warns) |
| Qwen4 EXL3 | `scripts/start_citrus_server.sh exl3` | `http://127.0.0.1:8088/health` | `http://127.0.0.1:8088/v1` | `qwen4-35b-a3b-exl3` | same as above (port replacement) | None |
| Mistral 5 IQ3_S | `scripts/start_m5_server.sh` | `http://127.0.0.1:8080/health` | `http://127.0.0.1:8080/v1` | `nemochonk` | `citrus_m5_server` · `logs/m5_server.log` · `.pid` | Optional `M5_API_KEY` Bearer; **required for non-loopback** |
| Mistral 5 IQ3_XXS | `M5_QUANT=iq3xxs scripts/start_m5_server.sh` | `http://127.0.0.1:8080/health` | `http://127.0.0.1:8080/v1` | `nemochonk` | same as above | same as above |
| Muse Glimmer 1.5 30B *(graduated v1.1)* | `scripts/start_mg_server.sh --no-vision` | `http://127.0.0.1:8090/health` | `http://127.0.0.1:8090/v1` | `muse-glimmer-1.5-30b` | `citrus_mg_server` · `logs/mg_server.log` · `.pid` | Optional `MG_API_KEY` Bearer; **required for non-loopback** |

- **Health response:** Qwen4 returns JSON with `status: "ok"`, `ready: true`, `model`, `max_seq_len`, queue fields (`max_queue: 1`); Mistral 5 returns `{"status":"ok","model":"nemochonk"}`.
- **Non-interactive automation:** always pass `--no-dashboard` or set `CITRUS_NO_DASHBOARD=1`. Launchers also skip the dashboard automatically when stdin/stdout are not TTYs; startup is non-blocking after `/health`.
- **Port ownership:** Qwen4 launcher stops a previous `citrus_server` on the selected port (non-Citrus listeners cause an error); Mistral 5 re-attaches if the same model/quant/port is already running and errors on a mismatched running server.
- **Stop:** `./scripts/stop_m5_server.sh` (supports `--pidfile FILE`, `--port PORT`); Qwen4 via `kill "$(cat logs/citrus_server_live.pid)"`.
- **Env overrides:** see [SERVER.md](SERVER.md) for the full `CITRUS_*` / `M5_*` tables and engine env knobs (`Q4_T8_MARGIN`, `Q4_PLE_MLOCK`, `Q4_EXL3_*`, `M5_SESSION_*`, etc.).

### 3.4 Verification gates (agents must run before handing off)

```bash
# Zero-GPU hygiene, build closure, launcher dry-runs, marker guard, host tests
./scripts/smoke_fresh_clone.sh --with-host-tests           # SMOKE_FRESH_CLONE: PASS
python3 scripts/check_public_hygiene.py                     # all three checks PASS

# Host-only tests (no GPU required)
./build/citrus_server_host_test --tiktoken bench/tiktoken.model   # SERVER_HOST_TEST: PASS
./build/citrus_m5_sampler_test                                    # failures=0

# GPU self-checks (only on an idle GPU)
./build/m5_prefill_bench --model models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf --selftest  # selftest: PASS (15 checks)
./build/citrus_m5_vision_test --mmproj models/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --validate
./build/citrus_m5_vision_test --mmproj models/nemochonk-iq3s/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --selftest
./build/citrus_gguf_test --gguf models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
  --exl3 models/qwen4-exl3-4.17bpw --tokens bench/eval_corpus.tokens.u32
./build/citrus_qsa_g1_test
./build/citrus_vision_test --mmproj models/gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf --geometry-test
./build/citrus_elastic_kv_test
./build/citrus_portability_test
```

Final locked quality expectations (see [QUALITY.md](QUALITY.md)): Qwen4 Q3_K
PPL `2.90975489` (`det_2x=True`), EXL3 PPL `2.91097674` (`det_2x=True`), M5 IQ3_S
PPL `6.0463524317`, eval7 `2.8325186403`, IQ3_XXS PPL `6.0805354221`, NIAH
`k8v4rot` `9/9`, and **0 ptxas spill bytes** for every CUDA kernel. Muse
Glimmer 1.5 30B (Track 3, graduated v1.1 / M7 final build, M8 live-session
pack `0.1.0-m8`): W8A8 G=64 default prefill PPL `6.986003` (`fp16`) /
`6.992948` (`k8v4rot`) vs oracle `6.9891` (`--prefill-fp16` fallback
`6.988018` / `6.993212`), teacher-forced `63/63` (`fp16` protocol),
`det_2x=True`, NIAH `9/9`, 0 spills; DFlash-2 + suffix (M8 exact stochastic
top-16 `p/q` + greedy bit-identical path), dynamic zero-idle vision, 256K
context and incremental prefix reuse (single 118 MiB host-RAM prompt-end
anchor, 0 MiB VRAM) are measured; Track 3 charts, the `llama.cpp b13735`
baseline and M8 A/B/live tables are published in BENCHMARKS.md §8.

### 3.5 Agent safety rules

- Never modify `configs/expert_freq_balanced.bin` (calibrated placement asset).
- Never commit `models/`, `logs/`, `build/`, `experiments/`, or private paths/hostnames/API tokens; run `python3 scripts/check_public_hygiene.py` before staging.
- Never weaken, skip, or fake a correctness or quality check; report measured numbers separately from projections and record binary/profile context.
- Run GPU tests/benchmarks only on an idle GPU, never while a live model server is serving.
- Do not run `git add`, `git commit`, `git push`, or history rewrites without explicit owner approval.
- Read the full coding-agent contract in [AGENTS.md](../AGENTS.md).

---

## 4. Terminal Cockpit Dashboard v2 (Pomelo)

`tools/citrus_monitor.py` is a zero-dependency Python 3 (3.10+, stdlib only)
terminal cockpit with the **Pomelo** pixel-art brand and warm espresso/gold
palette. It polls `GET /stats` and renders a 24-bit Truecolor, double-buffered
TUI with live throughput, hot-expert residency, request pipeline and telemetry.

![CitrusMaxima Pomelo Terminal Cockpit Dashboard v2 — Overview view](assets/dashboard_v2_overview.png)

- **Auto-attach:** `scripts/start_citrus_server.sh`,
  `scripts/start_m5_server.sh` and `scripts/start_mg_server.sh` attach the
  dashboard after `/health` succeeds, **only when stdin and stdout are
  interactive TTYs**. On non-TTY sessions (CI, Docker, pipes) the launchers
  return immediately with the server ready and no dashboard.
- **Auto-detect:** when no `--url`, `--host`, `--port` or `CITRUS_*` target is
  given, the monitor probes localhost `/health` in order **8080 → 8088 → 8090**
  (Mistral 5 → Qwen4 → Muse Glimmer 1.5) and falls back to `:8080`.
- **Disable:** pass `--no-dashboard` or set `CITRUS_NO_DASHBOARD=1`.
- **Detach:** press **`q`** (or `Ctrl+C`) to detach cleanly; **the server keeps
  running**. Re-attach at any time with the commands below.
- **Keys:** `1` Overview · `2` Engine · `3` Requests · `4` Hardware · `5` Logs
  · `Space` freeze/resume polling · `r` refresh now · `q` detach.
- **Minimum size:** 100×28 cells; default snapshot size is 126×36.
- **Truecolor only:** the TUI uses 24-bit ANSI colors (no 256-color fallback).

```bash
# Local servers
python3 tools/citrus_monitor.py --port 8088                       # Qwen4
python3 tools/citrus_monitor.py --port 8080 --log logs/m5_server.log
python3 tools/citrus_monitor.py --port 8090 --log logs/mg_server.log  # Muse Glimmer 1.5

# Remote / LAN server (server exposed with --host 0.0.0.0; M5 with M5_API_KEY)
python3 tools/citrus_monitor.py --host <server-lan-ip> --port 8088
python3 tools/citrus_monitor.py --url http://<server-lan-ip>:8080

# One-shot validated ANSI frame (non-interactive)
python3 tools/citrus_monitor.py --port 8080 --cols 126 --rows 36 \
  --snapshot-ansi <output.ansi>
```

Options: `--url`, `--host`, `--port` (default 8080), `--log`, `--interval`
(default 0.5 s), `--view 1..5`, `--snapshot-ansi PATH`, `--cols N`, `--rows N`.
Environment: `CITRUS_URL`, `CITRUS_HOST`, `CITRUS_PORT`, `CITRUS_LOG`.

When the target server is on the same host, the dashboard enriches `/stats`
with local `/proc` and `nvidia-smi` readings (CPU cores/threads, disk rates,
PCIe link, compute capability). `/stats` itself is fully self-contained for
remote monitoring.

Brand assets (`docs/assets/pomelo.png`, `docs/assets/social_preview.png`,
`docs/assets/dashboard_v2_overview.png`) are reproducible with
`python3 tools/make_brand_assets.py --generate --ansi <captured-frame.ansi>`;
`--check` verifies the embedded emblem and preview pixels.

---

## 5. Client & harness integration

All clients below talk to the OpenAI-compatible `/v1` surface. Defaults:

| Server | Base URL | Served model id(s) | Auth |
|---|---|---|---|
| Qwen4 | `http://127.0.0.1:8088/v1` | `qwen4-35b-a3b` (Q3_K, 262,144), `qwen4-35b-a3b-exl3` (EXL3, 131,072) | None (loopback default) |
| Mistral 5 Nano | `http://127.0.0.1:8080/v1` | `nemochonk` (IQ3_S / IQ3_XXS, 204,800) | Optional Bearer if `M5_API_KEY`/`--api-key` is set; required for non-loopback binds |
| Muse Glimmer 1.5 30B *(graduated v1.1)* | `http://127.0.0.1:8090/v1` | `muse-glimmer-1.5-30b` (IQ3_XXS, 65,536 default; measured to 256K) | Optional Bearer if `MG_API_KEY`/`--api-key` is set; required for non-loopback binds |

For LAN clients, start the server with `--host 0.0.0.0` and replace
`127.0.0.1` with the server's LAN address. For Mistral 5 Nano, non-loopback
binding requires `M5_API_KEY` (the launcher refuses otherwise); Qwen4 has no
built-in authentication, so expose it only on trusted networks (see
[SECURITY.md](../SECURITY.md)).

### 5.1 OpenCode (recommended)

Register the servers in `opencode.json` (project file or
`~/.config/opencode/opencode.json`). The provider uses
`@ai-sdk/openai-compatible`.

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "citrusmaxima": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "CitrusMaxima Qwen4 (local)",
      "options": {
        "baseURL": "http://127.0.0.1:8088/v1",
        "apiKey": "not-needed"
      },
      "models": {
        "qwen4-35b-a3b": {
          "name": "Qwen4-35B-A3B GSQ-RCO Q3_K + DFlash2",
          "reasoning": true,
          "tool_call": true,
          "attachment": true,
          "limit": { "context": 262144, "input": 229376, "output": 16384 },
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "variants": {
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" }
          }
        },
        "qwen4-35b-a3b-exl3": {
          "name": "Qwen4-35B-A3B EXL3 4.17bpw + DFlash2",
          "reasoning": true,
          "tool_call": true,
          "attachment": true,
          "limit": { "context": 131072, "input": 98304, "output": 16384 },
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "variants": {
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "xhigh": { "reasoningEffort": "xhigh" }
          }
        }
      }
    },
    "nemochonk": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "CitrusMaxima Mistral 5 Nano (local)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "not-needed"
      },
      "models": {
        "nemochonk": {
          "name": "Mistral 5 Nano / NemoChonk 95B-A7B (IQ3_S, MTP)",
          "reasoning": true,
          "tool_call": true,
          "attachment": true,
          "limit": { "context": 204800, "input": 190000, "output": 16384 },
          "modalities": { "input": ["text", "image"], "output": ["text"] },
          "variants": {
            "low": { "reasoningEffort": "low" },
            "high": { "reasoningEffort": "high" },
            "max": { "reasoningEffort": "max" }
          }
        }
      }
    }
  }
}
```

Select a model in the UI, or add a top-level `"model": "citrusmaxima/qwen4-35b-a3b"`
or `"model": "nemochonk/nemochonk"`.

Notes and tips:

- `attachment: true` plus `modalities.input: ["text", "image"]` enables image
  attachments (all four checkpoints support vision; Muse Glimmer 1.5 uses
  dynamic host-mmap vision with 0 MiB idle VRAM and a RAM embedding cache).
- Recommended `limit.output` is **16384**. Reasoning tokens count toward the
  output budget; higher `reasoning_effort` variants need more output headroom.
- **Reasoning effort variants:**
  - Qwen4 accepts `off`, `low`, `high`, `xhigh`.
  - Mistral 5 Nano accepts `low`, `high`, `max` only (`minimal`/`medium`/`xhigh` return HTTP 400).
  - Muse Glimmer 1.5 accepts `low`, `medium`, `high`, `xhigh` (default `xhigh`); reasoning is rendered/parsed in the GGUF template's `assistant to=self` block and streamed as `reasoning_content`.
- Keep `limit.context` within the served context (262144 / 131072 / 204800;
  Muse Glimmer 1.5 default 65536) and set `limit.input` below it so output
  tokens fit.
- **Muse Glimmer 1.5 provider:** `baseURL: "http://127.0.0.1:8090/v1"`,
  model id `muse-glimmer-1.5-30b`, `limit.context` 65536 (raise `--max-ctx`
  to 131072 or 262144 when needed), `limit.output` 4096–16384, reasoning
  variants `low`/`medium`/`high`/`xhigh`.
- `apiKey`: Qwen4 ignores the Authorization header (any placeholder works).
  If the Mistral 5 server was started with `M5_API_KEY` (or Muse Glimmer with
  `MG_API_KEY`), put that key here.
- For long agent sessions on Mistral 5 Nano, OpenCode's background compaction
  can trigger repeated long prefills; setting `"compaction": { "background": false }`
  keeps a single in-flight request.
- Connecting over LAN: change `baseURL` to `http://<server-lan-ip>:8088/v1` or
  `:8080/v1` and start the server with `--host 0.0.0.0` (Mistral 5 requires `M5_API_KEY`).

### 5.2 Claude Code / OpenAI-compatible proxies

CitrusMaxima exposes the **OpenAI Chat Completions API**
(`/v1/chat/completions`), not the Anthropic Messages API (`/v1/messages`).
Claude Code therefore cannot connect to it directly: point Claude Code at an
Anthropic↔OpenAI translation proxy (for example a LiteLLM proxy or
claude-code-router) that forwards to CitrusMaxima. This proxy path is the
standard integration pattern; it is not exercised by this repository's test
suite, so verify it against your proxy version.

LiteLLM proxy example:

```yaml
# litellm_config.yaml
model_list:
  - model_name: citrus-qwen4
    litellm_params:
      model: openai/qwen4-35b-a3b
      api_base: http://127.0.0.1:8088/v1
      api_key: not-needed
  - model_name: citrus-mistral5
    litellm_params:
      model: openai/nemochonk
      api_base: http://127.0.0.1:8080/v1
      api_key: not-needed   # or your M5_API_KEY
```

```bash
litellm --config litellm_config.yaml --port 4000

export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
export ANTHROPIC_AUTH_TOKEN=sk-local-proxy
claude
```

Any proxy you choose must forward streaming, `tools`/`tool_choice` and
`reasoning_content` (or map them to Anthropic thinking blocks). If you only
need an OpenAI-compatible agent harness, prefer OpenCode or the OpenAI SDK
path directly.

### 5.3 Cline / Roo Code (VS Code)

Open the provider settings and choose **OpenAI Compatible**:

| Field | Value |
|---|---|
| Base URL | `http://127.0.0.1:8088/v1` (Qwen4), `http://127.0.0.1:8080/v1` (Mistral 5), or `http://127.0.0.1:8090/v1` (Muse Glimmer 1.5) |
| API Key | `not-needed` (Qwen4) or your `M5_API_KEY` / `MG_API_KEY` if set |
| Model ID | `qwen4-35b-a3b`, `qwen4-35b-a3b-exl3`, `nemochonk`, or `muse-glimmer-1.5-30b` |
| Context window | `262144` (Q3_K) / `131072` (EXL3) / `204800` (Mistral 5) / `65536` default (Muse Glimmer 1.5) |
| Max output tokens | `16384` |
| Image support | Enable (Cline: "Supports Images"; Roo Code: model info → Image Support) |
| Streaming | Keep enabled |

Tool calling uses standard OpenAI `tools`/`tool_choice`. If your editor
rejects the request, verify `/v1/models` returns the exact model id you typed.

### 5.4 Continue

Add to `~/.continue/config.yaml` (or a workspace config; provider/schema
details can vary by Continue release — verify on your installed version):

```yaml
name: CitrusMaxima
version: 1.0.0
schema: v1
models:
  - name: Qwen4-35B-A3B Q3_K (local)
    provider: openai
    model: qwen4-35b-a3b
    apiBase: http://127.0.0.1:8088/v1
    apiKey: not-needed
    roles: [chat, edit, apply]
    capabilities: [image_input]
    defaultCompletionOptions:
      contextLength: 262144
      maxTokens: 16384
  - name: Qwen4-35B-A3B EXL3 (local)
    provider: openai
    model: qwen4-35b-a3b-exl3
    apiBase: http://127.0.0.1:8088/v1
    apiKey: not-needed
    roles: [chat, edit, apply]
    capabilities: [image_input]
    defaultCompletionOptions:
      contextLength: 131072
      maxTokens: 16384
  - name: Mistral 5 Nano IQ3_S (local)
    provider: openai
    model: nemochonk
    apiBase: http://127.0.0.1:8080/v1
    apiKey: not-needed   # or your M5_API_KEY
    roles: [chat, edit, apply]
    capabilities: [image_input]
    defaultCompletionOptions:
      contextLength: 204800
      maxTokens: 16384
```

### 5.5 Aider

```bash
# Qwen4 (:8088)
export OPENAI_API_BASE=http://127.0.0.1:8088/v1
export OPENAI_API_KEY=not-needed
aider --model openai/qwen4-35b-a3b --no-show-model-warnings
```

```bash
# Mistral 5 Nano (:8080)
export OPENAI_API_BASE=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=not-needed    # or your M5_API_KEY
aider --model openai/nemochonk --no-show-model-warnings
```

Aider's built-in model metadata does not include these model ids, so pass the
`openai/<served-model-id>` form with `--no-show-model-warnings` and set
`--map-tokens` / `--max-chat-tokens` explicitly if you want tighter context
budgets.

### 5.6 Open WebUI

Run Open WebUI (Docker):

```bash
docker run -d --name open-webui -p 3000:8080 \
  --add-host=host.docker.internal:host-gateway \
  -v open-webui:/app/backend/data \
  ghcr.io/open-webui/open-webui:main
```

Then in Open WebUI: **Admin Panel → Settings → Connections → OpenAI API**

| Field | Value |
|---|---|
| Base URL | `http://host.docker.internal:8088/v1` (Qwen4) or `:8080/v1` (Mistral 5) |
| API Key | `not-needed` (Qwen4) or your `M5_API_KEY` if set (Mistral 5) |

Save, then refresh the model list (`qwen4-35b-a3b`, `qwen4-35b-a3b-exl3` or
`nemochonk`). Enable vision/image capability on the model to attach images in
chat. For a native (non-Docker) Open WebUI install, use
`http://127.0.0.1:8088/v1` (or `:8080/v1`). On Linux you can alternatively run
the container with `--network host` and use `http://127.0.0.1:8088/v1`.

### 5.7 Raw `curl`

Non-streaming text request:

```bash
curl -sS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a one-line haiku about limes."}],
    "max_tokens": 128,
    "temperature": 0.6,
    "reasoning_effort": "low"
  }'
```

Streaming (SSE) request:

```bash
curl -N -sS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Count from 1 to 10."}],
    "max_tokens": 128,
    "stream": true,
    "stream_options": {"include_usage": true},
    "reasoning_effort": "off",
    "temperature": 0
  }'
```

Mistral 5 Nano: same bodies with `"model": "nemochonk"` and port `8080`; add
`-H "Authorization: Bearer $M5_API_KEY"` when `M5_API_KEY` is set. Vision
example (base64 data URI):

```bash
IMG_B64=$(base64 -w0 chart.png)
curl -sS http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"qwen4-35b-a3b\",
    \"messages\": [{
      \"role\": \"user\",
      \"content\": [
        {\"type\": \"image_url\", \"image_url\": {\"url\": \"data:image/png;base64,${IMG_B64}\"}},
        {\"type\": \"text\", \"text\": \"Describe this image in one sentence.\"}
      ]
    }],
    \"max_tokens\": 128,
    \"reasoning_effort\": \"low\",
    \"temperature\": 0
  }"
```

### 5.8 Python `openai` SDK

```python
from openai import OpenAI

# Qwen4 on :8088 (no auth; any non-empty placeholder key works)
client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Explain Elastic KV in two sentences."}],
    max_tokens=256,
    temperature=0,
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

```python
import os
from openai import OpenAI

# Mistral 5 Nano on :8080 (use M5_API_KEY if the server was started with one)
client_m5 = OpenAI(
    base_url="http://127.0.0.1:8080/v1",
    api_key=os.environ.get("M5_API_KEY", "not-needed"),
)
resp = client_m5.chat.completions.create(
    model="nemochonk",
    messages=[{"role": "user", "content": "Summarize the concept of prefix caching."}],
    max_tokens=256,
    temperature=0,
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

Vision with a base64 data URI:

```python
import base64
import pathlib
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8088/v1", api_key="not-needed")
b64 = base64.b64encode(pathlib.Path("chart.png").read_bytes()).decode("ascii")

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": "What numbers are shown in this chart?"},
        ],
    }],
    max_tokens=128,
    temperature=0,
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

Change `model` to `nemochonk` and `base_url` to `http://127.0.0.1:8080/v1`
for Mistral 5 Nano vision. Remote `http(s)` image URLs are rejected by the
server; use a data URI, a server-side local path, `file://`, or raw base64.

### 5.9 Compatibility summary

| Harness | Status | Notes |
|---|---|---|
| OpenCode | Verified path (text, image, tools) | `@ai-sdk/openai-compatible`; `attachment` + `modalities` |
| `curl`, OpenAI Python/TS SDK | Verified path | Base URL `.../v1` |
| Cline / Roo Code | Standard OpenAI-compatible provider | Enable image support for vision |
| Continue | Standard OpenAI-compatible provider | Use `provider: openai`, `apiBase`, `capabilities: [image_input]`; verify schema on your version |
| Aider | Standard OpenAI-compatible provider | `openai/<model-id>` + `--no-show-model-warnings` |
| Open WebUI | Standard OpenAI connection | Connect to `/v1`; enable vision on the model |
| Claude Code | Requires Anthropic↔OpenAI proxy | No `/v1/messages` endpoint; not tested here |
| LangChain / LiteLLM | Standard OpenAI-compatible client | Custom base URL |

---

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `nvcc not found` / CMake cannot find CUDAToolkit | Install CUDA 12.8+ or export `CUDA_HOME` (see [BUILDING.md](BUILDING.md)). |
| `citrus_server binary not executable` | Run `./scripts/build.sh` first, or pass `--build-dir` / set `CITRUS_BUILD_DIR`. |
| `required Q3_K model file missing` / `EXL3 model directory missing` | Run `./scripts/download_models.sh q3k` or `./scripts/download_models.sh exl3`. |
| `M5 model file missing` | Run `./scripts/download_models.sh m5-iq3s` or `m5-iq3xxs` (plus `m5-extras`). |
| `Muse Glimmer model file missing` | Run `./scripts/download_models.sh mg` (main GGUF + DFlash-2 drafter) and `./scripts/download_models.sh mg-vision` for the optional Q8_0 mmproj. |
| Muse Glimmer DFlash-2 / vision not active | The DFlash-2 drafter must be present (auto-discovered or `--dflash-model`); `--no-dflash` disables drafting and `--no-vision` / a missing mmproj starts text-only (image requests return HTTP 400 `unsupported_content`). Prefill defaults to W8A8 G=64; use `--prefill-fp16` for the exact M2A blocked FP16 path. |
| Q3_K shard 2 missing | Let the downloader create the symlink, or manually: `ln -sfn ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf`. |
| Port already in use | The Qwen4 launcher stops a previous CitrusMaxima server on that port; a non-Citrus process holding the port errors out. For M5, stop the existing server with `./scripts/stop_m5_server.sh` or choose another `--port` / `CITRUS_PORT` / `M5_PORT`. |
| OOM / CUDA allocation failure at long context | Lower `--max-seq-len` (Qwen4) or `M5_MAX_CTX`, close other GPU processes. Keep Qwen4 Elastic KV enabled (default). |
| M5 warning about missing host-down sidecar | Build with `./scripts/build.sh`, then run `m5_host_down_sidecar` as shown in Step 2 (~24–26 GB, ~45 s on the reference CPU). The server runs `--no-sidecar` until then. |
| Vision request returns 400 `unsupported_content` | The vision projector is missing: download the Qwen4 BF16 mmproj (`qwen4-q3k`/`qwen4-exl3`) or the Pixtral Q8_0 mmproj (`m5-extras` / `m5-iq3s`), or set `CITRUS_Q3K_MMPROJ` / `M5_MMPROJ`. |
| M5 200K context slow or host OOM | 128 GB host RAM is recommended at 200K. Reduce `M5_SESSION_SLOTS` (default 8) or `M5_SESSION_MAX_GB` (default 10). |
| `401 invalid api key` on Mistral 5 `/v1/*` | Send `Authorization: Bearer <M5_API_KEY>`. `/health` and `/stats` stay unauthenticated. |
| Mistral 5 launcher refuses `--host 0.0.0.0` | Set `M5_API_KEY=<secret>`; non-loopback binds require an API key by design. |
| `reasoning_effort` rejected with HTTP 400 | Mistral 5 accepts `low\|high\|max`; Qwen4 accepts `off\|low\|high\|xhigh`; Muse Glimmer accepts `low\|medium\|high\|xhigh`. |
| Dashboard did not attach | Non-TTY shell, `--no-dashboard`, or `CITRUS_NO_DASHBOARD=1`. Attach manually with `python3 tools/citrus_monitor.py --port <port>`. |
| `dashboard unavailable` | `python3` (3.10+) is missing (or `tools/citrus_monitor.py` is unavailable). |
| `'ss' not available; skipping port ownership scan` | Optional warning; install `iproute2` or rely on the PID files. |
| `health checks require curl or python3` | Install `curl` or `python3`. |
| `no kernel image is available` / arch mismatch | Rebuild with `CITRUS_CUDA_ARCHS` matching your GPU (default `86`). |
| `http(s) image_url is not supported` | Inline the image as a `data:image/...;base64,...` URI (or local path on the server host). |

For the full HTTP contract see [API.md](API.md), for server flags and env knobs see
[SERVER.md](SERVER.md), for checkpoint details see [MODELS.md](MODELS.md), for
benchmarks see [BENCHMARKS.md](BENCHMARKS.md), and for agent-facing rules see
[AGENTS.md](../AGENTS.md).
