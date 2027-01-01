# Servers

CitrusMaxima ships two dependency-free, OpenAI-compatible HTTP servers:

| | Qwen4 server | Mistral 5 Nano server |
|---|---|---|
| Binary | `build/citrus_server` | `build/citrus_m5_server` |
| Launcher | `scripts/start_citrus_server.sh [q3k\|exl3]` | `scripts/start_m5_server.sh` |
| Default endpoint | `http://127.0.0.1:8088` | `http://127.0.0.1:8080` |
| Served model id(s) | `qwen4-35b-a3b`, `qwen4-35b-a3b-exl3` | `nemochonk` |
| Default context | 262,144 (Q3_K) / 131,072 (EXL3) | 204,800 |
| Default KV mode | `k6v4rot` | `k8v4rot` |
| Stops with | `kill "$(cat logs/citrus_server_live.pid)"` | `scripts/stop_m5_server.sh` |

Both expose `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`,
`/stats` and `/v1/stats`; Qwen4 additionally serves Prometheus `/metrics`.
See [API.md](API.md) for the full HTTP contract and [SETUP.md](SETUP.md) for
client configurations and the agent setup contract.

## Starting servers

### Qwen4 (`scripts/start_citrus_server.sh`)

```bash
./scripts/start_citrus_server.sh q3k     # GSQ-RCO Q3_K  -> qwen4-35b-a3b (262,144 ctx)
./scripts/start_citrus_server.sh exl3    # EXL3 4.17bpw -> qwen4-35b-a3b-exl3 (131,072 ctx)
```

What the launcher does:

- Resolves the repo root from the script location, binds `127.0.0.1:8088` by
  default, stops any previous `citrus_server` on the selected port, starts the
  new instance in the background, writes `logs/citrus_server_live.pid`, and
  waits for `/health` to return 200.
- Applies the final locked reference flags: `--hybrid-mode int8`,
  `--kv-mode k6v4rot`, `--cuda-graph`, `--dynamic-hot 0`, `--chunk 2048`,
  `--elastic-kv 1` (or `Q4_ELASTIC_KV=1`), `--prefix-anchors 8`,
  `--expert-profile configs/expert_freq_balanced.bin`,
  `--served-model-name <id>`. Q3_K uses `--max-seq-len 262144`; EXL3 uses
  `131072` (override with `CITRUS_MAX_SEQ_LEN`).
- Wires the vision projector: Q3_K auto-discovers `mmproj-*.gguf` beside the
  model (override `CITRUS_Q3K_MMPROJ`), EXL3 loads its native `model.visual.*`
  weights. If no mmproj is present for Q3_K it warns and starts text-only.
- Wires the drafter: `--drafter dflash2+suffix --dflash2-dir models/dflash2`
  by default (override `CITRUS_DRAFTER` with `none|dflash2|dflash2+suffix|mtp`
  or `CITRUS_DFLASH2_DIR`). If the DFlash2 directory is missing/empty it warns
  and falls back to `--drafter none`.
- Auto-attaches the **Pomelo TUI dashboard** on interactive TTYs only; press
  `q` inside it to detach while the server keeps running. `--no-dashboard` or
  `CITRUS_NO_DASHBOARD=1` disables it; non-TTY shells skip it automatically.

Options: `--models-dir DIR`, `--build-dir DIR`, `--host HOST`, `--port PORT`,
`--drafter MODE`, `--no-dashboard`, `--help`.

| Environment variable | Default |
|---|---|
| `CITRUS_ROOT` | repository root (from script path) |
| `CITRUS_MODELS_DIR` | `$CITRUS_ROOT/models` |
| `CITRUS_BUILD_DIR` | `$CITRUS_ROOT/build` |
| `CITRUS_BIN` | `$CITRUS_BUILD_DIR/citrus_server` |
| `CITRUS_LOG_DIR` | `$CITRUS_ROOT/logs` |
| `CITRUS_HOST` / `CITRUS_PORT` | `127.0.0.1` / `8088` |
| `CITRUS_DRAFTER` | `dflash2+suffix` |
| `CITRUS_DFLASH2_DIR` | `<models>/dflash2` |
| `CITRUS_Q3K_MODEL` | `<models>/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` |
| `CITRUS_Q3K_MMPROJ` | `<models>/gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf` |
| `CITRUS_EXL3_MODEL` | `<models>/qwen4-exl3-4.17bpw` |
| `CITRUS_TOKENIZER` | `<repo>/bench/tiktoken.model` |
| `CITRUS_EXPERT_PROFILE` | `<repo>/configs/expert_freq_balanced.bin` |
| `CITRUS_MAX_SEQ_LEN` | `262144` (q3k) / `131072` (exl3) |
| `CITRUS_NO_DASHBOARD=1` | off |

The launcher requires `curl` or `python3` for health checks; `ss` is optional
(used to find/stop a previous listener; otherwise PID-file fallback).

### Mistral 5 Nano (`scripts/start_m5_server.sh` / `stop_m5_server.sh`)

```bash
./scripts/start_m5_server.sh                    # IQ3_S, serves http://127.0.0.1:8080
M5_QUANT=iq3xxs ./scripts/start_m5_server.sh    # IQ3_XXS
./scripts/stop_m5_server.sh                     # stop (pidfile logs/m5_server.pid)
./scripts/stop_m5_server.sh --port 8080         # fallback via 'ss' if pidfile stale
```

What the launcher does:

- Resolves the repo root from the script location; binds `127.0.0.1:8080` by
  default. Logs to `logs/m5_server.log`, PID to `logs/m5_server.pid`. If an M5
  server is already running from the PID file, it re-attaches the dashboard
  instead of launching a second instance (errors if the requested quant/model/port differs).
- Selects IQ3_S (`m5`/`iq3s`) or IQ3_XXS (`iq3xxs`) with quant-correct GGUF
  and sidecar paths.
- Auto-discovers shared extras: `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`
  in the quant dir → `models/nemochonk-iq3s/` → `models/nemochonk-common/` →
  anywhere under `models/`; Pixtral mmproj prefers
  `mmproj-...-Q8_0.gguf` then `BF16`. Override with `M5_MTP` / `M5_MMPROJ`.
- Graceful fallbacks: missing mmproj → text-only with warning; missing MTP →
  `--drafter none`; missing sidecar → `--no-sidecar`.
- Passes the Wave 6B reference configuration: `--max-ctx 204800
  --kv-mode "$M5_KV_MODE"` (default `k8v4rot`), `--batch-prefill-max 256
  --gpu-suffix-max 64 --default-max-tokens 16384`, `--drafter mtp
  --draft-tokens 3 --draft-p-min 0.5` when the MTP file is present, and only
  passes `--api-key` when `M5_API_KEY` is explicitly set.
- **Refuses non-loopback `--host` without `M5_API_KEY`** (clients send
  `Authorization: Bearer <key>`). Warns on any non-loopback bind.
- Runs with `OMP_NUM_THREADS=8` (`M5_OMP_NUM_THREADS`), `M5_HOST_POOL=0`,
  `M5_TWO_STREAM=1`, `M5_HOST_SPIN_US=0`, `M5_HOST_PIN=1` by default.
- Auto-attaches the **Pomelo TUI dashboard** on interactive TTYs only; press
  `q` to detach while the server keeps running. `--no-dashboard` or
  `CITRUS_NO_DASHBOARD=1` disables it; non-TTY shells skip it automatically.

Options: `--models-dir DIR`, `--build-dir DIR`, `--quant NAME`
(`iq3s`/`iq3_s`, `iq3xxs`/`iq3_xxs`), `--host HOST`, `--port PORT`,
`--no-dashboard`, `--help`.

| Environment variable | Default |
|---|---|
| `M5_QUANT` | `iq3s` |
| `M5_MODEL` | `<models>/nemochonk-<iq3s\|iq3xxs>/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-<TAG>.gguf` |
| `M5_SIDECAR` | `<quant dir>/...-<TAG>.down_sidecar.bin` |
| `M5_MTP` | auto-discovered MXFP4 MTP GGUF |
| `M5_MMPROJ` | auto-discovered Pixtral Q8_0 (then BF16) mmproj |
| `M5_HOST` / `M5_PORT` | `127.0.0.1` / `8080` |
| `M5_MAX_CTX` | `204800` |
| `M5_KV_MODE` | `k8v4rot` (`fp32\|fp16\|k8v4rot`; passed as `--kv-mode`) |
| `M5_BATCH_PREFILL_MAX` | `256` |
| `M5_GPU_SUFFIX_MAX` | `64` |
| `M5_API_KEY` | empty (no auth; loopback default; **required for non-loopback**) |
| `M5_OMP_NUM_THREADS` | `8` |
| `M5_HOST_POOL` / `M5_TWO_STREAM` | `0` / `1` |
| `M5_HOST_SPIN_US` / `M5_HOST_PIN` | `0` / `1` |
| `M5_DRAFT_TOKENS` / `M5_DRAFT_P_MIN` | `3` / `0.5` |
| `M5_DEFAULT_MAX_TOKENS` | `16384` |
| `M5_BIN` / `M5_PIDFILE` / `M5_LOG` | `$BUILD_DIR/citrus_m5_server` / `$LOG_DIR/m5_server.pid` / `$LOG_DIR/m5_server.log` |
| `CITRUS_ROOT`, `CITRUS_MODELS_DIR`, `CITRUS_BUILD_DIR`, `CITRUS_LOG_DIR` | repository-relative defaults |
| `CITRUS_HOST` / `CITRUS_PORT` | fallbacks when `M5_HOST`/`M5_PORT` unset |
| `CITRUS_NO_DASHBOARD=1` | off |

`stop_m5_server.sh` supports `--pidfile FILE` (default `$M5_PIDFILE` or
`logs/m5_server.pid`) and `--port PORT` (listener lookup via `ss` that
verifies the process cmdline matches `citrus_m5_server`).

### Host-down sidecar (`m5_host_down_sidecar`)

The optional Mistral 5 host-down sidecar (`*.down_sidecar.bin`) is generated
locally from the quantized GGUF by the host-only tool built by
`scripts/build.sh`:

```bash
./build/m5_host_down_sidecar \
  models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf \
  models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.down_sidecar.bin \
  --threads 8 --verify
```

`scripts/download_models.sh` runs it automatically when present (`--verify`).
Without the sidecar the M5 server runs `--no-sidecar` (slower host offload).

## Server flags

### Qwen4 `citrus_server`

```text
--model <dir|gguf>          model directory or GGUF main shard
--tokenizer <path>          tiktoken.model, tokenizer.json, or model directory
--served-model-name <id>    model id returned by /v1/models
--host <addr> --port <n>    listen address and port (default 127.0.0.1:8088)
--drafter none|dflash2|dflash2+suffix|mtp
--dflash2-dir <dir>         DFlash2 drafter directory
--mmproj <path>             vision projector for GGUF models
--max-seq-len <n>           context capacity (default 8192; launcher: 262144 Q3_K / 131072 EXL3)
--hybrid-mode int8|direct
--kv-mode k6v4rot|int8|q4rot|k8v4rot|...
--expert-profile <path>     calibrated expert placement profile
--chunk N                   prefill chunk size (default 1024; launcher: 2048)
--cuda-graph                capture CUDA graphs for decode/verify
--dynamic-hot 0|1           dynamic hot-expert promotion (launcher: 0)
--prefix-anchors N          number of host prefix anchors (default 8; 0 disables)
--anchor-stride N           anchor spacing in tokens (default 2048)
--default-max-tokens N      default max_tokens when omitted (default 512)
--default-temperature F     default temperature (default 0.6; 0 = greedy)
--default-top-p F           default top_p (default 0.95)
--default-top-k N           default top_k (default 20)
--default-presence-penalty F / --default-frequency-penalty F / --default-repetition-penalty F
--reasoning-effort off|low|high|xhigh   default reasoning effort (default high)
--stats-poll-ms N           GPU/system telemetry poll interval (default 500)
--no-system-stats           disable nvidia-smi and /proc polling
--demo-echo                 wire-format demo backend without an engine (smoke tests only)
```

Elastic KV is enabled by default (`Q4_ELASTIC_KV=1`); set `Q4_ELASTIC_KV=0`
only for debugging.

### Mistral 5 `citrus_m5_server`

```text
--model <gguf>              IQ3_S or IQ3_XXS GSQ-RCO GGUF (required)
--mtp-model <gguf>          MXFP4 MTP drafter GGUF
--host-down-sidecar <bin>   generated host-down sidecar
--no-sidecar                disable the host-down sidecar
--mmproj <path>             Pixtral vision projector (Q8_0 preferred, BF16 supported)
--host <addr> --port <n>    listen address and port (default 127.0.0.1:8080)
--max-ctx N                 context capacity (default 204800)
--drafter none|mtp          enable/disable MTP speculative decoding (default mtp)
--draft-tokens N            MTP draft tokens per step, 1..7 (default 3)
--draft-p-min P             MTP minimum draft acceptance probability (default 0.5)
--kv-mode fp32|fp16|k8v4rot   KV cache mode: fp32 (2048 B/row), fp16 (1024 B/row),
                             or k8v4rot compressed (416 B/row + 136 B Q8 indexer rows).
                             Binary default and launcher default: k8v4rot.
--kv-fp16 0|1               Compatibility alias: 0 = fp32, 1 = fp16. Prefer --kv-mode.
--no-kv-fp16                Disable fp16 KV (same as --kv-mode fp32 / --kv-fp16 0)
--batch-prefill-max N       short-prompt batch-prefill threshold (default 256)
--gpu-suffix-max N          suffix-swap GPU length threshold (binary default 2048;
                             the launcher passes 64)
--prefix-anchors N          host prefix anchors (default 8)
--anchor-stride N           periodic anchor stride in tokens (default 1024)
--no-prefix-cache           disable prefix anchors/snapshots
--hot-pin-slots N           hot-expert pin slots override
--api-key KEY               Bearer token for /v1/* (empty = no auth)
--default-max-tokens N      default max tokens when omitted (binary default 8192; launcher passes 16384)
--help
```

### Engine environment knobs (final locked defaults)

| Variable | Default | Effect |
|---|---|---|
| `Q4_CPU_ISA` | `auto` | Host CPU backend override: `auto\|avx512\|avx2\|scalar` |
| `Q4_ELASTIC_KV` | `1` | Elastic KV via CUDA VMM (Qwen4); `0` disables for debugging |
| `Q4_T8_MARGIN` | `1.16` | Wave 7A static T=8 score-margin gate applied below 96K for GGUF (set `1.0` to restore pre-7A behaviour; EXL3 applies it only when explicitly set) |
| `Q4_T8_MARGIN_MIN_CTX` | `8192` | Minimum prompt position for the T=8 margin policy |
| `Q4_PLE_MLOCK` | `1` | Wave 7B mlock/prefetch of the 20.8 GB Qwen4 PLE n-gram span (`0` disables) |
| `Q4_EXL3_XHOST_FP16` | `1` | Wave 7B FP16 PCIe `x_host` transfers for EXL3 cold prefill (`0` restores FP32) |
| `Q4_EXL3_PARTIAL_FP16` | `1` | Wave 7B FP16 cold partial outputs for EXL3 prefill (`0` restores FP32) |
| `Q4_EXL3_PARTIAL_FP16_DECODE` | auto | EXL3 decode FP16 partials: default on for P ≥ 8192, off below; force with `0`/`1` |
| `M5_SESSION_SLOTS` | `8` | Mistral 5 host session-snapshot ring slots |
| `M5_SESSION_MAX_GB` | `10` | Mistral 5 host session-snapshot ring budget |
| `M5_PROMPT_END_SLOTS` | `8` | Mistral 5 prompt-end anchor slots |
| `M5_MTP_SUFFIX` | `6` | Mistral 5 suffix proposal cap (`0` disables) |
| `M5_HOST_POOL` | `0` | Mistral 5 persistent CPU worker pool (server default 0) |
| `M5_TWO_STREAM` | `1` | Mistral 5 two-stream host/GPU overlap |
| `M5_HOST_SPIN_US` | `0` | Host worker spin before sleep (`0` = default) |
| `M5_HOST_PIN` | `1` | Pin Mistral 5 host workers |
| `OMP_NUM_THREADS` | `8` | Launcher default for host OpenMP/AVX-512 workers |
| `M5_NO_MODULE_WARMUP` | unset | Skip the startup module warmup when set |
| `M5_KV_MODE` | `k8v4rot` | Launcher-only KV mode override (`fp32\|fp16\|k8v4rot`) |

## Feature behavior

### Chat, streaming and reasoning

- `POST /v1/chat/completions` supports non-streaming JSON and SSE streaming
  (`"stream": true`), `stream_options.include_usage`, tools, `reasoning_content`
  deltas/message field, and `stop` strings.
- Qwen4 is a thinking model: `reasoning_effort` is `off|low|high|xhigh`.
- Mistral 5 accepts `reasoning_effort` `low|high|max` (aliases:
  `reasoningEffort`, `reasoning`, `chat_template_kwargs.reasoning_effort`).
- Sampling: `temperature`, `top_p`, `top_k`, `presence_penalty`,
  `frequency_penalty`, `repetition_penalty`, `seed`, `stop`, `max_tokens`,
  `max_completion_tokens`. Qwen4 defaults are `temperature=0.6, top_p=0.95,
  top_k=20`; Mistral 5 defaults are greedy (`temperature=0.0, top_p=1.0,
  top_k=0`). `"temperature": 0` forces exact greedy decoding.
- Speculative decoding (Qwen4 DFlash2/MTP, Mistral 5 MTP-3 + suffix) uses exact
  stochastic rejection sampling, so sampled outputs remain lossless relative to
  non-speculative decoding.

### Tool calling

- **Qwen4:** renders Qwen4's XML tool format, parses `<tool_call>` blocks into
  OpenAI `tool_calls`, returns `finish_reason: "tool_calls"`. Strict validation
  with automatic retries/fallback; malformed tool-call markup is rejected and
  retried instead of leaking into visible content. `tool_choice` supports
  `auto`, `none`, `required`, and a specific function.
- **Mistral 5:** renders the tool template and parses `[TOOL_CALLS]` blocks.
  Recoverable JSON quirks are repaired before validation; unknown tool names or
  unrecoverable markup fall back to readable visible content (`finish_reason:
  "stop"`) instead of a blank HTTP 200. `tool_choice` supports `auto`, `none`,
  `required`. `response_format: {"type":"json_schema", ...}` is rendered into
  the chat template.

### Vision (all four checkpoints)

Send `image_url` content parts with a data URI, local path, `file://` URI, or
raw base64. Remote `http(s)` image URLs are rejected — inline a data URI
instead.

| Checkpoint | Vision weights |
|---|---|
| Qwen4 Q3_K | BF16 `mmproj-Qwen4-35B-A3B-BF16.gguf` (auto-discovered beside the model or via `--mmproj`) |
| Qwen4 EXL3 | Native 6-bit `model.visual.*` loaded from the EXL3 directory |
| Mistral 5 IQ3_S | Pixtral `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (or BF16) via `--mmproj` |
| Mistral 5 IQ3_XXS | Same shared Pixtral mmproj via `--mmproj` |

Shared behavior:

- Vision weights are loaded lazily on the first image request; temporary CUDA
  working memory is released after encoding (no permanent VRAM leak).
- A bounded RAM-only content-hash vision embedding cache (16 entries / 256 MiB)
  reuses encoded images across requests (`vision_cache` in `/stats`,
  `vision_cache_hit` in `timings`).
- Mistral 5 without `--mmproj` starts text-only; image requests return HTTP 400
  with error type `unsupported_content`.

### Prefix anchors and session snapshots

**Qwen4** caches up to `--prefix-anchors` GDN/PLE state checkpoints at
positions every `--anchor-stride` tokens (default 2,048). On a repeated
request with a shared prefix, the longest matching anchor is restored and only
the suffix is prefilled:

- Host-memory only (~63 MiB per anchor; 0 VRAM).
- Restores are exact: warm/prefix-restored greedy completions are bit-identical
  to a cold prefill (regression gate).
- **Multimodal requests participate in the same anchor machinery as text-only
  requests** (preparation runs before anchor lookup/restore/capture).
- Set `--prefix-anchors 0` to disable.

**Mistral 5** combines multi-slot prompt-end anchors, periodic anchors (default
`--anchor-stride 1024`) and a bounded host session-snapshot ring (default
`M5_SESSION_SLOTS=8`, `M5_SESSION_MAX_GB=10`) with exact-prefix fingerprint
validation, fair FIFO admission and client-disconnect cancellation. Multimodal
prompts use content-hash synthetic image span ids so different images never
collide in the prefix cache; a new image appended after a cached prefix
restores the prefix and prefills only the suffix.

### Cancellation

Stop strings, max-token limits, and client disconnects terminate generation
cleanly. Client disconnects are detected while queued and during prefill /
decode; partial results are not published as reusable anchors. Mistral 5
reports `finish_reason: "cancelled"` for a cancelled turn; Qwen4 records
`status: "cancelled"` in `/stats`.

## Health, telemetry and metrics

- `GET /health` — readiness (Qwen4 returns model/capacity/queue fields;
  Mistral 5 returns `{"status":"ok","model":"nemochonk"}`).
- `GET /v1/models` — OpenAI model list (Mistral 5 requires the Bearer key when
  `--api-key` is set).
- `GET /stats` and `GET /v1/stats` — full telemetry JSON for both engines
  (`engine: "qwen4"` / `engine: "m5"`), powering the dashboard.
- `GET /metrics` — Prometheus text exposition (Qwen4 only).

See [API.md](API.md) for the full `/stats` schema and every endpoint.

## Terminal Cockpit Dashboard v2 (Pomelo)

Both launchers auto-attach the **Pomelo** dashboard `tools/citrus_monitor.py`
on interactive TTYs after `/health` returns 200. Keys: `1–5` views (Overview,
Engine, Requests, Hardware, Logs), `Space` freeze/resume, `r` refresh, **`q`
detach** (server keeps running). On non-TTY shells the dashboard is skipped
automatically. Disable auto-attach with `--no-dashboard` or
`CITRUS_NO_DASHBOARD=1`.

![CitrusMaxima Pomelo Terminal Cockpit Dashboard v2 — Overview view](assets/dashboard_v2_overview.png)

```bash
python3 tools/citrus_monitor.py --port 8088
python3 tools/citrus_monitor.py --port 8080 --log logs/m5_server.log
python3 tools/citrus_monitor.py --host <server-lan-ip> --port 8088
```

Full dashboard options are in [SETUP.md](SETUP.md#4-terminal-cockpit-dashboard-v2-pomelo).

## Notes and limits

- Concurrency is single-sequence oriented by default; queue/admission stats
  are exposed in `/health` and `/stats` (`queue.max_queue: 1`).
- The vision cache is RAM-only and not persisted across restarts.
- Default bind is loopback `127.0.0.1`. Qwen4 has no built-in authentication;
  Mistral 5 supports optional Bearer authentication (`M5_API_KEY`/`--api-key`).
  Non-loopback M5 binds are refused by the launcher unless a key is set.
- `temperature: 0` plus `reasoning_effort: "off"` (Qwen4) or `low` (Mistral 5)
  is recommended for deterministic regression comparisons.
- For high-throughput automation, pre-warm the model with a short request so
  CUDA graphs, the vision module (if used), and prefix anchors are initialized
  before timing.
- Mistral 5 session snapshots live in host RAM; 128 GB RAM is recommended for
  200K context multi-session use.
- `configs/expert_freq_balanced.bin` is a calibrated placement asset; treat it
  as read-only.
- Reference benchmark/quality numbers for the final locked defaults are in
  [BENCHMARKS.md](BENCHMARKS.md) and [QUALITY.md](QUALITY.md).
