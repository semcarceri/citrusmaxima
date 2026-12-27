# OpenAI-Compatible Server

`citrus_server` exposes a dependency-free HTTP server with an OpenAI-compatible API, streaming, tool calling, reasoning output, multimodal input, prefix caching, and Prometheus metrics.

## Starting the server

The launcher supports `q3k` (default) and `exl3`:

```bash
./scripts/start_citrus_server.sh q3k
# or
./scripts/start_citrus_server.sh exl3
```

Default endpoints:

- Listen: `0.0.0.0:8088`
- Health: `GET http://127.0.0.1:8088/health`
- Models: `GET http://127.0.0.1:8088/v1/models`
- Chat: `POST http://127.0.0.1:8088/v1/chat/completions`
- Completions: `POST http://127.0.0.1:8088/v1/completions`

Served model ids:

- Q3_K: `qwen4-35b-a3b`
- EXL3: `qwen4-35b-a3b-exl3`

### Launcher environment variables

`scripts/start_citrus_server.sh` uses these paths (all overridable):

| Variable | Default |
|---|---|
| `CITRUS_ROOT` | repository root |
| `CITRUS_BIN` | `$CITRUS_ROOT/build/citrus_server` |
| `CITRUS_HOST` / `CITRUS_PORT` | `0.0.0.0` / `8088` |
| `CITRUS_LOG_DIR` | `$CITRUS_ROOT/logs` |
| `CITRUS_Q3K_MODEL` | `$CITRUS_ROOT/models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf` |
| `CITRUS_Q3K_MMPROJ` | `$CITRUS_ROOT/models/gsq-rco-q3-k/mmproj-Qwen4-35B-A3B-BF16.gguf` |
| `CITRUS_EXL3_MODEL` | `$CITRUS_ROOT/models/qwen4-exl3-4.17bpw` |
| `CITRUS_TOKENIZER` | `$CITRUS_ROOT/bench/tiktoken.model` |
| `CITRUS_EXPERT_PROFILE` | `$CITRUS_ROOT/configs/expert_freq_balanced.bin` |
| `CITRUS_DFLASH2_DIR` | `$CITRUS_ROOT/models/dflash2` |

The launcher stops any previous CitrusMaxima server listening on the selected port, starts the new instance in the background, writes `citrus_server_live.pid`, and waits for `/health` to return 200. The log is written to `$CITRUS_LOG_DIR/citrus_server_live.log`.

## Common server flags

```text
--model <dir|gguf>          model directory or GGUF main shard
--tokenizer <path>          tiktoken.model, tokenizer.json, or model directory
--served-model-name <id>    model id returned by /v1/models
--host <addr> --port <n>    listen address and port
--drafter none|dflash2|dflash2+suffix|mtp
--dflash2-dir <dir>         DFlash2 drafter directory
--mmproj <path>             vision projector for GGUF models
--max-seq-len <n>           context capacity (default 8192; 131072 for EXL3; 262144 for Q3_K)
--hybrid-mode int8|direct
--kv-mode k6v4rot|int8|q4rot|k8v4rot|...
--expert-profile <path>     calibrated expert placement profile
--chunk N                   prefill chunk size (default 1024; recommended 2048)
--cuda-graph                capture CUDA graphs for decode/verify
--dynamic-hot 0|1           dynamic hot-expert promotion (0 for static/reproducible)
--prefix-anchors N          number of host prefix anchors (default 4; 0 disables)
--anchor-stride N           anchor spacing in tokens (default 2048)
--default-max-tokens N      default max_tokens when omitted (default 512)
--default-temperature F     default temperature (default 0.6; 0 = greedy)
--default-top-p F           default top_p (default 0.95)
--default-top-k N           default top_k (default 20)
--default-presence-penalty F / --default-frequency-penalty F / --default-repetition-penalty F
--reasoning-effort off|low|high|xhigh   default reasoning effort (default high)
--stats-poll-ms N           GPU/system telemetry poll interval (default 500)
--no-system-stats           disable nvidia-smi and /proc polling
```

Elastic KV is enabled by default (`Q4_ELASTIC_KV=1`); set `Q4_ELASTIC_KV=0` only for debugging.

## Chat completions

### Basic request

```bash
curl http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [
      {"role": "system", "content": "You are a concise assistant."},
      {"role": "user", "content": "Explain CUDA graphs in two sentences."}
    ],
    "max_tokens": 128,
    "reasoning_effort": "off",
    "temperature": 0
  }'
```

### Reasoning

Qwen4 is a thinking model. The server supports:

- `reasoning_effort`: `"off"`, `"low"`, `"high"`, `"xhigh"` (default: server `--reasoning-effort`, normally `high`).
- Reasoning output is returned in `reasoning_content` deltas (streaming) or `message.reasoning_content` (non-streaming).
- For deterministic tasks without reasoning overhead, use `"reasoning_effort": "off"`.

### Sampling

- `temperature`, `top_p`, `top_k`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop`, `max_tokens`, `max_completion_tokens`.
- Defaults: `temperature=0.6`, `top_p=0.95`, `top_k=20`, penalties neutral (Qwen4 thinking-mode defaults).
- `"temperature": 0` forces exact greedy decoding.
- Speculative decoding uses exact stochastic rejection sampling, so sampled outputs remain lossless relative to non-speculative decoding.

### Streaming

Set `"stream": true` to receive Server-Sent Events (`text/event-stream`) with `choices[0].delta` chunks for content, reasoning content and tool-call deltas. Add `"stream_options": {"include_usage": true}` to receive a final usage chunk. The stream terminates with `data: [DONE]`.

### Tool calling

Pass OpenAI-style `tools` and `tool_choice`. The server renders Qwen4's XML tool format, parses `<tool_call>` blocks into OpenAI `tool_calls`, and returns them with `finish_reason: "tool_calls"`. Strict validation with automatic retries/fallback is built in; malformed tool-call markup is rejected and retried instead of leaking into visible content.

Example:

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{"role": "user", "content": "List /tmp using the shell tool."}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "shell",
      "description": "Run a shell command",
      "parameters": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"]
      }
    }
  }],
  "tool_choice": "auto",
  "max_tokens": 256,
  "reasoning_effort": "off"
}
```

### Multimodal (vision)

Send `image_url` content parts with a data URI, local path, `file://` URI, or raw base64. Remote `http(s)` image URLs are rejected — inline a data URI instead.

```json
{
  "model": "qwen4-35b-a3b",
  "messages": [{
    "role": "user",
    "content": [
      {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}},
      {"type": "text", "text": "What numbers are in the red, green and blue boxes?"}
    ]
  }],
  "max_tokens": 64,
  "reasoning_effort": "off"
}
```

- GGUF models load the `mmproj` GGUF (auto-detected beside the model or via `--mmproj`).
- EXL3 models load `model.visual.*` natively from the model directory.
- Vision weights are loaded lazily on the first image request and use zero permanent VRAM; temporary working memory is released after encoding. High-resolution images use vision-yield/restore on tight-VRAM EXL3.

## Completions

`POST /v1/completions` accepts a raw prompt string or token-id array (Qwen4 chat template is not applied). It supports the same sampling fields, `stream`, `stop`, and usage reporting.

## Prefix state anchors

The server caches up to `--prefix-anchors` GDN/PLE state checkpoints at positions every `--anchor-stride` tokens (default 2,048). On a repeated request with a shared prefix, the longest matching anchor is restored and only the suffix is prefilled:

- Host-memory only (~63 MiB per anchor; 0 VRAM)
- Measured warm TTFT improvement up to **53.8×** on repeated 16K-token prefixes with bit-identical completions
- Anchor capture is automatic for text requests; multimodal requests bypass anchors for safety

Set `--prefix-anchors 0` to disable.

## Health, stats and metrics

- `GET /health` — `{"status":"ok","ok":true,"ready":true,"model":"...","max_seq_len":...,"waiting":0,"running":0,"max_queue":...}`
- `GET /v1/models` — OpenAI model list
- `GET /stats` and `GET /v1/stats` — JSON with model/GPU/system telemetry, live prefill/decode tok/s, speculative acceptance, prefix cache stats, KV usage, hot-expert counts, queue and last-request info
- `GET /metrics` — Prometheus text exposition of counters/gauges

## Notes and limits

- Concurrency is single-sequence oriented by default; queue/admission stats are exposed in `/health` and `/stats`.
- Stop strings, max-token limits and client disconnects terminate generation cleanly.
- `temperature: 0` plus `reasoning_effort: "off"` is recommended for deterministic regression comparisons.
- For high-throughput automation, pre-warm the model with a short request so CUDA graphs, vision module (if used), and prefix anchors are initialized before timing.
