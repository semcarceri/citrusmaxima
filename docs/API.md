# HTTP API Reference

CitrusMaxima ships two dependency-free OpenAI-compatible HTTP servers:

| | Qwen4 server | Mistral 5 Nano server |
|---|---|---|
| Binary | `build/citrus_server` | `build/citrus_m5_server` |
| Launcher | `scripts/start_citrus_server.sh [q3k\|exl3]` | `scripts/start_m5_server.sh` |
| Default endpoint | `http://127.0.0.1:8088` | `http://127.0.0.1:8080` |
| Served model id(s) | `qwen4-35b-a3b` (Q3_K, 262,144 ctx), `qwen4-35b-a3b-exl3` (EXL3, 131,072 ctx) | `nemochonk` (IQ3_S / IQ3_XXS, 204,800 ctx) |
| Default KV mode | `k6v4rot` | `k8v4rot` |
| Default bind / auth | `127.0.0.1`, no built-in auth | `127.0.0.1`, optional Bearer `M5_API_KEY` (required for non-loopback) |
| `/stats` `engine` value | `"qwen4"` | `"m5"` |

Both servers implement the same OpenAI-compatible surface for chat,
completions, streaming, tool calling, reasoning output, vision input and
telemetry. The final locked v1.0 defaults are wired by the launchers in
[SERVER.md](SERVER.md); the surface has no Anthropic `/v1/messages` endpoint.

---

## 1. Endpoints

| Method | Path | Qwen4 | Mistral 5 | Notes |
|---|---|---|---|---|
| `GET` | `/health` | yes | yes | Readiness + model info |
| `GET` | `/v1/models` | yes | yes | OpenAI model list |
| `POST` | `/v1/chat/completions` | yes | yes | JSON or SSE streaming |
| `POST` | `/v1/completions` | yes | yes | Raw prompt / token ids |
| `GET` | `/stats`, `/v1/stats` | yes | yes | Telemetry JSON (dashboard source) |
| `GET` | `/metrics` | yes | no (404) | Prometheus text (Qwen4 only) |
| `OPTIONS` | any path | yes | yes | CORS preflight (`204 No Content`, no auth required) |

### Authentication & network exposure

- **Default bind is loopback `127.0.0.1`** for both servers.
- **Qwen4** has no built-in authentication. `--host 0.0.0.0` exposes an
  unauthenticated OpenAI-compatible endpoint — only use it on a trusted
  network (or put an authenticating reverse proxy in front).
- **Mistral 5** supports optional Bearer authentication:
  - `--api-key <key>` (launcher: `M5_API_KEY=<key>`, passed as `--api-key`).
  - When set, `/v1/*` requests must send `Authorization: Bearer <key>`;
    missing/invalid keys return `401` with `{"error":{"message":"invalid api key","type":"authentication_error"}}`.
  - `/health` and `/stats` (and `/v1/stats`) remain unauthenticated so local
    monitoring can poll them.
  - The launcher refuses a non-loopback `--host` unless `M5_API_KEY` is set.
    Starting `citrus_m5_server` directly on a non-loopback address without
    `--api-key` prints a warning.
- LAN example (Mistral 5): `M5_API_KEY=<secret> ./scripts/start_m5_server.sh --host 0.0.0.0`
  then clients send `Authorization: Bearer <secret>`.

### CORS

Both servers natively support browser cross-origin requests and preflight:

- Every HTTP response (JSON, SSE streams, errors) includes:
  - `Access-Control-Allow-Origin: *`
  - `Access-Control-Allow-Methods: GET, POST, OPTIONS`
  - `Access-Control-Allow-Headers: Authorization, Content-Type`
  - `Access-Control-Max-Age: 86400`
- `OPTIONS <any path>` returns `204 No Content` with those headers and is
  handled before API-key authentication and route checks, so browser preflight
  succeeds even when `M5_API_KEY` is enabled.
- For LAN or internet exposure still front the server with an authenticating
  TLS reverse proxy / gateway; the wildcard CORS policy does not authenticate
  clients, and `M5_API_KEY` remains required for non-loopback binds.

- Vision `image_url` accepts **server-side local paths**. Do not expose local
  path inputs to untrusted clients; prefer base64 data URIs for remote use.

---

## 2. `GET /health`

### Qwen4 (`citrus_server`)

```json
{
  "status": "ok",
  "ok": true,
  "ready": true,
  "model": "qwen4-35b-a3b",
  "display_model": "Qwen4-35B-A3B",
  "max_seq_len": 262144,
  "waiting": 0,
  "running": 0,
  "max_queue": 1
}
```

`status` is `"ok"` when ready, `"loading"` otherwise (`ok`/`ready` booleans;
an `error` string may be included while not ready). Always HTTP 200.
`max_seq_len` reports the configured capacity (`262144` for Q3_K, `131072` for EXL3).

### Mistral 5 (`citrus_m5_server`)

```json
{ "status": "ok", "model": "nemochonk" }
```

---

## 3. `GET /v1/models`

OpenAI list format. Both return `object: "list"` and a single model entry with
`owned_by: "citrusmaxima"`.

- Qwen4 entry: `id` (`qwen4-35b-a3b` or `qwen4-35b-a3b-exl3`), `object`,
  `created`, `owned_by`, `max_model_len`.
- Mistral 5 entry: `id` (`nemochonk`), `object`, `created`, `owned_by`,
  `context_length`, `max_model_len` (both equal `--max-ctx`, default 204800).

On Mistral 5 this endpoint requires the Bearer key when `--api-key` is set.

---

## 4. `POST /v1/chat/completions`

OpenAI Chat Completions-compatible. Streaming use
`text/event-stream` SSE; non-streaming returns `application/json`.

### Request fields

| Field | Type | Notes |
|---|---|---|
| `model` | string | Optional; defaults to the served model id. Echoed in the response. |
| `messages` | array | Required, non-empty. Roles: `system` (`developer` is mapped to `system`), `user`, `assistant`, `tool`. `content` is a string or an array of content parts (`text`, `image_url`, `image`). Assistant messages may include `reasoning_content` and `tool_calls`; tool messages use `tool_call_id`. |
| `tools` | array | OpenAI function tools (`{"type":"function","function":{...}}`). |
| `tool_choice` | string/object | `"auto"`, `"none"`, `"required"`, or `{"type":"function","function":{"name":"..."}}` (Qwen4); Mistral 5 supports `auto`, `none`, `required` (other string/object values behave like `auto`). |
| `reasoning_effort` | string | Qwen4: `off\|low\|high\|xhigh` (default from server `--reasoning-effort`, default `high`). Mistral 5: `low\|high\|max` (default `high`; other values are HTTP 400). Mistral 5 also accepts `reasoningEffort`, `reasoning` (string or `{effort}`), and `chat_template_kwargs.reasoning_effort`. |
| `temperature` | number | Qwen4 default `0.6`; Mistral 5 default `0.0` (greedy). `0` forces exact greedy decoding on both. |
| `top_p` | number | Qwen4 default `0.95`; Mistral 5 default `1.0`. |
| `top_k` | integer | Qwen4 default `20` (`0` disables); Mistral 5 default `0` (disabled). |
| `presence_penalty` | number | Default `0.0`. |
| `frequency_penalty` | number | Default `0.0`. |
| `repetition_penalty` | number | Default `1.0`. |
| `seed` | integer | Fixed seed for reproducible sampling (`<0` / omitted: clock + counter). |
| `stop` | string/array | Stop string or list of stop strings; stopped streams finish with `"stop"`. |
| `max_tokens` | integer | Qwen4 default `512` (must be `>= 1`, capped to fit context). Mistral 5 binary default `8192`; the launcher passes `16384` (`M5_DEFAULT_MAX_TOKENS`). |
| `max_completion_tokens` | integer | Takes precedence over `max_tokens` when present. |
| `stream` | boolean | `true` → SSE stream. |
| `stream_options` | object | `{"include_usage": true}`. Qwen4 emits the final streaming usage chunk only when `stream_options.include_usage` is `true` (default `false`); clients that account token usage from streams must send it. Mistral 5 always emits a final usage chunk. |
| `response_format` | object | Mistral 5 only: `{"type":"json_schema","json_schema":{"schema":{...}}}` (or the schema directly) is rendered into the chat template. Qwen4 currently ignores this field (structured output is not enforced; prose may be returned). |
| `parallel_tool_calls` | boolean | Accepted but ignored by both servers; tool-call output follows the model's own formatting rather than forcing parallel calls. |

Defaults can be changed at server start with `--default-temperature`,
`--default-top-p`, `--default-top-k`, `--default-max-tokens`,
`--default-*-penalty`, and `--reasoning-effort` (Qwen4; see
[SERVER.md](SERVER.md)).

### Reasoning output

Both servers return model reasoning separately from visible content:

- Non-streaming: `choices[0].message.reasoning_content` (omitted/empty when
  no reasoning).
- Streaming: `choices[0].delta.reasoning_content` deltas before/alongside
  `delta.content`.
- `usage.completion_tokens_details.reasoning_tokens` reports the reasoning
  token count.

### Tool calling

- **Qwen4:** renders Qwen4's XML tool format, parses tool calls into OpenAI
  `tool_calls`, and returns `finish_reason: "tool_calls"`. Strict validation
  with retries/fallback is built in; malformed tool markup is rejected instead
  of leaking into visible content. Request-side tool call history is reordered
  to match `tool_call_id` where possible.
- **Mistral 5:** renders the Mistral tool template, parses `[TOOL_CALLS]`
  blocks into OpenAI `tool_calls`, and returns `finish_reason: "tool_calls"`.
  Minor recoverable JSON quirks in tool arguments (trailing commas,
  single-quoted strings, unquoted keys, redundant braces, trailing text) are
  repaired before validation. Unknown tool names or unrecoverable markup never
  yield an empty HTTP 200: the server falls back to readable content with
  `finish_reason: "stop"`. `tool_choice: "required"` with no valid tool call
  returns an error.
- **Both servers:** `parallel_tool_calls` is accepted but ignored; there is no
  forced parallel-call mode.

### Vision input

A message `content` array may contain image parts:

```json
{
  "type": "image_url",
  "image_url": { "url": "data:image/png;base64,..." }
}
```

Accepted image references (`image_url` or `image` parts):

- `data:image/...;base64,...` data URIs (must be base64-encoded),
- a server-side local file path,
- `file://` URI,
- raw base64 payload.

Remote `http://` / `https://` image URLs are rejected with HTTP 400.

Model requirements:

- Qwen4 Q3_K: BF16 `mmproj-*.gguf` (auto-detected beside the model or passed
  with `--mmproj`). Without it, image requests fail.
- Qwen4 EXL3: native `model.visual.*` weights loaded from the EXL3 directory.
- Mistral 5: Pixtral `--mmproj` Q8_0 (preferred) or BF16 mmproj. Without it,
  image requests return HTTP 400 with error type `unsupported_content`.

Behavior shared by both engines:

- Vision weights are loaded lazily; temporary CUDA working memory is released
  after encoding (no permanent VRAM growth).
- A bounded RAM-only content-hash vision embedding cache (16 entries / 256 MiB)
  reuses encoded images across requests; identical image bytes hit the cache.
- Multimodal requests participate in prefix anchors/snapshots: Qwen4 uses the
  same anchor machinery as text; Mistral 5 replaces image spans with
  content-hash synthetic token ids so different images never collide.

### Non-streaming response

```json
{
  "id": "chatcmpl-...",
  "object": "chat.completion",
  "created": 1767225600,
  "model": "qwen4-35b-a3b",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Hello!",
      "reasoning_content": ""
    },
    "finish_reason": "stop",
    "logprobs": null
  }],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 5,
    "total_tokens": 17,
    "prompt_tokens_details": { "cached_tokens": 0 },
    "completion_tokens_details": { "reasoning_tokens": 0 }
  },
  "timings": { "...": "engine-specific, see below" }
}
```

When `tool_calls` are present, `message.tool_calls` is an array of
`{"id", "type": "function", "function": {"name", "arguments"}}` and
`message.content` may be `null` (Mistral 5) or a string (Qwen4).

`finish_reason` values: `stop`, `length`, `tool_calls`, and `cancelled`
(Mistral 5 on client disconnect; Qwen4 records `status: "cancelled"` in
`/stats` while the wire `finish_reason` reflects the stop/length state).

### Streaming (SSE)

With `"stream": true` the server returns `text/event-stream`:

```text
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":...,"model":"...","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"..."},"finish_reason":null}]}

data: {"id":"...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}]}

data: {"id":"...","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"timings":{...}}

data: {"id":"...","object":"chat.completion.chunk","choices":[],"usage":{...},"timings":{...}}

data: [DONE]
```

- Tool-call deltas use `delta.tool_calls` entries with `index`, `id`,
  `type: "function"`, and `function.name` / `function.arguments`.
- The final choice chunk carries `finish_reason` and `timings`.
- A usage chunk with empty `choices` follows: **Qwen4 emits it only when the
  request includes `stream_options: {"include_usage": true}`** (default is
  `false`; add it if you need streaming usage accounting); **Mistral 5 always
  emits it**.
- The stream ends with `data: [DONE]`.
- On a generation error after the stream started, an SSE `data: {...error...}`
  event is sent followed by `data: [DONE]`.

### Client-disconnect cancellation

Both servers poll the client socket during queued wait, prefill and decode. If
the client disconnects, generation stops promptly and the partial result is
not published as a reusable prefix anchor (Mistral 5 explicitly discards
cancelled partial caches and reports `finish_reason: "cancelled"`; Qwen4
records `status: "cancelled"`). `counters.cancelled_total` is incremented in
`/stats`.

### `timings` object

**Qwen4 (`citrus_server`):**

| Field | Meaning |
|---|---|
| `prompt_n`, `prompt_ms`, `prompt_per_second` | Prompt tokens, prefill time, prefill tok/s |
| `predicted_n`, `predicted_ms`, `predicted_per_second` | Generated tokens, decode time, decode tok/s |
| `ttft_ms` | Wall-clock time to first token (includes vision encode/queue) |
| `spec_active`, `spec_accept_rate` | Speculative decoding active flags/rates |
| `prefix_hit`, `prefix_hit_tokens`, `cache_n` | Prefix anchor hit and reused tokens |
| `vision_ms`, `vision_cache_hit`, `vision_tokens` | Vision encode time/cache/expanded tokens |

**Mistral 5 (`citrus_m5_server`):**

| Field | Meaning |
|---|---|
| `prompt_tokens`, `cached_tokens`, `suffix_tokens`, `prompt_n` | Prompt accounting (cached prefix vs freshly prefilled suffix) |
| `prompt_ms`, `prefill_tok_s`, `prompt_per_second` | Prefill time + **actual suffix** prefill tok/s |
| `effective_prefill_tok_s` | Full prompt tokens / prefill time (what the user "sees" as effective prompt throughput) |
| `predicted_n`, `predicted_ms`, `decode_tps`, `predicted_per_second` | Generated tokens, decode time, decode tok/s |
| `wall_tps`, `total_ms`, `ttft_ms`, `queue_ms` | Wall-clock throughput, total, TTFT (incl. vision/queue), admission queue wait |
| `prefix_hit`, `prefill_mode` | Prefix restore mode (e.g. `module_cold`, `prefix_exact`, `prefix_gpu_suffix`, `module_suffix_swap`, `gpu_batch_cold`, `gpu_batch_warm`) |
| `spec_active`, `spec_rounds`, `spec_forwards`, `spec_plain_fallbacks`, `spec_drafts`, `spec_accepted`, `spec_accept_rate` | MTP speculative decoding counters |
| `suffix_drafts`, `suffix_accepted`, `suffix_accept_rate`, `suffix_proposals`, `suffix_rounds`, `suffix_ext_tokens` | N-gram/suffix drafter counters |
| `engine_init_ms`, `cache_prep_ms`, `state_copy_ms`, `decode_anchor_copy_ms`, `promote_ms`, `promote_swaps`, `observe_ms`, `prefill_compute_ms` | Internal phase timings |
| `domain`, `domain_cos`, `hot_slots`, `tail_tokens` | Hot-expert domain classification |
| `draft_ms`, `verify_ms`, `plain_ms` | Speculative decode phase times |
| `images`, `image_rows`, `image_tokens`, `vision_decode_ms`, `vision_encode_ms`, `vision_preprocess_ms`, `vision_cuda_ms`, `vision_total_ms`, `vision_peak_mib`, `vision_vram_delta_bytes`, `vision_cache_hits`, `vision_cache_misses`, `vision_cache_hit` | Present when the request included images |

---

## 5. `POST /v1/completions`

Raw (non-chat) completion endpoint; the chat template is **not** applied.

- `prompt`: string, a token-id array, or a single-element string array
  (Qwen4); Mistral 5 accepts a string or token-id array (also a first-string
  array).
- Supports the same sampling parameters, `stop`, `max_tokens`,
  `stream`, and `stop` handling as chat.
- Non-streaming response: `object: "text_completion"` with
  `choices[0].text`, `finish_reason`, `usage`, and `timings`.
- Streaming: `text_completion` chunks with incrementing `choices[0].text`.
  Qwen4 terminates with a final chunk + optional usage chunk + `[DONE]`
  (respecting `stream_options.include_usage`); Mistral 5 sends delta chunks
  and a final chunk with `finish_reason` + `[DONE]`.
- Mistral 5 string prompts are tokenized without parsing image-control special
  tokens (literal `[IMG]` stays text).

---

## 6. `GET /stats` and `GET /v1/stats`

Both servers expose a rich JSON telemetry document (identical route, aliases
`/stats` and `/v1/stats`) that powers `tools/citrus_monitor.py` and the
Terminal Cockpit Dashboard v2. The top-level discriminator is
`engine: "qwen4"` or `engine: "m5"`.

### Top-level fields (common)

| Field | Description |
|---|---|
| `object` | `"citrusmaxima.stats"` |
| `status` | `"ok"` |
| `engine` | `"qwen4"` or `"m5"` |
| `model` | Display model name (`"Qwen4-35B-A3B"` / `"NemoChonk-95B-A7B"`) |
| `served_model` | Served model id (`qwen4-35b-a3b`, `qwen4-35b-a3b-exl3`, `nemochonk`) |
| `model_dir` / `model_path` | Loaded model path (`model_dir` Qwen4; `model_path` Mistral 5) |
| `uptime_s`, `uptime_seconds` | Server uptime |
| `state` | `"idle"`, `"prefilling"` or `"decoding"` |
| `live_gen_tokens`, `live_prompt_tokens` | Current/last request token counters |

### `gpu`

`name`, `vram_used_bytes`, `vram_total_bytes`, `util_pct`, `temp_c`,
`power_w`, `power_limit_w`, `pcie_gen`, `pcie_width`. (Qwen4 omits telemetry
fields that are unavailable, e.g. when `--no-system-stats` is set or
`nvidia-smi` is missing.)

### `system`

`cpu_pct`, `cpu_name`, `cpu_cores`, `cpu_threads`, `ram_used_bytes`,
`ram_total_bytes`, `disk_read_mb_s`, `disk_write_mb_s`.

### `live`

`prefill_tok_s`, `effective_prefill_tok_s`, `decode_tok_s`,
`spec_accept_rate`, `prefix_hit_pct`, `tps_history` (bounded decode tok/s
history, up to 32 samples).

### `kv`

`used_tokens`, `max_tokens` (context capacity).

### `experts`

`hot`, `total`, `hit_rate`, `cache_bytes` (Qwen4 reports `hot`/`total` per
layer; Mistral 5 reports current hot-slot counts/hit rate/cache bytes).

### `prefix_cache`

`anchors_used`, `anchors_max`, `prompt_ends_used`, `prompt_ends_max`,
`snapshots_used`, `snapshots_max`, `snapshot_bytes`, `hits`, `misses`,
`saved_prefill_tokens`. Qwen4 also reports `restores` and `restore_failures`.

### `vision_cache`

`hits`, `misses`, `evictions`, `entries`, `bytes`, `max_entries` (16),
`max_bytes` (256 MiB). RAM-only, per-process.

### `queue`

`running`, `waiting`, `max_queue` (1), `depth`.

### `drafter`

`label` — e.g. `"Tree-DFlash2 + suffix"`, `"Native Qwen4 MTP"`, `"none"` for
Qwen4; `"MTP-3 + suffix"` or `"none"` for Mistral 5.

### `recent_requests`

Ring of up to 8 completed requests (newest last):
`time` (ISO-8601 UTC), `status` (`ok` / `cancelled` / error), `prompt`,
`cached`, `output`, `decode_tps`, `ttft_s`, `duration_s`, `domain`,
`domain_id`, `hit_rate`, `promote_swaps`.

### `last_request`

Populated after the first request: `id`, `status`, `finish_reason`,
`prompt_tokens`, `generated_tokens`, `reasoning_tokens`, `cached_tokens`,
`prefill_s`, `prefill_tok_s`, `effective_prefill_tok_s`, `decode_s`,
`decode_tok_s`, `ttft_s`, `duration_s`, `spec_active`, `spec_accept_rate`,
`prefix_hit`, `prefix_hit_tokens`, `vision_ms`, `vision_cache_hit`,
`vision_tokens`. Mistral 5 additionally exposes `prefill_mode`, `queue_s`,
and the hot-expert domain fields (`domain`, `domain_id`, `hit_rate`,
`promote_swaps`).

### `counters`

`committed_decode_tokens`, `computed_prefill_tokens`, `decode_rounds`,
`requests_total`, `cancelled_total`, `errors_total`.

### Mistral 5 legacy/extra blocks

- `requests`: `admitted`, `prefilling`, `running`, `waiting`, `peak_admitted`.
- `tokens`: `committed_decode`, `computed_prefill`.
- `throughput_tokens_per_second`: `decode`, `prefill`, `effective_prefill`.

### Minimal examples

Qwen4:

```json
{
  "object": "citrusmaxima.stats",
  "status": "ok",
  "engine": "qwen4",
  "model": "Qwen4-35B-A3B",
  "served_model": "qwen4-35b-a3b",
  "state": "idle",
  "uptime_s": 42.1,
  "live": { "prefill_tok_s": 0, "decode_tok_s": 0, "spec_accept_rate": 0, "prefix_hit_pct": 0, "tps_history": [] },
  "kv": { "used_tokens": 0, "max_tokens": 262144 },
  "experts": { "hot": 256, "total": 256, "hit_rate": 0, "cache_bytes": 0 },
  "prefix_cache": { "anchors_used": 0, "anchors_max": 8, "hits": 0, "misses": 0, "saved_prefill_tokens": 0 },
  "vision_cache": { "hits": 0, "misses": 0, "entries": 0, "bytes": 0, "max_entries": 16, "max_bytes": 268435456 },
  "queue": { "running": 0, "waiting": 0, "max_queue": 1, "depth": 0 },
  "drafter": { "label": "Tree-DFlash2 + suffix" }
}
```

Mistral 5:

```json
{
  "object": "citrusmaxima.stats",
  "status": "ok",
  "engine": "m5",
  "model": "NemoChonk-95B-A7B",
  "served_model": "nemochonk",
  "state": "idle",
  "uptime_s": 42.1,
  "live": { "prefill_tok_s": 0, "effective_prefill_tok_s": 0, "decode_tok_s": 0, "spec_accept_rate": 0, "prefix_hit_pct": 0, "tps_history": [] },
  "kv": { "used_tokens": 0, "max_tokens": 204800 },
  "prefix_cache": { "anchors_used": 0, "anchors_max": 8, "prompt_ends_used": 0, "prompt_ends_max": 8, "snapshots_used": 0, "snapshots_max": 8, "hits": 0, "misses": 0, "saved_prefill_tokens": 0 },
  "queue": { "running": 0, "waiting": 0, "max_queue": 1, "depth": 0 },
  "drafter": { "label": "MTP-3 + suffix" },
  "throughput_tokens_per_second": { "decode": 0, "prefill": 0, "effective_prefill": 0 }
}
```

### Dashboard telemetry notes

`tools/citrus_monitor.py` (the Pomelo Terminal Cockpit Dashboard v2) derives
the cockpit state from `state`, `live`, `last_request`, `recent_requests`,
`prefix_cache`, `vision_cache`, `queue`, `drafter`, `kv`, `gpu`, `system` and
`experts`. When running on the same host as the server, it enriches missing
fields (CPU cores/threads, disk rates, PCIe link, compute capability) from
`/proc` and `nvidia-smi`. `/stats` is sufficient on its own for remote
monitoring. See [SERVER.md](SERVER.md#terminal-cockpit-dashboard-v2-pomelo)
for dashboard keys and detach/disable behavior.

---

## 7. `GET /metrics` (Qwen4 only)

Prometheus text exposition (`text/plain; version=0.0.4`) derived from
`/stats`:

- `citrusmaxima_decode_tok_s`, `citrusmaxima_prefill_tok_s`,
  `citrusmaxima_spec_accept_rate`, `citrusmaxima_prefix_hit_pct`
- `citrusmaxima_kv_used_tokens`, `citrusmaxima_kv_max_tokens`
- `citrusmaxima_experts_hot`, `citrusmaxima_experts_total`
- `citrusmaxima_prefix_anchors_used`, `citrusmaxima_prefix_anchors_max`
- `citrusmaxima_prefix_cache_hits_total`,
  `citrusmaxima_prefix_cache_misses_total`,
  `citrusmaxima_prefix_cache_restores_total`,
  `citrusmaxima_prefix_cache_restore_failures_total`,
  `citrusmaxima_saved_prefill_tokens_total`
- `citrusmaxima_vision_cache_hits_total`,
  `citrusmaxima_vision_cache_misses_total`,
  `citrusmaxima_vision_cache_entries`, `citrusmaxima_vision_cache_bytes`
- `citrusmaxima_gpu_vram_used_bytes`,
  `citrusmaxima_gpu_vram_total_bytes`, `citrusmaxima_gpu_util_pct`,
  `citrusmaxima_gpu_temp_c`, `citrusmaxima_gpu_power_w`
- `citrusmaxima_cpu_pct`
- `citrusmaxima_requests_total`, `citrusmaxima_request_errors_total`,
  `citrusmaxima_requests_cancelled_total`

Mistral 5 does not serve `/metrics` (use `/stats`).

---

## 8. Error format

Non-streaming errors use OpenAI-style JSON:

```json
{ "error": { "message": "...", "type": "invalid_request_error" } }
```

Common HTTP statuses: `400` (malformed JSON/fields, unsupported content,
context too large, invalid `reasoning_effort`), `401` (Mistral 5 invalid API
key), `404` (unknown path), `405` (wrong method on Qwen4 routes), `500`
(generation failure). Streaming errors are sent as an SSE `data:` event
followed by `data: [DONE]`.
