# HTTP API Reference

CitrusMaxima ships one dependency-free OpenAI-compatible HTTP serving layer (`q4::HttpServer` + `q4::CitrusServer` over `IGenerationBackend` + per-family `ChatDialect`, configured through the typed `RuntimeOptions` registry) exposed by three thin family server binaries. Launch any checkpoint through `build/citrus serve <model>` (optionally with `--host`, `--port`, `--api-key`, `--vram-cap-mib N`, `--vram-budget-mib N`, `--max-seq-len N`, `--image-root`, `--cors-origin`, `--allow-host`, or `-- <extra-family-args>`; see [SERVER.md](SERVER.md)).

| | Qwen4 server | Mistral 5 Nano server | Muse Glimmer 1.5 |
|---|---|---|---|
| Binary | `build/citrus_server` | `build/citrus_m5_server` | `build/citrus_mg_server` |
| Launcher | `scripts/start_citrus_server.sh [q3k\|exl3]` | `scripts/start_m5_server.sh` | `scripts/start_mg_server.sh` |
| Default endpoint | `http://127.0.0.1:8088` | `http://127.0.0.1:8080` | `http://127.0.0.1:8090` |
| Served model id(s) | `qwen4-35b-a3b` (Q3_K, 262,144 ctx), `qwen4-35b-a3b-exl3` (EXL3, 131,072 ctx) | `nemochonk` (IQ3_S / IQ3_XXS, 204,800 ctx) | `muse-glimmer-1.5-30b` (IQ3_XXS, 65,536 default ctx; measured to 256K) |
| Default KV mode | `k6v4rot` | `k8v4rot` | `k8v4rot` |
| Default bind / auth | `127.0.0.1`, optional Bearer `Q4_API_KEY` | `127.0.0.1`, optional Bearer `M5_API_KEY` (required for non-loopback) | `127.0.0.1`, optional Bearer `MG_API_KEY` (required for non-loopback) |
| `/stats` `engine` value | `"qwen4"` | `"m5"` | `"mg"` |

All three servers implement the same OpenAI-compatible surface for chat,
completions, streaming, tool calling, reasoning output, vision input and
telemetry. Muse Glimmer 1.5 vision is **dynamic zero-idle-VRAM** (host-mmap
Q8_0 mmproj, transient workspace freed per image, RAM embedding cache). The
final locked v1.0 defaults are wired by the launchers in [SERVER.md](SERVER.md);
the surface has no Anthropic `/v1/messages` endpoint.

---

## 1. Endpoints

| Method | Path | Qwen4 | Mistral 5 | Muse Glimmer 1.5 | Notes |
|---|---|---|---|---|---|
| `GET` | `/health` | yes | yes | yes | Readiness + model info |
| `GET` | `/v1/models` | yes | yes | yes | OpenAI model list |
| `POST` | `/v1/chat/completions` | yes | yes | yes | JSON or SSE streaming |
| `POST` | `/v1/completions` | yes | yes | yes | Raw prompt / token ids |
| `GET` | `/stats`, `/v1/stats` | yes | yes | yes | Telemetry JSON (dashboard source) |
| `GET` | `/metrics` | yes | yes | yes | Unified Prometheus text exposition (`text/plain; version=0.0.4`; `citrusmaxima_*` metrics) |
| `OPTIONS` | any path | yes | yes | yes | Preflight (`204 No Content`, no auth; CORS headers only when `--cors-origin` is set) |

### Authentication & network exposure

- **Default bind is loopback `127.0.0.1`** for all three servers. Optional
  Bearer authentication is available on all three via `--api-key <key>`; key
  comparison is constant-time and missing/invalid keys return `401` with
  `WWW-Authenticate: Bearer` and
  `{"error":{"message":"invalid api key","type":"authentication_error"}}`.
- **Qwen4 (`citrus_server`):** `--api-key <key>` or `Q4_API_KEY` (launcher
  passes `Q4_API_KEY` as `--api-key`). When set, `/v1/*` and `/stats` (and
  `/v1/stats`) require `Authorization: Bearer <key>`; `/health` and `/metrics`
  remain unauthenticated. Loopback with no key remains the default so local
  scripts/benchmarks stay compatible.
- **Mistral 5 (`citrus_m5_server`):** `--api-key <key>` or `M5_API_KEY`.
  When set, `/v1/*` requests and `/metrics` require `Authorization: Bearer
  <key>`; `/health`, `/stats` and `/v1/stats` remain unauthenticated so local
  monitoring can poll them. The launcher refuses a non-loopback `--host`
  unless `M5_API_KEY` is set; starting the binary directly on a non-loopback
  address without `--api-key` prints a warning.
- **Muse Glimmer 1.5 (`citrus_mg_server`):** `--api-key <key>` or
  `MG_API_KEY`; `/health`, `/stats`, `/v1/stats`, `/metrics` and `/v1/models`
  remain unauthenticated. The launcher refuses a non-loopback `--host` without
  `MG_API_KEY`.
- LAN example (Mistral 5): `M5_API_KEY=<secret> ./scripts/start_m5_server.sh --host 0.0.0.0`
  then clients send `Authorization: Bearer <secret>` (Muse Glimmer:
  `MG_API_KEY=<secret> ./scripts/start_mg_server.sh --host 0.0.0.0`; Qwen4:
  `Q4_API_KEY=<secret> ./scripts/start_citrus_server.sh --host 0.0.0.0`).

### Host header DNS-rebinding protection

All three servers validate the HTTP `Host` header (case-insensitive, optional
`:port`, IPv6 `[addr]` supported) before dispatching any endpoint/OPTIONS:

- Loopback binds accept only loopback hosts (`localhost`, `127.0.0.1`/`127/8`,
  `[::1]`) plus explicit `--allow-host <host>` entries.
- Wildcard binds (`0.0.0.0` / `::`) accept loopback hosts, valid IP literals,
  and explicit `--allow-host` entries (arbitrary domain names are refused).
- Specific non-loopback binds accept loopback hosts, the bound host, and
  explicit `--allow-host` entries.
- Foreign or missing `Host` headers receive **`403 Forbidden`** with a clean
  JSON error body (`{"error":{"message":"forbidden host header",...}}`).
  `--allow-host <host>` is repeatable on all three servers.

### CORS (opt-in)

No CORS headers are emitted by default (including `OPTIONS` preflight).

- Enable with `--cors-origin <origin>` or environment `CITRUS_CORS_ORIGIN` on
  any of the three servers.
- A configured exact origin emits `Access-Control-Allow-Origin: <origin>` and
  `Vary: Origin` only when the request `Origin` matches (or is absent);
  mismatched `Origin` headers get no `Access-Control-Allow-Origin` header.
- Explicit `--cors-origin '*'` emits `Access-Control-Allow-Origin: *`.
- `OPTIONS <any path>` returns `204 No Content` before API-key auth; when CORS
  is enabled for the request it includes `Access-Control-Allow-Methods`,
  `Access-Control-Allow-Headers` and `Access-Control-Max-Age: 86400`.
- For LAN or internet exposure still front the server with an authenticating
  TLS reverse proxy / gateway; CORS does not authenticate clients.

### Local image input policy

Vision `image_url` accepts `data:image/...;base64,...` data URIs and raw base64
payloads everywhere. Local file paths and `file://` URLs are **disabled by
default** (fail-closed) and return HTTP 400 with no filesystem path echoed in
the error message.

- Enable local files with `--image-root <dir>` on any of the three servers.
- Both the root and the target path are canonicalized (all symlinks resolved)
  before a strict directory-boundary containment check; `..` traversal,
  symlink escapes, prefix-collision siblings (e.g. `/tmp/img2/x` under
  `/tmp/img`), missing files and directories are rejected with sanitized errors
  such as `local image paths are disabled (pass --image-root <dir> to allow)`
  or `image path outside allowed --image-root`.
- Remote `http(s)` image URLs are rejected.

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

### Muse Glimmer 1.5 (`citrus_mg_server`)

```json
{
  "status": "ok",
  "engine": "mg",
  "model": "muse-glimmer-1.5-30b",
  "max_ctx": 65536,
  "kv_mode": "k8v4rot",
  "dflash_configured": true,
  "dflash_loaded": true,
  "suffix_enabled": true,
  "spec_active": true,
  "adaptive_t": true,
  "drafter": "dflash2+suffix",
  "prefill": "w8a8-g64-exact",
  "vision": true,
  "vision_mode": "dynamic",
  "vision_cache": { "hits": 1, "misses": 1, "evictions": 0, "entries": 1, "bytes": 27262976 },
  "version": "0.1.0-m8"
}
```

---

## 3. `GET /v1/models`

OpenAI list format. All servers return `object: "list"` and a single model
entry with `owned_by: "citrusmaxima"`.

- Qwen4 entry: `id` (`qwen4-35b-a3b` or `qwen4-35b-a3b-exl3`), `object`,
  `created`, `owned_by`, `max_model_len`.
- Mistral 5 entry: `id` (`nemochonk`), `object`, `created`, `owned_by`,
  `context_length`, `max_model_len` (both equal `--max-ctx`, default 204800).
- Muse Glimmer 1.5 entry: `id` (`muse-glimmer-1.5-30b`), `object`, `created`,
  `owned_by` (no `context_length` field).

On Mistral 5 this endpoint requires the Bearer key when `--api-key` is set;
on Qwen4 it requires the key when `--api-key`/`Q4_API_KEY` is set; on Muse
Glimmer it remains unauthenticated.

---

## 4. `POST /v1/chat/completions`

OpenAI Chat Completions-compatible. Streaming use
`text/event-stream` SSE; non-streaming returns `application/json`.

### Request fields

| Field | Type | Notes |
|---|---|---|
| `model` | string | Optional; defaults to the served model id (`qwen4-35b-a3b`, `qwen4-35b-a3b-exl3`, `nemochonk`, `muse-glimmer-1.5-30b`). Echoed in the response. |
| `messages` | array | Required, non-empty. Roles: `system` (`developer` is mapped to `system`), `user`, `assistant`, `tool`. `content` is a string or an array of content parts (`text`, `image_url`, `image`). Assistant messages may include `reasoning_content` and `tool_calls`; tool messages use `tool_call_id`. |
| `tools` | array | OpenAI function tools (`{"type":"function","function":{...}}`). |
| `tool_choice` | string/object | `"auto"`, `"none"`, `"required"`, or `{"type":"function","function":{"name":"..."}}` (Qwen4); Mistral 5 supports `auto`, `none`, `required` (other string/object values behave like `auto`); Muse Glimmer 1.5 does not interpret `tool_choice` (tool definitions are rendered into the template). |
| `reasoning_effort` | string | Qwen4: `off\|low\|high\|xhigh` (default from server `--reasoning-effort`, default `high`). Mistral 5: `low\|high\|max` (default `high`; other values are HTTP 400). Muse Glimmer 1.5: `low\|medium\|high\|xhigh` (default `xhigh`; other values are HTTP 400; also accepts `reasoningEffort` and `reasoning.effort`; no `chat_template_kwargs`). Mistral 5 also accepts `chat_template_kwargs.reasoning_effort`. |
| `preserve_thinking` | boolean | Qwen4 only; defaults to `true` matching the GGUF `chat_template` (`preserve_thinking | default(true)`), keeping historical assistant `reasoning_content` across user turns. Set `false` (top-level or inside `chat_template_kwargs`) to strip reasoning before the last user turn. |
| `temperature` | number | Qwen4 default `0.6`; Mistral 5 default `0.0` (greedy); Muse Glimmer 1.5 default `1.0`. `0` forces exact greedy decoding on all three. |
| `top_p` | number | Qwen4 default `0.95`; Mistral 5 default `1.0`; Muse Glimmer 1.5 default `0.95`. |
| `top_k` | integer | Qwen4 default `20` (`0` disables); Mistral 5 default `0` (disabled); Muse Glimmer 1.5 default `64`. |
| `presence_penalty` | number | Default `0.0`. |
| `frequency_penalty` | number | Default `0.0`. |
| `repetition_penalty` | number | Default `1.0`. |
| `seed` | integer | Fixed seed for reproducible sampling (`<0` / omitted: clock + counter). |
| `stop` | string/array | Stop string or list of stop strings; stopped streams finish with `"stop"`. |
| `max_tokens` | integer | Qwen4 default `512` (must be `>= 1`, capped to fit context). Mistral 5 binary default `8192`; the launcher passes `16384` (`M5_DEFAULT_MAX_TOKENS`). Muse Glimmer 1.5 default `4096` (`MG_DEFAULT_MAX_TOKENS`; capped below `--max-ctx`). |
| `max_completion_tokens` | integer | Takes precedence over `max_tokens` when present. |
| `stream` | boolean | `true` → SSE stream. |
| `stream_options` | object | `{"include_usage": true}`. Qwen4 and Muse Glimmer 1.5 emit the final streaming usage chunk only when `stream_options.include_usage` is `true` (default `false`); clients that account token usage from streams must send it. Mistral 5 always emits a final usage chunk. |
| `response_format` | object | Mistral 5 and Muse Glimmer 1.5: `{"type":"json_schema","json_schema":{"schema":{...}}}` (or the schema directly) is rendered into the chat template. Qwen4 currently ignores this field (structured output is not enforced; prose may be returned). |
| `parallel_tool_calls` | boolean | Accepted but ignored by all servers; tool-call output follows the model's own formatting rather than forcing parallel calls. |

Defaults can be changed at server start with `--default-temperature`,
`--default-top-p`, `--default-top-k`, `--default-max-tokens`,
`--default-*-penalty`, and `--reasoning-effort` (Qwen4; see
[SERVER.md](SERVER.md)).

### Reasoning output

All three servers return model reasoning separately from visible content:

- Non-streaming: `choices[0].message.reasoning_content` (omitted/empty when
  no reasoning).
- Streaming: `choices[0].delta.reasoning_content` deltas before/alongside
  `delta.content`.
- `usage.completion_tokens_details.reasoning_tokens` reports the reasoning
  token count (Mistral 5 keeps legacy per-delta growth accounting; Muse
  Glimmer 1.5 reports a space-count proxy).
- **Qwen4 `preserve_thinking`** defaults to `true` (matching the GGUF
  `chat_template`), so multi-turn requests that include historical
  `assistant.reasoning_content` preserve it by default; explicit
  `preserve_thinking: false` restores the stripped-history behavior.
- **Muse Glimmer 1.5** renders reasoning as the GGUF template's
  `assistant to=self` block and parses it back out; `reasoning_effort`
  selects the reasoning-strength instruction (`low=8, medium=32, high=256,
  xhigh=512`).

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
- **Muse Glimmer 1.5:** renders tool definitions via the GGUF chat
  template and parses `<atem:function_calls>` XML into OpenAI `tool_calls`
  (`finish_reason: "tool_calls"`); reasoning uses `assistant to=self`,
  visible text uses `assistant`/recipient blocks.
- **All servers:** `parallel_tool_calls` is accepted but ignored; there is no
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
- raw base64 payload,
- a local file path or `file://` URI **only** when the server is started with
  `--image-root <dir>` and the canonical path (all symlinks resolved) is a
  regular file strictly inside `<dir>`.

Remote `http://` / `https://` image URLs are rejected with HTTP 400. Local
path/file:// requests without `--image-root`, or escaping it, return HTTP 400
with sanitized error text that never echoes filesystem paths.

Model requirements:

- Qwen4 Q3_K: BF16 `mmproj-*.gguf` (auto-detected beside the model or passed
  with `--mmproj`). Without it, image requests fail.
- Qwen4 EXL3: native `model.visual.*` weights loaded from the EXL3 directory.
- Mistral 5: Pixtral `--mmproj` Q8_0 (preferred) or BF16 mmproj. Without it,
  image requests return HTTP 400 with error type `unsupported_content`.
- Muse Glimmer 1.5: Q8_0 `mmproj` via `--mmproj` (or `--no-vision`,
  text-only). Dynamic host-mmap encoder: **0 MiB idle VRAM**, one bounded
  transient workspace (82.23 MiB peak at 896×896 / 1,024 merged tokens; 27.92
  MiB at 448×336) freed before returning; image requests without `--mmproj`
  return HTTP 400 `unsupported_content`. `<|patch|>` placeholders expand into
  `n_merged` consecutive `200092` tokens and the encoded rows replace the
  normalized text embeddings in both plain and speculative prefill.

Behavior shared by the vision-capable servers:

- Vision weights are loaded lazily / host-side; temporary CUDA working memory
  is released after encoding (no permanent VRAM growth).
- A bounded RAM-only content-hash vision embedding cache (16 entries / 256 MiB)
  reuses encoded images across requests; identical image bytes hit the cache
  with bit-identical embeddings (`vision_cache` in `/stats`, `vision_cache_hit`
  in `timings`/`last_request`).
- Multimodal requests participate in prefix anchors/snapshots where the engine
  has them: Qwen4 uses the same anchor machinery as text; Mistral 5 replaces
  image spans with content-hash synthetic token ids so different images never
  collide; Muse Glimmer 1.5 invalidates its single-slot text KV anchor on
  multimodal requests and re-prefills them cold against the RAM embedding
  cache (multimodal turns never reuse a text/vision KV prefix).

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
- A usage chunk with empty `choices` follows: **Qwen4 and Muse Glimmer 1.5
  emit it only when the request includes `stream_options: {"include_usage":
  true}`** (default is `false`; add it if you need streaming usage
  accounting); **Mistral 5 always emits it**.
- The stream ends with `data: [DONE]`.
- On a generation error after the stream started, an SSE `data: {...error...}`
  event is sent followed by `data: [DONE]`.

### Client-disconnect cancellation

All servers poll the client socket during queued wait, prefill and decode. If
the client disconnects, generation stops promptly and the partial result is
not published as a reusable prefix anchor (Mistral 5 explicitly discards
cancelled partial caches and reports `finish_reason: "cancelled"`; Qwen4
records `status: "cancelled"`; Muse Glimmer 1.5 reports
`finish_reason: "cancelled"` and increments `cancellations_total`).
`counters.cancelled_total` is incremented in Qwen4/Mistral 5 `/stats`.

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

**Muse Glimmer 1.5 (`citrus_mg_server`):** non-streaming chat
responses carry a compact `timings` object — `prefill_ms`, `decode_ms`,
`decode_tok_s` (spec/vision timing fields live in `/stats` `last_request`).
Non-streaming `/v1/completions` responses return `usage` without `timings`.

---

## 5. `POST /v1/completions`

Raw (non-chat) completion endpoint; the chat template is **not** applied.

- `prompt`: string, a token-id array, or a single-element string array
  (Qwen4); Mistral 5 and Muse Glimmer 1.5 accept a string or token-id array
  (also a first-string array).
- Supports the same sampling parameters, `stop`, `max_tokens`,
  `stream`, and `stop` handling as chat. Muse Glimmer 1.5 currently
  applies `temperature`, `top_p`, `top_k`, `seed`, `ignore_eos`, `stop` /
  `stop_token_ids` and `max_tokens` / `max_completion_tokens` (penalty fields
  are accepted but ignored).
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

All three servers expose a JSON telemetry document (identical route, aliases
`/stats` and `/v1/stats`) that powers `tools/citrus_monitor.py` and the
Terminal Cockpit Dashboard v2. The top-level discriminator is
`engine: "qwen4"`, `engine: "m5"` or `engine: "mg"`.

### Top-level fields (common)

| Field | Description |
|---|---|
| `object` | `"citrusmaxima.stats"` |
| `status` | `"ok"` |
| `engine` | `"qwen4"`, `"m5"` or `"mg"` |
| `model` | Display model name (`"Qwen4-35B-A3B"` / `"NemoChonk-95B-A7B"` / `"Muse-Glimmer-1.5-30B"`) |
| `served_model` | Served model id (`qwen4-35b-a3b`, `qwen4-35b-a3b-exl3`, `nemochonk`, `muse-glimmer-1.5-30b`) |
| `model_dir` / `model_path` | Loaded model path (`model_dir` Qwen4; `model_path` Mistral 5 and Muse Glimmer) |
| `uptime_s`, `uptime_seconds` | Server uptime |
| `state` | `"idle"`, `"prefilling"` or `"decoding"` (Muse Glimmer reports `"decoding"` while generating, else `"idle"`) |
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

### Muse Glimmer 1.5 (`engine: "mg"`) unified stats

`citrus_mg_server` serves the unified `citrusmaxima.stats` document with
`family_id: "muse_glimmer"`, `server_version: "0.1.0-m8"`, `config_hash`,
`capabilities` (`is_moe: false`), `experts` (`hot: 0`, `total: 0`), and
`prefix_cache` (`prompt_ends_used`/`prompt_ends_max`, `hits`, `misses`,
`snapshots_used`), plus MG-specific fields: `model_path`, `prefill`, `spec`
(`active`, `adaptive_t`, `configured_dflash`, `configured_suffix`,
round/proposal/acceptance counters, `verify_tokens` and `*_total`), `drafter`
(`label` in `dflash2+suffix` / `dflash2` / `suffix` / `none`), `vision`,
`vision_mode` (`dynamic` / `disabled`), `vision_cache`, `gpu`, `system`, `kv`,
`queue`, `live` (`prefill_tok_s`, `effective_prefill_tok_s`, `decode_tok_s`,
`spec_accept_rate`, `prefix_hit_pct`, `tps_history`), `recent_requests`,
`last_request`, `counters` and the flat counters (`requests_total`,
`errors_total`, `prompt_tokens_total`, `completion_tokens_total`,
`reasoning_tokens_total`, `stop_hits_total`, `cancellations_total`).
`last_request` carries M8 fields `prefill_mode` (`warm` / `partial_swa` /
`cold`), `cached_tokens`, `prefix_hit_pct`, `prefill_s`, `prefill_tok_s`,
`effective_prefill_tok_s`, `decode_s`, `decode_tok_s`, `ttft_s`,
`duration_s`, sampling parameters, `reasoning_tokens`, `prefix_hit`,
`prefix_hit_tokens`, `spec_*`, `vision_ms`, `vision_cache_hit`,
`vision_tokens`. `tokens` and `throughput_tokens_per_second` remain Mistral 5
extras (the dashboard renders missing fields as `—`; its badge shows
`Muse Glimmer 30B · IQ3_XXS`). `/metrics` exposes the unified Prometheus set
including request/token/stop/cancel/queue counters plus
`citrusmaxima_spec_accept_rate`, `citrusmaxima_decode_tok_s`,
`citrusmaxima_prefix_hit_pct`, `citrusmaxima_kv_used_tokens` and
`citrusmaxima_kv_max_tokens` gauges. M8 adds incremental prefix reuse
(`warm`/`partial_swa`/`cold`, single 118 MiB prompt-end host anchor, 0 MiB
extra VRAM) and records the request sampling parameters in `last_request`.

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

Muse Glimmer 1.5 (subset):

```json
{
  "object": "citrusmaxima.stats",
  "status": "ok",
  "engine": "mg",
  "model": "Muse-Glimmer-1.5-30B",
  "served_model": "muse-glimmer-1.5-30b",
  "model_path": "models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf",
  "prefill": "w8a8-g64-exact",
  "uptime_s": 42.5,
  "state": "idle",
  "live": { "prefill_tok_s": 950.0, "effective_prefill_tok_s": 950.0, "decode_tok_s": 27.8, "spec_accept_rate": 0.5, "prefix_hit_pct": 0, "tps_history": [] },
  "spec": { "active": true, "configured_dflash": true, "configured_suffix": true, "rounds": 32, "dflash_rounds": 20, "suffix_rounds": 8, "hybrid_rounds": 4, "proposed_drafts": 468, "accepted_drafts": 223, "acceptance_rate": 0.4765, "mean_accepted_len": 7.969, "rounds_total": 32, "proposed_drafts_total": 468, "accepted_drafts_total": 223 },
  "gpu": { "name": "NVIDIA RTX A5000 Laptop GPU", "vram_used_bytes": 14665768960, "vram_total_bytes": 17171480576, "util_pct": 0, "temp_c": 52, "power_w": 17.2, "power_limit_w": 115.0 },
  "system": { "cpu_cores": 8, "cpu_threads": 16, "ram_used_bytes": 6200000000, "ram_total_bytes": 135000000000 },
  "kv": { "used_tokens": 4206, "max_tokens": 65536 },
  "queue": { "running": 0, "waiting": 0, "max_queue": 1, "depth": 0 },
  "drafter": { "label": "dflash2+suffix", "dflash_loaded": true, "suffix_enabled": true },
  "vision": true,
  "vision_mode": "dynamic",
  "vision_cache": { "hits": 1, "misses": 1, "evictions": 0, "entries": 1, "bytes": 27262976, "max_entries": 16, "max_bytes": 268435456 },
  "requests_total": 3,
  "errors_total": 0,
  "prompt_tokens_total": 640,
  "completion_tokens_total": 96,
  "reasoning_tokens_total": 0,
  "stop_hits_total": 3,
  "cancellations_total": 0
}
```

### Dashboard telemetry notes

`tools/citrus_monitor.py` (the Pomelo Terminal Cockpit Dashboard v2) derives
the cockpit state from `state`, `live`, `last_request`, `recent_requests`,
`prefix_cache`, `vision_cache`, `queue`, `drafter`, `kv`, `gpu`, `system` and
`experts`, and auto-detects localhost servers in order `8080 → 8088 → 8090`
(Mistral 5 → Qwen4 → Muse Glimmer 1.5). When running on the same host as the
server, it enriches missing fields (CPU cores/threads, disk rates, PCIe link,
compute capability) from `/proc` and `nvidia-smi`. `/stats` is sufficient on
its own for remote monitoring. See
[SERVER.md](SERVER.md#terminal-cockpit-dashboard-v2-pomelo) for dashboard keys
and detach/disable behavior.

---

## 7. `GET /metrics` (all three families)

Unified Prometheus text exposition (`text/plain; version=0.0.4; charset=utf-8`)
served by Qwen4, Mistral 5 and Muse Glimmer 1.5 from the shared
`q4::CitrusServer` host (43 `citrusmaxima_*` metrics per family, each with
`# HELP` / `# TYPE` lines and numeric samples).

Groups exposed across all families (conditional blocks are omitted when not
applicable, e.g. GPU metrics when CUDA telemetry is unavailable):

- Throughput/live: `citrusmaxima_uptime_seconds`, `citrusmaxima_decode_tok_s`,
  `citrusmaxima_prefill_tok_s`, `citrusmaxima_effective_prefill_tok_s`,
  `citrusmaxima_spec_accept_rate`, `citrusmaxima_prefix_hit_pct`,
  `citrusmaxima_queue_depth`
- KV/experts: `citrusmaxima_kv_used_tokens`, `citrusmaxima_kv_max_tokens`,
  `citrusmaxima_experts_hot`, `citrusmaxima_experts_total`
- Prefix/vision caches: `citrusmaxima_prefix_anchors_used`,
  `citrusmaxima_prefix_anchors_max`, `citrusmaxima_prefix_cache_hits_total`,
  `citrusmaxima_prefix_cache_misses_total`,
  `citrusmaxima_prefix_cache_restores_total`,
  `citrusmaxima_prefix_cache_restore_failures_total`,
  `citrusmaxima_saved_prefill_tokens_total`,
  `citrusmaxima_vision_cache_hits_total`,
  `citrusmaxima_vision_cache_misses_total`,
  `citrusmaxima_vision_cache_entries`, `citrusmaxima_vision_cache_bytes`
- Hardware/host: `citrusmaxima_gpu_vram_used_bytes`,
  `citrusmaxima_gpu_vram_total_bytes`, `citrusmaxima_gpu_util_pct`,
  `citrusmaxima_gpu_temp_c`, `citrusmaxima_gpu_power_w`,
  `citrusmaxima_cpu_pct`, `citrusmaxima_ram_used_bytes`,
  `citrusmaxima_ram_total_bytes`
- Request/token counters: `citrusmaxima_requests_total`,
  `citrusmaxima_request_errors_total`,
  `citrusmaxima_requests_cancelled_total`,
  `citrusmaxima_prompt_tokens_total`,
  `citrusmaxima_completion_tokens_total`,
  `citrusmaxima_decode_tokens_total`,
  `citrusmaxima_reasoning_tokens_total`, `citrusmaxima_stop_hits_total`

Authentication follows each family's route policy: `/metrics` is public on
Qwen4 and Muse Glimmer 1.5, while Mistral 5 requires the Bearer key when
`--api-key` / `M5_API_KEY` is configured.

---

## 8. Error format

Non-streaming errors use OpenAI-style JSON:

```json
{ "error": { "message": "...", "type": "invalid_request_error" } }
```

Common HTTP statuses: `400` (malformed JSON/fields, unsupported content,
context too large, invalid `reasoning_effort`), `401` (invalid/missing API key
when configured on any family), `404` (unknown path), `405` (wrong method),
`500` (generation failure). Streaming errors are sent as an SSE
`data:` event followed by `data: [DONE]`.
