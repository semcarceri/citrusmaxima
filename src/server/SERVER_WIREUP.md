# Server implementation notes

The HTTP server in `src/server/` is self-contained POSIX C++20 with no third-party HTTP or serialization dependencies. See `docs/SERVER.md` for the user-facing API and flags.

## Source map

| File | Role |
|---|---|
| `citrus_server_main.cpp` | CLI flags, engine adapter, prefix-state bridge, startup/shutdown |
| `http_server.{h,cpp}` | HTTP/1.1 parsing, routing, SSE streaming, sampling/tool loop, stats/metrics |
| `tokenizer.{h,cpp}` | Qwen4 tokenizer loading, chat template encoding, reasoning/tool parsing |
| `prefix_anchor_cache.{h,cpp}` | Host-memory prefix state anchor cache (LRU, longest prefix match) |
| `json_util.h` | Minimal JSON parse/write helpers |
| `sha256.h` | SHA-256 implementation for prompt/state hashing |
| `test_server_host.cpp` | Standalone host-only integration test |

## Host-only test

```bash
g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
  src/server/test_server_host.cpp src/server/tokenizer.cpp \
  src/server/prefix_anchor_cache.cpp src/server/http_server.cpp \
  -o /tmp/citrus_server_host_test
/tmp/citrus_server_host_test --tiktoken bench/tiktoken.model
```

The CMake target `citrus_server_host_test` builds the same test.

## Request flow (condensed)

1. HTTP handler parses the OpenAI-compatible JSON request and builds `ChatOptions`/`RequestParams`.
2. `Tokenizer` resolves reasoning effort, normalizes tools, applies the Qwen4 chat template and tokenizes the prompt; image references are collected in reading order.
3. `CitrusServer` checks the prefix anchor cache for text requests, restores the longest matching prefix if available, and selects the generation backend.
4. The engine runs prefill chunks and streams tokens through `run_gen_stream`; `CitrusServer` parses reasoning content, visible text and tool-call markup incrementally.
5. SSE or JSON response is written with usage and timings; prefix checkpoints captured during prefill can be stored as anchors for future requests.

## Endpoints

- `POST /v1/chat/completions` — chat completions (JSON or SSE), tools, reasoning, vision
- `POST /v1/completions` — raw completions (JSON or SSE)
- `GET /v1/models`
- `GET /health`
- `GET /stats`, `GET /v1/stats`
- `GET /metrics` — Prometheus text metrics

## Prefix anchors

The anchor cache stores GDN/PLE state snapshots at periodic positions (default stride 2,048 tokens, up to 4 anchors). Each anchor is host-memory only (~63 MiB). On a prefix hit, the server restores the anchor state and passes `resume_prefix_len` to the engine so only the suffix is prefilled. Multimodal requests bypass anchors and clear/refresh them as needed.

## Build target

`citrus_server` is defined in the root `CMakeLists.txt`; it links the engine and defines:

```cmake
CITRUS_ENABLE_CUDA_ENGINE=1
CITRUS_ENGINE_HAS_STREAM_API=1
CITRUS_ENGINE_HAS_PREFIX_SNAPSHOT=1
```
