#!/usr/bin/env bash
# CitrusMaxima OpenAI-compatible server launcher (Qwen4-35B-A3B).
# Portable: resolves the repository from this script; defaults to loopback only.
set -euo pipefail

REPO_ROOT="${CITRUS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${CITRUS_MODELS_DIR:-$REPO_ROOT/models}"
BUILD_DIR="${CITRUS_BUILD_DIR:-$REPO_ROOT/build}"
LOG_DIR="${CITRUS_LOG_DIR:-$REPO_ROOT/logs}"
HOST="${CITRUS_HOST:-127.0.0.1}"
PORT="${CITRUS_PORT:-8088}"
MODE="q3k"
NO_DASHBOARD="${CITRUS_NO_DASHBOARD:-0}"
DRAFTER="${CITRUS_DRAFTER:-dflash2+suffix}"
API_KEY="${Q4_API_KEY:-}"
IMAGE_ROOT="${Q4_IMAGE_ROOT:-}"
CORS_ORIGIN="${CITRUS_CORS_ORIGIN:-}"
ALLOW_HOSTS=()

usage() {
  cat <<EOF
Usage: $0 [q3k|exl3] [options]

Launch the CitrusMaxima OpenAI-compatible server for Qwen4-35B-A3B.

Modes:
  q3k         GSQ-RCO Q3_K GGUF (default); served id: qwen4-35b-a3b
  exl3        EXL3 4.17bpw snapshot; served id: qwen4-35b-a3b-exl3

Options:
  --models-dir DIR   Model directory (default: \$CITRUS_MODELS_DIR or <repo>/models)
  --build-dir DIR    Build directory (default: \$CITRUS_BUILD_DIR or <repo>/build)
  --host HOST        Listen address (default: 127.0.0.1; use 0.0.0.0 for LAN)
  --port PORT        Listen port (default: 8088)
  --drafter MODE     none | dflash2 | dflash2+suffix | mtp
                     (default: dflash2+suffix; falls back to none if DFlash2 is missing)
  --api-key KEY      Require Authorization: Bearer KEY for /v1/* and /stats
  --image-root DIR   Allow local image paths strictly inside DIR (default: off)
  --cors-origin ORIG Origin opt-in for CORS headers (default: no CORS headers)
  --allow-host HOST  Extra allowed HTTP Host header (repeatable)
  --no-dashboard     Do not attach tools/citrus_monitor.py on a TTY
  -h, --help         Show this help and exit

Environment:
  CITRUS_MODELS_DIR, CITRUS_BUILD_DIR, CITRUS_HOST, CITRUS_PORT,
  CITRUS_DRAFTER, CITRUS_DFLASH2_DIR, CITRUS_BIN, CITRUS_LOG_DIR,
  CITRUS_NO_DASHBOARD=1, CITRUS_TOKENIZER, CITRUS_EXPERT_PROFILE,
  CITRUS_Q3K_MODEL, CITRUS_Q3K_MMPROJ, CITRUS_EXL3_MODEL,
  CITRUS_MAX_SEQ_LEN, Q4_API_KEY, Q4_IMAGE_ROOT, CITRUS_CORS_ORIGIN

The warm-pomelo dashboard auto-attaches only on an interactive TTY (stdin and
stdout); press "q" inside it to detach while leaving the server running. On
non-TTY shells the server starts non-blocking without the dashboard. The
default bind is 127.0.0.1; set --api-key / Q4_API_KEY before exposing the
server on a non-loopback address.
EOF
}

need_value() {
  if [[ $# -lt 2 ]]; then
    echo "error: $1 requires a value" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --no-dashboard)
      NO_DASHBOARD=1
      shift
      ;;
    --models-dir)
      need_value "$@"
      MODELS_DIR="$2"
      shift 2
      ;;
    --models-dir=*)
      MODELS_DIR="${1#*=}"
      shift
      ;;
    --build-dir)
      need_value "$@"
      BUILD_DIR="$2"
      shift 2
      ;;
    --build-dir=*)
      BUILD_DIR="${1#*=}"
      shift
      ;;
    --host)
      need_value "$@"
      HOST="$2"
      shift 2
      ;;
    --host=*)
      HOST="${1#*=}"
      shift
      ;;
    --port)
      need_value "$@"
      PORT="$2"
      shift 2
      ;;
    --port=*)
      PORT="${1#*=}"
      shift
      ;;
    --drafter)
      need_value "$@"
      DRAFTER="$2"
      shift 2
      ;;
    --drafter=*)
      DRAFTER="${1#*=}"
      shift
      ;;
    --api-key)
      need_value "$@"
      API_KEY="$2"
      shift 2
      ;;
    --api-key=*)
      API_KEY="${1#*=}"
      shift
      ;;
    --image-root)
      need_value "$@"
      IMAGE_ROOT="$2"
      shift 2
      ;;
    --image-root=*)
      IMAGE_ROOT="${1#*=}"
      shift
      ;;
    --cors-origin)
      need_value "$@"
      CORS_ORIGIN="$2"
      shift 2
      ;;
    --cors-origin=*)
      CORS_ORIGIN="${1#*=}"
      shift
      ;;
    --allow-host)
      need_value "$@"
      ALLOW_HOSTS+=("$2")
      shift 2
      ;;
    --allow-host=*)
      ALLOW_HOSTS+=("${1#*=}")
      shift
      ;;
    q3k|exl3)
      MODE="$1"
      shift
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

case "$DRAFTER" in
  none|dflash2|dflash2+suffix|mtp) ;;
  *)
    echo "error: unsupported --drafter '$DRAFTER' (use none|dflash2|dflash2+suffix|mtp)" >&2
    exit 2
    ;;
esac
if [[ ! "$PORT" =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); then
  echo "error: invalid --port '$PORT'" >&2
  exit 2
fi

abspath() {
  local p="$1"
  if [[ "$p" = /* ]]; then printf '%s\n' "$p"; else printf '%s\n' "$PWD/$p"; fi
}
MODELS_DIR="$(abspath "$MODELS_DIR")"
BUILD_DIR="$(abspath "$BUILD_DIR")"
LOG_DIR="$(abspath "$LOG_DIR")"
BIN="$(abspath "${CITRUS_BIN:-$BUILD_DIR/citrus_server}")"
LOG="$LOG_DIR/citrus_server_live.log"
PIDFILE="$LOG_DIR/citrus_server_live.pid"

CURL="$(command -v curl 2>/dev/null || true)"
PYTHON="$(command -v python3 2>/dev/null || true)"
SS="$(command -v ss 2>/dev/null || true)"
if [[ -z "$CURL" && -z "$PYTHON" ]]; then
  echo "error: health checks require curl or python3; install one and retry." >&2
  exit 1
fi

Q3K_DIR="$MODELS_DIR/gsq-rco-q3-k"
Q3K_MODEL="${CITRUS_Q3K_MODEL:-$Q3K_DIR/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf}"
Q3K_MMPROJ="${CITRUS_Q3K_MMPROJ:-$Q3K_DIR/mmproj-Qwen4-35B-A3B-BF16.gguf}"
EXL3_MODEL="${CITRUS_EXL3_MODEL:-$MODELS_DIR/qwen4-exl3-4.17bpw}"
TOKENIZER="${CITRUS_TOKENIZER:-$REPO_ROOT/bench/tiktoken.model}"
EXPERT_PROFILE="${CITRUS_EXPERT_PROFILE:-$REPO_ROOT/configs/expert_freq_balanced.bin}"
DFLASH2_DIR="${CITRUS_DFLASH2_DIR:-$MODELS_DIR/dflash2}"

if [[ ! -x "$BIN" ]]; then
  echo "error: citrus_server binary not executable: $BIN" >&2
  echo "Build it first with ./scripts/build.sh (or pass --build-dir DIR / set CITRUS_BUILD_DIR)." >&2
  exit 1
fi
if [[ ! -f "$TOKENIZER" ]]; then
  echo "error: tokenizer missing: $TOKENIZER" >&2
  exit 1
fi
if [[ ! -f "$EXPERT_PROFILE" ]]; then
  echo "error: expert profile missing: $EXPERT_PROFILE" >&2
  exit 1
fi

SERVED_NAME="qwen4-35b-a3b"
MODEL_ARGS=()
case "$MODE" in
  q3k)
    if [[ ! -f "$Q3K_MODEL" ]]; then
      echo "error: required Q3_K model file missing: $Q3K_MODEL" >&2
      echo "Run ./scripts/download_models.sh qwen4-q3k first." >&2
      exit 1
    fi
    MODEL_ARGS=(--model "$Q3K_MODEL")
    MMPROJ_FOUND=""
    if [[ -f "$Q3K_MMPROJ" ]]; then
      MMPROJ_FOUND="$Q3K_MMPROJ"
    elif [[ -d "$Q3K_DIR" ]]; then
      mmproj_candidates=()
      shopt -s nullglob
      mmproj_candidates=("$Q3K_DIR"/mmproj-*.gguf)
      shopt -u nullglob
      if ((${#mmproj_candidates[@]} > 0)); then
        MMPROJ_FOUND="${mmproj_candidates[0]}"
      fi
    fi
    if [[ -n "$MMPROJ_FOUND" ]]; then
      MODEL_ARGS+=(--mmproj "$MMPROJ_FOUND")
    else
      echo "[start_citrus_server] WARNING: Qwen4 vision mmproj not found (expected $Q3K_MMPROJ); starting text-only." >&2
      echo "  Download it with ./scripts/download_models.sh qwen4-q3k if you need image input." >&2
    fi
    MODEL_ARGS+=(--max-seq-len "${CITRUS_MAX_SEQ_LEN:-262144}")
    ;;
  exl3)
    if [[ ! -d "$EXL3_MODEL" ]]; then
      echo "error: EXL3 model directory missing: $EXL3_MODEL" >&2
      echo "Run ./scripts/download_models.sh qwen4-exl3 first." >&2
      exit 1
    fi
    MODEL_ARGS=(--model "$EXL3_MODEL" --max-seq-len "${CITRUS_MAX_SEQ_LEN:-131072}")
    SERVED_NAME="qwen4-35b-a3b-exl3"
    ;;
esac

DRAFTER_ARGS=()
case "$DRAFTER" in
  none)
    DRAFTER_ARGS=(--drafter none)
    ;;
  *dflash2*)
    if [[ -d "$DFLASH2_DIR" && -n "$(ls -A "$DFLASH2_DIR" 2>/dev/null || true)" ]]; then
      DRAFTER_ARGS=(--dflash2-dir "$DFLASH2_DIR" --drafter "$DRAFTER")
    else
      echo "[start_citrus_server] WARNING: DFlash2 drafter directory missing or empty: $DFLASH2_DIR" >&2
      echo "  Falling back to --drafter none (plain Tier A)." >&2
      echo "  Download it with ./scripts/download_models.sh dflash2 or set CITRUS_DFLASH2_DIR." >&2
      DRAFTER_ARGS=(--drafter none)
    fi
    ;;
  *)
    DRAFTER_ARGS=(--drafter "$DRAFTER")
    ;;
esac

HEALTH_HOST="$HOST"
if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  HEALTH_HOST="127.0.0.1"
fi
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/health"
MONITOR_URL="http://${HEALTH_HOST}:${PORT}"

case "$HOST" in
  127.*|::1|localhost) ;;
  *)
    if [[ -z "$API_KEY" ]]; then
      echo "[start_citrus_server] WARNING: binding $HOST without Q4_API_KEY / --api-key exposes an unauthenticated OpenAI-compatible endpoint; use 127.0.0.1 unless you trust the network." >&2
    fi
    ;;
esac

http_ok() {
  local url="$1"
  if [[ -n "$CURL" ]]; then
    "$CURL" -fsS --max-time 2 "$url" >/dev/null 2>&1
  elif [[ -n "$PYTHON" ]]; then
    "$PYTHON" - "$url" >/dev/null 2>&1 <<'PY'
import sys, urllib.request
try:
    with urllib.request.urlopen(sys.argv[1], timeout=2) as r:
        sys.exit(0 if 200 <= r.status < 300 else 1)
except Exception:
    sys.exit(1)
PY
  else
    return 1
  fi
}

port_busy() {
  if [[ -z "$SS" ]]; then return 1; fi
  [[ -n "$("$SS" -H -tln "sport = :${PORT}" 2>/dev/null || true)" ]]
}

listener_pids() {
  local line pid
  if [[ -z "$SS" ]]; then return 0; fi
  while IFS= read -r line; do
    for pid in $(grep -oE 'pid=[0-9]+' <<<"$line" | cut -d= -f2 | sort -u || true); do
      printf '%s\n' "$pid"
    done
  done < <("$SS" -H -tlnp "sport = :${PORT}" 2>/dev/null || true)
}

stop_existing_on_port() {
  local pids=() pid cmd to_stop=() alive
  if [[ -n "$SS" ]]; then
    while IFS= read -r pid; do
      [[ -n "$pid" ]] && pids+=("$pid")
    done < <(listener_pids)
  elif [[ -f "$PIDFILE" ]]; then
    pid="$(cat "$PIDFILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then pids+=("$pid"); fi
  else
    echo "[start_citrus_server] NOTE: 'ss' not available; skipping port ownership scan" >&2
  fi
  if ((${#pids[@]} == 0)); then return 0; fi
  for pid in "${pids[@]}"; do
    [[ -r "/proc/$pid/cmdline" ]] || continue
    cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
    if [[ "$cmd" == *citrus_server* ]]; then
      to_stop+=("$pid")
    else
      echo "error: port $PORT is held by non-citrus_server pid=$pid ($cmd)" >&2
      exit 1
    fi
  done
  if ((${#to_stop[@]} == 0)); then return 0; fi
  echo "[start_citrus_server] stopping previous citrus_server on :$PORT (pid ${to_stop[*]})"
  kill -TERM "${to_stop[@]}" 2>/dev/null || true
  for _ in $(seq 1 120); do
    alive=0
    for pid in "${to_stop[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then alive=1; fi
    done
    ((alive == 0)) && break
    sleep 0.5
  done
  for pid in "${to_stop[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      echo "[start_citrus_server] pid $pid still alive after TERM; sending KILL"
      kill -KILL "$pid" 2>/dev/null || true
    fi
  done
  if [[ -n "$SS" ]]; then
    for _ in $(seq 1 20); do
      if ! port_busy; then break; fi
      sleep 0.25
    done
    if port_busy; then
      echo "error: port $PORT still busy after stopping previous server" >&2
      exit 1
    fi
  fi
}

mkdir -p "$LOG_DIR"
stop_existing_on_port

# Elastic KV is on by default in this build. Prefer the CLI flag if present;
# otherwise use the environment switch.
ELASTIC_ARGS=()
if "$BIN" --elastic-kv 1 --help >/dev/null 2>&1; then
  ELASTIC_ARGS=(--elastic-kv 1)
else
  export Q4_ELASTIC_KV=1
fi

SECURITY_ARGS=()
if [[ -n "$API_KEY" ]]; then
  SECURITY_ARGS+=(--api-key "$API_KEY")
fi
if [[ -n "$IMAGE_ROOT" ]]; then
  SECURITY_ARGS+=(--image-root "$IMAGE_ROOT")
fi
if [[ -n "$CORS_ORIGIN" ]]; then
  SECURITY_ARGS+=(--cors-origin "$CORS_ORIGIN")
fi
for allowed_host in "${ALLOW_HOSTS[@]}"; do
  SECURITY_ARGS+=(--allow-host "$allowed_host")
done

ARGS=(
  --host "$HOST"
  --port "$PORT"
  "${MODEL_ARGS[@]}"
  --tokenizer "$TOKENIZER"
  --expert-profile "$EXPERT_PROFILE"
  --hybrid-mode int8
  --kv-mode k6v4rot
  --cuda-graph
  "${DRAFTER_ARGS[@]}"
  --dynamic-hot 0
  --chunk 2048
  "${ELASTIC_ARGS[@]}"
  --prefix-anchors 8
  --served-model-name "$SERVED_NAME"
  "${SECURITY_ARGS[@]}"
)

echo "[start_citrus_server] launching mode=$MODE drafter=$DRAFTER host=$HOST port=$PORT log=$LOG"
nohup "$BIN" "${ARGS[@]}" >"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" >"$PIDFILE"

for _ in $(seq 1 480); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "error: citrus_server pid $PID exited during startup; log tail:" >&2
    tail -n 40 "$LOG" >&2 || true
    exit 1
  fi
  if http_ok "$HEALTH_URL"; then
    echo "[start_citrus_server] ready: pid=$PID endpoint=http://${HEALTH_HOST}:${PORT}/v1 health=200"
    echo "[start_citrus_server] log=$LOG"
    if [[ "$NO_DASHBOARD" == "1" ]]; then
      echo "[start_citrus_server] dashboard disabled (--no-dashboard / CITRUS_NO_DASHBOARD=1)"
    elif [[ ! -t 0 || ! -t 1 ]]; then
      echo "[start_citrus_server] non-interactive session; dashboard skipped (server ready)"
    elif [[ ! -f "$REPO_ROOT/tools/citrus_monitor.py" || -z "$PYTHON" ]]; then
      echo "[start_citrus_server] dashboard unavailable (python3 or tools/citrus_monitor.py missing)"
    else
      CITRUS_MONITOR_QUIET_DETACH=1 "$PYTHON" "$REPO_ROOT/tools/citrus_monitor.py" --url "$MONITOR_URL" --log "$LOG" || true
      echo "Detached — server (PID $PID) still running on :$PORT. Re-attach: python3 tools/citrus_monitor.py --port $PORT"
    fi
    exit 0
  fi
  sleep 0.5
done

echo "error: timed out waiting for $HEALTH_URL (pid $PID still running?); log tail:" >&2
tail -n 40 "$LOG" >&2 || true
exit 1
