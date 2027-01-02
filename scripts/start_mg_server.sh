#!/usr/bin/env bash
# CitrusMaxima OpenAI-compatible server launcher (Muse Glimmer 1.5 30B).
# Portable: resolves the repository from this script; defaults to loopback.
set -euo pipefail

REPO_ROOT="${CITRUS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${CITRUS_MODELS_DIR:-$REPO_ROOT/models}"
BUILD_DIR="${CITRUS_BUILD_DIR:-$REPO_ROOT/build}"
LOG_DIR="${CITRUS_LOG_DIR:-$REPO_ROOT/logs}"
HOST="${MG_HOST:-${CITRUS_HOST:-127.0.0.1}}"
PORT="${MG_PORT:-${CITRUS_PORT:-8090}}"
KV_MODE="${MG_KV_MODE:-k8v4rot}"
MAX_CTX="${MG_MAX_CTX:-65536}"
DEFAULT_MAX_TOKENS="${MG_DEFAULT_MAX_TOKENS:-4096}"
PREFILL_MODE="${MG_PREFILL:-s8}"
S8_GROUP="${MG_S8_GROUP:-}"
S8_MAGIC="${MG_S8_MAGIC:-}"
ADAPTIVE_T="${MG_ADAPTIVE_T:-}"
NO_DASHBOARD="${CITRUS_NO_DASHBOARD:-0}"
NO_VISION=0
NO_DFLASH=0
NO_SUFFIX=0
VISION_RESIDENT=0
API_KEY="${MG_API_KEY:-}"
IMAGE_ROOT="${MG_IMAGE_ROOT:-${CITRUS_IMAGE_ROOT:-}}"
CORS_ORIGIN="${CITRUS_CORS_ORIGIN:-}"
ALLOW_HOSTS=()

usage() {
  cat <<EOF
Usage: $0 [options]

Launch the CitrusMaxima OpenAI-compatible server for Muse Glimmer 1.5 30B
(GSQ-RCO IQ3_XXS, served model id: muse-glimmer-1.5-30b).

Options:
  --models-dir DIR    Model directory (default: \$CITRUS_MODELS_DIR or <repo>/models)
  --build-dir DIR     Build directory (default: \$CITRUS_BUILD_DIR or <repo>/build)
  --model PATH        Main GGUF (default: auto-detected IQ3_XXS GGUF)
  --dflash-model PATH DFlash-2 drafter GGUF (default: auto-detected Q4_K GGUF)
  --mmproj PATH       Vision mmproj GGUF (default: auto-detected Q8_0/BF16)
  --host HOST         Listen address (default: 127.0.0.1; use 0.0.0.0 for LAN)
  --port PORT         Listen port (default: 8090)
  --api-key KEY       Require Authorization: Bearer KEY for /v1/*
  --image-root DIR    Allow local image paths strictly inside DIR (default: off)
  --cors-origin ORIG  Opt-in CORS origin (or '*' wildcard; default: no CORS)
  --allow-host HOST   Extra allowed HTTP Host header (repeatable)
  --max-ctx N         KV/context capacity in tokens (default: 65536)
  --kv-mode MODE      fp16 | k8v4rot (default: k8v4rot)
  --prefill-s8-coarse W8A8 coarse-group INT8-TC prefill (default)
  --prefill-fp16      Exact M2A blocked FP16 prefill fallback
  --s8-group N        W8A8 scale group: 64 | 256 | 512
  --s8-magic          Magic-I2F bias-fold conversion (approximate)
  --no-s8-magic       Exact int2float conversion
  --adaptive-t        Confidence-gated adaptive verify T (default)
  --no-adaptive-t     Fixed T=16 speculative verify (M5 behaviour)
  --no-dflash         Disable DFlash-2 speculative drafting
  --no-suffix         Disable the suffix drafter / adaptive selector (DFlash-only)
  --no-vision         Disable vision/mmproj (text-only, 0 MiB vision VRAM)
  --vision-resident   Opt-in resident vision weights (instead of dynamic streaming)
  --no-dashboard      Do not attach tools/citrus_monitor.py on a TTY
  -h, --help          Show this help and exit

Environment:
  MG_MODEL, MG_DFLASH_MODEL, MG_MMPROJ, MG_HOST, MG_PORT, MG_MAX_CTX,
  MG_KV_MODE (default k8v4rot), MG_PREFILL (s8|fp16, default s8),
  MG_S8_GROUP (64|256|512), MG_S8_MAGIC (1|0), MG_ADAPTIVE_T (1|0, default 1),
  MG_API_KEY, MG_IMAGE_ROOT / CITRUS_IMAGE_ROOT, CITRUS_CORS_ORIGIN,
  MG_DEFAULT_MAX_TOKENS, MG_BIN, MG_PIDFILE, MG_LOG, CITRUS_MODELS_DIR,
  CITRUS_BUILD_DIR, CITRUS_HOST, CITRUS_PORT, CITRUS_LOG_DIR,
  CITRUS_NO_DASHBOARD=1

Notes:
  * Model files live under <models>/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/.
    The DFlash-2 drafter (dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf) and
    optional vision projector (mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf) are
    auto-discovered in the model directory or anywhere under <models>/.
  * If the DFlash drafter is missing the server starts with DFlash disabled.
  * If the mmproj is missing or --no-vision is passed, the server runs
    text-only with zero vision VRAM.
  * The default bind is 127.0.0.1. Binding a non-loopback host requires an
    explicit MG_API_KEY (sent by clients as "Authorization: Bearer <key>").
  * The warm-pomelo dashboard auto-attaches on interactive TTYs only; press
    "q" to detach while leaving the server running.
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
    --no-dflash)
      NO_DFLASH=1
      shift
      ;;
    --no-suffix)
      NO_SUFFIX=1
      shift
      ;;
    --no-vision)
      NO_VISION=1
      shift
      ;;
    --vision-resident)
      VISION_RESIDENT=1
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
    --model)
      need_value "$@"
      MG_MODEL="$2"
      shift 2
      ;;
    --model=*)
      MG_MODEL="${1#*=}"
      shift
      ;;
    --dflash-model)
      need_value "$@"
      MG_DFLASH_MODEL="$2"
      shift 2
      ;;
    --dflash-model=*)
      MG_DFLASH_MODEL="${1#*=}"
      shift
      ;;
    --mmproj)
      need_value "$@"
      MG_MMPROJ="$2"
      shift 2
      ;;
    --mmproj=*)
      MG_MMPROJ="${1#*=}"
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
    --max-ctx)
      need_value "$@"
      MAX_CTX="$2"
      shift 2
      ;;
    --max-ctx=*)
      MAX_CTX="${1#*=}"
      shift
      ;;
    --kv-mode)
      need_value "$@"
      KV_MODE="$2"
      shift 2
      ;;
    --kv-mode=*)
      KV_MODE="${1#*=}"
      shift
      ;;
    --prefill-s8-coarse)
      PREFILL_MODE="s8"
      shift
      ;;
    --prefill-fp16)
      PREFILL_MODE="fp16"
      shift
      ;;
    --s8-group)
      need_value "$@"
      S8_GROUP="$2"
      shift 2
      ;;
    --s8-group=*)
      S8_GROUP="${1#*=}"
      shift
      ;;
    --s8-magic)
      S8_MAGIC="1"
      shift
      ;;
    --no-s8-magic)
      S8_MAGIC="0"
      shift
      ;;
    --adaptive-t)
      ADAPTIVE_T="1"
      shift
      ;;
    --no-adaptive-t)
      ADAPTIVE_T="0"
      shift
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ ! "$PORT" =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); then
  echo "error: invalid --port '$PORT'" >&2
  exit 2
fi
if [[ ! "$MAX_CTX" =~ ^[0-9]+$ ]] || ((MAX_CTX < 512)); then
  echo "error: invalid --max-ctx '$MAX_CTX'" >&2
  exit 2
fi
case "$KV_MODE" in
  fp16|k8v4rot) ;;
  *)
    echo "error: unsupported --kv-mode '$KV_MODE' (use fp16 or k8v4rot)" >&2
    exit 2
    ;;
esac
case "$PREFILL_MODE" in
  s8|w8a8) PREFILL_MODE="s8" ;;
  fp16) ;;
  *)
    echo "error: unsupported MG_PREFILL '$PREFILL_MODE' (use s8 or fp16)" >&2
    exit 2
    ;;
esac
if [[ -n "$S8_GROUP" ]]; then
  case "$S8_GROUP" in
    64|256|512) ;;
    *)
      echo "error: invalid S8_GROUP '$S8_GROUP' (use 64, 256 or 512)" >&2
      exit 2
      ;;
  esac
fi
if [[ -n "$S8_MAGIC" ]]; then
  case "$S8_MAGIC" in
    1|true|on) S8_MAGIC="1" ;;
    0|false|off) S8_MAGIC="0" ;;
    *)
      echo "error: invalid MG_S8_MAGIC '$S8_MAGIC' (use 1 or 0)" >&2
      exit 2
      ;;
  esac
fi
if [[ -n "$ADAPTIVE_T" ]]; then
  case "$ADAPTIVE_T" in
    1|true|on) ADAPTIVE_T="1" ;;
    0|false|off) ADAPTIVE_T="0" ;;
    *)
      echo "error: invalid MG_ADAPTIVE_T '$ADAPTIVE_T' (use 1 or 0)" >&2
      exit 2
      ;;
  esac
fi

abspath() {
  local p="$1"
  if [[ "$p" = /* ]]; then printf '%s\n' "$p"; else printf '%s\n' "$PWD/$p"; fi
}
MODELS_DIR="$(abspath "$MODELS_DIR")"
BUILD_DIR="$(abspath "$BUILD_DIR")"
LOG_DIR="$(abspath "$LOG_DIR")"
BIN="$(abspath "${MG_BIN:-${CITRUS_BIN:-$BUILD_DIR/citrus_mg_server}}")"
PIDFILE="${MG_PIDFILE:-$LOG_DIR/mg_server.pid}"
LOG="${MG_LOG:-$LOG_DIR/mg_server.log}"

MODEL_DIR_SUBDIR="muse-glimmer-1.5-30b-gsq-rco-iq3-xxs"
MODEL_NAME="Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
DFLASH_NAME="dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
MMPROJ_Q8="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"
MMPROJ_BF16="mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
MODEL_DIR="$MODELS_DIR/$MODEL_DIR_SUBDIR"

MODEL="${MG_MODEL:-$MODEL_DIR/$MODEL_NAME}"

# Resolve the DFlash-2 drafter: explicit override, then model dir, then any
# matching file under the models directory.
DFLASH=""
if [[ "$NO_DFLASH" != "1" ]]; then
  if [[ -n "${MG_DFLASH_MODEL:-}" ]]; then
    if [[ -f "$MG_DFLASH_MODEL" ]]; then
      DFLASH="$MG_DFLASH_MODEL"
    else
      echo "[start_mg_server] WARNING: MG_DFLASH_MODEL not found: $MG_DFLASH_MODEL" >&2
    fi
  fi
  if [[ -z "$DFLASH" ]]; then
    for candidate in \
      "$MODEL_DIR/$DFLASH_NAME" \
      "$MODELS_DIR/$DFLASH_NAME"; do
      if [[ -f "$candidate" ]]; then
        DFLASH="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$DFLASH" ]]; then
    DFLASH="$(find "$MODELS_DIR" -maxdepth 4 -type f -name "$DFLASH_NAME" 2>/dev/null | sort | head -n 1 || true)"
  fi
fi

# Resolve the optional vision projector (Q8_0 preferred, then BF16).
MMPROJ=""
if [[ "$NO_VISION" != "1" ]]; then
  if [[ -n "${MG_MMPROJ:-}" ]]; then
    if [[ -f "$MG_MMPROJ" ]]; then
      MMPROJ="$MG_MMPROJ"
    else
      echo "[start_mg_server] WARNING: MG_MMPROJ not found: $MG_MMPROJ" >&2
    fi
  fi
  if [[ -z "$MMPROJ" ]]; then
    for candidate in \
      "$MODEL_DIR/$MMPROJ_Q8" \
      "$MODELS_DIR/$MMPROJ_Q8" \
      "$MODEL_DIR/$MMPROJ_BF16" \
      "$MODELS_DIR/$MMPROJ_BF16"; do
      if [[ -f "$candidate" ]]; then
        MMPROJ="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$MMPROJ" ]]; then
    MMPROJ="$(find "$MODELS_DIR" -maxdepth 4 -type f \( -name "$MMPROJ_Q8" -o -name "$MMPROJ_BF16" \) 2>/dev/null | sort | head -n 1 || true)"
  fi
fi

CURL="$(command -v curl 2>/dev/null || true)"
PYTHON="$(command -v python3 2>/dev/null || true)"
if [[ -z "$CURL" && -z "$PYTHON" ]]; then
  echo "error: health checks require curl or python3; install one and retry." >&2
  exit 1
fi

if [[ ! -x "$BIN" ]]; then
  echo "error: citrus_mg_server binary not executable: $BIN" >&2
  echo "Build it first with ./scripts/build.sh (or pass --build-dir DIR / set CITRUS_BUILD_DIR)." >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "error: Muse Glimmer model file missing: $MODEL" >&2
  echo "Place $MODEL under $MODEL_DIR or set MG_MODEL." >&2
  exit 1
fi

HEALTH_HOST="$HOST"
if [[ "$HOST" == "0.0.0.0" || "$HOST" == "::" ]]; then
  HEALTH_HOST="127.0.0.1"
fi
HEALTH_URL="http://${HEALTH_HOST}:${PORT}/health"
MONITOR_URL="http://${HEALTH_HOST}:${PORT}"

is_loopback_host() {
  case "$1" in
    127.*|::1) return 0 ;;
    *) return 1 ;;
  esac
}
if ! is_loopback_host "$HOST"; then
  if [[ -z "$API_KEY" ]]; then
    echo "error: refusing to bind $HOST without an API key." >&2
    echo "Set MG_API_KEY=<secret> (clients send 'Authorization: Bearer <secret>'), or bind 127.0.0.1." >&2
    exit 1
  fi
  echo "[start_mg_server] WARNING: binding $HOST (LAN-visible) with API key authentication enabled." >&2
fi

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

attach_dashboard() {
  local pid="$1"
  if [[ "$NO_DASHBOARD" == "1" || "${CITRUS_NO_DASHBOARD:-0}" == "1" ]]; then
    echo "[start_mg_server] dashboard disabled (--no-dashboard / CITRUS_NO_DASHBOARD=1)"
    return 0
  fi
  if [[ ! -t 0 || ! -t 1 ]]; then
    echo "[start_mg_server] non-interactive session; dashboard skipped (server running on :$PORT)"
    return 0
  fi
  if [[ ! -f "$REPO_ROOT/tools/citrus_monitor.py" || -z "$PYTHON" ]]; then
    echo "[start_mg_server] dashboard unavailable (python3 or tools/citrus_monitor.py missing)"
    return 0
  fi
  CITRUS_MONITOR_QUIET_DETACH=1 "$PYTHON" "$REPO_ROOT/tools/citrus_monitor.py" --url "$MONITOR_URL" --log "$LOG" || true
  echo "Detached — server (PID $pid) still running on :$PORT. Re-attach: python3 tools/citrus_monitor.py --port $PORT"
}

if [[ -f "$PIDFILE" ]]; then
  RUN_PID="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "$RUN_PID" ]] && kill -0 "$RUN_PID" 2>/dev/null; then
    mapfile -d '' -t RUN_ARGS 2>/dev/null < "/proc/$RUN_PID/cmdline" || true
    RUN_CMD="${RUN_ARGS[*]:-}"
    if [[ -z "$RUN_CMD" || "$RUN_CMD" == *citrus_mg_server* ]]; then
      RUN_MODEL=""
      RUN_PORT=""
      for ((i = 0; i < ${#RUN_ARGS[@]}; i++)); do
        case "${RUN_ARGS[$i]}" in
          --model)
            if ((i + 1 < ${#RUN_ARGS[@]})); then RUN_MODEL="${RUN_ARGS[$((i + 1))]}"; fi
            ;;
          --model=*) RUN_MODEL="${RUN_ARGS[$i]#*=}" ;;
          --port)
            if ((i + 1 < ${#RUN_ARGS[@]})); then RUN_PORT="${RUN_ARGS[$((i + 1))]}"; fi
            ;;
          --port=*) RUN_PORT="${RUN_ARGS[$i]#*=}" ;;
        esac
      done
      if [[ -n "$RUN_PORT" && "$RUN_PORT" != "$PORT" ]]; then
        echo "error: CitrusMaxima MG server already running on a different port (PID $RUN_PID)." >&2
        echo "  running:   port=$RUN_PORT model=${RUN_MODEL:-unknown}" >&2
        echo "  requested: port=$PORT model=$MODEL" >&2
        echo "  Stop the running server first, then retry." >&2
        exit 1
      fi
      echo "[start_mg_server] MG server already running (PID $RUN_PID, port=${RUN_PORT:-$PORT})"
      attach_dashboard "$RUN_PID"
      exit 0
    fi
    echo "error: pidfile $PIDFILE points to a non-citrus_mg_server process (PID $RUN_PID)" >&2
    exit 1
  fi
fi

DFLASH_ARGS=()
if [[ -n "$DFLASH" && -f "$DFLASH" ]]; then
  DFLASH_ARGS=(--dflash --dflash-model "$DFLASH")
else
  if [[ "$NO_DFLASH" == "1" ]]; then
    echo "[start_mg_server] DFlash disabled (--no-dflash); decoding without speculation."
  else
    echo "[start_mg_server] WARNING: DFlash-2 drafter not found (expected $DFLASH_NAME); starting without speculation." >&2
  fi
  DFLASH_ARGS=(--no-dflash)
fi

SUFFIX_ARGS=()
if [[ "$NO_SUFFIX" == "1" ]]; then
  SUFFIX_ARGS=(--no-suffix)
  echo "[start_mg_server] suffix drafter / selector disabled (--no-suffix)."
fi

VISION_ARGS=()
if [[ "$NO_VISION" == "1" ]]; then
  VISION_ARGS=(--no-vision)
  echo "[start_mg_server] vision disabled (--no-vision); 0 MiB vision VRAM."
elif [[ -n "$MMPROJ" && -f "$MMPROJ" ]]; then
  VISION_ARGS=(--mmproj "$MMPROJ")
  if [[ "$VISION_RESIDENT" == "1" ]]; then
    VISION_ARGS+=(--vision-resident)
  fi
else
  VISION_ARGS=(--no-vision)
  echo "[start_mg_server] WARNING: mmproj not found under $MODELS_DIR; starting text-only (image input disabled)." >&2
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

PREFILL_ARGS=()
if [[ "$PREFILL_MODE" == "fp16" ]]; then
  PREFILL_ARGS=(--prefill-fp16)
else
  PREFILL_ARGS=(--prefill-s8-coarse)
fi
if [[ -n "$S8_GROUP" ]]; then
  PREFILL_ARGS+=(--s8-group "$S8_GROUP")
fi
if [[ -n "$S8_MAGIC" ]]; then
  if [[ "$S8_MAGIC" == "1" ]]; then
    PREFILL_ARGS+=(--s8-magic)
  else
    PREFILL_ARGS+=(--no-s8-magic)
  fi
fi

ADAPTIVE_ARGS=()
if [[ "$ADAPTIVE_T" == "0" ]]; then
  ADAPTIVE_ARGS=(--no-adaptive-t)
fi

ARGS=(
  --model "$MODEL"
  "${DFLASH_ARGS[@]}"
  "${SUFFIX_ARGS[@]}"
  "${VISION_ARGS[@]}"
  --host "$HOST"
  --port "$PORT"
  --max-ctx "$MAX_CTX"
  --kv-mode "$KV_MODE"
  "${PREFILL_ARGS[@]}"
  "${ADAPTIVE_ARGS[@]}"
  "${SECURITY_ARGS[@]}"
  --default-max-tokens "$DEFAULT_MAX_TOKENS"
)

mkdir -p "$LOG_DIR"
cd "$REPO_ROOT"
: > "$LOG"
echo "[start_mg_server] launching host=$HOST port=$PORT kv=$KV_MODE max_ctx=$MAX_CTX log=$LOG"
nohup "$BIN" "${ARGS[@]}" >>"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" > "$PIDFILE"

for _ in $(seq 1 300); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "error: citrus_mg_server pid $PID exited during startup; log tail:" >&2
    tail -n 40 "$LOG" >&2 || true
    exit 1
  fi
  if http_ok "$HEALTH_URL"; then
    echo "[start_mg_server] ready: pid=$PID endpoint=http://${HEALTH_HOST}:${PORT}/v1 health=200"
    echo "[start_mg_server] log=$LOG"
    attach_dashboard "$PID"
    exit 0
  fi
  sleep 1
done

echo "error: timed out waiting for $HEALTH_URL (pid $PID still running?); log tail:" >&2
tail -n 40 "$LOG" >&2 || true
exit 1
