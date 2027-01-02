#!/usr/bin/env bash
# CitrusMaxima OpenAI-compatible server launcher (Mistral 5 Nano / NemoChonk).
# Portable: resolves the repository from this script; defaults to loopback only.
set -euo pipefail

REPO_ROOT="${CITRUS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MODELS_DIR="${CITRUS_MODELS_DIR:-$REPO_ROOT/models}"
BUILD_DIR="${CITRUS_BUILD_DIR:-$REPO_ROOT/build}"
LOG_DIR="${CITRUS_LOG_DIR:-$REPO_ROOT/logs}"
HOST="${M5_HOST:-${CITRUS_HOST:-127.0.0.1}}"
PORT="${M5_PORT:-${CITRUS_PORT:-8080}}"
QUANT="${M5_QUANT:-iq3s}"
KV_MODE="${M5_KV_MODE:-k8v4rot}"
NO_DASHBOARD="${CITRUS_NO_DASHBOARD:-0}"
API_KEY="${M5_API_KEY:-}"
IMAGE_ROOT="${M5_IMAGE_ROOT:-${CITRUS_IMAGE_ROOT:-}}"
CORS_ORIGIN="${CITRUS_CORS_ORIGIN:-}"
ALLOW_HOSTS=()

usage() {
  cat <<EOF
Usage: $0 [options]

Launch the CitrusMaxima OpenAI-compatible server for Mistral 5 Nano
(NemoChonk-Nano-95B-A7B-Preview, GSQ-RCO IQ3_S / IQ3_XXS). Served model id:
nemochonk.

Options:
  --models-dir DIR   Model directory (default: \$CITRUS_MODELS_DIR or <repo>/models)
  --build-dir DIR    Build directory (default: \$CITRUS_BUILD_DIR or <repo>/build)
  --quant NAME       iq3s (alias: iq3_s) or iq3xxs (alias: iq3_xxs)
                     (default: \$M5_QUANT or iq3s)
  --host HOST        Listen address (default: 127.0.0.1; use 0.0.0.0 for LAN)
  --port PORT        Listen port (default: 8080)
  --api-key KEY      Require Authorization: Bearer KEY for /v1/*
  --image-root DIR   Allow local image paths strictly inside DIR (default: off)
  --cors-origin ORIG Opt-in CORS origin (or '*' wildcard; default: no CORS)
  --allow-host HOST  Extra allowed HTTP Host header (repeatable)
  --no-dashboard     Do not attach tools/citrus_monitor.py on a TTY
  -h, --help         Show this help and exit

Environment:
  M5_QUANT=iq3s|iq3xxs, M5_MODEL, M5_SIDECAR, M5_MTP, M5_MMPROJ,
  M5_HOST, M5_PORT, M5_MAX_CTX (default 204800), M5_BATCH_PREFILL_MAX
  (default 256), M5_GPU_SUFFIX_MAX (default 64), M5_API_KEY,
  M5_IMAGE_ROOT / CITRUS_IMAGE_ROOT, CITRUS_CORS_ORIGIN,
  M5_OMP_NUM_THREADS (default 8), M5_HOST_POOL (default 0),
  M5_HOST_SPIN_US (default 0), M5_HOST_PIN (default 1),
  M5_TWO_STREAM (default 1), M5_KV_MODE (default k8v4rot;
  fp32|fp16|k8v4rot), CITRUS_MODELS_DIR, CITRUS_BUILD_DIR,
  CITRUS_HOST, CITRUS_PORT, CITRUS_LOG_DIR, CITRUS_NO_DASHBOARD=1

Notes:
  * Model files live under <models>/nemochonk-iq3s/ and
    <models>/nemochonk-iq3xxs/. Shared MTP and Pixtral mmproj files are
    auto-discovered in the quant directory, the nemochonk-iq3s directory, or
    anywhere under <models>/.
  * If the Pixtral mmproj is missing, the server starts text-only with a
    warning. If the MTP drafter is missing, it starts with --drafter none.
  * If the host-down sidecar is missing, it starts with --no-sidecar and a
    warning; generate the sidecar with m5_host_down_sidecar for best speed.
  * The default bind is 127.0.0.1. Binding a non-loopback host requires an
    explicit M5_API_KEY (sent by clients as "Authorization: Bearer <key>").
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
    --quant)
      need_value "$@"
      QUANT="$2"
      shift 2
      ;;
    --quant=*)
      QUANT="${1#*=}"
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

abspath() {
  local p="$1"
  if [[ "$p" = /* ]]; then printf '%s\n' "$p"; else printf '%s\n' "$PWD/$p"; fi
}
MODELS_DIR="$(abspath "$MODELS_DIR")"
BUILD_DIR="$(abspath "$BUILD_DIR")"
LOG_DIR="$(abspath "$LOG_DIR")"
BIN="$(abspath "${M5_BIN:-${CITRUS_BIN:-$BUILD_DIR/citrus_m5_server}}")"
PIDFILE="${M5_PIDFILE:-$LOG_DIR/m5_server.pid}"
LOG="${M5_LOG:-$LOG_DIR/m5_server.log}"

QUANT_LC="$(printf '%s' "$QUANT" | tr '[:upper:]' '[:lower:]' | tr -d '_-')"
case "$QUANT_LC" in
  iq3s)
    QUANT_TAG="IQ3_S"
    QUANT_SUBDIR="nemochonk-iq3s"
    DOWNLOAD_MODE="m5-iq3s"
    ;;
  iq3xxs)
    QUANT_TAG="IQ3_XXS"
    QUANT_SUBDIR="nemochonk-iq3xxs"
    DOWNLOAD_MODE="m5-iq3xxs"
    ;;
  *)
    echo "error: unsupported M5_QUANT='$QUANT' (use iq3s/iq3_s or iq3xxs/iq3_xxs)" >&2
    exit 2
    ;;
esac
QUANT_DIR="$MODELS_DIR/$QUANT_SUBDIR"

MODEL="${M5_MODEL:-$QUANT_DIR/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${QUANT_TAG}.gguf}"
SIDECAR="${M5_SIDECAR:-$QUANT_DIR/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${QUANT_TAG}.down_sidecar.bin}"
MTP_NAME="mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MMPROJ_Q8="mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
MMPROJ_BF16="mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"

MAX_CTX="${M5_MAX_CTX:-204800}"
BATCH_PREFILL_MAX="${M5_BATCH_PREFILL_MAX:-256}"
GPU_SUFFIX_MAX="${M5_GPU_SUFFIX_MAX:-64}"
OMP_NUM_THREADS="${M5_OMP_NUM_THREADS:-8}"
HOST_POOL="${M5_HOST_POOL:-0}"
HOST_SPIN_US="${M5_HOST_SPIN_US:-0}"
HOST_PIN="${M5_HOST_PIN:-1}"
TWO_STREAM="${M5_TWO_STREAM:-1}"
DRAFT_TOKENS="${M5_DRAFT_TOKENS:-3}"
DRAFT_P_MIN="${M5_DRAFT_P_MIN:-0.5}"
DEFAULT_MAX_TOKENS="${M5_DEFAULT_MAX_TOKENS:-16384}"

CURL="$(command -v curl 2>/dev/null || true)"
PYTHON="$(command -v python3 2>/dev/null || true)"
if [[ -z "$CURL" && -z "$PYTHON" ]]; then
  echo "error: health checks require curl or python3; install one and retry." >&2
  exit 1
fi

if [[ ! -x "$BIN" ]]; then
  echo "error: citrus_m5_server binary not executable: $BIN" >&2
  echo "Build it first with ./scripts/build.sh (or pass --build-dir DIR / set CITRUS_BUILD_DIR)." >&2
  exit 1
fi
if [[ ! -f "$MODEL" ]]; then
  echo "error: M5 model file missing: $MODEL" >&2
  echo "Run ./scripts/download_models.sh $DOWNLOAD_MODE m5-extras first, or set M5_MODEL." >&2
  exit 1
fi

# Resolve the shared MTP drafter: explicit override, then quant dir, then
# shared iq3s dir, then any match under the models directory.
MTP=""
if [[ -n "${M5_MTP:-}" ]]; then
  if [[ -f "$M5_MTP" ]]; then
    MTP="$M5_MTP"
  else
    echo "[start_m5_server] WARNING: M5_MTP not found: $M5_MTP" >&2
  fi
fi
if [[ -z "$MTP" ]]; then
  for candidate in \
    "$QUANT_DIR/$MTP_NAME" \
    "$MODELS_DIR/nemochonk-iq3s/$MTP_NAME" \
    "$MODELS_DIR/nemochonk-common/$MTP_NAME"; do
    if [[ -f "$candidate" ]]; then
      MTP="$candidate"
      break
    fi
  done
fi
if [[ -z "$MTP" ]]; then
  MTP="$(find "$MODELS_DIR" -maxdepth 3 -type f -name "$MTP_NAME" 2>/dev/null | sort | head -n 1 || true)"
fi

# Resolve the Pixtral vision projector (Q8_0 preferred, then BF16).
MMPROJ=""
if [[ -n "${M5_MMPROJ:-}" ]]; then
  if [[ -f "$M5_MMPROJ" ]]; then
    MMPROJ="$M5_MMPROJ"
  else
    echo "[start_m5_server] WARNING: M5_MMPROJ not found: $M5_MMPROJ" >&2
  fi
fi
if [[ -z "$MMPROJ" ]]; then
  for candidate in \
    "$QUANT_DIR/$MMPROJ_Q8" \
    "$MODELS_DIR/nemochonk-iq3s/$MMPROJ_Q8" \
    "$MODELS_DIR/nemochonk-common/$MMPROJ_Q8" \
    "$QUANT_DIR/$MMPROJ_BF16" \
    "$MODELS_DIR/nemochonk-iq3s/$MMPROJ_BF16" \
    "$MODELS_DIR/nemochonk-common/$MMPROJ_BF16"; do
    if [[ -f "$candidate" ]]; then
      MMPROJ="$candidate"
      break
    fi
  done
fi
if [[ -z "$MMPROJ" ]]; then
  MMPROJ="$(find "$MODELS_DIR" -maxdepth 3 -type f \( -name "$MMPROJ_Q8" -o -name "$MMPROJ_BF16" \) 2>/dev/null | sort | head -n 1 || true)"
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
    echo "Set M5_API_KEY=<secret> (clients send 'Authorization: Bearer <secret>'), or bind 127.0.0.1." >&2
    exit 1
  fi
  echo "[start_m5_server] WARNING: binding $HOST (LAN-visible) with API key authentication enabled." >&2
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
    echo "[start_m5_server] dashboard disabled (--no-dashboard / CITRUS_NO_DASHBOARD=1)"
    return 0
  fi
  if [[ ! -t 0 || ! -t 1 ]]; then
    echo "[start_m5_server] non-interactive session; dashboard skipped (server running on :$PORT)"
    return 0
  fi
  if [[ ! -f "$REPO_ROOT/tools/citrus_monitor.py" || -z "$PYTHON" ]]; then
    echo "[start_m5_server] dashboard unavailable (python3 or tools/citrus_monitor.py missing)"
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
    if [[ -z "$RUN_CMD" || "$RUN_CMD" == *citrus_m5_server* ]]; then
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
      RUN_QUANT_TAG="unknown"
      case "$RUN_MODEL" in
        *IQ3_XXS*|*iq3_xxs*|*iq3xxs*) RUN_QUANT_TAG="IQ3_XXS" ;;
        *IQ3_S*|*iq3_s*|*iq3s*) RUN_QUANT_TAG="IQ3_S" ;;
      esac
      RUN_MODEL_ABS="$RUN_MODEL"
      if [[ -n "$RUN_MODEL" ]]; then
        RUN_MODEL_ABS="$(readlink -f "$RUN_MODEL" 2>/dev/null || printf '%s' "$RUN_MODEL")"
      fi
      REQ_MODEL_ABS="$(readlink -f "$MODEL" 2>/dev/null || printf '%s' "$MODEL")"
      if [[ -n "$RUN_MODEL" && "$RUN_MODEL_ABS" != "$REQ_MODEL_ABS" ]]; then
        echo "error: CitrusMaxima M5 server already running with a different quant/model (PID $RUN_PID)." >&2
        echo "  running:   quant=$RUN_QUANT_TAG port=${RUN_PORT:-unknown} model=$RUN_MODEL" >&2
        echo "  requested: quant=$QUANT_TAG port=$PORT model=$MODEL" >&2
        echo "  Run ./scripts/stop_m5_server.sh first, then retry." >&2
        exit 1
      fi
      if [[ -n "$RUN_PORT" && "$RUN_PORT" != "$PORT" ]]; then
        echo "error: CitrusMaxima M5 server already running on a different port (PID $RUN_PID)." >&2
        echo "  running:   quant=$RUN_QUANT_TAG port=$RUN_PORT model=${RUN_MODEL:-unknown}" >&2
        echo "  requested: quant=$QUANT_TAG port=$PORT model=$MODEL" >&2
        echo "  Run ./scripts/stop_m5_server.sh first, then retry." >&2
        exit 1
      fi
      echo "[start_m5_server] M5 server already running (PID $RUN_PID, quant=$RUN_QUANT_TAG, port=${RUN_PORT:-$PORT})"
      attach_dashboard "$RUN_PID"
      exit 0
    fi
    echo "error: pidfile $PIDFILE points to a non-citrus_m5_server process (PID $RUN_PID)" >&2
    exit 1
  fi
fi

MTP_ARGS=()
if [[ -n "$MTP" && -f "$MTP" ]]; then
  MTP_ARGS=(--mtp-model "$MTP" --drafter mtp --draft-tokens "$DRAFT_TOKENS" --draft-p-min "$DRAFT_P_MIN")
else
  echo "[start_m5_server] WARNING: MTP drafter not found (expected $MTP_NAME under $MODELS_DIR); starting with --drafter none." >&2
  echo "  Download it with ./scripts/download_models.sh m5-extras, or set M5_MTP." >&2
  MTP_ARGS=(--drafter none)
fi

SIDECAR_ARGS=()
if [[ -f "$SIDECAR" ]]; then
  SIDECAR_ARGS=(--host-down-sidecar "$SIDECAR")
else
  echo "[start_m5_server] WARNING: host-down sidecar not found: $SIDECAR" >&2
  echo "  Starting with --no-sidecar (slower host-offload). Generate it after building with:" >&2
  echo "  <build>/m5_host_down_sidecar \"$MODEL\" \"$SIDECAR\" --threads 8 --verify" >&2
  SIDECAR_ARGS=(--no-sidecar)
fi

VISION_ARGS=()
if [[ -n "$MMPROJ" && -f "$MMPROJ" ]]; then
  VISION_ARGS=(--mmproj "$MMPROJ")
else
  echo "[start_m5_server] WARNING: Pixtral vision mmproj not found under $MODELS_DIR; starting text-only (image input disabled)." >&2
  echo "  Download it with ./scripts/download_models.sh m5-extras, or set M5_MMPROJ." >&2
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
  --model "$MODEL"
  "${MTP_ARGS[@]}"
  "${SIDECAR_ARGS[@]}"
  "${VISION_ARGS[@]}"
  --host "$HOST"
  --port "$PORT"
  --max-ctx "$MAX_CTX"
  --kv-mode "$KV_MODE"
  --batch-prefill-max "$BATCH_PREFILL_MAX"
  --gpu-suffix-max "$GPU_SUFFIX_MAX"
  "${SECURITY_ARGS[@]}"
  --default-max-tokens "$DEFAULT_MAX_TOKENS"
)

mkdir -p "$LOG_DIR"
cd "$REPO_ROOT"
: > "$LOG"
echo "[start_m5_server] launching quant=$QUANT_TAG host=$HOST port=$PORT log=$LOG"
nohup env \
  OMP_NUM_THREADS="$OMP_NUM_THREADS" \
  M5_HOST_POOL="$HOST_POOL" \
  M5_HOST_SPIN_US="$HOST_SPIN_US" \
  M5_HOST_PIN="$HOST_PIN" \
  M5_TWO_STREAM="$TWO_STREAM" \
  "$BIN" "${ARGS[@]}" >>"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" > "$PIDFILE"

for _ in $(seq 1 180); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "error: citrus_m5_server pid $PID exited during startup; log tail:" >&2
    tail -n 40 "$LOG" >&2 || true
    exit 1
  fi
  if http_ok "$HEALTH_URL"; then
    echo "[start_m5_server] ready: pid=$PID endpoint=http://${HEALTH_HOST}:${PORT}/v1 health=200"
    echo "[start_m5_server] log=$LOG"
    attach_dashboard "$PID"
    exit 0
  fi
  sleep 1
done

echo "error: timed out waiting for $HEALTH_URL (pid $PID still running?); log tail:" >&2
tail -n 40 "$LOG" >&2 || true
exit 1
