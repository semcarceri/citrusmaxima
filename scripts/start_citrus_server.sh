#!/usr/bin/env bash
# CitrusMaxima OpenAI-compatible server launcher.
# Usage: ./scripts/start_citrus_server.sh [q3k|exl3]
set -euo pipefail

MODE="${1:-q3k}"
ROOT="${CITRUS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
BIN="${CITRUS_BIN:-$ROOT/build/citrus_server}"
LOG_DIR="${CITRUS_LOG_DIR:-$ROOT/logs}"
LOG="$LOG_DIR/citrus_server_live.log"
PIDFILE="$LOG_DIR/citrus_server_live.pid"
HOST="${CITRUS_HOST:-0.0.0.0}"
PORT="${CITRUS_PORT:-8088}"
HEALTH_URL="http://127.0.0.1:${PORT}/health"

MODELS="${CITRUS_MODELS_DIR:-$ROOT/models}"
Q3K_DIR="$MODELS/gsq-rco-q3-k"
Q3K_MODEL="${CITRUS_Q3K_MODEL:-$Q3K_DIR/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf}"
Q3K_MMPROJ="${CITRUS_Q3K_MMPROJ:-$Q3K_DIR/mmproj-Qwen4-35B-A3B-BF16.gguf}"
EXL3_MODEL="${CITRUS_EXL3_MODEL:-$MODELS/qwen4-exl3-4.17bpw}"
TOKENIZER="${CITRUS_TOKENIZER:-$ROOT/bench/tiktoken.model}"
EXPERT_PROFILE="${CITRUS_EXPERT_PROFILE:-$ROOT/configs/expert_freq_balanced.bin}"
DFLASH2_DIR="${CITRUS_DFLASH2_DIR:-$MODELS/dflash2}"

SERVED_NAME="qwen4-35b-a3b"
case "$MODE" in
  q3k)
    MODEL_ARGS=(
      --model "$Q3K_MODEL"
      --mmproj "$Q3K_MMPROJ"
      --max-seq-len "${CITRUS_MAX_SEQ_LEN:-262144}"
    )
    ;;
  exl3)
    MODEL_ARGS=(
      --model "$EXL3_MODEL"
      --max-seq-len "${CITRUS_MAX_SEQ_LEN:-131072}"
    )
    SERVED_NAME="qwen4-35b-a3b-exl3"
    ;;
  *)
    echo "usage: $0 [q3k|exl3]" >&2
    exit 2
    ;;
esac

if [[ ! -x "$BIN" ]]; then
  echo "error: citrus_server binary not executable: $BIN" >&2
  echo "Build it first with ./scripts/build.sh" >&2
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
if [[ "$MODE" == "q3k" ]]; then
  for req in "$Q3K_MODEL" "$Q3K_MMPROJ"; do
    if [[ ! -f "$req" ]]; then
      echo "error: required Q3_K model file missing: $req" >&2
      echo "Run ./scripts/download_models.sh q3k first." >&2
      exit 1
    fi
  done
else
  if [[ ! -d "$EXL3_MODEL" ]]; then
    echo "error: EXL3 model directory missing: $EXL3_MODEL" >&2
    echo "Run ./scripts/download_models.sh exl3 first." >&2
    exit 1
  fi
fi
if [[ ! -d "$DFLASH2_DIR" ]]; then
  echo "error: DFlash2 drafter directory missing: $DFLASH2_DIR" >&2
  echo "Run ./scripts/download_models.sh dflash2 first, or set CITRUS_DFLASH2_DIR." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"

# Stop any previous CitrusMaxima server on the port.
stop_existing_on_port() {
  local pids=() line pid cmd
  while IFS= read -r line; do
    for pid in $(grep -oE 'pid=[0-9]+' <<<"$line" | cut -d= -f2 | sort -u); do
      pids+=("$pid")
    done
  done < <(ss -H -tlnp "sport = :${PORT}" 2>/dev/null || true)
  if ((${#pids[@]} == 0)); then return 0; fi
  local to_stop=()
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
    local alive=0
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
  for _ in $(seq 1 20); do
    if [[ -z "$(ss -H -tln "sport = :${PORT}" 2>/dev/null || true)" ]]; then break; fi
    sleep 0.25
  done
  if [[ -n "$(ss -H -tln "sport = :${PORT}" 2>/dev/null || true)" ]]; then
    echo "error: port $PORT still busy after stopping previous server" >&2
    exit 1
  fi
}
stop_existing_on_port

# Elastic KV is on by default in this build. Prefer the CLI flag if present;
# otherwise use the environment switch.
ELASTIC_ARGS=()
if "$BIN" --elastic-kv 1 --help >/dev/null 2>&1; then
  ELASTIC_ARGS=(--elastic-kv 1)
else
  export Q4_ELASTIC_KV=1
fi

ARGS=(
  --host "$HOST"
  --port "$PORT"
  "${MODEL_ARGS[@]}"
  --tokenizer "$TOKENIZER"
  --expert-profile "$EXPERT_PROFILE"
  --hybrid-mode int8
  --kv-mode k6v4rot
  --cuda-graph
  --dflash2-dir "$DFLASH2_DIR"
  --drafter dflash2+suffix
  --dynamic-hot 0
  --chunk 2048
  "${ELASTIC_ARGS[@]}"
  --prefix-anchors 4
  --served-model-name "$SERVED_NAME"
)

echo "[start_citrus_server] launching mode=$MODE host=$HOST port=$PORT log=$LOG"
nohup "$BIN" "${ARGS[@]}" >"$LOG" 2>&1 </dev/null &
PID=$!
echo "$PID" >"$PIDFILE"

for _ in $(seq 1 480); do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "error: citrus_server pid $PID exited during startup; log tail:" >&2
    tail -n 40 "$LOG" >&2 || true
    exit 1
  fi
  if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
    echo "[start_citrus_server] ready: pid=$PID endpoint=http://${HOST}:${PORT}/v1 health=200"
    echo "[start_citrus_server] log=$LOG"
    exit 0
  fi
  sleep 0.5
done

echo "error: timed out waiting for $HEALTH_URL (pid $PID still running?); log tail:" >&2
tail -n 40 "$LOG" >&2 || true
exit 1
