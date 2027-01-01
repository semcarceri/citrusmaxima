#!/usr/bin/env bash
# Stop the CitrusMaxima Mistral 5 Nano (NemoChonk) server started by
# scripts/start_m5_server.sh.
set -euo pipefail

REPO_ROOT="${CITRUS_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG_DIR="${CITRUS_LOG_DIR:-$REPO_ROOT/logs}"
PIDFILE="${M5_PIDFILE:-$LOG_DIR/m5_server.pid}"
PORT=""

usage() {
  cat <<EOF
Usage: $0 [options]

Stop a running citrus_m5_server started by scripts/start_m5_server.sh.

Options:
  --pidfile FILE   PID file path (default: \$M5_PIDFILE or <repo>/logs/m5_server.pid)
  --port PORT      If the PID file is missing/stale, find a citrus_m5_server
                   process listening on this TCP port (requires 'ss')
  -h, --help       Show this help and exit

Environment:
  CITRUS_LOG_DIR, M5_PIDFILE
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
    --pidfile)
      need_value "$@"
      PIDFILE="$2"
      shift 2
      ;;
    --pidfile=*)
      PIDFILE="${1#*=}"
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
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

if [[ -n "$PORT" ]] && { [[ ! "$PORT" =~ ^[0-9]+$ ]] || ((PORT < 1 || PORT > 65535)); }; then
  echo "error: invalid --port '$PORT'" >&2
  exit 2
fi

pids_on_port() {
  local port="$1" line pid cmd
  while IFS= read -r line; do
    for pid in $(grep -oE 'pid=[0-9]+' <<<"$line" | cut -d= -f2 | sort -u || true); do
      cmd="$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)"
      if [[ "$cmd" == *citrus_m5_server* ]]; then
        printf '%s\n' "$pid"
      fi
    done
  done < <(ss -H -tlnp "sport = :$port" 2>/dev/null || true)
}

declare -a TARGET_PIDS=()
if [[ -f "$PIDFILE" ]]; then
  PID="$(cat "$PIDFILE" 2>/dev/null || true)"
  if [[ -n "$PID" ]] && kill -0 "$PID" 2>/dev/null; then
    CMD="$(tr '\0' ' ' < "/proc/$PID/cmdline" 2>/dev/null || true)"
    if [[ -n "$CMD" && "$CMD" != *citrus_m5_server* ]]; then
      echo "error: pidfile $PIDFILE points to a non-citrus_m5_server process (PID $PID: $CMD)" >&2
      exit 1
    fi
    TARGET_PIDS+=("$PID")
  fi
fi

if ((${#TARGET_PIDS[@]} == 0)) && [[ -n "$PORT" ]]; then
  if ! command -v ss >/dev/null 2>&1; then
    echo "error: --port fallback requires 'ss' (iproute2); install it or pass --pidfile." >&2
    exit 1
  fi
  while IFS= read -r pid; do
    [[ -n "$pid" ]] && TARGET_PIDS+=("$pid")
  done < <(pids_on_port "$PORT")
fi

if ((${#TARGET_PIDS[@]} == 0)); then
  echo "M5 server not running"
  if [[ -f "$PIDFILE" ]]; then rm -f "$PIDFILE"; fi
  exit 0
fi

# If both pidfile and port resolved the same process, deduplicate.
mapfile -t TARGET_PIDS < <(printf '%s\n' "${TARGET_PIDS[@]}" | sort -u)

echo "[stop_m5_server] stopping citrus_m5_server (pid ${TARGET_PIDS[*]})"
kill -TERM "${TARGET_PIDS[@]}" 2>/dev/null || true
for _ in $(seq 1 30); do
  alive=0
  for pid in "${TARGET_PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then alive=1; fi
  done
  if ((alive == 0)); then
    if [[ -f "$PIDFILE" ]]; then rm -f "$PIDFILE"; fi
    echo "M5 server stopped (PID ${TARGET_PIDS[*]})"
    exit 0
  fi
  sleep 0.5
done

for pid in "${TARGET_PIDS[@]}"; do
  if kill -0 "$pid" 2>/dev/null; then
    echo "[stop_m5_server] pid $pid still alive after TERM; sending KILL"
    kill -KILL "$pid" 2>/dev/null || true
  fi
done
sleep 1
if [[ -f "$PIDFILE" ]]; then rm -f "$PIDFILE"; fi
echo "M5 server killed (PID ${TARGET_PIDS[*]})"
