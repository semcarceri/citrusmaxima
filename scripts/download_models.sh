#!/usr/bin/env bash
# Download Qwen4-35B-A3B model files for CitrusMaxima.
# Usage: ./scripts/download_models.sh [q3k|exl3|dflash2|all]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-q3k}"
MODELS="${CITRUS_MODELS_DIR:-$ROOT/models}"

if command -v hf >/dev/null 2>&1; then
  HF=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF=(huggingface-cli download)
else
  echo "error: Hugging Face CLI not found." >&2
  echo "Install it with: pip install -U 'huggingface_hub[cli]'" >&2
  exit 1
fi

Q3K_REPO="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
Q3K_DIR="$MODELS/gsq-rco-q3-k"
EXL3_REPO="turboderp/Qwen4-35B-A3B-exl3"
EXL3_REV="4.17bpw_h5_ng8"
EXL3_DIR="$MODELS/qwen4-exl3-4.17bpw"
DFLASH_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH_DIR="$MODELS/dflash2"

download_q3k() {
  echo "==> Downloading Qwen4-35B-A3B GSQ-RCO Q3_K to $Q3K_DIR"
  mkdir -p "$Q3K_DIR"
  "${HF[@]}" "$Q3K_REPO" \
    Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf \
    mmproj-Qwen4-35B-A3B-BF16.gguf \
    --local-dir "$Q3K_DIR"
  "${HF[@]}" "$Q3K_REPO" \
    ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
    --local-dir "$Q3K_DIR"
  ln -sfn "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" \
    "$Q3K_DIR/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf"
  echo "==> Q3_K ready: $Q3K_DIR"
}

download_exl3() {
  echo "==> Downloading Qwen4-35B-A3B EXL3 4.17bpw to $EXL3_DIR"
  mkdir -p "$EXL3_DIR"
  "${HF[@]}" "$EXL3_REPO" --revision "$EXL3_REV" --local-dir "$EXL3_DIR"
  echo "==> EXL3 ready: $EXL3_DIR"
}

download_dflash2() {
  echo "==> Downloading Qwen4-35B-A3B DFlash2 drafter to $DFLASH_DIR"
  mkdir -p "$DFLASH_DIR"
  "${HF[@]}" "$DFLASH_REPO" --local-dir "$DFLASH_DIR"
  echo "==> DFlash2 ready: $DFLASH_DIR"
}

case "$MODE" in
  q3k) download_q3k ;;
  exl3) download_exl3 ;;
  dflash2) download_dflash2 ;;
  all)
    download_q3k
    download_exl3
    download_dflash2
    ;;
  *)
    echo "usage: $0 [q3k|exl3|dflash2|all]" >&2
    exit 2
    ;;
esac
