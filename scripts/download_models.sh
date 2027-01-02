#!/usr/bin/env bash
# Download model files for CitrusMaxima (Qwen4-35B-A3B, Mistral 5 Nano /
# NemoChonk-Nano-95B-A7B-Preview, and Muse Glimmer 1.5 30B).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${CITRUS_MODELS_DIR:-$ROOT/models}"
MODES=()

usage() {
  cat <<EOF
Usage: $0 [options] [MODE ...]

Download model weights, vision projectors and drafters for CitrusMaxima.
If no MODE is given, defaults to q3k (the Qwen4 Q3_K bundle).

Modes:
  qwen4-q3k   (alias: q3k)
      Qwen4-35B-A3B GSQ-RCO Q3_K (2 shards incl. n-gram symlink),
      Qwen4 BF16 vision mmproj, and DFlash2 drafter.
  qwen4-exl3  (alias: exl3)
      Qwen4-35B-A3B EXL3 4.17bpw snapshot (native vision + MTP weights),
      DFlash2 drafter, and the shared Qwen4 BF16 vision mmproj.
  dflash2
      Qwen4-35B-A3B DFlash2 drafter only.
  m5-iq3s
      NemoChonk-Nano-95B-A7B-Preview GSQ-RCO IQ3_S GGUF and Pixtral Q8_0
      vision mmproj.
  m5-iq3xxs
      NemoChonk-Nano-95B-A7B-Preview GSQ-RCO IQ3_XXS GGUF and Pixtral Q8_0
      vision mmproj.
  m5-extras
      Shared M5 MTP MXFP4 drafter and Pixtral Q8_0 vision mmproj; also
      generates the optional host-down sidecar for any downloaded M5 GGUF
      when the m5_host_down_sidecar generator has been built.
  mg
      Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS GGUF and its Q4_K DFlash-2
      drafter (graduated v1.1; served model id muse-glimmer-1.5-30b).
  mg-vision
      Muse-Glimmer-1.5-30B Q8_0 vision mmproj (dynamic 0 MiB-idle streaming;
      optional, pass --no-vision to run text-only).
  all
      Everything above, once.

Options:
  --models-dir DIR   Model output directory (default: \$CITRUS_MODELS_DIR or
                     <repo>/models)
  --list             Print exact repositories, filenames, sizes and SHA-256
                     checksums, then exit (no network access)
  -h, --help         Show this help and exit

Environment:
  CITRUS_MODELS_DIR, CITRUS_BUILD_DIR (default: <repo>/build),
  CITRUS_FORCE_DOWNLOAD=1, CITRUS_SKIP_SIDECAR=1,
  CITRUS_SIDECAR_THREADS (default: 8)

Notes:
  * Files are downloaded with the Hugging Face CLI (hf or huggingface-cli).
    On Ubuntu 24.04 system pip is PEP 668-managed (externally-managed-environment);
    install the CLI in a virtual environment or with pipx:
      python3 -m venv .venv && . .venv/bin/activate
      pip install -U "huggingface_hub[cli]"
      # or: pipx install "huggingface_hub[cli]"
    Optional: HF_TOKEN for authenticated/rate-limited access, HF_ENDPOINT for
    a mirror. Without the CLI you can use curl -L as a fallback:
      curl -L -o <dest> https://huggingface.co/<repo>/resolve/main/<file>
    (add -H "Authorization: Bearer <HF_TOKEN>" when using a token).
  * Build first (./scripts/build.sh) before downloading Mistral 5 models so
    build/m5_host_down_sidecar exists and the host-down sidecar is generated
    automatically (~24-26 GB on disk, ~45 s on the reference 8-core CPU).
  * Q3_K shard 2 is a symlink to ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf, created
    automatically inside models/gsq-rco-q3-k/.
  * M5 shared extras (MTP + Pixtral mmproj) live in models/nemochonk-iq3s/;
    start_m5_server.sh auto-discovers them for both IQ3_S and IQ3_XXS.
  * Muse Glimmer 1.5 files live in
    models/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs/; start_mg_server.sh
    auto-discovers the DFlash-2 drafter and optional Q8_0 vision mmproj.
  * The host-down sidecar (*.down_sidecar.bin) is generated locally from the
    quantized GGUF (it is not hosted on Hugging Face). If the generator is
    missing, start_m5_server.sh falls back to --no-sidecar with a warning.
EOF
}

list_models() {
  cat <<'EOF'
Repositories and exact files (sizes in bytes; SHA-256 from Hugging Face LFS):

[qwen4-q3k] ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
  Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf  16614736160  sha256 9dfb9b4696d471f16497e8053fd209550858f3dd64ebee7e2572a6e76cfc54f5
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf             21760487616  sha256 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
  mmproj-Qwen4-35B-A3B-BF16.gguf                     902822048  sha256 93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a
  local symlink: Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf -> ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf

[qwen4-exl3] turboderp/Qwen4-35B-A3B-exl3 @ revision 4.17bpw_h5_ng8
  Full snapshot (model shards, ngram_embedding.safetensors, mtp4.safetensors,
  tokenizer files, native model.visual.* vision weights); ~41 GB.
  Shared Qwen4 BF16 mmproj is also fetched from ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF.

[dflash2] RadixArk/Qwen4-35B-A3B-Dflash2
  config.json                                      2072 (regular git blob)
  model.safetensors                            790326352  sha256 50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d

[m5-iq3s / m5-iq3xxs / m5-extras]
ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF
  NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf     39965122144  sha256 39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409
  NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf   37009231456  sha256 2cf406d8e2e4d1ac09012c77a5e47a0933ff91d2a80b174dffa053b067285276
  mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf          3530486464  sha256 4942af977da20f2b75220d138f9bbbf43196831cc9ce42111c9b803b9dc879fd
  mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf        1827190720  sha256 fb2f2b7bd583683da7ed12e3db68cc5c8ce62071a074860758d26be878e9beac
  mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf        3375478720  sha256 73afb1538d1e1d8a46d317aab9096f86b02ca5f00cb0146cf77f840000cd74cf  (optional, not downloaded by default)

[mg / mg-vision] ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF
  Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf              12627774976  (sha256 not recorded locally; hf CLI verifies LFS objects)
  dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf                   1883988992  (sha256 not recorded locally; hf CLI verifies LFS objects)
  mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf                   2055298080  sha256 8934867026bc5c3a34ae42a2fc56b122c30c4e3e8c6724c3ec5ab598371dc107

M5 host-down sidecar (not hosted; generated locally from each GGUF by the
m5_host_down_sidecar tool built by ./scripts/build.sh; ~24-26 GB on disk,
~45 s on the reference 8-core CPU; build first, then run the downloader):
  models/nemochonk-iq3s/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.down_sidecar.bin
  models/nemochonk-iq3xxs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.down_sidecar.bin

Checksum notes:
  * hf/huggingface-cli verifies LFS objects during download; SHA-256 values
    above can be checked manually with sha256sum, e.g.:
      sha256sum models/gsq-rco-q3-k/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf
  * File sizes are checked for skip/overwrite decisions in this script;
    existing files are only skipped when their byte size matches exactly.
  * Model licenses are documented in THIRD_PARTY_NOTICES.md.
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
    --list)
      list_models
      exit 0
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
    q3k|qwen4-q3k|exl3|qwen4-exl3|dflash2|m5-iq3s|m5-iq3xxs|m5-extras|mg|mg-vision|all)
      MODES+=("$1")
      shift
      ;;
    *)
      echo "error: unknown argument/mode: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done
if ((${#MODES[@]} == 0)); then
  MODES=(q3k)
fi

if command -v hf >/dev/null 2>&1; then
  HF=(hf download)
elif command -v huggingface-cli >/dev/null 2>&1; then
  HF=(huggingface-cli download)
else
  echo "error: Hugging Face CLI not found (hf or huggingface-cli)." >&2
  echo "On Ubuntu 24.04 system pip is PEP 668-managed; install in a venv or with pipx:" >&2
  echo "  python3 -m venv .venv && . .venv/bin/activate" >&2
  echo "  pip install -U 'huggingface_hub[cli]'" >&2
  echo "  # or: pipx install 'huggingface_hub[cli]'" >&2
  echo "Fallback without the CLI:" >&2
  echo "  curl -L -o <dest> https://huggingface.co/<repo>/resolve/main/<file>" >&2
  exit 1
fi

abspath() {
  local p="$1"
  if [[ "$p" = /* ]]; then printf '%s\n' "$p"; else printf '%s\n' "$PWD/$p"; fi
}
MODELS_DIR="$(abspath "$MODELS_DIR")"
BUILD_DIR="$(abspath "${CITRUS_BUILD_DIR:-$ROOT/build}")"

Q3K_REPO="ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF"
Q3K_DIR="$MODELS_DIR/gsq-rco-q3-k"
EXL3_REPO="turboderp/Qwen4-35B-A3B-exl3"
EXL3_REV="4.17bpw_h5_ng8"
EXL3_DIR="$MODELS_DIR/qwen4-exl3-4.17bpw"
DFLASH_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
DFLASH_DIR="$MODELS_DIR/dflash2"
M5_REPO="ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF"
M5_IQ3S_DIR="$MODELS_DIR/nemochonk-iq3s"
M5_IQ3XXS_DIR="$MODELS_DIR/nemochonk-iq3xxs"
M5_EXTRAS_DIR="$M5_IQ3S_DIR"
M5_MMPROJ_FILE="mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
M5_MTP_FILE="mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf"
MG_REPO="ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF"
MG_DIR="$MODELS_DIR/muse-glimmer-1.5-30b-gsq-rco-iq3-xxs"
MG_MODEL_FILE="Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
MG_DFLASH_FILE="dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf"
MG_MMPROJ_FILE="mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf"

have_exact_file() {
  local path="$1" expected="$2" actual
  [[ -f "$path" ]] || return 1
  [[ "${CITRUS_FORCE_DOWNLOAD:-0}" == "1" ]] && return 1
  actual="$(stat -c%s "$path" 2>/dev/null || echo -1)"
  [[ "$actual" == "$expected" ]]
}

download_q3k_core() {
  mkdir -p "$Q3K_DIR"
  local shard1="$Q3K_DIR/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf"
  local ngram_rel="ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
  local ngram="$Q3K_DIR/$ngram_rel"
  local need=()
  have_exact_file "$shard1" 16614736160 || need+=(Qwen4-35B-A3B-GSQ-RCO-Q3_K-00001-of-00002.gguf)
  have_exact_file "$ngram" 21760487616 || need+=("$ngram_rel")
  if ((${#need[@]} > 0)); then
    echo "==> Downloading Qwen4-35B-A3B GSQ-RCO Q3_K to $Q3K_DIR"
    "${HF[@]}" "$Q3K_REPO" "${need[@]}" --local-dir "$Q3K_DIR"
  else
    echo "==> Qwen4 GSQ-RCO Q3_K files already present: $Q3K_DIR"
  fi
  ln -sfn "$ngram_rel" "$Q3K_DIR/Qwen4-35B-A3B-GSQ-RCO-Q3_K-00002-of-00002.gguf"
  echo "==> Q3_K ready: $Q3K_DIR"
}

download_qwen4_mmproj() {
  mkdir -p "$Q3K_DIR"
  local mm="$Q3K_DIR/mmproj-Qwen4-35B-A3B-BF16.gguf"
  if have_exact_file "$mm" 902822048; then
    echo "==> Qwen4 BF16 vision mmproj already present: $mm"
    return 0
  fi
  echo "==> Downloading Qwen4 BF16 vision mmproj to $Q3K_DIR"
  "${HF[@]}" "$Q3K_REPO" mmproj-Qwen4-35B-A3B-BF16.gguf --local-dir "$Q3K_DIR"
}

download_exl3_core() {
  echo "==> Downloading Qwen4-35B-A3B EXL3 4.17bpw to $EXL3_DIR"
  mkdir -p "$EXL3_DIR"
  "${HF[@]}" "$EXL3_REPO" --revision "$EXL3_REV" --local-dir "$EXL3_DIR"
  echo "==> EXL3 ready: $EXL3_DIR"
}

download_dflash2() {
  mkdir -p "$DFLASH_DIR"
  local cfg="$DFLASH_DIR/config.json"
  local weights="$DFLASH_DIR/model.safetensors"
  local need=()
  have_exact_file "$cfg" 2072 || need+=(config.json)
  have_exact_file "$weights" 790326352 || need+=(model.safetensors)
  if ((${#need[@]} > 0)); then
    echo "==> Downloading Qwen4-35B-A3B DFlash2 drafter to $DFLASH_DIR"
    "${HF[@]}" "$DFLASH_REPO" "${need[@]}" --local-dir "$DFLASH_DIR"
  else
    echo "==> Qwen4 DFlash2 drafter already present: $DFLASH_DIR"
  fi
}

download_m5_gguf() {
  local tag="$1" dir="$2" expected_size="$3"
  local filename="NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${tag}.gguf"
  mkdir -p "$dir"
  if have_exact_file "$dir/$filename" "$expected_size"; then
    echo "==> M5 ${tag} GGUF already present: $dir/$filename"
  else
    echo "==> Downloading NemoChonk GSQ-RCO ${tag} to $dir"
    "${HF[@]}" "$M5_REPO" "$filename" --local-dir "$dir"
  fi
}

download_m5_mmproj() {
  mkdir -p "$M5_EXTRAS_DIR"
  local mm="$M5_EXTRAS_DIR/$M5_MMPROJ_FILE"
  if have_exact_file "$mm" 1827190720; then
    echo "==> M5 Pixtral Q8_0 mmproj already present: $mm"
    return 0
  fi
  echo "==> Downloading Pixtral Q8_0 vision mmproj to $M5_EXTRAS_DIR"
  "${HF[@]}" "$M5_REPO" "$M5_MMPROJ_FILE" --local-dir "$M5_EXTRAS_DIR"
}

download_m5_mtp() {
  mkdir -p "$M5_EXTRAS_DIR"
  local mtp="$M5_EXTRAS_DIR/$M5_MTP_FILE"
  if have_exact_file "$mtp" 3530486464; then
    echo "==> M5 MTP MXFP4 drafter already present: $mtp"
    return 0
  fi
  echo "==> Downloading M5 MTP MXFP4 drafter to $M5_EXTRAS_DIR"
  "${HF[@]}" "$M5_REPO" "$M5_MTP_FILE" --local-dir "$M5_EXTRAS_DIR"
}

maybe_generate_sidecar() {
  local tag="$1" dir="$2" expected_size="$3"
  local model_file="NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${tag}.gguf"
  local model="$dir/$model_file"
  local sidecar="$dir/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${tag}.down_sidecar.bin"
  local generator="$BUILD_DIR/m5_host_down_sidecar"
  if [[ "${CITRUS_SKIP_SIDECAR:-0}" == "1" ]]; then
    echo "==> Skipping M5 ${tag} host-down sidecar generation (CITRUS_SKIP_SIDECAR=1)"
    return 0
  fi
  if [[ -f "$sidecar" ]]; then
    echo "==> M5 ${tag} host-down sidecar already present: $sidecar"
    return 0
  fi
  local actual_size
  actual_size="$(stat -c%s "$model" 2>/dev/null || echo -1)"
  if [[ ! -f "$model" || "$actual_size" != "$expected_size" ]]; then
    echo "==> M5 ${tag} GGUF not downloaded yet (or incomplete); skipping sidecar generation."
    return 0
  fi
  if [[ ! -x "$generator" ]]; then
    echo "==> NOTE: optional M5 ${tag} host-down sidecar not generated (generator not built: $generator)."
    echo "    Build first with ./scripts/build.sh so the generator exists, then re-run this downloader"
    echo "    (or run the generator manually):"
    echo "    \"$generator\" \"$model\" \"$sidecar\" --threads 8 --verify"
    echo "    Sidecar size is ~24-26 GB on disk and takes ~45 s on the reference 8-core CPU."
    echo "    (start_m5_server.sh falls back to --no-sidecar with a warning until then.)"
    return 0
  fi
  echo "==> Generating M5 ${tag} host-down sidecar (~24-26 GB, ~45 s on reference CPU): $sidecar"
  if ! "$generator" "$model" "$sidecar" --threads "${CITRUS_SIDECAR_THREADS:-8}" --verify; then
    echo "WARNING: sidecar generation failed for ${tag}; server will fall back to --no-sidecar." >&2
  fi
}

download_qwen4_q3k() {
  download_q3k_core
  download_qwen4_mmproj
  download_dflash2
}

download_qwen4_exl3() {
  download_exl3_core
  download_dflash2
  download_qwen4_mmproj
}

download_m5_iq3s() {
  download_m5_gguf "IQ3_S" "$M5_IQ3S_DIR" 39965122144
  download_m5_mmproj
  maybe_generate_sidecar "IQ3_S" "$M5_IQ3S_DIR" 39965122144
}

download_m5_iq3xxs() {
  download_m5_gguf "IQ3_XXS" "$M5_IQ3XXS_DIR" 37009231456
  download_m5_mmproj
  maybe_generate_sidecar "IQ3_XXS" "$M5_IQ3XXS_DIR" 37009231456
}

download_m5_extras() {
  download_m5_mtp
  download_m5_mmproj
  maybe_generate_sidecar "IQ3_S" "$M5_IQ3S_DIR" 39965122144
  maybe_generate_sidecar "IQ3_XXS" "$M5_IQ3XXS_DIR" 37009231456
}

download_mg_core() {
  mkdir -p "$MG_DIR"
  local need=()
  have_exact_file "$MG_DIR/$MG_MODEL_FILE" 12627774976 || need+=("$MG_MODEL_FILE")
  have_exact_file "$MG_DIR/$MG_DFLASH_FILE" 1883988992 || need+=("$MG_DFLASH_FILE")
  if ((${#need[@]} > 0)); then
    echo "==> Downloading Muse-Glimmer-1.5-30B GSQ-RCO IQ3_XXS + DFlash-2 drafter to $MG_DIR"
    "${HF[@]}" "$MG_REPO" "${need[@]}" --local-dir "$MG_DIR"
  else
    echo "==> Muse Glimmer 1.5 main GGUF and DFlash-2 drafter already present: $MG_DIR"
  fi
}

download_mg_vision() {
  mkdir -p "$MG_DIR"
  local mm="$MG_DIR/$MG_MMPROJ_FILE"
  if have_exact_file "$mm" 2055298080; then
    echo "==> Muse Glimmer 1.5 Q8_0 vision mmproj already present: $mm"
    return 0
  fi
  echo "==> Downloading Muse Glimmer 1.5 Q8_0 vision mmproj to $MG_DIR"
  "${HF[@]}" "$MG_REPO" "$MG_MMPROJ_FILE" --local-dir "$MG_DIR"
}

download_all() {
  download_q3k_core
  download_qwen4_mmproj
  download_exl3_core
  download_dflash2
  download_m5_gguf "IQ3_S" "$M5_IQ3S_DIR" 39965122144
  download_m5_gguf "IQ3_XXS" "$M5_IQ3XXS_DIR" 37009231456
  download_m5_mtp
  download_m5_mmproj
  maybe_generate_sidecar "IQ3_S" "$M5_IQ3S_DIR" 39965122144
  maybe_generate_sidecar "IQ3_XXS" "$M5_IQ3XXS_DIR" 37009231456
  download_mg_core
  download_mg_vision
}

for mode in "${MODES[@]}"; do
  case "$mode" in
    q3k|qwen4-q3k) download_qwen4_q3k ;;
    exl3|qwen4-exl3) download_qwen4_exl3 ;;
    dflash2) download_dflash2 ;;
    m5-iq3s) download_m5_iq3s ;;
    m5-iq3xxs) download_m5_iq3xxs ;;
    m5-extras) download_m5_extras ;;
    mg) download_mg_core ;;
    mg-vision) download_mg_vision ;;
    all) download_all ;;
  esac
done
