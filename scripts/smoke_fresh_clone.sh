#!/usr/bin/env bash
# Reproducible fresh-clone smoke test (zero GPU).
#
# Runs static hygiene checks that must pass on a clean checkout and optionally
# builds + runs the two host-only test binaries (--with-host-tests).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

WITH_HOST_TESTS=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --with-host-tests)
      WITH_HOST_TESTS=1
      shift
      ;;
    -h|--help)
      cat <<EOF
Usage: $0 [--with-host-tests]

Zero-GPU smoke checks runnable from any directory on a fresh clone:
  * bash -n on scripts/*.sh
  * python3 -m py_compile on tools/citrus_monitor.py and repo Python checkers
  * --help / --list dry-runs for the model downloader and server launchers
  * --no-dashboard contract check
  * optional shellcheck on public scripts/*.sh when installed
  * CMake source-list + recursive #include closure check
  * private-marker leak guard over public candidate files
  * markdown relative-link and heading-anchor checker
  * ptxas spill/resource ratchet tool self-test (synthetic, zero GPU)

With --with-host-tests, also compiles and runs:
  * citrus_server_host_test --tiktoken bench/tiktoken.model
  * citrus_m5_sampler_test
  * citrus_mg_suffix_test
  * citrus_runtime_options_test
  * citrus_chat_dialect_test --tiktoken bench/tiktoken.model
  * citrus_serve_test
(requires g++; artifacts go to build/smoke_host_tests/).
EOF
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1 (try --help)" >&2
      exit 2
      ;;
  esac
done

step() { printf '\n==> %s\n' "$1"; }
pass() { printf 'PASS %s\n' "$1"; }

step "bash -n scripts/*.sh"
shopt -s nullglob
script_count=0
for f in scripts/*.sh; do
  bash -n "$f"
  script_count=$((script_count + 1))
done
pass "bash -n ($script_count scripts)"

step "python3 -m py_compile"
python3 -m py_compile \
  tools/citrus_monitor.py \
  scripts/check_public_hygiene.py \
  scripts/check_ptxas_spills.py \
  scripts/make_social_preview.py \
  scripts/make_track3_charts.py
pass "py_compile (tools/citrus_monitor.py, scripts/check_public_hygiene.py, scripts/check_ptxas_spills.py, scripts/make_social_preview.py, scripts/make_track3_charts.py)"

step "launcher and downloader dry-runs"
bash scripts/download_models.sh --help >/dev/null
bash scripts/download_models.sh --list >/dev/null
bash scripts/start_citrus_server.sh --help >/dev/null
bash scripts/start_m5_server.sh --help >/dev/null
bash scripts/start_mg_server.sh --help >/dev/null
bash scripts/stop_m5_server.sh --help >/dev/null
pass "dry-runs (download_models --help/--list, start_citrus_server/start_m5_server/start_mg_server/stop_m5_server --help)"

step "--no-dashboard contract"
citrus_help="$(bash scripts/start_citrus_server.sh --help)"
m5_help="$(bash scripts/start_m5_server.sh --help)"
mg_help="$(bash scripts/start_mg_server.sh --help)"
grep -q -- '--no-dashboard' <<<"$citrus_help"
grep -q -- 'CITRUS_NO_DASHBOARD=1' <<<"$citrus_help"
grep -q -- '--no-dashboard' <<<"$m5_help"
grep -q -- 'CITRUS_NO_DASHBOARD=1' <<<"$m5_help"
grep -q -- '--no-dashboard' <<<"$mg_help"
grep -q -- 'CITRUS_NO_DASHBOARD=1' <<<"$mg_help"
pass "--no-dashboard contract"

if command -v shellcheck >/dev/null 2>&1; then
  step "shellcheck public scripts/*.sh"
  mapfile -t public_scripts < <(
    git -C "$ROOT" ls-files --cached --others --exclude-standard -- 'scripts/*.sh'
  )
  if ((${#public_scripts[@]} > 0)); then
    shellcheck "${public_scripts[@]}"
    pass "shellcheck (${#public_scripts[@]} public scripts)"
  else
    pass "shellcheck (no public scripts found)"
  fi
else
  echo "skip shellcheck (not installed)"
fi

step "repository hygiene (CMake closure, private-marker guard, markdown links)"
python3 scripts/check_public_hygiene.py cmake
python3 scripts/check_public_hygiene.py markers
python3 scripts/check_public_hygiene.py links
pass "hygiene checks"

step "ptxas spill/resource ratchet tool self-test"
python3 scripts/check_ptxas_spills.py --self-test
pass "check_ptxas_spills.py --self-test"

if [[ "$WITH_HOST_TESTS" == "1" ]]; then
  if ! command -v g++ >/dev/null 2>&1; then
    echo "error: --with-host-tests requires g++" >&2
    exit 1
  fi

  step "build + run host-only tests"
  out_dir="build/smoke_host_tests"
  mkdir -p "$out_dir"

  g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
    src/server/test_server_host.cpp \
    src/server/tokenizer.cpp \
    src/server/tokenizer_contract.cpp \
    src/server/chat_dialect.cpp \
    src/server/prefix_anchor_cache.cpp \
    src/server/http_server.cpp \
    src/vision/image_io.cpp \
    src/common/runtime_options.cpp \
    -o "$out_dir/citrus_server_host_test"
  server_out="$("$out_dir/citrus_server_host_test" --tiktoken bench/tiktoken.model 2>&1)"
  printf '%s\n' "$server_out"
  grep -q 'SERVER_HOST_TEST: PASS' <<<"$server_out"
  pass "citrus_server_host_test"

  g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
    src/m5/m5_sampler.cpp \
    bench/test_m5_sampler.cpp \
    -o "$out_dir/citrus_m5_sampler_test"
  sampler_out="$("$out_dir/citrus_m5_sampler_test" 2>&1)"
  printf '%s\n' "$sampler_out"
  grep -q 'failures=0' <<<"$sampler_out"
  pass "citrus_m5_sampler_test"

  g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
    bench/test_mg_suffix.cpp \
    -o "$out_dir/citrus_mg_suffix_test"
  mg_suffix_out="$("$out_dir/citrus_mg_suffix_test" 2>&1)"
  printf '%s\n' "$mg_suffix_out"
  grep -q 'TEST_MG_SUFFIX: PASS' <<<"$mg_suffix_out"
  pass "citrus_mg_suffix_test"

  g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
    src/common/runtime_options.cpp \
    bench/test_runtime_options.cpp \
    -o "$out_dir/citrus_runtime_options_test"
  runtime_options_out="$("$out_dir/citrus_runtime_options_test" 2>&1)"
  printf '%s\n' "$runtime_options_out"
  grep -q 'RUNTIME_OPTIONS_TEST: PASS' <<<"$runtime_options_out"
  pass "citrus_runtime_options_test"

  g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
    bench/test_chat_dialect.cpp \
    src/server/tokenizer.cpp \
    src/server/tokenizer_contract.cpp \
    src/server/chat_dialect.cpp \
    src/server/prefix_anchor_cache.cpp \
    src/server/http_server.cpp \
    src/vision/image_io.cpp \
    src/common/runtime_options.cpp \
    -o "$out_dir/citrus_chat_dialect_test"
  chat_dialect_out="$("$out_dir/citrus_chat_dialect_test" --tiktoken bench/tiktoken.model 2>&1)"
  printf '%s\n' "$chat_dialect_out"
  grep -q 'CHAT_DIALECT_TEST: PASS' <<<"$chat_dialect_out"
  pass "citrus_chat_dialect_test"

  g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc \
    src/common/runtime_options.cpp \
    src/server/citrus_serve.cpp \
    bench/test_citrus_serve.cpp \
    -o "$out_dir/citrus_serve_test"
  serve_out="$("$out_dir/citrus_serve_test" 2>&1)"
  printf '%s\n' "$serve_out"
  grep -q 'CITRUS_SERVE_TEST: PASS' <<<"$serve_out"
  pass "citrus_serve_test"
fi

printf '\nSMOKE_FRESH_CLONE: PASS\n'
