#!/usr/bin/env bash
# Runs the tests and the telemetry check on an Apple silicon Mac.
#
#   scripts/test-mac.sh               the tests and the telemetry check
#   scripts/test-mac.sh --tests       the tests only
#   scripts/test-mac.sh --telemetry   the telemetry check only
#
# The tests compare tenuis with Python's ONNX Runtime on this Mac. Needs Rust, Python 3.12 to
# 3.14 and Apple's command line tools; says how to get them if they're missing.
# Downloads the test models (155 MB) once into ~/.cache/tenuis, unless TENUIS_MODELS is set,
# and ONNX Runtime once into target/ort. Full output is kept in target/mac.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

tests=yes telemetry=yes
case "${1:-}" in
  "") ;;
  --tests) telemetry=no ;;
  --telemetry) tests=no ;;
  *) echo "usage: $0 [--tests | --telemetry]" >&2; exit 2 ;;
esac

fail() { echo "$*" >&2; exit 1; }

# uname reports x86_64 on Apple silicon when the terminal runs under Rosetta.
[ "$(uname -s)" = Darwin ] || fail "This script is for macOS."
[ "$(uname -m)" = arm64 ] ||
  fail "This needs an Apple silicon Mac. If this is one, the terminal is running under Rosetta: open a native one."
xcode-select -p >/dev/null 2>&1 || fail "Install Apple's command line tools: xcode-select --install"
# rustup adds cargo to PATH only for new terminals.
if ! command -v cargo >/dev/null && [ -f "$HOME/.cargo/env" ]; then . "$HOME/.cargo/env"; fi
command -v cargo >/dev/null || fail "Install Rust from https://rustup.rs"

if [ -z "${TENUIS_MODELS:-}" ]; then TENUIS_MODELS="$(scripts/download-models.sh)"; fi
export TENUIS_MODELS

mkdir -p target/mac
summary=target/mac/summary.txt
{
  echo "macOS $(sw_vers -productVersion), $(sysctl -n machdep.cpu.brand_string)"
  rustc --version
  echo "commit $(git rev-parse --short HEAD)"
} >"$summary"
failed=no

if [ "$tests" = yes ]; then
  echo "Running the tests..."
  if scripts/test.sh --python 2>&1 | tee target/mac/tests.log; then result=PASSED; else result=FAILED failed=yes; fi
  {
    echo "tests: $result ($(grep -c '^test .* ok$' target/mac/tests.log || true) passed)"
    grep -E '^(reference|tenuis): |but expected|^test .*FAILED|panicked at|^error' target/mac/tests.log || true
  } >>"$summary"
fi

if [ "$telemetry" = yes ]; then
  if scripts/mac/check-telemetry.sh 2>&1 | tee target/mac/telemetry.log; then result=PASSED; else result="NOT PASSED" failed=yes; fi
  { echo "telemetry: $result"; grep -E '^(==|FAILED|INCONCLUSIVE)' target/mac/telemetry.log || true; } >>"$summary"
fi

echo
echo "---- summary (also in $summary) ----"
cat "$summary"
[ "$failed" = no ]
