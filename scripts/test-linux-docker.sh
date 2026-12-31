#!/usr/bin/env bash
# Runs the tests on Linux x86-64 in Docker. Works from Git Bash on Windows too.
#
#   scripts/test-linux-docker.sh               every test
#   scripts/test-linux-docker.sh --telemetry   the telemetry check; run the tests first
#   scripts/test-linux-docker.sh --memory      the memory check; run the tests first
#   scripts/test-linux-docker.sh --threads     the thread check; run the tests first
#
# Downloads the test models (155 MB) once into ~/.cache/tenuis, unless TENUIS_MODELS is set.
# The repository is mounted read-only; build output and downloads are kept in the Docker
# volumes tenuis-target, tenuis-cargo and tenuis-ort.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

if [ -z "${TENUIS_MODELS:-}" ]; then TENUIS_MODELS="$(scripts/download-models.sh)"; fi

# Docker needs Windows paths as they are; Git Bash would rewrite the container's paths.
export MSYS_NO_PATHCONV=1
repo="$(pwd -W 2>/dev/null || pwd)"
models="$(cd "$TENUIS_MODELS" && { pwd -W 2>/dev/null || pwd; })"

docker build -q -t tenuis-linux-test scripts/linux >/dev/null
run=(docker run --rm
  -v "$repo:/tenuis:ro" -w /tenuis
  -v "$models:/models:ro"
  -v tenuis-target:/build -v tenuis-cargo:/usr/local/cargo/registry -v tenuis-ort:/ort
  -e CARGO_TARGET_DIR=/build -e TENUIS_ORT_CACHE=/ort
  -e TENUIS_MODELS=/models)

library=/ort/onnxruntime-linux-x64-1.32.0/lib/libonnxruntime.so.1.32.0
case "${1:-}" in
  --memory) "${run[@]}" -e "TENUIS_ORT_LIB=$library" tenuis-linux-test scripts/linux/check-memory.sh ;;
  --threads) "${run[@]}" -e "TENUIS_ORT_LIB=$library" tenuis-linux-test scripts/linux/check-threads.sh ;;
  --telemetry)
    # Nothing answers at the DNS address, but the trace shows the name being looked up.
    "${run[@]}" --network none --dns 127.0.0.1 \
      -e "TENUIS_ORT_LIB=$library" \
      tenuis-linux-test scripts/linux/check-telemetry.sh ;;
  *) "${run[@]}" tenuis-linux-test scripts/test.sh "$@" ;;
esac
