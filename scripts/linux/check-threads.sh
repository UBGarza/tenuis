#!/usr/bin/env bash
# Runs tests/threads.rs under Helgrind, and fails if it reports tenuis or ONNX Runtime using
# memory from several threads without coordinating. Run it through
# scripts/test-linux-docker.sh --threads.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

program="$(cargo test --locked --test threads --no-run --message-format=json |
  sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')"
[ -x "$program" ] || { echo "couldn't build the test program" >&2; exit 1; }

logs="$(mktemp -d)"
check() {
  valgrind --tool=helgrind --num-callers=40 --error-limit=no --log-file="$logs/$1.log" \
    "$program" --ignored --exact "$1" >"$logs/$1.out" 2>&1 || return 1
  grep -q "^test $1 \.\.\. ok" "$logs/$1.out" && grep -q "ERROR SUMMARY" "$logs/$1.log"
}

tests=(share_types share_minilm share_mobilenet move_between_threads)
processes=()
for name in "${tests[@]}"; do check "$name" & processes+=($!); done

failed=0
for i in "${!tests[@]}"; do
  name="${tests[$i]}"
  wait "${processes[$i]}" || { echo "$name: the test itself failed"; cat "$logs/$name.out"; failed=1; }
  # Rust's test program causes reports too. Only those that pass through our code matter.
  sed -E 's/^==[0-9]+== ?//' "$logs/$name.log" |
    awk -v RS= '/Possible data race|lock order/ && /tenuis::|libonnxruntime/' >"$logs/$name.reports"
  count="$(grep -cE 'Possible data race|lock order' "$logs/$name.reports" || true)"
  echo "$name: $count reports in tenuis or ONNX Runtime"
  if [ "$count" != 0 ]; then head -60 "$logs/$name.reports"; failed=1; fi
done
exit "$failed"
