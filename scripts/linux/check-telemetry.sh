#!/usr/bin/env bash
# Checks that tenuis's telemetry opt-out works on Linux: a loaded model must make no
# internet connection attempt. Run it through scripts/test-linux-docker.sh --telemetry,
# once per ONNX Runtime version. That runs it without network access, so nothing is sent.
#
# The same program also runs with the opt-out overridden. That run must show an attempt, or
# this check couldn't detect one. Don't use it in CI: ONNX Runtime turns its telemetry off
# when it detects a CI system.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

for name in CI TF_BUILD GITHUB_ACTIONS; do
  if [ -n "${!name:-}" ]; then echo "$name is set, so this check would prove nothing" >&2; exit 1; fi
done

program="$(cargo test --locked --offline --release --test telemetry_uploads --no-run --message-format=json |
  sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')"
[ -x "$program" ] || { echo "couldn't build the test program" >&2; exit 1; }

# watch NAME: runs the program and records its network calls
watch() {
  TENUIS_KEEP_OPEN_SECONDS=25 strace -f -s 200 -e trace=connect,sendto,sendmsg,sendmmsg \
    -o "/tmp/$1.trace" "$program" --ignored >"/tmp/$1.log" 2>&1 && grep -q "1 passed" "/tmp/$1.log"
}
# A value ONNX Runtime doesn't read as true, which tenuis leaves alone.
ORT_DISABLE_TELEMETRY=0 watch overridden &
overridden_pid=$!
(unset ORT_DISABLE_TELEMETRY && watch default) || { cat /tmp/default.log >&2; exit 1; }
wait "$overridden_pid" || { cat /tmp/overridden.log >&2; exit 1; }

show() { grep AF_INET -A1 "/tmp/$1.trace" | head -8 || true; }
echo "== opt-out overridden, attempts expected: $(grep -c AF_INET /tmp/overridden.trace || true)"
show overridden
echo "== tenuis's default, none expected: $(grep -c AF_INET /tmp/default.trace || true)"
show default

if grep -q AF_INET /tmp/default.trace; then echo "FAILED: a connection was attempted" >&2; exit 1; fi
if ! grep -q AF_INET /tmp/overridden.trace; then echo "INCONCLUSIVE: no attempt was seen where one was expected" >&2; exit 2; fi
echo "PASSED"
