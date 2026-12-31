#!/usr/bin/env bash
# Checks that tenuis's telemetry opt-out works on macOS: a loaded model must make no network
# connection attempt. Run it through scripts/test-mac.sh --telemetry, once per ONNX Runtime
# version. Needs an administrator account, to read the system log.
#
# macOS's sandbox blocks the program's connections, so no telemetry is sent. The overridden run
# can still make macOS look up the server's name. Attempts are found in the system log, in two ways: what the sandbox blocked, and what Apple's networking
# libraries did (ONNX Runtime uploads through NSURLSession).
#
# The same program also runs with the opt-out overridden. That run must show an attempt, or
# this check couldn't detect one. Don't use it in CI: ONNX Runtime turns its telemetry off
# when it detects a CI system.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

: "${TENUIS_MODELS:?run this through scripts/test-mac.sh}"
out=target/mac
mkdir -p "$out"

for name in CI TF_BUILD GITHUB_ACTIONS; do
  if [ -n "${!name:-}" ]; then echo "$name is set, so this check would prove nothing" >&2; exit 1; fi
done

# Also downloads the runtime if it isn't there.
echo "Building..."
scripts/test.sh --test telemetry_uploads >"$out/build.log" 2>&1 || { cat "$out/build.log" >&2; exit 1; }
TENUIS_ORT_LIB="$(cd "${TENUIS_ORT_CACHE:-target/ort}" && pwd)/onnxruntime-osx-arm64-1.32.0/lib/libonnxruntime.1.32.0.dylib"
export TENUIS_ORT_LIB
program="$(cargo test --locked --release --test telemetry_uploads --no-run --message-format=json 2>/dev/null |
  sed -n 's/.*"executable":"\([^"]*\)".*/\1/p')"
[ -x "$program" ] || { echo "couldn't build the test program" >&2; exit 1; }

# sandbox-exec replaces itself with the program, so $! is the program's process id.
start() {
  TENUIS_KEEP_OPEN_SECONDS=25 sandbox-exec -p '(version 1)(allow default)(deny network*)' \
    "$program" --ignored >"$out/$1.log" 2>&1 &
}
echo "Watching the program for 25 seconds, with its network access blocked..."
started="$(date '+%Y-%m-%d %H:%M:%S')"
# A value ONNX Runtime doesn't read as true, which tenuis leaves alone.
export ORT_DISABLE_TELEMETRY=0
start overridden
overridden_pid=$!
unset ORT_DISABLE_TELEMETRY
start default
default_pid=$!
for run in "overridden $overridden_pid" "default $default_pid"; do
  if ! wait "${run#* }" || ! grep -q "1 passed" "$out/${run% *}.log"; then
    echo "the ${run% *} run failed:" >&2
    cat "$out/${run% *}.log" >&2
    exit 1
  fi
done
sleep 5 # for the log to catch up

# attempts NAME PID: saves the process's network activity from the system log, prints the count
attempts() {
  /usr/bin/log show --start "$started" --info --style compact --predicate \
    "(processID == $2 AND (subsystem == 'com.apple.CFNetwork' OR subsystem == 'com.apple.network')) OR (eventMessage CONTAINS '($2) deny' AND eventMessage CONTAINS 'network')" \
    >"$out/$1.raw" 2>"$out/$1.err" ||
    { echo "couldn't read the system log; this needs an administrator account:" >&2; cat "$out/$1.err" >&2; return 1; }
  # Entries start with a date; the rest is a header or continues an entry.
  grep -E '^[0-9]{4}-[0-9]{2}-[0-9]{2} ' "$out/$1.raw" >"$out/$1.attempts" || true
  wc -l <"$out/$1.attempts" | tr -d ' '
}
overridden="$(attempts overridden "$overridden_pid")"
default="$(attempts default "$default_pid")"

echo "== opt-out overridden, log entries expected: $overridden"
head -8 "$out/overridden.attempts" | cut -c1-240
echo "== tenuis's default, none expected: $default"
head -8 "$out/default.attempts" | cut -c1-240

if [ "$default" -ne 0 ]; then echo "FAILED: the program used the network with tenuis's default" >&2; exit 1; fi
if [ "$overridden" -eq 0 ]; then echo "INCONCLUSIVE: no attempt was seen where one was expected" >&2; exit 2; fi
echo "PASSED"
