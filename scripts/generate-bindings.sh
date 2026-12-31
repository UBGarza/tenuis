#!/usr/bin/env bash
# Regenerates src/sys/{windows,unix}.rs from the pinned ONNX Runtime headers.
# Maintainers only: building the crate doesn't need this script, bindgen or libclang.
#
#   scripts/generate-bindings.sh           write the bindings
#   scripts/generate-bindings.sh --check   fail if the committed bindings differ
#
# Needs bindgen-cli 0.73.2 and rustfmt:
#   cargo install bindgen-cli --version 0.73.2 --locked
# and libclang. If bindgen can't find it, set LIBCLANG_PATH to its folder.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

headers=bindings/onnxruntime-1.32.0
bindgen_version="bindgen 0.73.2"

case "${1:-}" in
  "" | --check) mode="${1:-write}" ;;
  *) echo "usage: $0 [--check]" >&2; exit 2 ;;
esac

(cd "$headers" && sha256sum --check --quiet SHA256SUMS 2>/dev/null || shasum -a 256 --check --quiet SHA256SUMS)

found="$(bindgen --version)"
if [ "$found" != "$bindgen_version" ]; then
  echo "need $bindgen_version, found $found" >&2
  exit 1
fi
command -v rustfmt >/dev/null || { echo "rustfmt not found" >&2; exit 1; }

out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT

generate() {
  bindgen "$headers/include/onnxruntime_c_api.h" \
    --allowlist-type OrtApiBase --allowlist-var ORT_API_VERSION \
    --default-enum-style consts --use-core --no-doc-comments \
    --rust-target 1.88 --rust-edition 2024 \
    --raw-line "// ONNX Runtime 1.32.0, API version 32. Regenerate: scripts/generate-bindings.sh" \
    -- --target="$1" -nostdinc -isystem bindings/stubs | tr -d '\r' >"$out/$1.rs"
}
pids=()
for target in x86_64-pc-windows-msvc x86_64-unknown-linux-gnu aarch64-apple-darwin; do
  generate "$target" &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done

if ! cmp "$out/x86_64-unknown-linux-gnu.rs" "$out/aarch64-apple-darwin.rs"; then
  echo "the Linux and macOS bindings differ; one unix.rs can't serve both" >&2
  exit 1
fi

if [ "$mode" = --check ]; then
  cmp "$out/x86_64-pc-windows-msvc.rs" src/sys/windows.rs
  cmp "$out/x86_64-unknown-linux-gnu.rs" src/sys/unix.rs
  echo "bindings are up to date"
else
  cp "$out/x86_64-pc-windows-msvc.rs" src/sys/windows.rs
  cp "$out/x86_64-unknown-linux-gnu.rs" src/sys/unix.rs
  echo "wrote src/sys/windows.rs and src/sys/unix.rs"
fi
