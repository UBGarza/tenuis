#!/usr/bin/env bash
# Runs every test on Windows x86-64 (from Git Bash), Linux x86-64 or macOS arm64, with
# Microsoft's official runtimes.
#
#   scripts/test.sh [--python] [arguments for cargo test]
#
# --python compares tenuis with Python's ONNX Runtime on this machine, instead of with the
# saved outputs from one PC. Most machines need it, because ONNX Runtime's numbers differ
# slightly between processors.
#
# Downloads the test models (155 MB) once into ~/.cache/tenuis, unless TENUIS_MODELS is set.
# Downloads ONNX Runtime 1.32.0 and 1.17.1 (for the "too old" test) once, into
# TENUIS_ORT_CACHE or target/ort.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

python=no
if [ "${1:-}" = --python ]; then python=yes; shift; fi

case "$(uname -s)-$(uname -m)" in
  Linux-x86_64)
    platform=linux-x64 archive=tgz library=libonnxruntime.so.%s
    new=bb169b7e374731730d2ae406fb39de7be4b315f413a9132efe896261c31bb503
    old=89b153af88746665909c758a06797175ae366280cbf25502c41eb5955f9a555e ;;
  Darwin-arm64)
    platform=osx-arm64 archive=tgz library=libonnxruntime.%s.dylib
    new=8ddca23f532b9d4fbb279ba9b08dab6c0ac94fdc9aec2eb44a1db7049216c043
    old=89566f424624a7ad9a7d9d5e413c44b9639a994d7171cf409901d125b16e2bb3 ;;
  MINGW64*-x86_64)
    platform=win-x64 archive=zip library=onnxruntime.dll
    new=aaa1d04fcf86bd31e84b90bc0cbde80e632bd0720dcc5d8ba05c4fe45c09d127
    old=4802af9598db02153d7da39432a48823ff69b2fb4b59155461937f20782aa91c ;;
  *) echo "unsupported platform: $(uname -sm)" >&2; exit 1 ;;
esac

sha256() { if command -v sha256sum >/dev/null; then sha256sum "$1"; else shasum -a 256 "$1"; fi | cut -d' ' -f1; }

# download URL FILE SHA256
download() {
  local found
  curl -sSfL --retry 3 -o "$2.partial" "$1" || return 1
  found="$(sha256 "$2.partial")"
  if [ "$found" != "$3" ]; then
    echo "$1: expected SHA-256 $3, found $found" >&2
    return 1
  fi
  mv "$2.partial" "$2"
}

if [ -z "${TENUIS_MODELS:-}" ]; then TENUIS_MODELS="$(scripts/download-models.sh)"; fi

e5=("$TENUIS_MODELS"/multilingual-e5-small/*/onnx/model_quantized.onnx)

mkdir -p "${TENUIS_ORT_CACHE:=target/ort}"
cache="$(cd "$TENUIS_ORT_CACHE" && pwd)"

# fetch VERSION SHA256: downloads and unpacks a release if it isn't there, prints its library
fetch() {
  local name="onnxruntime-$platform-$1" unpacked
  if [ ! -d "$cache/$name" ]; then
    download "https://github.com/microsoft/onnxruntime/releases/download/v$1/$name.$archive" \
      "$cache/$name.$archive" "$2" || return 1
    unpacked="$(mktemp -d "$cache/unpack.XXXXXX")" || return 1
    if [ "$archive" = zip ]; then
      # Windows's own tar reads zip files; Git Bash's doesn't, and unzip isn't always there.
      "$(cygpath "$SYSTEMROOT")/System32/tar.exe" -xf "$(cygpath -w "$cache/$name.zip")" \
        -C "$(cygpath -w "$unpacked")" || return 1
    else
      tar xzf "$cache/$name.tgz" -C "$unpacked" || return 1
    fi
    mv "$unpacked/$name" "$cache/$name" || return 1
    rmdir "$unpacked"
    rm "${cache:?}/${name:?}.${archive:?}"
  fi
  # shellcheck disable=SC2059
  echo "$cache/$name/lib/$(printf "$library" "$1")"
}
TENUIS_ORT_LIB="$(fetch 1.32.0 "$new")"
TENUIS_OLD_ORT_LIB="$(fetch 1.17.1 "$old")"

if [ "$python" = yes ]; then
  TENUIS_REFERENCE="$PWD/target/reference"
  scripts/python-reference.sh "$TENUIS_MODELS" "$TENUIS_REFERENCE"
fi
if [ "$platform" = win-x64 ]; then
  TENUIS_ORT_LIB="$(cygpath -w "$TENUIS_ORT_LIB")"
  TENUIS_OLD_ORT_LIB="$(cygpath -w "$TENUIS_OLD_ORT_LIB")"
  TENUIS_MODELS="$(cygpath -w "$TENUIS_MODELS")"
  if [ -n "${TENUIS_REFERENCE:-}" ]; then TENUIS_REFERENCE="$(cygpath -w "$TENUIS_REFERENCE")"; fi
fi
export TENUIS_ORT_LIB TENUIS_OLD_ORT_LIB TENUIS_MODELS
if [ -n "${TENUIS_REFERENCE:-}" ]; then export TENUIS_REFERENCE; fi

cargo test --locked --release --no-fail-fast "$@" -- --include-ignored --nocapture
if [ $# = 0 ]; then
  cargo run --locked --release --quiet --example search -- "$TENUIS_ORT_LIB" "${e5[0]}"
fi
