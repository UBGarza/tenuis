#!/usr/bin/env bash
# Downloads the test models (155 MB) into ~/.cache/tenuis if they aren't there, and prints
# that folder. The paths under it are the ones in tests/common/mod.rs and reference.py.
set -euo pipefail
folder="$HOME/.cache/tenuis"

# get REPOSITORY REVISION FILE SHA256
get() {
  local model="$folder/${1#*/}/$2/$3" found
  if [ -f "$model" ]; then return; fi
  echo "Downloading $1..." >&2
  mkdir -p "$(dirname "$model")"
  curl -sSfL --retry 3 -o "$model.partial" "https://huggingface.co/$1/resolve/$2/$3"
  found="$(if command -v sha256sum >/dev/null; then sha256sum "$model.partial"; else shasum -a 256 "$model.partial"; fi | cut -d' ' -f1)"
  [ "$found" = "$4" ] || { echo "$1: expected SHA-256 $4, found $found" >&2; exit 1; }
  mv "$model.partial" "$model"
}
get Xenova/multilingual-e5-small 761b726dd34fb83930e26aab4e9ac3899aa1fa78 onnx/model_quantized.onnx \
  f80102d3f2a1229f387d3c81909990d8945513e347b0eab049f7de3c6f98c193
get cross-encoder/ms-marco-MiniLM-L6-v2 233902d25c440f23af6f7d6e94d2946bac0bee0a onnx/model_quint8_avx2.onnx \
  c80a8b34256ea453093d612e3ac48d3d965a0c0a48c7906709af8b8e28461bf9
get onnxmodelzoo/mobilenetv2-12 23a2a25eaaa6fcd61865414c8a1acf13dda66b7a mobilenetv2-12.onnx \
  c0c3f76d93fa3fd6580652a45618618a220fced18babf65774ed169de0432ad5
echo "$folder"
