#!/usr/bin/env bash
# Downloads the onnxruntime-web runtime files needed to run inference in the browser.
# Re-run this any time you want to upgrade ORT or after a fresh clone.

set -euo pipefail

ORT_VER="1.18.0"
BASE="https://unpkg.com/onnxruntime-web@${ORT_VER}/dist"
OUT="$(dirname "$0")/ort"

mkdir -p "$OUT"

echo "Downloading onnxruntime-web v${ORT_VER}..."
curl -L --progress-bar "$BASE/ort.min.js"           -o "$OUT/ort.min.js"
curl -L --progress-bar "$BASE/ort-wasm-simd.wasm"   -o "$OUT/ort-wasm-simd.wasm"
curl -L --progress-bar "$BASE/ort-wasm.wasm"        -o "$OUT/ort-wasm.wasm"
echo "$ORT_VER" > "$OUT/VERSION"

echo ""
echo "Done. Files in ort/:"
ls -lh "$OUT/"
