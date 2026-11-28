#!/usr/bin/env bash
set -euo pipefail

echo "=== PFRealTime Reproducible Verification Script ==="
echo "1. Building release binary..."
swift build -c release

echo "2. Running offline 10-step unified smoke training..."
TMP_CORPUS="$(mktemp -d)"
TMP_CKPT="$(mktemp -d)"
trap 'rm -rf "$TMP_CORPUS" "$TMP_CKPT"' EXIT

.build/release/pfcli train-sustained \
  --model PFUnifiedNeuralArchitectureV1 \
  --max-steps 10 \
  --duration-seconds 20 \
  --corpus-dir "$TMP_CORPUS" \
  --checkpoint-dir "$TMP_CKPT" \
  --offline

echo "3. Verifying atomic checkpoint artifacts..."
test -f "$TMP_CKPT/latest/weights.bin"
test -f "$TMP_CKPT/latest/optimizer_8bit.bin"
test -f "$TMP_CKPT/latest/recurrent_state.bin"
test -f "$TMP_CKPT/latest/scheduler_state.json"

echo "4. Verifying interactive CLI load & single-turn generation..."
printf "Hello\n:quit\n" | .build/release/pfcli chat \
  --checkpoint-dir "$TMP_CKPT/latest" \
  --max-bytes 32

echo "=== Verification Succeeded ==="
