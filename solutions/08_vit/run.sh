#!/usr/bin/env bash
set -euo pipefail
CONFIG=${1:?usage: bash run.sh configs/name.yaml [extra training arguments]}
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SOLUTION=$(basename "$HERE")
PYTHON=${CXR_PYTHON:-python}
if [[ "${CXR_SMOKE:-0}" == 1 ]]; then
  TRAIN_CSV=${CXR_SMOKE_TRAIN_CSV:?set CXR_SMOKE_TRAIN_CSV}
  VALID_CSV=${CXR_SMOKE_VALID_CSV:?set CXR_SMOKE_VALID_CSV}
  OUTPUT_ROOT=${CXR_OUTPUT_ROOT:?set CXR_OUTPUT_ROOT}/smoke
  EXTRA=(--epochs 1 --early-stopping-patience 0 --warmup-epochs 0)
else
  TRAIN_CSV=${CXR_TRAIN_CSV:?set CXR_TRAIN_CSV}
  VALID_CSV=${CXR_VALID_CSV:?set CXR_VALID_CSV}
  OUTPUT_ROOT=${CXR_OUTPUT_ROOT:?set CXR_OUTPUT_ROOT}/train
  EXTRA=()
fi
NAME=$(basename "$CONFIG" .yaml)
OUTPUT="$OUTPUT_ROOT/$SOLUTION/$NAME"
mkdir -p "$OUTPUT"
RESUME=()
LAST=$(find "$OUTPUT" -name last.pt -type f -print -quit 2>/dev/null || true)
DONE=$(find "$OUTPUT" -name completed.json -type f -print -quit 2>/dev/null || true)
if [[ -n "$DONE" ]]; then
  echo "SKIP completed: $DONE"
  exit 0
fi
if [[ -n "$LAST" ]]; then RESUME=(--resume "$LAST"); fi
cd "$HERE"
exec "$PYTHON" -u train.py --config "$CONFIG" \
  --train-csv "$TRAIN_CSV" --valid-csv "$VALID_CSV" \
  --image-root "${CXR_IMAGE_ROOT:-/}" --output "$OUTPUT" \
  "${EXTRA[@]}" "${RESUME[@]}" "$@"
