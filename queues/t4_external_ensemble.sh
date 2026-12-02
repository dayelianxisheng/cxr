#!/usr/bin/env bash
set -euo pipefail

ROOT=${CXR_T4_ROOT:-/root/autodl-tmp/cxr_t4_work}
PYTHON=${CXR_T4_PYTHON:-/root/miniconda3/bin/python}
CODE="$ROOT/code"
MODELS="$ROOT/models"
MANIFEST=${CXR_TEST_MANIFEST:-"$ROOT/data/cxr_test_512_t4/test_manifest.csv"}
IMAGE_ROOT=${CXR_TEST_IMAGE_ROOT:-"$ROOT/data/cxr_test_512_t4"}
LABELS=${CXR_TEST_LABELS:-"$ROOT/data/cxr_label_mapping_20261127/test_study_labels.csv"}
PREDICTIONS=${CXR_TEST_PREDICTIONS:-"$ROOT/predictions"}
RESULTS=${CXR_TEST_RESULTS:-"$ROOT/ensemble_results"}

mkdir -p "$PREDICTIONS" "$RESULTS" "$ROOT/logs"

find "$MODELS" -name best.pt -type f | sort | while read -r checkpoint; do
  relative=${checkpoint#"$MODELS"/}
  solution=${relative%%/*}
  name=${relative%/best.pt}
  name=${name//\//__}
  output="$PREDICTIONS/$name.npz"
  if [[ -s "$output" ]]; then
    echo "SKIP $name"
    continue
  fi
  batch=8
  case "$solution/$name" in
    *convnext_baseline*base*|*vit*base*|*nfnet*) batch=4 ;;
  esac
  echo "PREDICT $name batch=$batch"
  "$PYTHON" "$CODE/tools/predict_external_test.py" \
    --solution-dir "$CODE/solutions/$solution" \
    --checkpoint "$checkpoint" \
    --manifest "$MANIFEST" \
    --image-root "$IMAGE_ROOT" \
    --output "$output" \
    --batch-size "$batch" --workers 4
done

"$PYTHON" "$CODE/tools/search_external_ensemble.py" \
  --predictions "$PREDICTIONS" \
  --labels "$LABELS" \
  --output "$RESULTS" \
  --greedy-steps 50 --cv-repeats 5
