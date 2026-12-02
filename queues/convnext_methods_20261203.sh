#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
export CXR_OUTPUT_ROOT=${CXR_METHODS_OUTPUT:-/home/hzq/resource/outputs/cxr-methods-20261203}
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=8
SOLUTION="$ROOT/solutions/16_convnext_methods"
MAN="$CXR_OUTPUT_ROOT/manifests"
mkdir -p "$CXR_OUTPUT_ROOT"
exec 9>"$CXR_OUTPUT_ROOT/queue.lock"
flock -n 9 || { echo 'another methods queue owns the lock'; exit 1; }
exec > >(tee -a "$CXR_OUTPUT_ROOT/queue.log") 2>&1
trap 'rc=$?; echo "[$(date -Is)] QUEUE_EXIT=$rc"' EXIT
echo "[$(date -Is)] START host=$(hostname) cwd=$ROOT pid=$$ source=$(cat "$CXR_OUTPUT_ROOT/source_revision.txt")"
"$CXR_PYTHON" - "$MAN/audit.json" <<'PY'
import json,sys
assert json.load(open(sys.argv[1]))['passed']
PY
"$CXR_PYTHON" "$SOLUTION/tests/test_methods.py"

invoke() {
  local logfile=$1
  shift
  printf '[%s] COMMAND ' "$(date -Is)"
  printf '%q ' "$@"
  printf '\n'
  set +e
  "$@" 2>&1 | tee "$logfile"
  local rc=${PIPESTATUS[0]}
  set -e
  echo "[$(date -Is)] EXIT=$rc log=$logfile"
  return "$rc"
}

for config in "$SOLUTION"/configs/*.yaml; do
  name=$(basename "$config" .yaml)
  if "$CXR_PYTHON" - "$ROOT/queues/convnext_methods_hosts.json" "$name" <<'PYHOST'
import json,sys
sys.exit(0 if sys.argv[2] in json.load(open(sys.argv[1]))['windows'] else 1)
PYHOST
  then
    echo "[$(date -Is)] SKIP assigned to Windows $name"; continue
  fi
  export CXR_TRAIN_CSV=/home/hzq/resource/data/datasets/cxr_national_final_20261201/manifests/train_manifest.csv
  export CXR_VALID_CSV=/home/hzq/resource/data/datasets/cxr_national_final_20261201/manifests/valid_manifest.csv
  extra=()
  case "$name" in
    17_head_rebalance)
      extra=(--init-checkpoint "$CXR_OUTPUT_ROOT/train/16_convnext_methods/00_control/00_control/best.pt") ;;
    20_regional_only) export CXR_TRAIN_CSV="$MAN/regional_train.csv" ;;
    21_added_only) export CXR_TRAIN_CSV="$MAN/national_added_train.csv" ;;
    22_cv_fold*) fold=${name##*fold}; export CXR_TRAIN_CSV="$MAN/fold${fold}_train.csv" CXR_VALID_CSV="$MAN/fold${fold}_valid.csv" ;;
  esac
  run="$CXR_OUTPUT_ROOT/train/16_convnext_methods/$name/$name"
  if [[ -s "$run/completed.json" && -s "$run/best.pt" ]]; then
    echo "[$(date -Is)] SKIP completed $name"; continue
  fi
  # Avoid competing with an independently launched training job on this GPU.
  while [[ $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l) -gt 0 ]]; do
    echo "[$(date -Is)] WAIT GPU occupied before $name"; sleep 30
  done
  mkdir -p "$CXR_OUTPUT_ROOT/logs/$name"
  bs=16; accum=1
  # Each experiment gets an exact-configuration real-data forward/backward gate.
  while true; do
    attempt="$CXR_OUTPUT_ROOT/smoke/$name/b${bs}_$(date +%s)"
    smoke_train="$CXR_TRAIN_CSV"
    if [[ "$name" == 20_* || "$name" == 21_* || "$name" == 22_* ]]; then smoke_train="$CXR_TRAIN_CSV"; fi
    if invoke "$CXR_OUTPUT_ROOT/logs/$name/smoke_b${bs}.log" \
      "$CXR_PYTHON" -u "$SOLUTION/train.py" --config "$config" \
      --train-csv "$smoke_train" --valid-csv "$CXR_VALID_CSV" --image-root / \
      --output "$attempt" --batch-size "$bs" --accumulation-steps "$accum" \
      --workers 4 --smoke-steps 2 --gpu-memory-limit-gib 21 "${extra[@]}"; then break; fi
    if grep -Eqi 'CUDA out of memory|OutOfMemoryError' "$CXR_OUTPUT_ROOT/logs/$name/smoke_b${bs}.log" && (( bs > 1 )); then
      bs=$((bs / 2)); accum=$((16 / bs))
      echo "OOM fallback physical_batch=$bs accumulation=$accum effective_batch=16"
    else exit 1; fi
  done
  if [[ -s "$run/last.pt" ]]; then extra=(); fi
  echo "[$(date -Is)] TRAIN $name physical_batch=$bs accumulation=$accum"
  invoke "$CXR_OUTPUT_ROOT/logs/$name/train_$(date +%s).log" \
    bash "$SOLUTION/run.sh" "$config" --batch-size "$bs" \
    --accumulation-steps "$accum" --gpu-memory-limit-gib 21 "${extra[@]}"
  "$CXR_PYTHON" "$SOLUTION/collect_results.py" --root "$CXR_OUTPUT_ROOT"
done
echo "[$(date -Is)] ALL_DONE"
