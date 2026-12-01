#!/usr/bin/env bash
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
STATUS="$CXR_OUTPUT_ROOT/architecture_sweep_status.tsv"
LIMIT=${CXR_GPU_MEMORY_LIMIT_GIB:-22}
mkdir -p "$CXR_OUTPUT_ROOT"
printf 'time\tphase\tsolution\tconfig\tstatus\tdetail\n' > "$STATUS"
declare -A PASSED SELECTED_BATCH SELECTED_ACCUMULATION
record(){ printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$1" "$2" "$3" "$4" "$5" | tee -a "$STATUS"; }
model_name(){ "$CXR_PYTHON" - "$1" <<'PY'
import sys,yaml
print(yaml.safe_load(open(sys.argv[1]))['model']['model_name'])
PY
}
smoke_one(){
  local solution=$1 config=$2 key="$1/$2"
  local cfg="$ROOT/solutions/$solution/configs/$config.yaml"
  local model metrics peak micro accumulation smoke_dir
  model=$(model_name "$cfg")
  smoke_dir="$CXR_OUTPUT_ROOT/smoke/$solution/$config"
  metrics="$CXR_OUTPUT_ROOT/smoke/$solution/$config/$model/metrics.csv"
  for micro in 16 8 4 2 1; do
    accumulation=$((16 / micro))
    rm -rf "$smoke_dir"
    record smoke "$solution" "$config" start "batch=$micro accumulation=$accumulation"
    if ! CXR_SMOKE=1 bash "$ROOT/solutions/$solution/run.sh" "$cfg" \
      --batch-size "$micro" --valid-batch-size "$micro" \
      --accumulation-steps "$accumulation"; then
      record smoke "$solution" "$config" retry "training_error batch=$micro next_smaller_batch=1"
      continue
    fi
    if [[ ! -f "$metrics" ]]; then
      record smoke "$solution" "$config" retry "missing_metrics batch=$micro next_smaller_batch=1"
      continue
    fi
    peak=$("$CXR_PYTHON" - "$metrics" <<'PY'
import csv,sys
rows=list(csv.DictReader(open(sys.argv[1])))
print(max(float(r['peak_gpu_mb']) for r in rows)/1024)
PY
)
    if "$CXR_PYTHON" - "$peak" "$LIMIT" <<'PY'
import sys
raise SystemExit(0 if float(sys.argv[1]) < float(sys.argv[2]) else 1)
PY
    then
      PASSED["$key"]=1
      SELECTED_BATCH["$key"]=$micro
      SELECTED_ACCUMULATION["$key"]=$accumulation
      record smoke "$solution" "$config" ok "peak_gpu_gib=$peak batch=$micro accumulation=$accumulation"
      return 0
    fi
    record smoke "$solution" "$config" retry "gpu_gib=$peak limit=$LIMIT batch=$micro next_smaller_batch=1"
  done
  record smoke "$solution" "$config" fail "all_batch_sizes_failed"
  return 1
}
train_one(){
  local solution=$1 config=$2 key="$1/$2"
  if [[ "${PASSED[$key]:-0}" != 1 ]]; then
    record train "$solution" "$config" skip smoke_not_passed
    return 0
  fi
  local micro=${SELECTED_BATCH[$key]} accumulation=${SELECTED_ACCUMULATION[$key]}
  record train "$solution" "$config" start "batch=$micro accumulation=$accumulation"
  if CXR_SMOKE=0 bash "$ROOT/solutions/$solution/run.sh" \
    "$ROOT/solutions/$solution/configs/$config.yaml" \
    --batch-size "$micro" --valid-batch-size "$micro" \
    --accumulation-steps "$accumulation"; then
    record train "$solution" "$config" ok ""
  else
    record train "$solution" "$config" fail training_error
  fi
}

# The complete queue is declared before any test result is observed.

# Each model is preflighted immediately before its formal run.
smoke_one 06_efficientnet b0 || true
train_one 06_efficientnet b0
smoke_one 01_convnext_baseline tiny || true
train_one 01_convnext_baseline tiny
smoke_one 08_vit small || true
train_one 08_vit small
smoke_one 07_swin swin_tiny || true
train_one 07_swin swin_tiny
smoke_one 09_maxvit tiny_384 || true
train_one 09_maxvit tiny_384
smoke_one 06_efficientnet b1 || true
train_one 06_efficientnet b1
smoke_one 06_efficientnet b2 || true
train_one 06_efficientnet b2
smoke_one 06_efficientnet b3 || true
train_one 06_efficientnet b3
smoke_one 06_efficientnet b4 || true
train_one 06_efficientnet b4
smoke_one 06_efficientnet b5 || true
train_one 06_efficientnet b5
smoke_one 06_efficientnet b6 || true
train_one 06_efficientnet b6
smoke_one 01_convnext_baseline base || true
train_one 01_convnext_baseline base
smoke_one 08_vit base || true
train_one 08_vit base
smoke_one 07_swin swin_small || true
train_one 07_swin swin_small
smoke_one 07_swin swinv2_base || true
train_one 07_swin swinv2_base
smoke_one 10_densenet densenet121 || true
train_one 10_densenet densenet121
smoke_one 11_regnet regnety_8gf || true
train_one 11_regnet regnety_8gf
smoke_one 12_nfnet nfnet_f0 || true
train_one 12_nfnet nfnet_f0
record queue all all completed serial_sweep_finished
