#!/usr/bin/env bash
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
STATUS="$CXR_OUTPUT_ROOT/architecture_sweep_status.tsv"
LIMIT=${CXR_GPU_MEMORY_LIMIT_GIB:-21}
mkdir -p "$CXR_OUTPUT_ROOT"
printf 'time\tphase\tsolution\tconfig\tstatus\tdetail\n' > "$STATUS"
declare -A PASSED
record(){ printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$1" "$2" "$3" "$4" "$5" | tee -a "$STATUS"; }
model_name(){ "$CXR_PYTHON" - "$1" <<'PY'
import sys,yaml
print(yaml.safe_load(open(sys.argv[1]))['model']['model_name'])
PY
}
smoke_one(){
  local solution=$1 config=$2 key="$1/$2"
  local cfg="$ROOT/solutions/$solution/configs/$config.yaml"
  record smoke "$solution" "$config" start ""
  if ! CXR_SMOKE=1 bash "$ROOT/solutions/$solution/run.sh" "$cfg"; then
    record smoke "$solution" "$config" fail training_error
    return 1
  fi
  local model metrics peak
  model=$(model_name "$cfg")
  metrics="$CXR_OUTPUT_ROOT/smoke/$solution/$config/$model/metrics.csv"
  if [[ ! -f "$metrics" ]]; then record smoke "$solution" "$config" fail missing_metrics; return 1; fi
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
    record smoke "$solution" "$config" ok "peak_gpu_gib=$peak"
  else
    record smoke "$solution" "$config" fail "gpu_cap_gib=$peak limit=$LIMIT"
    return 1
  fi
}
train_one(){
  local solution=$1 config=$2 key="$1/$2"
  if [[ "${PASSED[$key]:-0}" != 1 ]]; then
    record train "$solution" "$config" skip smoke_not_passed
    return 0
  fi
  record train "$solution" "$config" start ""
  if CXR_SMOKE=0 bash "$ROOT/solutions/$solution/run.sh" "$ROOT/solutions/$solution/configs/$config.yaml"; then
    record train "$solution" "$config" ok ""
  else
    record train "$solution" "$config" fail training_error
  fi
}

# The complete queue is declared before any test result is observed.

# Preflight every model and enforce the per-process GPU-memory cap.
smoke_one 06_efficientnet b0 || true
smoke_one 01_convnext_baseline tiny || true
smoke_one 08_vit small || true
smoke_one 07_swin swin_tiny || true
smoke_one 09_maxvit tiny_384 || true
smoke_one 06_efficientnet b1 || true
smoke_one 06_efficientnet b2 || true
smoke_one 06_efficientnet b3 || true
smoke_one 06_efficientnet b4 || true
smoke_one 06_efficientnet b5 || true
smoke_one 06_efficientnet b6 || true
smoke_one 01_convnext_baseline base || true
smoke_one 08_vit base || true
smoke_one 07_swin swin_small || true
smoke_one 07_swin swinv2_base || true
smoke_one 10_densenet densenet121 || true
smoke_one 11_regnet regnety_8gf || true
smoke_one 12_nfnet nfnet_f0 || true

# Formal runs are serial and only start after a successful smoke test.
train_one 06_efficientnet b0
train_one 01_convnext_baseline tiny
train_one 08_vit small
train_one 07_swin swin_tiny
train_one 09_maxvit tiny_384
train_one 06_efficientnet b1
train_one 06_efficientnet b2
train_one 06_efficientnet b3
train_one 06_efficientnet b4
train_one 06_efficientnet b5
train_one 06_efficientnet b6
train_one 01_convnext_baseline base
train_one 08_vit base
train_one 07_swin swin_small
train_one 07_swin swinv2_base
train_one 10_densenet densenet121
train_one 11_regnet regnety_8gf
train_one 12_nfnet nfnet_f0
record queue all all completed serial_sweep_finished
