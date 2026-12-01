#!/usr/bin/env bash
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
STATUS="$CXR_OUTPUT_ROOT/architecture_sweep_status.tsv"
mkdir -p "$CXR_OUTPUT_ROOT"
printf 'time\tphase\tsolution\tconfig\tstatus\n' > "$STATUS"
record(){ printf '%s\t%s\t%s\t%s\t%s\n' "$(date --iso-8601=seconds)" "$1" "$2" "$3" "$4" | tee -a "$STATUS"; }
run_one(){
  local phase=$1 solution=$2 config=$3
  record "$phase" "$solution" "$config" start
  if CXR_SMOKE=$([[ "$phase" == smoke ]] && echo 1 || echo 0) bash "$ROOT/solutions/$solution/run.sh" "$ROOT/solutions/$solution/configs/$config.yaml"; then
    record "$phase" "$solution" "$config" ok
  else
    record "$phase" "$solution" "$config" fail
    return 1
  fi
}

# Preflight all planned models.
run_one smoke 06_efficientnet b0 || true
run_one smoke 01_convnext_baseline tiny || true
run_one smoke 08_vit small || true
run_one smoke 07_swin swin_tiny || true
run_one smoke 09_maxvit tiny_384 || true
run_one smoke 06_efficientnet b1 || true
run_one smoke 06_efficientnet b2 || true
run_one smoke 06_efficientnet b3 || true
run_one smoke 06_efficientnet b4 || true
run_one smoke 06_efficientnet b5 || true
run_one smoke 06_efficientnet b6 || true
run_one smoke 01_convnext_baseline base || true
run_one smoke 08_vit base || true
run_one smoke 07_swin swin_small || true
run_one smoke 07_swin swinv2_base || true
run_one smoke 10_densenet densenet121 || true
run_one smoke 11_regnet regnety_8gf || true
run_one smoke 12_nfnet nfnet_f0 || true

# Full serial training. Failed smoke tests are visible in status and do not stop the queue.
run_one train 06_efficientnet b0 || true
run_one train 01_convnext_baseline tiny || true
run_one train 08_vit small || true
run_one train 07_swin swin_tiny || true
run_one train 09_maxvit tiny_384 || true
run_one train 06_efficientnet b1 || true
run_one train 06_efficientnet b2 || true
run_one train 06_efficientnet b3 || true
run_one train 06_efficientnet b4 || true
run_one train 06_efficientnet b5 || true
run_one train 06_efficientnet b6 || true
run_one train 01_convnext_baseline base || true
run_one train 08_vit base || true
run_one train 07_swin swin_small || true
run_one train 07_swin swinv2_base || true
run_one train 10_densenet densenet121 || true
run_one train 11_regnet regnety_8gf || true
run_one train 12_nfnet nfnet_f0 || true
record queue all all completed
