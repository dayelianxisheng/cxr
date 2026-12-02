#!/usr/bin/env bash
set -uo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"

STATUS="$CXR_OUTPUT_ROOT/architecture_sweep_status.tsv"
CONFIG="$ROOT/solutions/07_swin/configs/swinv2_base.yaml"
RUN_DIR="$CXR_OUTPUT_ROOT/train/07_swin/swinv2_base/swinv2_base"
WAIT_PATTERN=${CXR_WAIT_PROCESS_PATTERN:-}
RETRY_BATCHES=${SWIN_RETRY_BATCHES:-"8 4 2 1"}

record() {
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$(date --iso-8601=seconds)" "$1" "$2" "$3" "$4" "$5" | tee -a "$STATUS"
}

archive_incomplete_run() {
  if [[ -d "$RUN_DIR" && ! -f "$RUN_DIR/completed.json" ]]; then
    local archived="${RUN_DIR}.failed.$(date +%Y%m%d_%H%M%S)"
    mv "$RUN_DIR" "$archived"
    record retry 07_swin swinv2_base archived "path=$archived"
  fi
}

if [[ -n "$WAIT_PATTERN" ]]; then
  while pgrep -f "$WAIT_PATTERN" >/dev/null; do
    sleep 30
  done
fi

if [[ -f "$RUN_DIR/completed.json" ]]; then
  record retry 07_swin swinv2_base skip already_completed
  exit 0
fi

for micro in $RETRY_BATCHES; do
  accumulation=$((16 / micro))
  archive_incomplete_run
  record retry 07_swin swinv2_base start "batch=$micro accumulation=$accumulation"
  if CXR_SMOKE=0 bash "$ROOT/solutions/07_swin/run.sh" "$CONFIG" \
    --batch-size "$micro" --valid-batch-size "$micro" \
    --accumulation-steps "$accumulation"; then
    record retry 07_swin swinv2_base ok "batch=$micro accumulation=$accumulation"
    exit 0
  fi
  record retry 07_swin swinv2_base fail "batch=$micro accumulation=$accumulation"
done

record retry 07_swin swinv2_base fail all_batch_sizes_failed
exit 1
