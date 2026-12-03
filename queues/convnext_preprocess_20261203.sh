#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export CXR_PYTHON=/home/hzq/miniconda3/envs/glaucoma/bin/python
export CXR_OUTPUT_ROOT=/home/hzq/resource/outputs/cxr-preprocess-20261203
export CXR_TRAIN_CSV=/home/hzq/resource/data/datasets/cxr_national_final_20261201/manifests/train_manifest.csv
export CXR_VALID_CSV=/home/hzq/resource/data/datasets/cxr_national_final_20261201/manifests/valid_manifest.csv
export CXR_IMAGE_ROOT=/ HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
SOLUTION="$ROOT/solutions/17_convnext_preprocess"
PREVIOUS=/home/hzq/resource/outputs/cxr-methods-20261203
mkdir -p "$CXR_OUTPUT_ROOT"
exec 9>"$CXR_OUTPUT_ROOT/queue.lock"
flock -n 9 || exit 1
exec > >(tee -a "$CXR_OUTPUT_ROOT/queue.log") 2>&1
trap 'echo "[$(date -Is)] QUEUE_EXIT=$?"' EXIT
echo "[$(date -Is)] START host=$(hostname) pid=$$ cwd=$ROOT revision=$(cat "$CXR_OUTPUT_ROOT/source_revision.txt")"
# Do not preempt or race the original serial queue, even between GPU jobs.
while ! "$CXR_PYTHON" - "$ROOT/queues/convnext_methods_hosts.json" "$PREVIOUS" <<'PY'
import sys,json,pathlib
assign=json.load(open(sys.argv[1]))
configs=pathlib.Path(sys.argv[1]).parent.parent/'solutions/16_convnext_methods/configs'
names=[p.stem for p in configs.glob('*.yaml') if p.stem not in assign['windows']]
assert len(names)==15, 'unexpected prior queue scope'
r=pathlib.Path(sys.argv[2])/'train/16_convnext_methods'
sys.exit(0 if all((r/n/n/'completed.json').exists() and (r/n/n/'best.pt').exists() for n in names) else 1)
PY
 do echo "[$(date -Is)] WAIT original 103 experiments"; sleep 60; done
# Original flock prevents overlap while its final result collection is finishing.
exec 8>"$PREVIOUS/queue.lock"
flock 8
"$CXR_PYTHON" "$SOLUTION/audit.py" --prior-audit "$PREVIOUS/manifests/audit.json" --output "$CXR_OUTPUT_ROOT/audit"
test -f "$CXR_OUTPUT_ROOT/audit/visual_review_passed.txt"
invoke() {
 local log=$1; shift
 printf '[%s] COMMAND ' "$(date -Is)"; printf '%q ' "$@"; printf '\n'
 set +e
 "$@" 2>&1 | tee "$log"
 local rc=${PIPESTATUS[0]}
 set -e
 echo "[$(date -Is)] EXIT=$rc log=$log"
 return "$rc"
}
for config in "$SOLUTION"/configs/*.yaml; do
 name=$(basename "$config" .yaml)
 run="$CXR_OUTPUT_ROOT/train/17_convnext_preprocess/$name/$name"
 [[ -s "$run/completed.json" && -s "$run/best.pt" ]] && continue
 while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do
  echo "[$(date -Is)] WAIT GPU before $name"; sleep 30
 done
 mkdir -p "$CXR_OUTPUT_ROOT/logs/$name"
 bs=16; accum=1
 # Reuse the actual batch contract if recovering an interrupted formal run.
 if [[ -f "$run/run_config.json" ]]; then
  read -r bs accum < <("$CXR_PYTHON" - "$run/run_config.json" <<'PY'
import json,sys
r=json.load(open(sys.argv[1]));print(r['batch_size'],r['accumulation_steps'])
PY
)
 fi
 while true; do
  attempt="$CXR_OUTPUT_ROOT/smoke/$name/b${bs}_$(date +%s)"
  if invoke "$CXR_OUTPUT_ROOT/logs/$name/smoke_b${bs}_$(date +%s).log" \
    "$CXR_PYTHON" -u "$SOLUTION/train.py" --config "$config" \
    --train-csv "$CXR_TRAIN_CSV" --valid-csv "$CXR_VALID_CSV" --image-root / \
    --output "$attempt" --batch-size "$bs" --valid-batch-size "$bs" --accumulation-steps "$accum" \
    --workers 4 --smoke-steps 2 --gpu-memory-limit-gib 21; then break; fi
  latest=$(ls -t "$CXR_OUTPUT_ROOT/logs/$name"/smoke_b*.log | head -1)
  if grep -Eqi 'CUDA out of memory|OutOfMemoryError' "$latest" && (( bs > 1 )) && [[ ! -f "$run/last.pt" ]]; then
   bs=$((bs/2)); accum=$((16/bs)); echo "OOM fallback physical=$bs accumulation=$accum effective=16"
  else exit 1; fi
 done
 invoke "$CXR_OUTPUT_ROOT/logs/$name/train_$(date +%s).log" bash "$SOLUTION/run.sh" "$config" \
  --batch-size "$bs" --valid-batch-size "$bs" --accumulation-steps "$accum" --gpu-memory-limit-gib 21
 "$CXR_PYTHON" "$SOLUTION/collect_results.py" --root "$CXR_OUTPUT_ROOT"
done
echo "[$(date -Is)] ALL_DONE"
