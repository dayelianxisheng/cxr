#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT=/home/hzq/resource/outputs/cxr-caformer-reference-ema-20261203
PY=/home/hzq/miniconda3/envs/glaucoma/bin/python
mkdir -p "$OUT"
exec 9>"$OUT/queue.lock"
flock -n 9 || exit 1
exec > >(tee -a "$OUT/queue.log") 2>&1
trap 'echo "[$(date -Is)] EXIT=$?"' EXIT
cd "$ROOT/solutions/18_caformer_reference_ema"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
printf '[%s] START host=%s pid=%s cwd=%s\n' "$(date -Is)" "$(hostname)" "$$" "$PWD"
set -x
"$PY" prepare.py
# Existing serial training keeps priority; never interrupt its GPU jobs.
exec 8>/home/hzq/resource/outputs/cxr-preprocess-20261203/queue.lock
echo "[$(date -Is)] WAIT preprocessing queue lock"
flock 8
while [[ -n $(nvidia-smi --query-compute-apps=pid --format=csv,noheader) ]]; do sleep 30; done
"$PY" train.py caformer_s36 --check
"$PY" train.py caformer_s36
echo "[$(date -Is)] ALL_DONE"
