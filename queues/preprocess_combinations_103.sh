#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
output=/home/hzq/resource/outputs/cxr-preprocess-combinations-20261204
data=/home/hzq/resource/data/datasets/cxr_national_final_20261201/manifests
mkdir -p "$output"
exec 9>"$output/queue.lock"
flock -n 9
exec > >(tee -a "$output/queue.log") 2>&1
trap 'printf "[%s] QUEUE_EXIT=%s\n" "$(date -Is)" "$?"' EXIT
cd "$project"
printf '[%s] START host=%s cwd=%s pid=%s\n' "$(date -Is)" "$(hostname)" "$PWD" "$$"
# Serialize our training and keep room for the 21 GiB CXR process cap.
while ! /home/hzq/miniconda3/envs/glaucoma/bin/python - <<'PYGPU'
import os
import re
import subprocess
import sys
from pathlib import Path

gpu = subprocess.check_output([
    "nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
], text=True)
if int(gpu.strip().splitlines()[0]) < 22 * 1024:
    sys.exit(1)
pids = subprocess.check_output([
    "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader",
], text=True)
for pid in pids.split():
    path = Path("/proc") / pid
    try:
        if path.stat().st_uid == os.getuid():
            sys.exit(1)
        if re.search(rb"vln|r2r", (path / "cmdline").read_bytes(), re.I):
            sys.exit(1)
    except OSError:
        continue
PYGPU
do
    printf '[%s] WAIT training or GPU headroom\n' "$(date -Is)"
    sleep 30
done
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
assignment=()
if [[ -s "$project/weights/vit_base.cloud-assigned" ]]; then
    assignment=(--exclude-family vit_base)
fi
/home/hzq/miniconda3/envs/glaucoma/bin/python -u queues/preprocess_combinations.py \
    --host 103 --train "$data/train_manifest.csv" --val "$data/valid_manifest.csv" \
    --image-root / --out "$output" --weights "$project/weights" --cap 21 "${assignment[@]}"
