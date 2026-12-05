#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
output="$PWD/output"
mkdir -p "$output"
exec 9>"$output/queue.lock"
flock -n 9
exec > >(tee -a "$output/queue.log") 2>&1
trap 'rc=$?; printf "[%s] QUEUE_EXIT=%s\n" "$(date -Is)" "$rc"' EXIT
printf '[%s] START host=%s cwd=%s pid=%s\n' "$(date -Is)" "$(hostname)" "$PWD" "$$"
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=8
args=(-u queues/preprocess_combinations.py --host cloud --train "$PWD/data/train.csv"
    --val "$PWD/data/valid.csv" --image-root / --out "$output" --weights "$PWD/weights" --cap 12)
printf 'COMMAND %q ' /root/miniconda3/bin/python
printf '%q ' "${args[@]}"
printf '\n'
/root/miniconda3/bin/python "${args[@]}"
