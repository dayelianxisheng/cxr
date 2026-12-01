#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
SESSION=${1:-cxr_training}
QUEUE=${2:-queues/architecture_sweep.sh}
cd "$ROOT"
mkdir -p "$CXR_OUTPUT_ROOT/logs"
tmux -L cxr new-session -d -s "$SESSION" "exec bash '$ROOT/$QUEUE' 2>&1 | tee -a '$CXR_OUTPUT_ROOT/logs/${SESSION}.log'"
echo "started: tmux -L cxr attach -t $SESSION"
