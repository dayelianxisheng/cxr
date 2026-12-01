#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
tmux -L cxr ls 2>/dev/null || true
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader
find "$CXR_OUTPUT_ROOT" -name metrics.csv -type f -printf '%T@ %p\n' 2>/dev/null | sort -nr | head -20
