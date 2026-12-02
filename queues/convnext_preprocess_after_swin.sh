#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"

# Preserve strict serialization with the active SwinV2 recovery run.
while pgrep -f 'train.py.*[s]winv2_base.yaml' >/dev/null; do
  sleep 30
done

exec bash "$ROOT/solutions/01_convnext_baseline/run.sh" \
  "$ROOT/solutions/01_convnext_baseline/configs/base_448_rrc4_bce.yaml"
