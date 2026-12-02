#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"

# Preserve strict serialization with the active SwinV2 recovery run.
while pgrep -f 'train.py.*[s]winv2_base.yaml' >/dev/null; do
  sleep 30
done

bash "$ROOT/solutions/01_convnext_baseline/run.sh" \
  "$ROOT/solutions/01_convnext_baseline/configs/base_448_rrc4_bce.yaml"

# Controlled augmentation ablation: identical model/data/loss, with train-only
# gamma, intensity jitter, autocontrast, blur, and Gaussian noise enabled.
exec bash "$ROOT/solutions/01_convnext_baseline/run.sh" \
  "$ROOT/solutions/01_convnext_baseline/configs/base_448_rrc4_bce_strong_ema.yaml"
