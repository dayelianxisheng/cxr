#!/usr/bin/env bash
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
bash "$ROOT/solutions/15_loss_comparison/run.sh" "$ROOT/solutions/15_loss_comparison/configs/bce.yaml" || true
bash "$ROOT/solutions/15_loss_comparison/run.sh" "$ROOT/solutions/15_loss_comparison/configs/asl.yaml" || true
bash "$ROOT/solutions/15_loss_comparison/run.sh" "$ROOT/solutions/15_loss_comparison/configs/distribution_balanced.yaml" || true
bash "$ROOT/solutions/15_loss_comparison/run.sh" "$ROOT/solutions/15_loss_comparison/configs/asl_aprank.yaml" || true
