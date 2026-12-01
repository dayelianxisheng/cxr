#!/usr/bin/env bash
set -uo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$ROOT/server/.env"
bash "$ROOT/solutions/02_convnext_strong_aug/run.sh" "$ROOT/solutions/02_convnext_strong_aug/configs/small_asl_aprank.yaml" || true
bash "$ROOT/solutions/03_convnext_adnet/run.sh" "$ROOT/solutions/03_convnext_adnet/configs/small.yaml" || true
bash "$ROOT/solutions/04_convnext_multiview_heads/run.sh" "$ROOT/solutions/04_convnext_multiview_heads/configs/classwise_mil.yaml" || true
bash "$ROOT/solutions/04_convnext_multiview_heads/run.sh" "$ROOT/solutions/04_convnext_multiview_heads/configs/cross_view.yaml" || true
bash "$ROOT/solutions/13_subgroup_robust/run.sh" "$ROOT/solutions/13_subgroup_robust/configs/view_dropout.yaml" || true
