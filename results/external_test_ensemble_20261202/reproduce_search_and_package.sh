#!/usr/bin/env bash
set -euo pipefail
ROOT=/root/autodl-tmp/cxr_t4_work
PRED="$ROOT/predictions/original"
OUT="$ROOT/ensemble_results/original"
LOG="$ROOT/logs/finish_ensemble_2h.log"
exec >>"$LOG" 2>&1
echo "watchdog_start $(date -Is)"
deadline=$(( $(date +%s) + 5400 ))
while true; do
  count=$(find "$PRED" -maxdepth 1 -name '*.npz' -type f | wc -l)
  echo "$(date -Is) predictions=$count/33"
  if [ "$count" -ge 33 ]; then break; fi
  if [ "$(date +%s)" -ge "$deadline" ]; then
    echo "prediction_deadline_exceeded"
    exit 2
  fi
  sleep 15
done
sleep 5
kill 51143 2>/dev/null || true
sleep 2
for pid in $(pgrep -f '/root/autodl-tmp/cxr_t4_work/code/tools/search_external_ensemble.py' || true); do
  [ "$pid" = "$$" ] || kill "$pid" 2>/dev/null || true
done
sleep 2
mkdir -p "$OUT"
echo "optimized_search_start $(date -Is)"
timeout 4200 /root/miniconda3/bin/python "$ROOT/code/tools/search_external_ensemble.py" \
  --predictions "$PRED" \
  --labels "$ROOT/data/cxr_label_mapping_20261127/test_study_labels.csv" \
  --output "$OUT" \
  --greedy-steps 30 --cv-repeats 2 --beam-width 60 --blend-steps 10
echo "optimized_search_done $(date -Is)"
OUT="$OUT" /root/miniconda3/bin/python - <<'PY'
import csv, json, os
from pathlib import Path
out = Path(os.environ["OUT"])
report = json.loads((out / "report.json").read_text())
def pct(v): return f"{100*float(v):.4f}%"
lines = [
    "# CXR 外部测试集模型融合结果", "",
    f"- 样本：{report['studies']} studies",
    f"- 有效且去重后的预测模型：{report['models']}",
    f"- 优化指标：{report['objective']}", "",
]
for key, title in [
    ("best_single", "最佳单模型"), ("best_pair", "最佳两模型组合"),
    ("best_triple", "最佳三模型组合"), ("best_quad", "最佳四模型组合"),
]:
    row = report.get(key)
    if not row: continue
    lines += [f"## {title}", ""]
    models = [(k, row[k]) for k in row if k == "model" or k.startswith("model_")]
    for k, model in models:
        suffix = k.split("_")[-1] if "_" in k else ""
        weight_key = f"weight_{suffix}" if suffix.isdigit() else None
        if weight_key and weight_key in row:
            lines.append(f"- {model}: 权重 {float(row[weight_key]):.4f}")
        else:
            lines.append(f"- {model}")
    lines += [
        f"- Macro AUC-10：{pct(row['macro_auc_10'])}",
        f"- Macro AUC-9：{pct(row['macro_auc_9'])}",
        f"- 官方主指标代理：{pct(row['official_primary'])}", "",
    ]
lines += ["## 跨折稳定高权重模型", ""]
with (out / "weight_stability.csv").open() as f:
    for row in list(csv.DictReader(f))[:15]:
        lines.append(
            f"- {row['model']}: CV平均权重 {float(row['cv_mean_weight']):.4f}, "
            f"入选率 {100*float(row['cv_selection_rate']):.1f}%, "
            f"全test权重 {float(row['full_test_weight']):.4f}"
        )
lines += [
    "", "## 文件说明", "",
    "- single_models.csv：全部单模型排名",
    "- best_pairs.csv：全部两模型组合的最佳比例",
    "- best_triples.csv：三模型候选及比例",
    "- best_quads.csv：四模型候选及比例",
    "- weight_stability.csv：跨折权重与入选稳定性",
    "- cv_folds.csv：重复交叉校验结果",
    "- report.json：机器可读总报告",
]
(out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
PY
tar -C "$OUT" -czf "$ROOT/ensemble_materials_original.tar.gz" .
sha256sum "$ROOT/ensemble_materials_original.tar.gz" > "$ROOT/ensemble_materials_original.tar.gz.sha256"
echo "materials_done $(date -Is)"
