"""Create a readable score comparison from the T4 evaluation report."""
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
report = json.loads((root / 'report.json').read_text())
complete = json.loads((root / 'COMPLETE.json').read_text())
assert complete == dict(studies=1559, modes=['full', 'draft'], cases=['1', '2', '3', '4'])
assert report['reference_labels_checked']
names = {
    '1': 'Joint',
    '2': 'Joint＋Pad Full',
    '3': 'Cross-View＋Head Rebalance＋MaxViT',
    '4': 'Cross-View＋Head Rebalance＋MaxViT＋CAFormer',
}
lines = [
    '# T4 完整验证集解码对照',
    '',
    '使用完整验证集的 1,559 个 study、2,568 张原始图。逐 study 核对标签与已有验证记录一致。',
    '同一组使用相同选图、缩放、归一化、TensorRT engine 和融合比例。两条路径只切换 PIL 完整解码和 PIL draft。'
    '各模型分支在同一个 study 内共享推理结果，使用原有 FP32 概率融合顺序。',
    '',
    'AUROC 和 AP 为前 9 类宏平均，主指标为两者的平均。下表指标乘以 100，变化为缩小解码减完整解码，单位为百分点。',
    '',
    '| 模型 | AUROC 完整 → 缩小 | 变化 | AP 完整 → 缩小 | 变化 | 主指标完整 → 缩小 | 变化 |',
    '|---|---:|---:|---:|---:|---:|---:|',
]
for key, label in names.items():
    full = report['scores']['full'][key]
    draft = report['scores']['draft'][key]
    delta = report['difference_draft_minus_full'][key]
    cells = []
    for metric in ('auroc', 'ap', 'primary'):
        cells.extend((f'{full[metric]*100:.3f} → {draft[metric]*100:.3f}', f'{delta[metric]*100:+.3f}'))
    lines.append('| ' + ' | '.join([f'{key} · {label}', *cells]) + ' |')
lines += [
    '',
    '逐类指标、模型与 engine 哈希，以及两套预测概率的差异见 report.json。'
    '两份 predictions.npz 包含验证集顺序对齐的标签和概率，脚本和运行日志保存在同一目录。',
]
(root / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
