"""Write the final latency report from the verified benchmark summary."""
import argparse
import json
from pathlib import Path

BACKENDS = {
    'trt': 'TensorRT 串行',
    'trt_streams': 'TensorRT 分 CUDA stream',
    'graph': 'PyTorch FP16 + CUDA Graph',
    'eager': 'PyTorch FP16',
}
DECODERS = {'draft': 'PIL draft', 'half': 'OpenCV 半尺寸', 'full': '完整解码'}
COMBINATIONS = {
    '1': 'Joint（完整补边＋跨视图）',
    '2': 'Joint / Pad Full（46% / 54%）',
    '3': 'Cross-View / Head Rebalance / MaxViT（42.11% / 36.84% / 21.05%）',
    '4': 'Cross-View / Head Rebalance / MaxViT / CAFormer（40% / 35% / 20% / 5%）',
}


def method(row):
    compact = '，灰度传输＋GPU 归一化' if row['compact'] else ''
    return f"{BACKENDS[row['backend']]}，{DECODERS[row['decode']]}，{row['workers']} 线程{compact}"


def render(root):
    results = json.loads((root / 'summary.json').read_text())
    lines = [
        '# T4 胸片推理延迟',
        '',
        '使用固定模型组合和比例。所有配置保留各模型的 448 或 384 输入、原有选图方式和 3/4 张图上限。'
        '禁用 TTA，同一 study 内共享解码与相同的预处理结果。TensorRT 复用已有 engine，其中 Head Rebalance 使用 INT8。',
        '',
        '初筛用同一批 32 个 study。复测用同一批 100 个 study，每个候选执行三轮，每轮另有 5 个预热 study。'
        '随机种子 2026。统计从读图到写出并刷新 CSV 的时间。P95 汇总每个候选的 300 个耗时。'
        '显存日志采样的是整卡用量，轮次 JSON 里的 torch 显存统计只包含 PyTorch 分配。',
        '',
        '| 模型数 | 固定组合 | 实测最快 | 均值 ms | P95 ms | 各轮均值 ms | TensorRT engine MB | 显存采样峰值 MiB |',
        '|---:|---|---|---:|---:|---|---:|---:|',
    ]
    for case, result in results.items():
        if 'fastest' not in result:
            continue
        row = result['fastest']
        rounds = ' / '.join(f'{value:.2f}' for value in row['rounds_ms'])
        size = f"{row['engine_bytes']/1e6:.2f}" if row['engine_bytes'] else '—'
        gpu = row.get('sampled_device_peak_mib', '—')
        lines.append(f"| {case} | {COMBINATIONS[case]} | {method(row)} | {row['mean_ms']:.2f} | "
                     f"{row['p95_ms']:.2f} | {rounds} | {size} | {gpu} |")
    lines += [
        '',
        '单、双、三模型的最快方案同时获得最低 P95。四模型使用常规张量传输时平均最快，'
        '灰度传输加 GPU 归一化时 P95 最低。四组灰度传输版与同解码、同推理后端的常规版逐项比较，'
        '每组 1,000 个输出概率的最大绝对差均为 0。',
        '',
        '### 全部复测',
        '',
        '| 模型数 | 方式 | 均值 ms | P95 ms | 各轮均值极差 ms | 失败数 | 重复运行最大概率差 | 相对完整解码平均概率差 |',
        '|---:|---|---:|---:|---:|---:|---:|---:|',
    ]
    for case, result in results.items():
        for row in result['methods']:
            difference = row.get('vs_full_eager', {}).get('mean_abs')
            value = f'{difference:.5f}' if difference is not None else '—'
            lines.append(f"| {case} | {method(row)} | {row['mean_ms']:.2f} | {row['p95_ms']:.2f} | "
                         f"{row['round_range_ms']:.2f} | {row['failed']} | {row['repeat_max_abs']:.6f} | {value} |")
    lines += [
        '',
        '最快按三轮平均耗时排序。尾延迟按 P95 排序，轮间波动用三个轮均值的极差描述。'
        '缩小解码属于有损变化，和完整解码的概率差同时受到推理精度影响。本实验只评估耗时及输出重复性。',
        '',
        '完整初筛、各轮数据和基线保存在同目录的 summary.json、screen、repeat 和 baseline 中。',
    ]
    (root / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    render(parser.parse_args().root)
