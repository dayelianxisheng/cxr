"""Summarize latency and output parity from copied T4 benchmark artifacts."""
from pathlib import Path
import argparse
import csv
from datetime import datetime
import json

import numpy as np


def probabilities(path):
    with path.open(encoding='utf-8') as f:
        return {(r['Study_id'], r['Predict_class']): float(r['Probability'])
                for r in csv.DictReader(f)}


def difference(actual, expected):
    if not actual or not actual.keys() <= expected.keys():
        raise ValueError('The predictions must cover the same study and class pairs')
    delta = np.array([abs(v - expected[k]) for k, v in actual.items()])
    return dict(mean_abs=float(delta.mean()), p95_abs=float(np.percentile(delta, 95)),
                max_abs=float(delta.max()), n=len(delta))


def summarize(root):
    output = {}
    gpu_samples = []
    gpu_log = root / 'gpu_samples.log'
    if gpu_log.exists():
        for line in gpu_log.read_text(errors='replace').splitlines():
            try:
                stamp, memory, *_ = line.strip().split(',')
                timestamp = datetime.strptime(stamp, '%Y/%m/%d %H:%M:%S.%f')
                gpu_samples.append((timestamp, int(memory)))
            except ValueError:
                continue
    common_study_ids = None
    for case in range(1, 5):
        result = dict(case=case, methods=[])
        baseline_path = root / 'baseline' / f'{case}_eager_w4_full' / f'{case}_eager.json'
        full = None
        if baseline_path.exists():
            meta = json.loads(baseline_path.read_text())
            if common_study_ids is None:
                common_study_ids = meta['study_ids']
            assert common_study_ids == meta['study_ids']
            full = probabilities(baseline_path.parent / f'{case}_eager_full_0.csv')
            result['baseline_full_eager_ms'] = meta['repeats'][0]['avg_cost']
        screens = []
        for path in sorted((root / 'screen').glob(f'{case}_*/{case}_*.json')):
            report = json.loads(path.read_text())
            for run in report['repeats']:
                screens.append(dict(backend=report['backend'], workers=report['workers'], decode=run['draft'],
                                    mean_ms=run['avg_cost'], p95_ms=run['p95'], n=report['n_samples']))
        result['screen'] = sorted(screens, key=lambda x: x['mean_ms'])
        for path in sorted((root / 'repeat').glob(f'{case}_*/{case}_*.json')):
            report = json.loads(path.read_text())
            if len(report['repeats']) != 3:
                continue
            assert report['study_ids'] == common_study_ids
            assert report['n_samples'] == 100 and report['warmup'] == 5 and report['seed'] == 2026
            runs = report['repeats']
            assert all(len(run['times_ms']) == 100 for run in runs)
            mode = runs[0]['draft']
            backend = report['backend']
            predictions = [probabilities(path.parent / f'{case}_{backend}_{mode}_{r-1}.csv') for r in range(1, 4)]
            means = [r['avg_cost'] for r in runs]
            times = np.concatenate([r['times_ms'] for r in runs])
            compact = path.parent.name.endswith('_compact')
            candidate = dict(
                compact=compact, backend=backend, workers=report['workers'], decode=mode, rounds_ms=means,
                mean_ms=float(np.mean(means)), p95_ms=float(np.percentile(times, 95)),
                max_round_ms=max(means), min_round_ms=min(means),
                round_range_ms=max(means) - min(means), failed=sum(r['n_fail'] for r in runs),
                gpu_phase_ms=float(np.mean([r['gpu_including_h2d_ms'] for r in runs])),
                max_torch_allocated_gib=max(r['peak_allocated_gib'] for r in runs),
                engine_bytes=sum(x.get('engine_bytes', 0) for x in report['branches'].values()),
                parameters=sum(x['parameters'] for x in report['branches'].values()),
                repeat_max_abs=max(difference(p, predictions[0])['max_abs'] for p in predictions),
            )
            log_lines = (path.parent / 'run.log').read_text().splitlines()
            starts = [line.split()[1] for line in log_lines if line.startswith('START ')]
            ends = [line.split()[1] for line in log_lines if line.startswith('COMPLETE ')]
            if starts and ends and gpu_samples:
                start, end = map(datetime.fromisoformat, (starts[-1], ends[-1]))
                # Sample total device memory; only compare fully monitored runs.
                if gpu_samples[0][0] <= start and gpu_samples[-1][0] >= end:
                    sampled_memory = [memory for stamp, memory in gpu_samples if start <= stamp <= end]
                    if sampled_memory:
                        candidate['sampled_device_peak_mib'] = max(sampled_memory)
            if compact:
                peers = list((root / 'repeat').glob(f'{case}_{backend}_w*_{mode}/{case}_{backend}.json'))
                for peer in peers:
                    peer_path = peer.parent / f'{case}_{backend}_{mode}_0.csv'
                    candidate['vs_standard_same_decode'] = difference(predictions[0], probabilities(peer_path))
                    break
            eager_draft_path = root / 'screen' / f'{case}_eager_w1_draft-half' / f'{case}_eager_{mode}_0.csv'
            if eager_draft_path.exists():
                eager_subset = probabilities(eager_draft_path)
                candidate['vs_eager_same_decode_first32'] = difference(
                    {key: predictions[0][key] for key in eager_subset}, eager_subset,
                )
            if full:
                assert predictions[0].keys() == full.keys()
                candidate['vs_full_eager'] = difference(predictions[0], full)
            result['models'] = report['weights']
            result['methods'].append(candidate)
        candidates = result['methods']
        if candidates:
            candidates.sort(key=lambda x: x['mean_ms'])
            clean = [
                x for x in candidates
                if not x['failed'] and x['repeat_max_abs'] < 1e-5
                and (not x['compact'] or x.get('vs_standard_same_decode', {}).get('max_abs', 1) < 1e-5)
            ]
            if clean:
                result['fastest'] = clean[0]
                result['best_p95'] = min(clean, key=lambda x: x['p95_ms'])
        output[str(case)] = result
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    results = summarize(args.root)
    (args.root / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    for case, result in results.items():
        print('CASE', case)
        for row in result['methods']:
            print(row['backend'], row['workers'], row['decode'], 'compact', row['compact'], 'mean', round(row['mean_ms'], 2),
                  'p95', round(row['p95_ms'], 2), 'round means', [round(x, 2) for x in row['rounds_ms']],
                  'output range', row['repeat_max_abs'])
