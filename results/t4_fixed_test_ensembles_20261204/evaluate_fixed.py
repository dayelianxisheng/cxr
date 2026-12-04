"""Evaluate the validation-selected combinations once on the mapped test set."""
import csv
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path('/root/autodl-tmp')
SEARCH = ROOT / 'cxr_ensemble_search_20261204'
DATA = ROOT / 'cxr_t4_work/data/cxr_test_20261025'
LABELS = ROOT / 'cxr_t4_work/data/cxr_label_mapping_20261127/test_study_labels.csv'
sys.path.insert(0, str(ROOT / 'cxr_val_decode_20261204'))
from evaluate_validation import Branch, digest, output_rows, prepare_study, write_atomic
from benchmark_compact import MODELS
sys.path.insert(0, str(ROOT / 'cxr_val_triple_search_20261204'))
from collect_branches import V2, V2Branch, predict


def read_test():
    with (DATA / 'test_merge.csv').open(encoding='utf-8-sig', newline='') as f:
        source = list(csv.DictReader(f))
    with LABELS.open(encoding='utf-8-sig', newline='') as f:
        targets = list(csv.DictReader(f))
    groups = {}
    for row in source:
        study, subject, dicom = (row[k].strip() for k in ('Study_id', 'Subject_id', 'Dicom_id'))
        path = DATA / 'test' / subject / study / f'{dicom}.jpg'
        if not path.is_file():
            raise FileNotFoundError(path)
        row['local_path'] = path
        groups.setdefault(study, []).append(row)
    target_map = {r['challenge_study_id']: r for r in targets}
    assert len(source) == 2218 and len(groups) == len(targets) == 1414
    assert set(groups) == set(target_map)
    assert all(len({r['Subject_id'] for r in rows}) == 1 for rows in groups.values())
    assert all(len({r['Dicom_id'] for r in rows}) == len(rows) for rows in groups.values())
    labels, n_manual = [], 0
    for study in groups:
        row = target_map[study]
        manual = row['manual_label_available'] == '1'
        n_manual += manual
        prefix = 'manual_class_' if manual else 'class_'
        labels.append([float(row[f'{prefix}{i}']) for i in range(1, 11)])
    labels = np.array(labels)
    assert np.isin(labels, [0, 1]).all()
    return groups, labels.astype(np.uint8), n_manual


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    groups, labels, n_manual = read_test()
    selection_path = SEARCH / 'results/report.json'
    selection = json.loads(selection_path.read_text())
    configurations = {
        'previous_pair': selection['fixed'][0],
        **{f'best_{i}': selection['results'][str(i)]['best'] for i in (2, 3, 4)},
        'four_under_500_estimated': selection['results']['4']['best_under_estimated_limit'],
    }
    names = dict.fromkeys(name for config in configurations.values() for name in config['models'])
    print('START', time.strftime('%FT%T'), torch.cuda.get_device_name(), len(groups), list(names), flush=True)
    print('LOCKED', json.dumps({k: (v['models'], v['weights_pct']) for k, v in configurations.items()}), flush=True)
    branches = {}
    for name in names:
        if name == 'v2_safe':
            branch = V2Branch(V2, branches['cross'], 'FP16 safe')
        else:
            if name.startswith('tiny_'):
                MODELS[name] = (SEARCH / 'weights' / (name.removeprefix('tiny_') + '.pt'), None)
            branch = Branch(name, 'eager' if name.startswith('tiny_') else 'trt')
        branch.cpu_table = branch.table.cpu()
        for field in ('sha256', 'engine_sha256'):
            expected = selection['candidates'][name].get(field)
            if expected:
                assert branch.info[field] == expected, (name, field)
        branches[name] = branch

    streams = {name: torch.cuda.Stream() for name in branches}
    probabilities = np.empty((len(groups), len(names), 10), dtype=np.float32)
    work = iter(enumerate(groups.values()))
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=6) as pool:
        pending = deque()

        def enqueue():
            item = next(work, None)
            if item is not None:
                index, rows = item
                pending.append(pool.submit(prepare_study, rows, branches, 'draft', 448, index % 100 == 0))

        for _ in range(12):
            enqueue()
        for index in range(len(groups)):
            result = predict(pending.popleft().result(), branches, streams)
            if not np.isfinite(result).all() or not ((result >= 0) & (result <= 1)).all():
                raise ValueError(f'Invalid probabilities at study index {index}')
            probabilities[index] = result
            enqueue()
            if (index + 1) % 100 == 0 or index + 1 == len(groups):
                print('PROGRESS', index + 1, '/', len(groups), 'seconds', round(time.monotonic() - started, 1), flush=True)

    results = {}
    names = list(names)
    for name, config in configurations.items():
        indices = [names.index(branch) for branch in config['models']]
        weights = np.asarray(config['weights_pct'], dtype=np.float32) / 100
        fused = (probabilities[:, indices] * weights[None, :, None]).sum(axis=1)
        results[name] = dict(models=config['models'], weights_pct=config['weights_pct'],
                             validation_primary=config['primary'], **output_rows(fused, labels))
        print('SCORE', name, {k: results[name][k] for k in ('auroc', 'ap', 'primary')}, flush=True)

    np.savez_compressed('predictions.npz', study_ids=list(groups), labels=labels,
                        names=names, probabilities=probabilities)
    write_atomic(Path('report.json'), dict(
        studies=len(groups), images=2218, manual_labels=n_manual, mapped_labels=len(groups) - n_manual,
        label_policy='Existing mapped test, manual labels preferred when available',
        inference='PIL draft with target 448, same geometry and selection as validation search, no TTA',
        test_weights_fixed=True, validation_selection_sha256=digest(selection_path),
        label_sha256=digest(LABELS), branches={k: v.info for k, v in branches.items()},
        results=results,
    ))
    write_atomic(Path('COMPLETE.json'), dict(studies=len(groups), combinations=list(results)))
    print('COMPLETE', time.strftime('%FT%T'), flush=True)


if __name__ == '__main__':
    main()
