"""Run a paired evaluation of the prior TensorRT latency winners."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path, PureWindowsPath
import sys
import time

import numpy as np
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
import torch

sys.path.insert(0, '/root/autodl-tmp/cxr_latency_benchmark_20261204')
from benchmark_compact import Branch, CASES, VIEWS, digest


SOURCE_ROOT = PureWindowsPath('E:/data/datasets/cxr_methods_20261203')
CLASSES = tuple(f'class_{i}' for i in range(10))


def read_studies(dataset):
    manifest = dataset / 'valid_manifest.csv'
    groups, targets = {}, {}
    with manifest.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        study = row['Study_id']
        path = dataset.joinpath(*PureWindowsPath(row['image_path']).relative_to(SOURCE_ROOT).parts)
        if not path.is_file():
            raise FileNotFoundError(path)
        row['local_path'] = path
        groups.setdefault(study, []).append(row)
        label = tuple(int(row[column]) for column in CLASSES)
        if targets.setdefault(study, label) != label:
            raise ValueError(f'Inconsistent labels for {study}')
    assert len(rows) == 2568 and len(groups) == 1559
    assert all(len({r['Subject_id'] for r in group}) == 1 for group in groups.values())
    assert all(len({r['Dicom_id'] for r in group}) == len(group) for group in groups.values())
    labels = np.array(list(targets.values()), dtype=np.uint8)
    assert np.isin(labels, [0, 1]).all()
    known = dataset.parent / 'reference_val_predictions.npz'
    if known.exists():
        with np.load(known, allow_pickle=False) as data:
            label_lookup = dict(zip(data['study_ids'].astype(str), data['labels'], strict=True))
        assert set(label_lookup) == set(groups), 'Validation group coverage differs from reference'
        assert np.array_equal(labels, np.array([label_lookup[sid] for sid in groups])), 'Reference label mismatch'
    return groups, labels, digest(manifest), known.exists()


def output_rows(predictions, labels):
    auc = roc_auc_score(labels[:, :9], predictions[:, :9], average=None)
    ap = average_precision_score(labels[:, :9], predictions[:, :9], average=None)
    result = dict(auroc=float(auc.mean()), ap=float(ap.mean()),
                  primary=float((auc.mean() + ap.mean()) / 2))
    result['per_class'] = [
        dict(label_index=i, positives=int(labels[:, i].sum()), auroc=float(auc[i]), ap=float(ap[i]))
        for i in range(9)
    ]
    return result


def prepare_study(rows, branches, decode, target_size, check):
    selected = {name: branch.select(rows) for name, branch in branches.items()}
    work = {}
    for name, branch in branches.items():
        for row in selected[name]:
            _, transforms = work.setdefault(row['Dicom_id'], (row, {}))
            transforms[branch.key] = branch
    decoded = {}
    for image_id, (row, transforms) in work.items():
        pixels = {}
        with Image.open(row['local_path']) as source:
            if decode == 'draft':
                source.draft('L', (target_size, target_size))
            image = source.convert('L')
        for key, branch in transforms.items():
            pixels[key] = np.array(branch.geometry(image), dtype=np.uint8)
            if check:
                expected = branch.transform(image)
                actual = branch.cpu_table[torch.from_numpy(pixels[key]).long()].permute(2, 0, 1)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        decoded[image_id] = pixels
    prepared, selection_keys = {}, {}
    for name, branch in branches.items():
        seq = selected[name]
        image_ids = tuple(row['Dicom_id'] for row in seq)
        key = (branch.key, image_ids)
        selection_keys[name] = key
        if key not in prepared:
            gray = torch.from_numpy(np.stack([decoded[i][branch.key] for i in image_ids]))
            views = torch.tensor([VIEWS.get(row['ViewPosition'].strip().upper(), 4) for row in seq])
            prepared[key] = gray, views
    return prepared, selection_keys


def predict_one(payload, branches, streams):
    prepared, selection_keys = payload
    inputs, probabilities = {}, {}
    main = torch.cuda.current_stream()
    for name, branch in branches.items():
        key = selection_keys[name]
        if key not in inputs:
            grayscale, views = prepared[key]
            normalized = branch.table[grayscale.cuda().long()].permute(0, 3, 1, 2).contiguous()
            inputs[key] = normalized, views.cuda()
        stream = streams[name]
        stream.wait_stream(main)
        with torch.cuda.stream(stream):
            probabilities[name] = branch.execute(*inputs[key])
    for stream in streams.values():
        main.wait_stream(stream)
    outputs = torch.stack([
        torch.stack([probabilities[name] * weight for name, weight in combination.items()]).sum(0)
        for combination in CASES.values()
    ]).cpu().numpy()
    if not (np.isfinite(outputs).all() and np.all((outputs >= 0) & (outputs <= 1))):
        raise ValueError('Invalid engine probabilities')
    return outputs


def write_atomic(path, data):
    stage = path.with_suffix('.tmp')
    stage.write_text(json.dumps(data, indent=2) + '\n')
    stage.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    print(time.strftime('%FT%T'), 'START', sys.argv, torch.cuda.get_device_name(), flush=True)
    groups, labels, manifest_sha, checked_labels = read_studies(args.data)
    print('AUDIT', len(groups), 'studies', 'mean macro over first nine classes', 'reference_labels_checked', checked_labels, flush=True)
    ids = np.array(list(groups))
    names = dict.fromkeys(name for ensemble in CASES.values() for name in ensemble)
    branches = {name: Branch(name, 'trt') for name in names}
    for branch in branches.values():
        branch.cpu_table = branch.table.cpu()
    streams = {name: torch.cuda.Stream() for name in branches}
    target_size = max(branch.size for branch in branches.values())
    results = dict(studies=len(groups), images=sum(map(len, groups.values())),
                   target_size=target_size, manifest_sha256=manifest_sha, weights=CASES,
                   reference_labels_checked=checked_labels,
                   engines={name: branch.info for name, branch in branches.items()}, scores={})
    predictions = {}
    for decode in ('full', 'draft'):
        path = args.out / f'{decode}_predictions.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                assert np.array_equal(saved['study_ids'], ids)
                assert np.array_equal(saved['labels'], labels)
                assert saved['manifest_sha256'].item() == manifest_sha
                predictions[decode] = saved['probabilities']
        else:
            started = time.monotonic()
            output = np.empty((len(ids), len(CASES), len(CLASSES)), dtype=np.float32)
            work = iter(enumerate(groups.values()))
            with ThreadPoolExecutor(max_workers=args.workers) as executor:
                futures = deque()
                def enqueue():
                    item = next(work, None)
                    if item is not None:
                        index, rows = item
                        futures.append(executor.submit(
                            prepare_study, rows, branches, decode, target_size, index % 100 == 0,
                        ))
                for _ in range(2 * args.workers):
                    enqueue()
                for i, study_id in enumerate(ids):
                    try:
                        output[i] = predict_one(futures.popleft().result(), branches, streams)
                    except Exception as error:
                        raise RuntimeError(f'{decode}: failed on validation study {study_id}') from error
                    enqueue()
                    if (i + 1) % 100 == 0 or i + 1 == len(ids):
                        print('PROGRESS', decode, i + 1, '/', len(ids), 'seconds',
                              round(time.monotonic() - started, 1), flush=True)
            stage = path.with_suffix('.partial.npz')
            np.savez_compressed(stage, study_ids=ids, labels=labels, probabilities=output,
                                manifest_sha256=manifest_sha)
            stage.replace(path)
            predictions[decode] = output
        results['scores'][decode] = {
            group: output_rows(predictions[decode][:, idx], labels)
            for idx, group in enumerate(CASES)
        }
        print('SCORES', decode, json.dumps({k: {m: v[m] for m in ('auroc', 'ap', 'primary')}
                                            for k, v in results['scores'][decode].items()}), flush=True)
        write_atomic(args.out / 'report.json', results)
    results['difference_draft_minus_full'] = {}
    for idx, group in enumerate(CASES):
        full = results['scores']['full'][group]
        draft = results['scores']['draft'][group]
        difference = np.abs(predictions['draft'][:, idx] - predictions['full'][:, idx])
        results['difference_draft_minus_full'][group] = {
            **{k: draft[k] - full[k] for k in ('auroc', 'ap', 'primary')},
            'max_abs_probability': float(difference.max()), 'mean_abs_probability': float(difference.mean()),
            'per_class': [
                dict(label_index=i, auroc=b['auroc'] - a['auroc'], ap=b['ap'] - a['ap'])
                for i, (a, b) in enumerate(zip(full['per_class'], draft['per_class'], strict=True))
            ],
        }
    write_atomic(args.out / 'report.json', results)
    write_atomic(args.out / 'COMPLETE.json', dict(studies=len(groups), modes=['full', 'draft'], cases=list(CASES)))
    print(time.strftime('%FT%T'), 'COMPLETE', flush=True)


if __name__ == '__main__':
    main()
