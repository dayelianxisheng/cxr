"""Audit official development manifests and produce isolated training variants."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
from sklearn.model_selection import GroupKFold


def inspect_image(row):
    path = Path(row.image_path)
    raw_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as im:
        im.load()
        gray = im.convert('L')
        pixels = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
        small = np.asarray(gray.resize((9, 8)))
        dhash = np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()
        return dict(Study_id=row.Study_id, Subject_id=row.Subject_id, image_path=str(path),
                    sha256=raw_hash, pixel_sha256=pixels, dhash=dhash, width=im.width, height=im.height)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', type=Path, required=True)
    ap.add_argument('--valid', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    a, b = pd.read_csv(args.train), pd.read_csv(args.valid)
    classes = [f'class_{i}' for i in range(10)]
    report = {'inputs': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.train, args.valid]}}
    for key in ['Study_id', 'Subject_id', 'Dicom_id', 'image_path']:
        overlap = set(a[key]) & set(b[key])
        if overlap:
            raise ValueError(f'train/valid overlap in {key}: {len(overlap)}')
    for name, df in [('train', a), ('valid', b)]:
        if df[classes].isna().any().any() or not df[classes].isin([0, 1]).all().all():
            raise ValueError(f'{name}: non-binary labels')
        for col in classes + ['Subject_id', 'source']:
            if (df.groupby('Study_id')[col].nunique() != 1).any():
                raise ValueError(f'{name}: inconsistent study {col}')
        st = df.groupby('Study_id').first()
        if ((st[classes].sum() == 0) | (st[classes].sum() == len(st))).any():
            raise ValueError(f'{name}: missing positive/negative class')
        report[name] = dict(images=len(df), studies=len(st), patients=int(df.Subject_id.nunique()),
                            positive=st[classes].sum().astype(int).tolist(), sources=st.source.value_counts().to_dict(),
                            study_count_per_patient=st.Subject_id.value_counts().describe().to_dict())
    combined = pd.concat([a, b], ignore_index=True)
    print(f'audit decoding/hashing {len(combined)} actual images', flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=12) as pool:
        for i, row in enumerate(pool.map(inspect_image, combined.itertuples(index=False)), 1):
            rows.append(row)
            if i % 5000 == 0:
                print(f'audit images={i}/{len(combined)}', flush=True)
    image_info = pd.DataFrame(rows)
    image_info.to_csv(args.out/'image_audit.csv', index=False)
    train_ids = set(a.Study_id)
    image_info['split'] = np.where(image_info.Study_id.isin(train_ids), 'train', 'valid')
    for col in ['sha256', 'pixel_sha256']:
        cross = image_info.groupby(col).split.nunique()
        bad = cross[cross > 1]
        if len(bad):
            image_info[image_info[col].isin(bad.index)].to_csv(args.out/'cross_split_duplicates.csv', index=False)
            raise ValueError(f'{len(bad)} cross-split exact duplicates; audit required before training')
        report[col+'_duplicate_groups'] = int((image_info[col].value_counts() > 1).sum())
    # Similarity candidates are a review list, not evidence of duplicate identity.
    near = image_info[image_info.dhash.duplicated(keep=False)]
    near.to_csv(args.out/'near_duplicate_candidates.csv', index=False)
    report['dhash_candidate_images'] = len(near)
    # Keep identical image groups together even if their patient IDs differ.
    parent = {v: v for v in combined.Subject_id.unique()}
    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for _, group in image_info.groupby('pixel_sha256'):
        subjects = group.Subject_id.unique()
        for x in subjects[1:]:
            parent[root(x)] = root(subjects[0])
    studies = combined.groupby('Study_id', sort=True).first().reset_index()
    groups = studies.Subject_id.map(lambda x: root(x))
    fold_reports = []
    for fold, (tr, va) in enumerate(GroupKFold(3).split(studies, groups=groups)):
        tr_ids, va_ids = set(studies.iloc[tr].Study_id), set(studies.iloc[va].Study_id)
        train, valid = combined[combined.Study_id.isin(tr_ids)], combined[combined.Study_id.isin(va_ids)]
        assert not set(train.Subject_id) & set(valid.Subject_id)
        for name, df in [('train', train), ('valid', valid)]:
            positives = df.groupby('Study_id').first()[classes].sum()
            assert (positives > 0).all() and (positives < df.Study_id.nunique()).all()
            df.to_csv(args.out/f'fold{fold}_{name}.csv', index=False)
        fold_reports.append(dict(fold=fold, train_studies=len(tr), valid_studies=len(va),
                                 valid_positive=studies.iloc[va][classes].sum().astype(int).tolist()))
    report['folds'] = fold_reports
    for source in sorted(a.source.unique()):
        a[a.source.eq(source)].to_csv(args.out/f'{source}.csv', index=False)
    # Worst-view-count real batch is used for smoke tests, never a training split.
    largest = a.groupby('Study_id').size().sort_values(ascending=False).index[:32]
    a[a.Study_id.isin(largest)].to_csv(args.out/'smoke_train.csv', index=False)
    report['manifest_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in args.out.glob('*.csv') if p.name not in {'image_audit.csv','near_duplicate_candidates.csv'}}
    report['passed'] = True
    (args.out/'audit.json').write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
