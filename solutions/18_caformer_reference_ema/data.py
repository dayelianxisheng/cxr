"""Study-isolated final-round manifests and the supplied augmentation recipe."""
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode

FRONTAL = {'AP', 'PA'}
VIEWS = {'': 0, 'UNKNOWN': 0, 'PA': 1, 'AP': 2, 'LATERAL': 3, 'LAT': 3, 'LL': 3}


def select_rows(rows, train=False):
    ordered = sorted(rows, key=lambda r: str(r.get('Dicom_id', '')))
    front = [r for r in ordered if r.get('ViewPosition', '').upper() in FRONTAL]
    other = [r for r in ordered if r.get('ViewPosition', '').upper() not in FRONTAL]
    if train:
        random.shuffle(front)
        random.shuffle(other)
    result = (front + other)[:3]
    if train and len(result) > 1:
        kept = [r for r in result if r.get('ViewPosition', '').upper() in FRONTAL or random.random() >= .2]
        result = kept or result[:1]
    return result


class CXRTransform:
    def __init__(self, train=False, size=384):
        self.train, self.size = train, size
        self.affine = T.RandomAffine(3, translate=(.015, .015), scale=(.98, 1.02),
                                    interpolation=InterpolationMode.BILINEAR, fill=0)
        self.normalize = T.Normalize((.485, .456, .406), (.229, .224, .225))

    def __call__(self, image, view=''):
        image = image.convert('L')
        ratio = self.size / max(image.size)
        image = image.resize(tuple(max(1, round(v * ratio)) for v in image.size), Image.Resampling.BICUBIC)
        square = Image.new('L', (self.size, self.size), 0)
        square.paste(image, ((self.size - image.width) // 2, (self.size - image.height) // 2))
        image = square
        if self.train:
            image = self.affine(image)
            if view.upper() in FRONTAL and random.random() < .5:
                image = ImageOps.mirror(image)
            image = ImageEnhance.Brightness(image).enhance(random.uniform(.9, 1.1))
            image = ImageEnhance.Contrast(image).enhance(random.uniform(.85, 1.15))
            if random.random() < .4:
                gamma = random.uniform(.8, 1.2)
                image = image.point([round(255 * (v / 255) ** gamma) for v in range(256)])
        return self.normalize(T.functional.to_tensor(image.convert('RGB')))


def load_groups(csv_path):
    groups = defaultdict(list)
    with Path(csv_path).open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            groups[row['Study_id']].append(row)
    if not groups:
        raise ValueError(f'Empty metadata: {csv_path}')
    for sid, rows in groups.items():
        if len({r['Subject_id'] for r in rows}) != 1:
            raise ValueError(f'Study belongs to multiple patients: {sid}')
        if 'Predict_class' in rows[0]:
            label_sets = {tuple(sorted(int(v) for v in r['Predict_class'].split(';') if v.strip())) for r in rows}
            if len(label_sets) != 1:
                raise ValueError(f'Inconsistent study labels: {sid}')
    return groups


def audit_splits(train_csv, valid_csv):
    train, valid = load_groups(train_csv), load_groups(valid_csv)
    ts = {r['Subject_id'] for rows in train.values() for r in rows}
    vs = {r['Subject_id'] for rows in valid.values() for r in rows}
    if set(train) & set(valid) or ts & vs:
        raise ValueError('Train/validation study or patient overlap; refusing to train')
    return dict(train_studies=len(train), valid_studies=len(valid), train_patients=len(ts),
                valid_patients=len(vs), patient_overlap=0, test_used=False,
                train_csv_sha256=hashlib.sha256(Path(train_csv).read_bytes()).hexdigest(),
                valid_csv_sha256=hashlib.sha256(Path(valid_csv).read_bytes()).hexdigest())


class StudyDataset(Dataset):
    def __init__(self, manifest, train=False, size=384):
        self.groups = load_groups(manifest)
        self.ids = sorted(self.groups)
        self.train = train
        self.size = size
        self.transform = CXRTransform(train, size)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        sid = self.ids[index]
        rows = select_rows(self.groups[sid], self.train)
        images = torch.zeros(3, 3, self.size, self.size)
        views, mask = torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.bool)
        for i, row in enumerate(rows):
            view = row.get('ViewPosition', '').upper()
            with Image.open(row['image_path']) as image:
                images[i] = self.transform(image, view)
            views[i], mask[i] = VIEWS.get(view, 4), True
        y = torch.zeros(10)
        for value in rows[0]['Predict_class'].split(';'):
            if value.strip():
                label = int(value)
                if not 1 <= label <= 10:
                    raise ValueError(f'Invalid label: {label}')
                y[label - 1] = 1
        return images, views, mask, y, sid
