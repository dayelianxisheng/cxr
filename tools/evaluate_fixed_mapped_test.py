"""Evaluate a fixed checkpoint against existing study-level mapped labels; no fitting."""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader


def main():
    p = argparse.ArgumentParser()
    for name in ('solution', 'checkpoint', 'manifest', 'image-root', 'labels', 'output'):
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--threads', type=int, default=8)
    p.add_argument('--device', choices=('cpu','cuda'), default='cpu')
    p.add_argument('--hflip-tta', action='store_true')
    p.add_argument('--tta-level', type=int, choices=(1, 2, 3), default=None)
    a = p.parse_args()
    level = a.tta_level if a.tta_level is not None else (2 if a.hflip_tta else 1)
    if a.hflip_tta and level != 2:
        p.error('--hflip-tta conflicts with --tta-level')
    torch.set_num_threads(a.threads)
    sys.path.insert(0, str(a.solution.resolve()))
    from lib.config import ModelConfig
    from lib.modeling import StudyClassifier
    from lib.dataset import StudyDataset, collate_studies
    from lib.transforms import make_transforms
    from lib.metrics import multilabel_metrics
    from lib.tta import apply_tta, TTA_LEVELS, tta_description
    a.output.mkdir(parents=True, exist_ok=False)
    rows = list(csv.DictReader(a.manifest.open()))
    for row in rows:
        if not (a.image_root / row['image_path']).is_file():
            raise FileNotFoundError(row['image_path'])
    label_rows = list(csv.DictReader(a.labels.open()))
    labels = {r['challenge_study_id']: r for r in label_rows}
    assert len(labels) == len(label_rows), 'duplicate label study'
    assert set(labels) == {r['Study_id'] for r in rows}, 'study coverage mismatch'
    state = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    cfg = ModelConfig(**state['config'])
    model = StudyClassifier(cfg, pretrained=False).eval()
    model.load_state_dict(state['model_state_dict'], strict=True)
    model.to(a.device)
    ds = StudyDataset(a.manifest, a.image_root, make_transforms(cfg.image_size, train=False,
        normalization=cfg.normalization, resize_mode=cfg.resize_mode, geometry='none'),
        num_classes=cfg.num_classes, max_images=cfg.max_images, train=False, labeled=False)
    loader = DataLoader(ds, batch_size=1, num_workers=2, collate_fn=collate_studies)
    print(json.dumps({'epoch':state['epoch'], 'validation_primary':state['official_primary'],
        'images':len(rows), 'studies':len(ds), 'device':a.device, 'precision':('float16' if a.device=='cuda' else 'bfloat16'), 'tta_level':level}), flush=True)
    ids, predictions = [], []
    start = time.monotonic()
    with torch.inference_mode(), torch.autocast(a.device, dtype=torch.float16 if a.device=='cuda' else torch.bfloat16):
        for step,b in enumerate(loader,1):
            for key in ('images','view_ids','view_mask'):
                b[key] = b[key].to(a.device)
            parts = []
            for variant in TTA_LEVELS[level]:
                images = apply_tta(b['images'], variant, cfg.normalization)
                out = model(images, b['view_ids'], b['view_mask'])
                logits = out['logits'] if isinstance(out, dict) else out
                parts.append(logits.float().sigmoid())
            predictions.append(torch.stack(parts).mean(0).cpu().numpy())
            ids.extend(b['study_ids'])
            if step == 1 or step % 100 == 0 or step == len(loader):
                print(f'step={step}/{len(loader)} elapsed={time.monotonic()-start:.1f}s', flush=True)
    pred = np.concatenate(predictions)
    truth = np.asarray([[int(float(labels[s][f'manual_class_{c}' if labels[s]['manual_label_available']=='1' else f'class_{c}'])) for c in range(1,11)] for s in ids])
    assert np.isin(truth,[0,1]).all() and np.isfinite(pred).all()
    result = multilabel_metrics(truth,pred)
    result.update(studies=len(ids),images=len(rows),checkpoint=str(a.checkpoint),epoch=int(state['epoch']),
        checkpoint_sha256=hashlib.sha256(a.checkpoint.read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(a.manifest.read_bytes()).hexdigest(),
        labels_sha256=hashlib.sha256(a.labels.read_bytes()).hexdigest(),
        label_policy='manual preferred, otherwise existing mapped labels',precision=('cuda_float16' if a.device=='cuda' else 'cpu_bfloat16'),
        hflip_tta=(level == 2),tta_level=level,tta_description=tta_description(level),
        elapsed_seconds=time.monotonic()-start)
    np.savez_compressed(a.output/'predictions.npz',study_ids=ids,probabilities=pred,labels=truth)
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result),flush=True)

if __name__ == '__main__':
    main()
