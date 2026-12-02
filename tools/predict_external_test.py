#!/usr/bin/env python3
"""Cache study-level probabilities for one trained solution checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--hflip-tta", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    solution_dir = args.solution_dir.resolve()
    sys.path.insert(0, str(solution_dir))
    from lib.config import ModelConfig
    from lib.dataset import StudyDataset, collate_studies
    from lib.modeling import StudyClassifier
    from lib.transforms import make_transforms

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModelConfig(**checkpoint["config"])
    model = StudyClassifier(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()

    transform = make_transforms(
        config.image_size,
        train=False,
        normalization=config.normalization,
        resize_mode=config.resize_mode,
        geometry="none",
    )
    dataset = StudyDataset(
        args.manifest,
        args.image_root,
        transform,
        num_classes=config.num_classes,
        max_images=config.max_images,
        train=False,
        labeled=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        collate_fn=collate_studies,
    )

    study_ids: list[str] = []
    probability_parts: list[np.ndarray] = []
    started = time.perf_counter()
    with torch.inference_mode():
        for step, batch in enumerate(loader, 1):
            images = batch["images"].cuda(non_blocking=True)
            view_ids = batch["view_ids"].cuda(non_blocking=True)
            view_mask = batch["view_mask"].cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16):
                result = model(images, view_ids, view_mask)
                logits = result["logits"] if isinstance(result, dict) else result
                probabilities = torch.sigmoid(logits.float())
                if args.hflip_tta:
                    flipped = model(torch.flip(images, dims=(-1,)), view_ids, view_mask)
                    flipped_logits = flipped["logits"] if isinstance(flipped, dict) else flipped
                    probabilities = 0.5 * (
                        probabilities + torch.sigmoid(flipped_logits.float())
                    )
            study_ids.extend(batch["study_ids"])
            probability_parts.append(probabilities.cpu().numpy())
            if step % 50 == 0 or step == len(loader):
                print(
                    f"{args.checkpoint.parent.name}: {step}/{len(loader)} "
                    f"studies={len(study_ids)} elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )

    probabilities = np.concatenate(probability_parts).astype(np.float32, copy=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        study_ids=np.asarray(study_ids),
        probabilities=probabilities,
        solution=str(solution_dir.name),
        checkpoint=str(args.checkpoint),
        checkpoint_epoch=int(checkpoint.get("epoch", -1)),
        validation_official_primary=float(checkpoint.get("official_primary", np.nan)),
        hflip_tta=bool(args.hflip_tta),
    )
    metadata = {
        "solution": solution_dir.name,
        "checkpoint": str(args.checkpoint),
        "output": str(args.output),
        "studies": len(study_ids),
        "image_size": config.image_size,
        "max_images": config.max_images,
        "batch_size": args.batch_size,
        "hflip_tta": args.hflip_tta,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
