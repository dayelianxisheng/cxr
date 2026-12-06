import csv
import random
from collections import defaultdict
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset, get_worker_info

from lib.image_similarity import suppress_near_duplicate_rows


VIEW_TO_ID = {
    "": 0,
    "UNKNOWN": 0,
    "PA": 1,
    "AP": 2,
    "LATERAL": 3,
    "LAT": 3,
    "LL": 3,
}


def seed_study_worker(worker_id: int) -> None:
    # PyTorch seeds global random generators, but not Dataset.random.Random instances.
    worker = get_worker_info()
    if worker is not None:
        worker.dataset.rng.seed(worker.seed)


def _label_columns(fieldnames: list[str], num_classes: int) -> list[str]:
    expected = [f"class_{index}" for index in range(num_classes)]
    missing = [column for column in expected if column not in fieldnames]
    if missing:
        raise ValueError(
            "manifest must contain class_0..class_"
            f"{num_classes - 1}; missing {', '.join(missing)}"
        )
    return expected


class StudyDataset(Dataset):
    """Loads a normalized manifest with one row per image and labels per study."""

    def __init__(
        self,
        csv_path: Path,
        image_root: Path,
        transform,
        num_classes: int = 10,
        max_images: int = 3,
        train: bool = False,
        labeled: bool = True,
        seed: int = 42,
        limit: int | None = None,
        view_dropout_probability: float = 0.0,
        auxiliary_view_dropout_probability: float = 0.0,
        robust_view_labels: bool = False,
        hard_study_ids: set[str] | None = None,
        ap_multi_transform=None,
        ap_multi_view_dropout_probability: float = 0.0,
        ap_multi_near_duplicate_suppression: bool = False,
        near_duplicate_hamming_threshold: int = 4,
        near_duplicate_correlation_threshold: float = 0.995,
        ap_only_transform=None,
        unknown_scanned_transform=None,
        single_image_transform=None,
        single_image_dual_augmentation: bool = False,
    ) -> None:
        if limit is not None and limit < 1:
            raise ValueError("limit must be positive")
        if not 0 <= view_dropout_probability <= 1:
            raise ValueError("view_dropout_probability must be in [0, 1]")
        if not 0 <= auxiliary_view_dropout_probability <= 1:
            raise ValueError("auxiliary_view_dropout_probability must be in [0, 1]")
        if not 0 <= ap_multi_view_dropout_probability <= 1:
            raise ValueError("ap_multi_view_dropout_probability must be in [0, 1]")
        if not 0 <= near_duplicate_hamming_threshold <= 64:
            raise ValueError("near_duplicate_hamming_threshold must be in [0, 64]")
        if not 0 <= near_duplicate_correlation_threshold <= 1:
            raise ValueError("near_duplicate_correlation_threshold must be in [0, 1]")
        with csv_path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                raise ValueError(f"empty manifest: {csv_path}")
            required = {"Study_id", "image_path"}
            missing = required.difference(reader.fieldnames)
            if missing:
                raise ValueError(f"manifest missing columns: {', '.join(sorted(missing))}")
            label_columns = _label_columns(reader.fieldnames, num_classes) if labeled else []
            grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
            labels: dict[str, torch.Tensor] = {}
            for row in reader:
                study_id = row["Study_id"].strip()
                if not study_id:
                    raise ValueError("Study_id cannot be empty")
                grouped[study_id].append(row)
                current = torch.tensor(
                    [float(row[column]) for column in label_columns], dtype=torch.float32
                ) if labeled else torch.zeros(num_classes, dtype=torch.float32)
                if study_id in labels and not torch.equal(labels[study_id], current):
                    raise ValueError(f"inconsistent labels inside Study_id={study_id}")
                labels[study_id] = current

        self.image_root = image_root
        self.transform = transform
        self.max_images = max_images
        self.train = train
        self.view_dropout_probability = view_dropout_probability
        self.auxiliary_view_dropout_probability = auxiliary_view_dropout_probability
        self.robust_view_labels = robust_view_labels
        self.hard_study_ids = hard_study_ids or set()
        self.ap_multi_transform = ap_multi_transform
        self.ap_multi_view_dropout_probability = ap_multi_view_dropout_probability
        self.ap_only_transform = ap_only_transform
        self.unknown_scanned_transform = unknown_scanned_transform
        self.single_image_transform = single_image_transform
        self.single_image_dual_augmentation = single_image_dual_augmentation
        self.rng = random.Random(seed)
        self.study_ids = sorted(grouped)[:limit]
        self.labels = labels
        # Determine eligibility before random view selection or truncation.
        lateral = {"LATERAL", "LAT", "LL"}
        frontal = {"AP", "PA"}
        self.subgroups = {}
        for sid, rows in grouped.items():
            views = [row.get("ViewPosition", "").strip().upper() for row in rows]
            view_set = set(views)
            has_frontal = any(view in frontal for view in views)
            has_lateral = any(view in lateral for view in views)
            has_unknown = any(view not in frontal | lateral for view in views)
            self.subgroups[sid] = {
                "AP_only": bool(views) and all(view == "AP" for view in views),
                "PA_only": bool(views) and all(view == "PA" for view in views),
                "lateral_only": bool(views) and all(view in lateral for view in views),
                "frontal_only": bool(views) and all(view in frontal for view in views),
                "has_lateral": has_lateral,
                "single_image": len(rows) == 1,
                "multi_image": len(rows) > 1,
                "three_plus_images": len(rows) >= 3,
                "mixed_views": len(view_set) > 1,
                "unknown_view": has_unknown,
                "portable_AP_single": len(rows) == 1 and views == ["AP"],
                "AP_multi": len(rows) > 1 and bool(views) and all(view == "AP" for view in views),
                "standard_frontal_lateral": has_frontal and has_lateral and not has_unknown,
                "unknown_scanned_domain": has_unknown,
            }
        self.duplicate_suppression_stats = {
            "eligible_studies": 0,
            "changed_studies": 0,
            "removed_views": 0,
            "hamming_threshold": near_duplicate_hamming_threshold,
            "correlation_threshold": near_duplicate_correlation_threshold,
        }
        if ap_multi_near_duplicate_suppression:
            for sid in self.study_ids:
                if not self.subgroups[sid]["AP_multi"]:
                    continue
                self.duplicate_suppression_stats["eligible_studies"] += 1
                filtered, removed = suppress_near_duplicate_rows(
                    grouped[sid], self.image_root, near_duplicate_hamming_threshold,
                    near_duplicate_correlation_threshold,
                )
                if removed:
                    grouped[sid] = filtered
                    self.duplicate_suppression_stats["changed_studies"] += 1
                    self.duplicate_suppression_stats["removed_views"] += removed
        self.rows = grouped

    def __len__(self) -> int:
        return len(self.study_ids)

    def _select_rows(self, rows: list[dict[str, str]]) -> list[dict[str, str]]:
        if self.max_images >= 999:
            # All actual images, deterministic order shared by train/validation.
            return sorted(rows, key=lambda r: (r.get("ViewPosition", ""), r["image_path"]))
        if self.train and len(rows) > 1 and self.rng.random() < self.view_dropout_probability:
            return [self.rng.choice(rows)]
        selected = list(rows)
        if self.train and self.auxiliary_view_dropout_probability > 0:
            frontal = [
                row for row in selected
                if row.get("ViewPosition", "").strip().upper() in {"AP", "PA"}
            ]
            auxiliary = [row for row in selected if row not in frontal]
            selected = frontal + [
                row for row in auxiliary
                if self.rng.random() >= self.auxiliary_view_dropout_probability
            ]
            if not selected:
                selected = [self.rng.choice(rows)]
        if len(selected) <= self.max_images:
            return selected
        if self.train:
            frontal = [
                row for row in selected
                if row.get("ViewPosition", "").strip().upper() in {"AP", "PA"}
            ]
            kept = frontal[: self.max_images]
            remaining = [row for row in selected if row not in kept]
            kept.extend(self.rng.sample(
                remaining, min(len(remaining), self.max_images - len(kept)),
            ))
            return kept
        return selected[: self.max_images]

    def __getitem__(self, index: int) -> dict:
        study_id = self.study_ids[index]
        rows = self._select_rows(self.rows[study_id])
        is_ap_multi = self.subgroups[study_id]["AP_multi"]
        if (
            self.train
            and is_ap_multi
            and len(rows) > 1
            and self.rng.random() < self.ap_multi_view_dropout_probability
        ):
            rows = [self.rng.choice(rows)]
        if self.train and self.single_image_dual_augmentation and self.subgroups[study_id]["single_image"]:
            rows = [rows[0], rows[0]]
        if self.subgroups[study_id]["unknown_scanned_domain"] and self.unknown_scanned_transform:
            transform = self.unknown_scanned_transform
        elif is_ap_multi and self.ap_multi_transform:
            transform = self.ap_multi_transform
        elif self.subgroups[study_id]["AP_only"] and self.ap_only_transform:
            transform = self.ap_only_transform
        elif self.subgroups[study_id]["single_image"] and self.single_image_transform:
            transform = self.single_image_transform
        else:
            transform = self.transform
        original_rows = self.rows[study_id]
        original_views = [
            row.get("ViewPosition", "").strip().upper() for row in original_rows
        ]
        lateral = {"LATERAL", "LAT", "LL"}
        suspicious_single_label_multi = len(original_rows) > 1 and (
            all(view == "PA" for view in original_views)
            or all(view in lateral for view in original_views)
        )
        images, view_ids = [], []
        for row in rows:
            path = self.image_root / row["image_path"]
            with Image.open(path) as image:
                tensors = transform(image.convert("L"))
                tensors = tensors if isinstance(tensors, list) else [tensors]
                images.extend(tensors)
            view = row.get("ViewPosition", "").strip().upper()
            view_ids.extend([
                4 if self.robust_view_labels and suspicious_single_label_multi
                else VIEW_TO_ID.get(view, 4)
            ] * len(tensors))
        return {
            "study_id": study_id,
            "images": torch.stack(images),
            "view_ids": torch.tensor(view_ids, dtype=torch.long),
            "targets": self.labels[study_id],
            "ap_only": self.subgroups[study_id]["AP_only"],
            "is_hard": study_id in self.hard_study_ids,
            "subgroups": self.subgroups[study_id],
        }


def collate_studies(samples: list[dict]) -> dict:
    if not samples:
        raise ValueError("cannot collate an empty batch")
    batch_size = len(samples)
    max_views = max(sample["images"].shape[0] for sample in samples)
    channels, height, width = samples[0]["images"].shape[1:]
    images = torch.zeros(batch_size, max_views, channels, height, width)
    view_ids = torch.zeros(batch_size, max_views, dtype=torch.long)
    view_mask = torch.zeros(batch_size, max_views, dtype=torch.bool)
    for index, sample in enumerate(samples):
        count = sample["images"].shape[0]
        images[index, :count] = sample["images"]
        view_ids[index, :count] = sample["view_ids"]
        view_mask[index, :count] = True
    return {
        "study_ids": [sample["study_id"] for sample in samples],
        "images": images,
        "view_ids": view_ids,
        "view_mask": view_mask,
        "targets": torch.stack([sample["targets"] for sample in samples]),
        "ap_only": torch.tensor([sample.get("ap_only", False) for sample in samples], dtype=torch.bool),
        "is_hard": torch.tensor([sample.get("is_hard", False) for sample in samples], dtype=torch.bool),
        "subgroups": {
            name: torch.tensor(
                [sample.get("subgroups", {}).get(name, False) for sample in samples],
                dtype=torch.bool,
            )
            for name in samples[0].get("subgroups", {})
        },
    }
