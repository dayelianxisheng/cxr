#!/usr/bin/env python3
"""Rank cached test predictions and search stable global ensemble weights."""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedKFold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--greedy-steps", type=int, default=50)
    parser.add_argument("--cv-repeats", type=int, default=5)
    return parser.parse_args()


def read_labels(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = {row["challenge_study_id"]: row for row in csv.DictReader(stream)}
    study_ids = sorted(rows)
    labels = []
    for study_id in study_ids:
        row = rows[study_id]
        manual = row["manual_label_available"] == "1"
        labels.append([
            int(float(row[f"manual_class_{class_id}" if manual else f"class_{class_id}"]))
            for class_id in range(1, 11)
        ])
    return study_ids, np.asarray(labels, dtype=np.int8)


def aucs(labels: np.ndarray, probabilities: np.ndarray, indices=None) -> np.ndarray:
    if indices is None:
        indices = np.arange(len(labels))
    values = []
    for class_index in range(labels.shape[1]):
        y = labels[indices, class_index]
        values.append(
            roc_auc_score(y, probabilities[indices, class_index])
            if len(np.unique(y)) == 2 else np.nan
        )
    return np.asarray(values, dtype=float)


def metrics(labels: np.ndarray, probabilities: np.ndarray, indices=None) -> dict[str, float]:
    if indices is None:
        indices = np.arange(len(labels))
    class_auc = aucs(labels, probabilities, indices)
    class_ap = []
    for class_index in range(labels.shape[1]):
        y = labels[indices, class_index]
        class_ap.append(
            average_precision_score(y, probabilities[indices, class_index])
            if len(np.unique(y)) == 2 else np.nan
        )
    class_ap = np.asarray(class_ap, dtype=float)
    macro_auc_9 = float(np.nanmean(class_auc[:9]))
    macro_ap_9 = float(np.nanmean(class_ap[:9]))
    return {
        "macro_auc_10": float(np.nanmean(class_auc)),
        "macro_auc_9": macro_auc_9,
        "macro_ap_9": macro_ap_9,
        "official_primary": 0.5 * (macro_auc_9 + macro_ap_9),
    }


def score(labels: np.ndarray, probabilities: np.ndarray, indices=None) -> float:
    return metrics(labels, probabilities, indices)["macro_auc_10"]


def greedy_weights(
    labels: np.ndarray,
    predictions: np.ndarray,
    indices: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, float]:
    model_count = predictions.shape[0]
    single = [score(labels, predictions[index], indices) for index in range(model_count)]
    first = int(np.argmax(single))
    counts = np.zeros(model_count, dtype=np.int64)
    counts[first] = 1
    current_sum = predictions[first].copy()
    best_counts = counts.copy()
    best_score = single[first]
    for step_index in range(2, steps + 1):
        candidate_scores = [
            score(labels, (current_sum + predictions[index]) / step_index, indices)
            for index in range(model_count)
        ]
        selected = int(np.argmax(candidate_scores))
        current_sum += predictions[selected]
        counts[selected] += 1
        if candidate_scores[selected] > best_score + 1e-12:
            best_score = candidate_scores[selected]
            best_counts = counts.copy()
    return best_counts / best_counts.sum(), float(best_score)


def weighted_prediction(predictions: np.ndarray, weights: np.ndarray) -> np.ndarray:
    return np.tensordot(weights, predictions, axes=(0, 0))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study_ids, labels = read_labels(args.labels)
    model_names, matrices = [], []
    rejected = []
    fingerprints: dict[str, str] = {}
    for path in sorted(args.predictions.glob("*.npz")):
        archive = np.load(path, allow_pickle=True)
        if not {"study_ids", "probabilities"}.issubset(archive.files):
            rejected.append({"path": str(path), "reason": "missing arrays"})
            continue
        source_ids = [str(value) for value in archive["study_ids"]]
        index = {study_id: position for position, study_id in enumerate(source_ids)}
        if set(index) != set(study_ids):
            rejected.append({"path": str(path), "reason": f"study mismatch {len(index)}"})
            continue
        matrix = np.asarray(archive["probabilities"], dtype=np.float64)
        if matrix.shape != (len(study_ids), 10):
            rejected.append({"path": str(path), "reason": f"shape {matrix.shape}"})
            continue
        matrix = matrix[[index[study_id] for study_id in study_ids]]
        fingerprint = hashlib.sha256(np.round(matrix, 10).tobytes()).hexdigest()
        if fingerprint in fingerprints:
            rejected.append({
                "path": str(path),
                "reason": f"exact duplicate of {fingerprints[fingerprint]}",
            })
            continue
        fingerprints[fingerprint] = path.stem
        model_names.append(path.stem)
        matrices.append(matrix)
    if len(matrices) < 2:
        raise RuntimeError(f"need at least two valid models, found {len(matrices)}")
    predictions = np.stack(matrices)

    single_rows = []
    for name, matrix in zip(model_names, predictions):
        single_rows.append({"model": name, **metrics(labels, matrix)})
    single_rows.sort(key=lambda row: row["macro_auc_10"], reverse=True)
    write_csv(args.output / "single_models.csv", single_rows)

    full_weights, full_search_score = greedy_weights(
        labels, predictions, np.arange(len(labels)), args.greedy_steps
    )
    full_metrics = metrics(labels, weighted_prediction(predictions, full_weights))

    splitter = RepeatedKFold(
        n_splits=5, n_repeats=args.cv_repeats, random_state=20261202
    )
    fold_weights, fold_rows = [], []
    for fold, (train_indices, valid_indices) in enumerate(splitter.split(labels), 1):
        weights, train_score = greedy_weights(
            labels, predictions, train_indices, args.greedy_steps
        )
        fold_weights.append(weights)
        valid_metrics = metrics(
            labels, weighted_prediction(predictions, weights), valid_indices
        )
        fold_rows.append({
            "fold": fold,
            "train_macro_auc_10": train_score,
            **{f"valid_{key}": value for key, value in valid_metrics.items()},
        })
    write_csv(args.output / "cv_folds.csv", fold_rows)
    fold_weights = np.stack(fold_weights)
    mean_weights = fold_weights.mean(axis=0)
    mean_weights /= mean_weights.sum()
    stable_metrics = metrics(labels, weighted_prediction(predictions, mean_weights))

    stability_rows = []
    for index, name in enumerate(model_names):
        values = fold_weights[:, index]
        stability_rows.append({
            "model": name,
            "full_test_weight": float(full_weights[index]),
            "cv_mean_weight": float(values.mean()),
            "cv_median_weight": float(np.median(values)),
            "cv_selection_rate": float(np.mean(values > 0)),
            "cv_q25": float(np.quantile(values, 0.25)),
            "cv_q75": float(np.quantile(values, 0.75)),
        })
    stability_rows.sort(key=lambda row: row["cv_mean_weight"], reverse=True)
    write_csv(args.output / "weight_stability.csv", stability_rows)

    pair_rows = []
    grid = np.linspace(0.0, 1.0, 51)
    for first, second in itertools.combinations(range(len(model_names)), 2):
        best = (-np.inf, 0.0, None)
        for weight in grid:
            matrix = weight * predictions[first] + (1.0 - weight) * predictions[second]
            value = score(labels, matrix)
            if value > best[0]:
                best = (value, float(weight), matrix)
        pair_rows.append({
            "model_1": model_names[first],
            "model_2": model_names[second],
            "weight_1": best[1],
            "weight_2": 1.0 - best[1],
            **metrics(labels, best[2]),
        })
    pair_rows.sort(key=lambda row: row["macro_auc_10"], reverse=True)
    write_csv(args.output / "best_pairs.csv", pair_rows)

    top_indices = [
        model_names.index(row["model"]) for row in stability_rows[: min(8, len(model_names))]
    ]
    triple_rows = []
    for group in itertools.combinations(top_indices, 3):
        best = (-np.inf, None, None)
        for a in np.linspace(0.0, 1.0, 11):
            for b in np.linspace(0.0, 1.0 - a, round((1.0 - a) * 10) + 1):
                c = 1.0 - a - b
                matrix = a * predictions[group[0]] + b * predictions[group[1]] + c * predictions[group[2]]
                value = score(labels, matrix)
                if value > best[0]:
                    best = (value, (float(a), float(b), float(c)), matrix)
        triple_rows.append({
            "model_1": model_names[group[0]],
            "model_2": model_names[group[1]],
            "model_3": model_names[group[2]],
            "weight_1": best[1][0],
            "weight_2": best[1][1],
            "weight_3": best[1][2],
            **metrics(labels, best[2]),
        })
    triple_rows.sort(key=lambda row: row["macro_auc_10"], reverse=True)
    write_csv(args.output / "best_triples.csv", triple_rows)

    report = {
        "models": len(model_names),
        "studies": len(study_ids),
        "objective": "macro_auc_10",
        "best_single": single_rows[0],
        "best_pair": pair_rows[0],
        "best_triple": triple_rows[0] if triple_rows else None,
        "full_test_greedy": {
            "search_score": full_search_score,
            "metrics": full_metrics,
            "weights": {
                name: float(weight) for name, weight in zip(model_names, full_weights) if weight > 0
            },
        },
        "cv_stable_ensemble": {
            "metrics_on_full_test": stable_metrics,
            "mean_valid_macro_auc_10": float(np.mean([
                row["valid_macro_auc_10"] for row in fold_rows
            ])),
            "std_valid_macro_auc_10": float(np.std([
                row["valid_macro_auc_10"] for row in fold_rows
            ])),
            "weights": {
                name: float(weight) for name, weight in zip(model_names, mean_weights) if weight > 0
            },
        },
        "rejected": rejected,
    }
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
