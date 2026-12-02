#!/usr/bin/env python3
"""Search every 2-, 3-, and 4-model atomic ensemble combination.

All combinations are evaluated on a positive 0.1 simplex grid. The strongest
groups are then refined by pairwise coordinate ascent on a 0.01 grid. Pairs
are searched directly on the 0.01 grid.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np

from search_external_ensemble import metrics, read_labels, score


LABELS: np.ndarray | None = None
PREDICTIONS: np.ndarray | None = None
MODEL_NAMES: list[str] = []
COARSE_WEIGHTS: dict[int, list[np.ndarray]] = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=max(1, min(16, os.cpu_count() or 1)))
    parser.add_argument("--refine-triples", type=int, default=300)
    parser.add_argument("--refine-quads", type=int, default=500)
    parser.add_argument("--refine-rounds", type=int, default=4)
    return parser.parse_args()


def positive_compositions(total: int, parts: int) -> list[np.ndarray]:
    values = []
    for cuts in itertools.combinations(range(1, total), parts - 1):
        points = (0, *cuts, total)
        values.append(
            np.asarray([points[index + 1] - points[index] for index in range(parts)], dtype=float)
            / total
        )
    return values


def load_predictions(path: Path, study_ids: list[str]) -> tuple[list[str], np.ndarray]:
    names, matrices = [], []
    for archive_path in sorted(path.glob("*.npz")):
        if archive_path.name.startswith("legacy_"):
            continue
        archive = np.load(archive_path, allow_pickle=True)
        if not {"study_ids", "probabilities"}.issubset(archive.files):
            continue
        source_ids = [str(value) for value in archive["study_ids"]]
        source_index = {study_id: index for index, study_id in enumerate(source_ids)}
        if set(source_index) != set(study_ids):
            continue
        matrix = np.asarray(archive["probabilities"], dtype=np.float64)
        matrix = matrix[[source_index[study_id] for study_id in study_ids]]
        if matrix.shape != (len(study_ids), 10):
            continue
        names.append(archive_path.stem)
        matrices.append(matrix)
    if len(matrices) < 4:
        raise RuntimeError(f"Only {len(matrices)} valid atomic predictions found")
    return names, np.stack(matrices)


def weighted_matrix(group: tuple[int, ...], weights: np.ndarray) -> np.ndarray:
    assert PREDICTIONS is not None
    return np.tensordot(weights, PREDICTIONS[np.asarray(group)], axes=(0, 0))


def coarse_group(group: tuple[int, ...]) -> tuple[tuple[int, ...], np.ndarray, float]:
    assert LABELS is not None
    best_score = -np.inf
    best_weights = None
    for weights in COARSE_WEIGHTS[len(group)]:
        value = score(LABELS, weighted_matrix(group, weights))
        if value > best_score:
            best_score = value
            best_weights = weights
    assert best_weights is not None
    return group, best_weights.copy(), float(best_score)


def refine_group(task: tuple[tuple[int, ...], np.ndarray, int]) -> tuple[tuple[int, ...], np.ndarray, float]:
    assert LABELS is not None
    group, initial_weights, rounds = task
    weights = np.asarray(initial_weights, dtype=float).copy()
    current_score = score(LABELS, weighted_matrix(group, weights))
    for _ in range(rounds):
        improved = False
        for first, second in itertools.combinations(range(len(group)), 2):
            mass = float(weights[first] + weights[second])
            if mass < 0.02 - 1e-12:
                continue
            best_pair_score = current_score
            best_first = float(weights[first])
            for candidate_first in np.arange(0.01, mass, 0.01):
                candidate_second = mass - float(candidate_first)
                if candidate_second < 0.01 - 1e-12:
                    continue
                candidate = weights.copy()
                candidate[first] = candidate_first
                candidate[second] = candidate_second
                value = score(LABELS, weighted_matrix(group, candidate))
                if value > best_pair_score + 1e-12:
                    best_pair_score = value
                    best_first = float(candidate_first)
            if best_pair_score > current_score + 1e-12:
                weights[first] = best_first
                weights[second] = mass - best_first
                current_score = best_pair_score
                improved = True
        if not improved:
            break
    weights /= weights.sum()
    return group, weights, float(current_score)


def row_from_state(state: tuple[tuple[int, ...], np.ndarray, float], refined: bool) -> dict:
    assert LABELS is not None
    group, weights, _ = state
    row: dict[str, object] = {"refined_0p01": int(refined)}
    for position, (index, weight) in enumerate(zip(group, weights), 1):
        row[f"model_{position}"] = MODEL_NAMES[index]
        row[f"weight_{position}"] = float(weight)
    row.update(metrics(LABELS, weighted_matrix(group, weights)))
    return row


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def search_size(
    pool: mp.pool.Pool,
    size: int,
    refine_count: int,
    refine_rounds: int,
    output: Path,
) -> list[dict]:
    groups = list(itertools.combinations(range(len(MODEL_NAMES)), size))
    print(f"size={size} groups={len(groups)} coarse_start", flush=True)
    states = []
    for completed, state in enumerate(pool.imap_unordered(coarse_group, groups, chunksize=2), 1):
        states.append(state)
        if completed % 100 == 0 or completed == len(groups):
            print(f"size={size} coarse={completed}/{len(groups)}", flush=True)
    states.sort(key=lambda item: item[2], reverse=True)

    selected = states[: min(refine_count, len(states))]
    tasks = [(group, weights, refine_rounds) for group, weights, _ in selected]
    print(f"size={size} refine={len(tasks)} start", flush=True)
    refined_states = list(pool.imap_unordered(refine_group, tasks, chunksize=1))
    refined_by_group = {group: (group, weights, value) for group, weights, value in refined_states}
    merged = [refined_by_group.get(group, state) for state in states for group in [state[0]]]
    merged.sort(key=lambda item: item[2], reverse=True)
    rows = [row_from_state(state, state[0] in refined_by_group) for state in merged]
    write_csv(output / f"all_{size}_model_combinations.csv", rows)
    print(f"size={size} best={rows[0]['official_primary']:.9f}", flush=True)
    return rows


def main() -> None:
    global LABELS, PREDICTIONS, MODEL_NAMES, COARSE_WEIGHTS
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    study_ids, LABELS = read_labels(args.labels)
    MODEL_NAMES, PREDICTIONS = load_predictions(args.predictions, study_ids)
    COARSE_WEIGHTS = {
        2: positive_compositions(100, 2),
        3: positive_compositions(10, 3),
        4: positive_compositions(10, 4),
    }
    expected = {
        size: len(list(itertools.combinations(range(len(MODEL_NAMES)), size)))
        for size in (2, 3, 4)
    }
    print(
        json.dumps(
            {
                "models": len(MODEL_NAMES),
                "studies": len(study_ids),
                "groups": expected,
                "workers": args.workers,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    context = mp.get_context("fork")
    with context.Pool(processes=args.workers) as pool:
        pairs = search_size(pool, 2, expected[2], 1, args.output)
        triples = search_size(
            pool, 3, args.refine_triples, args.refine_rounds, args.output
        )
        quads = search_size(
            pool, 4, args.refine_quads, args.refine_rounds, args.output
        )
    report = {
        "models": len(MODEL_NAMES),
        "studies": len(study_ids),
        "objective": "official_primary",
        "audit": "legacy_* excluded; every retained file is one independently trained model",
        "search": {
            "pairs": f"all {expected[2]} groups, positive 0.01 grid",
            "triples": f"all {expected[3]} groups on positive 0.1 grid; top {args.refine_triples} refined on 0.01 coordinate grid",
            "quads": f"all {expected[4]} groups on positive 0.1 grid; top {args.refine_quads} refined on 0.01 coordinate grid",
        },
        "best_pair": pairs[0],
        "best_triple": triples[0],
        "best_quad": quads[0],
    }
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
