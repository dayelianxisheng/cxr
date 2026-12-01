import numpy as np


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positives = labels.sum()
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    return float(
        (ranks[labels == 1].sum() - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def binary_average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Non-interpolated AP, equivalent to sklearn average_precision_score.

    Tied scores are consumed as one threshold group. Classes containing no
    positive or no negative studies are skipped under the final-round rules.
    """
    labels = labels.astype(np.int64, copy=False)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    cumulative_true = np.cumsum(sorted_labels)
    cumulative_total = np.arange(1, len(labels) + 1)
    group_ends = np.r_[np.flatnonzero(np.diff(sorted_scores)), len(labels) - 1]
    true_at_threshold = cumulative_true[group_ends]
    precision = true_at_threshold / cumulative_total[group_ends]
    recall = true_at_threshold / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def multilabel_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float | np.ndarray = 0.5,
) -> dict:
    aucs = np.array([binary_auc(labels[:, i], scores[:, i]) for i in range(labels.shape[1])])
    average_precisions = np.array([
        binary_average_precision(labels[:, i], scores[:, i])
        for i in range(labels.shape[1])
    ])
    thresholds = np.asarray(threshold)
    if thresholds.ndim > 1 or (thresholds.ndim == 1 and len(thresholds) != labels.shape[1]):
        raise ValueError("threshold must be scalar or contain one value per class")
    predictions = scores >= thresholds
    f1s = []
    for index in range(labels.shape[1]):
        truth = labels[:, index].astype(bool)
        pred = predictions[:, index]
        true_positive = np.logical_and(truth, pred).sum()
        denominator = truth.sum() + pred.sum()
        f1s.append(float(2 * true_positive / denominator) if denominator else 0.0)
    # Final-round scoring excludes class 10 (zero-based index 9). A class with
    # no positives or no negatives is skipped from both macro terms.
    scored = slice(0, min(9, labels.shape[1]))
    macro_auc_9 = float(np.nanmean(aucs[scored]))
    macro_ap_9 = float(np.nanmean(average_precisions[scored]))
    support = labels[:, scored].sum(axis=0)
    scored_f1 = np.asarray(f1s)[scored]
    weighted_f1_9 = float(np.sum(support * scored_f1) / support.sum()) if support.sum() else 0.0
    return {
        "macro_auc": float(np.nanmean(aucs)),
        "macro_f1": float(np.mean(f1s)),
        "class_auc": aucs.tolist(),
        "class_average_precision": average_precisions.tolist(),
        "class_f1": f1s,
        "macro_auc_9": macro_auc_9,
        "macro_average_precision_9": macro_ap_9,
        "official_primary": 0.5 * (macro_auc_9 + macro_ap_9),
        "weighted_f1_9": weighted_f1_9,
    }
