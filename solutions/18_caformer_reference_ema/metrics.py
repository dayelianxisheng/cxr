"""Official final-round study metrics; class 10 is output but never scored."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score


def final_metrics(labels, probabilities, gate=0.5):
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if labels.shape != probabilities.shape or labels.ndim != 2 or labels.shape[1] != 10:
        raise ValueError('Expected matching (studies, 10) labels and probabilities')
    if not np.isfinite(probabilities).all():
        raise ValueError('Non-finite prediction')
    y, p = labels[:, :9], probabilities[:, :9]
    included = [i for i in range(9) if 0 < y[:, i].sum() < len(y)]
    if not included:
        raise ValueError('No scored class has both positive and negative examples')
    auc = float(np.mean([roc_auc_score(y[:, i], p[:, i]) for i in included]))
    ap = float(np.mean([average_precision_score(y[:, i], p[:, i]) for i in included]))
    return dict(score=0.5 * (auc + ap), macro_auc=auc, macro_pr_auc=ap,
                weighted_f1=float(f1_score(y, p >= gate, average='weighted', zero_division=0)),
                gate=float(gate), scored_classes=[i + 1 for i in included])
