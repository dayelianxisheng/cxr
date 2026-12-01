import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def read_soft_targets(path: Path, num_classes: int) -> dict[str, torch.Tensor]:
    columns = [f"class_{index}" for index in range(num_classes)]
    targets: dict[str, torch.Tensor] = {}
    with path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        if not reader.fieldnames:
            raise ValueError(f"empty distillation target file: {path}")
        missing = {"Study_id", *columns}.difference(reader.fieldnames)
        if missing:
            raise ValueError(f"distillation targets missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            study_id = row["Study_id"].strip()
            if not study_id or study_id in targets:
                raise ValueError(f"invalid or duplicate Study_id in distillation targets: {study_id!r}")
            values = torch.tensor([float(row[column]) for column in columns])
            if not torch.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f"invalid probabilities for Study_id={study_id}")
            targets[study_id] = values
    return targets


def binary_distillation_loss(
    student_logits: torch.Tensor,
    teacher_probabilities: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("distillation temperature must be positive")
    probabilities = teacher_probabilities.float().clamp(1e-5, 1 - 1e-5)
    teacher_logits = torch.logit(probabilities)
    soft_targets = torch.sigmoid(teacher_logits / temperature)
    return F.binary_cross_entropy_with_logits(
        student_logits.float() / temperature,
        soft_targets,
    ) * temperature**2


def multiview_teacher_distillation_loss(
    student_logits: torch.Tensor,
    teacher_view_logits: list[torch.Tensor],
    teacher_weights: list[float],
    temperature: float = 2.0,
) -> torch.Tensor:
    """Bernoulli KL from one or more frozen multi-view teachers.

    Each item in ``teacher_view_logits`` is shaped [views, batch, classes].
    Views are averaged after temperature scaling, then teachers are combined
    with fixed validation-frozen weights. The returned loss has the usual
    ``T**2`` gradient compensation.
    """
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("distillation temperature must be positive")
    if not teacher_view_logits or len(teacher_view_logits) != len(teacher_weights):
        raise ValueError("teacher logits and weights must be non-empty and aligned")
    weights = torch.as_tensor(
        teacher_weights, dtype=torch.float32, device=student_logits.device,
    )
    if not torch.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("teacher weights must be finite, non-negative, and non-zero")
    weights = weights / weights.sum()
    soft_targets = []
    expected = student_logits.shape
    for logits in teacher_view_logits:
        if logits.ndim != 3 or logits.shape[1:] != expected:
            raise ValueError("teacher view logits must have shape [views, batch, classes]")
        if not torch.isfinite(logits).all():
            raise FloatingPointError("non-finite teacher view logits")
        soft_targets.append(torch.sigmoid(logits.detach().float() / temperature).mean(0))
    target = sum(weight * value for weight, value in zip(weights, soft_targets))
    target = target.clamp(1e-6, 1 - 1e-6)
    scaled_student = student_logits.float() / temperature
    kl_values = (
        torch.special.xlogy(target, target)
        + torch.special.xlogy(1 - target, 1 - target)
        - target * F.logsigmoid(scaled_student)
        - (1 - target) * F.logsigmoid(-scaled_student)
    ).clamp_min(0)
    return kl_values.mean() * temperature**2


def adaptive_multiview_teacher_distillation_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    primary_view_logits: torch.Tensor,
    auxiliary_view_logits: torch.Tensor,
    temperature: float = 2.0,
    pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Label-aware adaptive routing using multi-view teacher predictions."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("distillation temperature must be positive")
    student = student_logits.float()
    labels = targets.float()
    expected = student.shape
    if labels.shape != expected:
        raise ValueError("student and labels must have matching shapes")
    for name, value in (
        ("primary", primary_view_logits), ("auxiliary", auxiliary_view_logits),
    ):
        if value.ndim != 3 or value.shape[1:] != expected:
            raise ValueError(f"{name} logits must have shape [views, batch, classes]")
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"non-finite {name} values")
    if not torch.isfinite(student).all() or not torch.isfinite(labels).all():
        raise FloatingPointError("non-finite student or label values")
    if not torch.all((labels == 0) | (labels == 1)):
        raise ValueError("adaptive distillation requires binary labels")

    primary_probability = primary_view_logits.detach().float().sigmoid().mean(0)
    auxiliary_probability = auxiliary_view_logits.detach().float().sigmoid().mean(0)
    teacher_errors = torch.stack((
        F.binary_cross_entropy(primary_probability, labels, reduction="none"),
        F.binary_cross_entropy(auxiliary_probability, labels, reduction="none"),
    ))
    teacher_confidence = torch.stack((
        torch.where(labels.bool(), primary_probability, 1 - primary_probability),
        torch.where(labels.bool(), auxiliary_probability, 1 - auxiliary_probability),
    ))
    error_difference = teacher_errors[1] - teacher_errors[0]
    primary_better = (error_difference > 0.2) & (teacher_confidence[0] >= 0.7)
    auxiliary_better = (error_difference < -0.2) & (teacher_confidence[1] >= 0.7)
    both_wrong = teacher_confidence.max(0).values < 0.5
    decisive = (primary_better | auxiliary_better) & ~both_wrong

    primary_weight = torch.full_like(student, 0.70)
    primary_weight = torch.where(primary_better, 0.85, primary_weight)
    primary_weight = torch.where(auxiliary_better, 0.15, primary_weight)
    primary_soft = torch.sigmoid(
        primary_view_logits.detach().float() / temperature,
    ).mean(0)
    auxiliary_soft = torch.sigmoid(
        auxiliary_view_logits.detach().float() / temperature,
    ).mean(0)
    soft_target = primary_weight * primary_soft + (1 - primary_weight) * auxiliary_soft
    scaled_student = student / temperature
    kl_values = (
        torch.special.xlogy(soft_target, soft_target)
        + torch.special.xlogy(1 - soft_target, 1 - soft_target)
        - soft_target * F.logsigmoid(scaled_student)
        - (1 - soft_target) * F.logsigmoid(-scaled_student)
    ).clamp_min(0)
    supervised_values = F.binary_cross_entropy_with_logits(
        student, labels, pos_weight=pos_weight, reduction="none",
    )
    strength = torch.where(decisive, 0.30, 0.15)
    strength = torch.where(both_wrong, 0.0, strength)
    loss = (
        (1 - strength) * supervised_values
        + strength * temperature**2 * kl_values
    ).mean()
    active = strength > 0
    distillation = kl_values[active].mean() if active.any() else student.sum() * 0
    return loss, supervised_values.mean(), distillation, {
        "primary_better": int(primary_better.sum()),
        "auxiliary_better": int(auxiliary_better.sum()),
        "both_wrong": int(both_wrong.sum()),
        "decisive": int(decisive.sum()),
        "total_labels": labels.numel(),
    }


def adaptive_teacher_distillation_loss(
    student_logits: torch.Tensor,
    targets: torch.Tensor,
    primary_logits: torch.Tensor,
    auxiliary_logits: torch.Tensor,
    temperature: float = 2.0,
    pos_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, int]]:
    """Per-class label-aware routing between frozen primary and auxiliary teachers."""
    return adaptive_multiview_teacher_distillation_loss(
        student_logits,
        targets,
        primary_logits.unsqueeze(0),
        auxiliary_logits.unsqueeze(0),
        temperature,
        pos_weight,
    )


def aggregate_patient_context(
    predictions: dict[str, np.ndarray],
    study_subjects: dict[str, str],
    min_studies: int = 3,
    max_other_studies: int = 3,
    mix_weight: float = 0.25,
) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    if min_studies < 1 or max_other_studies < 0 or not 0 <= mix_weight <= 1:
        raise ValueError("invalid patient-context configuration")
    if set(predictions) != set(study_subjects):
        raise ValueError("prediction and metadata Study_id sets differ")
    patients: dict[str, list[str]] = defaultdict(list)
    for study_id, subject_id in study_subjects.items():
        patients[subject_id].append(study_id)
    patients = {key: sorted(value) for key, value in patients.items()}

    result: dict[str, np.ndarray] = {}
    eligible_studies = 0
    context_forwards = 0
    for study_id, current in predictions.items():
        studies = patients[study_subjects[study_id]]
        contexts: list[str] = []
        if len(studies) >= min_studies and max_other_studies:
            others = [other for other in studies if other != study_id]
            count = min(max_other_studies, len(others))
            indexes = np.rint(np.linspace(0, len(others) - 1, count)).astype(int)
            contexts = [others[index] for index in indexes]
        if contexts:
            eligible_studies += 1
            context_forwards += len(contexts)
            contextual_mean = np.mean(
                [current, *(predictions[other] for other in contexts)], axis=0,
            )
            result[study_id] = (1 - mix_weight) * current + mix_weight * contextual_mean
        else:
            result[study_id] = current.copy()
    return result, {
        "studies": len(result),
        "patients": len(patients),
        "eligible_studies": eligible_studies,
        "context_studies_selected": context_forwards,
    }
