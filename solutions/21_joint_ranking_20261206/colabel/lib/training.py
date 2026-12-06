import argparse
import csv
import json
import random
import math
import time
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, WeightedRandomSampler

from lib.config import ModelConfig
from lib.methods import metadata_sampler, study_mixup
from lib.dataset import StudyDataset, collate_studies, seed_study_worker
from lib.distillation import (
    adaptive_multiview_teacher_distillation_loss,
    binary_distillation_loss,
    multiview_teacher_distillation_loss,
    read_soft_targets,
)
from lib.losses import (
    PNEUMONIA_INDEX,
    AsymmetricLoss,
    DistributionBalancedLoss,
    GroupDROLoss,
    RobustAsymmetricLoss,
    ap_pairwise_ranking_loss,
    image_auxiliary_bce,
    matched_view_ranking_loss,
    per_study_bce,
    same_view_consistency_loss,
)
from lib.metrics import multilabel_metrics
from lib.modeling import StudyClassifier
from lib.transforms import make_transforms
from lib.optimization import build_optimizer, lr_multiplier
from lib.tta import TTA_LEVELS, apply_tta


def _loader(
    dataset: StudyDataset,
    batch_size: int,
    workers: int,
    shuffle: bool,
    sampler=None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        collate_fn=collate_studies,
        worker_init_fn=seed_study_worker,
    )


def _sqrt_inverse_sampler(dataset: StudyDataset, max_weight: float) -> WeightedRandomSampler:
    labels = torch.stack([dataset.labels[study_id] for study_id in dataset.study_ids])
    counts = labels.sum(0)
    if (counts == 0).any():
        raise ValueError("weighted sampling requires at least one positive study per class")
    class_weights = torch.sqrt(counts.max() / counts)
    weights = torch.where(
        labels.bool(), class_weights.unsqueeze(0), torch.ones_like(labels)
    ).max(1).values.clamp(max=max_weight)
    return WeightedRandomSampler(weights.double(), len(dataset), replacement=True)


def _should_stop(patience: int, epochs_without_improvement: int) -> bool:
    return patience > 0 and epochs_without_improvement >= patience


def _read_study_ids(path: Path) -> set[str]:
    study_ids = {
        line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    if not study_ids:
        raise ValueError(f"hard-study file is empty: {path}")
    return study_ids


def _subgroup_ids(batch: dict, device: torch.device) -> torch.Tensor:
    """Map overlapping audit flags into five stable, mutually exclusive groups."""
    groups = torch.full((len(batch["study_ids"]),), 4, dtype=torch.long, device=device)
    flags = batch["subgroups"]
    ordered = (
        ("portable_AP_single", 0),
        ("AP_multi", 1),
        ("standard_frontal_lateral", 2),
        ("unknown_scanned_domain", 3),
    )
    assigned = torch.zeros_like(groups, dtype=torch.bool)
    for name, group_id in ordered:
        mask = flags[name].to(device, non_blocking=True) & ~assigned
        groups[mask] = group_id
        assigned |= mask
    return groups


def _set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for parameter in model.backbone.parameters():
        parameter.requires_grad_(trainable)


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype = torch.float16,
    log_every: int = 0,
    phase: str = "validation",
) -> dict:
    model.eval()
    labels, scores = [], []
    subgroup_masks: dict[str, list[np.ndarray]] = {}
    diagnostic_bce_sum = 0.0
    diagnostic_examples = 0
    for step, batch in enumerate(loader, start=1):
        images = batch["images"].to(device, non_blocking=True)
        view_ids = batch["view_ids"].to(device, non_blocking=True)
        view_mask = batch["view_mask"].to(device, non_blocking=True)
        targets = batch["targets"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type,
            dtype=amp_dtype,
            enabled=device.type == "cuda",
        ):
            logits = model(images, view_ids, view_mask)
        diagnostic_bce_sum += float(
            torch.nn.functional.binary_cross_entropy_with_logits(
                logits.float(), targets.float(), reduction="sum"
            ).item()
        )
        diagnostic_examples += int(targets.numel())
        labels.append(batch["targets"].numpy())
        scores.append(torch.sigmoid(logits.float()).cpu().numpy())
        for name, values in batch["subgroups"].items():
            subgroup_masks.setdefault(name, []).append(values.numpy())
        if log_every and (step % log_every == 0 or step == len(loader)):
            print(f"{phase} step={step}/{len(loader)}", flush=True)
    labels, scores = np.concatenate(labels), np.concatenate(scores)
    result = multilabel_metrics(labels, scores)
    result["diagnostic_bce"] = diagnostic_bce_sum / max(diagnostic_examples, 1)
    result["subgroups"] = {}
    for name, parts in subgroup_masks.items():
        mask = np.concatenate(parts)
        if mask.any():
            metrics = multilabel_metrics(labels[mask], scores[mask])
            valid_classes = int(np.isfinite(metrics["class_auc"]).sum())
            result["subgroups"][name] = {
                **metrics, "studies": int(mask.sum()), "valid_auc_classes": valid_classes,
                "macro_auc_10class": metrics["macro_auc"] if valid_classes == labels.shape[1] else None,
            }
    return result


def save_checkpoint(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def initialize_finetune(model, config, checkpoint: Path, allow_head_change: bool = False):
    """Load a trained model while starting a fresh optimizer and EMA schedule."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    source_config = state["config"]
    target_config = config.to_dict()
    compatible_fields = (
        "timm_name", "num_classes", "in_chans", "normalization",
        "global_pool", "pooling", "max_images", "resize_mode",
    )
    for key in compatible_fields:
        if source_config[key] != target_config[key]:
            raise ValueError(f"fine-tune checkpoint configuration mismatch: {key}")
    if not allow_head_change and source_config["head_type"] != target_config["head_type"]:
        raise ValueError("fine-tune checkpoint configuration mismatch: head_type")

    source = state["model_state_dict"]
    if allow_head_change:
        target = model.state_dict()
        aliases = {
            "head.norm.weight": "head.0.weight",
            "head.norm.bias": "head.0.bias",
            "head.classifier.weight": "head.2.weight",
            "head.classifier.bias": "head.2.bias",
        }
        loaded = {
            key: source.get(key, source.get(aliases.get(key, "")))
            for key in target
        }
        loaded = {key: value for key, value in loaded.items()
                  if value is not None and value.shape == target[key].shape}
        missing_backbone = [key for key in target if key.startswith("backbone.") and key not in loaded]
        if missing_backbone:
            raise ValueError(f"fine-tune checkpoint misses backbone key: {missing_backbone[0]}")
        model.load_state_dict(loaded, strict=False)
    else:
        model.load_state_dict(source, strict=True)
        loaded = source
    return {
        "path": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "source_epoch": state.get("epoch"),
        "source_macro_auc": state.get("macro_auc"),
        "loaded_keys": len(loaded),
        "target_keys": len(model.state_dict()),
    }


def load_frozen_teacher(
    checkpoint: Path,
    device: torch.device,
    student_config: ModelConfig,
    same_architecture: bool,
) -> tuple[nn.Module, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    teacher_config = ModelConfig(**state["config"])
    shared_fields = ("image_size", "max_images", "in_chans", "normalization", "resize_mode")
    for key in shared_fields:
        if getattr(teacher_config, key) != getattr(student_config, key):
            raise ValueError(f"teacher preprocessing mismatch: {key}")
    if same_architecture:
        for key in ("model_name", "timm_name", "global_pool", "pooling", "head_type"):
            if getattr(teacher_config, key) != getattr(student_config, key):
                raise ValueError(f"primary teacher architecture mismatch: {key}")
    teacher = StudyClassifier(teacher_config, pretrained=False).to(device)
    teacher.load_state_dict(state["model_state_dict"], strict=True)
    teacher.eval().requires_grad_(False)
    return teacher, {
        "path": str(checkpoint),
        "sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "epoch": state.get("epoch"),
        "macro_auc": state.get("macro_auc"),
        "weights_source": state.get("weights_source"),
        "config": teacher_config.to_dict(),
    }


@torch.inference_mode()
def frozen_teacher_multiview_logits(
    teacher: nn.Module,
    images: torch.Tensor,
    view_ids: torch.Tensor,
    view_mask: torch.Tensor,
    tta_level: int,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Run one frozen teacher on the deterministic views of a TTA profile."""
    normalization = getattr(getattr(teacher, "config", None), "normalization", "gray")
    values = []
    for variant in TTA_LEVELS[tta_level]:
        with torch.autocast(
            device_type=images.device.type,
            dtype=amp_dtype,
            enabled=images.device.type == "cuda",
        ):
            values.append(teacher(
                apply_tta(images, variant, normalization), view_ids, view_mask,
            ).float())
    return torch.stack(values)


def run_training(config: ModelConfig, build_model, argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-csv", type=Path, required=True)
    parser.add_argument("--valid-csv", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=config.epochs)
    parser.add_argument("--batch-size", type=int, default=config.batch_size)
    parser.add_argument(
        "--valid-batch-size", type=int,
        help="validation-only microbatch; defaults to --batch-size and does not change metrics",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=config.learning_rate)
    parser.add_argument("--loss", choices=("asl", "weighted_asl", "ral", "bce", "db"), default="asl")
    parser.add_argument(
        "--bce-pos-weight", choices=("none", "sqrt"), default="none",
        help="sqrt uses sqrt(negative/positive), clipped to [1, 4], from training studies only",
    )
    parser.add_argument(
        "--bce-pneumonia-pos-weight", type=float, default=1.0,
        help="positive BCE weight for the competition pneumonia label only",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--image-size", type=int, default=config.image_size)
    parser.add_argument("--max-images", type=int, default=config.max_images)
    parser.add_argument("--max-train-studies", type=int)
    parser.add_argument("--max-valid-studies", type=int)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--early-stopping-patience", type=int, default=0)
    parser.add_argument("--head-lr", type=float)
    parser.add_argument("--optimizer", choices=("adamw", "radam", "sgd"), default="adamw")
    parser.add_argument("--weight-decay", type=float, default=config.weight_decay)
    parser.add_argument("--group-decay", action="store_true")
    parser.add_argument("--warmup-epochs", type=float, default=0)
    parser.add_argument("--freeze-backbone-epochs", type=int, default=0)
    parser.add_argument("--model-ema-decay", type=float, default=0)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--clip-grad", type=float, default=0)
    parser.add_argument("--dropout", type=float, default=config.dropout)
    parser.add_argument("--timm-name", default=config.timm_name)
    parser.add_argument(
        "--normalization", choices=("gray", "imagenet", "clip", "tf"),
        default=config.normalization,
    )
    parser.add_argument(
        "--resize-mode", choices=("pad", "stretch", "crop-pad", "rrc", "pad-bicubic", "crop-pad-bicubic", "global-local", "clahe-pair", "pad-safe", "pad-mild-rrc", "pad-random-clahe"),
        default=config.resize_mode,
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--sampling", choices=("uniform", "sqrt-inverse", "patient", "source"), default="uniform")
    parser.add_argument("--sampling-max-weight", type=float, default=3.0)
    parser.add_argument("--hflip", type=float, default=config.hflip_probability)
    parser.add_argument(
        "--geometry", choices=("none", "legacy", "conservative"), default="legacy",
        help="none disables affine geometry; conservative uses +/-3 deg, +/-1%% translation, 0.97-1.00 scale",
    )
    parser.add_argument("--gamma-probability", type=float, default=0.0)
    parser.add_argument(
        "--strong-intensity-augmentation", action="store_true",
        help="train-only wider gamma, brightness/contrast, autocontrast, blur and noise",
    )
    parser.add_argument("--view-dropout-probability", type=float, default=0.0)
    parser.add_argument("--auxiliary-view-dropout-probability", type=float, default=0.0)
    parser.add_argument("--ap-multi-augmentation", action="store_true")
    parser.add_argument("--ap-multi-view-dropout-probability", type=float, default=0.0)
    parser.add_argument("--ap-multi-near-duplicate-suppression", action="store_true")
    parser.add_argument("--near-duplicate-hamming-threshold", type=int, default=4)
    parser.add_argument("--near-duplicate-correlation-threshold", type=float, default=0.995)
    parser.add_argument("--unknown-scanned-augmentation", action="store_true")
    parser.add_argument("--ap-only-augmentation", action="store_true")
    parser.add_argument("--single-image-dual-augmentation", action="store_true")
    parser.add_argument("--robust-view-labels", action="store_true")
    parser.add_argument("--image-auxiliary-weight", type=float, default=0.0)
    parser.add_argument("--same-view-consistency-weight", type=float, default=0.0)
    parser.add_argument("--group-dro-weight", type=float, default=0.0)
    parser.add_argument("--group-dro-eta", type=float, default=0.03)
    parser.add_argument("--jtt-hard-studies", type=Path)
    parser.add_argument("--jtt-upweight", type=float, default=1.0)
    parser.add_argument("--view-adversarial-weight", type=float, default=0.0)
    parser.add_argument("--ap-single-residual", action="store_true")
    parser.add_argument("--layout-residual", action="store_true")
    parser.add_argument("--view-quality-gate", action="store_true")
    parser.add_argument("--mil-temperature", type=float, default=config.mil_temperature)
    parser.add_argument("--bce-prior-smoothing", type=float, default=0.0)
    parser.add_argument("--ap-ranking-weight", type=float, default=0.0)
    parser.add_argument("--ap-ranking-late-weight", type=float)
    parser.add_argument("--ap-ranking-late-epoch", type=int)
    parser.add_argument("--log-ap-ranking", action="store_true")
    parser.add_argument(
        "--ranking-mode",
        choices=("ap_only", "matched_top3", "matched_stratified", "matched_ap_top3", "matched_colabel_top3"),
        default="ap_only",
    )
    parser.add_argument("--ranking-start-epoch", type=int, default=1)
    parser.add_argument("--distill-targets", type=Path)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--primary-teacher-checkpoint", type=Path)
    parser.add_argument("--auxiliary-teacher-checkpoint", type=Path)
    parser.add_argument("--primary-teacher-tta", type=int, default=1)
    parser.add_argument("--auxiliary-teacher-tta", type=int, default=1)
    parser.add_argument(
        "--teacher-checkpoint", type=Path, action="append", default=[],
        help="repeat for fixed-weight online self/multi-teacher distillation",
    )
    parser.add_argument(
        "--teacher-tta", type=int, action="append", default=[],
        help="one TTA profile per --teacher-checkpoint; defaults to TTA1",
    )
    parser.add_argument(
        "--teacher-weight", type=float, action="append", default=[],
        help="one non-negative weight per teacher; defaults to uniform",
    )
    parser.add_argument("--asl-gamma-negative", type=float, default=4.0)
    parser.add_argument("--asl-gamma-positive", type=float, default=1.0)
    parser.add_argument("--asl-clip", type=float, default=0.05)
    parser.add_argument(
        "--head",
        choices=(
            "linear", "se", "eca", "residual_mlp",
            "class_view_attention", "spatial_csra", "cross_view",
            "classwise_mil", "chexfusion_lite", "adnet", "label_query",
        ),
        default=config.head_type,
    )
    parser.add_argument("--image-auxiliary-scope", choices=("all", "frontal"), default="all")
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--erase-probability", type=float, default=0.0)
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--gpu-memory-limit-gib", type=float, default=21.0)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--allow-head-change", action="store_true")
    parser.add_argument(
        "--cudnn-benchmark",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = parser.parse_args(argv)
    if args.mixup_alpha < 0 or not 0 <= args.erase_probability <= 1:
        parser.error("invalid mixup/erasing parameters")
    if args.mixup_alpha and (args.loss != "bce" or args.image_auxiliary_weight or args.same_view_consistency_weight or args.group_dro_weight or args.ap_ranking_weight or args.distill_weight):
        parser.error("study MixUp is an independent BCE experiment")
    if args.head_only and not (args.init_checkpoint or args.resume):
        parser.error("head-only requires an official-training checkpoint")
    if args.resume and args.init_checkpoint:
        parser.error("--resume and --init-checkpoint are mutually exclusive")
    if args.allow_head_change and not args.init_checkpoint:
        parser.error("--allow-head-change requires --init-checkpoint")

    for name in ("image_size", "max_images", "log_every", "epochs", "batch_size", "accumulation_steps"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.valid_batch_size is not None and args.valid_batch_size < 1:
        parser.error("--valid-batch-size must be positive")
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience must be non-negative")
    if not 0 <= args.freeze_backbone_epochs < args.epochs:
        parser.error("--freeze-backbone-epochs must be non-negative and shorter than training")
    if not 0 <= args.model_ema_decay < 1:
        parser.error("--model-ema-decay must be in [0, 1)")
    if not 0 <= args.warmup_epochs < args.epochs:
        parser.error("warmup must be non-negative and shorter than training")
    if not 0 <= args.hflip <= 1 or not 0 <= args.dropout < 1:
        parser.error("invalid hflip/dropout")
    if not 0 <= args.gamma_probability <= 1:
        parser.error("--gamma-probability must be in [0, 1]")
    if not 0 <= args.view_dropout_probability <= 1:
        parser.error("--view-dropout-probability must be in [0, 1]")
    if not 0 <= args.auxiliary_view_dropout_probability <= 1:
        parser.error("--auxiliary-view-dropout-probability must be in [0, 1]")
    if not 0 <= args.ap_multi_view_dropout_probability <= 1:
        parser.error("--ap-multi-view-dropout-probability must be in [0, 1]")
    if args.ap_multi_view_dropout_probability and not args.ap_multi_augmentation:
        parser.error("--ap-multi-view-dropout-probability requires --ap-multi-augmentation")
    if not 0 <= args.near_duplicate_hamming_threshold <= 64:
        parser.error("--near-duplicate-hamming-threshold must be in [0, 64]")
    if not 0 <= args.near_duplicate_correlation_threshold <= 1:
        parser.error("--near-duplicate-correlation-threshold must be in [0, 1]")
    if args.single_image_dual_augmentation and args.same_view_consistency_weight <= 0:
        parser.error("--single-image-dual-augmentation requires positive --same-view-consistency-weight")
    if not math.isfinite(args.image_auxiliary_weight) or args.image_auxiliary_weight < 0:
        parser.error("--image-auxiliary-weight must be finite and non-negative")
    if not math.isfinite(args.same_view_consistency_weight) or args.same_view_consistency_weight < 0:
        parser.error("--same-view-consistency-weight must be finite and non-negative")
    if not 0 <= args.group_dro_weight <= 1 or args.group_dro_eta <= 0:
        parser.error("GroupDRO weight must be in [0, 1] and eta must be positive")
    if args.jtt_upweight < 1 or bool(args.jtt_hard_studies) != (args.jtt_upweight > 1):
        parser.error("JTT requires both --jtt-hard-studies and --jtt-upweight > 1")
    if not math.isfinite(args.view_adversarial_weight) or args.view_adversarial_weight < 0:
        parser.error("--view-adversarial-weight must be finite and non-negative")
    if (args.group_dro_weight or args.jtt_hard_studies) and args.loss != "bce":
        parser.error("GroupDRO and JTT currently require --loss bce")
    if not 0 <= args.bce_prior_smoothing < 1 or (args.bce_prior_smoothing and args.loss != "bce"):
        parser.error("--bce-prior-smoothing requires --loss bce and a value in [0, 1)")
    if not math.isfinite(args.bce_pneumonia_pos_weight) or args.bce_pneumonia_pos_weight < 1:
        parser.error("--bce-pneumonia-pos-weight must be finite and at least 1")
    if args.bce_pneumonia_pos_weight != 1 and (
        args.loss != "bce" or args.bce_pos_weight != "none" or config.num_classes != 10
    ):
        parser.error("--bce-pneumonia-pos-weight requires the 10-label BCE model without global positive weights")
    if not math.isfinite(args.ap_ranking_weight) or args.ap_ranking_weight < 0:
        parser.error("--ap-ranking-weight must be finite and non-negative")
    if args.ranking_start_epoch < 1:
        parser.error("--ranking-start-epoch must be positive")
    if (args.ap_ranking_late_weight is None) != (args.ap_ranking_late_epoch is None):
        parser.error("set --ap-ranking-late-weight and --ap-ranking-late-epoch together")
    if args.ap_ranking_late_weight is not None and (
        not 0 < args.ap_ranking_late_weight <= args.ap_ranking_weight
        or not args.ranking_start_epoch <= args.ap_ranking_late_epoch <= args.epochs
    ):
        parser.error("late ranking weight must be positive and at most the initial weight, during ranking epochs")
    if not 0 <= args.distill_weight <= 1:
        parser.error("--distill-weight must be in [0, 1]")
    if not math.isfinite(args.distill_temperature) or args.distill_temperature <= 0:
        parser.error("--distill-temperature must be positive")
    if not math.isfinite(args.mil_temperature) or args.mil_temperature <= 0:
        parser.error("--mil-temperature must be positive")
    fixed_online_distillation = bool(args.teacher_checkpoint)
    offline_distillation = bool(args.distill_targets)
    adaptive_distillation = bool(
        args.primary_teacher_checkpoint and args.auxiliary_teacher_checkpoint
    )
    if adaptive_distillation and args.bce_prior_smoothing:
        parser.error("--bce-prior-smoothing requires the standard supervised BCE branch")
    if bool(args.primary_teacher_checkpoint) != bool(args.auxiliary_teacher_checkpoint):
        parser.error("adaptive distillation requires both teacher checkpoints")
    if sum((offline_distillation, fixed_online_distillation, adaptive_distillation)) > 1:
        parser.error("offline, fixed online, and adaptive distillation are mutually exclusive")
    if (offline_distillation or fixed_online_distillation) != (args.distill_weight > 0):
        parser.error("offline/fixed online distillation requires positive --distill-weight")
    if adaptive_distillation and args.distill_weight:
        parser.error("adaptive distillation uses its fixed routing strengths, not --distill-weight")
    if args.teacher_tta and len(args.teacher_tta) != len(args.teacher_checkpoint):
        parser.error("repeat --teacher-tta exactly once per --teacher-checkpoint")
    if args.teacher_weight and len(args.teacher_weight) != len(args.teacher_checkpoint):
        parser.error("repeat --teacher-weight exactly once per --teacher-checkpoint")
    if fixed_online_distillation:
        if not args.teacher_tta:
            args.teacher_tta = [1] * len(args.teacher_checkpoint)
        if not args.teacher_weight:
            args.teacher_weight = [1 / len(args.teacher_checkpoint)] * len(args.teacher_checkpoint)
        if any(value not in TTA_LEVELS for value in args.teacher_tta):
            parser.error(f"teacher TTA profiles must be one of {tuple(TTA_LEVELS)}")
        if any(not math.isfinite(value) or value < 0 for value in args.teacher_weight):
            parser.error("teacher weights must be finite and non-negative")
        total_teacher_weight = sum(args.teacher_weight)
        if total_teacher_weight <= 0:
            parser.error("at least one teacher weight must be positive")
        args.teacher_weight = [value / total_teacher_weight for value in args.teacher_weight]
    elif args.teacher_tta or args.teacher_weight:
        parser.error("teacher TTA/weights require --teacher-checkpoint")
    if args.primary_teacher_tta not in TTA_LEVELS or args.auxiliary_teacher_tta not in TTA_LEVELS:
        parser.error(f"adaptive teacher TTA profiles must be one of {tuple(TTA_LEVELS)}")
    if adaptive_distillation and args.loss != "bce":
        parser.error("adaptive distillation currently requires --loss bce")
    if adaptive_distillation and args.ap_ranking_weight:
        parser.error("adaptive distillation cannot be combined with AP ranking in this experiment")
    if adaptive_distillation and (args.image_auxiliary_weight or args.same_view_consistency_weight):
        parser.error("adaptive distillation is isolated from subgroup auxiliary losses")
    detail_losses = (
        args.image_auxiliary_weight
        or args.same_view_consistency_weight
        or args.view_adversarial_weight
    )
    if detail_losses and args.head in {
        "class_view_attention", "spatial_csra", "chexfusion_lite", "label_query",
    }:
        parser.error(f"--head {args.head} does not expose per-image auxiliary outputs")
    if args.ap_ranking_weight and (args.image_auxiliary_weight or args.same_view_consistency_weight):
        parser.error("AP ranking is isolated from subgroup auxiliary losses")
    if args.asl_gamma_negative < 0 or args.asl_gamma_positive < 0:
        parser.error("ASL gamma values must be non-negative")
    if not 0 <= args.asl_clip < 1:
        parser.error("--asl-clip must be in [0, 1)")
    if args.lr <= 0 or (args.head_lr is not None and args.head_lr <= 0):
        parser.error("learning rates must be positive")
    if args.workers < 0 or args.clip_grad < 0 or args.weight_decay < 0:
        parser.error("workers, clip-grad and weight-decay must be non-negative")
    if args.sampling_max_weight < 1:
        parser.error("--sampling-max-weight must be at least 1")
    if (
        config.model_name == "swin_tiny_patch4_window7_224"
        and not args.timm_name.startswith("swin_tiny_patch4_window7_224.")
    ):
        parser.error("this entry supports Swin-Tiny window7 checkpoints only")
    config = replace(
        config, image_size=args.image_size, max_images=args.max_images,
        batch_size=args.batch_size, learning_rate=args.lr, epochs=args.epochs,
        weight_decay=args.weight_decay, dropout=args.dropout, timm_name=args.timm_name,
        in_chans=1 if args.normalization == "gray" else 3,
        normalization=args.normalization, resize_mode=args.resize_mode,
        hflip_probability=args.hflip,
        head_type=args.head,
        view_adversarial=args.view_adversarial_weight > 0,
        ap_single_residual=args.ap_single_residual,
        layout_residual=args.layout_residual,
        view_quality_gate=args.view_quality_gate,
        mil_temperature=args.mil_temperature,
    )
    run_dir = args.output / config.model_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.csv"
    if metrics_path.exists() and args.resume is None:
        raise FileExistsError(f"existing run: {run_dir}; use a new output or --resume")
    def json_value(value):
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, list):
            return [json_value(item) for item in value]
        return value

    run_config = {key: json_value(value) for key, value in vars(args).items()}
    run_config["model"] = config.to_dict()
    run_config["dataset_worker_rng"] = "torch_worker_seed_v1"
    run_config["manifest_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (("train", args.train_csv), ("valid", args.valid_csv))
    }
    run_config["distill_target_sha256"] = (
        hashlib.sha256(args.distill_targets.read_bytes()).hexdigest()
        if args.distill_targets else None
    )
    run_config["jtt_hard_studies_sha256"] = (
        hashlib.sha256(args.jtt_hard_studies.read_bytes()).hexdigest()
        if args.jtt_hard_studies else None
    )
    run_config["teacher_checkpoint_sha256"] = {
        name: hashlib.sha256(path.read_bytes()).hexdigest()
        for name, path in (
            ("primary", args.primary_teacher_checkpoint),
            ("auxiliary", args.auxiliary_teacher_checkpoint),
        ) if path
    }
    run_config["fixed_teacher_checkpoint_sha256"] = [
        hashlib.sha256(path.read_bytes()).hexdigest()
        for path in args.teacher_checkpoint
    ]
    if args.resume:
        previous = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        # Older runs had no Gamma augmentation; only the disabled default is compatible.
        previous.setdefault("gamma_probability", 0.0)
        previous.setdefault("strong_intensity_augmentation", False)
        previous.setdefault("geometry", "legacy")
        previous.setdefault("asl_gamma_negative", 4.0)
        previous.setdefault("asl_gamma_positive", 1.0)
        previous.setdefault("asl_clip", 0.05)
        previous.setdefault("view_dropout_probability", 0.0)
        previous.setdefault("auxiliary_view_dropout_probability", 0.0)
        previous.setdefault("ap_multi_augmentation", False)
        previous.setdefault("ap_multi_view_dropout_probability", 0.0)
        previous.setdefault("ap_multi_near_duplicate_suppression", False)
        previous.setdefault("near_duplicate_hamming_threshold", 4)
        previous.setdefault("near_duplicate_correlation_threshold", 0.995)
        previous.setdefault("unknown_scanned_augmentation", False)
        previous.setdefault("ap_only_augmentation", False)
        previous.setdefault("single_image_dual_augmentation", False)
        previous.setdefault("robust_view_labels", False)
        previous.setdefault("image_auxiliary_weight", 0.0)
        previous.setdefault("same_view_consistency_weight", 0.0)
        previous.setdefault("group_dro_weight", 0.0)
        previous.setdefault("group_dro_eta", 0.03)
        previous.setdefault("jtt_hard_studies", None)
        previous.setdefault("jtt_upweight", 1.0)
        previous.setdefault("view_adversarial_weight", 0.0)
        previous.setdefault("jtt_hard_studies_sha256", None)
        previous.setdefault("ap_single_residual", False)
        previous.setdefault("layout_residual", False)
        previous.setdefault("view_quality_gate", False)
        previous.setdefault("mil_temperature", 1.0)
        previous["model"].setdefault("layout_residual", False)
        previous["model"].setdefault("view_quality_gate", False)
        previous["model"].setdefault("mil_temperature", 1.0)
        previous.setdefault("init_checkpoint", None)
        previous.setdefault("allow_head_change", False)
        previous.setdefault("bce_prior_smoothing", 0.0)
        previous.setdefault("bce_pneumonia_pos_weight", 1.0)
        previous.setdefault("ap_ranking_weight", 0.0)
        previous.setdefault("ap_ranking_late_weight", None)
        previous.setdefault("ap_ranking_late_epoch", None)
        previous.setdefault("ranking_mode", "ap_only")
        previous.setdefault("ranking_start_epoch", 1)
        previous.setdefault("log_ap_ranking", False)
        previous.setdefault("distill_targets", None)
        previous.setdefault("distill_weight", 0.0)
        previous.setdefault("distill_temperature", 2.0)
        previous.setdefault("distill_target_sha256", None)
        previous.setdefault("primary_teacher_checkpoint", None)
        previous.setdefault("auxiliary_teacher_checkpoint", None)
        previous.setdefault("primary_teacher_tta", 1)
        previous.setdefault("auxiliary_teacher_tta", 1)
        previous.setdefault("teacher_checkpoint", [])
        previous.setdefault("teacher_tta", [])
        previous.setdefault("teacher_weight", [])
        previous.setdefault("teacher_checkpoint_sha256", {})
        previous.setdefault("fixed_teacher_checkpoint_sha256", [])
        previous.setdefault("dataset_worker_rng", "legacy_shared_worker_stream")
        # A memory fallback may change the physical microbatch while preserving
        # the effective batch via gradient accumulation. ModelConfig mirrors the
        # physical batch, so normalize that metadata before the strict check.
        previous["model"]["batch_size"] = run_config["model"]["batch_size"]
        # These flags are used only for the one-time checkpoint import.  A true
        # resume loads the already-converted run checkpoint and must not repeat
        # (or require) them.
        # A checkpoint may be resumed on another host/OS.  The raw manifest
        # hashes below still have to match, while absolute filesystem paths do
        # not carry scientific meaning and necessarily change across hosts.
        resume_ignored = {
            "resume", "workers", "init_checkpoint", "allow_head_change",
            "batch_size", "accumulation_steps",
            "train_csv", "valid_csv", "image_root", "output", "valid_batch_size",
        }
        for key in run_config:
            if key not in resume_ignored and previous[key] != run_config[key]:
                raise ValueError(f"resume configuration mismatch: {key}")
    else:
        (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.float16 if args.amp_dtype == "float16" else torch.bfloat16
    if device.type == "cuda" and amp_dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        parser.error("--amp-dtype bfloat16 is not supported by this GPU")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = args.cudnn_benchmark
        # Leave 1 GiB for CUDA context/non-PyTorch allocations within project cap.
        total = torch.cuda.get_device_properties(device).total_memory
        budget = (args.gpu_memory_limit_gib - 1.0) * 1024**3
        if budget <= 0:
            raise ValueError("GPU budget too small")
        torch.cuda.set_per_process_memory_fraction(min(1.0, budget / total), torch.cuda.current_device())

    hard_study_ids = _read_study_ids(args.jtt_hard_studies) if args.jtt_hard_studies else set()
    train_set = StudyDataset(
        args.train_csv,
        args.image_root,
        make_transforms(
            args.image_size, train=True, normalization=config.normalization,
            hflip_probability=args.hflip, resize_mode=config.resize_mode,
            gamma_probability=args.gamma_probability,
            geometry=args.geometry,
            gamma_range=(0.8, 1.2) if args.strong_intensity_augmentation else (0.9, 1.1),
            brightness=0.1 if args.strong_intensity_augmentation else 0.0,
            contrast=0.15 if args.strong_intensity_augmentation else 0.0,
            autocontrast_probability=0.1 if args.strong_intensity_augmentation else 0.0,
            blur_probability=0.1 if args.strong_intensity_augmentation else 0.0,
            noise_probability=0.1 if args.strong_intensity_augmentation else 0.0,
            noise_std=0.01 if args.strong_intensity_augmentation else 0.0,
            erase_probability=args.erase_probability,
        ),
        config.num_classes,
        args.max_images,
        train=True,
        seed=args.seed,
        limit=args.max_train_studies,
        view_dropout_probability=args.view_dropout_probability,
        auxiliary_view_dropout_probability=args.auxiliary_view_dropout_probability,
        robust_view_labels=args.robust_view_labels,
        hard_study_ids=hard_study_ids,
        ap_multi_transform=(
            make_transforms(
                args.image_size, train=True, normalization=config.normalization,
                hflip_probability=0.0, resize_mode=config.resize_mode,
                gamma_probability=0.4, geometry="ap_multi",
                brightness=0.1, contrast=0.15, gamma_range=(0.85, 1.2),
            )
            if args.ap_multi_augmentation else None
        ),
        ap_multi_view_dropout_probability=args.ap_multi_view_dropout_probability,
        ap_multi_near_duplicate_suppression=args.ap_multi_near_duplicate_suppression,
        near_duplicate_hamming_threshold=args.near_duplicate_hamming_threshold,
        near_duplicate_correlation_threshold=args.near_duplicate_correlation_threshold,
        unknown_scanned_transform=(
            make_transforms(
                args.image_size, train=True, normalization=config.normalization,
                hflip_probability=0.0, resize_mode=config.resize_mode,
                gamma_probability=0.6, gamma_range=(0.7, 1.35),
                geometry="conservative", brightness=0.15, contrast=0.25,
                autocontrast_probability=0.3, blur_probability=0.2,
                noise_probability=0.25, noise_std=0.015,
            ) if args.unknown_scanned_augmentation else None
        ),
        ap_only_transform=(
            make_transforms(
                args.image_size, train=True, normalization=config.normalization,
                hflip_probability=0.5, resize_mode=config.resize_mode,
                gamma_probability=0.4, gamma_range=(0.8, 1.2),
                geometry="conservative", brightness=0.1, contrast=0.15,
            ) if args.ap_only_augmentation else None
        ),
        single_image_transform=(
            make_transforms(
                args.image_size, train=True, normalization=config.normalization,
                hflip_probability=0.0, resize_mode=config.resize_mode,
                gamma_probability=0.4, gamma_range=(0.85, 1.2),
                geometry="conservative", brightness=0.1, contrast=0.15,
            ) if args.single_image_dual_augmentation else None
        ),
        single_image_dual_augmentation=args.single_image_dual_augmentation,
    )
    valid_set = StudyDataset(
        args.valid_csv,
        args.image_root,
        make_transforms(
            args.image_size, train=False, normalization=config.normalization,
            resize_mode=config.resize_mode,
        ),
        config.num_classes,
        args.max_images,
        limit=args.max_valid_studies,
        robust_view_labels=args.robust_view_labels,
        ap_multi_near_duplicate_suppression=args.ap_multi_near_duplicate_suppression,
        near_duplicate_hamming_threshold=args.near_duplicate_hamming_threshold,
        near_duplicate_correlation_threshold=args.near_duplicate_correlation_threshold,
    )
    if not len(train_set) or not len(valid_set):
        raise ValueError("training and validation datasets must not be empty")
    # Check the actual manifests used by this invocation, including every CV fold.
    for field in ("Study_id", "Subject_id", "Dicom_id", "image_path"):
        train_values = {row.get(field) for sid in train_set.study_ids for row in train_set.rows[sid]}
        valid_values = {row.get(field) for sid in valid_set.study_ids for row in valid_set.rows[sid]}
        if None in train_values or None in valid_values:
            raise ValueError(f"manifest requires {field}")
        if train_values & valid_values:
            raise ValueError(f"train/valid overlap: {field}")
    print(
        "targeted_subgroups=" + json.dumps({
            "unknown_scanned_domain": sum(
                train_set.subgroups[sid]["unknown_scanned_domain"] for sid in train_set.study_ids
            ),
            "AP_only": sum(train_set.subgroups[sid]["AP_only"] for sid in train_set.study_ids),
            "single_image": sum(
                train_set.subgroups[sid]["single_image"] for sid in train_set.study_ids
            ),
        }, sort_keys=True),
        flush=True,
    )
    if args.ap_multi_near_duplicate_suppression:
        print(
            "near_duplicate_suppression="
            f"train:{train_set.duplicate_suppression_stats} "
            f"valid:{valid_set.duplicate_suppression_stats}",
            flush=True,
        )
    if hard_study_ids:
        unknown_hard = hard_study_ids.difference(train_set.study_ids)
        if unknown_hard:
            raise ValueError(f"JTT hard list contains unknown Study_id={sorted(unknown_hard)[0]}")
        print(f"jtt_hard_studies={len(hard_study_ids)} upweight={args.jtt_upweight}", flush=True)
    distill_targets = (
        read_soft_targets(args.distill_targets, config.num_classes)
        if args.distill_targets else None
    )
    if distill_targets is not None:
        missing = set(train_set.study_ids).difference(distill_targets)
        if missing:
            raise ValueError(f"distillation targets miss Study_id={sorted(missing)[0]}")
    train_sampler = (
        _sqrt_inverse_sampler(train_set, args.sampling_max_weight)
        if args.sampling == "sqrt-inverse" else (
            metadata_sampler(train_set, args.sampling, args.sampling_max_weight)
            if args.sampling in {"patient", "source"} else None
        )
    )
    if args.smoke_steps:
        # Retain complete train-only class/source statistics, but exercise the
        # largest real studies first to bound the variable-view memory peak.
        train_sampler = sorted(range(len(train_set)), key=lambda i: -len(train_set.rows[train_set.study_ids[i]]))[:max(32, args.batch_size * args.accumulation_steps)]
    train_loader = _loader(
        train_set, args.batch_size, args.workers, shuffle=True, sampler=train_sampler,
    )
    valid_loader = _loader(
        valid_set, args.valid_batch_size or args.batch_size, args.workers, shuffle=False,
    )
    model = build_model(
        pretrained=False if args.resume or args.init_checkpoint else None, config=config,
    ).to(device)
    adaptive_teachers = None
    fixed_teachers: list[nn.Module] = []
    if adaptive_distillation:
        primary_teacher, primary_provenance = load_frozen_teacher(
            args.primary_teacher_checkpoint, device, config, same_architecture=True,
        )
        auxiliary_teacher, auxiliary_provenance = load_frozen_teacher(
            args.auxiliary_teacher_checkpoint, device, config, same_architecture=False,
        )
        adaptive_teachers = (primary_teacher, auxiliary_teacher)
        (run_dir / "teachers.json").write_text(json.dumps({
            "policy": {
                "routing": "per_class_label_aware_multiview_v1",
                "temperature": args.distill_temperature,
                "primary_tta": args.primary_teacher_tta,
                "auxiliary_tta": args.auxiliary_teacher_tta,
                "close_primary_weight": 0.70,
                "decisive_winner_weight": 0.85,
                "close_strength": 0.15,
                "decisive_strength": 0.30,
                "error_margin": 0.20,
                "winner_confidence": 0.70,
                "both_wrong": "disable_distillation",
            },
            "primary": primary_provenance,
            "auxiliary": auxiliary_provenance,
        }, indent=2), encoding="utf-8")
    elif fixed_online_distillation:
        fixed_provenance = []
        for checkpoint, tta_level, weight in zip(
            args.teacher_checkpoint, args.teacher_tta, args.teacher_weight,
        ):
            teacher, provenance = load_frozen_teacher(
                checkpoint, device, config, same_architecture=False,
            )
            fixed_teachers.append(teacher)
            fixed_provenance.append({
                **provenance, "tta": tta_level, "weight": weight,
            })
        (run_dir / "teachers.json").write_text(json.dumps({
            "policy": {
                "routing": "fixed_weight_multiview_v1",
                "temperature": args.distill_temperature,
                "distill_weight": args.distill_weight,
            },
            "teachers": fixed_provenance,
        }, indent=2), encoding="utf-8")
    if args.init_checkpoint:
        provenance = initialize_finetune(
            model, config, args.init_checkpoint, args.allow_head_change,
        )
        (run_dir / "initialization.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8",
        )
    if args.gradient_checkpointing:
        if not hasattr(model.backbone, "set_grad_checkpointing"):
            raise ValueError("backbone does not support gradient checkpointing")
        model.backbone.set_grad_checkpointing(True)
    ema_model = (
        AveragedModel(model, device=device, multi_avg_fn=get_ema_multi_avg_fn(args.model_ema_decay))
        if args.model_ema_decay else None
    )
    if ema_model is not None and args.init_checkpoint:
        ema_model.update_parameters(model)
    pos_weight = None
    bce_target_prior = None
    if args.loss != "bce" and args.bce_pos_weight != "none":
        parser.error("--bce-pos-weight requires --loss bce")
    if args.loss in {"asl", "weighted_asl"}:
        prevalence = None
        if args.loss == "weighted_asl":
            labels = torch.stack([train_set.labels[key] for key in train_set.study_ids])
            prevalence = labels.float().mean(0)
            print(f"weighted_asl_train_prevalence={prevalence.tolist()}", flush=True)
        criterion = AsymmetricLoss(
            args.asl_gamma_negative, args.asl_gamma_positive, args.asl_clip,
            class_prevalence=prevalence,
        ).to(device)
    elif args.loss == "ral":
        criterion = RobustAsymmetricLoss()
    elif args.loss == "bce":
        if args.bce_pos_weight == "sqrt" or args.bce_prior_smoothing:
            labels = torch.stack([train_set.labels[key] for key in train_set.study_ids])
        if args.bce_prior_smoothing:
            prevalence = labels.float().mean(0)
            bce_target_prior = prevalence.to(device)
            print(f"bce_prior_smoothing={args.bce_prior_smoothing} train_prevalence={prevalence.tolist()}", flush=True)
        if args.bce_pos_weight == "sqrt":
            positives = labels.sum(0)
            if (positives == 0).any():
                raise ValueError("BCE positive weighting requires every class in training")
            pos_weight = torch.sqrt((len(train_set) - positives) / positives).clamp(1, 4).to(device)
            print(f"bce_pos_weight={pos_weight.cpu().tolist()}", flush=True)
        elif args.bce_pneumonia_pos_weight != 1:
            pos_weight = torch.ones(config.num_classes, device=device)
            pos_weight[PNEUMONIA_INDEX] = args.bce_pneumonia_pos_weight
            print(f"bce_pos_weight={pos_weight.cpu().tolist()}", flush=True)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        labels = torch.stack([train_set.labels[key] for key in train_set.study_ids])
        criterion = DistributionBalancedLoss(labels.sum(0), len(train_set)).to(device)
    group_dro = GroupDROLoss(5, args.group_dro_eta).to(device) if args.group_dro_weight else None
    if args.head_only:
        # Freeze every representation/fusion parameter, train the final classifier only.
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith("head."))
    optimizer = build_optimizer(model, args.optimizer, args.lr, args.head_lr or args.lr,
                                args.weight_decay, args.group_decay)
    updates_per_epoch = math.ceil(len(train_loader) / args.accumulation_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: lr_multiplier(step, args.epochs * updates_per_epoch,
                                            round(args.warmup_epochs * updates_per_epoch)),
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16,
    )

    best_auc = -1.0
    best_raw_auc = -1.0
    epochs_without_improvement = 0
    start_epoch = 1
    if args.init_checkpoint and not args.smoke_steps:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            initial = evaluate(
                model, valid_loader, device, amp_dtype,
                log_every=args.log_every, phase="initial_validation",
            )
        if not math.isfinite(initial["official_primary"]):
            raise FloatingPointError("non-finite final-round validation primary metric")
        best_auc = best_raw_auc = initial["official_primary"]
        (run_dir / "initial_metrics.json").write_text(
            json.dumps(initial, indent=2), encoding="utf-8",
        )
        initial_state = {
            "model_state_dict": model.state_dict(), "config": config.to_dict(),
            "epoch": 0, "official_primary": best_auc,
            "macro_auc": initial["macro_auc"], "macro_f1": initial["macro_f1"],
        }
        save_checkpoint(initial_state, run_dir / "best.pt")
        if ema_model is not None:
            save_checkpoint(dict(initial_state, weights_source="ema"), run_dir / "best_ema.pt")
            save_checkpoint(dict(initial_state, weights_source="raw"), run_dir / "best_raw.pt")
        print(json.dumps({"phase": "initial_validation", **initial}), flush=True)
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        with metrics_path.open(newline="", encoding="utf-8") as file:
            saved_rows = list(csv.DictReader(file))
        if not saved_rows or int(saved_rows[-1]["epoch"]) != state["epoch"]:
            raise ValueError("metrics/checkpoint epoch mismatch; inspect interrupted save before resuming")
        model.load_state_dict(state["model_state_dict"])
        if ema_model is not None:
            ema_model.load_state_dict(state["ema_state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        if group_dro is not None and state.get("group_dro_state_dict") is not None:
            group_dro.load_state_dict(state["group_dro_state_dict"])
        best_auc = state["best_auc"]
        best_raw_auc = state.get("best_raw_auc", -1.0)
        epochs_without_improvement = state["epochs_without_improvement"]
        start_epoch = state["epoch"] + 1
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        random.setstate(state["python_rng"])
        # Worker-local augmentation streams restart on resume; not bitwise replay.
        if _should_stop(args.early_stopping_patience, epochs_without_improvement):
            raise ValueError("run already reached early stopping")
    (run_dir / "environment.json").write_text(json.dumps({
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }, indent=2), encoding="utf-8")
    print(
        f"model={config.model_name} device={device} train_studies={len(train_set)} "
        f"valid_studies={len(valid_set)} epochs={args.epochs} batch_size={args.batch_size}",
        flush=True,
    )
    with metrics_path.open("a" if args.resume else "w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(
            metrics_file,
            fieldnames=(
                "epoch", "train_loss", "valid_diagnostic_bce",
                "macro_auc", "macro_auc_9", "macro_average_precision_9",
                "official_primary", "macro_f1", "weighted_f1_9",
                "lr", "seconds", "peak_gpu_mb",
            ),
        )
        if not args.resume:
            writer.writeheader()
        for epoch in range(start_epoch, args.epochs + 1):
            started = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            backbone_trainable = not args.head_only and epoch > args.freeze_backbone_epochs
            _set_backbone_trainable(model, backbone_trainable)
            model.train()
            if not backbone_trainable:
                model.backbone.eval()
            if args.head_only:
                model.eval()
                model.head.train()
            running_loss = 0.0
            running_base_loss = 0.0
            running_distill_loss = 0.0
            running_image_auxiliary_loss = 0.0
            running_consistency_loss = 0.0
            running_group_dro_loss = 0.0
            running_view_adversarial_loss = 0.0
            routing_counts = {
                "primary_better": 0, "auxiliary_better": 0,
                "both_wrong": 0, "decisive": 0, "total_labels": 0,
            }
            ranking_weight = args.ap_ranking_weight
            if args.ap_ranking_late_epoch is not None and epoch >= args.ap_ranking_late_epoch:
                ranking_weight = args.ap_ranking_late_weight
            track_ranking = epoch >= args.ranking_start_epoch and (args.log_ap_ranking or ranking_weight > 0)
            ranking_sums = torch.zeros(4, device=device)
            ranking_pairs = torch.zeros(config.num_classes, device=device, dtype=torch.long)
            ranking_batches = torch.zeros_like(ranking_pairs)
            seen = 0
            overflow_streak = 0
            optimizer.zero_grad(set_to_none=True)
            for step, batch in enumerate(train_loader, start=1):
                images = batch["images"].to(device, non_blocking=True)
                view_ids = batch["view_ids"].to(device, non_blocking=True)
                view_mask = batch["view_mask"].to(device, non_blocking=True)
                targets = batch["targets"].to(device, non_blocking=True)
                mixed_count = 0
                if args.mixup_alpha > 0:
                    images, targets, mixed_count = study_mixup(images, targets, view_ids, view_mask, args.mixup_alpha)
                loss_targets = targets if bce_target_prior is None else torch.lerp(
                    targets.float(), bce_target_prior, args.bce_prior_smoothing,
                )
                primary_view_logits = auxiliary_view_logits = None
                fixed_teacher_view_logits = None
                dro_loss = targets.new_zeros(())
                if adaptive_teachers is not None:
                    primary_view_logits = frozen_teacher_multiview_logits(
                        adaptive_teachers[0], images, view_ids, view_mask,
                        args.primary_teacher_tta, amp_dtype,
                    ).clone()
                    auxiliary_view_logits = frozen_teacher_multiview_logits(
                        adaptive_teachers[1], images, view_ids, view_mask,
                        args.auxiliary_teacher_tta, amp_dtype,
                    ).clone()
                elif fixed_teachers:
                    fixed_teacher_view_logits = [
                        frozen_teacher_multiview_logits(
                            teacher, images, view_ids, view_mask, tta_level, amp_dtype,
                        ).clone()
                        for teacher, tta_level in zip(fixed_teachers, args.teacher_tta)
                    ]
                with torch.autocast(
                    device_type=device.type,
                    dtype=amp_dtype,
                    enabled=device.type == "cuda",
                ):
                    needs_details = (
                        args.image_auxiliary_weight > 0
                        or args.same_view_consistency_weight > 0
                        or args.view_adversarial_weight > 0
                    )
                    details = (
                        model(images, view_ids, view_mask, return_details=True)
                        if needs_details else model(images, view_ids, view_mask)
                    )
                    if isinstance(details, dict):
                        logits = details["logits"]
                    else:
                        logits = details
                    if adaptive_teachers is None:
                        if group_dro is not None or hard_study_ids:
                            study_losses = per_study_bce(logits, loss_targets, pos_weight)
                            if hard_study_ids:
                                hard = batch["is_hard"].to(device, non_blocking=True)
                                jtt_weights = 1 + hard.to(study_losses.dtype) * (args.jtt_upweight - 1)
                                study_losses = study_losses * jtt_weights
                                erm_loss = study_losses.sum() / jtt_weights.sum()
                            else:
                                erm_loss = study_losses.mean()
                            if group_dro is not None:
                                dro_loss = group_dro(study_losses, _subgroup_ids(batch, device))
                                base_loss = (
                                    (1 - args.group_dro_weight) * erm_loss
                                    + args.group_dro_weight * dro_loss
                                )
                            else:
                                base_loss = erm_loss
                        else:
                            base_loss = criterion(logits, loss_targets)
                if adaptive_teachers is not None:
                    loss, base_loss, distill_loss, routes = (
                        adaptive_multiview_teacher_distillation_loss(
                            logits, targets, primary_view_logits, auxiliary_view_logits,
                            args.distill_temperature, pos_weight,
                        )
                    )
                    for key, value in routes.items():
                        routing_counts[key] += value
                elif fixed_teachers:
                    distill_loss = multiview_teacher_distillation_loss(
                        logits,
                        fixed_teacher_view_logits,
                        args.teacher_weight,
                        args.distill_temperature,
                    )
                    loss = (
                        (1 - args.distill_weight) * base_loss
                        + args.distill_weight * distill_loss
                    )
                elif distill_targets is not None:
                    teacher = torch.stack([
                        distill_targets[study_id] for study_id in batch["study_ids"]
                    ]).to(device, non_blocking=True)
                    distill_loss = binary_distillation_loss(
                        logits, teacher, args.distill_temperature,
                    )
                    loss = (
                        (1 - args.distill_weight) * base_loss
                        + args.distill_weight * distill_loss
                    )
                else:
                    distill_loss = logits.new_zeros(())
                    loss = base_loss
                image_auxiliary_loss = logits.new_zeros(())
                consistency_loss = logits.new_zeros(())
                view_adversarial_loss = logits.new_zeros(())
                if isinstance(details, dict):
                    if args.image_auxiliary_weight > 0:
                        image_auxiliary_loss = image_auxiliary_bce(
                            details["image_logits"], targets,
                            view_mask & ((view_ids == 1) | (view_ids == 2)) if args.image_auxiliary_scope == "frontal" else view_mask,
                            pos_weight,
                        )
                        loss = loss + args.image_auxiliary_weight * image_auxiliary_loss
                    if args.same_view_consistency_weight > 0:
                        consistency_loss = same_view_consistency_loss(
                            details["image_logits"], view_ids, view_mask,
                        )
                        loss = loss + args.same_view_consistency_weight * consistency_loss
                    if args.view_adversarial_weight > 0:
                        valid_views = view_mask
                        view_targets = (view_ids[valid_views] - 1).clamp(0, 3)
                        view_adversarial_loss = torch.nn.functional.cross_entropy(
                            details["view_logits"][valid_views].float(), view_targets,
                        )
                        loss = loss + args.view_adversarial_weight * view_adversarial_loss
                if track_ranking:
                    ap_only = batch["ap_only"].to(device, non_blocking=True)
                    if args.ranking_mode == "ap_only":
                        ranking_loss, pairs = ap_pairwise_ranking_loss(logits, targets, ap_only)
                    else:
                        ranking_loss, pairs = matched_view_ranking_loss(
                            logits, targets, view_ids, view_mask,
                            stratified=args.ranking_mode == "matched_stratified",
                            ap_weighted=args.ranking_mode == "matched_ap_top3",
                            colabel=args.ranking_mode == "matched_colabel_top3",
                        )
                    if ranking_weight > 0:
                        loss = base_loss + ranking_weight * ranking_loss
                    ranking_sums += torch.stack([
                        base_loss.detach(), ranking_loss.detach(),
                        (pairs > 0).any().float(), ap_only.sum().float(),
                    ])
                    ranking_pairs += pairs
                    ranking_batches += pairs > 0
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite loss epoch={epoch} step={step}")
                group_start = ((step - 1) // args.accumulation_steps) * args.accumulation_steps
                group_samples = min(args.batch_size * args.accumulation_steps,
                                    len(train_set) - group_start * args.batch_size)
                scaler.scale(loss * len(targets) / group_samples).backward()
                if step % args.accumulation_steps == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.clip_grad or float("inf"), error_if_nonfinite=False,
                    )
                    finite_grad = bool(torch.isfinite(norm))
                    if not finite_grad and not scaler.is_enabled():
                        raise FloatingPointError("non-finite gradients without AMP scaling")
                    scaler.step(optimizer)
                    scaler.update()
                    if finite_grad:
                        scheduler.step()
                        if ema_model is not None:
                            ema_model.update_parameters(model)
                        overflow_streak = 0
                    else:
                        overflow_streak += 1
                        print(f"amp_overflow epoch={epoch} step={step} scale={scaler.get_scale()}", flush=True)
                        if overflow_streak >= 8:
                            raise FloatingPointError("eight consecutive AMP gradient overflows")
                    optimizer.zero_grad(set_to_none=True)
                if args.smoke_steps and step >= max(args.smoke_steps, args.accumulation_steps):
                    peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
                    result = {"smoke_passed": True, "steps": step, "loss": float(loss.item()), "peak_allocated_gib": peak,
                              "physical_batch": args.batch_size, "effective_batch": args.batch_size * args.accumulation_steps}
                    if track_ranking:
                        result["ranking_active_batches"] = int(ranking_sums[2].item())
                        result["ranking_weight"] = ranking_weight
                    (run_dir / "smoke.json").write_text(json.dumps(result, indent=2))
                    print("SMOKE_PASS " + json.dumps(result), flush=True)
                    return
                running_loss += loss.item() * len(targets)
                running_base_loss += base_loss.item() * len(targets)
                running_distill_loss += distill_loss.item() * len(targets)
                running_image_auxiliary_loss += image_auxiliary_loss.item() * len(targets)
                running_consistency_loss += consistency_loss.item() * len(targets)
                running_group_dro_loss += dro_loss.item() * len(targets)
                running_view_adversarial_loss += view_adversarial_loss.item() * len(targets)
                seen += len(targets)
                if step == 1 or step % args.log_every == 0 or step == len(train_loader):
                    ranking_log = f" mixup_studies={mixed_count}" if args.mixup_alpha else ""
                    if track_ranking:
                        sums = ranking_sums.tolist()
                        ranking_log = (
                            f" asl={sums[0] / step:.6f} ap_rank={sums[1] / step:.6f}"
                            f" rank_weight={ranking_weight:g}"
                            f" rank_active_batches={int(sums[2])}/{step}"
                        )
                    if distill_targets is not None or adaptive_teachers is not None or fixed_teachers:
                        ranking_log += (
                            f" supervised={running_base_loss / seen:.6f}"
                            f" distill={running_distill_loss / seen:.6f}"
                        )
                    if args.image_auxiliary_weight > 0:
                        ranking_log += f" image_aux={running_image_auxiliary_loss / seen:.6f}"
                    if args.same_view_consistency_weight > 0:
                        ranking_log += f" same_view={running_consistency_loss / seen:.6f}"
                    if group_dro is not None:
                        ranking_log += f" group_dro={running_group_dro_loss / seen:.6f}"
                    if args.view_adversarial_weight > 0:
                        ranking_log += f" view_adv={running_view_adversarial_loss / seen:.6f}"
                    if adaptive_teachers is not None and routing_counts["total_labels"]:
                        total = routing_counts["total_labels"]
                        ranking_log += (
                            f" route_primary={routing_counts['primary_better'] / total:.3f}"
                            f" route_aux={routing_counts['auxiliary_better'] / total:.3f}"
                            f" route_both_wrong={routing_counts['both_wrong'] / total:.3f}"
                        )
                    print(
                        f"epoch={epoch}/{args.epochs} step={step}/{len(train_loader)} "
                        f"loss={running_loss / seen:.6f}{ranking_log}",
                        flush=True,
                    )
            if adaptive_teachers is not None:
                routing_row = {"epoch": epoch, **routing_counts}
                with (run_dir / "adaptive_distillation_metrics.jsonl").open(
                    "a", encoding="utf-8",
                ) as file:
                    file.write(json.dumps(routing_row) + "\n")
                print(json.dumps({"phase": "adaptive_distillation", **routing_row}), flush=True)
            if track_ranking:
                sums = ranking_sums.tolist()
                ranking_row = {
                    "epoch": epoch, "microbatches": len(train_loader),
                    "base_loss_batch_mean": sums[0] / len(train_loader),
                    "ranking_loss_batch_mean": sums[1] / len(train_loader),
                    "ranking_weight": ranking_weight,
                    "weighted_ranking_loss_batch_mean": ranking_weight * sums[1] / len(train_loader),
                    "ap_study_visits": int(sums[3]), "active_batches": int(sums[2]),
                    "active_batch_fraction": sums[2] / len(train_loader),
                    "class_pair_counts": ranking_pairs.tolist(),
                    "class_active_batches": ranking_batches.tolist(),
                    "class_ids": list(range(1, config.num_classes + 1)),
                }
                with (run_dir / "ap_ranking_metrics.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(ranking_row) + "\n")
                print(json.dumps({"phase": "ap_ranking", **ranking_row}), flush=True)
            raw_validation = None
            if ema_model is not None:
                # The extra validation iterator must not change next epoch's sampling RNG.
                with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                    raw_validation = evaluate(
                        model, valid_loader, device, amp_dtype,
                        log_every=args.log_every, phase="raw_validation",
                    )
                if not math.isfinite(raw_validation["official_primary"]):
                    raise FloatingPointError("non-finite raw final-round primary metric")
                if raw_validation["official_primary"] > best_raw_auc:
                    best_raw_auc = raw_validation["official_primary"]
                    save_checkpoint({
                        "model_state_dict": model.state_dict(), "config": config.to_dict(),
                        "epoch": epoch, "official_primary": best_raw_auc,
                        "macro_auc": raw_validation["macro_auc"],
                        "macro_f1": raw_validation["macro_f1"], "weights_source": "raw",
                    }, run_dir / "best_raw.pt")
                # Raw and EMA validation run back-to-back while optimizer and
                # both model copies remain resident.  Release cached
                # activations before the second pass, which is especially
                # important on 16 GB WDDM GPUs and does not change predictions.
                if device.type == "cuda":
                    torch.cuda.empty_cache()
            validation = evaluate(
                ema_model.module if ema_model is not None else model,
                valid_loader,
                device,
                amp_dtype,
                log_every=args.log_every,
                phase="ema_validation" if ema_model is not None else "validation",
            )
            if not math.isfinite(validation["official_primary"]):
                raise FloatingPointError("non-finite final-round validation primary metric")
            if raw_validation is not None:
                comparison = {"epoch": epoch, "raw": raw_validation, "ema": validation}
                with (run_dir / "raw_ema_metrics.jsonl").open("a", encoding="utf-8") as file:
                    file.write(json.dumps(comparison) + "\n")
                print(json.dumps(comparison), flush=True)
            row = {
                "epoch": epoch,
                "train_loss": running_loss / seen,
                "valid_diagnostic_bce": validation["diagnostic_bce"],
                "macro_auc": validation["macro_auc"],
                "macro_auc_9": validation["macro_auc_9"],
                "macro_average_precision_9": validation["macro_average_precision_9"],
                "official_primary": validation["official_primary"],
                "macro_f1": validation["macro_f1"],
                "weighted_f1_9": validation["weighted_f1_9"],
                "lr": scheduler.get_last_lr()[0],
                "seconds": time.perf_counter() - started,
                "peak_gpu_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0,
            }
            writer.writerow(row)
            metrics_file.flush()
            print(json.dumps(row, ensure_ascii=False), flush=True)
            with (run_dir / "class_metrics.jsonl").open("a", encoding="utf-8") as detail:
                detail.write(json.dumps({"epoch": epoch, **validation}) + "\n")
            if validation["official_primary"] > best_auc:
                best_auc = validation["official_primary"]
                epochs_without_improvement = 0
                save_checkpoint(
                    {
                        "model_state_dict": (
                            ema_model.module.state_dict() if ema_model is not None else model.state_dict()
                        ),
                        "config": config.to_dict(),
                        "epoch": epoch,
                        "official_primary": validation["official_primary"],
                        "macro_auc": validation["macro_auc"],
                        "macro_auc_9": validation["macro_auc_9"],
                        "macro_average_precision_9": validation["macro_average_precision_9"],
                        "macro_f1": validation["macro_f1"],
                        "weighted_f1_9": validation["weighted_f1_9"],
                    },
                    run_dir / "best.pt",
                )
                if ema_model is not None:
                    save_checkpoint({
                        "model_state_dict": ema_model.module.state_dict(),
                        "config": config.to_dict(), "epoch": epoch,
                        "official_primary": best_auc,
                        "macro_auc": validation["macro_auc"],
                        "macro_auc_9": validation["macro_auc_9"],
                        "macro_average_precision_9": validation["macro_average_precision_9"],
                        "macro_f1": validation["macro_f1"],
                        "weighted_f1_9": validation["weighted_f1_9"],
                        "weights_source": "ema",
                    }, run_dir / "best_ema.pt")
            else:
                epochs_without_improvement += 1
            save_checkpoint({
                "model_state_dict": model.state_dict(), "config": config.to_dict(),
                "ema_state_dict": ema_model.state_dict() if ema_model is not None else None,
                "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(), "epoch": epoch, "best_auc": best_auc,
                "group_dro_state_dict": group_dro.state_dict() if group_dro is not None else None,
                "best_raw_auc": best_raw_auc,
                "epochs_without_improvement": epochs_without_improvement,
                "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            }, run_dir / "last.pt")
            if _should_stop(args.early_stopping_patience, epochs_without_improvement):
                print(f"early_stopping epoch={epoch} best_official_primary={best_auc:.6f}", flush=True)
                break
    (run_dir / "completed.json").write_text(
        json.dumps({"best_official_primary": best_auc}), encoding="utf-8"
    )
