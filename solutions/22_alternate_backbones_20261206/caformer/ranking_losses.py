import torch
from torch import nn
from torch.nn import functional as F


CONSOLIDATION_INDEX = 2
PNEUMONIA_INDEX = 3
LUNG_OPACITY_INDEX = 7


def per_study_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(
        logits.float(), targets.float(), pos_weight=pos_weight, reduction="none",
    ).mean(dim=1)


def image_auxiliary_bce(
    image_logits: torch.Tensor,
    targets: torch.Tensor,
    view_mask: torch.Tensor,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    expanded_targets = targets[:, None, :].expand_as(image_logits)
    losses = F.binary_cross_entropy_with_logits(
        image_logits.float(), expanded_targets.float(),
        pos_weight=pos_weight, reduction="none",
    ).mean(dim=2)
    weights = view_mask.to(losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1)


def cross_view_consistency_loss(
    image_logits: torch.Tensor,
    view_mask: torch.Tensor,
) -> torch.Tensor:
    """Mean probability variance for studies containing at least two real views."""
    probabilities = torch.sigmoid(image_logits.float())
    weights = view_mask.unsqueeze(-1).to(probabilities.dtype)
    counts = weights.sum(dim=1, keepdim=True)
    means = (probabilities * weights).sum(dim=1, keepdim=True) / counts.clamp_min(1)
    squared = ((probabilities - means) ** 2 * weights).sum(dim=(1, 2))
    denominators = (counts.squeeze(1) * probabilities.shape[-1]).squeeze(-1).clamp_min(1)
    per_study = squared / denominators
    multi = view_mask.sum(dim=1) > 1
    return per_study[multi].mean() if multi.any() else probabilities.sum() * 0


def same_view_consistency_loss(
    image_logits: torch.Tensor,
    view_ids: torch.Tensor,
    view_mask: torch.Tensor,
) -> torch.Tensor:
    """Consistency only among repeated, known views in the same Study.

    AP, PA and lateral are kept separate. Unknown and padded views are excluded,
    so this does not force complementary frontal/lateral evidence to agree.
    """
    probabilities = torch.sigmoid(image_logits.float())
    losses = []
    for study in range(len(probabilities)):
        for view_id in (1, 2, 3):
            mask = view_mask[study] & (view_ids[study] == view_id)
            if int(mask.sum()) >= 2:
                losses.append(probabilities[study, mask].var(dim=0, unbiased=False).mean())
    return torch.stack(losses).mean() if losses else probabilities.sum() * 0


class GroupDROLoss(nn.Module):
    """Exponentiated-gradient group DRO mixed with the ordinary ERM loss."""

    def __init__(self, groups: int, eta: float = 0.03) -> None:
        super().__init__()
        if groups < 2 or eta <= 0:
            raise ValueError("GroupDRO requires at least two groups and positive eta")
        self.eta = eta
        self.register_buffer("weights", torch.full((groups,), 1.0 / groups))

    def forward(self, sample_losses: torch.Tensor, group_ids: torch.Tensor) -> torch.Tensor:
        losses = sample_losses.new_zeros(len(self.weights))
        present = torch.zeros(len(self.weights), dtype=torch.bool, device=sample_losses.device)
        for group in range(len(self.weights)):
            mask = group_ids == group
            if mask.any():
                losses[group] = sample_losses[mask].mean()
                present[group] = True
        with torch.no_grad():
            self.weights[present] *= torch.exp(self.eta * losses[present].detach())
            self.weights /= self.weights.sum().clamp_min(1e-12)
        active = self.weights * present
        active = active / active.sum().clamp_min(1e-12)
        return (active * losses).sum()

def ap_pairwise_ranking_loss(logits, targets, ap_only):
    """Class-balanced softplus(negative - positive) over real AP-only studies.

    Pairs are within this microbatch; gradient accumulation does not add pairs.
    Returns the differentiable scalar and a detached per-class pair count.
    """
    logits = logits.float()
    positive = (targets > 0.5) & ap_only[:, None]
    negative = (targets <= 0.5) & ap_only[:, None]
    pairs = positive[:, None, :] & negative[None, :, :]
    counts = pairs.sum(dim=(0, 1))
    pair_losses = F.softplus(logits[None, :, :] - logits[:, None, :])
    class_losses = (pair_losses * pairs).sum(dim=(0, 1)) / counts.clamp_min(1)
    loss = class_losses.sum() / (counts > 0).sum().clamp_min(1)
    return loss, counts.detach()


class AsymmetricLoss(nn.Module):
    def __init__(
        self,
        gamma_negative: float = 4.0,
        gamma_positive: float = 1.0,
        clip: float = 0.05,
        class_prevalence: torch.Tensor | None = None,
    ):
        super().__init__()
        self.gamma_negative = gamma_negative
        self.gamma_positive = gamma_positive
        self.clip = clip
        # CheXFusion, equation 3: use separate positive and negative weights.
        self.register_buffer("prevalence", class_prevalence)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Keep tiny probabilities/logarithms representable under FP16 autocast.
        positive = torch.sigmoid(logits.float())
        targets = targets.float()
        negative = 1.0 - positive
        if self.clip:
            negative = (negative + self.clip).clamp(max=1.0)
        loss = targets * torch.log(positive.clamp_min(1e-8))
        loss += (1.0 - targets) * torch.log(negative.clamp_min(1e-8))
        focusing_base = (1.0 - positive) * targets + (1.0 - negative) * (1.0 - targets)
        weights = torch.pow(
            focusing_base,
            self.gamma_positive * targets + self.gamma_negative * (1.0 - targets),
        )
        if self.prevalence is not None:
            class_weight = targets * (1.0 - self.prevalence).exp()
            class_weight += (1.0 - targets) * self.prevalence.exp()
            weights = weights * class_weight
        return -(loss * weights).mean()


class RobustAsymmetricLoss(nn.Module):
    """Multi-label RAL with the authors' defaults and a per-label mean reduction."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # WongiPark0628/RAL, Ralloss. Match the existing trainer's loss scale.
        targets = targets.float()
        p = logits.float().sigmoid()
        p_negative = (1.05 - p).clamp(max=1.0)
        positive_error = 1.0 - p.clamp_min(1e-8)
        positive = p.clamp_min(1e-8).log() + positive_error - 1.25 * positive_error.square()
        hill = (1.5 - p) * p.square() * (1.5 - p_negative)
        negative = p_negative.clamp_min(1e-8).log() * hill * (1.0 - p_negative).pow(4)
        return -(targets * positive + (1.0 - targets) * negative).mean()


class DistributionBalancedLoss(nn.Module):
    """Rebalanced focal loss with negative-tolerant logit regularization.

    This is kept byte-for-byte equivalent in behaviour to the loss used by the
    validated DB ConvNeXt baseline.  Keeping it here lets distillation remain a
    single-variable comparison instead of silently replacing the hard-label
    objective with BCE.
    """

    def __init__(self, class_frequency: torch.Tensor, train_size: int):
        super().__init__()
        frequency = class_frequency.float()
        if train_size < 1 or frequency.ndim != 1:
            raise ValueError("invalid distribution-balanced loss statistics")
        if ((frequency <= 0) | (frequency >= train_size)).any():
            raise ValueError("each class needs positive and negative training samples")
        self.register_buffer("frequency_inverse", frequency.reciprocal())
        prior_odds = train_size / frequency - 1.0
        self.register_buffer("initial_bias", -torch.log(prior_odds) * 0.05 / 2.0)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits = logits.float()
        targets = targets.float()
        repeat_rate = (targets * self.frequency_inverse).sum(dim=1, keepdim=True)
        positive_weight = self.frequency_inverse.unsqueeze(0) / repeat_rate.clamp_min(1e-12)
        weights = torch.sigmoid(10.0 * (positive_weight - 0.9)) + 0.1
        weights = torch.where(repeat_rate > 0, weights, torch.ones_like(weights))

        adjusted = logits + self.initial_bias
        negative_scale = 2.0
        regularized = adjusted * (targets + (1.0 - targets) * negative_scale)
        weights = weights * (targets + (1.0 - targets) / negative_scale)
        base = F.binary_cross_entropy_with_logits(regularized, targets, reduction="none")
        focal = (1.0 - torch.exp(-base)).pow(2.0)
        return (2.0 * focal * base * weights).mean()


@torch.no_grad()
def _ap_swap_importance(scores, positive, negative_indices, valid):
    """Absolute AP change after swapping the positions of each selected pair."""
    order = scores.argsort(dim=0, descending=True, stable=True)
    ranks = order.argsort(dim=0)
    ranked_positive = positive.gather(0, order).to(scores.dtype)
    positions = torch.arange(1, len(scores) + 1, device=scores.device)[:, None]
    positive_prefix = ranked_positive.cumsum(dim=0)
    precision_prefix = (ranked_positive / positions).cumsum(dim=0)

    positive_rank = ranks[:, None, :]
    batch_size, _, classes = negative_indices.shape
    negative_rank = ranks.gather(0, negative_indices.reshape(-1, classes)).reshape_as(negative_indices)
    head = torch.minimum(positive_rank, negative_rank).reshape(-1, classes)
    tail = torch.maximum(positive_rank, negative_rank).reshape(-1, classes)
    better_head = positive_prefix.gather(0, head) + (negative_rank < positive_rank).reshape_as(head)
    worse_tail = positive_prefix.gather(0, tail)
    displaced_precision = precision_prefix.gather(0, (tail - 1).clamp_min(0)) - precision_prefix.gather(0, head)
    delta = better_head / (head + 1) - worse_tail / (tail + 1) + displaced_precision
    delta = delta.reshape(batch_size, -1, classes).clamp_min(0) * valid
    # AP's class-positive denominator cancels when the importance is normalized per class.
    mean_delta = delta.sum(dim=(0, 1)) / valid.sum(dim=(0, 1)).clamp_min(1)
    relative_delta = (delta / mean_delta.clamp_min(1e-8)).clamp(max=2.0)
    return (0.5 + 0.5 * relative_delta) * valid


def matched_view_ranking_loss(
    logits, targets, view_ids, view_mask, *, stratified=False, ap_weighted=False, colabel=False,
):
    """Select up to three hard negatives per positive within its view group."""
    scores = logits[:, :9].float()
    positive = targets[:, :9] > 0.5
    abnormal = positive.any(dim=1)
    ap_only = ((view_ids == 2) | ~view_mask).all(dim=1)
    frontal = (((view_ids == 1) | (view_ids == 2)) & view_mask).any(dim=1)
    lateral = ((view_ids == 3) & view_mask).any(dim=1)
    groups = torch.where(ap_only, 0, torch.where(frontal & lateral, 1, 2))
    same_group = groups[:, None] == groups[None, :]
    candidates = positive[:, None, :] & ~positive[None, :, :] & same_group[:, :, None]
    negative_scores = scores[None, :, :].expand_as(candidates)
    differences = negative_scores - scores[:, None, :]

    def select_top_k(mask, count):
        return negative_scores.detach().masked_fill(~mask, -torch.inf).topk(
            min(count, scores.shape[0]), dim=1
        ).indices

    def sum_pairs(indices, valid):
        losses = F.softplus(differences.gather(1, indices))
        weights = _ap_swap_importance(scores, positive, indices, valid) if ap_weighted else valid
        return (losses * weights).sum(dim=(0, 1)), weights.sum(dim=(0, 1)), valid.sum(dim=(0, 1))

    def top_k(mask, count):
        indices = select_top_k(mask, count)
        return sum_pairs(indices, mask.gather(1, indices))

    if colabel:
        opacity = positive[:, LUNG_OPACITY_INDEX]
        related = torch.zeros_like(positive)
        related[:, CONSOLIDATION_INDEX] = opacity | positive[:, PNEUMONIA_INDEX]
        related[:, PNEUMONIA_INDEX] = opacity | positive[:, CONSOLIDATION_INDEX]

        # Keep the first two negatives and prefer a related co-label in the last slot.
        first_two = select_top_k(candidates, 2)
        remaining = candidates.scatter(1, first_two, False)
        preferred = remaining & related[None, :, :]
        last_candidates = torch.where(preferred.any(dim=1, keepdim=True), preferred, remaining)
        last = select_top_k(last_candidates, 1)
        indices = torch.cat((first_two, last), dim=1)
        valid = torch.cat((candidates.gather(1, first_two), last_candidates.gather(1, last)), dim=1)
        sums, weights, counts = sum_pairs(indices, valid)
    elif stratified:
        hard_loss, hard_weight, hard_count = top_k(candidates & abnormal[None, :, None], 2)
        normal_loss, normal_weight, normal_count = top_k(candidates & ~abnormal[None, :, None], 1)
        sums, weights, counts = hard_loss + normal_loss, hard_weight + normal_weight, hard_count + normal_count
    else:
        sums, weights, counts = top_k(candidates, 3)
    loss = (sums / weights.clamp_min(1e-8)).sum() / (counts > 0).sum().clamp_min(1)
    return loss, F.pad(counts, (0, targets.shape[1] - counts.shape[0])).detach()
