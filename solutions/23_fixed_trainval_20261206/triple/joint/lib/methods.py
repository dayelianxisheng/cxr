"""Train-only, independently switchable ConvNeXt interventions."""
from collections import Counter, defaultdict
import numpy as np
import torch
from torch import nn
from torch.utils.data import WeightedRandomSampler


def metadata_sampler(dataset, mode, max_weight=3.0):
    keys = []
    field = {"patient": "Subject_id", "source": "source"}[mode]
    for sid in dataset.study_ids:
        values = {r.get(field, "") for r in dataset.rows[sid]}
        if len(values) != 1 or "" in values:
            raise ValueError(f"{sid}: missing or inconsistent {field}")
        keys.append(next(iter(values)))
    counts = Counter(keys)
    # Patient-uniform draw; source weighting is capped relative to the
    # majority source so a small source cannot dominate arbitrarily.
    weights = [1.0 / counts[k] for k in keys]
    if mode == "source":
        weights = [min(max(counts.values()) * w, max_weight) for w in weights]
    return WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), len(keys), replacement=True)


def study_mixup(images, targets, view_ids, view_mask, alpha):
    """Mix only studies with identical ordered view IDs and valid-view masks.

    Image/mask padding and AP/PA/lateral slots are never mixed across layouts.
    One coefficient per study applies to every image and its study labels.
    """
    if alpha <= 0:
        return images, targets, 0
    layouts = defaultdict(list)
    for i, (ids, mask) in enumerate(zip(view_ids.detach().cpu().tolist(), view_mask.cpu().tolist())):
        layouts[tuple(v if keep else -1 for v, keep in zip(ids, mask))].append(i)
    partner = torch.arange(len(images), device=images.device)
    active = torch.zeros(len(images), dtype=torch.bool, device=images.device)
    for indices in layouts.values():
        if len(indices) < 2:
            continue
        ix = torch.tensor(indices, device=images.device)
        order = ix[torch.randperm(len(ix), device=images.device)]
        partner[order] = order.roll(1)
        active[ix] = True
    lam = torch.tensor(np.random.beta(alpha, alpha, len(images)), device=images.device, dtype=torch.float32)
    lam = torch.where(active, torch.maximum(lam, 1-lam), torch.ones_like(lam))
    pixel_lam = lam.view(-1, 1, 1, 1, 1).to(images.dtype)
    mixed = images * pixel_lam + images[partner] * (1-pixel_lam)
    labels = targets * lam[:, None] + targets[partner] * (1-lam[:, None])
    return mixed, labels, int(active.sum())


class LabelQueryDecoder(nn.Module):
    """ML-Decoder-inspired spatial label queries, not an exact paper reproduction.

    One query per class cross-attends all valid spatial tokens in a study.
    There is no query self-attention; the shared projection/FFN learns common
    representations and a separate readout is used for each label.
    """
    def __init__(self, feature_dim, num_classes, dropout, dim=256):
        super().__init__()
        self.project = nn.Linear(feature_dim, dim)
        self.queries = nn.Parameter(torch.empty(num_classes, dim))
        nn.init.trunc_normal_(self.queries, std=0.02)
        self.attend = nn.MultiheadAttention(dim, 4, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim*4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim*4, dim))
        self.drop = nn.Dropout(dropout)
        self.weight = nn.Parameter(torch.empty(num_classes, dim))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.trunc_normal_(self.weight, std=0.02)

    def forward(self, features, view_mask):
        batch, views, tokens, channels = features.shape
        memory = torch.relu(self.project(features.reshape(batch, views*tokens, channels)))
        mask = view_mask[:, :, None].expand(-1, -1, tokens).reshape(batch, -1)
        queries = self.queries[None].expand(batch, -1, -1)
        attended, _ = self.attend(queries, memory, memory, key_padding_mask=~mask, need_weights=False)
        hidden = self.norm1(queries + self.drop(attended))
        hidden = self.norm2(hidden + self.drop(self.ffn(hidden)))
        return torch.einsum('bcd,cd->bc', hidden, self.weight) + self.bias
