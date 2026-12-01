import torch
from torch import nn
from torch.nn import functional as F
import math


def _adnet_norm(channels: int) -> nn.GroupNorm:
    """Batch-size-independent normalization for variable-view study batches."""
    groups = min(32, channels)
    while channels % groups:
        groups -= 1
    return nn.GroupNorm(groups, channels)


def masked_mean(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(features.dtype)
    return (features * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


def masked_max(features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lowest = torch.finfo(features.dtype).min
    return features.masked_fill(~mask.unsqueeze(-1), lowest).max(dim=1).values


class AttentionPool(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        hidden_dim = max(64, feature_dim // 4)
        self.score = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(features).squeeze(-1)
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (features * weights).sum(dim=1)


class _AdnetConvMlp(nn.Module):
    """Convolutional MLP used after one ADNet cross-attention step."""

    def __init__(self, dim: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = dim * expansion
        self.layers = nn.Sequential(
            nn.Conv2d(dim, hidden, 1, bias=False),
            _adnet_norm(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False),
            _adnet_norm(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1, bias=False),
            _adnet_norm(dim),
        )

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        batch, _, channels = tokens.shape
        feature_map = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        return self.layers(feature_map).flatten(2).transpose(1, 2)


class _AdnetCrossAttention(nn.Module):
    """Upsample deep tokens by attending from the next shallower feature map."""

    def __init__(self, query_dim: int, key_value_dim: int, heads: int) -> None:
        super().__init__()
        if query_dim % heads:
            raise ValueError("ADNet query dimension must be divisible by its head count")
        self.heads = heads
        self.head_dim = query_dim // heads
        self.query_norm = nn.LayerNorm(query_dim, eps=1e-6)
        self.key_value_norm = nn.LayerNorm(key_value_dim, eps=1e-6)
        self.query = nn.Linear(query_dim, query_dim, bias=False)
        self.key_value = nn.Linear(key_value_dim, 2 * query_dim, bias=False)
        self.output = nn.Linear(query_dim, query_dim)
        self.mlp_norm = nn.LayerNorm(query_dim, eps=1e-6)
        self.mlp = _AdnetConvMlp(query_dim)

    def forward(self, query_map: torch.Tensor, key_value_tokens: torch.Tensor) -> torch.Tensor:
        batch, channels, height, width = query_map.shape
        query_tokens = query_map.flatten(2).transpose(1, 2)
        query = self.query(self.query_norm(query_tokens))
        key, value = self.key_value(self.key_value_norm(key_value_tokens)).chunk(2, dim=-1)

        def split_heads(value_: torch.Tensor) -> torch.Tensor:
            return value_.reshape(batch, -1, self.heads, self.head_dim).transpose(1, 2)

        attended = F.scaled_dot_product_attention(
            split_heads(query), split_heads(key), split_heads(value),
        )
        attended = attended.transpose(1, 2).reshape(batch, height * width, channels)
        tokens = query_tokens + self.output(attended)
        return tokens + self.mlp(self.mlp_norm(tokens), height, width)


class _HarmonicMagnitudePool(nn.Module):
    """ADNet harmonic-magnitude pooling over the decoded high-resolution map."""

    def __init__(self, channels: int, crop_size: int = 15) -> None:
        super().__init__()
        self.crop_size = crop_size
        self.spatial = nn.Sequential(
            nn.Conv2d(
                channels, channels, crop_size, groups=channels, bias=False,
            ),
            _adnet_norm(channels),
        )
        self.channel = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            _adnet_norm(channels),
        )

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        # FFT does not support bfloat16; retaining float32 here also stabilizes
        # low-magnitude frequency coefficients under mixed precision.
        magnitude = torch.fft.rfft2(feature_map.float(), norm="forward").abs()
        crop = magnitude[..., : self.crop_size, : self.crop_size]
        if crop.shape[-2:] != (self.crop_size, self.crop_size):
            raise ValueError(
                f"ADNet frequency crop {self.crop_size} exceeds {tuple(magnitude.shape[-2:])}"
            )
        spatial = self.spatial(crop)
        return (spatial + self.channel(spatial)).flatten(1)


class AdnetDecoder(nn.Module):
    """Two-level attentional decoder and harmonic pooling from ADNet.

    The implementation follows the released ConvNeXt-T ADNet topology while
    using PyTorch scaled-dot-product attention to avoid materializing the full
    attention matrix. It accepts the last three ConvNeXt stage maps.
    """

    def __init__(self, stage_dims: tuple[int, int, int], output_dim: int) -> None:
        super().__init__()
        shallow_dim, middle_dim, deep_dim = stage_dims
        self.decode_middle = _AdnetCrossAttention(
            middle_dim, deep_dim, max(1, middle_dim // 32),
        )
        self.decode_shallow = _AdnetCrossAttention(
            shallow_dim, middle_dim, max(1, shallow_dim // 32),
        )
        self.project = nn.Sequential(
            nn.Conv2d(shallow_dim, output_dim, 1, bias=False),
            _adnet_norm(output_dim),
        )
        self.pool = _HarmonicMagnitudePool(output_dim, crop_size=15)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, stage_maps: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        shallow, middle, deep = stage_maps
        deep_tokens = deep.flatten(2).transpose(1, 2)
        middle_tokens = self.decode_middle(middle, deep_tokens)
        shallow_tokens = self.decode_shallow(shallow, middle_tokens)
        batch, _, height, width = shallow.shape
        decoded = shallow_tokens.transpose(1, 2).reshape(batch, -1, height, width)
        return self.norm(self.pool(self.project(decoded)))


class ClassViewAttention(nn.Module):
    """Use one learned view query and classifier vector per disease class."""

    def __init__(self, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.queries = nn.Parameter(torch.empty(num_classes, feature_dim))
        self.classifier = nn.Linear(feature_dim, num_classes)
        nn.init.trunc_normal_(self.queries, std=0.02)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        features = self.dropout(self.norm(features))
        scores = torch.einsum("bvd,cd->bvc", features, self.queries) / math.sqrt(features.shape[-1])
        scores = scores.masked_fill(~mask.unsqueeze(-1), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=1)
        attended = torch.einsum("bvc,bvd->bcd", weights, features)
        residual = masked_mean(features, mask).unsqueeze(1)
        class_features = (attended + residual) * 0.5
        return torch.einsum("bcd,cd->bc", class_features, self.classifier.weight) + self.classifier.bias


class SpatialCsra(nn.Module):
    """Class-specific residual attention over all valid spatial tokens and views."""

    def __init__(self, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor, view_mask: torch.Tensor) -> torch.Tensor:
        batch, views, tokens, feature_dim = features.shape
        features = self.dropout(self.norm(features.reshape(batch, views * tokens, feature_dim)))
        mask = view_mask.unsqueeze(-1).expand(-1, -1, tokens).reshape(batch, views * tokens)
        activations = self.classifier(features)
        token_mask = mask.unsqueeze(-1)
        residual = (activations * token_mask).sum(dim=1) / token_mask.sum(dim=1).clamp_min(1)
        scores = activations.masked_fill(~token_mask, torch.finfo(activations.dtype).min)
        focused = (torch.softmax(scores, dim=1) * activations).sum(dim=1)
        return residual + 0.1 * focused


class SqueezeExcitationHead(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = max(32, feature_dim // 16)
        self.norm = nn.LayerNorm(feature_dim)
        self.excitation = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, feature_dim),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = self.norm(features)
        return self.classifier(self.dropout(features * (2 * self.excitation(features))))


class EcaHead(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(feature_dim)
        self.channel_attention = nn.Conv1d(1, 1, kernel_size=5, padding=2, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(feature_dim, num_classes)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = self.norm(features)
        gates = torch.sigmoid(self.channel_attention(features.unsqueeze(1))).squeeze(1)
        return self.classifier(self.dropout(features * (2 * gates)))


class ResidualMlpHead(nn.Module):
    def __init__(self, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = max(64, feature_dim // 4)
        self.norm = nn.LayerNorm(feature_dim)
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, feature_dim),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.output = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        features = self.norm(features)
        return self.output(features + self.mlp(features))


class ClasswiseMeanLSEPool(nn.Module):
    """Learn one Mean/LogMeanExp mixture per disease class."""

    def __init__(self, num_classes: int, temperature: float = 1.0) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("MIL temperature must be positive")
        self.temperature = float(temperature)
        self.mix_logits = nn.Parameter(torch.zeros(num_classes))

    def forward(self, image_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weights = mask.unsqueeze(-1).to(image_logits.dtype)
        count = weights.sum(dim=1).clamp_min(1)
        mean_logits = (image_logits * weights).sum(dim=1) / count
        scaled = image_logits / self.temperature
        lowest = torch.finfo(image_logits.dtype).min
        logsumexp = torch.logsumexp(
            scaled.masked_fill(~mask.unsqueeze(-1), lowest), dim=1,
        )
        logmeanexp = self.temperature * (logsumexp - count.log())
        mixture = torch.sigmoid(self.mix_logits).unsqueeze(0)
        return (1 - mixture) * mean_logits + mixture * logmeanexp


class ChexFusionLite(nn.Module):
    """Small two-stage view fusion head with class-specific queries."""

    def __init__(self, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        if feature_dim % 4:
            raise ValueError("ChexFusion-Lite requires feature_dim divisible by four")
        self.encoder = nn.TransformerEncoderLayer(
            feature_dim,
            nhead=4,
            dim_feedforward=2 * feature_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.queries = nn.Parameter(torch.empty(num_classes, feature_dim))
        self.cross_attention = nn.MultiheadAttention(
            feature_dim, num_heads=4, dropout=dropout, batch_first=True,
        )
        self.norm = nn.LayerNorm(feature_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier_weight = nn.Parameter(torch.empty(num_classes, feature_dim))
        self.classifier_bias = nn.Parameter(torch.zeros(num_classes))
        nn.init.trunc_normal_(self.queries, std=0.02)
        nn.init.trunc_normal_(self.classifier_weight, std=0.02)

    def forward(self, features: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        encoded = self.encoder(features, src_key_padding_mask=~mask)
        queries = self.queries.unsqueeze(0).expand(features.shape[0], -1, -1)
        attended, _ = self.cross_attention(
            queries, encoded, encoded, key_padding_mask=~mask, need_weights=False,
        )
        residual = masked_mean(encoded, mask).unsqueeze(1)
        class_features = self.dropout(self.norm(attended + residual))
        return (
            torch.einsum("bcd,cd->bc", class_features, self.classifier_weight)
            + self.classifier_bias
        )


class StudyLayoutResidual(nn.Module):
    """Zero-initialized residual expert for five mutually exclusive layouts."""

    def __init__(self, feature_dim: int, num_classes: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = max(64, feature_dim // 4)
        self.layout_embedding = nn.Embedding(5, feature_dim)
        self.expert = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        nn.init.zeros_(self.expert[-1].weight)
        nn.init.zeros_(self.expert[-1].bias)

    def forward(self, features: torch.Tensor, layout_ids: torch.Tensor) -> torch.Tensor:
        return self.expert(features + self.layout_embedding(layout_ids))
