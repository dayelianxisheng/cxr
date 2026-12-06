import torch
from torch import nn

from lib.config import ModelConfig
from lib.methods import LabelQueryDecoder
from lib.pooling import (
    AdnetDecoder,
    AttentionPool,
    ChexFusionLite,
    ClasswiseMeanLSEPool,
    ClassViewAttention,
    EcaHead,
    ResidualMlpHead,
    SqueezeExcitationHead,
    SpatialCsra,
    StudyLayoutResidual,
    masked_max,
    masked_mean,
)


class _ReverseGradient(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs: torch.Tensor) -> torch.Tensor:
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, gradients: torch.Tensor) -> tuple[torch.Tensor]:
        return (-gradients,)


class StudyClassifier(nn.Module):
    def __init__(self, config: ModelConfig, pretrained: bool | None = None) -> None:
        super().__init__()
        try:
            import timm
        except ImportError as error:
            raise ImportError("install project requirements to use model backbones") from error

        self.config = config
        use_pretrained = config.pretrained if pretrained is None else pretrained
        kwargs = {}
        if use_pretrained and config.pretrained_file:
            kwargs["pretrained_cfg_overlay"] = {"file": config.pretrained_file}
            if str(config.pretrained_file).lower().endswith(".safetensors"):
                kwargs["pretrained_cfg_overlay"]["custom_load"] = False
        if config.timm_name.startswith(("maxvit", "swin", "vit")):
            kwargs["img_size"] = config.image_size
        if config.timm_name.startswith("swin"):
            kwargs["strict_img_size"] = False
        pooled_heads = (
            "linear", "se", "eca", "residual_mlp", "cross_view",
            "classwise_mil", "chexfusion_lite", "adnet",
        )
        if config.head_type not in (*pooled_heads, "adnet", "class_view_attention", "spatial_csra", "label_query"):
            raise ValueError(f"unsupported head: {config.head_type}")
        self.backbone = timm.create_model(
            config.timm_name,
            pretrained=use_pretrained,
            in_chans=config.in_chans,
            **kwargs,
        )
        classifier = (
            self.backbone.get_classifier()
            if hasattr(self.backbone, "get_classifier") else None
        )
        pooled_feature_dim = getattr(classifier, "in_features", self.backbone.num_features)
        self.backbone.reset_classifier(
            0,
            global_pool="" if config.head_type in {"spatial_csra", "label_query"} else config.global_pool,
        )
        feature_dim = (
            self.backbone.num_features
            if config.head_type in {"spatial_csra", "label_query"} else pooled_feature_dim
        )
        self.adnet_decoder = None
        self.adnet_scale = None
        if config.head_type == "adnet":
            if not config.timm_name.startswith("convnext") or not hasattr(self.backbone, "stages"):
                raise ValueError("ADNet head requires a timm ConvNeXt backbone")
            feature_info = self.backbone.feature_info
            stage_channels = (
                feature_info.channels()
                if hasattr(feature_info, "channels")
                else [entry["num_chs"] for entry in feature_info]
            )
            stage_dims = tuple(stage_channels[-3:])
            if len(stage_dims) != 3 or stage_dims[-1] != feature_dim:
                raise ValueError(f"unsupported ConvNeXt stage dimensions: {stage_dims}")
            self.adnet_decoder = AdnetDecoder(stage_dims, feature_dim)
            # Begin close to the known-good global-average representation while
            # allowing the decoder to acquire gradient on the first update.
            self.adnet_scale = nn.Parameter(torch.tensor(-2.2))
        self.view_embedding = nn.Embedding(5, feature_dim, padding_idx=0)
        if config.timm_name.startswith("focalnet"):
            nn.init.zeros_(self.view_embedding.weight)
        self.view_mixer = (
            nn.TransformerEncoderLayer(
                feature_dim, nhead=4, dim_feedforward=2 * feature_dim,
                dropout=config.dropout, batch_first=True, norm_first=True,
            )
            if config.head_type == "cross_view" else None
        )
        self.view_mixer_scale = nn.Parameter(torch.zeros(())) if self.view_mixer else None
        study_pool_heads = (
            "linear", "se", "eca", "residual_mlp", "cross_view", "adnet",
        )
        self.pool = (
            AttentionPool(feature_dim)
            if config.head_type in study_pool_heads and config.pooling == "attention"
            else None
        )
        self.classwise_pool = None
        if config.head_type == "class_view_attention":
            self.head = ClassViewAttention(feature_dim, config.num_classes, config.dropout)
        elif config.head_type == "chexfusion_lite":
            self.head = ChexFusionLite(feature_dim, config.num_classes, config.dropout)
        elif config.head_type == "classwise_mil":
            self.head = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Dropout(config.dropout),
                nn.Linear(feature_dim, config.num_classes),
            )
            self.classwise_pool = ClasswiseMeanLSEPool(
                config.num_classes, config.mil_temperature,
            )
        elif config.head_type in {"spatial_csra", "label_query"}:
            self.head = (LabelQueryDecoder if config.head_type == "label_query" else SpatialCsra)(feature_dim, config.num_classes, config.dropout)
        elif config.head_type == "se":
            self.head = SqueezeExcitationHead(feature_dim, config.num_classes, config.dropout)
        elif config.head_type == "eca":
            self.head = EcaHead(feature_dim, config.num_classes, config.dropout)
        elif config.head_type == "residual_mlp":
            self.head = ResidualMlpHead(feature_dim, config.num_classes, config.dropout)
        else:
            self.head = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Dropout(config.dropout),
                nn.Linear(feature_dim, config.num_classes),
            )
        self.ap_single_head = None
        if config.ap_single_residual:
            self.ap_single_head = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Dropout(config.dropout),
                nn.Linear(feature_dim, config.num_classes),
            )
            nn.init.zeros_(self.ap_single_head[-1].weight)
            nn.init.zeros_(self.ap_single_head[-1].bias)
        self.view_adversary = None
        if config.view_adversarial:
            self.view_adversary = nn.Sequential(
                nn.LayerNorm(feature_dim),
                nn.Linear(feature_dim, 4),
            )
        self.layout_residual = (
            StudyLayoutResidual(feature_dim, config.num_classes, config.dropout)
            if config.layout_residual else None
        )
        self.quality_residual_scale = (
            nn.Parameter(torch.zeros(config.num_classes))
            if config.view_quality_gate else None
        )

    def _add_quality_residual(
        self,
        logits: torch.Tensor,
        image_logits: torch.Tensor,
        view_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Downweight per-class view outliers without using cross-study statistics."""
        if self.quality_residual_scale is None:
            return logits
        mask = view_mask.unsqueeze(-1)
        probabilities = image_logits.float().sigmoid()
        count = mask.sum(dim=1).clamp_min(1)
        ordered = probabilities.masked_fill(~mask, float("inf")).sort(dim=1).values
        lower_index = ((count - 1) // 2).long().unsqueeze(1).expand(
            -1, 1, probabilities.shape[-1],
        )
        upper_index = (count // 2).long().unsqueeze(1).expand(
            -1, 1, probabilities.shape[-1],
        )
        center = (
            ordered.gather(1, lower_index) + ordered.gather(1, upper_index)
        ).squeeze(1) * 0.5
        quality = torch.exp(-torch.abs(probabilities - center[:, None]) / 0.15) * mask
        robust = (image_logits.float() * quality).sum(dim=1) / quality.sum(dim=1).clamp_min(1e-6)
        mean = (image_logits.float() * mask).sum(dim=1) / count
        residual = (robust - mean).to(logits.dtype)
        return logits + torch.tanh(self.quality_residual_scale).to(logits.dtype) * residual

    @staticmethod
    def _layout_ids(view_ids: torch.Tensor, view_mask: torch.Tensor) -> torch.Tensor:
        """Match the five exclusive audit groups without reading test-set statistics."""
        valid = view_ids.masked_fill(~view_mask, -1)
        count = view_mask.sum(dim=1)
        has_ap = (valid == 2).any(dim=1)
        has_frontal = ((valid == 1) | (valid == 2)).any(dim=1)
        has_lateral = (valid == 3).any(dim=1)
        has_unknown = ((valid == 0) | (valid == 4)).any(dim=1)
        all_ap = ((valid == 2) | ~view_mask).all(dim=1)
        layout = torch.full_like(count, 4)
        standard = has_frontal & has_lateral & ~has_unknown
        layout[standard] = 2
        layout[has_unknown] = 3
        layout[(count > 1) & all_ap] = 1
        layout[(count == 1) & has_ap] = 0
        return layout.long()

    def _add_layout_residual(
        self,
        logits: torch.Tensor,
        study_features: torch.Tensor,
        view_ids: torch.Tensor,
        view_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.layout_residual is None:
            return logits
        return logits + self.layout_residual(
            study_features, self._layout_ids(view_ids, view_mask),
        )

    def _spatial_tokens(self, images: torch.Tensor) -> torch.Tensor:
        features = self.backbone.forward_features(images)
        feature_dim = self.backbone.num_features
        if features.ndim == 3 and features.shape[-1] == feature_dim:
            return features
        if features.ndim == 4 and features.shape[-1] == feature_dim:
            return features.flatten(1, 2)
        if features.ndim == 4 and features.shape[1] == feature_dim:
            return features.flatten(2).transpose(1, 2)
        raise ValueError(f"unsupported backbone feature shape: {tuple(features.shape)}")

    def _adnet_features(self, images: torch.Tensor) -> torch.Tensor:
        feature_map = self.backbone.stem(images)
        stage_maps = []
        for stage in self.backbone.stages:
            feature_map = stage(feature_map)
            stage_maps.append(feature_map)
        baseline = self.backbone.forward_head(stage_maps[-1], pre_logits=True)
        decoded = self.adnet_decoder(tuple(stage_maps[-3:]))
        return baseline + torch.sigmoid(self.adnet_scale).to(decoded.dtype) * decoded

    def forward(
        self,
        images: torch.Tensor,
        view_ids: torch.Tensor,
        view_mask: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        batch_size, views, channels, height, width = images.shape
        flat_images = images.reshape(-1, channels, height, width)
        flat_mask = view_mask.reshape(-1)
        valid_indices = flat_mask.nonzero(as_tuple=False).squeeze(1)
        valid_images = flat_images.index_select(0, valid_indices)
        if self.config.head_type in {"spatial_csra", "label_query"}:
            valid_features = self._spatial_tokens(valid_images)
            tokens, feature_dim = valid_features.shape[1:]
            features = valid_features.new_zeros(batch_size * views, tokens, feature_dim)
            features = features.index_copy(0, valid_indices, valid_features)
            features = features.reshape(batch_size, views, tokens, feature_dim)
            features = features + self.view_embedding(view_ids).unsqueeze(2)
            logits = self.head(features, view_mask)
            study_features = masked_mean(features.mean(dim=2), view_mask)
            return self._add_layout_residual(
                logits, study_features, view_ids, view_mask,
            )
        valid_features = (
            self._adnet_features(valid_images)
            if self.config.head_type == "adnet" else self.backbone(valid_images)
        )
        features = valid_features.new_zeros(batch_size * views, valid_features.shape[-1])
        features = features.index_copy(0, valid_indices, valid_features)
        features = features.reshape(batch_size, views, -1)
        raw_features = features
        features = features + self.view_embedding(view_ids)
        if self.config.head_type == "class_view_attention":
            if return_details:
                raise ValueError("image auxiliary outputs require a pooled classification head")
            logits = self.head(features, view_mask)
            study_features = masked_mean(features, view_mask)
            return self._add_layout_residual(
                logits, study_features, view_ids, view_mask,
            )
        if self.config.head_type == "chexfusion_lite":
            if return_details:
                raise ValueError("image auxiliary outputs do not support ChexFusion-Lite")
            logits = self.head(features, view_mask)
            study_features = masked_mean(features, view_mask)
            return self._add_layout_residual(
                logits, study_features, view_ids, view_mask,
            )
        if self.view_mixer is not None:
            mixed = self.view_mixer(features, src_key_padding_mask=~view_mask)
            features = features + torch.tanh(self.view_mixer_scale) * (mixed - features)
        if self.config.head_type == "classwise_mil":
            study_features = masked_mean(features, view_mask)
            image_logits = self.head(features)
            logits = self.classwise_pool(image_logits, view_mask)
            if self.ap_single_head is not None:
                ap_single = (view_mask.sum(dim=1) == 1) & (view_ids[:, 0] == 2)
                logits = logits + self.ap_single_head(study_features) * ap_single[:, None]
            logits = self._add_layout_residual(
                logits, study_features, view_ids, view_mask,
            )
            if return_details:
                result = {
                    "logits": logits,
                    "image_logits": image_logits,
                    "study_features": study_features,
                }
                if self.view_adversary is not None:
                    result["view_logits"] = self.view_adversary(
                        _ReverseGradient.apply(raw_features)
                    )
                return result
            return logits
        if self.config.pooling == "mean":
            study_features = masked_mean(features, view_mask)
        elif self.config.pooling == "max":
            study_features = masked_max(features, view_mask)
        elif self.config.pooling == "attention":
            study_features = self.pool(features, view_mask)
        else:
            raise ValueError(f"unsupported pooling: {self.config.pooling}")
        logits = self.head(study_features)
        image_logits = self.head(features) if (return_details or self.quality_residual_scale is not None) else None
        if image_logits is not None:
            logits = self._add_quality_residual(logits, image_logits, view_mask)
        if self.ap_single_head is not None:
            ap_single = (view_mask.sum(dim=1) == 1) & (view_ids[:, 0] == 2)
            logits = logits + self.ap_single_head(study_features) * ap_single[:, None]
        logits = self._add_layout_residual(logits, study_features, view_ids, view_mask)
        if not return_details:
            return logits
        result = {
            "logits": logits,
            "image_logits": image_logits,
            "study_features": study_features,
        }
        if self.view_adversary is not None:
            result["view_logits"] = self.view_adversary(_ReverseGradient.apply(raw_features))
        return result
