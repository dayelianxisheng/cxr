from collections.abc import Iterable

import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F


TTA_VARIANTS = (
    "identity",
    "horizontal_flip",
    "rotate_plus_5",
    "rotate_minus_5",
    "center_zoom_1.05",
)

TTA_LEVELS = {
    1: (0,),
    2: (0, 1),
    3: (0, 2, 3),
    4: (0, 1, 2, 3),
    5: (0, 1, 2, 3, 4),
    # Profile ID 6 uses four views; existing profile IDs keep their meaning.
    6: (0, 2, 3, 4),
}


def validate_tta_levels(levels: Iterable[int]) -> tuple[int, ...]:
    normalized = tuple(dict.fromkeys(levels))
    if not normalized:
        raise ValueError("at least one TTA level is required")
    invalid = [level for level in normalized if level not in TTA_LEVELS]
    if invalid:
        raise ValueError(f"TTA profiles must be one of {tuple(TTA_LEVELS)}; got {invalid}")
    return normalized


def tta_description(level: int) -> str:
    return "+".join(TTA_VARIANTS[index] for index in TTA_LEVELS[level])


def apply_tta(images: torch.Tensor, variant: int, normalization: str = "gray") -> torch.Tensor:
    """Apply one deterministic, medically plausible transform to [B, V, C, H, W]."""
    if variant == 0:
        return images
    original_shape = images.shape
    flat_images = images.reshape(-1, *original_shape[-3:])
    fill = ([-0.485 / 0.229, -0.456 / 0.224, -0.406 / 0.225]
            if normalization in {"imagenet", "clip", "tf"} else -1.0)
    if variant == 1:
        transformed = F.hflip(flat_images)
    elif variant == 2:
        transformed = F.rotate(
            flat_images,
            angle=5.0,
            interpolation=InterpolationMode.BILINEAR,
            fill=fill,
        )
    elif variant == 3:
        transformed = F.rotate(
            flat_images,
            angle=-5.0,
            interpolation=InterpolationMode.BILINEAR,
            fill=fill,
        )
    elif variant == 4:
        transformed = F.affine(
            flat_images,
            angle=0.0,
            translate=[0, 0],
            scale=1.05,
            shear=[0.0, 0.0],
            interpolation=InterpolationMode.BILINEAR,
            fill=fill,
        )
    else:
        raise ValueError(f"unknown TTA variant: {variant}")
    return transformed.reshape(original_shape)


@torch.inference_mode()
def predict_tta_levels(
    model,
    images: torch.Tensor,
    view_ids: torch.Tensor,
    view_mask: torch.Tensor,
    levels: Iterable[int],
) -> dict[int, torch.Tensor]:
    """Return probability averages for each requested TTA level."""
    levels = validate_tta_levels(levels)
    needed_variants = sorted({index for level in levels for index in TTA_LEVELS[level]})
    variant_probabilities = {}
    normalization = getattr(getattr(model, "config", None), "normalization", "gray")
    for variant in needed_variants:
        with torch.autocast(
            device_type=images.device.type,
            dtype=torch.float16,
            enabled=images.device.type == "cuda",
        ):
            logits = model(apply_tta(images, variant, normalization), view_ids, view_mask)
        variant_probabilities[variant] = torch.sigmoid(logits.float())

    return {
        level: torch.stack(
            [variant_probabilities[index] for index in TTA_LEVELS[level]], dim=0
        ).mean(dim=0)
        for level in levels
    }
