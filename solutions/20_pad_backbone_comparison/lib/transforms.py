from PIL import Image
import numpy as np
import torch
from torchvision import transforms
from torchvision.transforms import functional as TF


class RandomGamma:
    """Conservative intensity augmentation; black padding remains black."""

    def __init__(self, probability: float, gamma_range: tuple[float, float] = (0.9, 1.1)):
        if not 0 <= probability <= 1:
            raise ValueError("gamma probability must be in [0, 1]")
        self.probability = probability
        self.gamma_range = gamma_range

    def __call__(self, image: Image.Image) -> Image.Image:
        if self.probability == 0 or torch.rand(()).item() >= self.probability:
            return image
        gamma = torch.empty(()).uniform_(*self.gamma_range).item()
        return TF.adjust_gamma(image, gamma)


class RandomGaussianNoise:
    def __init__(self, probability: float, std: float):
        if not 0 <= probability <= 1 or std < 0:
            raise ValueError("noise probability must be in [0, 1] and std non-negative")
        self.probability = probability
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.probability == 0 or self.std == 0 or torch.rand(()).item() >= self.probability:
            return tensor
        return (tensor + torch.randn_like(tensor) * self.std).clamp_(0, 1)


class PadToSquare:
    def __call__(self, image: Image.Image) -> Image.Image:
        width, height = image.size
        side = max(width, height)
        canvas = Image.new(image.mode, (side, side), color=0)
        canvas.paste(image, ((side - width) // 2, (side - height) // 2))
        return canvas


class CropBlackBorder:
    """Remove only conservative near-black outer margins before square padding."""

    def __init__(self, threshold: int = 8, min_content_fraction: float = 0.005,
                 margin_ratio: float = 0.05, min_retained_ratio: float = 0.5):
        self.threshold = threshold
        self.min_content_fraction = min_content_fraction
        self.margin_ratio = margin_ratio
        self.min_retained_ratio = min_retained_ratio

    def __call__(self, image: Image.Image) -> Image.Image:
        gray = np.asarray(image.convert("L"))
        foreground = gray > self.threshold
        rows = np.flatnonzero(foreground.mean(axis=1) >= self.min_content_fraction)
        columns = np.flatnonzero(foreground.mean(axis=0) >= self.min_content_fraction)
        if not len(rows) or not len(columns):
            return image
        left, right = int(columns[0]), int(columns[-1]) + 1
        top, bottom = int(rows[0]), int(rows[-1]) + 1
        content_width, content_height = right - left, bottom - top
        width, height = image.size
        if (
            content_width < width * self.min_retained_ratio
            or content_height < height * self.min_retained_ratio
        ):
            return image
        margin_x = round(content_width * self.margin_ratio)
        margin_y = round(content_height * self.margin_ratio)
        bounds = (
            max(0, left - margin_x), max(0, top - margin_y),
            min(width, right + margin_x), min(height, bottom + margin_y),
        )
        return image.crop(bounds) if bounds != (0, 0, width, height) else image


def make_transforms(image_size: int, train: bool, normalization: str = "gray",
                    hflip_probability: float = 0.5, resize_mode: str = "pad",
                    gamma_probability: float = 0.0, geometry: str = "legacy",
                    brightness: float = 0.0, contrast: float = 0.0,
                    gamma_range: tuple[float, float] = (0.9, 1.1),
                    autocontrast_probability: float = 0.0,
                    blur_probability: float = 0.0,
                    noise_probability: float = 0.0,
                    noise_std: float = 0.0, erase_probability: float = 0.0):
    if not 0 <= gamma_probability <= 1:
        raise ValueError("gamma probability must be in [0, 1]")
    if not 0 <= autocontrast_probability <= 1 or not 0 <= blur_probability <= 1:
        raise ValueError("autocontrast and blur probabilities must be in [0, 1]")
    if geometry == "legacy":
        degrees, translate, scale = 5, (0.02, 0.02), (0.95, 1.05)
    elif geometry == "conservative":
        degrees, translate, scale = 3, (0.01, 0.01), (0.97, 1.00)
    elif geometry == "ap_multi":
        degrees, translate, scale = 2, (0.01, 0.01), (0.98, 1.02)
    elif geometry == "none":
        degrees, translate, scale = None, None, None
    else:
        raise ValueError(f"unknown geometry: {geometry}")
    if resize_mode in {"global-local", "clahe-pair"}:
        base = make_transforms(image_size, train, normalization, hflip_probability,
                               "pad-bicubic", geometry=geometry)
        return MultiRepresentation(base, resize_mode)
    if resize_mode == "pad-safe":
        # Same 20% safety canvas in train/validation; affine cannot clip original
        # content under the existing +/-5deg, 2% translation, 1.05 scale bounds.
        steps = [SafetyPad(), transforms.Resize((image_size, image_size),
                 interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)]
    elif resize_mode == "crop-pad-bicubic":
        steps = [CropBlackBorder(), PadToSquare(), transforms.Resize((image_size, image_size),
                 interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)]
    elif resize_mode in {"pad-bicubic", "pad-mild-rrc", "pad-random-clahe"}:
        steps = []
        if train and resize_mode == "pad-random-clahe":
            steps.append(transforms.RandomApply([LightCLAHE()], p=0.3))
        steps.extend([PadToSquare(), transforms.Resize((image_size, image_size),
                      interpolation=transforms.InterpolationMode.BICUBIC, antialias=True)])
        if train and resize_mode == "pad-mild-rrc":
            steps.append(transforms.RandomApply([
                transforms.RandomResizedCrop(
                    image_size, scale=(0.90, 1.0), ratio=(1.0, 1.0),
                    interpolation=transforms.InterpolationMode.BICUBIC, antialias=True,
                )
            ], p=0.5))
    elif resize_mode == "pad":
        steps = [PadToSquare(), transforms.Resize((image_size, image_size))]
    elif resize_mode == "crop-pad":
        steps = [
            CropBlackBorder(),
            PadToSquare(),
            transforms.Resize((image_size, image_size)),
        ]
    elif resize_mode == "stretch":
        steps = [
            transforms.Resize(
                (image_size, image_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
                antialias=True,
            )
        ]
    elif resize_mode == "rrc":
        if train:
            steps = [
                transforms.RandomResizedCrop(
                    (image_size, image_size),
                    scale=(0.9, 1.0),
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                )
            ]
        else:
            # Deterministic counterpart of the train crop.  The modest 0.933
            # crop fraction keeps validation close to the 0.9-1.0 train range.
            resize_side = round(image_size / 0.933)
            steps = [
                transforms.Resize(
                    resize_side,
                    interpolation=transforms.InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.CenterCrop(image_size),
            ]
    else:
        raise ValueError(f"unknown resize mode: {resize_mode}")
    if normalization == "imagenet":
        steps.append(transforms.Grayscale(num_output_channels=3))
        mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    elif normalization == "clip":
        steps.append(transforms.Grayscale(num_output_channels=3))
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
    elif normalization == "tf":
        steps.append(transforms.Grayscale(num_output_channels=3))
        mean, std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
    elif normalization == "gray":
        mean, std = (0.5,), (0.5,)
    else:
        raise ValueError(f"unknown normalization: {normalization}")
    if train:
        if resize_mode == "stretch" and geometry != "none":
            padding = max(16, round(image_size * 0.08))
            steps.append(transforms.Pad(padding, padding_mode="reflect"))
        steps.append(transforms.RandomHorizontalFlip(p=hflip_probability))
        if geometry != "none":
            steps.append(
                transforms.RandomAffine(
                    degrees=degrees,
                    translate=translate,
                    scale=scale,
                    interpolation=transforms.InterpolationMode.BILINEAR,
                )
            )
            if resize_mode == "stretch":
                steps.append(transforms.CenterCrop(image_size))
        if gamma_probability > 0:
            steps.append(RandomGamma(gamma_probability, gamma_range))
        if brightness > 0 or contrast > 0:
            steps.append(transforms.ColorJitter(brightness=brightness, contrast=contrast))
        if autocontrast_probability > 0:
            steps.append(transforms.RandomAutocontrast(p=autocontrast_probability))
        if blur_probability > 0:
            steps.append(transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))],
                p=blur_probability,
            ))
    steps.append(transforms.ToTensor())
    if train and noise_probability > 0:
        steps.append(RandomGaussianNoise(noise_probability, noise_std))
    if train and erase_probability > 0:
        steps.append(transforms.RandomErasing(p=erase_probability, scale=(0.01, 0.05), ratio=(0.5, 2.0), value=0))
    steps.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(steps)


class SafetyPad:
    def __call__(self, image):
        image = PadToSquare()(image)
        side = image.width
        return TF.pad(image, round(side * 0.1), fill=0)


class LightCLAHE:
    """Blend a mild local-contrast adjustment into the original grayscale image."""
    def __call__(self, image):
        import cv2

        gray = image.convert("L")
        enhanced = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(np.asarray(gray))
        return Image.blend(gray, Image.fromarray(enhanced), 0.35)


class MultiRepresentation:
    """Shared-backbone branches, aggregated with study attention; no patch labels."""
    def __init__(self, transform, mode):
        self.transform, self.mode = transform, mode

    def representations(self, image):
        if self.mode == "clahe-pair":
            import cv2
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(
                np.asarray(image.convert("L")))
            return [image, Image.fromarray(enhanced)]
        w,h = image.size
        # Four overlapping 65%-width/height tiles cover the entire native image.
        cw,ch = max(1,round(w*0.65)),max(1,round(h*0.65))
        return [image] + [image.crop((x,y,x+cw,y+ch))
                         for y in (0,h-ch) for x in (0,w-cw)]

    def __call__(self, image):
        return [self.transform(part) for part in self.representations(image)]
