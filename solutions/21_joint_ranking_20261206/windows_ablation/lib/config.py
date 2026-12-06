from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ModelConfig:
    model_name: str
    timm_name: str
    pretrained: bool = False
    pretrained_file: str | None = None
    image_size: int = 384
    num_classes: int = 10
    max_images: int = 3
    global_pool: str = "avg"
    pooling: str = "attention"
    dropout: float = 0.2
    batch_size: int = 8
    learning_rate: float = 3e-4
    weight_decay: float = 0.05
    epochs: int = 20
    in_chans: int = 1
    normalization: str = "gray"
    resize_mode: str = "pad"
    hflip_probability: float = 0.5
    head_type: str = "linear"
    view_adversarial: bool = False
    ap_single_residual: bool = False
    mil_temperature: float = 1.0
    layout_residual: bool = False
    view_quality_gate: bool = False

    def to_dict(self) -> dict:
        return asdict(self)
