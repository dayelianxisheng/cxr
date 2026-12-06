import torch

from lib.config import ModelConfig


def read_checkpoint(path, expected_config):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    if config.model_name != expected_config.model_name:
        raise ValueError("checkpoint model does not match selected model")
    return checkpoint, config
