import math

import torch


def build_optimizer(model, name, backbone_lr, head_lr, weight_decay, group_decay=False):
    groups = {}
    backbone_exclusions = (
        set(model.backbone.no_weight_decay())
        if hasattr(model.backbone, "no_weight_decay") else set()
    )
    for key, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        lr = backbone_lr if key.startswith("backbone.") else head_lr
        excluded = (
            parameter.ndim <= 1 or key.endswith(".bias")
            or "relative_position_bias_table" in key
            or key.removeprefix("backbone.") in backbone_exclusions
        )
        decay = 0.0 if group_decay and excluded else weight_decay
        group = groups.setdefault((lr, decay), {"params": [], "lr": lr, "weight_decay": decay})
        group["params"].append(parameter)
    parameters = list(groups.values())
    if name == "adamw":
        return torch.optim.AdamW(parameters, betas=(0.9, 0.999), eps=1e-8)
    if name == "radam":
        return torch.optim.RAdam(parameters, decoupled_weight_decay=True)
    if name == "sgd":
        return torch.optim.SGD(parameters, momentum=0.9, nesterov=True)
    raise ValueError(name)


def lr_multiplier(step, total_steps, warmup_steps):
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
