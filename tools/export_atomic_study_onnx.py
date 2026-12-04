#!/usr/bin/env python3
"""Export one trained study classifier to dynamic-view FP16 ONNX."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import onnx
import torch
from torch import nn
from torch.nn import functional as F


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class SingleViewFeatures(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.backbone = model.backbone
        self.view_embedding = model.view_embedding

    def forward(self, images: torch.Tensor, view_ids: torch.Tensor) -> torch.Tensor:
        return self.backbone(images) + self.view_embedding(view_ids)


class ExportWrapper(nn.Module):
    """FP16 image features followed by the checkpoint's FP32 study head."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        if model.config.pooling != "attention" or model.config.head_type not in {"linear", "cross_view"}:
            raise ValueError("deployment requires attention pooling and a linear head")
        self.features = SingleViewFeatures(model).half()
        self.pool = copy.deepcopy(model.pool).float()
        self.head = copy.deepcopy(model.head).float()
        self.mixer = copy.deepcopy(getattr(model, "view_mixer", None))
        self.mixer_scale = copy.deepcopy(getattr(model, "view_mixer_scale", None))
        if self.mixer is not None:
            self.mixer.float()

    def forward(self, images: torch.Tensor, view_ids: torch.Tensor) -> torch.Tensor:
        features = self.features(images, view_ids).float().unsqueeze(0)
        view_mask = torch.ones(
            (1, features.shape[1]), dtype=torch.bool, device=features.device,
        )
        if self.mixer is not None:
            # Explicit dynamic-view attention avoids a traced fixed sequence length.
            m = self.mixer
            z = m.norm1(features)
            q, k, v = F.linear(z, m.self_attn.in_proj_weight, m.self_attn.in_proj_bias).chunk(3, -1)
            heads = m.self_attn.num_heads
            dim = m.self_attn.embed_dim // heads
            def split(t):
                return t.reshape(1, -1, heads, dim).transpose(1, 2)
            q, k, v = split(q), split(k), split(v)
            attn = torch.softmax((q @ k.transpose(-1, -2)) * (dim ** -0.5), -1)
            attended = (attn @ v).transpose(1, 2).reshape(1, -1, heads * dim)
            mixed = features + m.self_attn.out_proj(attended)
            mixed = mixed + m.linear2(m.activation(m.linear1(m.norm2(mixed))))
            features = features + torch.tanh(self.mixer_scale) * (mixed - features)
        return self.head(self.pool(features, view_mask))


def fold_scaled_std_convs(module: nn.Module) -> int:
    """Fold NFNet's fixed weight standardization into ordinary convolutions."""
    from timm.layers.conv2d_same import Conv2dSame
    from timm.layers.std_conv import ScaledStdConv2d, ScaledStdConv2dSame

    count = 0
    for name, child in list(module.named_children()):
        if not isinstance(child, (ScaledStdConv2d, ScaledStdConv2dSame)):
            count += fold_scaled_std_convs(child)
            continue
        weight = F.batch_norm(
            child.weight.reshape(1, child.out_channels, -1), None, None,
            weight=(child.gain * child.scale).view(-1),
            training=True, momentum=0.0, eps=child.eps,
        ).reshape_as(child.weight)
        conv_class = Conv2dSame if getattr(child, "same_pad", False) else nn.Conv2d
        kwargs = {
            "in_channels": child.in_channels,
            "out_channels": child.out_channels,
            "kernel_size": child.kernel_size,
            "stride": child.stride,
            "padding": child.padding,
            "dilation": child.dilation,
            "groups": child.groups,
            "bias": child.bias is not None,
        }
        if conv_class is nn.Conv2d:
            kwargs["padding_mode"] = child.padding_mode
        replacement = conv_class(**kwargs).to(
            device=child.weight.device, dtype=child.weight.dtype,
        )
        replacement.weight.data.copy_(weight)
        if child.bias is not None:
            replacement.bias.data.copy_(child.bias)
        setattr(module, name, replacement)
        count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--solution-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--opset", type=int, default=18)
    args = parser.parse_args()

    solution_dir = args.solution_dir.resolve()
    sys.path.insert(0, str(solution_dir))
    from lib.config import ModelConfig
    from lib.modeling import StudyClassifier

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModelConfig(**checkpoint["config"])
    model = StudyClassifier(config, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.cuda().eval()
    folded_nfnet_convs = 0
    if config.model_name == "nfnet_f0":
        folded_nfnet_convs = fold_scaled_std_convs(model)
        if folded_nfnet_convs != 57:
            raise RuntimeError(
                f"expected 57 folded NFNet convolutions, got {folded_nfnet_convs}"
            )
    wrapper = ExportWrapper(model).cuda().eval()
    torch.backends.mha.set_fastpath_enabled(False)
    # Compare the export path with the full trained study model for every view count.
    for count in range(1, config.max_images + 1):
        x = torch.randn(count, 3, config.image_size, config.image_size, device="cuda", dtype=torch.float16)
        v = torch.ones(count, device="cuda", dtype=torch.int64)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            expected = model(x.unsqueeze(0), v.unsqueeze(0), torch.ones(1, count, device="cuda", dtype=torch.bool)).float().sigmoid()
        with torch.inference_mode():
            actual = wrapper(x, v).float().sigmoid()
        delta = float((expected - actual).abs().max())
        print("EXPORT_PARITY", count, delta, flush=True)
        if delta > .005:
            raise RuntimeError(f"export wrapper differs from checkpoint: {delta}")
    views = min(2, config.max_images)
    images = torch.zeros(
        views, 3, config.image_size, config.image_size,
        dtype=torch.float16, device="cuda",
    )
    view_ids = torch.ones(views, dtype=torch.int64, device="cuda")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            (images, view_ids),
            args.output,
            input_names=["images", "view_ids"],
            output_names=["logits"],
            dynamic_axes={
                "images": {0: "views"},
                "view_ids": {0: "views"},
            },
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )
    graph = onnx.load(str(args.output), load_external_data=False)
    onnx.checker.check_model(graph)
    report = {
        "solution": solution_dir.name,
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "validation_official_primary": float(checkpoint.get("official_primary", float("nan"))),
        "timm_name": config.timm_name,
        "image_size": config.image_size,
        "max_images": config.max_images,
        "normalization": config.normalization,
        "resize_mode": config.resize_mode,
        "onnx": args.output.name,
        "onnx_bytes": args.output.stat().st_size,
        "onnx_sha256": sha256(args.output),
        "precision": "FP16 image features + FP32 study head",
        "folded_nfnet_convs": folded_nfnet_convs,
        "opset": args.opset,
    }
    args.output.with_suffix(args.output.suffix + ".manifest.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
