#!/usr/bin/env python3
"""Build model-specific TensorRT FP16 engines for the atomic ensemble."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tensorrt as trt


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(model_dir: Path, spec: dict) -> dict:
    onnx_path = model_dir / spec["onnx"]
    engine_path = model_dir / spec["engine"]
    size = int(spec["image_size"])
    max_views = int(spec["max_views"])
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(index)) for index in range(parser.num_errors)]
        raise RuntimeError("TensorRT parse failed:\n" + "\n".join(errors))
    config = builder.create_builder_config()
    config.set_flag(trt.BuilderFlag.FP16)
    config.builder_optimization_level = 5
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
    profile = builder.create_optimization_profile()
    profile.set_shape("images", (1, 3, size, size), (2, 3, size, size), (max_views, 3, size, size))
    profile.set_shape("view_ids", (1,), (2,), (max_views,))
    config.add_optimization_profile(profile)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT build failed: {onnx_path}")
    engine_path.write_bytes(serialized)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(serialized)
    if engine is None:
        raise RuntimeError(f"TensorRT deserialize failed: {engine_path}")
    tensors = []
    for index in range(engine.num_io_tensors):
        name = engine.get_tensor_name(index)
        tensors.append({
            "name": name,
            "mode": str(engine.get_tensor_mode(name)),
            "dtype": str(engine.get_tensor_dtype(name)),
            "shape": list(engine.get_tensor_shape(name)),
        })
    return {
        **spec,
        "onnx_sha256": sha256(onnx_path),
        "engine_sha256": sha256(engine_path),
        "engine_bytes": engine_path.stat().st_size,
        "precision": "TensorRT FP16",
        "tensorrt": trt.__version__,
        "tensors": tensors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--spec", type=Path, required=True)
    args = parser.parse_args()
    specs = json.loads(args.spec.read_text(encoding="utf-8"))["models"]
    reports = []
    for spec in specs:
        print(f"BUILD_START {spec['name']}", flush=True)
        report = build(args.model_dir, spec)
        reports.append(report)
        print(json.dumps(report, ensure_ascii=False), flush=True)
    output = args.model_dir / "engine_build_sm75.json"
    output.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"BUILD_COMPLETED {output}", flush=True)


if __name__ == "__main__":
    main()
