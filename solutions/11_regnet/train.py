#!/usr/bin/env python3
import argparse
from pathlib import Path

import yaml

from lib.config import ModelConfig
from lib.modeling import StudyClassifier
from lib.training import run_training


def config_arguments(values: dict) -> list[str]:
    arguments = []
    for key, value in values.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                arguments.append(flag)
            elif key == "cudnn_benchmark":
                arguments.append("--no-cudnn-benchmark")
        elif value is not None:
            if isinstance(value, list):
                for item in value:
                    arguments.extend((flag, str(item)))
            else:
                arguments.extend((flag, str(value)))
    return arguments


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=Path, required=True)
    known, overrides = parser.parse_known_args()
    document = yaml.safe_load(known.config.read_text())
    model_values = document["model"]
    training_values = document.get("training", {})
    config = ModelConfig(**model_values)

    def build_model(pretrained=None, config=config):
        return StudyClassifier(config, pretrained)

    # Explicit command-line values follow YAML arguments and therefore override them.
    run_training(config, build_model, config_arguments(training_values) + overrides)


if __name__ == "__main__":
    main()
