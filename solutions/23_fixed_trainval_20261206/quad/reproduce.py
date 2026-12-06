"""Run the fixed-epoch CXR training recipes from an extracted submission."""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import socket
import subprocess
import sys
from tempfile import mkdtemp


TRAIN_CODE = Path(__file__).resolve().parent
RECIPES = {
    "pad768": ("pad768", "pad768.yaml"),
    "matched": ("matched_top3", "matched_top3.yaml"),
    "vit448": ("vit", "vit_small__pad448_mild_rrc.yaml"),
    "vit768": ("vit", "vit_small__pad768_cross__weighted_bce.yaml"),
}


def relocate_manifests(data, run):
    for split in ("train", "valid"):
        name = f"{split}_manifest.csv"
        with (data / name).open(encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            with (run / name).open("w", encoding="utf-8", newline="") as destination:
                writer = csv.DictWriter(destination, fieldnames=reader.fieldnames)
                writer.writeheader()
                for row in reader:
                    subpath = PurePosixPath(row["image_path"].replace("\\", "/")).parts
                    identifiers = (row["Subject_id"], row["Study_id"])
                    if len(subpath) < 3 or subpath[-3:-1] != identifiers or ".." in subpath[-3:]:
                        raise ValueError(f"{name}:{reader.line_num}: path does not match Subject_id and Study_id")
                    expected = data.joinpath(split, *subpath[-3:])
                    if not expected.is_file():
                        raise FileNotFoundError(expected)
                    row["image_path"] = str(expected)
                    writer.writerow(row)


def run_recipe(recipe, data, weights, run, smoke, log):
    branch, config = RECIPES[recipe]
    source = TRAIN_CODE / branch
    ready = run / "prepared" / recipe
    ready.mkdir(parents=True)
    shutil.copytree(source / "original_configs", ready / "original_configs")
    prepare = [
        sys.executable, "-u", str(source / "prepare.py"),
        "--train", str(run / "train_manifest.csv"),
        "--valid", str(run / "valid_manifest.csv"),
        "--image-root", str(data), "--reference", str(source / "official_reference.json"),
        "--out", str(ready), "--weights", str(weights), "--mode", recipe,
    ]
    train = [
        sys.executable, "-u", str(source / "solution" / "train.py"),
        "--config", str(ready / config), "--train-csv", str(ready / "trainval.csv"),
        "--image-root", str(data), "--output", str(run / "runs" / recipe),
    ]
    if smoke:
        train.extend(("--smoke-steps", "2"))
    for command in (prepare, train):
        log("COMMAND " + shlex.join(command))
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace",
        ) as child:
            for line in child.stdout:
                log(line.rstrip("\n"))
            code = child.wait()
        log(f"CHILD_EXIT={code}")
        if code:
            raise subprocess.CalledProcessError(code, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Parent directory for a new run")
    parser.add_argument("--model", choices=["all", *RECIPES], default="all")
    parser.add_argument("--smoke", action="store_true", help="Run two batches per branch")
    args = parser.parse_args()

    data = args.data_root.resolve(strict=True)
    weights = args.weights_dir.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    mode = "smoke" if args.smoke else "full"
    run = Path(mkdtemp(prefix=f"cxr-trainval-{mode}-", dir=output))
    recipes = RECIPES if args.model == "all" else (args.model,)
    for name, value in {
        "HF_HUB_OFFLINE": "1", "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1", "PYTHONIOENCODING": "utf-8",
    }.items():
        os.environ[name] = value
    with (run / "run.log").open("w", encoding="utf-8", buffering=1) as file:
        def log(message):
            print(message, flush=True)
            file.write(message + "\n")

        log(f"[{datetime.now().astimezone().isoformat()}] START host={socket.gethostname()} cwd={Path.cwd()} output={run} pid={os.getpid()} mode={mode}")
        log("COMMAND " + shlex.join([sys.executable, *sys.argv]))
        try:
            relocate_manifests(data, run)
            for recipe in recipes:
                run_recipe(recipe, data, weights, run, args.smoke, log)
        except Exception as exc:
            log(f"ERROR {exc}")
            log(f"[{datetime.now().astimezone().isoformat()}] EXIT=1")
            raise
        log(f"[{datetime.now().astimezone().isoformat()}] EXIT=0")


if __name__ == "__main__":
    main()
