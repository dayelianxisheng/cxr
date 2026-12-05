"""Run a host's share of the 24 national CXR preprocessing experiments."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
SOLUTION = ROOT / "solutions/20_pad_backbone_comparison"
BACKBONES = {
    "convnext_base": "convnext_base.fb_in22k_ft_in1k_384",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k_384",
    **{f"vit_{size}": f"vit_{size}_patch16_384.augreg_in21k_ft_in1k"
       for size in ("tiny", "small", "base")},
}
LOSS_TRIALS = {
    "asl": {"loss": "asl", "asl_gamma_positive": 0.0},
    "asl_1_4": {"loss": "asl", "asl_gamma_positive": 1.0,
                "asl_gamma_negative": 4.0, "asl_clip": 0.05},
    "weighted_asl": {"loss": "weighted_asl", "asl_gamma_positive": 1.0,
                     "asl_gamma_negative": 4.0, "asl_clip": 0.05},
    "ral": {"loss": "ral"},
    "weighted_bce": {"loss": "bce", "bce_pos_weight": "sqrt"},
    "db": {"loss": "db"},
    "bce_ranking": {"loss": "bce", "ap_ranking_weight": 0.1},
}
RECIPES = {
    "pad768_cross": (768, "pad-bicubic", True),
    "pad448_mild_rrc": (448, "pad-mild-rrc", False),
    "pad448_random_clahe": (448, "pad-random-clahe", False),
    "pad448_cross": (448, "pad-bicubic", True),
    "pad768": (768, "pad-bicubic", False),
    "clahe_pair448": (448, "clahe-pair", False),
}


def jobs(host):
    if host == "cloud":
        for recipe in sorted(RECIPES, key=lambda name: RECIPES[name][0]):
            yield "vit_base", recipe
        return
    for family in ("convnext_tiny", "vit_tiny", "vit_small", "convnext_base", "vit_base"):
        recipes = list(RECIPES)[:3] if family.startswith("convnext") else list(RECIPES)
        for recipe in recipes:
            on_linux = family in {"convnext_base", "vit_base"} or RECIPES[recipe][0] == 768
            if on_linux == (host == "103"):
                yield family, recipe


def check_manifests(train, valid, image_root):
    used = set()
    for path, n_studies in ((train, 26513), (valid, 1559)):
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = {row["Study_id"] for row in rows}
        if len(ids) != n_studies or used & ids:
            raise ValueError(f"Unexpected split size or overlapping studies: {path}")
        used.update(ids)
        for row in rows:
            if not (image_root / row["image_path"]).is_file():
                raise FileNotFoundError(row["image_path"])
            if any(row[f"class_{i}"] not in {"0", "1"} for i in range(10)):
                raise ValueError(f"Unexpected labels in {path}")
        print(f"MANIFEST_OK {path} studies={len(ids)} images={len(rows)}", flush=True)


def command(argv, log):
    argv = list(map(str, argv))
    print(f"[{datetime.now().astimezone().isoformat()}] COMMAND {shlex.join(argv)}", flush=True)
    with log.open("w", encoding="utf-8") as f:
        with subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                f.write(line)
                print(line, end="", flush=True)
        return proc.returncode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--host", choices=("103", "windows", "cloud"), required=True)
    p.add_argument("--train", type=Path, required=True)
    p.add_argument("--val", type=Path, required=True)
    p.add_argument("--image-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--cap", type=float, required=True)
    p.add_argument("--exclude-family", action="append", choices=tuple(BACKBONES), default=[])
    p.add_argument("--loss-trial", action="append", choices=LOSS_TRIALS, default=[])
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    check_manifests(args.train, args.val, args.image_root)

    baseline = yaml.safe_load((ROOT / "solutions/17_convnext_preprocess/configs/00_pad448_cross_view.yaml").read_text())
    trials = (("vit_small", "pad768_cross", loss) for loss in args.loss_trial)
    if not args.loss_trial:
        trials = ((family, recipe, None) for family, recipe in jobs(args.host))
    for family, recipe, trial in trials:
        if family in args.exclude_family:
            continue
        size, resize, cross = RECIPES[recipe]
        name = f"{family}__{recipe}"
        if trial:
            name += f"__{trial}"
        output = args.out / "train" / name
        run = output / name
        if (run / "completed.json").is_file() and (run / "best.pt").is_file():
            print(f"SKIP completed {name}", flush=True)
            continue
        pretrained = args.weights / f"{family}.safetensors"
        if not pretrained.is_file():
            raise FileNotFoundError(pretrained)
        model = dict(baseline["model"], model_name=name, timm_name=BACKBONES[family],
                     image_size=size, resize_mode=resize, pretrained_file=str(pretrained),
                     global_pool="token" if family.startswith("vit") else "avg",
                     head_type="cross_view" if cross else "linear")
        train = dict(baseline["training"], image_size=size, resize_mode=resize,
                     head=model["head_type"], log_every=20)
        if trial:
            train.update(LOSS_TRIALS[trial])
        cfg = args.out / f"{name}.yaml"
        cfg.write_text(yaml.safe_dump({"model": model, "training": train}), encoding="utf-8")
        common = [sys.executable, "-u", SOLUTION / "train.py", "--config", cfg,
                  "--train-csv", args.train, "--valid-csv", args.val,
                  "--image-root", args.image_root, "--workers", "4",
                  "--gpu-memory-limit-gib", args.cap]
        resume = run / "last.pt"
        if run.exists() and not resume.is_file():
            if (run / "best.pt").exists() or any(run.glob("*.pt")):
                raise RuntimeError(f"Missing resume checkpoint for {run}")
            if (run / "metrics.csv").exists() and len((run / "metrics.csv").read_text().splitlines()) > 1:
                raise RuntimeError(f"Uncheckpointed metrics in {run}")
            run.rename(run.with_name(f"{run.name}.interrupted-{uuid4().hex[:8]}"))
        batch = 16
        if resume.is_file():
            batch = int(json.loads((run / "run_config.json").read_text())["batch_size"])
        while True:
            physical = ["--batch-size", batch, "--valid-batch-size", batch, "--accumulation-steps", 16 // batch]
            log = args.out / f"smoke_{name}_b{batch}_{uuid4().hex[:8]}.log"
            print(f"SMOKE {name} physical={batch} effective=16", flush=True)
            rc = command(common + physical + ["--output", log.with_suffix(""), "--smoke-steps", 2], log)
            if rc == 0:
                break
            msg = log.read_text(encoding="utf-8")
            oom = any(term in msg.lower() for term in ("out of memory", "outofmemoryerror", "exceeded gpu memory"))
            if not oom or batch == 1 or resume.is_file():
                raise RuntimeError(f"Smoke failed: {log}")
            batch //= 2
        log = args.out / f"train_{name}_{uuid4().hex[:8]}.log"
        print(f"{'RESUME' if resume.is_file() else 'FRESH'} {name} physical={batch} effective=16", flush=True)
        rc = command(common + physical + ["--output", output]
                     + (["--resume", resume] if resume.is_file() else []), log)
        if rc or not (run / "completed.json").is_file() or not (run / "best.pt").is_file():
            raise RuntimeError(f"Training failed: {log}")
    print("ALL_DONE", flush=True)


if __name__ == "__main__":
    main()
