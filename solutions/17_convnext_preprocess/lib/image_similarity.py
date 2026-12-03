"""Deterministic within-study image similarity helpers."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image


def _dct_basis(size: int = 32) -> np.ndarray:
    x = np.arange(size)
    k = np.arange(size)[:, None]
    basis = np.cos(math.pi * (2 * x + 1) * k / (2 * size)) * math.sqrt(2 / size)
    basis[0] /= math.sqrt(2)
    return basis.astype(np.float32)


_DCT = _dct_basis()


def _thumbnail(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        image.draft("L", (64, 64))
        return np.asarray(
            image.convert("L").resize((size, size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )


def perceptual_hash(path: Path) -> int:
    """Return the same 64-bit pHash used by the dataset duplicate audit."""
    pixels = _thumbnail(path, 32)
    coefficients = _DCT @ pixels @ _DCT.T
    low = coefficients[:8, :8]
    threshold = np.median(low.ravel()[1:])
    value = 0
    for bit in (low >= threshold).ravel():
        value = (value << 1) | int(bit)
    return value


def suppress_near_duplicate_rows(
    rows: list[dict[str, str]],
    image_root: Path,
    hamming_threshold: int,
    correlation_threshold: float,
) -> tuple[list[dict[str, str]], int]:
    """Retain the first view only when pHash and pixel correlation both agree."""
    kept: list[dict[str, str]] = []
    hashes: list[int] = []
    thumbnails: list[np.ndarray] = []
    removed = 0
    for row in rows:
        path = image_root / row["image_path"]
        current = perceptual_hash(path)
        thumbnail = _thumbnail(path, 128)
        duplicate = False
        for previous_hash, previous_thumbnail in zip(hashes, thumbnails):
            if (current ^ previous_hash).bit_count() > hamming_threshold:
                continue
            correlation = float(np.corrcoef(
                thumbnail.ravel(), previous_thumbnail.ravel(),
            )[0, 1])
            if np.isfinite(correlation) and correlation >= correlation_threshold:
                duplicate = True
                break
        if duplicate:
            removed += 1
            continue
        kept.append(row)
        hashes.append(current)
        thumbnails.append(thumbnail)
    return kept, removed
