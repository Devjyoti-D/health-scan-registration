"""Downsampled frame cache.

The released h5 files are uncompressed 480 x 640 uint8 frames (the training set is ~174 GB unpacked).
The models only need lower resolution, so every scan is cached once as

    <data root>/cache/ds<f>/<split>/<subject>/<scan>.frames.npy   (N, 480/f, 640/f) uint8, f x f mean pooled
    <data root>/cache/ds<f>/<split>/<subject>/<scan>.tforms.npy   (N, 4, 4) float64, untouched
    <data root>/cache/ds<f>/index.csv                             one row per scan

Frames are loaded with ``mmap_mode="r"`` so training never holds the whole set in RAM.
Pixel coordinates for the metrics stay at full resolution: only the network input is downsampled.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import data_root


def cache_root(factor: int = 2, root: Path | None = None) -> Path:
    return (Path(root) if root is not None else data_root()) / "cache" / f"ds{factor}"


def downsample(frames: np.ndarray, factor: int) -> np.ndarray:
    """f x f mean pooling of (N, H, W) uint8 frames, rounded back to uint8."""
    if factor == 1:
        return frames
    n, h, w = frames.shape
    x = frames[:, : h - h % factor, : w - w % factor].reshape(n, h // factor, factor, w // factor, factor)
    return np.rint(x.mean(axis=(2, 4), dtype=np.float32)).astype(np.uint8)


@dataclass
class CachedScan:
    key: str
    subject: str
    name: str
    split: str
    frames_path: Path
    tforms_path: Path

    @property
    def protocol(self) -> dict:
        arm, plane, shape, direction = self.name.split("_")
        return {"arm": arm, "plane": plane, "shape": shape, "direction": direction}

    def frames(self, mmap: bool = True) -> np.ndarray:
        return np.load(self.frames_path, mmap_mode="r" if mmap else None)

    def tforms(self) -> np.ndarray:
        return np.load(self.tforms_path)


def scan_paths(subject: str, name: str, split: str, factor: int = 2, root: Path | None = None) -> tuple[Path, Path]:
    d = cache_root(factor, root) / split / subject
    return d / f"{name}.frames.npy", d / f"{name}.tforms.npy"


def load_index(factor: int = 2, root: Path | None = None) -> list[CachedScan]:
    idx = pd.read_csv(cache_root(factor, root) / "index.csv", dtype={"subject": str})
    out = []
    for r in idx.itertuples():
        fp, tp = scan_paths(r.subject, r.name, r.split, factor, root)
        out.append(CachedScan(f"sub{r.subject}__{r.name}", r.subject, r.name, r.split, fp, tp))
    return out
