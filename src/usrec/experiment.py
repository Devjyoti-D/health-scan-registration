"""Shared plumbing for the experiment scripts: saved predictions, landmarks, scoring."""

from __future__ import annotations

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from .cache import CachedScan, load_index
from .data import calibration, data_root
from .evaluate import TEST, TRAIN, VAL, evaluate_scan, split_of
from .geometry import matrix_to_params, params_to_matrix

ROOT = Path(__file__).resolve().parents[2]


def results_cache() -> Path:
    return Path(os.environ.get("USREC_RESULTS_CACHE", ROOT / "results" / "cache"))


def pred_dir(method: str) -> Path:
    return results_cache() / "preds" / method


def save_pred(method: str, key: str, local: np.ndarray) -> None:
    d = pred_dir(method)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / f"{key}.npy", matrix_to_params(local))


def load_pred(method: str, key: str) -> np.ndarray | None:
    f = pred_dir(method) / f"{key}.npy"
    return params_to_matrix(np.load(f)) if f.exists() else None


def scans_by_split(factor: int = 2) -> dict[str, list[CachedScan]]:
    """Cached scans per split. factor picks the frame cache (ds2 for the classic method, ds4 for the CNN)."""
    out = {"train": [], "test": [], "val": []}
    for s in load_index(factor):
        sp = split_of(s.subject)
        if sp in out:
            out[sp].append(s)
    return out


_LM_CACHE: dict = {}


def landmarks(scan: CachedScan) -> np.ndarray | None:
    folder = data_root() / ("val" if scan.split == "val" else "train")
    for f in (folder / "landmark" / f"landmark_{scan.subject}.h5", folder / "landmarks" / f"landmark_{scan.subject}.h5",
              folder / f"landmark_{scan.subject}.h5"):
        if f.exists():
            if f not in _LM_CACHE:
                with h5py.File(f) as h:
                    _LM_CACHE[f] = {k: h[k][()].astype(np.int64) for k in h}
            return _LM_CACHE[f].get(scan.name)
    return None


def score_method(method: str, scans: list[CachedScan], step: int = 4) -> pd.DataFrame:
    T_scale, T_rigid = calibration()
    rows = []
    for s in scans:
        p = load_pred(method, s.key)
        if p is None:
            continue
        e = evaluate_scan(s.tforms(), p, T_scale, T_rigid, landmarks(s), step=step)
        rows.append({"method": method, "scan": s.key, "subject": s.subject, "split": split_of(s.subject),
                     **s.protocol, "frames": len(p) + 1, **e})
    return pd.DataFrame(rows)


__all__ = ["TRAIN", "TEST", "VAL", "pred_dir", "save_pred", "load_pred", "scans_by_split", "landmarks",
           "score_method", "results_cache"]
