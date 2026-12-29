"""Subject splits, simple baselines and per-scan evaluation.

Splits (by subject, so no person is ever in two of them):
    train  000-039  (40 subjects, 960 scans)   model training
    test   040-049  (10 subjects, 240 scans)   held out, reported once at the end
    val    050-052  (official validation set)  model selection / early stopping
The official test set (32 subjects) is withheld by the organisers.

Every method produces *local* transforms T(i-1 <- i) in image-mm coordinates, shape (N-1, 4, 4).
They are chained into global ones exactly as a real trackerless system would have to, so drift counts.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .geometry import accumulate, global_transforms, local_transforms, matrix_to_params, params_to_matrix
from .metrics import drift_curve, scan_errors

TRAIN = [f"{i:03d}" for i in range(0, 40)]
TEST = [f"{i:03d}" for i in range(40, 50)]
VAL = ["050", "051", "052"]


def split_of(subject: str) -> str:
    return "train" if subject in TRAIN else "test" if subject in TEST else "val" if subject in VAL else "other"


# ----------------------------------------------------------------------------- baselines

def zero_motion(n_frames: int) -> np.ndarray:
    return np.tile(np.eye(4), (n_frames - 1, 1, 1))


class MeanMotion:
    """Predicts the same local transform for every frame: the training mean for the scan's protocol.

    The protocol (plane, shape, direction, arm) is known from the scan name, so this is a fair
    "no images at all" baseline. Mean is taken over 6-DoF parameters (all angles are tiny).
    """

    def __init__(self, by: tuple[str, ...] = ("arm", "plane", "shape", "direction")):
        self.by = by
        self.means: dict[tuple, np.ndarray] = {}
        self.overall: np.ndarray | None = None

    def fit(self, scans, T_rigid: np.ndarray) -> "MeanMotion":
        acc = defaultdict(list)
        allp = []
        for s in scans:
            p = matrix_to_params(local_transforms(s.tforms(), T_rigid))
            acc[tuple(s.protocol[k] for k in self.by)].append(p)
            allp.append(p)
        self.means = {k: np.concatenate(v).mean(0) for k, v in acc.items()}
        self.overall = np.concatenate(allp).mean(0)
        return self

    def predict(self, scan, n_frames: int) -> np.ndarray:
        p = self.means.get(tuple(scan.protocol[k] for k in self.by), self.overall)
        return np.tile(params_to_matrix(p), (n_frames - 1, 1, 1))


# ----------------------------------------------------------------------------- evaluation

def evaluate_scan(tforms: np.ndarray, pred_local: np.ndarray, T_scale: np.ndarray, T_rigid: np.ndarray,
                  landmarks: np.ndarray | None = None, step: int = 4) -> dict:
    gt_g = global_transforms(tforms, T_rigid)
    gt_l = local_transforms(tforms, T_rigid)
    pr_g = accumulate(pred_local)
    e = scan_errors(gt_g, pr_g, T_scale, landmarks, step=step, gt_local=gt_l, pred_local=pred_local)
    d = drift_curve(gt_g, pr_g, T_scale)
    e["final_drift"] = float(d[-1])
    e["length_mm"] = float(np.linalg.norm(gt_g[-1, :3, 3]))
    return e


def summarise(df: pd.DataFrame, cols=("GPE", "GLE", "LPE", "LLE", "final_drift")) -> pd.DataFrame:
    cols = [c for c in cols if c in df]
    return df.groupby("method")[cols].agg(["mean", "std"]).round(3)
