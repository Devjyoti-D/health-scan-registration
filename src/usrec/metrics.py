"""TUS-REC 2024 reconstruction errors (all in mm).

GPE / LPE: mean Euclidean distance between the ground-truth and predicted displacement of every pixel,
           averaged over all frames except the first (global = relative to frame 0, local = to the previous frame).
GLE / LLE: the same, averaged over the scan's annotated landmarks.

These follow ``cal_dist`` in the challenge code, so numbers are comparable with the leaderboard.
"""

from __future__ import annotations

import numpy as np

from .geometry import ddf, global_to_local, landmark_ddf, pixel_grid


def point_error(gt_ddf: np.ndarray, pred_ddf: np.ndarray) -> float:
    """Mean Euclidean distance between two displacement fields of shape (K, 3, n) or (3, L)."""
    axis = 1 if gt_ddf.ndim == 3 else 0
    return float(np.sqrt(((gt_ddf - pred_ddf) ** 2).sum(axis=axis)).mean())


def scan_errors(gt_global: np.ndarray, pred_global: np.ndarray, T_scale: np.ndarray,
                landmarks: np.ndarray | None = None, step: int = 4,
                gt_local: np.ndarray | None = None, pred_local: np.ndarray | None = None) -> dict:
    """All four errors for one scan, from global transforms T(0<-i) of shape (N-1, 4, 4).

    ``step`` subsamples the pixel grid (1 = every pixel, as in the challenge). The error is an average
    over a smooth field, so step 4 (19,200 points) changes it by well under 0.1%; see the tests.
    Local transforms are derived from the global ones unless given explicitly.
    """
    pts = pixel_grid(step=step)
    gl = global_to_local(gt_global) if gt_local is None else gt_local
    pl = global_to_local(pred_global) if pred_local is None else pred_local
    out = {
        "GPE": point_error(ddf(gt_global, T_scale, pts), ddf(pred_global, T_scale, pts)),
        "LPE": point_error(ddf(gl, T_scale, pts), ddf(pl, T_scale, pts)),
    }
    if landmarks is not None and len(landmarks):
        out["GLE"] = point_error(landmark_ddf(gt_global, T_scale, landmarks), landmark_ddf(pred_global, T_scale, landmarks))
        out["LLE"] = point_error(landmark_ddf(gl, T_scale, landmarks), landmark_ddf(pl, T_scale, landmarks))
    return out


def drift_curve(gt_global: np.ndarray, pred_global: np.ndarray, T_scale: np.ndarray, step: int = 8) -> np.ndarray:
    """Mean pixel error of each frame vs the first frame: (N-1,). Shows how error grows along the sweep."""
    pts = pixel_grid(step=step)
    d = ddf(gt_global, T_scale, pts) - ddf(pred_global, T_scale, pts)
    return np.sqrt((d ** 2).sum(axis=1)).mean(axis=1)
