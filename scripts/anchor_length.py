"""Anchor a predicted sweep with one or a few cheap measurements taken at scan time.

The error budget says half of the CNN's error is one constant bias per sweep. A single number per sweep
could fix much of it, so this asks: which number is cheap to get, and how much does it help?

    len   : the straight-line distance the probe moved from first to last frame (a tape measure on the skin).
            All predicted translations are scaled by one factor so the predicted distance matches.
    end   : the 3D position of the last frame relative to the first (e.g. two tracker snapshots).
            The position error is spread linearly over the sweep; rotations are left alone.
    pose  : the full 6-DoF pose of the last frame. The pose error is spread over the sweep on the
            Lie group (T_corr(a) = expm(a * logm(C)), a = frame / last frame).

Measurement noise is simulated (Gaussian, sigma in mm on the length or on each axis of the position).

    python scripts/anchor_length.py --base deep_k4_e30 --split val
    python scripts/anchor_length.py --base deep_k4_e30 --split test   # only after the val choice is written down
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from scipy.linalg import expm, logm  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from usrec.data import calibration  # noqa: E402
from usrec.geometry import accumulate, global_to_local, global_transforms  # noqa: E402
from usrec.experiment import load_pred, save_pred, scans_by_split  # noqa: E402

# (name, kind, noise sigma in mm)
VARIANTS = [
    ("len0", "len", 0.0), ("len2", "len", 2.0), ("len5", "len", 5.0),
    ("end0", "end", 0.0), ("end2", "end", 2.0), ("end5", "end", 5.0), ("end10", "end", 10.0),
    ("pose0", "pose", 0.0),
]


def centre_mm(T_scale: np.ndarray) -> np.ndarray:
    return T_scale @ np.array([320.5, 240.5, 0.0, 1.0])


def scale_translations(local: np.ndarray, s: float) -> np.ndarray:
    out = local.copy()
    out[:, :3, 3] *= s
    return out


def end_distance(local: np.ndarray, c: np.ndarray) -> float:
    G = accumulate(local)
    return float(np.linalg.norm((G[-1] @ c - c)[:3]))


def anchor_length(local: np.ndarray, c: np.ndarray, L: float) -> np.ndarray:
    f = lambda s: end_distance(scale_translations(local, s), c) - L  # noqa: E731
    lo, hi = 0.2, 5.0
    if f(lo) * f(hi) > 0:  # no root in a sane range: leave the sweep alone
        return local
    return scale_translations(local, brentq(f, lo, hi, xtol=1e-6))


def anchor_end(local: np.ndarray, c: np.ndarray, p_end: np.ndarray) -> np.ndarray:
    G = accumulate(local)
    delta = p_end - (G[-1] @ c)[:3]
    a = np.arange(1, len(G) + 1) / len(G)
    G2 = G.copy()
    G2[:, :3, 3] += a[:, None] * delta[None]
    return global_to_local(G2)


def anchor_pose(local: np.ndarray, G_end: np.ndarray) -> np.ndarray:
    G = accumulate(local)
    L = np.real(logm(G_end @ np.linalg.inv(G[-1])))
    a = np.arange(1, len(G) + 1) / len(G)
    G2 = np.stack([expm(ai * L) @ g for ai, g in zip(a, G)])
    return global_to_local(G2)


def main(base: str, split: str, seed: int) -> None:
    T_scale, T_rigid = calibration()
    c = centre_mm(T_scale)
    scans = scans_by_split(4)[split]
    rng = np.random.default_rng(seed)
    scales = []
    for s in scans:
        local = load_pred(base, s.key)
        if local is None:
            continue
        gt = global_transforms(s.tforms(), T_rigid)
        p_true = (gt[-1] @ c)[:3]
        L_true = float(np.linalg.norm(p_true - c[:3]))
        noise_len = rng.standard_normal()
        noise_xyz = rng.standard_normal(3)
        for name, kind, sig in VARIANTS:
            if kind == "len":
                out = anchor_length(local, c, max(L_true + sig * noise_len, 1.0))
                if sig == 0:
                    scales.append(out[0, :3, 3] @ local[0, :3, 3] / max(local[0, :3, 3] @ local[0, :3, 3], 1e-12))
            elif kind == "end":
                out = anchor_end(local, c, p_true + sig * noise_xyz)
            else:
                out = anchor_pose(local, gt[-1])
            save_pred(f"{base}+{name}", s.key, out)
    sc = np.array(scales)
    print(f"{split}: {len(sc)} scans, length scale factor mean {sc.mean():.3f} sd {sc.std():.3f} "
          f"min {sc.min():.3f} max {sc.max():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="deep_k4_e30")
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.base, a.split, a.seed)
