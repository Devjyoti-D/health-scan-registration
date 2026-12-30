"""Can the images of one sweep see the bias of another sweep of the same arm?

Feasibility check for cross-sweep self-calibration, using tracker poses only to set up the test.
Every subject has 12 sweeps per arm, and the arm stays put between sweeps (start and end points agree in
camera space to a few cm). So sweep A, compounded into a volume with its true poses, should predict what
sweep B sees at B's true poses. If the match (NCC) drops when B's trajectory is stretched by a few percent,
image consistency carries information about per-sweep bias and the full method is worth building.

    python scripts/cross_sweep_check.py --subject 050 --arm LH
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import map_coordinates  # noqa: E402

from usrec.cache import load_index  # noqa: E402
from usrec.data import calibration  # noqa: E402
from usrec.geometry import tracked_to_image  # noqa: E402

FACTOR = 4
VOX = 1.0  # mm


def pixel_points(T_scale: np.ndarray, h: int, w: int, f: int, step: int = 1) -> np.ndarray:
    ys = (np.arange(0, h, step) + 0.5) * f + 0.5
    xs = (np.arange(0, w, step) + 0.5) * f + 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    p = np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size), np.ones(xx.size)])
    return T_scale @ p


class Volume:
    def __init__(self, poses: np.ndarray, frames: np.ndarray, pts: np.ndarray, frame_step: int = 1):
        xyz = np.concatenate([(P @ pts)[:3].T for P in poses[::frame_step]])
        val = np.concatenate([fr.ravel().astype(np.float32) for fr in frames[::frame_step]])
        self.lo = xyz.min(0) - 2 * VOX
        idx = np.rint((xyz - self.lo) / VOX).astype(int)
        self.shape = tuple(idx.max(0) + 3)
        flat = np.ravel_multi_index(idx.T, self.shape)
        s = np.bincount(flat, val, np.prod(self.shape))
        c = np.bincount(flat, None, np.prod(self.shape))
        self.mean = np.where(c > 0, s / np.maximum(c, 1), 0).reshape(self.shape).astype(np.float32)
        self.mask = (c > 0).reshape(self.shape).astype(np.float32)

    def sample(self, xyz: np.ndarray):
        g = ((xyz - self.lo) / VOX).T
        v = map_coordinates(self.mean, g, order=1, mode="constant")
        m = map_coordinates(self.mask, g, order=1, mode="constant")
        return v, m > 0.99


def ncc(a, b):
    a = a - a.mean()
    b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def stretch(poses: np.ndarray, e: float) -> np.ndarray:
    """Per-sweep bias model: every frame's position relative to the first frame is scaled by (1 + e)."""
    out = poses.copy()
    out[:, :3, 3] = poses[0, :3, 3] + (1 + e) * (poses[:, :3, 3] - poses[0, :3, 3])
    return out


def shift(poses: np.ndarray, d: np.ndarray) -> np.ndarray:
    out = poses.copy()
    out[:, :3, 3] += d
    return out


def match(vol: Volume, poses: np.ndarray, frames: np.ndarray, pts: np.ndarray, frame_step: int) -> tuple[float, float]:
    xyz = np.concatenate([(P @ pts)[:3].T for P in poses[::frame_step]])
    val = np.concatenate([fr.ravel().astype(np.float32) for fr in frames[::frame_step]])
    v, m = vol.sample(xyz)
    return (ncc(v[m], val[m]) if m.sum() > 1000 else np.nan), float(m.mean())


def main(subject: str, arm: str) -> None:
    T_scale, T_rigid = calibration()
    scans = [s for s in load_index(FACTOR) if s.subject == subject and s.name.startswith(arm)]
    data = {s.name: (tracked_to_image(s.tforms(), T_rigid), np.asarray(s.frames())) for s in scans}
    h, w = next(iter(data.values()))[1].shape[1:]
    pts = pixel_points(T_scale, h, w, FACTOR)
    rows = []
    names = sorted(data)
    for a in names:
        Pa, Fa = data[a]
        vol = Volume(Pa, Fa, pts)
        for b in names:
            if b == a:
                continue
            Pb, Fb = data[b]
            for e in (-0.1, -0.05, -0.02, 0.0, 0.02, 0.05, 0.1):
                r, ov = match(vol, stretch(Pb, e), Fb, pts, 4)
                rows.append({"A": a, "B": b, "kind": "stretch", "amount": e, "ncc": r, "overlap": ov})
            for d in (-10, -5, -2, 2, 5, 10):
                for ax in range(3):
                    v = np.zeros(3)
                    v[ax] = d
                    r, ov = match(vol, shift(Pb, v), Fb, pts, 4)
                    rows.append({"A": a, "B": b, "kind": f"shift{ax}", "amount": d, "ncc": r, "overlap": ov})
        print(a, "done", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "cache" / "tables" / f"cross_sweep_{subject}_{arm}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(df.groupby(["kind", "amount"])["ncc"].mean().unstack(0).round(4).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", default="050")
    ap.add_argument("--arm", default="LH")
    a = ap.parse_args()
    main(a.subject, a.arm)
