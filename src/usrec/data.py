"""Loading TUS-REC 2024 scans.

Two folder layouts exist in the released data:

    train/frames_transfs/<subj>/<scan>.h5   keys 'frames' and 'tforms'     (training set)
    train/landmarks/landmark_<subj>.h5      one dataset per scan, (20, 3)

    val/frames/<subj>/<scan>.h5             key 'frames'                     (validation set)
    val/transfs/<subj>/<scan>.h5            key 'tforms'
    val/landmark/landmark_<subj>.h5

Scan names look like ``RH_Per_L_DtP``: arm (RH/LH), image plane relative to the sweep
(Per = perpendicular, Par = parallel), trajectory shape (L = straight, C, S) and direction
(DtP = distal to proximal, PtD = proximal to distal).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np

from .geometry import read_calibration


def data_root() -> Path:
    return Path(os.environ.get("USREC_DATA_DIR", Path(__file__).resolve().parents[2] / "data"))


@dataclass
class ScanRef:
    subject: str          # "050"
    name: str             # "LH_Par_C_DtP"
    frames_path: Path
    tforms_path: Path
    landmark_path: Path | None
    split: str            # "train" or "val" (the official folder it came from)

    @property
    def key(self) -> str:
        return f"sub{self.subject}__{self.name}"

    @property
    def protocol(self) -> dict:
        arm, plane, shape, direction = self.name.split("_")
        return {"arm": arm, "plane": plane, "shape": shape, "direction": direction}

    def n_frames(self) -> int:
        with h5py.File(self.frames_path) as f:
            return f["frames"].shape[0]

    def load(self, frames: bool = True) -> "Scan":
        with h5py.File(self.tforms_path) as f:
            tforms = f["tforms"][()].astype(np.float64)
        fr = None
        if frames:
            with h5py.File(self.frames_path) as f:
                fr = f["frames"][()]
        lm = None
        if self.landmark_path is not None and self.landmark_path.exists():
            with h5py.File(self.landmark_path) as f:
                if self.name in f:
                    lm = f[self.name][()].astype(np.int64)
        return Scan(self, fr, tforms, lm)


@dataclass
class Scan:
    ref: ScanRef
    frames: np.ndarray | None      # (N, 480, 640) uint8
    tforms: np.ndarray             # (N, 4, 4) tool -> tracker camera
    landmarks: np.ndarray | None   # (20, 3): frame index, x (column), y (row)
    extra: dict = field(default_factory=dict)


def _landmark_file(base: Path, subj: str) -> Path | None:
    # landmark.zip unpacks to the split folder itself; the challenge code uses landmarks/ or landmark/
    for d in (base / "landmarks", base / "landmark", base):
        f = d / f"landmark_{subj}.h5"
        if f.exists():
            return f
    return None


def find_scans(root: Path | None = None, splits=("train", "val")) -> list[ScanRef]:
    root = Path(root) if root is not None else data_root()
    out: list[ScanRef] = []
    for split in splits:
        base = root / split
        if (base / "frames_transfs").exists():          # training layout
            for p in sorted((base / "frames_transfs").glob("*/*.h5")):
                subj = p.parent.name
                lm = _landmark_file(base, subj)
                out.append(ScanRef(subj, p.stem, p, p, lm, split))
        if (base / "frames").exists() and (base / "transfs").exists():   # validation layout
            for p in sorted((base / "frames").glob("*/*.h5")):
                subj = p.parent.name
                t = base / "transfs" / subj / p.name
                if t.exists():
                    out.append(ScanRef(subj, p.stem, p, t, _landmark_file(base, subj), split))
    return out


def calibration(root: Path | None = None) -> tuple[np.ndarray, np.ndarray]:
    root = Path(root) if root is not None else data_root()
    for c in (root / "train" / "calib_matrix.csv", root / "val" / "calib_matrix.csv"):
        if c.exists():
            return read_calibration(c)
    raise FileNotFoundError(f"calib_matrix.csv not found under {root}")
