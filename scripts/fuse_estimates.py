"""Sensor fusion: combine the deep and classic motion estimates with a Kalman filter / RTS smoother.

    python scripts/fuse_estimates.py --deep deep_k4 --classic classic_k2

Q (how fast real hand motion changes) comes from the tracker data of the 40 training subjects.
R for each sensor comes from its residuals on the validation subjects (050-052), never the test subjects.
Writes predictions for:
  <deep>+rts                deep only, smoothed over time (offline)
  <deep>+<classic>+kf       both sensors, causal Kalman filter (what a live system could run)
  <deep>+<classic>+rts      both sensors, RTS smoother (offline reconstruction)
and results/tables/fusion_noise.csv with the learned variances.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.data import calibration  # noqa: E402
from usrec.experiment import load_pred, save_pred, scans_by_split  # noqa: E402
from usrec.fusion import fuse, measurement_noise, process_noise  # noqa: E402
from usrec.geometry import local_transforms, matrix_to_params, params_to_matrix  # noqa: E402

NAMES = ["rz", "ry", "rx", "tx", "ty", "tz"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", default="deep_k4")
    ap.add_argument("--classic", default="classic_k2")
    args = ap.parse_args()

    _, T_rigid = calibration()
    sp = scans_by_split()
    truth = lambda s: matrix_to_params(local_transforms(s.tforms(), T_rigid))  # noqa: E731
    Q = process_noise([truth(s) for s in sp["train"]])

    def est(method, s):
        return matrix_to_params(load_pred(method, s.key))

    val = sp["val"]
    R_d = measurement_noise([est(args.deep, s) for s in val], [truth(s) for s in val])
    R_c = measurement_noise([est(args.classic, s) for s in val], [truth(s) for s in val])
    tab = pd.DataFrame({"param": NAMES, "Q_process": Q, f"R_{args.deep}": R_d, f"R_{args.classic}": R_c})
    tab["deep_weight_vs_classic"] = R_c / (R_c + R_d)   # weight a static fusion would give the deep sensor
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    tab.to_csv(ROOT / "results" / "tables" / "fusion_noise.csv", index=False)
    print(tab.to_string(float_format=lambda v: f"{v:.3e}"))

    for s in sp["val"] + sp["test"]:
        d, c = est(args.deep, s), est(args.classic, s)
        save_pred(f"{args.deep}+rts", s.key, params_to_matrix(fuse([d], [R_d], Q, smooth=True)[0]))
        save_pred(f"{args.deep}+{args.classic}+kf", s.key, params_to_matrix(fuse([d, c], [R_d, R_c], Q, smooth=False)[0]))
        save_pred(f"{args.deep}+{args.classic}+rts", s.key, params_to_matrix(fuse([d, c], [R_d, R_c], Q, smooth=True)[0]))
    print("fused predictions saved")


if __name__ == "__main__":
    main()
