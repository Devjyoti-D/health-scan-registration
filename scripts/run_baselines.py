"""Baselines: zero motion, mean motion per protocol, and the classic image-registration estimator.

    python scripts/run_baselines.py [--k 2 4] [--workers 6]

Everything is fitted on the 40 training subjects only. The classic estimator's frame gap k is chosen on
the validation subjects (050-052). Predictions for val and test go to results/cache/preds/<method>/.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from usrec.classic import ClassicEstimator  # noqa: E402
from usrec.data import calibration  # noqa: E402
from usrec.evaluate import MeanMotion, zero_motion  # noqa: E402
from usrec.experiment import save_pred, scans_by_split, score_method  # noqa: E402
from usrec.geometry import local_transforms, matrix_to_params, params_to_matrix  # noqa: E402

_EST = None


def _init(est):
    global _EST
    _EST = est


def _classic_one(args):
    scan, T_scale_ds, method = args
    save_pred(method, scan.key, _EST.predict(scan, T_scale_ds))
    return scan.key


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[2, 4])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--pairs", type=int, default=40, help="calibration pairs per training scan")
    args = ap.parse_args()

    T_scale, T_rigid = calibration()
    T_scale_ds = T_scale.copy()
    T_scale_ds[0, 0] *= 2
    T_scale_ds[1, 1] *= 2
    sp = scans_by_split()
    print({k: len(v) for k, v in sp.items()}, "scans")
    eval_scans = sp["val"] + sp["test"]

    for s in eval_scans:
        n = len(s.tforms())
        save_pred("zero_motion", s.key, zero_motion(n))
    mm = MeanMotion().fit(sp["train"], T_rigid)
    for s in eval_scans:
        save_pred("mean_motion", s.key, mm.predict(s, len(s.tforms())))
    # reference only, NOT a method: uses the scan's own tracker data to get its true average step.
    # Shows how much error is left once the overall speed and direction are exactly right.
    for s in eval_scans:
        p = matrix_to_params(local_transforms(s.tforms(), T_rigid)).mean(0)
        save_pred("oracle_scan_mean", s.key, np.tile(params_to_matrix(p), (len(s.tforms()) - 1, 1, 1)))

    best = None
    for k in args.k:
        t = time.time()
        est = ClassicEstimator(k=k).fit(sp["train"], T_rigid, T_scale_ds, pairs_per_scan=args.pairs)
        print(f"classic k={k}: calibrated on {len(sp['train'])} scans in {time.time() - t:.0f} s", flush=True)
        method = f"classic_k{k}"
        with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(est,)) as ex:
            list(ex.map(_classic_one, [(s, T_scale_ds, method) for s in eval_scans], chunksize=4))
        v = score_method(method, sp["val"])
        gpe = v["GPE"].mean()
        print(f"  val GPE {gpe:.2f}  LPE {v['LPE'].mean():.3f}  ({time.time() - t:.0f} s)", flush=True)
        if best is None or gpe < best[1]:
            best = (k, gpe)
    print(f"chosen on val: classic k={best[0]}")
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "tables" / "classic_choice.txt").write_text(f"k={best[0]} val_GPE={best[1]:.3f}\n")


if __name__ == "__main__":
    main()
