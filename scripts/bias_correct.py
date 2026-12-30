"""Scan-level bias correction learned from cross-fitted (out-of-fold) predictions.

    python scripts/bias_correct.py --folds 5 --prefix cf --suffix _k4_e30 [--apply-to deep_k4_e30]

Why: the error budget on val showed that about half of the CNN's GPE is one constant bias vector per scan
(the mean step is a bit off in all 6 parameters at once). Fixing only that mean halves the error.

How:
  1. cf<f>_k4_e30 (f = 0..4) are CNNs trained with training fold f left out (train_deep.py --fold f), so each
     training scan has an out-of-fold prediction with an honest error, like a test scan would.
  2. Per scan we build features from the prediction (mean and spread of the predicted steps, length, protocol)
     and from the images (brightness, frame-to-frame correlation at lags 1/2/4), and learn
         bias = true mean step - predicted mean step
     with ridge regression, the penalty picked by leave-subjects-out CV on the training scans only.
  3. Val/test: every fold model's prediction gets its own correction added (constant over the scan),
     then the 5 corrected predictions are averaged.

Writes methods cf_ens (plain average of the fold models), cf_ens+bc, and <apply-to>+bc, plus
oracle_bias_fix (<apply-to> with the TRUE mean step: a reference showing the ceiling, not a method),
and results/tables/bias_correct_cv.csv.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.data import calibration  # noqa: E402
from usrec.deep import protocol_vector  # noqa: E402
from usrec.experiment import load_pred, save_pred, scans_by_split  # noqa: E402
from usrec.geometry import local_transforms, matrix_to_params, params_to_matrix  # noqa: E402

LAMBDAS = (0.1, 0.3, 1, 3, 10, 30, 100)


def image_features(scan4) -> np.ndarray:
    """Cheap per-scan image statistics on the ds4 frames: brightness and speckle decorrelation at lags 1, 2, 4."""
    fr = scan4.frames()
    idx = np.arange(0, len(fr) - 5, 5)
    a = fr[idx].astype(np.float32)
    out = [a.mean() / 255, a.std() / 255]
    for lag in (1, 2, 4):
        b = fr[idx + lag].astype(np.float32)
        am, bm = a - a.mean((1, 2), keepdims=True), b - b.mean((1, 2), keepdims=True)
        rho = (am * bm).sum((1, 2)) / np.sqrt((am ** 2).sum((1, 2)) * (bm ** 2).sum((1, 2)) + 1e-9)
        out.append(float(np.mean(rho)))
    return np.array(out)


def pred_features(p: np.ndarray, protocol: dict) -> np.ndarray:
    return np.r_[p.mean(0), p.std(0), 1.0 / len(p), len(p) / 500.0, protocol_vector(protocol)]


def _img_job(s4):
    return s4.key, image_features(s4)


class Ridge:
    def __init__(self, lam: float):
        self.lam = lam

    def fit(self, X, Y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = np.c_[np.ones(len(X)), (X - self.mu) / self.sd]
        reg = self.lam * np.eye(Z.shape[1])
        reg[0, 0] = 0.0                                  # never shrink the intercept
        self.W = np.linalg.solve(Z.T @ Z + reg, Z.T @ Y)
        return self

    def predict(self, X):
        return np.c_[np.ones(len(X)), (X - self.mu) / self.sd] @ self.W


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--prefix", default="cf")
    ap.add_argument("--suffix", default="_k4_e30")
    ap.add_argument("--apply-to", default="deep_k4_e30")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--allow-missing", action="store_true", help="skip training scans without an OOF prediction (debug)")
    args = ap.parse_args()

    _, T_rigid = calibration()
    sp, sp4 = scans_by_split(), scans_by_split(4)
    tags = [f"{args.prefix}{f}{args.suffix}" for f in range(args.folds)]
    s4 = {s.key: s for k in sp4 for s in sp4[k]}
    allscans = sp["train"] + sp["val"] + sp["test"]
    with ProcessPoolExecutor(args.workers) as ex:
        img = dict(ex.map(_img_job, [s4[s.key] for s in allscans], chunksize=8))
    truth = {s.key: matrix_to_params(local_transforms(s.tforms(), T_rigid)) for s in allscans}

    # 1. out-of-fold training set: each training scan was predicted by exactly one fold model
    X, Y, groups = [], [], []
    for s in sp["train"]:
        p = next((q for q in (load_pred(t, s.key) for t in tags) if q is not None), None)
        if p is None and args.allow_missing:
            continue
        if p is None:
            raise SystemExit(f"no out-of-fold prediction for {s.key}: run train_deep.py --fold first")
        p = matrix_to_params(p)
        X.append(np.r_[pred_features(p, s.protocol), img[s.key]])
        Y.append(truth[s.key].mean(0) - p.mean(0))
        groups.append(s.subject)
    X, Y, groups = np.array(X), np.array(Y), np.array(groups)

    # 2. penalty by leave-subjects-out CV (5 groups of training subjects), scored as the mean-step error in mm/rad
    subj = np.array(sorted(set(groups)))
    cv_rows = []
    for lam in LAMBDAS:
        res = np.zeros_like(Y)
        for f in range(5):
            te = np.isin(groups, subj[f::5])
            res[te] = Y[te] - Ridge(lam).fit(X[~te], Y[~te]).predict(X[te])
        cv_rows.append({"lambda": lam, **{f"rmse_{n}": float(np.sqrt((res[:, k] ** 2).mean()))
                                           for k, n in enumerate(["rz", "ry", "rx", "tx", "ty", "tz"])},
                        "rmse_trans_mm": float(np.sqrt((res[:, 3:] ** 2).sum(1).mean()))})
    cv = pd.DataFrame(cv_rows)
    base = float(np.sqrt((Y[:, 3:] ** 2).sum(1).mean()))
    lam = float(cv.loc[cv["rmse_trans_mm"].idxmin(), "lambda"])
    cv["no_correction_trans_mm"] = base
    cv["chosen"] = cv["lambda"] == lam
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    cv.to_csv(ROOT / "results" / "tables" / "bias_correct_cv.csv", index=False)
    print(cv.round(5).to_string())
    print(f"mean-step translation error: {base:.4f} mm/frame uncorrected, "
          f"{cv['rmse_trans_mm'].min():.4f} with ridge lambda={lam} (leave-subjects-out on train)")
    model = Ridge(lam).fit(X, Y)

    # 3. val + test
    for s in sp["val"] + sp["test"]:
        fold_p = [matrix_to_params(load_pred(t, s.key)) for t in tags]
        corrected = [p + model.predict(np.r_[pred_features(p, s.protocol), img[s.key]][None])[0] for p in fold_p]
        save_pred("cf_ens", s.key, params_to_matrix(np.mean(fold_p, 0)))
        save_pred("cf_ens+bc", s.key, params_to_matrix(np.mean(corrected, 0)))
        if args.apply_to:
            p = matrix_to_params(load_pred(args.apply_to, s.key))
            shift = model.predict(np.r_[pred_features(p, s.protocol), img[s.key]][None])[0]
            save_pred(f"{args.apply_to}+bc", s.key, params_to_matrix(p + shift))
            save_pred("oracle_bias_fix", s.key, params_to_matrix(p - p.mean(0) + truth[s.key].mean(0)))
    print("saved cf_ens, cf_ens+bc" + (f", {args.apply_to}+bc, oracle_bias_fix" if args.apply_to else ""))


if __name__ == "__main__":
    main()
