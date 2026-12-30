"""Split-conformal error bounds for trackerless sweeps.

The learned uncertainty ranks bad scans a bit but is about 2x overconfident. Conformal prediction turns any
"difficulty" score into a bound with a coverage guarantee: if calibration and new scans are exchangeable,
P(error <= bound) >= 1 - alpha.

Calibration set: the out-of-fold predictions of the 5 cross-fitted CNNs on the 960 train scans (40 subjects
none of them saw). New scans: val (for choosing) and test (scored once), predicted by the same fold models,
so calibration and new scans come from the same kind of model and the same kind of unseen person.

Bounds compared (all one-sided, upper):
    const   : error <= q                                 (no information about the scan)
    length  : error <= q * L_pred                        (error grows with the predicted travel distance)
    cqr     : error <= f(x) + q                          (quantile regression on scan features, then conformalised)
    band    : drift(t) <= q * (5 mm + L_pred(t)) for every frame t at once (a bound for the whole sweep)

    python scripts/conformal_drift.py --split val
    python scripts/conformal_drift.py --split test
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
from usrec.evaluate import TRAIN  # noqa: E402
from usrec.experiment import load_pred, results_cache, scans_by_split  # noqa: E402
from usrec.geometry import accumulate, global_transforms, matrix_to_params, pixel_grid  # noqa: E402

FOLDS = 5
ALPHAS = (0.2, 0.1, 0.05)
BAND_FLOOR = 5.0
CACHE = results_cache() / "conformal"


def fold_of(subject: str) -> int:
    return sorted(TRAIN).index(subject) % FOLDS


def scan_stats(job) -> dict:
    method, scan = job
    T_scale, T_rigid = calibration()
    local = load_pred(method, scan.key)
    pts = pixel_grid(step=16)
    gt = global_transforms(scan.tforms(), T_rigid)
    pr = accumulate(local)
    P = lambda G: (G @ (T_scale @ pts))[:, :3]  # noqa: E731
    d = np.sqrt(((P(gt) - P(pr)) ** 2).sum(1)).mean(1)        # mean point error per frame (drift curve)
    c = T_scale @ np.array([320.5, 240.5, 0, 1.0])
    pos = (pr @ c)[:, :3]
    steps = np.linalg.norm(np.diff(np.vstack([c[:3], pos]), axis=0), axis=1)
    path = np.cumsum(steps)                                    # predicted travel along the sweep
    p = matrix_to_params(local)
    return {"method": method, "scan": scan.key, "subject": scan.subject, **scan.protocol, "frames": len(local) + 1,
            "GPE": float(d.mean()), "final_drift": float(d[-1]), "L_pred": float(path[-1]),
            "band_ratio": float((d / (BAND_FLOOR + path)).max()),
            **{f"m{k}": float(v) for k, v in enumerate(p.mean(0))},
            **{f"s{k}": float(v) for k, v in enumerate(p.std(0))}}


def collect(split: str) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"stats_{split}.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"subject": str})
    scans = scans_by_split(4)[split]
    if split == "train":
        jobs = [(f"cf{fold_of(s.subject)}_k4_e30", s) for s in scans]
    else:
        jobs = [(f"cf{k}_k4_e30", s) for k in range(FOLDS) for s in scans] + [("deep_k4_e30", s) for s in scans]
    with ProcessPoolExecutor(8) as ex:
        df = pd.DataFrame(list(ex.map(scan_stats, jobs, chunksize=8)))
    df.to_csv(f, index=False)
    return df


def features(df: pd.DataFrame) -> np.ndarray:
    x = [np.log(df["L_pred"]), np.log(df["frames"]), (df["plane"] == "Per").astype(float),
         (df["shape"] == "C").astype(float), (df["shape"] == "S").astype(float)]
    x += [df[f"m{k}"] for k in range(6)] + [np.log(df[f"s{k}"] + 1e-6) for k in range(6)]
    return np.column_stack(x)


def conformal_q(scores: np.ndarray, alpha: float) -> float:
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])


def fit_bounds(cal: pd.DataFrame, target: str, alpha: float, seed: int = 0):
    """Returns {name: function(df) -> bound}. CQR fits on half the calibration subjects, conformalises on the rest."""
    from sklearn.ensemble import GradientBoostingRegressor

    y = cal[target].to_numpy()
    out = {"const": (lambda q: (lambda d: np.full(len(d), q)))(conformal_q(y, alpha))}
    q_len = conformal_q(y / cal["L_pred"].to_numpy(), alpha)
    out["length"] = lambda d, q=q_len: q * d["L_pred"].to_numpy()
    subs = np.array(sorted(cal["subject"].unique()))
    rng = np.random.default_rng(seed)
    fit_s = set(rng.permutation(subs)[: len(subs) // 2])
    m = cal["subject"].isin(fit_s).to_numpy()
    gbr = GradientBoostingRegressor(loss="quantile", alpha=1 - alpha, n_estimators=200, max_depth=2,
                                    learning_rate=0.05, subsample=0.8, random_state=seed)
    gbr.fit(features(cal[m]), np.log(y[m]))
    r = np.log(y[~m]) - gbr.predict(features(cal[~m]))
    q_cqr = conformal_q(r, alpha)
    out["cqr"] = lambda d, q=q_cqr, g=gbr: np.exp(g.predict(features(d)) + q)
    return out


def evaluate(cal: pd.DataFrame, new: pd.DataFrame, split: str) -> pd.DataFrame:
    rows = []
    for target in ("final_drift", "GPE"):
        for alpha in ALPHAS:
            bounds = fit_bounds(cal, target, alpha)
            for method, d in new.groupby("method"):
                y = d[target].to_numpy()
                for name, f in bounds.items():
                    b = f(d)
                    rho = pd.Series(b).corr(pd.Series(y), method="spearman") if b.std() > 0 else np.nan
                    sub_cov = d.assign(c=y <= b).groupby("subject")["c"].mean()
                    rows.append({"split": split, "method": method, "target": target, "alpha": alpha, "bound": name,
                                 "coverage": float((y <= b).mean()), "sub_cov_min": float(sub_cov.min()),
                                 "mean_bound": float(b.mean()), "median_bound": float(np.median(b)),
                                 "spearman": rho})
    # time-uniform band on the drift curve
    for alpha in ALPHAS:
        q = conformal_q(cal["band_ratio"].to_numpy(), alpha)
        for method, d in new.groupby("method"):
            cov = d["band_ratio"].to_numpy() <= q
            rows.append({"split": split, "method": method, "target": "drift_band", "alpha": alpha, "bound": "band",
                         "coverage": float(cov.mean()),
                         "sub_cov_min": float(d.assign(c=cov).groupby("subject")["c"].mean().min()),
                         "mean_bound": float(q * (BAND_FLOOR + d["L_pred"]).mean()), "median_bound": float(q),
                         "spearman": np.nan})
    return pd.DataFrame(rows)


def main(split: str) -> None:
    cal = collect("train")
    new = collect(split)
    res = evaluate(cal, new, split)
    res["model"] = np.where(res["method"] == "deep_k4_e30", "main", "fold")
    agg = (res.groupby(["model", "target", "alpha", "bound"])
              [["coverage", "sub_cov_min", "mean_bound", "median_bound", "spearman"]].mean().round(3))
    print(f"calibration scans {len(cal)}, new scans {new['scan'].nunique()} ({split})")
    print(agg.to_string())
    out = (ROOT / "results" / "tables" if split == "test" else results_cache() / "tables") / f"conformal_{split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["val", "test"], required=True)
    main(ap.parse_args().split)
