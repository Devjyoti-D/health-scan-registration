"""Figures and summary tables for the README, from results/tables/scan_errors.csv and the saved predictions.

    python scripts/make_figures.py [--split test]

Run scripts/evaluate_all.py first. Writes results/figures/02_*.png ... and results/tables/summary_<split>.csv.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # no GUI backend: the Tk one crashes when worker processes exit
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from usrec import plotstyle  # noqa: E402
from usrec.data import calibration  # noqa: E402
from usrec.experiment import load_pred, results_cache, scans_by_split  # noqa: E402
from usrec.geometry import H, W, accumulate, corner_points, global_transforms, points_in_reference  # noqa: E402
from usrec.metrics import drift_curve  # noqa: E402

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
C = plotstyle.COLORS

MAIN = "deep_k4_e30"
LABELS = {
    "zero_motion": "zero motion",
    "mean_motion": "mean motion per protocol",
    "classic_k4": "classic (phase corr. + speckle)",
    "oracle_scan_mean": "oracle: scan's true mean step",
    "deep_k4": "CNN, 12 epochs",
    "deep_k4_e30": "CNN, 30 epochs (main)",
    "deep_k8_e30": "CNN, K=8, 30 epochs",
    "ens_k4e30_k8e30": "ensemble of the two 30-epoch CNNs",
    "deep_k4_e30+rts": "CNN + RTS smoother",
    "deep_k4_e30+classic_k4+kf": "CNN + classic, Kalman filter",
    "deep_k4_e30+classic_k4+rts": "CNN + classic, RTS smoother",
    "seq_l32": "pair CNN + transformer, 31 steps",
    "mg_chain": "multi-gap net, gap-1 chain",
    "pg_mg": "multi-gap net + pose graph",
    "pg_cnn_mg": "CNN steps + multi-gap edges, pose graph",
    "cf_ens": "5 cross-fitted CNNs, averaged",
    "cf_ens+bc": "5 cross-fitted CNNs + bias correction",
    "deep_k4_e30+bc": "CNN + bias correction",
    "oracle_bias_fix": "oracle: CNN with the true mean step",
}
METRICS = ["GPE", "GLE", "LPE", "LLE", "final_drift"]


def summary(df: pd.DataFrame, split: str) -> pd.DataFrame:
    d = df[(df["split"] == split) & df["method"].isin(LABELS)]
    s = d.groupby("method")[METRICS].agg(["mean", "median"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["GPE_p90"] = d.groupby("method")["GPE"].quantile(0.9)
    s["GPE_max"] = d.groupby("method")["GPE"].max()
    s["scans"] = d.groupby("method").size()
    s = s.reindex([m for m in LABELS if m in s.index])
    s.insert(0, "label", [LABELS[m] for m in s.index])
    return s


def fig_methods(s: pd.DataFrame, split: str) -> None:
    order = [m for m in ("mean_motion", "classic_k4", "oracle_scan_mean", "seq_l32", "pg_mg", "deep_k4", "deep_k4_e30",
                         "ens_k4e30_k8e30", "cf_ens", "cf_ens+bc") if m in s.index]
    colors = {"mean_motion": C["muted"], "classic_k4": C["alt"], "oracle_scan_mean": C["alt2"], "seq_l32": C["muted"],
              "pg_mg": C["alt2"], "deep_k4": C["truth"], "deep_k4_e30": C["pred"], "ens_k4e30_k8e30": C["truth"],
              "cf_ens": C["truth"], "cf_ens+bc": C["accent"]}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, (col, unit) in zip(axes, [("GPE_mean", "GPE (mm), lower is better"), ("LPE_mean", "LPE (mm), lower is better")]):
        y = np.arange(len(order))[::-1]
        v = s.loc[order, col].values
        bars = ax.barh(y, v, color=[colors[m] for m in order], height=0.62)
        for b, m in zip(bars, order):
            if m == "oracle_scan_mean":
                b.set_hatch("///")
                b.set_edgecolor("white")
        for yi, vi in zip(y, v):
            ax.text(vi, yi, f" {vi:.2f}" if col.startswith("GPE") else f" {vi:.3f}", va="center", fontsize=8.5,
                    color=plotstyle.TEXT)
        ax.set_yticks(y, [LABELS[m] for m in order] if ax is axes[0] else [""] * len(order))
        ax.set_xlabel(unit)
        ax.set_xlim(0, v.max() * 1.22)
        ax.grid(axis="y", visible=False)
    axes[0].set_title(f"Global error vs the first frame ({split} subjects)")
    axes[1].set_title("Local error vs the previous frame")
    fig.savefig(FIG / f"02_method_comparison_{split}.png")
    plt.close(fig)


def fig_trajectories(df: pd.DataFrame, split: str, T_scale, T_rigid, scans: dict) -> None:
    d = df[(df["split"] == split) & (df["method"] == MAIN)].sort_values("GPE")
    picks = [("best", d.iloc[0]), ("median", d.iloc[len(d) // 2]), ("worst", d.iloc[-1])]
    centre = np.array([[W / 2], [H / 2], [0.0], [1.0]])
    corners = corner_points()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, (tag, r) in zip(axes, picks):
        s = scans[r["scan"]]
        gt = global_transforms(s.tforms(), T_rigid)
        runs = [("tracker (truth)", gt, C["truth"], 2.0)]
        for m, col in ((MAIN, C["pred"]), ("classic_k4", C["alt"])):
            p = load_pred(m, s.key)
            if p is not None:
                runs.append((LABELS[m], accumulate(p), col, 1.4))
        for name, g, col, lw in runs:
            c = points_in_reference(g, T_scale, centre)[:, :, 0]
            # x across the image, z = out of the image plane (the sweep direction for most protocols)
            ax.plot(c[:, 0], c[:, 2], color=col, lw=lw, label=name)
            for k in np.linspace(0, len(g) - 1, 6).astype(int):
                q = points_in_reference(g[k:k + 1], T_scale, corners)[0]
                ax.plot(q[0, [0, 1, 3, 2, 0]], q[2, [0, 1, 3, 2, 0]], color=col, lw=0.6, alpha=0.6)
        ax.set_title(f"{tag}: {s.key.replace('__', ' ')}\nCNN GPE {r['GPE']:.1f} mm, end drift {r['final_drift']:.1f} mm",
                     fontsize=9.5)
        ax.set_xlabel("x in first frame (mm)")
        ax.set_aspect("equal", adjustable="datalim")
    axes[0].set_ylabel("z, out of plane (mm)")
    axes[0].legend(loc="best", fontsize=8)
    fig.suptitle("Frame-centre path seen from above, with 6 frame outlines (edge-on lines)", fontsize=10.5, y=1.02)
    fig.savefig(FIG / f"03_trajectories_{split}.png")
    plt.close(fig)


def fig_drift(split: str, T_scale, T_rigid, scan_list) -> None:
    grid = np.linspace(0, 1, 101)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for m, col in (("mean_motion", C["muted"]), ("classic_k4", C["alt"]), (MAIN, C["pred"])):
        curves = []
        for s in scan_list:
            p = load_pred(m, s.key)
            if p is None:
                continue
            dc = drift_curve(global_transforms(s.tforms(), T_rigid), accumulate(p), T_scale, step=16)
            curves.append(np.interp(grid, np.linspace(0, 1, len(dc)), dc))
        cur = np.array(curves)
        med = np.median(cur, 0)
        ax.plot(grid * 100, med, color=col, lw=2, label=LABELS[m])
        ax.fill_between(grid * 100, np.percentile(cur, 25, 0), np.percentile(cur, 75, 0), color=col, alpha=0.15, lw=0)
    ax.set_xlabel("position in the sweep (% of frames)")
    ax.set_ylabel("frame error vs first frame (mm)")
    ax.set_title(f"Drift along the sweep, median and IQR over {len(scan_list)} {split} scans")
    ax.legend(loc="upper left")
    fig.savefig(FIG / f"04_drift_{split}.png")
    plt.close(fig)


def fig_protocol(df: pd.DataFrame, split: str) -> pd.DataFrame:
    d = df[(df["split"] == split) & (df["method"].isin([MAIN, "classic_k4", "mean_motion"]))]
    t = d.groupby(["method", "plane", "shape"])["GPE"].mean().unstack(["plane", "shape"]).reindex([MAIN, "classic_k4", "mean_motion"])
    t = t[[c for c in [("Par", "L"), ("Par", "C"), ("Par", "S"), ("Per", "L"), ("Per", "C"), ("Per", "S")] if c in t.columns]]
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    x = np.arange(t.shape[1])
    wbar = 0.26
    for i, (m, col) in enumerate(((MAIN, C["pred"]), ("classic_k4", C["alt"]), ("mean_motion", C["muted"]))):
        ax.bar(x + (i - 1) * wbar, t.loc[m].values, wbar * 0.92, color=col, label=LABELS[m])
    shape = {"L": "straight", "C": "C-shape", "S": "S-shape"}
    plane = {"Par": "parallel", "Per": "perpendicular"}
    ax.set_xticks(x, [f"{plane[p]}\n{shape[s]}" for p, s in t.columns])
    ax.set_ylabel("mean GPE (mm)")
    ax.set_title(f"Error by scan protocol ({split})")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / f"05_per_protocol_{split}.png")
    plt.close(fig)
    return t


def fig_training() -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for tag, col in (("deep_k4", C["truth"]), ("deep_k4_e30", C["pred"]), ("deep_k8_e30", C["alt2"])):
        f = results_cache() / "models" / tag / "history.csv"
        if not f.exists():
            continue
        shutil.copyfile(f, TAB / f"history_{tag}.csv")
        h = pd.read_csv(f)
        ax.plot(h["epoch"], h["val_GPE"], "-o", ms=3, color=col, label=LABELS[tag])
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("GPE on 24 val scans (mm, log)")
    ax.set_title("Model selection curve (validation subjects only)")
    ax.legend()
    fig.savefig(FIG / "06_training_curves.png")
    plt.close(fig)


def fig_label_efficiency(df: pd.DataFrame, split: str) -> pd.DataFrame | None:
    d = df[(df["split"] == split) & df["method"].str.startswith("le_")]
    if not len(d):
        return None
    d = d.assign(kind=d["method"].str.split("_").str[1], n=d["method"].str.extract(r"_n(\d+)$")[0].astype(int))
    t = d.groupby(["kind", "n"])[["GPE", "LPE"]].mean().reset_index()
    full = df[(df["split"] == split) & (df["method"] == "deep_k4")]["GPE"].mean()
    names = {"sup": "supervised, tracked subjects only", "pseudo": "+ classic pseudo-labels on the rest",
             "ssl": "+ self-supervised frame-gap pretraining"}
    cols = {"sup": C["truth"], "pseudo": C["alt"], "ssl": C["alt2"]}
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for k in ("sup", "pseudo", "ssl"):
        r = t[t["kind"] == k].sort_values("n")
        if len(r):
            ax.plot(r["n"], r["GPE"], "-o", color=cols[k], label=names[k])
    ax.axhline(full, color=C["pred"], ls="--", lw=1.2, label="all 40 subjects tracked (same 12-epoch budget)")
    ax.set_xlabel("subjects with tracker labels")
    ax.set_ylabel("mean GPE (mm)")
    ax.set_xticks(sorted(t["n"].unique().tolist() + [40]))
    ax.set_title(f"How many tracked subjects do we need? ({split})")
    ax.legend(fontsize=8)
    fig.savefig(FIG / f"07_label_efficiency_{split}.png")
    plt.close(fig)
    return t


def fig_safety(df: pd.DataFrame, split: str) -> dict:
    d = df[(df["split"] == split) & (df["method"] == MAIN)].set_index("scan")
    out = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    ax = axes[0]
    ax.scatter(d["length_mm"], d["GPE"], s=14, color=C["pred"], alpha=0.75, edgecolor="white", lw=0.4)
    rho = spearmanr(d["length_mm"], d["GPE"])[0]
    out["spearman_length_vs_GPE"] = rho
    ax.set_xlabel("sweep length, tracker (mm)")
    ax.set_ylabel("CNN GPE (mm)")
    ax.set_title(f"Longer sweeps drift more? Spearman {rho:.2f}")
    f = TAB / "ens_k4e30_k8e30_spread.csv"
    ax = axes[1]
    if f.exists():
        sp = pd.read_csv(f).set_index("scan")
        e = df[(df["split"] == split) & (df["method"] == "ens_k4e30_k8e30")].set_index("scan")
        j = e.join(sp, how="inner")
        rho2 = spearmanr(j["spread_mm"], j["GPE"])[0]
        out["spearman_spread_vs_GPE"] = rho2
        ax.scatter(j["spread_mm"], j["GPE"], s=14, color=C["accent"], alpha=0.75, edgecolor="white", lw=0.4)
        ax.set_xlabel("disagreement of the two CNNs at the last frame (mm)")
        ax.set_ylabel("ensemble GPE (mm)")
        ax.set_title(f"Does model disagreement flag bad scans? Spearman {rho2:.2f}")
    fig.savefig(FIG / f"08_safety_{split}.png")
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- analysis figures (need truth, CPU heavy)

def _budget_one(key):
    from usrec.evaluate import evaluate_scan
    from usrec.geometry import local_transforms, matrix_to_params, params_to_matrix
    T_scale, T_rigid = calibration()
    s = {x.key: x for x in sum(scans_by_split().values(), [])}[key]
    t = matrix_to_params(local_transforms(s.tforms(), T_rigid))
    p = matrix_to_params(load_pred(MAIN, key))
    g = lambda q: evaluate_scan(s.tforms(), params_to_matrix(q), T_scale, T_rigid, step=8)["GPE"]  # noqa: E731
    out = {"scan": key, "as predicted": g(p)}
    for k, n in enumerate(["rz", "ry", "rx", "tx", "ty", "tz"]):
        q = p.copy()
        q[:, k] = t[:, k]
        out[f"true {n}"] = g(q)
    q = p.copy()
    q[:, :3] = t[:, :3]
    out["true rotations"] = g(q)
    q = p.copy()
    q[:, 3:] = t[:, 3:]
    out["true translations"] = g(q)
    out["true mean step (all 6)"] = g(p - p.mean(0) + t.mean(0))
    return out


def fig_error_budget(split: str, scan_list) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex:
        b = pd.DataFrame(list(ex.map(_budget_one, [s.key for s in scan_list], chunksize=4)))
    m = b.drop(columns="scan").mean()
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(m))[::-1]
    col = [C["pred"] if k == "as predicted" else C["accent"] if k.startswith("true mean") else C["muted"] for k in m.index]
    ax.barh(y, m.values, color=col, height=0.62)
    for yi, v in zip(y, m.values):
        ax.text(v, yi, f" {v:.2f}", va="center", fontsize=8.5, color=plotstyle.TEXT)
    ax.set_yticks(y, m.index)
    ax.set_xlim(0, m.max() * 1.18)
    ax.set_xlabel("CNN GPE (mm) after replacing part of the prediction with the truth")
    ax.set_title(f"Where does the error come from? ({split})")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / f"09_error_budget_{split}.png")
    plt.close(fig)
    m.round(3).to_csv(TAB / f"error_budget_{split}.csv", header=["GPE"])
    return m


def _gap_one(key):
    from usrec.geometry import matrix_to_params, params_to_matrix, tracked_to_image
    T_scale, T_rigid = calibration()
    s = {x.key: x for x in sum(scans_by_split().values(), [])}[key]
    pts = T_scale @ np.concatenate([corner_points(), np.array([[320.5], [240.5], [0.0], [1.0]])], 1)
    P = tracked_to_image(s.tforms(), T_rigid)
    G = np.concatenate([np.eye(4)[None], accumulate(load_pred(MAIN, key))])
    rows = []
    f = results_cache() / "edges" / "mg" / f"{key}.npz"
    z = np.load(f) if f.exists() else None
    for g in (1, 2, 4, 8, 16, 32):
        ii = np.arange(0, len(P) - g, max(1, g // 4))
        Tt = np.linalg.inv(P[ii]) @ P[ii + g]
        Tc = np.linalg.inv(G[ii]) @ G[ii + g]
        rows.append({"g": g, "source": "CNN steps chained", "err": float(np.linalg.norm(((Tc - Tt) @ pts)[:, :3], axis=1).mean())})
        if z is not None:
            sel = z["g"] == g
            i0 = z["i"][sel]
            Te = params_to_matrix(z["params"][sel].astype(float))
            Tt = np.linalg.inv(P[i0]) @ P[i0 + g]
            rows.append({"g": g, "source": "multi-gap net, direct edge",
                         "err": float(np.linalg.norm(((Te - Tt) @ pts)[:, :3], axis=1).mean())})
    return rows


def fig_gap_errors(split: str, scan_list) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(8) as ex:
        rows = sum(ex.map(_gap_one, [s.key for s in scan_list], chunksize=4), [])
    t = pd.DataFrame(rows).groupby(["source", "g"])["err"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for src, col in (("CNN steps chained", C["pred"]), ("multi-gap net, direct edge", C["alt2"])):
        if src in t:
            ax.plot(t.index, t[src], "-o", color=col, label=src)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(t.index, [str(g) for g in t.index])
    ax.set_xlabel("span between the two frames (frames, 20 fps)")
    ax.set_ylabel("point error of the relative pose (mm)")
    ax.set_title(f"Long edges vs chaining short steps ({split})")
    ax.legend()
    fig.savefig(FIG / f"10_gap_errors_{split}.png")
    plt.close(fig)
    t.round(4).to_csv(TAB / f"gap_errors_{split}.csv")
    return t


def fig_uncertainty(df: pd.DataFrame, split: str) -> dict:
    f = TAB / "posegraph_pg_mg.csv"
    d = df[(df["split"] == split) & (df["method"] == "pg_mg")].set_index("scan")
    if not f.exists() or not len(d):
        return {}
    j = d.join(pd.read_csv(f).set_index("scan"), how="inner")
    rho = spearmanr(j["sigma_end_pred"], j["final_drift"])[0]
    rho_g = spearmanr(j["sigma_end_pred"], j["GPE"])[0]
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.scatter(j["sigma_end_pred"], j["final_drift"], s=14, color=C["alt2"], alpha=0.75, edgecolor="white", lw=0.4)
    lim = max(j["sigma_end_pred"].max(), j["final_drift"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color=C["muted"], lw=1, ls="--", label="perfectly calibrated")
    ax.set_xlabel("predicted end-point sigma from the edge uncertainties (mm)")
    ax.set_ylabel("actual end-point drift (mm)")
    ax.set_title(f"Learned uncertainty vs real drift ({split})\nSpearman {rho:.2f} (drift), {rho_g:.2f} (GPE)")
    ax.legend(loc="upper left")
    fig.savefig(FIG / f"11_uncertainty_{split}.png")
    plt.close(fig)
    return {"spearman_sigma_vs_drift": rho, "spearman_sigma_vs_GPE": rho_g,
            "mean_sigma_pred": float(j["sigma_end_pred"].mean()), "mean_drift": float(j["final_drift"].mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--skip-analysis", action="store_true", help="skip the error budget and gap-error figures")
    args = ap.parse_args()
    plotstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(TAB / "scan_errors.csv", dtype={"subject": str})
    T_scale, T_rigid = calibration()
    sp = scans_by_split()
    scans = {s.key: s for s in sp["val"] + sp["test"]}

    s = summary(df, args.split)
    s.round(4).to_csv(TAB / f"summary_{args.split}.csv")
    print(s[["label", "GPE_mean", "GLE_mean", "LPE_mean", "LLE_mean", "GPE_median", "GPE_p90", "final_drift_mean"]]
          .round(3).to_string())
    fig_methods(s, args.split)
    fig_trajectories(df, args.split, T_scale, T_rigid, scans)
    fig_drift(args.split, T_scale, T_rigid, sp[args.split])
    t = fig_protocol(df, args.split)
    t.round(3).to_csv(TAB / f"per_protocol_{args.split}.csv")
    print(t.round(2).to_string())
    fig_training()
    le = fig_label_efficiency(df, args.split)
    if le is not None:
        le.round(4).to_csv(TAB / f"label_efficiency_{args.split}.csv", index=False)
        print(le.round(3).to_string())
    print(fig_safety(df, args.split))
    print(fig_uncertainty(df, args.split))
    if not args.skip_analysis:
        print(fig_error_budget(args.split, sp[args.split]).round(2).to_string())
        print(fig_gap_errors(args.split, sp[args.split]).round(3).to_string())


if __name__ == "__main__":
    main()
