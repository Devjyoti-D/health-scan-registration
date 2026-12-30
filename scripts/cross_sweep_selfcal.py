"""Run cross-sweep self-calibration on every arm of every subject in a split.

    python scripts/cross_sweep_selfcal.py --split val --init protocol --tag xs        # realistic: no tracker at all
    python scripts/cross_sweep_selfcal.py --split val --init oracle --tag xs_or       # upper bound: true placements
    python scripts/cross_sweep_selfcal.py --split val --poses gt --perturb 0.03 ...   # sanity: recover a known drift

Placement init "protocol" is the average start pose of each protocol relative to the reference protocol over the
40 train subjects, so it uses only training data. "oracle" takes it from the tracker (not usable in practice).
Corrected predictions are saved as <base>+<tag>.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from usrec.data import calibration  # noqa: E402
from usrec.experiment import load_pred, results_cache, save_pred, scans_by_split  # noqa: E402
from usrec.geometry import accumulate, global_to_local, global_transforms, tracked_to_image  # noqa: E402
from usrec.selfcal import SelfCalConfig, Sweep, calibrate, corrected_globals  # noqa: E402

FACTOR = 4
REF = "Per_L_DtP"


def pixel_points(T_scale, h, w, step):
    ys = (np.arange(0, h, step) + 0.5) * FACTOR + 0.5
    xs = (np.arange(0, w, step) + 0.5) * FACTOR + 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return T_scale @ np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size), np.ones(xx.size)])


def mean_pose(Ts: list[np.ndarray]) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.mean([T[:3, :3] for T in Ts], 0))
    R = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = R, np.mean([T[:3, 3] for T in Ts], 0)
    return out


def protocol_placements(train, T_rigid) -> dict:
    """Mean relative start pose inv(P_ref[0]) @ P_k[0] per (arm, protocol) over the train subjects."""
    by_sub = {}
    for s in train:
        by_sub.setdefault(s.subject, {})[s.name] = tracked_to_image(s.tforms()[:1], T_rigid)[0]
    acc = {}
    for d in by_sub.values():
        for name, P in d.items():
            arm, rest = name.split("_", 1)
            ref = d.get(f"{arm}_{REF}")
            if ref is not None:
                acc.setdefault(name, []).append(np.linalg.inv(ref) @ P)
    return {k: mean_pose(v) for k, v in acc.items()}


def drift_matrix(e: float, n: int, rng) -> np.ndarray:
    """A known random linear drift for the sanity check: up to e of the sweep's travel, random direction."""
    return rng.standard_normal(6) * np.r_[[0.01] * 3, [e * 50] * 3]


def main(a) -> None:
    from scipy.linalg import expm

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T_scale, T_rigid = calibration()
    sp = scans_by_split(FACTOR)
    scans = sp[a.split] if not a.subjects else [s for s in sp[a.split] if s.subject in a.subjects]
    place_mean = protocol_placements(sp["train"], T_rigid) if a.init == "protocol" else None
    rng = np.random.default_rng(0)
    cfg = SelfCalConfig(rounds=a.rounds, opt_place=True, opt_drift=not a.no_drift, drift_prior=a.prior)
    if a.fast:
        cfg.levels = ((4.0, 2.0, 40), (2.0, 1.5, 40))
    groups = {}
    for s in scans:
        groups.setdefault((s.subject, s.name.split("_")[0]), []).append(s)
    log_rows = []
    method = f"{a.base}+{a.tag}"
    for (sub, arm), group in sorted(groups.items()):
        t0 = time.time()
        frames0 = np.asarray(group[0].frames())
        h, w = frames0.shape[1:]
        pts_np = pixel_points(T_scale, h, w, a.pix_step)
        pts = torch.tensor(pts_np, dtype=torch.float32, device=dev)
        pix = (np.arange(0, h, a.pix_step)[:, None], np.arange(0, w, a.pix_step)[None])
        ref_P = None
        for s in group:
            if s.name == f"{arm}_{REF}":
                ref_P = tracked_to_image(s.tforms()[:1], T_rigid)[0]
        sweeps, truth = [], {}
        for s in group:
            gt = global_transforms(s.tforms(), T_rigid)
            if a.poses == "gt":
                G = gt.copy()
                if a.perturb > 0:
                    xi = drift_matrix(a.perturb, len(G), rng)
                    al = np.arange(1, len(G) + 1) / len(G)
                    G = np.stack([expm(ai * _hat(xi)) @ g for ai, g in zip(al, G)])
            else:
                loc = load_pred(a.base, s.key)
                G = accumulate(loc)
            G = np.concatenate([np.eye(4)[None], G])[:: a.frame_step]
            fr = np.asarray(s.frames())[:: a.frame_step][:, pix[0], pix[1]].reshape(len(G), -1).astype(np.float32)
            fr = (fr - fr.mean()) / (fr.std() + 1e-6)
            n_all = len(gt) + 1
            alpha = np.arange(0, n_all, a.frame_step)[: len(G)] / (n_all - 1)
            P0 = tracked_to_image(s.tforms()[:1], T_rigid)[0]
            if a.init == "oracle":
                init = np.linalg.inv(ref_P) @ P0
            else:
                init = place_mean.get(s.name, np.eye(4))
            sw = Sweep(s.name, torch.tensor(G, dtype=torch.float32, device=dev),
                       torch.tensor(fr, device=dev), torch.tensor(alpha, dtype=torch.float32, device=dev))
            sw.init = torch.tensor(init, dtype=torch.float32, device=dev)
            sweeps.append(sw)
            truth[s.name] = (s, np.linalg.inv(ref_P) @ P0)
        hist = calibrate(sweeps, pts, cfg)
        for sw in sweeps:
            s, true_place = truth[sw.name]
            n_all = len(s.tforms())
            # apply the fitted drift to the full-rate prediction
            loc = load_pred(a.base, s.key) if a.poses == "pred" else None
            if loc is None:
                continue
            G = accumulate(loc)
            al = np.arange(1, len(G) + 1) / (n_all - 1)
            xi = sw.drift.double().cpu().numpy()
            Gc = np.stack([expm(ai * _hat(xi)) @ g for ai, g in zip(al, G)])
            save_pred(method, s.key, global_to_local(Gc))
            est_place = (sw.init.double() @ torch.linalg.matrix_exp(_hat_t(sw.place.double()))).cpu().numpy()
            log_rows.append({"subject": sub, "scan": s.key, "drift": xi.round(5).tolist(),
                             "place_err_mm": float(np.linalg.norm(est_place[:3, 3] - true_place[:3, 3])),
                             "init_err_mm": float(np.linalg.norm(sw.init.double().cpu().numpy()[:3, 3] - true_place[:3, 3]))})
        gains = pd.DataFrame(hist).groupby("sweep")[["ncc0", "ncc1"]].agg(["first", "last"])
        print(f"{sub} {arm}: {len(group)} sweeps, {time.time() - t0:.0f}s, "
              f"ncc {gains[('ncc0', 'first')].mean():.4f} -> {gains[('ncc1', 'last')].mean():.4f}", flush=True)
    if log_rows:
        out = results_cache() / "tables" / f"selfcal_{a.tag}_{a.split}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(log_rows)
        df.to_csv(out, index=False)
        print(f"placement error init {df['init_err_mm'].mean():.1f} mm -> fitted {df['place_err_mm'].mean():.1f} mm")


def _hat(xi):
    w, v = xi[:3], xi[3:]
    M = np.zeros((4, 4))
    M[:3, :3] = [[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]
    M[:3, 3] = v
    return M


def _hat_t(xi):
    from usrec.selfcal import hat
    return hat(xi)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--base", default="deep_k4_e30")
    ap.add_argument("--tag", default="xs")
    ap.add_argument("--init", choices=["protocol", "oracle"], default="protocol")
    ap.add_argument("--poses", choices=["pred", "gt"], default="pred")
    ap.add_argument("--perturb", type=float, default=0.0)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--frame-step", type=int, default=4)
    ap.add_argument("--pix-step", type=int, default=2)
    ap.add_argument("--prior", type=float, default=0.0)
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--fast", action="store_true")
    main(ap.parse_args())
