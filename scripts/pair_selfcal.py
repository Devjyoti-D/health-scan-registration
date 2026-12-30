"""Out-and-back self-calibration: correct each sweep's drift with its own return sweep.

In TUS-REC every DtP sweep is followed, without lifting the probe, by the PtD sweep of the same protocol
(the PtD first frame sits within ~0.1 mm / 0.05 deg of the DtP last frame on 480 train pairs). Both passes image
the same tissue, so with correct poses each pass agrees with the volume built from the other. We fit one linear
drift correction per pass (6 + 6 numbers) to maximise that agreement. No tracker, no placement guess.

    python scripts/pair_selfcal.py --split val --tag pair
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
from scipy.linalg import expm  # noqa: E402

from usrec.data import calibration  # noqa: E402
from usrec.experiment import load_pred, results_cache, save_pred, scans_by_split  # noqa: E402
from usrec.geometry import accumulate, global_to_local  # noqa: E402
from usrec.selfcal import SelfCalConfig, Sweep, calibrate_pair  # noqa: E402

FACTOR = 4


def pixel_points(T_scale, h, w, step):
    ys = (np.arange(0, h, step) + 0.5) * FACTOR + 0.5
    xs = (np.arange(0, w, step) + 0.5) * FACTOR + 0.5
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return T_scale @ np.stack([xx.ravel(), yy.ravel(), np.zeros(xx.size), np.ones(xx.size)])


def hat_np(xi):
    w, v = xi[:3], xi[3:]
    M = np.zeros((4, 4))
    M[:3, :3] = [[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]
    M[:3, 3] = v
    return M


def apply_drift(local: np.ndarray, xi: np.ndarray) -> np.ndarray:
    G = accumulate(local)
    a = np.arange(1, len(G) + 1) / len(G)
    L = hat_np(xi)
    return global_to_local(np.stack([expm(ai * L) @ g for ai, g in zip(a, G)]))


def make_sweep(scan, local, pts_pix, frame_step, dev) -> Sweep:
    G = np.concatenate([np.eye(4)[None], accumulate(local)])
    n = len(G)
    idx = np.arange(0, n, frame_step)
    fr = np.asarray(scan.frames())[idx][:, pts_pix[0], pts_pix[1]].reshape(len(idx), -1).astype(np.float32)
    fr = (fr - fr.mean()) / (fr.std() + 1e-6)
    t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
    sw = Sweep(scan.name, t(G[idx]), t(fr), t(idx / (n - 1)))
    sw.end_pose = t(G[-1])
    return sw


def main(a) -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    T_scale, _ = calibration()
    scans = scans_by_split(FACTOR)[a.split]
    if a.subjects:
        scans = [s for s in scans if s.subject in a.subjects]
    d = {(s.subject, s.name): s for s in scans}
    cfg = SelfCalConfig(lr_drift=a.lr, drift_prior=a.prior)
    if a.levels:
        cfg.levels = tuple(tuple(float(x) if i < 2 else int(x) for i, x in enumerate(l.split(","))) for l in a.levels)
    method = f"{a.base}+{a.tag}"
    rows = []
    t0 = time.time()
    for (sub, name), s in sorted(d.items()):
        if not name.endswith("DtP") or (sub, name[:-3] + "PtD") not in d:
            continue
        b = d[(sub, name[:-3] + "PtD")]
        lo, lb = load_pred(a.base, s.key), load_pred(a.base, b.key)
        h, w = np.asarray(s.frames()[:1]).shape[1:]
        pix = (np.arange(0, h, a.pix_step)[:, None], np.arange(0, w, a.pix_step)[None])
        pts = torch.tensor(pixel_points(T_scale, h, w, a.pix_step), dtype=torch.float32, device=dev)
        so, sb = make_sweep(s, lo, pix, a.frame_step, dev), make_sweep(b, lb, pix, a.frame_step, dev)
        hist = calibrate_pair(so, sb, pts, cfg)
        xo, xb = so.drift.double().cpu().numpy(), sb.drift.double().cpu().numpy()
        save_pred(method, s.key, apply_drift(lo, xo))
        save_pred(method, b.key, apply_drift(lb, xb))
        rows += [{"scan": s.key, "subject": sub, "ncc0": hist[0], "ncc1": hist[-1], **{f"xi{k}": v for k, v in enumerate(xo)}},
                 {"scan": b.key, "subject": sub, "ncc0": hist[0], "ncc1": hist[-1], **{f"xi{k}": v for k, v in enumerate(xb)}}]
        print(f"{sub} {name[:-4]}: ncc {hist[0]:.4f} -> {hist[-1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    out = results_cache() / "tables" / f"pairsc_{a.tag}_{a.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--base", default="deep_k4_e30")
    ap.add_argument("--tag", default="pair")
    ap.add_argument("--frame-step", type=int, default=2)
    ap.add_argument("--pix-step", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--prior", type=float, default=0.0)
    ap.add_argument("--levels", nargs="*", help="blur,vox,iters e.g. 4,2,60 2,1,60")
    main(ap.parse_args())
