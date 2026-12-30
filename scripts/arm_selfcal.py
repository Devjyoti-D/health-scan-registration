"""Trackerless cross-sweep self-calibration for all 12 sweeps of one arm.

1. Each DtP sweep and its PtD return form one continuous out-and-back pair, so a pair is one rigid unit.
2. Place every pair relative to the reference pair (Per_L) without a tracker: start from the train-set mean
   placement of that protocol, run a coarse exhaustive search on blurred volumes, refine the best few.
3. Groupwise refinement of every sweep's placement and linear drift correction against the other 11 sweeps.
Only step 3's drift changes the reconstruction. Tracker poses are read only to log placement errors.

    python scripts/arm_selfcal.py --split val --tag arm
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from cross_sweep_selfcal import REF, protocol_placements  # noqa: E402
from pair_selfcal import apply_drift, make_sweep, pixel_points  # noqa: E402
from usrec.data import calibration  # noqa: E402
from usrec.experiment import load_pred, results_cache, save_pred, scans_by_split  # noqa: E402
from usrec.geometry import tracked_to_image  # noqa: E402
from usrec.selfcal import RefVolume, SelfCalConfig, calibrate, refine_placement, search_placement  # noqa: E402

FACTOR = 4


def pair_cloud(so, sb):
    """Points (n, 3) and values of an out-and-back pair in the outgoing sweep's frame-0 coordinates."""
    Pb = so.end_pose[None] @ sb.poses
    return so.poses, Pb


def cloud(poses, frames, pts):
    xyz = (poses @ pts)[:, :3].transpose(1, 2).reshape(-1, 3)
    return xyz, frames.reshape(-1)


def main(a) -> None:
    dev = "cuda"
    T_scale, T_rigid = calibration()
    sp = scans_by_split(FACTOR)
    scans = sp[a.split] if not a.subjects else [s for s in sp[a.split] if s.subject in a.subjects]
    pmean = protocol_placements(sp["train"], T_rigid)
    cfg = SelfCalConfig(rounds=a.rounds, drift_prior=a.prior)
    cfg.levels = ((4.0, 2.0, 40), (2.0, 1.5, 40))
    method = f"{a.base}+{a.tag}"
    groups = {}
    for s in scans:
        groups.setdefault((s.subject, s.name.split("_")[0]), {})[s.name] = s
    log = []
    gen = torch.Generator(device=dev).manual_seed(0)
    for (sub, arm), g in sorted(groups.items()):
        t0 = time.time()
        h, w = np.asarray(next(iter(g.values())).frames()[:1]).shape[1:]
        pix = (np.arange(0, h, a.pix_step)[:, None], np.arange(0, w, a.pix_step)[None])
        pts = torch.tensor(pixel_points(T_scale, h, w, a.pix_step), dtype=torch.float32, device=dev)
        sw = {n: make_sweep(s, load_pred(a.base, s.key), pix, a.frame_step, dev) for n, s in g.items()}
        P0 = {n: tracked_to_image(s.tforms()[:1], T_rigid)[0] for n, s in g.items()}
        ref_name = f"{arm}_{REF}"
        true_place = {n: np.linalg.inv(P0[ref_name]) @ P0[n] for n in g}
        protos = sorted({n[:-4] for n in g})
        ref_proto = ref_name[:-4]
        # reference pair volume
        po, pb = pair_cloud(sw[ref_proto + "_DtP"], sw[ref_proto + "_PtD"])
        xr = torch.cat([cloud(po, sw[ref_proto + "_DtP"].frames, pts)[0], cloud(pb, sw[ref_proto + "_PtD"].frames, pts)[0]])
        vr = torch.cat([sw[ref_proto + "_DtP"].frames.reshape(-1), sw[ref_proto + "_PtD"].frames.reshape(-1)])
        coarse = RefVolume(xr, vr, 3.0, a.search_blur)
        mid = RefVolume(xr, vr, 2.0, 3.0)
        fine = RefVolume(xr, vr, 1.0, 1.5)
        place = {ref_proto: torch.eye(4, device=dev)}
        for p in protos:
            if p == ref_proto:
                continue
            so, sb = sw[p + "_DtP"], sw[p + "_PtD"]
            po, pb = pair_cloud(so, sb)
            x1, v1 = cloud(po, so.frames, pts)
            x2, v2 = cloud(pb, sb.frames, pts)
            x, v = torch.cat([x1, x2]), torch.cat([v1, v2])
            init = torch.tensor(pmean[f"{p}_DtP"], dtype=torch.float32, device=dev)
            if a.init == "oracle":
                init = torch.tensor(true_place[f"{p}_DtP"], dtype=torch.float32, device=dev)
                cands = [(0.0, init)]
            else:
                sel = torch.randperm(len(x), generator=gen, device=dev)[: a.search_pts]
                cands = search_placement(x[sel], v[sel], coarse, init, t_range=a.t_range, t_step=a.t_step,
                                         r_range=a.r_range, r_step=a.r_step, top=a.top)
            sel = torch.randperm(len(x), generator=gen, device=dev)[: 60000]
            best = None
            for _, T in cands:
                s1, T1 = refine_placement(x[sel], v[sel], mid, T, iters=60)
                s2, T2 = refine_placement(x[sel], v[sel], fine, T1, iters=60)
                if best is None or s2 > best[0]:
                    best = (s2, T2)
            place[p] = best[1]
            err = np.linalg.norm(best[1].double().cpu().numpy()[:3, 3] - true_place[f"{p}_DtP"][:3, 3])
            err0 = np.linalg.norm(pmean[f"{p}_DtP"][:3, 3] - true_place[f"{p}_DtP"][:3, 3])
            Mrel = np.linalg.inv(true_place[f"{p}_DtP"]) @ best[1].double().cpu().numpy()
            rot = np.degrees(np.arccos(np.clip((np.trace(Mrel[:3, :3]) - 1) / 2, -1, 1)))
            log.append({"subject": sub, "arm": arm, "proto": p, "ncc": best[0], "init_err_mm": err0,
                        "place_err_mm": err, "place_rot_deg": rot})
        # groupwise refinement of placement + drift for all 12 sweeps
        sweeps = []
        for n, s in sorted(g.items()):
            p, d = n[:-4], n[-3:]
            X = place[p] if d == "DtP" else place[p] @ sw[p + "_DtP"].end_pose
            sw[n].init = X
            sweeps.append(sw[n])
        if not a.no_group:
            calibrate(sweeps, pts, cfg)
        for n, s in g.items():
            xi = sweeps[[q.name for q in sweeps].index(n)].drift
            xi = np.zeros(6) if xi is None else xi.double().cpu().numpy()
            save_pred(method, s.key, apply_drift(load_pred(a.base, s.key), xi))
        lg = pd.DataFrame([r for r in log if r["subject"] == sub and r["arm"] == arm])
        print(f"{sub} {arm}: {time.time() - t0:.0f}s, pair placement error {lg['init_err_mm'].mean():.1f} -> "
              f"{lg['place_err_mm'].mean():.1f} mm, rot {lg['place_rot_deg'].mean():.1f} deg", flush=True)
    out = results_cache() / "tables" / f"armsc_{a.tag}_{a.split}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(log).to_csv(out, index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--subjects", nargs="*")
    ap.add_argument("--base", default="deep_k4_e30")
    ap.add_argument("--tag", default="arm")
    ap.add_argument("--init", choices=["protocol", "oracle"], default="protocol")
    ap.add_argument("--frame-step", type=int, default=4)
    ap.add_argument("--pix-step", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--prior", type=float, default=0.0)
    ap.add_argument("--search-blur", type=float, default=6.0)
    ap.add_argument("--search-pts", type=int, default=4000)
    ap.add_argument("--t-range", type=float, default=48.0)
    ap.add_argument("--t-step", type=float, default=8.0)
    ap.add_argument("--r-range", type=float, default=0.25)
    ap.add_argument("--r-step", type=float, default=0.125)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--no-group", action="store_true")
    main(ap.parse_args())
