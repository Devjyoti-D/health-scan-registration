"""Solve the pose graph for every val/test scan from saved multi-gap edges (and optionally another model's steps).

    python scripts/run_posegraph.py --edges mg --gaps 1 2 4 8 16 32 --beta 0 --name pg_mg
    python scripts/run_posegraph.py --edges mg --gaps 4 8 16 32 --steps deep_k4_e30 --beta 0 --name pg_mg_cnn

sigma of an edge = sqrt(2) * b * g**beta, with b the network's Laplace scale. Only the ratio between edges
matters to the solution, so beta (how much to distrust long gaps relative to short ones) is the one
free knob; it is picked on the validation subjects. --steps adds a frame-to-frame source (any saved method)
as gap-1 edges with sigma = its residual std on val. --split val only solves val (for tuning).
Also writes results/tables/posegraph_<name>.csv with the per-scan cost and the predicted end-point sigma.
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
from usrec.experiment import load_pred, results_cache, save_pred, scans_by_split  # noqa: E402
from usrec.geometry import local_transforms, matrix_to_params, params_to_matrix  # noqa: E402
from usrec.posegraph import Edges, chain_sigma, solve  # noqa: E402


def load_edges(tag: str, key: str, gaps, beta: float) -> Edges:
    z = np.load(results_cache() / "edges" / tag / f"{key}.npz")
    keep = np.isin(z["g"], gaps)
    g = z["g"][keep]
    sig = np.sqrt(2.0) * z["b"][keep].astype(float) * (g.astype(float) ** beta)[:, None]
    return Edges(z["i"][keep], z["i"][keep] + g, params_to_matrix(z["params"][keep].astype(float)), sig)


def step_sigma(method: str, val_scans, T_rigid) -> np.ndarray:
    r = np.concatenate([matrix_to_params(load_pred(method, s.key)) - matrix_to_params(local_transforms(s.tforms(), T_rigid))
                        for s in val_scans])
    return r.std(0)


def _one(job):
    import torch
    torch.set_num_threads(1)
    key, n, args, ssig = job
    parts = [load_edges(args.edges, key, args.gaps, args.beta)]
    if args.steps:
        steps = load_pred(args.steps, key)
        parts.append(Edges.from_steps(steps, ssig * args.step_scale))
        init = steps
    else:
        e1 = load_edges(args.edges, key, [1], 0.0)
        order = np.argsort(e1.i)
        init = np.tile(np.eye(4), (n - 1, 1, 1))
        init[e1.i[order]] = e1.T[order]
    e = Edges.concat(parts)
    out, info = solve(e, init, iters=args.iters, huber=args.huber, return_info=True)
    big = max(g for g in args.gaps)
    return key, out, {**info, "sigma_end_pred": chain_sigma(e, n, big)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="mg")
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--beta", type=float, default=0.0)
    ap.add_argument("--steps", default=None, help="saved method whose frame-to-frame steps are added as gap-1 edges")
    ap.add_argument("--step-scale", type=float, default=1.0)
    ap.add_argument("--huber", type=float, default=None)
    ap.add_argument("--iters", type=int, default=80)
    ap.add_argument("--split", default="all", choices=["all", "val"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", required=True)
    args = ap.parse_args()

    _, T_rigid = calibration()
    sp = scans_by_split()
    scans = sp["val"] + (sp["test"] if args.split == "all" else [])
    ssig = step_sigma(args.steps, sp["val"], T_rigid) if args.steps else None
    jobs = [(s.key, len(s.tforms()), args, ssig) for s in scans]
    rows = []
    with ProcessPoolExecutor(args.workers) as ex:
        for key, out, info in ex.map(_one, jobs, chunksize=2):
            save_pred(args.name, key, out)
            rows.append({"scan": key, **info})
    # tuning runs (val only) stay in the cache, final runs go to results/tables
    tdir = ROOT / "results" / "tables" if args.split == "all" else results_cache() / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(tdir / f"posegraph_{args.name}.csv", index=False)
    print(f"{args.name}: solved {len(rows)} scans")


if __name__ == "__main__":
    main()
