"""Train the multi-gap edge network and save its edges (with uncertainties) for every val and test scan.

    python scripts/train_multigap.py --tag mg [--epochs 20] [--edges 40000]
    python scripts/train_multigap.py --tag mg --predict-only

Edges go to results/cache/edges/<tag>/<scan key>.npz (i, g, params, b). The pose graph is solved
separately (scripts/run_posegraph.py) so its settings can be tuned on val without re-running the network.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.data import calibration  # noqa: E402
from usrec.experiment import results_cache, scans_by_split  # noqa: E402
from usrec.multigap import GapConfig, build_multigap_model, predict_edges, train_multigap  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="mg")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--edges", type=int, default=40000, help="training edges per epoch")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--nll", type=float, default=0.1, help="weight of the Laplace NLL term")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--factor", type=int, default=4)
    ap.add_argument("--predict-only", action="store_true")
    args = ap.parse_args()

    import torch
    T_scale, T_rigid = calibration()
    sp = scans_by_split(args.factor)
    cfg = GapConfig(epochs=args.epochs, edges_per_epoch=args.edges, batch=args.batch, lr=args.lr,
                    nll_weight=args.nll, workers=args.workers)
    out = results_cache() / "models" / args.tag
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{args.tag}: {len(sp['train'])} training scans, gaps {cfg.gaps}, {dev}", flush=True)
    if not args.predict_only:
        _, hist = train_multigap(sp["train"], sp["val"][::3], T_scale, T_rigid, cfg, out)
        pd.DataFrame(hist).to_csv(out / "history.csv", index=False)
        (out / "config.json").write_text(json.dumps(vars(args), indent=1))

    st = np.load(out / "gap_stats.npz")
    net = build_multigap_model(cfg.width, len(cfg.gaps)).to(dev)
    net.load_state_dict(torch.load(out / "best.pt", map_location=dev))
    edir = results_cache() / "edges" / args.tag
    edir.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(sp["val"] + sp["test"]):
        i, g, p, b = predict_edges(net, s, st["mu"], st["sd"], tuple(st["gaps"].tolist()), dev)
        np.savez(edir / f"{s.key}.npz", i=i, g=g, params=p.astype(np.float32), b=b.astype(np.float32))
        if (k + 1) % 50 == 0:
            print(f"  edges for {k + 1} scans", flush=True)
    print("edges saved", flush=True)


if __name__ == "__main__":
    main()
