"""Average the motion parameters of several saved methods into one prediction.

    python scripts/ensemble.py --name ens_k4e30_k8e30 deep_k4_e30 deep_k8_e30

Also writes results/tables/<name>_spread.csv: per scan, how far apart the members' final frame positions are.
On val that spread did not rank the bad scans (Spearman ~0), so it is reported, not used as a safety flag.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.experiment import load_pred, save_pred, scans_by_split  # noqa: E402
from usrec.geometry import accumulate, matrix_to_params, params_to_matrix  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("methods", nargs="+")
    args = ap.parse_args()
    sp = scans_by_split()
    rows = []
    for s in sp["val"] + sp["test"]:
        P = [matrix_to_params(load_pred(m, s.key)) for m in args.methods]
        save_pred(args.name, s.key, params_to_matrix(np.mean(P, 0)))
        ends = np.array([accumulate(params_to_matrix(p))[-1, :3, 3] for p in P])
        rows.append({"scan": s.key, "spread_mm": float(np.linalg.norm(ends - ends.mean(0), axis=1).mean())})
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / f"{args.name}_spread.csv", index=False)
    print(f"{args.name}: saved {len(rows)} scans from {args.methods}")


if __name__ == "__main__":
    main()
