"""Score every saved method on val and test.

    python scripts/evaluate_all.py [method ...]      # default: every folder in results/cache/preds

Writes results/tables/scan_errors.csv (one row per method x scan) and prints mean errors per split.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from usrec.experiment import pred_dir, scans_by_split, score_method  # noqa: E402

COLS = ["GPE", "GLE", "LPE", "LLE", "final_drift"]


def main(methods: list[str]) -> None:
    root = pred_dir("x").parent
    methods = methods or sorted(p.name for p in root.iterdir() if p.is_dir())
    sp = scans_by_split()
    scans = sp["val"] + sp["test"]
    out = ROOT / "results" / "tables" / "scan_errors.csv"
    old = pd.read_csv(out) if out.exists() else pd.DataFrame()
    new = pd.concat([score_method(m, scans) for m in methods], ignore_index=True)
    if len(old):
        old = old[~old["method"].isin(methods)]
    df = pd.concat([old, new], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out, index=False)
    print(df.groupby(["split", "method"])[COLS].mean().round(3).to_string())


if __name__ == "__main__":
    main(sys.argv[1:])
