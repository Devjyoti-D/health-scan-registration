"""Score every saved method on val and test.

    python scripts/evaluate_all.py [method ...] [--workers 8]   # default: every folder in results/cache/preds

Writes results/tables/scan_errors.csv (one row per method x scan) and prints mean errors per split.
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from usrec.experiment import pred_dir, scans_by_split, score_method  # noqa: E402

COLS = ["GPE", "GLE", "LPE", "LLE", "final_drift"]


def _score(job):
    method, scans = job
    return score_method(method, scans)


def main(methods: list[str], workers: int) -> None:
    root = pred_dir("x").parent
    methods = methods or sorted(p.name for p in root.iterdir() if p.is_dir())
    sp = scans_by_split()
    scans = sp["val"] + sp["test"]
    out = ROOT / "results" / "tables" / "scan_errors.csv"
    old = pd.read_csv(out, dtype={"subject": str}) if out.exists() else pd.DataFrame()
    chunks = [(m, scans[k:k + 26]) for m in methods for k in range(0, len(scans), 26)]
    with ProcessPoolExecutor(workers) as ex:
        new = pd.concat(list(ex.map(_score, chunks)), ignore_index=True)
    if len(old):
        old = old[~old["method"].isin(methods)]
    df = pd.concat([old, new], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out, index=False)
    print(df.groupby(["split", "method"])[COLS].mean().round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    main(a.methods, a.workers)
