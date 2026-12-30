"""Run the whole pipeline in order, after download_data.py has fetched the data.

    python scripts/run_all.py [--skip-cache] [--skip-label-efficiency]

Every step skips work that is already on disk where it can (cached frames, trained models with best.pt
for the label-efficiency runs), so the script can be restarted after a crash. Times are on an RTX 4060 laptop.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(*args: str) -> None:
    print(">>", " ".join(args), flush=True)
    subprocess.run([PY, "-u", *args], cwd=ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cache", action="store_true")
    ap.add_argument("--skip-label-efficiency", action="store_true")
    a = ap.parse_args()
    if not a.skip_cache:
        run("scripts/prepare_frames.py", "--workers", "5")             # ds2 cache from the zips, ~25 min
        run("scripts/downscale_cache.py")                               # ds4 cache for the CNN, ~5 min
    run("scripts/explore_scan.py")
    run("scripts/run_baselines.py")                                     # zero / mean / oracle / classic k=2,4, ~25 min
    run("scripts/train_deep.py", "--tag", "deep_k4")                    # 12 epochs, ~13 min
    run("scripts/train_deep.py", "--tag", "deep_k4_e30", "--epochs", "30")             # main model, ~30 min
    run("scripts/train_deep.py", "--tag", "deep_k8_e30", "--K", "8", "--epochs", "30")  # ~40 min
    run("scripts/ensemble.py", "--name", "ens_k4e30_k8e30", "deep_k4_e30", "deep_k8_e30")
    run("scripts/fuse_estimates.py", "--deep", "deep_k4_e30", "--classic", "classic_k4")
    if not a.skip_label_efficiency:
        run("scripts/label_efficiency.py", "--epochs", "12", "--classic-k", "4")      # ~2.5 h
    run("scripts/train_deep.py", "--tag", "seq_l32", "--arch", "seq", "--K", "32", "--batch", "12",
        "--windows", "15000", "--epochs", "20", "--pred-stride", "8")                  # ~1.5 h alone
    run("scripts/train_multigap.py", "--tag", "mg", "--epochs", "20")                  # ~1.5 h alone
    run("scripts/run_posegraph.py", "--name", "mg_chain", "--gaps", "1")
    run("scripts/run_posegraph.py", "--name", "pg_mg", "--gaps", "1", "2", "4", "8", "16", "32", "--beta", "0")
    run("scripts/run_posegraph.py", "--name", "pg_cnn_mg", "--steps", "deep_k4_e30", "--gaps", "4", "8", "16", "32",
        "--beta", "0.5")
    for f in range(5):                                                                 # ~35 min each
        run("scripts/train_deep.py", "--tag", f"cf{f}_k4_e30", "--epochs", "30", "--fold", str(f))
    run("scripts/bias_correct.py")
    for split in ("val", "test"):                                                      # phase 2, ~1 min each
        run("scripts/anchor_length.py", "--split", split)
    run("scripts/evaluate_all.py")
    run("scripts/conformal_drift.py", "--split", "val")                               # ~10 min (train OOF stats)
    run("scripts/conformal_drift.py", "--split", "test")
    run("scripts/pair_selfcal.py", "--split", "val", "--tag", "pair")                  # val only, ~10 min on a GPU
    run("scripts/make_figures.py", "--split", "val")
    run("scripts/make_figures.py", "--split", "test")
    run("scripts/phase2_figures.py")


if __name__ == "__main__":
    main()
