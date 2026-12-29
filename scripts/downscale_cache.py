"""Make a smaller frame cache (default ds4) from the existing ds2 cache, without touching the zips again.

    python scripts/downscale_cache.py [--src 2] [--dst 4] [--workers 6]

Why: the ds2 training frames are ~37 GB. The CNN samples windows at random from all of them, and with
31 GB of RAM the memmap reads went to disk all the time (one epoch took 43 min instead of ~4).
At ds4 (120 x 160) the training frames are ~9 GB and stay in the page cache.
ds4 here = 2 x 2 mean of the uint8 ds2 frames, so it can differ from a direct 4 x 4 mean by one grey level.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.cache import cache_root, downsample, load_index, scan_paths  # noqa: E402


def _one(args):
    s, src, dst = args
    fp, tp = scan_paths(s.subject, s.name, s.split, dst)
    if fp.exists() and tp.exists():
        return 0
    fp.parent.mkdir(parents=True, exist_ok=True)
    small = downsample(np.load(s.frames_path), dst // src)
    tmp = fp.with_suffix(".tmp.npy")
    np.save(tmp, small)
    tmp.replace(fp)
    shutil.copyfile(s.tforms_path, tp)
    return len(small)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=int, default=2)
    ap.add_argument("--dst", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    assert args.dst % args.src == 0
    scans = load_index(args.src)
    with ProcessPoolExecutor(args.workers) as ex:
        for i, _ in enumerate(ex.map(_one, [(s, args.src, args.dst) for s in scans], chunksize=8)):
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(scans)}", flush=True)
    idx = pd.read_csv(cache_root(args.src) / "index.csv", dtype={"subject": str})
    idx.to_csv(cache_root(args.dst) / "index.csv", index=False)
    print(idx.groupby("split").agg(scans=("name", "size"), frames=("frames", "sum")))


if __name__ == "__main__":
    main()
