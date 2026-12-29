"""Build the downsampled frame cache (see src/usrec/cache.py).

    python scripts/prepare_frames.py                 # val folders + any finished training zips
    python scripts/prepare_frames.py --factor 2 --workers 6

Scans are read from the unpacked validation folders and straight out of the training zips
(train_part1.zip / train_part2.zip in <data root>/zips), so the ~174 GB of uncompressed training
h5 files never has to exist on disk. Already-cached scans are skipped, so it can be re-run.
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec.cache import cache_root, downsample, scan_paths  # noqa: E402
from usrec.data import data_root, find_scans  # noqa: E402

SCAN_RE = re.compile(r"(?:^|/)(\d{3})/([RL]H_P(?:er|ar)_[LCS]_(?:DtP|PtD))\.h5$")


def _save(frames: np.ndarray, tforms: np.ndarray, subject: str, name: str, split: str, factor: int) -> int:
    fp, tp = scan_paths(subject, name, split, factor)
    fp.parent.mkdir(parents=True, exist_ok=True)
    small = downsample(frames, factor)
    for arr, dest in ((small, fp), (tforms.astype(np.float64), tp)):
        tmp = dest.with_name(dest.name + ".tmp.npy")
        np.save(tmp, arr)
        tmp.replace(dest)
    return len(frames)


def _from_folder(ref, factor: int) -> tuple[str, str, str, int]:
    s = ref.load()
    return ref.subject, ref.name, ref.split, _save(s.frames, s.tforms, ref.subject, ref.name, ref.split, factor)


def _from_zip(zip_path: str, member: str, subject: str, name: str, factor: int) -> tuple[str, str, str, int]:
    with zipfile.ZipFile(zip_path) as zf:
        buf = io.BytesIO(zf.read(member))
    with h5py.File(buf, "r") as f:
        frames, tforms = f["frames"][()], f["tforms"][()]
    return subject, name, "train", _save(frames, tforms, subject, name, "train", factor)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--factor", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    jobs = []
    for ref in find_scans(splits=("val",)):
        fp, tp = scan_paths(ref.subject, ref.name, "val", args.factor)
        if not (fp.exists() and tp.exists()):
            jobs.append(("folder", ref))
    zips = sorted((data_root() / "zips").glob("train_part*.zip"))
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                mm = SCAN_RE.search(m.replace("\\", "/"))
                if not mm:
                    continue
                subj, name = mm.groups()
                fp, tp = scan_paths(subj, name, "train", args.factor)
                if not (fp.exists() and tp.exists()):
                    jobs.append(("zip", (str(z), m, subj, name)))
    print(f"{len(jobs)} scans to cache (zips found: {[z.name for z in zips]})", flush=True)

    done = 0
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_from_folder, j[1], args.factor) if j[0] == "folder"
                else ex.submit(_from_zip, *j[1], args.factor) for j in jobs]
        for f in as_completed(futs):
            subj, name, split, n = f.result()
            done += 1
            if done % 25 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} cached (last: {split} sub{subj} {name}, {n} frames)", flush=True)

    # rebuild the index from whatever is on disk
    rows = []
    croot = cache_root(args.factor)
    for fp in sorted(croot.glob("*/*/*.frames.npy")):
        split, subj, name = fp.parent.parent.name, fp.parent.name, fp.name.removesuffix(".frames.npy")
        n = np.load(fp, mmap_mode="r").shape[0]
        rows.append({"split": split, "subject": subj, "name": name, "frames": n})
    idx = pd.DataFrame(rows)
    idx.to_csv(croot / "index.csv", index=False)
    print(idx.groupby("split").agg(scans=("name", "size"), subjects=("subject", "nunique"), frames=("frames", "sum")))


if __name__ == "__main__":
    main()
