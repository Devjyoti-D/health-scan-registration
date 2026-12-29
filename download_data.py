"""Download the TUS-REC 2024 freehand ultrasound dataset from Zenodo.

Li et al., "TUS-REC2024: A Challenge to Reconstruct 3D Freehand Ultrasound
Without External Tracker" (arXiv:2506.21765). Licence: CC BY-NC-SA 4.0.

The data are NOT redistributed with this repository. This script fetches the
original archives from Zenodo, checks their MD5 sums and unpacks them.

Usage
-----
    python download_data.py                     # validation set only (4.8 GB)
    python download_data.py --parts val 1 2 3   # everything (~89 GB of zips)
    python download_data.py --data-dir D:/tus_rec
    python download_data.py --parts 1 2 --no-extract   # keep the training zips packed (see below)

The training h5 files are stored uncompressed: unpacked, the two training zips need about 174 GB.
``scripts/prepare_frames.py`` can read scans straight out of the zips and cache downsampled frames
instead, which needs about a quarter of that.

The target folder defaults to $USREC_DATA_DIR, or ./data if that is not set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

# part name -> Zenodo record id
RECORDS = {
    "1": 11178509,    # train part 1 (frames + tracking, first half of subjects)
    "2": 11180795,    # train part 2
    "3": 11355500,    # train part 3 (landmarks)
    "val": 12979481,  # validation set (v2.0.0)
}
CHUNK = 1 << 20  # 1 MiB
UA = {"User-Agent": "dataset-downloader"}


def default_data_dir() -> Path:
    return Path(os.environ.get("USREC_DATA_DIR", Path(__file__).parent / "data"))


def list_files(record: int) -> list[dict]:
    req = urllib.request.Request(f"https://zenodo.org/api/records/{record}", headers=UA)
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.load(resp)["files"]


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path, size: int) -> None:
    """Resumable download: a partial file is continued with an HTTP Range request."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    done = tmp.stat().st_size if tmp.exists() else 0
    headers = dict(UA)
    if done:
        headers["Range"] = f"bytes={done}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "ab" if done else "wb") as out:
        if done and resp.status != 206:  # server ignored the range request
            out.seek(0)
            out.truncate()
            done = 0
        last_pct = -1
        while True:
            block = resp.read(CHUNK)
            if not block:
                break
            out.write(block)
            done += len(block)
            pct = int(100 * done / size) if size else 0
            if pct != last_pct and pct % 5 == 0:
                print(f"  {dest.name}: {pct:3d}% ({done / 1e9:.2f} / {size / 1e9:.2f} GB)", flush=True)
                last_pct = pct
    tmp.replace(dest)


def safe_extract(zip_path: Path, target: Path) -> None:
    target = target.resolve()
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            out = (target / member.filename).resolve()
            if target not in out.parents and out != target:
                raise RuntimeError(f"Refusing to extract outside target: {member.filename}")
        zf.extractall(target)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=default_data_dir())
    ap.add_argument("--parts", nargs="+", choices=list(RECORDS), default=["val"])
    ap.add_argument("--keep-zip", action="store_true", help="keep archives after extraction")
    ap.add_argument("--no-extract", action="store_true", help="download and verify the zips but do not unpack them")
    args = ap.parse_args(argv)

    zip_dir = args.data_dir / "zips"
    zip_dir.mkdir(parents=True, exist_ok=True)
    print(f"Data directory: {args.data_dir.resolve()}")

    for part in args.parts:
        raw_dir = args.data_dir / ("val" if part == "val" else "train")
        raw_dir.mkdir(parents=True, exist_ok=True)
        for f in list_files(RECORDS[part]):
            name, size = f["key"], f["size"]
            url = f["links"]["self"]
            md5 = f.get("checksum", "").removeprefix("md5:")
            marker = raw_dir / f".{part}_{name}.done"
            if marker.exists():
                print(f"[skip] {name} (part {part}) already done")
                continue
            dest = (zip_dir if name.endswith(".zip") else raw_dir) / name
            if not (dest.exists() and dest.stat().st_size == size):
                print(f"[get ] {name} ({size / 1e9:.2f} GB)")
                download(url, dest, size)
            if md5:
                got = md5sum(dest)
                if got != md5:
                    print(f"[fail] MD5 mismatch for {name}: {got} != {md5}", file=sys.stderr)
                    dest.unlink()
                    return 1
                print(f"[ ok ] MD5 verified for {name}")
            if name.endswith(".zip") and args.no_extract:
                print(f"[keep ] {name} left packed in {zip_dir}")
            elif name.endswith(".zip"):
                print(f"[unzip] {name}")
                safe_extract(dest, raw_dir)
                if not args.keep_zip:
                    dest.unlink()
            marker.touch()
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
