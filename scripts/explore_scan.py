"""Phase 1 exploration: one scan, its frames, its tracked trajectory and a 3D reconstruction.

    python scripts/explore_scan.py [scan key, default sub050__LH_Per_L_DtP]

Writes results/figures/01_*.png and results/tables/motion_stats_val.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from usrec import plotstyle  # noqa: E402
from usrec.data import calibration, find_scans  # noqa: E402
from usrec.geometry import (H, W, corner_points, global_transforms, local_transforms,  # noqa: E402
                            matrix_to_params, points_in_reference)
from usrec.metrics import scan_errors  # noqa: E402

FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"


def motion_table(refs, T_scale, T_rigid) -> pd.DataFrame:
    rows = []
    for r in refs:
        s = r.load(frames=False)
        loc = matrix_to_params(local_transforms(s.tforms, T_rigid))
        g = global_transforms(s.tforms, T_rigid)
        zero = scan_errors(g, np.tile(np.eye(4), (len(g), 1, 1)), T_scale, s.landmarks)
        rows.append({"scan": r.key, "subject": r.subject, **r.protocol, "frames": len(s.tforms),
                     "duration_s": len(s.tforms) / 20.0,
                     "rot_deg_per_frame": np.degrees(np.abs(loc[:, :3])).sum(1).mean(),
                     "trans_mm_per_frame": np.linalg.norm(loc[:, 3:], axis=1).mean(),
                     "end_to_end_mm": float(np.linalg.norm(g[-1, :3, 3])),
                     "zero_motion_GPE": zero["GPE"], "zero_motion_GLE": zero.get("GLE", np.nan)})
    return pd.DataFrame(rows)


def main(key: str = "sub050__LH_Per_L_DtP") -> None:
    plotstyle.apply()
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    T_scale, T_rigid = calibration()
    refs = find_scans(splits=("val",))
    ref = next(r for r in refs if r.key == key)
    scan = ref.load()
    fr, n = scan.frames, len(scan.frames)
    g = global_transforms(scan.tforms, T_rigid)
    print(f"{key}: {n} frames ({n / 20:.1f} s), frame size {fr.shape[1:]}, "
          f"pixel {T_scale[0, 0]:.3f} x {T_scale[1, 1]:.3f} mm -> image {W * T_scale[0, 0]:.0f} x {H * T_scale[1, 1]:.0f} mm")

    # 1. a few raw frames
    idx = np.linspace(0, n - 1, 4).astype(int)
    fig, axs = plt.subplots(1, 4, figsize=(12, 2.6))
    ext = [0, W * T_scale[0, 0], H * T_scale[1, 1], 0]
    for a, i in zip(axs, idx):
        a.imshow(fr[i], cmap="gray", extent=ext, aspect="equal")
        a.set_title(f"frame {i}  (t = {i / 20:.1f} s)")
        a.grid(False)
        a.set_xlabel("x (mm)")
    axs[0].set_ylabel("depth (mm)")
    fig.suptitle(f"Raw B-mode frames, {key}", fontweight="bold", y=1.04)
    fig.savefig(FIG / "01_raw_frames.png")
    plt.close(fig)

    # 2. tracked trajectory: image-plane outlines every 25 frames and the path of the image centre
    corners = points_in_reference(g, T_scale, corner_points())   # (n-1, 3, 4) in frame-0 image mm
    centre = points_in_reference(g, T_scale, np.array([[W / 2], [H / 2], [0], [1.0]]))[:, :, 0]
    fig = plt.figure(figsize=(11, 4.6))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    for k in range(0, n - 1, 25):
        c = corners[k][:, [0, 1, 3, 2, 0]]
        ax.plot(c[0], c[2], c[1], color=plotstyle.COLORS["truth"], lw=0.8, alpha=0.6)
    ax.plot(centre[:, 0], centre[:, 2], centre[:, 1], color=plotstyle.COLORS["pred"], lw=2, label="image centre path")
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("sweep (z, mm)")
    ax.set_zlabel("depth (mm)")
    ax.invert_zaxis()
    ax.set_title("Tracked image planes (every 25th frame)")
    ax.legend(loc="upper left")

    # 3. 3D reconstruction: bright pixels of every 3rd frame placed with the tracker poses
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    step = 6
    ys, xs = np.mgrid[1:H + 1:step, 1:W + 1:step]
    pix = np.stack([xs.ravel(), ys.ravel(), np.zeros(xs.size), np.ones(xs.size)]).astype(float)
    P, V = [], []
    for k in range(1, n, 3):
        vals = fr[k, ys.ravel() - 1, xs.ravel() - 1].astype(float)
        keep = vals > np.percentile(vals, 93)
        p = points_in_reference(g[k - 1:k], T_scale, pix[:, keep])[0]
        P.append(p)
        V.append(vals[keep])
    P, V = np.concatenate(P, 1), np.concatenate(V)
    ax.scatter(P[0], P[2], P[1], c=V, cmap="gray", s=0.3, alpha=0.5, linewidths=0)
    ax.set_xlabel("x (mm)")
    ax.set_ylabel("sweep (z, mm)")
    ax.set_zlabel("depth (mm)")
    ax.invert_zaxis()
    ax.set_title("Reconstruction with tracker poses (brightest 7% of pixels)")
    fig.savefig(FIG / "01_trajectory_and_reconstruction.png")
    plt.close(fig)

    # 4. motion statistics over all validation scans
    mt = motion_table(refs, T_scale, T_rigid)
    mt.round(4).to_csv(TAB / "motion_stats_val.csv", index=False)
    by = mt.groupby(["plane", "shape"])[["frames", "rot_deg_per_frame", "trans_mm_per_frame", "end_to_end_mm",
                                         "zero_motion_GPE"]].mean().round(3)
    print(by.to_string())
    print(mt[["frames", "trans_mm_per_frame", "rot_deg_per_frame", "end_to_end_mm", "zero_motion_GPE", "zero_motion_GLE"]]
          .describe().round(3).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
