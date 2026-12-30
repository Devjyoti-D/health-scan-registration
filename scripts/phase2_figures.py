"""Tables and the figure for the anchoring experiment (README section 9).

    python scripts/phase2_figures.py

Reads results/tables/scan_errors.csv (after evaluate_all.py has scored the +len / +end / +pose methods).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from usrec import plotstyle  # noqa: E402

BASE = "deep_k4_e30"
TAB = ROOT / "results" / "tables"
FIG = ROOT / "results" / "figures"


def main() -> None:
    plotstyle.apply()
    df = pd.read_csv(TAB / "scan_errors.csv", dtype={"subject": str})
    keep = [BASE, "oracle_bias_fix"] + [m for m in df["method"].unique() if m.startswith(BASE + "+") and
                                       any(k in m for k in ("+len", "+end", "+pose"))]
    df = df[df["method"].isin(keep)]
    for split in ("val", "test"):
        s = df[df["split"] == split].groupby("method")[["GPE", "GLE", "LPE", "LLE", "final_drift"]].mean()
        s["GPE_par"] = df[(df["split"] == split) & (df["plane"] == "Par")].groupby("method")["GPE"].mean()
        s["GPE_per"] = df[(df["split"] == split) & (df["plane"] == "Per")].groupby("method")["GPE"].mean()
        s.round(3).to_csv(TAB / f"anchoring_{split}.csv")
        print(split, "\n", s.round(2).to_string())

        g = s["GPE"]
        fig, ax = plt.subplots(figsize=(6.2, 3.6))
        c = plotstyle.COLORS
        for kind, col, label in (("len", c["alt2"], "sweep length (1 number)"),
                                 ("end", c["pred"], "end-point position (3 numbers)")):
            pts = sorted((float(m.split("+")[1][len(kind):]), v) for m, v in g.items()
                         if m.startswith(f"{BASE}+{kind}"))
            x, y = zip(*pts)
            ax.plot(x, y, "-o", color=col, lw=2, ms=6, markeredgecolor="white", markeredgewidth=1.5)
            ax.annotate(label, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8.5, color=plotstyle.TEXT)
        for m, txt, col in ((BASE, "no measurement", c["muted"]), (f"{BASE}+pose0", "exact end pose (6 numbers)", c["accent"])):
            ax.axhline(g[m], color=col, lw=1.2, ls="--")
            ax.text(11.2, g[m] - 0.45, f"{txt}: {g[m]:.2f}", fontsize=8, color=plotstyle.TEXT_2)
        ax.set_xlabel("measurement noise (mm, on the length or on each axis of the end point)")
        ax.set_ylabel("mean GPE (mm)")
        ax.set_title(f"One cheap measurement per sweep ({split})", loc="left")
        ax.set_xlim(-0.3, 16.5)
        ax.set_ylim(0, max(g.max(), 8) + 1.5)
        fig.savefig(FIG / f"12_anchoring_{split}.png")
        plt.close(fig)


if __name__ == "__main__":
    main()
