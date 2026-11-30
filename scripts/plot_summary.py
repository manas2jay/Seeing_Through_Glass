"""Dumbbell chart: opaque vs glass AbsRel per ClearGrasp subset.

Reads outputs/cleargrasp_eval/per_image.csv, writes assets/subset_absrel.png.

    python -m scripts.plot_summary
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.paths import OUTPUT_ROOT, REPO_ROOT


def main():
    rows = list(csv.DictReader(open(Path(OUTPUT_ROOT) / "cleargrasp_eval" / "per_image.csv")))
    groups = {}
    for r in rows:
        groups.setdefault(f'{r["split"]}/{r["subset"]}', []).append(r)

    stats = []
    for g, rs in groups.items():
        o = np.mean([float(r["absrel_opaque"]) for r in rs])
        gl = np.mean([float(r["absrel_glass"]) for r in rs])
        stats.append((g, len(rs), o, gl))
    stats.sort(key=lambda s: s[3] / s[2])          # largest glass/opaque ratio on top

    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = np.arange(len(stats))
    for yi, (g, n, o, gl) in zip(y, stats):
        ax.plot([o, gl], [yi, yi], color="#d9a3a0", lw=2.5, zorder=1)
        ax.text(max(o, gl) + 0.003, yi, f"{gl / o:.1f}×", va="center", fontsize=9, color="#444")
    ax.scatter([s[2] for s in stats], y, color="#7c8a99", s=55, zorder=2, label="Opaque pixels")
    ax.scatter([s[3] for s in stats], y, color="#c2362b", s=55, zorder=3, label="Glass pixels")
    ax.set_yticks(y, [f"{g}  (n={n})" for g, n, _, _ in stats], fontsize=9)
    ax.set_xlabel("Mean AbsRel (lower is better)")
    ax.set_xlim(0, 0.115)
    fig.suptitle("VGGT-1B depth error on ClearGrasp: glass vs opaque, per subset", fontsize=11, x=0.01, ha="left")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()

    out = REPO_ROOT / "assets" / "subset_absrel.png"
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
