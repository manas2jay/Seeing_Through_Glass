"""Aggregate outputs/cleargrasp_eval/per_image.csv into summary tables.

Image-level metrics are averaged per image (each image weighs the same),
matching how ClearGrasp reports its numbers. numpy + csv only.

    python -m scripts.summarize_cleargrasp
"""
import csv
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

from src.paths import OUTPUT_ROOT

COLS = ["absrel_all", "absrel_opaque", "absrel_glass",
        "delta_opaque", "delta_glass", "glass_d105", "glass_d110",
        "glass_rmse", "glass_mae", "ause_opaque", "ause_glass",
        "conf_mean_opaque", "conf_mean_glass",
        "sensor_missing_glass", "sensor_missing_opaque",
        "sensor_glass_coverage", "sensor_glass_absrel",
        "cleargrasp_glass_absrel", "cleargrasp_glass_d125",
        "cleargrasp_opaque_absrel", "scale", "seconds"]


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def markdown_table(table):
    """README table: per subset, then Real / Synthetic / All."""
    f3 = lambda v: "–" if not np.isfinite(v) else f"{v:.3f}"
    pc = lambda v: "–" if not np.isfinite(v) else f"{100 * v:.0f}%"
    head = ("| Subset | n | AbsRel opaque | AbsRel glass | δ<1.05 glass | δ<1.10 glass "
            "| δ<1.25 glass | AUSE opaque | AUSE glass | Sensor missed (glass) |\n"
            "|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|\n")
    names = {"real": "**Real**", "synthetic": "**Synthetic**", "ALL": "**All**"}
    lines = []
    for t in table:
        g = t["group"]
        if "/" not in g and g not in names:      # skip the split-level rows
            continue
        lines.append(f'| {names.get(g, g)} | {t["n"]} | {f3(t["absrel_opaque"])} | {f3(t["absrel_glass"])} '
                     f'| {f3(t["glass_d105"])} | {f3(t["glass_d110"])} | {f3(t["delta_glass"])} '
                     f'| {f3(t["ause_opaque"])} | {f3(t["ause_glass"])} | {pc(t["sensor_missing_glass"])} |')
    return head + "\n".join(lines) + "\n"


def main():
    d = Path(OUTPUT_ROOT) / "cleargrasp_eval"
    with open(d / "per_image.csv", newline="") as f:
        rows = list({(r["split"], r["subset"], r["id"]): r for r in csv.DictReader(f)}.values())
    for r in rows:
        r["group"] = f'{r["split"]}/{r["subset"]}'
        for c in COLS:
            r[c] = num(r.get(c))

    groups = OrderedDict()
    for key in ("group", "split", "domain"):
        for name in sorted({r[key] for r in rows}):
            groups[name] = [r for r in rows if r[key] == name]
    groups["ALL"] = rows

    table = []
    for name, rs in groups.items():
        line = {"group": name, "n": len(rs)}
        for c in COLS:
            v = np.array([r[c] for r in rs])
            line[c] = float(np.nanmean(v)) if np.isfinite(v).any() else np.nan
        table.append(line)
    with open(d / "summary.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["group", "n"] + COLS)
        wr.writeheader()
        for line in table:
            wr.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in line.items()})

    g = [r for r in rows if np.isfinite(r["absrel_glass"]) and np.isfinite(r["absrel_opaque"])]
    A = lambda c: np.array([r[c] for r in g])
    ag, ao = A("absrel_glass"), A("absrel_opaque")
    rank = sorted(g, key=lambda r: r["absrel_glass"])
    pick = lambda rs: [{"image": f'{r["group"]}/{r["id"]}', "absrel_glass": round(r["absrel_glass"], 4),
                        "absrel_opaque": round(r["absrel_opaque"], 4)} for r in rs]
    facts = {
        "n_images": len(rows),
        "n_with_glass": len(g),
        "glass_worse_than_opaque_frac": float(np.mean(ag > ao)),
        "absrel_ratio_glass_over_opaque_median": float(np.median(ag / ao)),
        "conf_lower_on_glass_frac": float(np.nanmean(A("conf_mean_glass") < A("conf_mean_opaque"))),
        "ause_glass_gt_opaque_frac": float(np.nanmean(A("ause_glass") > A("ause_opaque"))),
        "corr_conf_glass_vs_absrel_glass": float(np.corrcoef(A("conf_mean_glass"), ag)[0, 1]),
        "absrel_glass_median": float(np.median(ag)),
        "absrel_opaque_median": float(np.median(ao)),
        "median_seconds": float(np.nanmedian([r["seconds"] for r in rows])),
        "worst_glass": pick(rank[-5:][::-1]),
        "best_glass": pick(rank[:5]),
    }
    (d / "facts.json").write_text(json.dumps(facts, indent=2))
    (d / "summary.md").write_text(markdown_table(table), encoding="utf-8")

    show =["absrel_opaque", "absrel_glass", "delta_glass", "glass_d105", "glass_d110",
            "ause_opaque", "ause_glass", "sensor_missing_glass", "cleargrasp_glass_absrel"]
    print(f'{"group":52s} {"n":>4s} ' + " ".join(f"{c[:13]:>13s}" for c in show))
    for line in table:
        print(f'{line["group"]:52s} {line["n"]:4d} ' + " ".join(f"{line[c]:13.4f}" for c in show))
    print(json.dumps(facts, indent=2))


if __name__ == "__main__":
    main()
