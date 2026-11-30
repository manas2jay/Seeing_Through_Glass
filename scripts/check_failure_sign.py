"""Which way are VGGT's worst glass errors? Too close, or pushed to the background?

Re-runs VGGT on the N images with the highest glass AbsRel in per_image.csv and
reports the signed relative error on glass pixels, plus the GT depth of the
surface right around the object (what lies "behind" the glass).

    python -m scripts.check_failure_sign --n 5
"""
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from scripts.eval_cleargrasp import VGGTDepth, discover, read_depth, read_mask
from src.metrics import fit_scale
from src.paths import OUTPUT_ROOT, REPO_ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO_ROOT / "cleargrasp-dataset-test-val"))
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(Path(OUTPUT_ROOT) / "cleargrasp_eval" / "per_image.csv")))
    rows.sort(key=lambda r: -float(r["absrel_glass"]))
    want = {(r["split"], r["subset"], r["id"]) for r in rows[:args.n]}

    model = VGGTDepth()
    for _, split, sub, sid, files in discover(args.root):
        if (split, sub, sid) not in want:
            continue
        gt, mask = read_depth(files["gt"]), read_mask(files["mask"])
        depth, _, _ = model(files["rgb"])
        h, w = gt.shape
        depth = cv2.resize(depth, (w, h))
        valid = np.isfinite(gt) & (gt > 0) & (depth > 0)
        s = fit_scale(depth, gt, ~mask & valid)
        g = mask & valid
        rel = (s * depth[g] - gt[g]) / gt[g]
        ring = (cv2.dilate(mask.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
                & ~mask & valid)
        print(f"{split}/{sub}/{sid}: median signed error on glass {np.median(rel):+.0%} "
              f"(pred farther than GT on {np.mean(rel > 0):.0%} of glass px); "
              f"GT glass {np.median(gt[g]):.3f} m, VGGT glass {np.median(s * depth[g]):.3f} m, "
              f"GT surrounding surface {np.median(gt[ring]):.3f} m")


if __name__ == "__main__":
    main()
