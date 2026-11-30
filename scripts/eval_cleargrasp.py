"""Evaluate VGGT monocular depth on the full ClearGrasp test/val release.

Covers every split in cleargrasp-dataset-test-val:
  real-test/d415, real-test/d435, real-val/d435        (real, with raw sensor depth)
  synthetic-test/<object>, synthetic-val/<object>      (rendered, perfect GT)

Per image: scale is fitted on OPAQUE pixels only (src.metrics.evaluate), then
metrics are reported for all / opaque / glass pixels, plus AUSE of VGGT's
confidence, ClearGrasp-paper thresholds (delta 1.05 / 1.10 / 1.25), RMSE, MAE,
raw-sensor failure rates (real only) and, where present, ClearGrasp's own
output depth (real-test/d415 ships `*-output-depth.exr`) as a baseline.

The model is loaded once. Results are appended to outputs/cleargrasp_eval/
per_image.csv as they are produced, so an interrupted run resumes where it
stopped.

Usage (from the repo root, .venv active):
    python -m scripts.eval_cleargrasp
    python -m scripts.eval_cleargrasp --root D:/datasets/cleargrasp-dataset-test-val --limit 5
"""
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"   # must be set before importing cv2

import argparse
import csv
import time
import warnings
from pathlib import Path

import cv2
import numpy as np

from src.metrics import evaluate
from src.paths import OUTPUT_ROOT, REPO_ROOT

EXR = cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR


# ---------------------------------------------------------------- discovery
def discover(root):
    """Yield (domain, split, subset, sample_id, files-dict) for every sample."""
    root = Path(root)
    for split in ("real-test", "real-val"):
        for cam_dir in sorted((root / split).glob("*")):
            for rgb in sorted(cam_dir.glob("*-transparent-rgb-img.jpg")):
                sid = rgb.name.split("-")[0]
                p = lambda s: cam_dir / f"{sid}-{s}"
                yield "real", split, cam_dir.name, sid, dict(
                    rgb=rgb, gt=p("opaque-depth-img.exr"), mask=p("mask.png"),
                    raw=p("transparent-depth-img.exr"), cg=p("output-depth.exr"))
    for split in ("synthetic-test", "synthetic-val"):
        for obj in sorted((root / split).glob("*")):
            for rgb in sorted((obj / "rgb-imgs").glob("*-rgb.jpg")):
                sid = rgb.name.split("-")[0]
                yield "synthetic", split, obj.name, sid, dict(
                    rgb=rgb,
                    gt=obj / "depth-imgs-rectified" / f"{sid}-depth-rectified.exr",
                    mask=obj / "segmentation-masks" / f"{sid}-segmentation-mask.png")


def read_depth(path):
    if path is None or not Path(path).exists():
        return None
    d = cv2.imread(str(path), EXR)
    if d is None:
        return None
    return (d[..., 0] if d.ndim == 3 else d).astype(np.float64)


def read_mask(path):
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    return (m[..., 0] if m.ndim == 3 else m) > 0


# ---------------------------------------------------------------- model
class VGGTDepth:
    def __init__(self):
        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.load_fn import load_and_preprocess_images
        self.torch, self.load = torch, load_and_preprocess_images
        self.dtype = (torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8
                      else torch.float16)
        self.model = VGGT.from_pretrained("facebook/VGGT-1B").to("cuda").eval()

    def __call__(self, rgb_path):
        torch = self.torch
        images = self.load([str(rgb_path)]).to("cuda")
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=self.dtype):
            pred = self.model(images)
        depth = pred["depth"][0, 0, :, :, 0].float().cpu().numpy()
        conf = pred["depth_conf"][0, 0].float().cpu().numpy()
        return depth, conf, tuple(images.shape[-2:])


# ---------------------------------------------------------------- metrics
def extra_metrics(pred, gt, mask, prefix):
    """ClearGrasp-paper style metrics on an already-scaled prediction."""
    out = {}
    if mask.sum() == 0:
        return out
    p, g = pred[mask], gt[mask]
    ratio = np.maximum(p / g, g / p)
    out[f"{prefix}rmse"] = float(np.sqrt(np.mean((p - g) ** 2)))
    out[f"{prefix}mae"] = float(np.mean(np.abs(p - g)))
    out[f"{prefix}d105"] = float(np.mean(ratio < 1.05))
    out[f"{prefix}d110"] = float(np.mean(ratio < 1.10))
    return out


def baseline_metrics(pred, gt, mask, prefix):
    """Metric-scale baseline (no scale fit): absrel + delta1.25 + coverage."""
    has = mask & np.isfinite(pred) & (pred > 0)
    out = {f"{prefix}coverage": float(has.sum() / max(mask.sum(), 1))}
    if has.sum():
        p, g = pred[has], gt[has]
        out[f"{prefix}absrel"] = float(np.mean(np.abs(p - g) / g))
        out[f"{prefix}d125"] = float(np.mean(np.maximum(p / g, g / p) < 1.25))
    return out


def score(depth, conf, files, n_steps):
    gt = read_depth(files["gt"])
    is_glass = read_mask(files["mask"])
    if gt is None or is_glass is None:
        raise FileNotFoundError("missing GT depth or mask")
    h, w = gt.shape
    if is_glass.shape != gt.shape:
        is_glass = cv2.resize(is_glass.astype(np.uint8), (w, h),
                              interpolation=cv2.INTER_NEAREST) > 0
    depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
    conf = cv2.resize(conf, (w, h), interpolation=cv2.INTER_LINEAR)

    valid = np.isfinite(gt) & (gt > 0) & np.isfinite(depth) & (depth > 0)
    row = {"width": w, "height": h,
           "glass_frac": float(is_glass.mean()),
           "glass_valid_px": int((is_glass & valid).sum()),
           "opaque_valid_px": int((~is_glass & valid).sum())}
    if row["opaque_valid_px"] == 0:
        raise ValueError("no valid opaque pixels to fit scale")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # empty glass split -> nan
        row.update(evaluate(depth, gt, conf, is_glass, n_steps=n_steps))
    pred_s = row["scale"] * depth
    for name, m in [("all", valid), ("opaque", ~is_glass & valid), ("glass", is_glass & valid)]:
        row.update(extra_metrics(pred_s, gt, m, f"{name}_"))
    row["conf_mean_glass"] = float(conf[is_glass].mean()) if is_glass.any() else np.nan
    row["conf_mean_opaque"] = float(conf[~is_glass].mean())

    has_gt = np.isfinite(gt) & (gt > 0)
    raw = read_depth(files.get("raw"))
    if raw is not None:
        no_reading = ~np.isfinite(raw) | (raw <= 0)
        g, o = is_glass & has_gt, ~is_glass & has_gt
        row["sensor_missing_glass"] = float(no_reading[g].mean()) if g.any() else np.nan
        row["sensor_missing_opaque"] = float(no_reading[o].mean()) if o.any() else np.nan
        row.update(baseline_metrics(raw, gt, g, "sensor_glass_"))
    cg = read_depth(files.get("cg"))
    if cg is not None:
        if cg.shape != gt.shape:
            cg = cv2.resize(cg, (w, h), interpolation=cv2.INTER_NEAREST)
        row.update(baseline_metrics(cg, gt, is_glass & has_gt, "cleargrasp_glass_"))
        row.update(baseline_metrics(cg, gt, ~is_glass & has_gt, "cleargrasp_opaque_"))
    return row


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(REPO_ROOT / "cleargrasp-dataset-test-val"))
    ap.add_argument("--out", default=str(OUTPUT_ROOT / "cleargrasp_eval"))
    ap.add_argument("--steps", type=int, default=50, help="sparsification steps")
    ap.add_argument("--limit", type=int, default=0, help="stop after N new samples (smoke test)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, err_path = out / "per_image.csv", out / "errors.csv"

    samples = list(discover(args.root))
    done = set()
    if csv_path.exists():
        with open(csv_path, newline="") as f:
            done = {(r["split"], r["subset"], r["id"]) for r in csv.DictReader(f)}
    todo = [s for s in samples if (s[1], s[2], s[3]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(samples)} samples found, {len(done)} already done, {len(todo)} to run")
    if not todo:
        return

    model = VGGTDepth()
    rows_buffer, fieldnames = [], None
    if csv_path.exists() and done:
        with open(csv_path, newline="") as f:
            fieldnames = csv.DictReader(f).fieldnames

    t0 = time.time()
    for i, (domain, split, subset, sid, files) in enumerate(todo, 1):
        key = dict(domain=domain, split=split, subset=subset, id=sid)
        try:
            ts = time.time()
            depth, conf, vggt_hw = model(files["rgb"])
            row = {**key, **score(depth, conf, files, args.steps),
                   "vggt_h": vggt_hw[0], "vggt_w": vggt_hw[1],
                   "seconds": round(time.time() - ts, 3)}
        except Exception as e:                      # keep going, log the failure
            new = not err_path.exists()
            with open(err_path, "a", newline="") as f:
                wr = csv.writer(f)
                if new:
                    wr.writerow(["domain", "split", "subset", "id", "error"])
                wr.writerow([domain, split, subset, sid, f"{type(e).__name__}: {e}"])
            print(f"[{i}/{len(todo)}] {split}/{subset}/{sid} FAILED: {e}")
            continue

        rows_buffer.append(row)
        if fieldnames is None:
            # union of keys over the first real + synthetic rows is not known
            # up front, so use a fixed superset ordering
            fieldnames = FIELDS
        if len(rows_buffer) >= 10 or i == len(todo):
            new = not csv_path.exists()
            with open(csv_path, "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                if new:
                    wr.writeheader()
                wr.writerows(rows_buffer)
            rows_buffer = []
        if i % 25 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"[{i}/{len(todo)}] {split}/{subset}/{sid}  "
                  f"glass absrel {row.get('absrel_glass', float('nan')):.3f}  "
                  f"{el / i:.2f}s/img, ETA {(len(todo) - i) * el / i / 60:.1f} min", flush=True)
    if rows_buffer:
        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore").writerows(rows_buffer)
    print(f"done -> {csv_path}")


FIELDS = [
    "domain", "split", "subset", "id", "width", "height", "vggt_h", "vggt_w",
    "glass_frac", "glass_valid_px", "opaque_valid_px", "scale",
    "absrel_all", "delta_all", "absrel_opaque", "delta_opaque", "absrel_glass", "delta_glass",
    "ause_opaque", "ause_glass",
    "all_rmse", "all_mae", "all_d105", "all_d110",
    "opaque_rmse", "opaque_mae", "opaque_d105", "opaque_d110",
    "glass_rmse", "glass_mae", "glass_d105", "glass_d110",
    "conf_mean_glass", "conf_mean_opaque",
    "sensor_missing_glass", "sensor_missing_opaque",
    "sensor_glass_coverage", "sensor_glass_absrel", "sensor_glass_d125",
    "cleargrasp_glass_coverage", "cleargrasp_glass_absrel", "cleargrasp_glass_d125",
    "cleargrasp_opaque_coverage", "cleargrasp_opaque_absrel", "cleargrasp_opaque_d125",
    "seconds",
]

if __name__ == "__main__":
    main()
