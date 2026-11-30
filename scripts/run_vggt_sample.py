"""Run VGGT on one ClearGrasp real image and score it: glass vs opaque.

Usage (from the repo root, .venv active):
    python -m scripts.run_vggt_sample                      # sample 000000080
    python -m scripts.run_vggt_sample --id 000000123
    python -m scripts.run_vggt_sample --folder <path-to>/real-val/d435 --id 000000080

Outputs go to outputs/<id>/ : metrics.json, pred.npz, panel.png
"""
import os
os.environ["OPENCV_IO_ENABLE_OPENEXR"] = "1"   # must be set before importing cv2

import argparse
import json

import cv2
import numpy as np

from src.metrics import evaluate, sparsification
from src.paths import DATA_ROOT, OUTPUT_ROOT


# ---------------------------------------------------------------- loading
def load_sample(folder, sid):
    """Return rgb path, GT depth (m), raw sensor depth (m), glass mask."""
    p = lambda suffix: os.path.join(folder, f"{sid}-{suffix}")
    rgb_path = p("transparent-rgb-img.jpg")
    flags = cv2.IMREAD_ANYDEPTH | cv2.IMREAD_ANYCOLOR
    gt = cv2.imread(p("opaque-depth-img.exr"), flags)
    raw = cv2.imread(p("transparent-depth-img.exr"), flags)
    mask = cv2.imread(p("mask.png"), cv2.IMREAD_UNCHANGED)
    for name, arr in [("rgb", rgb_path), ("gt", gt), ("raw", raw), ("mask", mask)]:
        if arr is None:
            raise FileNotFoundError(f"could not read {name} for {sid} in {folder}")
    if gt.ndim == 3:            # ClearGrasp stores depth replicated in R,G,B
        gt = gt[..., 0]
    if raw.ndim == 3:
        raw = raw[..., 0]
    if mask.ndim == 3:
        mask = mask[..., 0]
    return rgb_path, gt.astype(np.float64), raw.astype(np.float64), mask > 0


# ---------------------------------------------------------------- model
def run_vggt(rgb_path):
    """VGGT depth + confidence at VGGT's working resolution (H', W')."""
    import torch
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images

    device = "cuda"
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    images = load_and_preprocess_images([rgb_path]).to(device)
    with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
        pred = model(images)
    depth = pred["depth"][0, 0, :, :, 0].float().cpu().numpy()
    conf = pred["depth_conf"][0, 0].float().cpu().numpy()
    print(f"VGGT input {tuple(images.shape)}, peak GPU "
          f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    return depth, conf


def to_full_res(arr, h, w):
    """Resize VGGT output back to the GT resolution.

    ClearGrasp is 1280x720 -> VGGT 'crop' mode makes it 518x294 with NO crop
    (294 < 518), so a plain resize maps pixels back correctly.
    """
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)


# ---------------------------------------------------------------- figure
def save_panel(path, rgb_path, gt, pred_s, conf, is_glass, valid, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rgb = cv2.cvtColor(cv2.imread(rgb_path), cv2.COLOR_BGR2RGB)
    safe_gt = np.where(valid, gt, 1.0)
    err = np.where(valid, np.abs(pred_s - safe_gt) / safe_gt, np.nan)
    vmin, vmax = np.percentile(gt[valid], [1, 99])

    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    panels = [
        (rgb, "Input (transparent objects)", None, {}),
        (np.where(valid, gt, np.nan), "Ground truth depth (m)", "viridis", dict(vmin=vmin, vmax=vmax)),
        (pred_s, "VGGT depth, scaled (m)", "viridis", dict(vmin=vmin, vmax=vmax)),
        (is_glass, "Glass mask", "gray", {}),
        (err, "AbsRel error", "magma", dict(vmin=0, vmax=0.3)),
        (conf, "VGGT confidence", "magma", {}),
    ]
    for a, (img, title, cmap, kw) in zip(ax.flat[:6], panels):
        im = a.imshow(img, cmap=cmap, **kw)
        a.set_title(title)
        a.axis("off")
        if cmap and cmap != "gray":
            fig.colorbar(im, ax=a, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)

    # sparsification curves, one figure per split
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for a, (name, (c, o)) in zip(axs, curves.items()):
        x = np.arange(len(c)) / len(c)
        a.plot(x, c, marker="o", ms=3, label="VGGT (by confidence)")
        a.plot(x, o, marker="o", ms=3, label="Oracle (by true error)")
        a.fill_between(x, o, c, alpha=0.25)
        a.set_title(f"Sparsification, {name} pixels")
        a.set_xlabel("Fraction of pixels removed")
        a.set_ylabel("Mean AbsRel of remaining")
        a.legend()
    fig.tight_layout()
    fig.savefig(path.replace("panel.png", "sparsification.png"), dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(DATA_ROOT / "cleargrasp_sample" / "real-val" / "d435"))
    ap.add_argument("--id", default="000000080")
    ap.add_argument("--steps", type=int, default=50, help="sparsification steps")
    args = ap.parse_args()

    rgb_path, gt, raw, is_glass = load_sample(args.folder, args.id)
    h, w = gt.shape
    print(f"sample {args.id}: {w}x{h}, glass = {is_glass.mean():.1%} of pixels")

    depth, conf = run_vggt(rgb_path)
    depth, conf = to_full_res(depth, h, w), to_full_res(conf, h, w)

    res = evaluate(depth, gt, conf, is_glass, n_steps=args.steps)

    # extra context: how often the real depth sensor gives no reading on glass
    has_gt = np.isfinite(gt) & (gt > 0)
    no_reading = ~np.isfinite(raw) | (raw <= 0)
    res["sensor_missing_glass"] = float(no_reading[is_glass & has_gt].mean())
    res["sensor_missing_opaque"] = float(no_reading[~is_glass & has_gt].mean())
    res["conf_mean_glass"] = float(conf[is_glass].mean())
    res["conf_mean_opaque"] = float(conf[~is_glass].mean())

    print("\n" + "\n".join(f"  {k:24s} {v:.4f}" for k, v in res.items()))

    out = OUTPUT_ROOT / args.id
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(res, indent=2))
    np.savez_compressed(out / "pred.npz", depth=depth, conf=conf)

    valid = np.isfinite(gt) & (gt > 0) & (depth > 0)
    pred_s = res["scale"] * depth
    err = np.zeros_like(gt)
    err[valid] = np.abs(pred_s[valid] - gt[valid]) / gt[valid]
    curves = {}
    for name, m in [("opaque", ~is_glass & valid), ("glass", is_glass & valid)]:
        curves[name] = (sparsification(err[m], conf[m], args.steps),
                        sparsification(err[m], -err[m], args.steps))
    save_panel(str(out / "panel.png"), rgb_path, gt, pred_s, conf, is_glass, valid, curves)
    print(f"\nsaved -> {out}")


if __name__ == "__main__":
    main()
