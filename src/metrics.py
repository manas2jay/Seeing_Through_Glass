"""Depth + confidence evaluation metrics (Exercise 2)."""
import numpy as np


def abs_rel(pred, gt, mask):
    """Mean relative error |pred - gt| / gt over masked pixels. Lower is better."""
    return np.mean(np.abs(pred[mask] - gt[mask]) / gt[mask])


def delta_125(pred, gt, mask):
    """Share of masked pixels within 25% of ground truth. Higher is better."""
    ratio = np.maximum(pred[mask] / gt[mask], gt[mask] / pred[mask])
    return np.mean(ratio < 1.25)


def fit_scale(pred, gt, opaque_mask):
    """Median scale factor gt/pred, fitted on OPAQUE pixels only."""
    return np.median(gt[opaque_mask] / pred[opaque_mask])


def sparsification(err, conf, n_steps=None):
    """Mean error of remaining pixels as the least-confident are removed.

    n_steps=None removes one pixel at a time (toy data).
    For real images pass e.g. n_steps=50 (remove 2% per step).
    """
    order = np.argsort(conf)  # least confident first
    n = len(err)
    if n_steps is None:
        cuts = range(n)
    else:
        cuts = (np.arange(n_steps) * n // n_steps)
    sorted_err = err[order]
    return np.array([sorted_err[k:].mean() for k in cuts])


def ause(err, conf, n_steps=None):
    """Area Under the Sparsification Error: mean gap to the oracle curve."""
    conf_curve = sparsification(err, conf, n_steps)
    oracle_curve = sparsification(err, -err, n_steps)
    return np.mean(conf_curve - oracle_curve), conf_curve, oracle_curve


def evaluate(pred, gt, conf, is_glass, n_steps=None):
    """Full pipeline: scale-fit on opaque, then metrics per split + AUSE."""
    valid = np.isfinite(gt) & (gt > 0) & np.isfinite(pred) & (pred > 0)
    opaque = ~is_glass & valid
    glass = is_glass & valid

    s = fit_scale(pred, gt, opaque)
    pred_s = s * pred

    out = {"scale": float(s)}
    for name, m in [("all", valid), ("opaque", opaque), ("glass", glass)]:
        out[f"absrel_{name}"] = float(abs_rel(pred_s, gt, m))
        out[f"delta_{name}"] = float(delta_125(pred_s, gt, m))

    err = np.zeros_like(gt, dtype=float)
    err[valid] = np.abs(pred_s[valid] - gt[valid]) / gt[valid]
    for name, m in [("opaque", opaque), ("glass", glass)]:
        out[f"ause_{name}"] = float(ause(err[m], conf[m], n_steps)[0])
    return out


if __name__ == "__main__":
    # toy check: expect scale 0.980, absrel opaque 0.043 / glass 0.348
    pred = np.array([1.02, 0.97, 1.40, 1.35, 1.10])
    gt = np.ones(5)
    conf = np.array([0.90, 0.85, 0.88, 0.30, 0.40])
    is_glass = np.array([False, False, True, True, False])
    for k, v in evaluate(pred, gt, conf, is_glass).items():
        print(f"{k:15s} {v:.4f}")
    a, c, o = ause(np.abs(0.98039 * pred - gt), conf)
    print("toy AUSE (all pixels):", round(a, 4))
