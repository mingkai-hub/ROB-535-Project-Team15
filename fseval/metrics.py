"""Per-frame disparity and depth error statistics.

Each frame produces additive sums and counts (not ratios), so results can be aggregated
either "pooled" (all valid pixels of all frames together, as the KITTI server does) or as
a per-frame mean; scripts/summarize.py computes both.

Disparity metrics, per mask m (pixels with valid ground truth in that mask):
    {m}_n          number of pixels
    {m}_epe_sum    sum of |d_pred - d_gt|                     -> EPE = sum / n
    {m}_bp{k}      count of errors > k px, k in {1, 2, 3}     -> BPk = 100 * count / n
    {m}_d1         count of errors > 3 px AND > 5% of d_gt    -> D1  = 100 * count / n
    {m}_bad{T}r10  count of errors > T px AND > 10% of max(d_gt, 1), T in {3, 5, 10}:
                   the official Argoverse stereo metric ("all:T" / "fg:T"; all:10 is the
                   leaderboard headline), reported for every dataset for comparability

Depth metrics on the "all" mask, per ground-truth depth bin [lo, hi) meters:
    z{lo}-{hi}_n, _absrel_sum (|Zp - Zg| / Zg), _sqerr_sum ((Zp - Zg)^2), _epe_sum, _bp3, _d1
Predicted depth is clamped to [MIN_DEPTH_M, last bin edge] (Eigen et al. convention), so a
near-zero predicted disparity cannot produce an unbounded error.
"""
import torch

MIN_DEPTH_M = 0.1


def _disparity_stats(err, gt, prefix):
    stats = {
        f"{prefix}_n": int(err.numel()),
        f"{prefix}_epe_sum": float(err.sum()),
        f"{prefix}_bp1": int((err > 1).sum()),
        f"{prefix}_bp2": int((err > 2).sum()),
        f"{prefix}_bp3": int((err > 3).sum()),
        f"{prefix}_d1": int(((err > 3) & (err > 0.05 * gt)).sum()),
    }
    rel_bad = err > 0.1 * gt.clamp(min=1)  # argoverse-api: abs_err / max(gt, 1) > 0.1
    for t in (3, 5, 10):
        stats[f"{prefix}_bad{t}r10"] = int(((err > t) & rel_bad).sum())
    return stats


def frame_metrics(pred, gt, masks, focal, baseline, depth_bins, max_disp=416):
    """Compute additive error statistics for one frame.

    pred, gt: HxW float tensors (same device); gt == 0 marks invalid pixels.
    masks: dict name -> HxW bool tensor (must include "all").
    """
    height, width = gt.shape
    valid = masks["all"]
    row = {
        "height": height,
        "width": width,
        "gt_density": float(valid.float().mean()),
        "gt_over_max_disp": int((gt[valid] > max_disp).sum()),
        "gt_disp_max": float(gt[valid].max()) if valid.any() else 0.0,
    }

    err = (pred - gt).abs()
    for name, mask in masks.items():
        row.update(_disparity_stats(err[mask], gt[mask], name))

    fb = focal * baseline
    z_gt = fb / gt[valid]
    z_max = float(depth_bins[-1])
    z_pred = (fb / pred[valid].clamp(min=1e-6)).clamp(MIN_DEPTH_M, z_max)
    e_valid, g_valid = err[valid], gt[valid]
    for lo, hi in zip(depth_bins[:-1], depth_bins[1:]):
        sel = (z_gt >= lo) & (z_gt < hi)
        zg, zp = z_gt[sel], z_pred[sel]
        e, g = e_valid[sel], g_valid[sel]
        key = f"z{lo:g}-{hi:g}"
        row[f"{key}_n"] = int(sel.sum())
        row[f"{key}_absrel_sum"] = float(((zp - zg).abs() / zg).sum())
        row[f"{key}_sqerr_sum"] = float(((zp - zg) ** 2).sum())
        row[f"{key}_epe_sum"] = float(e.sum())
        row[f"{key}_bp3"] = int((e > 3).sum())
        row[f"{key}_d1"] = int(((e > 3) & (e > 0.05 * g)).sum())
    return row


def to_device_masks(masks, device):
    return {k: torch.as_tensor(v, device=device) for k, v in masks.items()}
