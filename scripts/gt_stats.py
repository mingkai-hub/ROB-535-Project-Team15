#!/usr/bin/env python3
"""Ground-truth statistics without running the model (CPU only).

Answers questions to settle before the full runs:
  * How often does the true disparity exceed the model's search range (max_disp = 416 px)?
  * How dense is the ground truth (per frame, per condition), and over which depth range?

Writes one CSV row per frame and prints a per-group summary.

Examples:
  python scripts/gt_stats.py --dataset argoverse
  python scripts/gt_stats.py --dataset dsec --by condition
"""
import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fseval.datasets import build_dataset  # noqa: E402

DISP_THRESHOLDS = (192, 256, 416)  # 192: common max_disp of older models; 416: FoundationStereo
DEPTH_EDGES = (0, 10, 20, 30, 50, 80, 100, 150, 200, np.inf)

_dataset = None


def _init(dataset):
    global _dataset
    _dataset = dataset


def frame_stats(index):
    r = _dataset.records[index]
    gt = _dataset.load_gt(r)
    disp, valid = gt["disp"], gt["masks"]["all"]
    d = disp[valid]
    depth = gt["focal"] * gt["baseline"] / d
    row = dict(gt["meta"], height=disp.shape[0], width=disp.shape[1], n=int(d.size),
               density=float(valid.mean()), disp_max=float(d.max()) if d.size else 0.0,
               depth_p50=float(np.median(depth)) if d.size else np.nan,
               depth_max=float(depth.max()) if d.size else np.nan)
    for t in DISP_THRESHOLDS:
        row[f"n_disp_gt_{t}"] = int((d > t).sum())
    hist, _ = np.histogram(depth, bins=DEPTH_EDGES)
    for lo, hi, count in zip(DEPTH_EDGES[:-1], DEPTH_EDGES[1:], hist):
        row[f"n_z{lo:g}-{hi:g}"] = int(count)
    for name, mask in gt["masks"].items():
        if name != "all":
            row[f"n_{name}"] = int(mask.sum())
    return row


def summarize(frames, by):
    groups = frames.groupby(by) if by else [("all", frames)]
    rows = []
    for key, g in groups:
        n = max(g["n"].sum(), 1)
        r = {"group": key, "frames": len(g), "gt_pixels": int(g["n"].sum()),
             "density_mean_pct": 100 * g["density"].mean(), "density_min_pct": 100 * g["density"].min(),
             "depth_median_of_frames_m": g["depth_p50"].median(), "depth_max_m": g["depth_max"].max(),
             "disp_max_px": g["disp_max"].max()}
        for t in DISP_THRESHOLDS:
            r[f"pct_px_disp>{t}"] = 100 * g[f"n_disp_gt_{t}"].sum() / n
            r[f"pct_frames_disp>{t}"] = 100 * (g[f"n_disp_gt_{t}"] > 0).mean()
        for c in [c for c in g.columns if c.startswith("n_z")]:
            r[f"pct_px_{c[2:]}m"] = 100 * g[c].sum() / n
        rows.append(r)
    return pd.DataFrame(rows).set_index("group").T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=["kitti2015", "dsec", "argoverse"])
    p.add_argument("--split", default=None)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    p.add_argument("--out-root", default=os.environ.get("OUTPUT_DIR"))
    p.add_argument("--conditions-csv", default=os.path.join(REPO, "configs", "dsec_conditions.csv"))
    p.add_argument("--by", nargs="*", default=[], help="Group columns, e.g. condition or split")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = p.parse_args()
    split = args.split or {"argoverse": "trainval"}.get(args.dataset, "train")

    extra = {"conditions_csv": args.conditions_csv} if args.dataset == "dsec" else {}
    dataset = build_dataset(args.dataset, args.data_dir, split, **extra)
    print(f"[gt_stats] {args.dataset}/{split}: {len(dataset)} frames, {args.workers} workers", flush=True)
    with Pool(args.workers, initializer=_init, initargs=(dataset,)) as pool:
        rows = pool.map(frame_stats, range(len(dataset)), chunksize=16)
    frames = pd.DataFrame(rows)

    out_dir = os.path.join(args.out_root, "gt_stats")
    os.makedirs(out_dir, exist_ok=True)
    out_csv = os.path.join(out_dir, f"{args.dataset}_{split}.csv")
    frames.to_csv(out_csv, index=False)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 100)
    print(summarize(frames, args.by).to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"[gt_stats] per-frame stats: {out_csv}")


if __name__ == "__main__":
    main()
