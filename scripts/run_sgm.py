#!/usr/bin/env python3
"""Classical baseline: OpenCV semi-global matching (SGBM) with the same data, metrics and
output layout as scripts/run_eval.py, so summarize.py / bootstrap_ci.py work unchanged.

SGBM runs on the grayscale rectified pair (3-way mode, block size --block, P1 = 8 b^2,
P2 = 32 b^2, uniqueness / left-right / speckle filtering). Pixels it rejects are filled
along each row with the smaller (farther) of the nearest valid disparities to the left and
right, as the KITTI development kit does for sparse methods, so the result is dense and
directly comparable to FoundationStereo. The fraction of ground-truth pixels that SGBM itself
kept (sgm_valid_gt) and the D1 fraction on them (sgm_valid_gt_d1) are stored per frame.

Caveat: DSEC ground truth keeps a LiDAR point only where it agrees with an SGM disparity,
so its labels favour pixels where SGM-like matching works; scores on DSEC are optimistic
for this baseline.

Output: <out-root>/<dataset>_<split>/sgm_b<block>_nd<num-disp>[_stride<n>][_limit<n>][_<frames-file stem>]/
        config.json, metrics_shard<K>of<N>.csv, pred_shard<K>of<N>.zip (with --save-pred)

Example:
  python scripts/run_sgm.py --dataset dsec --frames-file configs/subsets/dsec_cov300.txt --save-pred
"""
import argparse
import csv
import io
import json
import os
import platform
import sys
import time
import zipfile

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fseval.datasets import build_dataset  # noqa: E402
from fseval.metrics import frame_metrics, to_device_masks  # noqa: E402

DEFAULT_SPLIT = {"kitti2015": "train", "dsec": "train", "argoverse": "trainval"}


def parse_args():
    env = os.environ.get
    array_id = int(env("SLURM_ARRAY_TASK_ID", 0)) - int(env("SLURM_ARRAY_TASK_MIN", 0))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(DEFAULT_SPLIT))
    p.add_argument("--split")
    p.add_argument("--block", type=int, default=5, help="SGBM block size (odd)")
    p.add_argument("--num-disp", type=int, default=256,
                   help="Disparity search range (multiple of 16); 256 covers all ground truth used here")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--frames-file")
    p.add_argument("--num-shards", type=int, default=int(env("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--shard", type=int, default=array_id)
    p.add_argument("--save-pred", action="store_true")
    p.add_argument("--run-name")
    p.add_argument("--data-dir", default=env("DATA_DIR"))
    p.add_argument("--out-root", default=env("OUTPUT_DIR"))
    p.add_argument("--conditions-csv", default=os.path.join(REPO, "configs", "dsec_conditions.csv"))
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--threads", type=int, default=int(env("SLURM_CPUS_PER_TASK", 4)))
    args = p.parse_args()
    for name in ("data_dir", "out_root"):
        if not getattr(args, name):
            p.error(f"--{name.replace('_', '-')} not set (or source slurm/common.sh)")
    if args.num_disp % 16 or args.block % 2 == 0:
        p.error("--num-disp must be a multiple of 16 and --block odd")
    args.split = args.split or DEFAULT_SPLIT[args.dataset]
    return args


def make_sgbm(block, num_disp):
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=num_disp, blockSize=block,
        P1=8 * block * block, P2=32 * block * block, disp12MaxDiff=1, preFilterCap=63,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def fill_background(disp, valid):
    """Fill invalid pixels row-wise with min(nearest valid left, nearest valid right)."""
    h, w = disp.shape
    idx = np.broadcast_to(np.arange(w), (h, w))
    left = np.maximum.accumulate(np.where(valid, idx, -1), axis=1)
    right = np.minimum.accumulate(np.where(valid, idx, w)[:, ::-1], axis=1)[:, ::-1]
    lv = np.take_along_axis(disp, np.clip(left, 0, w - 1), axis=1)
    rv = np.take_along_axis(disp, np.clip(right, 0, w - 1), axis=1)
    has_l, has_r = left >= 0, right < w
    fill = np.where(has_l & has_r, np.minimum(lv, rv), np.where(has_l, lv, np.where(has_r, rv, 0.0)))
    return np.where(valid, disp, fill).astype(np.float32)


def sgm_disparity(sgbm, left_rgb, right_rgb):
    gl = cv2.cvtColor(left_rgb, cv2.COLOR_RGB2GRAY)
    gr = cv2.cvtColor(right_rgb, cv2.COLOR_RGB2GRAY)
    raw = sgbm.compute(gl, gr).astype(np.float32) / 16.0  # fixed point, 4 fractional bits
    valid = raw > 0
    return fill_background(raw, valid), valid


def identity(sample):
    return sample


def npy_bytes(array):
    buf = io.BytesIO()
    np.save(buf, array)
    return buf.getvalue()


def main():
    args = parse_args()
    cv2.setNumThreads(args.threads)
    sgbm = make_sgbm(args.block, args.num_disp)

    subset_tag = os.path.splitext(os.path.basename(args.frames_file))[0] if args.frames_file else ""
    run_name = args.run_name or (
        f"sgm_b{args.block}_nd{args.num_disp}"
        + (f"_stride{args.stride}" if args.stride > 1 else "")
        + (f"_limit{args.limit}" if args.limit else "")
        + (f"_{subset_tag}" if subset_tag else ""))
    out_dir = os.path.join(args.out_root, f"{args.dataset}_{args.split}", run_name)
    os.makedirs(out_dir, exist_ok=True)
    tag = f"shard{args.shard:03d}of{args.num_shards:03d}"

    extra = {"conditions_csv": args.conditions_csv} if args.dataset == "dsec" else {}
    dataset = build_dataset(args.dataset, args.data_dir, args.split, **extra)
    frames = None
    if args.frames_file:
        with open(args.frames_file) as fh:
            frames = {line.strip() for line in fh if line.strip()}
    dataset.subset(stride=args.stride, limit=args.limit, frames=frames)
    n_total = len(dataset)
    dataset.records = dataset.records[args.shard::args.num_shards]

    # Placeholder model fields for bootstrap_ci.py: never its default --ref (vitl:1:32:0),
    # but selectable with --ref sgm:1:0:0.
    config = dict(vars(args), run_name=run_name, method="opencv_sgbm", vit_size="sgm", scale=1.0,
                  iters=0, hiera=0, max_disp=args.num_disp, n_frames_total=n_total,
                  depth_bins=list(dataset.depth_bins), gpu=f"CPU ({platform.processor() or platform.machine()}, "
                  f"{args.threads} threads)", opencv=cv2.__version__)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    print(f"[sgm] {args.dataset}/{args.split} {run_name} {tag}: {len(dataset)} of {n_total} frames -> {out_dir}",
          flush=True)

    loader = DataLoader(dataset, batch_size=None, shuffle=False, num_workers=args.workers,
                        collate_fn=identity, prefetch_factor=2 if args.workers else None)
    csv_path = os.path.join(out_dir, f"metrics_{tag}.csv")
    pred_path = os.path.join(out_dir, f"pred_{tag}.zip")
    csv_fh = open(csv_path + ".part", "w", newline="", buffering=1)
    pred_zip = zipfile.ZipFile(pred_path + ".part", "w", zipfile.ZIP_STORED) if args.save_pred else None
    writer = None
    t_start = time.time()
    for i, sample in enumerate(loader):
        t0 = time.perf_counter()
        disp, valid = sgm_disparity(sgbm, sample["left"], sample["right"])
        runtime = time.perf_counter() - t0

        gt_np = sample["disp"]
        gt = torch.as_tensor(gt_np)
        masks = to_device_masks(sample["masks"], "cpu")
        row = dict(sample["meta"], runtime_s=round(runtime, 4), peak_mem_gib=0.0,
                   focal=sample["focal"], baseline=sample["baseline"])
        row.update(frame_metrics(torch.as_tensor(disp), gt, masks, sample["focal"], sample["baseline"],
                                 dataset.depth_bins, max_disp=args.num_disp))
        lab = gt_np > 0
        n_lab = max(int(lab.sum()), 1)
        err = np.abs(disp - gt_np)
        d1 = lab & (err > 3) & (err > 0.05 * gt_np)
        kept = lab & valid
        row.update(sgm_valid_gt=round(float(kept.sum()) / n_lab, 5),
                   sgm_valid_gt_d1=round(float((d1 & kept).sum()) / max(int(kept.sum()), 1), 5))
        if writer is None:
            writer = csv.DictWriter(csv_fh, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        if pred_zip is not None:
            key = f"{sample['meta']['sequence']}/{sample['meta']['frame']}"
            pred_zip.writestr(f"{key}.npy", npy_bytes(disp))

        done = i + 1
        if done % 25 == 0 or done == len(dataset):
            elapsed = time.time() - t_start
            print(f"[sgm] {done}/{len(dataset)} frames, {elapsed / done:.2f} s/frame wall, last {runtime:.2f} s, "
                  f"D1 {100 * row['all_d1'] / max(row['all_n'], 1):.2f}%, kept {100 * row['sgm_valid_gt']:.0f}% of GT, "
                  f"ETA {elapsed / done * (len(dataset) - done) / 60:.1f} min", flush=True)

    csv_fh.close()
    os.replace(csv_path + ".part", csv_path)
    if pred_zip is not None:
        pred_zip.close()
        os.replace(pred_path + ".part", pred_path)
    print(f"[sgm] done: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
