#!/usr/bin/env python3
"""Run FoundationStereo (zero-shot) on a dataset and write per-frame error statistics.

One CSV row per frame holds metadata, runtime, peak GPU memory, ground-truth statistics
and additive error sums/counts (see fseval/metrics.py). Aggregate with scripts/summarize.py.
Predictions are not stored by default (inode budget); --save-pred writes them, as float32
.npy members, into one uncompressed zip per shard (float32 disparities barely compress,
and deflating them took longer than inference).

Output: <out-root>/<dataset>_<split>/<run-name>/
            config.json
            metrics_shard<K>of<N>.csv
            pred_shard<K>of<N>.zip          (only with --save-pred)

Sharding: frames are split round-robin into --num-shards parts; inside a Slurm job array
the defaults come from SLURM_ARRAY_TASK_{ID,MIN,COUNT}, so `sbatch --array=0-7 ...` just works.

Examples:
  python scripts/run_eval.py --dataset kitti2015 --save-pred
  python scripts/run_eval.py --dataset dsec --ckpt 11-33-40 --scale 0.5 --limit 100
"""
import argparse
import csv
import io
import json
import os
import sys
import time
import zipfile

import numpy as np
import torch
from torch.utils.data import DataLoader

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fseval.datasets import build_dataset, frame_key  # noqa: E402
from fseval.metrics import frame_metrics, to_device_masks  # noqa: E402
from fseval.model import load_model, predict_disparity  # noqa: E402

DEFAULT_SPLIT = {"kitti2015": "train", "dsec": "train", "argoverse": "trainval"}


def parse_args():
    env = os.environ.get
    array_id = int(env("SLURM_ARRAY_TASK_ID", 0)) - int(env("SLURM_ARRAY_TASK_MIN", 0))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(DEFAULT_SPLIT))
    p.add_argument("--split", help="Default: train (kitti2015, dsec), trainval (argoverse)")
    p.add_argument("--ckpt", default="23-51-11",
                   help="Checkpoint folder under --weights-dir (23-51-11 = ViT-L, 11-33-40 = ViT-S) or a .pth path")
    p.add_argument("--scale", type=float, default=1.0, help="Input downscale factor in (0, 1]")
    p.add_argument("--hiera", type=int, default=0, choices=[0, 1], help="Hierarchical inference")
    p.add_argument("--iters", type=int, default=32, help="GRU refinement iterations")
    p.add_argument("--stride", type=int, default=1, help="Keep every n-th frame")
    p.add_argument("--limit", type=int, default=0, help="Max frames after striding (0 = all)")
    p.add_argument("--frames-file", help="Only frames listed as <sequence>/<frame>, one per line")
    p.add_argument("--num-shards", type=int, default=int(env("SLURM_ARRAY_TASK_COUNT", 1)))
    p.add_argument("--shard", type=int, default=array_id)
    p.add_argument("--save-pred", action="store_true", help="Store predictions (float32 .npy in a zip)")
    p.add_argument("--run-name", help="Default: <vit>_s<scale>_h<hiera>_it<iters>[_stride<n>][_limit<n>][_<frames-file stem>]")
    p.add_argument("--data-dir", default=env("DATA_DIR"))
    p.add_argument("--weights-dir", default=env("WEIGHTS_DIR"))
    p.add_argument("--fs-repo", default=env("FS_REPO"))
    p.add_argument("--out-root", default=env("OUTPUT_DIR"))
    p.add_argument("--conditions-csv", default=os.path.join(REPO, "configs", "dsec_conditions.csv"))
    p.add_argument("--workers", type=int, default=3, help="DataLoader workers for decoding")
    p.add_argument("--no-warmup", action="store_true", help="Skip the untimed warm-up pass")
    args = p.parse_args()
    for name in ("data_dir", "weights_dir", "fs_repo", "out_root"):
        if not getattr(args, name):
            p.error(f"--{name.replace('_', '-')} not set (or source slurm/common.sh)")
    if not 0 <= args.shard < args.num_shards:
        p.error(f"shard {args.shard} out of range for {args.num_shards} shards")
    args.split = args.split or DEFAULT_SPLIT[args.dataset]
    return args


def identity(sample):
    return sample


def npy_bytes(array):
    buf = io.BytesIO()
    np.save(buf, array)
    return buf.getvalue()


def main():
    args = parse_args()
    device = "cuda"
    torch.backends.cudnn.benchmark = False  # image sizes vary within KITTI

    ckpt_path = args.ckpt if args.ckpt.endswith(".pth") else os.path.join(
        args.weights_dir, args.ckpt, "model_best_bp2.pth")
    model, cfg = load_model(args.fs_repo, ckpt_path, device)

    # A frame subset gets its own run directory, so it never mixes with (or overwrites)
    # a full run of the same configuration.
    subset_tag = os.path.splitext(os.path.basename(args.frames_file))[0] if args.frames_file else ""
    run_name = args.run_name or (
        f"{cfg.vit_size}_s{args.scale:g}_h{args.hiera}_it{args.iters}"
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

    config = dict(vars(args), run_name=run_name, ckpt_path=ckpt_path, vit_size=cfg.vit_size,
                  max_disp=int(cfg.max_disp), n_frames_total=n_total,
                  depth_bins=list(dataset.depth_bins), gpu=torch.cuda.get_device_name(0),
                  torch=torch.__version__)
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)
    print(f"[eval] {args.dataset}/{args.split} {run_name} {tag}: {len(dataset)} of {n_total} frames "
          f"on {config['gpu']} -> {out_dir}", flush=True)

    loader = DataLoader(dataset, batch_size=None, shuffle=False, num_workers=args.workers,
                        collate_fn=identity, prefetch_factor=2 if args.workers else None)
    csv_path = os.path.join(out_dir, f"metrics_{tag}.csv")
    pred_path = os.path.join(out_dir, f"pred_{tag}.zip")
    # Line-buffered: GPFS makes Python pick a 2 MiB buffer, so without this a crashed
    # shard would lose every row and progress would be invisible on disk.
    csv_fh = open(csv_path + ".part", "w", newline="", buffering=1)
    pred_zip = zipfile.ZipFile(pred_path + ".part", "w", zipfile.ZIP_STORED) if args.save_pred else None
    writer = None
    infer = lambda s: predict_disparity(model, s["left"], s["right"], scale=args.scale,
                                        hiera=bool(args.hiera), iters=args.iters, device=device)
    t_start = time.time()
    for i, sample in enumerate(loader):
        if i == 0 and not args.no_warmup:
            infer(sample)  # untimed: CUDA context, kernel selection, allocator warm-up

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        pred = infer(sample)
        torch.cuda.synchronize()
        runtime = time.perf_counter() - t0
        peak_gib = torch.cuda.max_memory_allocated() / 2 ** 30

        gt = torch.as_tensor(sample["disp"], device=device)
        masks = to_device_masks(sample["masks"], device)
        row = dict(sample["meta"], runtime_s=round(runtime, 4), peak_mem_gib=round(peak_gib, 3),
                   focal=sample["focal"], baseline=sample["baseline"])
        row.update(frame_metrics(pred, gt, masks, sample["focal"], sample["baseline"],
                                 dataset.depth_bins, max_disp=int(cfg.max_disp)))
        if writer is None:
            writer = csv.DictWriter(csv_fh, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
        if pred_zip is not None:
            key = f"{sample['meta']['sequence']}/{sample['meta']['frame']}"
            pred_zip.writestr(f"{key}.npy", npy_bytes(pred.cpu().numpy().astype(np.float32)))

        done = i + 1
        if done % 25 == 0 or done == len(dataset):
            elapsed = time.time() - t_start
            n_all = max(row["all_n"], 1)
            print(f"[eval] {done}/{len(dataset)} frames, {elapsed / done:.2f} s/frame wall, "
                  f"last: {runtime:.3f} s, {peak_gib:.1f} GiB, D1 {100 * row['all_d1'] / n_all:.2f}%, "
                  f"ETA {elapsed / done * (len(dataset) - done) / 60:.1f} min", flush=True)

    csv_fh.close()
    os.replace(csv_path + ".part", csv_path)
    if pred_zip is not None:
        pred_zip.close()
        os.replace(pred_path + ".part", pred_path)
    print(f"[eval] done: {csv_path}", flush=True)


if __name__ == "__main__":
    main()
