#!/usr/bin/env python3
"""Ground-truth registration check: shift the ground truth against saved predictions.

Tests whether the ground truth is misregistered with the images (e.g. a vertical offset of
the Argoverse LiDAR labels). For every frame of a run made with --save-pred and every integer shift s in
--shifts, the ground truth is moved by s pixels along --axis (positive = down for y, right
for x) and the disparity outliers are counted on the shifted labels. Pooled curves show
which shift fits best; datasets with trusted registration (KITTI, DSEC) are the control,
and a run of a different method (e.g. SGM) shows whether the offset is in the labels
rather than in one model.

Leave-one-sequence-out (single frames when there are fewer than 3 sequences): each sequence
is scored at the shift that is best on the other sequences, so the reported gain is not
fitted to the data it is measured on.

With --write-run S the run is rescored at shift S with the full metrics of run_eval.py
and written as a new run directory <run>_gtshift_<axis><+-S> (e.g. _gtshift_y+7) on the same frames, which
bootstrap_ci.py can compare (paired) with the original run.

Outputs (--out PREFIX): PREFIX_frames.csv (per frame x shift counts), PREFIX_curve.csv
(pooled EPE, D1, BAD10R10 per shift), PREFIX_summary.csv (best shifts, leave-one-out
scores) and a printed summary.

Example:
  python scripts/gt_shift.py $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_argoverse_eff150_pred \\
      --shifts -30 30 --out $OUTPUT_DIR/summaries/gtshift_argoverse_vitl
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from fseval.datasets import build_dataset, frame_key  # noqa: E402
from fseval.metrics import frame_metrics, to_device_masks  # noqa: E402
from label_coverage import PredReader  # noqa: E402
from summarize import CONDITIONS_CSV, load_run  # noqa: E402

METRICS = ("EPE", "D1", "BAD10R10")


def shift_array(a, s, axis):
    """Move `a` by s pixels along axis (0 = y, 1 = x); vacated pixels become 0 / False."""
    out = np.zeros_like(a)
    if s == 0:
        return a.copy()
    src = [slice(None)] * a.ndim
    dst = [slice(None)] * a.ndim
    src[axis], dst[axis] = (slice(0, -s), slice(s, None)) if s > 0 else (slice(-s, None), slice(0, s))
    out[tuple(dst)] = a[tuple(src)]
    return out


def shift_counts(pred, gt, shifts, axis):
    """Per shift: number of labelled pixels, EPE sum, D1 and BAD10R10 outlier counts."""
    ys, xs = np.nonzero(gt > 0)
    d = gt[ys, xs]
    h, w = pred.shape
    rows = []
    for s in shifts:
        y, x = (ys + s, xs) if axis == 0 else (ys, xs + s)
        keep = (y >= 0) & (y < h) & (x >= 0) & (x < w)
        err = np.abs(pred[y[keep], x[keep]] - d[keep])
        dk = d[keep]
        rows.append(dict(shift=s, n=int(keep.sum()), epe_sum=float(err.sum()),
                         d1=int(((err > 3) & (err > 0.05 * dk)).sum()),
                         bad10r10=int(((err > 10) & (err > 0.1 * np.maximum(dk, 1))).sum())))
    return rows


def pooled(t):
    g = t.groupby("shift")[["n", "epe_sum", "d1", "bad10r10"]].sum()
    return pd.DataFrame({"EPE": g["epe_sum"] / g["n"], "D1": 100 * g["d1"] / g["n"],
                         "BAD10R10": 100 * g["bad10r10"] / g["n"], "n": g["n"]})


def leave_one_out(t, metric):
    """Score each sequence at the shift that is best (by `metric`) on all other sequences."""
    col = {"EPE": "epe_sum", "D1": "d1", "BAD10R10": "bad10r10"}[metric]
    per = t.groupby(["cluster", "shift"])[["n", "epe_sum", "d1", "bad10r10"]].sum()
    total = per.groupby(level="shift").sum()
    chosen, parts = {}, []
    for seq in per.index.get_level_values("cluster").unique():
        rest = total - per.loc[seq].reindex(total.index, fill_value=0)
        s = int((rest[col] / rest["n"]).idxmin())
        chosen[seq] = s
        parts.append(per.loc[(seq, s)])
    cv = pd.DataFrame(parts).sum()
    scores = {"EPE": cv["epe_sum"] / cv["n"], "D1": 100 * cv["d1"] / cv["n"],
              "BAD10R10": 100 * cv["bad10r10"] / cv["n"]}
    return scores, chosen


def write_shifted_run(run_dir, config, frames, dataset, reader, s, axis):
    """Rescore every frame with the ground truth shifted by s; same CSV layout as run_eval.py."""
    name = f"{config['run_name']}_gtshift_{'yx'[axis]}{s:+d}"
    out_dir = os.path.join(os.path.dirname(run_dir.rstrip('/')), name)
    os.makedirs(out_dir, exist_ok=True)
    new_config = dict(config, run_name=name, gt_shift_axis="yx"[axis], gt_shift_px=s, source_run=config["run_name"])
    with open(os.path.join(out_dir, "config.json"), "w") as fh:
        json.dump(new_config, fh, indent=2)
    orig = frames.set_index(frames["sequence"] + "/" + frames["frame"])
    path = os.path.join(out_dir, "metrics_shard000of001.csv")
    with open(path + ".part", "w", newline="") as fh:
        writer = None
        for r in dataset.records:
            key = frame_key(r)
            g = dataset.load_gt(r)
            disp = shift_array(g["disp"], s, axis)
            masks = {k: shift_array(m, s, axis) for k, m in g["masks"].items()}
            row = dict(g["meta"], runtime_s=orig.loc[key, "runtime_s"], peak_mem_gib=orig.loc[key, "peak_mem_gib"],
                       focal=g["focal"], baseline=g["baseline"])
            row.update(frame_metrics(torch.as_tensor(reader(key).astype(np.float32)), torch.as_tensor(disp),
                                     to_device_masks(masks, "cpu"), g["focal"], g["baseline"],
                                     dataset.depth_bins, max_disp=int(config["max_disp"])))
            if writer is None:
                writer = csv.DictWriter(fh, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
    os.replace(path + ".part", path)
    print(f"wrote {out_dir}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir", help="Run made with --save-pred")
    p.add_argument("--shifts", type=int, nargs=2, default=[-30, 30], metavar=("MIN", "MAX"))
    p.add_argument("--axis", choices=["y", "x"], default="y")
    p.add_argument("--select", choices=METRICS, default="D1", help="Metric that picks the best shift")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    p.add_argument("--out", help="Output prefix for the CSVs")
    p.add_argument("--write-run", type=int, metavar="S", help="Also write the run rescored at shift S")
    args = p.parse_args()
    axis = 0 if args.axis == "y" else 1
    shifts = sorted(set(range(args.shifts[0], args.shifts[1] + 1)) | {0})  # 0 is the unshifted baseline

    config, frames = load_run(args.run_dir)
    extra = {"conditions_csv": CONDITIONS_CSV} if config["dataset"] == "dsec" else {}
    dataset = build_dataset(config["dataset"], args.data_dir, config["split"], **extra)
    dataset.subset(frames=set(frames["sequence"] + "/" + frames["frame"]))
    reader = PredReader(args.run_dir)

    rows = []
    for i, r in enumerate(dataset.records):
        key = frame_key(r)
        g = dataset.load_gt(r)
        for c in shift_counts(reader(key), g["disp"], shifts, axis):
            rows.append(dict(key=key, sequence=r["sequence"], condition=g["meta"]["condition"], **c))
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(dataset.records)} frames", flush=True)
    t = pd.DataFrame(rows)
    # Leave-one-out unit: the sequence, or the frame when frames are independent scenes (KITTI)
    t["cluster"] = t["sequence"] if t["sequence"].nunique() >= 3 else t["key"]
    curve = pooled(t)
    best = {m: int(curve[m].idxmin()) for m in METRICS}
    cv, chosen = leave_one_out(t, args.select)
    per_seq = t.groupby(["cluster", "shift"])[["n", args.select.lower() if args.select != "EPE" else "epe_sum"]].sum()
    col = per_seq.columns[1]
    seq_best = (per_seq[col] / per_seq["n"]).groupby(level="cluster").idxmin().map(lambda ix: ix[1])

    name = config["run_name"]
    print(f"\n## {config['dataset']} :: {name}, {len(dataset.records)} frames, {args.axis} shifts {shifts[0]}..{shifts[-1]}")
    print(f"at 0: " + ", ".join(f"{m} {curve.loc[0, m]:.3f}" for m in METRICS))
    for m in METRICS:
        print(f"best by {m}: shift {best[m]:+d} -> " + ", ".join(f"{k} {curve.loc[best[m], k]:.3f}" for k in METRICS))
    print(f"leave-one-cluster-out (select by {args.select}): " + ", ".join(f"{k} {v:.3f}" for k, v in cv.items())
          + f"; chosen shifts {min(chosen.values()):+d}..{max(chosen.values()):+d}")
    print(f"per-cluster best shift ({args.select}): median {seq_best.median():+.0f}, "
          f"range {seq_best.min():+d}..{seq_best.max():+d} over {len(seq_best)} clusters")
    if args.out:
        t.to_csv(args.out + "_frames.csv", index=False)
        curve.assign(run=name, dataset=config["dataset"], axis=args.axis).to_csv(args.out + "_curve.csv")
        summary = dict(run=name, dataset=config["dataset"], axis=args.axis, frames=len(dataset.records),
                       select=args.select, **{f"{m}_at0": curve.loc[0, m] for m in METRICS},
                       **{f"best_by_{m}": best[m] for m in METRICS},
                       **{f"{m}_at_best": curve.loc[best[args.select], m] for m in METRICS},
                       **{f"{m}_loso": v for m, v in cv.items()},
                       seq_best_median=float(seq_best.median()), seq_best_min=int(seq_best.min()),
                       seq_best_max=int(seq_best.max()), sequences=len(seq_best))
        pd.DataFrame([summary]).to_csv(args.out + "_summary.csv", index=False)
        print(f"wrote {args.out}_frames.csv, {args.out}_curve.csv, {args.out}_summary.csv")
    if args.write_run is not None:
        write_shifted_run(args.run_dir, config, frames, dataset, reader, args.write_run, axis)


if __name__ == "__main__":
    main()
