#!/usr/bin/env python3
"""Aggregate per-frame CSVs written by scripts/run_eval.py into metric tables.

For each run directory, every disparity mask (all, noc, fg, ...) is reported two ways:
  pooled      sums over all valid pixels of all frames (KITTI server convention)
  frame-mean  mean of per-frame ratios over frames with valid ground truth
plus runtime / memory, ground-truth statistics, and distance-binned depth metrics
(pooled). Results can be split by any metadata column, e.g. --by condition (DSEC
day / dusk / night; labels are re-read from configs/dsec_conditions.csv).

Examples:
  python scripts/summarize.py $OUTPUT_DIR/kitti2015_train/vitl_s1_h0_it32
  python scripts/summarize.py $OUTPUT_DIR/dsec_train/* --by condition --csv summary.csv
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

# Count statistics reported as percentages (bad{T}r10 = official Argoverse "all:T").
RATE_STATS = ("bp1", "bp2", "bp3", "d1", "bad3r10", "bad5r10", "bad10r10")
SHARD_RE = re.compile(r"metrics_shard(\d+)of(\d+)\.csv$")
CONDITIONS_CSV = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "configs", "dsec_conditions.csv")


def relabel_conditions(config, frames, path=CONDITIONS_CSV):
    """Replace the DSEC condition stored at run time by the current per-sequence label.

    The condition is a property of the sequence, so relabelling only needs
    configs/dsec_conditions.csv to change, not a rerun. Sequences missing from
    the file keep their stored label.
    """
    if config.get("dataset") != "dsec" or "condition" not in frames.columns or not os.path.exists(path):
        return frames
    labels = pd.read_csv(path, usecols=["sequence", "condition"]).set_index("sequence")["condition"]
    new = frames["sequence"].map(labels).fillna(frames["condition"])
    changed = new != frames["condition"]
    if changed.any():
        moves = (frames.loc[changed, "condition"] + "->" + new[changed]).value_counts()
        print(f"note: {config['run_name']}: condition relabelled from {os.path.basename(path)} for "
              f"{int(changed.sum())} frames ({', '.join(f'{k} {v}' for k, v in moves.items())})")
    return frames.assign(condition=new)


def load_run(run_dir):
    """Return (config, frames DataFrame); warns when shards are missing.

    DSEC condition labels are re-read from configs/dsec_conditions.csv (relabel_conditions).
    """
    with open(os.path.join(run_dir, "config.json")) as fh:
        config = json.load(fh)
    paths = sorted(glob.glob(os.path.join(run_dir, "metrics_shard*.csv")))
    if not paths:
        raise FileNotFoundError(f"No finished shards in {run_dir}")
    n_expected = int(SHARD_RE.search(paths[0]).group(2))
    if len(paths) != n_expected:
        print(f"WARNING: {run_dir}: {len(paths)}/{n_expected} shards finished; results are partial")
    frames = pd.concat([pd.read_csv(p, dtype={"frame": str, "sequence": str}) for p in paths],
                       ignore_index=True)
    if len(frames) != config["n_frames_total"] and len(paths) == n_expected:
        print(f"WARNING: {run_dir}: {len(frames)} frames, expected {config['n_frames_total']}")
    return config, relabel_conditions(config, frames)


def masks_in(frames):
    return [c[:-len("_epe_sum")] for c in frames.columns
            if c.endswith("_epe_sum") and not c.startswith("z")]


def disparity_table(frames, group_cols):
    rows = []
    groups = frames.groupby(group_cols) if group_cols else [((), frames)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        base = dict(zip(group_cols, key))
        base.update(frames=len(g), runtime_med_s=g["runtime_s"].median(),
                    peak_mem_max_gib=g["peak_mem_gib"].max(), gt_density_pct=100 * g["gt_density"].mean(),
                    gt_over_max_disp_pct=100 * g["gt_over_max_disp"].sum() / max(g["all_n"].sum(), 1))
        for m in masks_in(g):
            n = g[f"{m}_n"]
            has = n > 0
            stats = [s for s in RATE_STATS if f"{m}_{s}" in g.columns]  # statistics missing from a CSV are skipped
            for agg in ("pooled", "frame-mean"):
                r = dict(base, mask=m, agg=agg)
                if agg == "pooled":
                    total = max(n.sum(), 1)
                    r["EPE"] = g[f"{m}_epe_sum"].sum() / total
                    for s in stats:
                        r[s.upper()] = 100 * g[f"{m}_{s}"].sum() / total
                else:
                    r["EPE"] = (g.loc[has, f"{m}_epe_sum"] / n[has]).mean()
                    for s in stats:
                        r[s.upper()] = 100 * (g.loc[has, f"{m}_{s}"] / n[has]).mean()
                rows.append(r)
    return pd.DataFrame(rows)


def depth_table(frames, group_cols):
    bins = sorted({c[:-len("_n")] for c in frames.columns if c.startswith("z") and c.endswith("_n")},
                  key=lambda b: float(b[1:].split("-")[0]))
    rows = []
    groups = frames.groupby(group_cols) if group_cols else [((), frames)]
    for key, g in groups:
        key = key if isinstance(key, tuple) else (key,)
        for b in bins:
            n = g[f"{b}_n"].sum()
            r = dict(zip(group_cols, key), range_m=b[1:], pixels=int(n))
            if n:
                r.update(AbsRel=g[f"{b}_absrel_sum"].sum() / n, RMSE_m=np.sqrt(g[f"{b}_sqerr_sum"].sum() / n),
                         EPE=g[f"{b}_epe_sum"].sum() / n, BP3=100 * g[f"{b}_bp3"].sum() / n,
                         D1=100 * g[f"{b}_d1"].sum() / n)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--by", nargs="*", default=[], help="Metadata columns to group by, e.g. condition")
    p.add_argument("--csv", help="Also write the disparity table (all runs) to this CSV")
    args = p.parse_args()

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    def fmt(df):
        try:  # markdown needs the optional `tabulate` package
            return df.to_markdown(index=False, floatfmt=".3f")
        except ImportError:
            return df.to_string(index=False, float_format=lambda v: f"{v:.3f}")
    all_tables = []
    for run_dir in args.run_dirs:
        config, frames = load_run(run_dir)
        title = f"{config['dataset']}/{config['split']} :: {config['run_name']}"
        print(f"\n## {title}  ({len(frames)} frames, {config.get('gpu', '?')})\n")
        disp = disparity_table(frames, args.by)
        print(fmt(disp))
        print("\nDepth / distance bins (pooled, mask=all):\n")
        print(fmt(depth_table(frames, args.by)))
        all_tables.append(disp.assign(dataset=config["dataset"], split=config["split"], run=config["run_name"]))
    if args.csv:
        pd.concat(all_tables, ignore_index=True).to_csv(args.csv, index=False)
        print(f"wrote {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
