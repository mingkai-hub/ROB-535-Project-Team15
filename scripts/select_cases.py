#!/usr/bin/env python3
"""Select case-study frames (worst / best / typical) from a run's per-frame metrics.

Frames are ranked by a per-frame rate {mask}_{metric} / {mask}_n, optionally within each
group (e.g. DSEC condition). To keep the selection diverse, at most --max-per-seq frames
are taken from one sequence per category, and frames with too little ground truth
(--min-density) are skipped. "typical" frames are the ones closest to the group median.

Writes <out>.txt (a --frames-file for run_eval.py / visualize.py) and <out>.csv (why
each frame was selected).

Example:
  python scripts/select_cases.py $OUTPUT_DIR/argoverse_trainval/vitl_s1_h0_it32_stride2 --metric bad10r10 \\
      --worst 10 --best 5 --typical 5 --min-density 0.5 --out configs/subsets/argoverse_cases
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load_run  # noqa: E402  (also applies the current DSEC condition labels)


def take(frames, n, max_per_seq):
    """First n rows of an already ordered DataFrame, with at most max_per_seq per sequence."""
    picked, per_seq = [], {}
    for idx, seq in zip(frames.index, frames["sequence"]):
        if per_seq.get(seq, 0) >= max_per_seq:
            continue
        per_seq[seq] = per_seq.get(seq, 0) + 1
        picked.append(idx)
        if len(picked) == n:
            break
    return frames.loc[picked]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--metric", default="d1", help="d1, bp3, bad10r10, ...")
    p.add_argument("--mask", default="all")
    p.add_argument("--by", nargs="*", default=[], help="Select separately per group, e.g. condition")
    p.add_argument("--worst", type=int, default=8)
    p.add_argument("--best", type=int, default=4)
    p.add_argument("--typical", type=int, default=4)
    p.add_argument("--max-per-seq", type=int, default=2)
    p.add_argument("--min-density", type=float, default=0.0,
                   help="Skip frames whose GT density is below this fraction of the group median")
    p.add_argument("--out", required=True, help="Output path without extension")
    args = p.parse_args()

    _, frames = load_run(args.run_dir)
    n_col = f"{args.mask}_n"
    frames = frames[frames[n_col] > 0].copy()
    frames["rate_pct"] = 100 * frames[f"{args.mask}_{args.metric}"] / frames[n_col]

    selected = []
    groups = frames.groupby(args.by) if args.by else [((), frames)]
    for key, g in groups:
        g = g[g["gt_density"] >= args.min_density * g["gt_density"].median()]
        median = g["rate_pct"].median()
        orders = {
            "worst": g.sort_values("rate_pct", ascending=False),
            "best": g.sort_values("rate_pct", ascending=True),
            "typical": g.loc[(g["rate_pct"] - median).abs().sort_values().index],
        }
        for category, ordered in orders.items():
            n = getattr(args, category)
            if n:
                selected.append(take(ordered, n, args.max_per_seq).assign(category=category))
    cases = pd.concat(selected)
    cases["key"] = cases["sequence"] + "/" + cases["frame"]
    cases = cases.drop_duplicates("key")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out + ".txt", "w") as fh:
        fh.writelines(k + "\n" for k in cases["key"])
    cols = ["key"] + args.by + ["category", "rate_pct", "gt_density", "all_n"]
    cases[cols].to_csv(args.out + ".csv", index=False, float_format="%.4f")
    print(cases[cols].to_string(index=False))
    print(f"\nwrote {args.out}.txt and {args.out}.csv ({len(cases)} frames, metric {args.mask}_{args.metric})")


if __name__ == "__main__":
    main()
