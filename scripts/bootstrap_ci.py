#!/usr/bin/env python3
"""Cluster (by default sequence-level) bootstrap confidence intervals for pooled metrics.

Frames of one sequence are strongly correlated, so resampling frames would understate
the uncertainty. Instead whole sequences are resampled with replacement (a cluster
bootstrap), separately within each --by group, and every pooled metric is recomputed as
sum(numerator) / sum(denominator) over the resampled sequences.

Reported:
  value [lo, hi]          95% percentile interval per run (and group)
  diff vs --ref [lo, hi]  paired difference to the reference run: all runs use the same
                          resampled sequences in each replicate, so sequence difficulty
                          cancels out (requires runs on identical frames)
  --contrast A B          difference between groups A and B for each run (e.g. night - day;
                          the two groups are resampled independently); may be repeated.
                          With --csv, contrasts go to <csv stem>_contrasts.csv

Few sequences (e.g. 8 DSEC night sequences) give coarse intervals that tend to be too
narrow; report the number of sequences alongside.

Examples:
  python scripts/bootstrap_ci.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 --by condition \\
      --contrast night day --contrast dusk day --contrast night dusk --absrel
  python scripts/bootstrap_ci.py $OUTPUT_DIR/dsec_train/*_dsec_eff200 --by condition --metrics D1 BAD10R10
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load_run  # noqa: E402

# name -> (numerator column, denominator column, multiplier)
BASE_METRICS = {
    "EPE": ("all_epe_sum", "all_n", 1.0),
    "BP3": ("all_bp3", "all_n", 100.0),
    "D1": ("all_d1", "all_n", 100.0),
    "BAD3R10": ("all_bad3r10", "all_n", 100.0),
    "BAD5R10": ("all_bad5r10", "all_n", 100.0),
    "BAD10R10": ("all_bad10r10", "all_n", 100.0),
}


def absrel_metrics(columns):
    bins = sorted({c[1:-len("_n")] for c in columns if c.startswith("z") and c.endswith("_n")},
                  key=lambda b: float(b.split("-")[0]))
    return {f"AbsRel_{b}m": (f"z{b}_absrel_sum", f"z{b}_n", 1.0) for b in bins}


def run_label(config):
    return config["run_name"]


def ref_matches(config, ref):
    vit, scale, iters, hiera = ref.split(":")
    return (config["vit_size"] == vit and float(config["scale"]) == float(scale)
            and int(config["iters"]) == int(iters) and int(config["hiera"]) == int(hiera)
            and not config.get("gt_shift_px"))  # a run rescored with shifted labels is never the reference


def bootstrap_stats(num, den, weights, mult):
    """num, den: (runs, seqs); weights: (B, seqs) -> (B, runs) resampled pooled metric."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return mult * (weights @ num.T) / (weights @ den.T)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--by", nargs="*", default=[], help="Grouping column(s), e.g. condition")
    p.add_argument("--metrics", nargs="*", default=["D1", "BAD10R10", "EPE"],
                   help=f"Any of {', '.join(BASE_METRICS)}")
    p.add_argument("--absrel", action="store_true", help="Also all depth-bin AbsRel metrics")
    p.add_argument("--ref", default="vitl:1:32:0", help="Reference run as vit:scale:iters:hiera")
    p.add_argument("--contrast", nargs=2, action="append", default=[], metavar=("A", "B"),
                   help="Report group A minus group B (repeatable)")
    p.add_argument("--cluster", choices=["sequence", "frame"], default="sequence",
                   help="Resampling unit; use frame only when frames are independent scenes (KITTI)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--csv", help="Write the full table to this CSV")
    args = p.parse_args()

    runs = [load_run(d) for d in args.run_dirs]
    for _, f in runs:
        f["_cluster"] = f["sequence"] + ("/" + f["frame"] if args.cluster == "frame" else "")
    datasets = {c["dataset"] for c, _ in runs}
    if len(datasets) > 1:
        sys.exit(f"Runs from several datasets: {sorted(datasets)}")
    labels = [run_label(c) for c, _ in runs]
    frame_sets = [set(f["sequence"] + "/" + f["frame"]) for _, f in runs]
    paired = all(s == frame_sets[0] for s in frame_sets)
    ref_idx = next((i for i, (c, _) in enumerate(runs) if ref_matches(c, args.ref)), None)
    if len(runs) > 1 and not paired:
        print("WARNING: runs cover different frames; paired differences are skipped")
    if len(runs) > 1 and paired and ref_idx is None:
        print(f"WARNING: reference {args.ref} not among the runs; paired differences are skipped")
    do_diff = len(runs) > 1 and paired and ref_idx is not None

    metrics = {m: BASE_METRICS[m] for m in args.metrics}
    if args.absrel:
        metrics.update(absrel_metrics(runs[0][1].columns))
    cols = sorted({c for num, den, _ in metrics.values() for c in (num, den)})

    # Per (group, cluster) sums for every run, aligned on the same index.
    keys = args.by + ["_cluster"]
    sums = [f.groupby(keys)[cols].sum() for _, f in runs]
    index = sums[0].index
    for s in sums[1:]:
        index = index.intersection(s.index)
    sums = [s.loc[index] for s in sums]
    groups = index.droplevel("_cluster").unique() if args.by else [None]

    rng = np.random.default_rng(args.seed)
    rows, boot = [], {}
    for g in groups:
        sel = (index.droplevel("_cluster") == g) if args.by else np.ones(len(index), bool)
        n_seq = int(sel.sum())
        weights = rng.multinomial(n_seq, np.full(n_seq, 1.0 / n_seq), size=args.n_boot).astype(float)
        for m, (num_c, den_c, mult) in metrics.items():
            num = np.stack([s.loc[sel, num_c].to_numpy(float) for s in sums])
            den = np.stack([s.loc[sel, den_c].to_numpy(float) for s in sums])
            point = mult * num.sum(1) / np.maximum(den.sum(1), 1)
            stats = bootstrap_stats(num, den, weights, mult)
            boot[(g, m)] = stats
            for r, label in enumerate(labels):
                row = dict(run=label, metric=m, clusters=n_seq, value=point[r],
                           lo=np.nanpercentile(stats[:, r], 2.5), hi=np.nanpercentile(stats[:, r], 97.5))
                if args.by:
                    row = dict(zip(args.by, g if isinstance(g, tuple) else (g,)), **row)
                if do_diff and r != ref_idx:
                    d = stats[:, r] - stats[:, ref_idx]
                    row.update(diff=point[r] - point[ref_idx], diff_lo=np.nanpercentile(d, 2.5),
                               diff_hi=np.nanpercentile(d, 97.5))
                    row["sig"] = "*" if row["diff_lo"] > 0 or row["diff_hi"] < 0 else ""
                rows.append(row)
    table = pd.DataFrame(rows)

    fmt = lambda v: f"{v:.3f}"  # noqa: E731
    with pd.option_context("display.width", 250, "display.max_rows", 500, "display.max_columns", 30):
        print(f"95% {args.cluster}-bootstrap intervals ({args.n_boot} replicates)"
              + (f"; diff = run - {labels[ref_idx]} (paired), * = interval excludes 0" if do_diff else ""))
        print(table.to_string(index=False, float_format=fmt))

        crow = []
        if args.contrast and len(args.by) != 1:
            sys.exit("--contrast needs exactly one --by column")
        for a, b in args.contrast:
            missing = {a, b} - set(groups)
            if missing:
                sys.exit(f"--contrast: unknown group(s) {sorted(missing)}; groups are {list(groups)}")
            for m in metrics:
                sa, sb = boot[(a, m)], boot[(b, m)]
                for r, label in enumerate(labels):
                    va, vb = (table.loc[(table["run"] == label) & (table["metric"] == m)
                                        & (table[args.by[0]] == g), "value"].iloc[0] for g in (a, b))
                    d = sa[:, r] - sb[:, r]
                    lo, hi = np.nanpercentile(d, 2.5), np.nanpercentile(d, 97.5)
                    crow.append(dict(run=label, metric=m, contrast=f"{a} - {b}", diff=va - vb, lo=lo, hi=hi,
                                     sig="*" if lo > 0 or hi < 0 else ""))
        contrasts = pd.DataFrame(crow)
        for name, c in contrasts.groupby("contrast", sort=False) if len(contrasts) else []:
            print(f"\nGroup contrast {name} (independent resampling of the two groups):")
            print(c.to_string(index=False, float_format=fmt))

    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")
        if len(contrasts):
            path = os.path.splitext(args.csv)[0] + "_contrasts.csv"
            contrasts.to_csv(path, index=False)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
