#!/usr/bin/env python3
"""Collapsed frames: how often the reference collapses, and whether other settings fix it.

A frame is *collapsed* when its D1 exceeds --threshold (default 20%): most of a dark scene
becomes one smooth, wrong surface. Two parts:

1. Full run (positional argument): collapsed frames per condition, the sequence holding most
   of them, their share of all D1 outliers of the condition, and D1 pooled over the
   remaining frames.
2. Reruns (--pairs REF:ALT ...): runs of the reference (REF) and of another setting (ALT) on
   the same frames, e.g. a --frames-file subset. Over the union of all pairs: the frames
   collapsed under REF and their D1 under ALT (fixed = ALT at or below the threshold), and
   frames that collapse under ALT only (new collapses).

Writes PREFIX.txt (the printed report) and PREFIX_frames.csv (the rerun frames) with --out.

Example (the report's numbers; see README):
  D=$OUTPUT_DIR/dsec_train
  python scripts/collapse_stats.py $D/vitl_s1_h0_it32 \\
      --pairs $D/vitl_s1_h0_it32_dsec_eff200:$D/vitl_s0.75_h0_it16_dsec_eff200 ... \\
      --out $OUTPUT_DIR/summaries/collapse_vitl_s0.75_h0_it16
"""
import argparse
import io
import os
import sys
from contextlib import redirect_stdout

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load_run  # noqa: E402


def frame_d1(run_dir):
    """Per-frame D1 (%) with condition and sequence, indexed by <sequence>/<frame>."""
    _, f = load_run(run_dir)
    f = f.set_index(f["sequence"] + "/" + f["frame"])
    return f.assign(D1=100 * f["all_d1"] / f["all_n"].clip(lower=1))[["sequence", "condition", "all_d1", "all_n", "D1"]]


def full_run(run_dir, threshold):
    f = frame_d1(run_dir)
    print(f"## {os.path.basename(run_dir.rstrip('/'))}: frames with D1 > {threshold:g}%")
    for cond, g in f.groupby("condition"):
        hit = g[g["D1"] > threshold]
        rest = g[g["D1"] <= threshold]
        top = hit["sequence"].value_counts()
        print(f"{cond:6s} {len(hit):4d} of {len(g):5d} frames"
              + (f"; most in {top.index[0]} ({top.iloc[0]})" if len(top) else "")
              + f"; {100 * hit['all_d1'].sum() / max(g['all_d1'].sum(), 1):.1f}% of the outliers"
              + f"; D1 {100 * g['all_d1'].sum() / g['all_n'].sum():.2f}% -> "
              + f"{100 * rest['all_d1'].sum() / rest['all_n'].sum():.2f}% without them")


def reruns(pairs, threshold):
    rows = []
    for pair in pairs:
        ref_dir, alt_dir = pair.split(":")
        ref, alt = frame_d1(ref_dir), frame_d1(alt_dir)
        j = ref.join(alt[["D1"]].rename(columns={"D1": "D1_alt"}), how="inner")
        rows.append(j.assign(subset=os.path.basename(ref_dir.rstrip("/")), alt_run=os.path.basename(alt_dir.rstrip("/"))))
    t = pd.concat(rows)
    t.index.name = "key"
    alt_names = sorted(set(t["alt_run"]))
    u = t.reset_index().drop_duplicates("key").set_index("key")  # each frame once
    print(f"\n## reruns: {len(u)} distinct frames from {len(pairs)} run pairs ({', '.join(alt_names)})")
    hit = u[u["D1"] > threshold].sort_values("D1", ascending=False)
    fixed = hit["D1_alt"] <= threshold
    print(f"collapsed under the reference: {len(hit)} ({hit['condition'].value_counts().to_dict()}); "
          f"at or below {threshold:g}% after the rerun: {int(fixed.sum())}; "
          f"highest D1 after the rerun: {hit['D1_alt'].max():.2f}%")
    print(hit[["condition", "D1", "D1_alt"]].round(2).to_string())
    new = u[(u["D1"] <= threshold) & (u["D1_alt"] > threshold)]
    print(f"new collapses (reference <= {threshold:g}%, rerun > {threshold:g}%): {len(new)} of "
          f"{int((u['D1'] <= threshold).sum())} frames")
    if len(new):
        print(new[["condition", "D1", "D1_alt"]].round(2).to_string())
    return t


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("full_run", help="Reference run over the whole dataset")
    p.add_argument("--pairs", nargs="*", default=[], metavar="REF:ALT",
                   help="Reference and alternative run directories on the same frames")
    p.add_argument("--threshold", type=float, default=20.0, help="Frame D1 (%%) above which a frame is collapsed")
    p.add_argument("--out", help="Output prefix for PREFIX.txt and PREFIX_frames.csv")
    args = p.parse_args()

    buf = io.StringIO()
    with redirect_stdout(buf):
        full_run(args.full_run, args.threshold)
        t = reruns(args.pairs, args.threshold) if args.pairs else None
    print(buf.getvalue(), end="")
    if args.out:
        with open(args.out + ".txt", "w") as fh:
            fh.write(buf.getvalue())
        if t is not None:
            t.round(4).to_csv(args.out + "_frames.csv")
        print(f"wrote {args.out}.txt" + (f", {args.out}_frames.csv" if t is not None else ""))


if __name__ == "__main__":
    main()
