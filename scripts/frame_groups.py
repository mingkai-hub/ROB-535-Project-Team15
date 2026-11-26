#!/usr/bin/env python3
"""Per-frame comparisons behind numbers quoted in the report text.

compare     Frame metric of several runs on the same frames (e.g. the *_argoverse_worst20 runs of
            different settings), joined with the primary cause from the failure-taxonomy labels.
            Writes PREFIX.csv (one row per frame) and PREFIX.txt (median per cause and run).
percentile  Rank of chosen frames within their condition of a full run, by frame metric
            (e.g. the "typical" day frame of Fig. 1a). Writes PATH (text).

Frame metrics are percentages of the frame's labelled pixels (all_<metric> / all_n).

Examples:
  A=$OUTPUT_DIR/argoverse_trainval; S=$OUTPUT_DIR/summaries
  python scripts/frame_groups.py compare $A/vitl_s1_h0_it32_argoverse_worst20 \\
      $A/vits_s1_h0_it32_argoverse_worst20 $A/vitl_s0.75_h0_it16_argoverse_worst20 \\
      $A/vitl_s1_h1_it32_argoverse_worst20 --metric bad10r10 --out $S/argoverse_worst20_by_setting
  python scripts/frame_groups.py percentile $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32 \\
      --keys zurich_city_11_b/001876 --metric d1 --out $S/fig1_typical_frame.txt
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load_run  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def frame_metric(run_dir, metric):
    _, f = load_run(run_dir)
    f = f.set_index(f["sequence"] + "/" + f["frame"])
    return f.assign(value=100 * f[f"all_{metric}"] / f["all_n"].clip(lower=1))


def compare(args):
    cols = {}
    for run in args.runs:
        cols[os.path.basename(run.rstrip("/"))] = frame_metric(run, args.metric)["value"]
    t = pd.DataFrame(cols)
    labels = pd.read_csv(args.labels).set_index("key")
    t = t.join(labels["primary"], how="left").rename_axis("key")
    t.round(3).to_csv(args.out + ".csv")
    lines = [f"Frame {args.metric.upper()} (%) per run, median over the frames of each primary cause "
             f"({len(t)} frames)", ""]
    med = t.groupby("primary").median(numeric_only=True)
    med.insert(0, "frames", t.groupby("primary").size())
    lines.append(med.round(2).to_string())
    with open(args.out + ".txt", "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {args.out}.csv, {args.out}.txt")


def percentile(args):
    f = frame_metric(args.run, args.metric)
    lines = []
    for key in args.keys:
        cond = f.loc[key, "condition"]
        g = f[f["condition"] == cond]["value"]
        pct = 100 * (g < f.loc[key, "value"]).mean()
        lines.append(f"{key}: frame {args.metric.upper()} {f.loc[key, 'value']:.2f}%, "
                     f"{pct:.1f}th percentile of {len(g)} {cond} frames (median {g.median():.2f}%)")
    with open(args.out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {args.out}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="frame metric of several runs, grouped by failure cause")
    c.add_argument("runs", nargs="+")
    c.add_argument("--metric", default="bad10r10", choices=["d1", "bad10r10", "bp3"])
    c.add_argument("--labels", default=os.path.join(REPO, "configs", "failure_taxonomy_labels.csv"))
    c.add_argument("--out", required=True, help="Output prefix")
    q = sub.add_parser("percentile", help="rank of chosen frames within their condition")
    q.add_argument("run")
    q.add_argument("--keys", nargs="+", required=True)
    q.add_argument("--metric", default="d1", choices=["d1", "bad10r10", "bp3"])
    q.add_argument("--out", required=True)
    args = p.parse_args()
    compare(args) if args.cmd == "compare" else percentile(args)


if __name__ == "__main__":
    main()
