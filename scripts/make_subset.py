#!/usr/bin/env python3
"""Pick a fixed, evenly spaced frame subset of a dataset and write it as a --frames-file.

Frames are taken in dataset order (sequence, then frame), so the subset covers every
sequence in proportion to its length. With --per-condition, each condition (e.g. DSEC
day / dusk / night) contributes the same number of frames; otherwise --count frames are drawn
from the whole dataset. Apply the same --stride as the main run to keep the subset a
subset of the main run's frames (useful to check that it is representative).

Examples:
  python scripts/make_subset.py --dataset dsec --per-condition 100 --out configs/subsets/dsec_cov300.txt
  python scripts/make_subset.py --dataset argoverse --stride 2 --count 150 --out configs/subsets/argoverse_eff150.txt
"""
import argparse
import os
import sys
from collections import Counter, defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fseval.datasets import build_dataset, frame_key  # noqa: E402

DEFAULT_SPLIT = {"kitti2015": "train", "dsec": "train", "argoverse": "trainval"}


def evenly_spaced(items, n):
    """n items at the centers of n equal-width slices of `items` (all of them if n >= len)."""
    if n >= len(items):
        return list(items)
    return [items[int((i + 0.5) * len(items) / n)] for i in range(n)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=sorted(DEFAULT_SPLIT))
    p.add_argument("--split")
    p.add_argument("--stride", type=int, default=1, help="Stride applied before sampling")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--count", type=int, help="Total number of frames")
    group.add_argument("--per-condition", type=int, help="Number of frames per condition")
    p.add_argument("--out", required=True, help="Output text file, one <sequence>/<frame> per line")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    p.add_argument("--conditions-csv", default=os.path.join(REPO, "configs", "dsec_conditions.csv"))
    args = p.parse_args()
    if not args.data_dir:
        p.error("--data-dir not set (or source slurm/common.sh)")

    split = args.split or DEFAULT_SPLIT[args.dataset]
    extra = {"conditions_csv": args.conditions_csv} if args.dataset == "dsec" else {}
    records = build_dataset(args.dataset, args.data_dir, split, **extra).subset(stride=args.stride).records

    if args.per_condition:
        by_condition = defaultdict(list)
        for r in records:
            by_condition[r["condition"]].append(r)
        picked = [r for cond in sorted(by_condition)
                  for r in evenly_spaced(by_condition[cond], args.per_condition)]
    else:
        picked = evenly_spaced(records, args.count)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as fh:
        fh.writelines(frame_key(r) + "\n" for r in picked)

    per_cond = Counter(r["condition"] for r in picked)
    n_seq = len({r["sequence"] for r in picked})
    n_seq_all = len({r["sequence"] for r in records})
    print(f"{args.out}: {len(picked)} of {len(records)} frames, {n_seq}/{n_seq_all} sequences, "
          f"per condition: {dict(per_cond)}")


if __name__ == "__main__":
    main()
