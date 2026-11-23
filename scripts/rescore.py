#!/usr/bin/env python3
"""Recompute the per-frame metrics of a finished run from its saved predictions.

Used when fseval/metrics.py gains new statistics after a run was made (e.g. the
Argoverse bad{T}r10 counts): no GPU and no new inference are needed, but the run must
have been made with --save-pred. Metadata, runtime and memory columns are kept from the
original CSV; every metric column is recomputed on the CPU.

Safety: metric columns that already existed are compared with the original values
(counts must match exactly, float sums to a relative 1e-4). On any mismatch nothing is
written. Otherwise each original CSV is kept as metrics_shard<K>of<N>.csv.orig (which
scripts/summarize.py ignores) and replaced by the rescored one.

Example:
  python scripts/rescore.py $OUTPUT_DIR/kitti2015_train/vitl_s1_h0_it32
"""
import argparse
import csv
import glob
import io
import json
import os
import shutil
import sys
import time
import zipfile

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fseval.datasets import build_dataset, frame_key  # noqa: E402
from fseval.metrics import frame_metrics  # noqa: E402

REL_TOL = 1e-4


def same_value(old, new):
    """Compare an original CSV string with a recomputed value."""
    if isinstance(new, int):
        return float(old) == new
    old = float(old)
    return abs(old - new) <= REL_TOL * max(abs(old), abs(new), 1e-6)


def rescore_shard(csv_path, pred_path, dataset, records, max_disp):
    """Return (fieldnames, rows, n_checked, mismatches) for one shard."""
    with open(csv_path, newline="") as fh:
        old_rows = list(csv.DictReader(fh))
    rows, mismatches, n_checked = [], [], 0
    with zipfile.ZipFile(pred_path) as preds:
        for old in old_rows:
            key = f"{old['sequence']}/{old['frame']}"
            sample = dataset.load_gt(records[key])
            pred = np.load(io.BytesIO(preds.read(key + ".npy")))
            masks = {k: torch.from_numpy(v) for k, v in sample["masks"].items()}
            new = frame_metrics(torch.from_numpy(pred), torch.from_numpy(sample["disp"]), masks,
                                sample["focal"], sample["baseline"], dataset.depth_bins,
                                max_disp=max_disp)
            for col in new.keys() & old.keys():
                n_checked += 1
                if not same_value(old[col], new[col]):
                    mismatches.append((key, col, old[col], new[col]))
            row = {c: v for c, v in old.items() if c not in new}  # metadata, runtime, memory
            row.update(new)
            rows.append(row)
    return list(rows[0]), rows, n_checked, mismatches


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--data-dir", help="Default: the data dir recorded in config.json")
    p.add_argument("--dry-run", action="store_true", help="Check and report, write nothing")
    args = p.parse_args()

    with open(os.path.join(args.run_dir, "config.json")) as fh:
        config = json.load(fh)
    extra = {"conditions_csv": config.get("conditions_csv")} if config["dataset"] == "dsec" else {}
    dataset = build_dataset(config["dataset"], args.data_dir or config["data_dir"], config["split"], **extra)
    records = {frame_key(r): r for r in dataset.records}

    csv_paths = sorted(glob.glob(os.path.join(args.run_dir, "metrics_shard*.csv")))
    if not csv_paths:
        sys.exit(f"No finished shards in {args.run_dir}")
    results = []
    for csv_path in csv_paths:
        pred_path = csv_path.replace("metrics_", "pred_")[:-len(".csv")] + ".zip"
        if not os.path.exists(pred_path):
            sys.exit(f"{pred_path} missing: this run was not made with --save-pred")
        fields, rows, n_checked, mismatches = rescore_shard(
            csv_path, pred_path, dataset, records, int(config["max_disp"]))
        print(f"{os.path.basename(csv_path)}: {len(rows)} frames, {n_checked} existing values "
              f"checked, {len(mismatches)} mismatches")
        for m in mismatches[:10]:
            print("  mismatch", m)
        if mismatches:
            sys.exit("Recomputed metrics differ from the original run; nothing written")
        results.append((csv_path, fields, rows))

    if args.dry_run:
        print("dry run: nothing written")
        return
    for csv_path, fields, rows in results:
        backup = csv_path + ".orig"
        if not os.path.exists(backup):  # keep the very first original
            shutil.copy2(csv_path, backup)
        with open(csv_path + ".part", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        os.replace(csv_path + ".part", csv_path)
        print(f"wrote {csv_path} ({len(fields)} columns; original kept as {os.path.basename(backup)})")
    config.setdefault("rescored", []).append(time.strftime("%Y-%m-%dT%H:%M:%S"))
    with open(os.path.join(args.run_dir, "config.json"), "w") as fh:
        json.dump(config, fh, indent=2)


if __name__ == "__main__":
    main()
