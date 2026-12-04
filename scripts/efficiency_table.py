#!/usr/bin/env python3
"""Speed / accuracy table for a grid of runs (ViT size x input scale x GRU iterations).

One row per run (and per --by group) with runtime, peak GPU memory, pooled disparity
errors on mask "all", and pooled depth AbsRel per distance bin. Speed-up and error
deltas are relative to the reference run (default: ViT-L, scale 1, 32 iterations, no
hierarchical inference), computed within each --by group. All runs should cover the
same frames, so that the comparison is paired; a warning is printed otherwise.

Example:
  python scripts/efficiency_table.py $OUTPUT_DIR/dsec_train/*_dsec_eff200 --by condition --csv eff.csv
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import depth_table, disparity_table, load_run  # noqa: E402

KEEP = ["runtime_med_s", "peak_mem_max_gib", "EPE", "D1", "BAD3R10", "BAD10R10"]


def run_rows(run_dir, by):
    config, frames = load_run(run_dir)
    disp = disparity_table(frames, by)
    disp = disp[(disp["mask"] == "all") & (disp["agg"] == "pooled")]
    disp = disp[by + [c for c in KEEP if c in disp.columns]]
    depth = depth_table(frames, by)
    if "AbsRel" in depth.columns:
        wide = depth.pivot_table(index=by or None, columns="range_m", values="AbsRel", sort=False)
        if by:
            wide = wide.reset_index()
        else:  # no grouping: a single row
            wide = pd.DataFrame([wide.values.ravel()], columns=wide.columns)
        wide = wide.rename(columns={c: f"AbsRel_{c}m" for c in wide.columns if c not in by})
        disp = disp.merge(wide, on=by) if by else pd.concat(
            [disp.reset_index(drop=True), wide], axis=1)
    disp.insert(0, "run", config["run_name"])
    disp.insert(1, "vit", config["vit_size"])
    disp.insert(2, "scale", float(config["scale"]))
    disp.insert(3, "iters", int(config["iters"]))
    disp.insert(4, "hiera", int(config["hiera"]))
    disp.insert(5, "frames", frames.groupby(by).size().values if by else len(frames))
    keys = set(frames["sequence"].astype(str) + "/" + frames["frame"].astype(str))
    return config["dataset"], disp, keys


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--by", nargs="*", default=[], help="Metadata columns to group by, e.g. condition")
    p.add_argument("--ref", default="vitl:1:32:0", help="Reference run as vit:scale:iters:hiera")
    p.add_argument("--csv", help="Also write the table to this CSV")
    args = p.parse_args()

    tables, key_sets, datasets = [], [], set()
    for run_dir in sorted(args.run_dirs):
        dataset, table, keys = run_rows(run_dir, args.by)
        datasets.add(dataset)
        tables.append(table)
        key_sets.append((run_dir, keys))
    if len(datasets) > 1:
        sys.exit(f"Runs from several datasets: {sorted(datasets)}; summarize one dataset at a time")
    first_dir, first_keys = key_sets[0]
    for run_dir, keys in key_sets[1:]:
        if keys != first_keys:
            print(f"WARNING: {run_dir} covers {len(keys)} frames, {first_dir} {len(first_keys)}; "
                  "the comparison is not paired")

    table = pd.concat(tables, ignore_index=True)
    vit, scale, iters, hiera = args.ref.split(":")
    is_ref = ((table["vit"] == vit) & (table["scale"] == float(scale))
              & (table["iters"] == int(iters)) & (table["hiera"] == int(hiera)))
    if is_ref.any():
        ref_run = table.loc[is_ref, "run"].iloc[0]  # first match if several runs qualify
        print(f"reference run: {ref_run}")
        ref = table[table["run"] == ref_run]
        ref = ref.set_index(args.by) if args.by else ref
        def ref_of(col):
            if args.by:
                return table.set_index(args.by).index.map(ref[col]).to_numpy()
            return ref[col].iloc[0]
        table["speedup"] = ref_of("runtime_med_s") / table["runtime_med_s"]
        for col in ("D1", "BAD10R10"):
            if col in table.columns:
                table[f"d{col}_pp"] = table[col] - ref_of(col)
    else:
        print(f"WARNING: reference run {args.ref} not found; no speed-up / delta columns")

    table = table.sort_values(args.by + ["vit", "hiera", "scale", "iters"], ignore_index=True)
    head = ["run", "vit", "scale", "iters", "hiera", "frames"] + args.by
    tail = [c for c in ("speedup", "dD1_pp", "dBAD10R10_pp") if c in table.columns]
    absrel = [c for c in table.columns if c.startswith("AbsRel_")]
    middle = [c for c in KEEP if c in table.columns] + absrel
    table = table[head + middle + tail]
    with pd.option_context("display.width", 250, "display.max_columns", 60):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"wrote {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
