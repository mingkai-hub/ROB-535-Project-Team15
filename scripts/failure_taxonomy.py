#!/usr/bin/env python3
"""Failure taxonomy for the highest-error frames: per-frame attributes and category counts.

Workflow
  1. Select the worst frames (scripts/select_cases.py), rerun them with --save-pred and
     render them (scripts/visualize.py).
  2. `attributes`: objective per-frame measurements that support the visual labels, i.e.
     where the outlier pixels lie (dark pixels, near bright light sources, near depth
     edges, far range), each next to the share of labelled pixels of that kind. With
     --alt (other configurations on the same frames, with --save-pred): the share of
     outliers on which all configurations agree with the reference (pointing to the
     ground truth or a shared model bias) and the share another configuration gets right.
  3. Label every frame by eye in configs/failure_taxonomy_labels.csv
     (key, primary, secondary, note) using the categories below.
  4. `summarize`: counts of primary (and any) categories per dataset / condition.

Categories (primary = the cause of most outlier pixels; secondary = another visible cause)
  low_light            dark regions: blurred or flattened disparity over a dark area
  glare_lights         headlights, street lights, sun / lens flare, blooming around lights
  overexposure         washed-out bright surfaces without texture (not a light source)
  reflective           windows, glass, wet road, shiny vehicle bodies
  thin_structures      poles, branches, wires, fences, see-through structures
  textureless          uniform walls, road or vegetation without a lighting problem
  occlusion_boundary   object boundaries and occluded regions (foreground fattening)
  spurious_blob        a large region of wrong (usually near) disparity that the image
                       content does not explain and another configuration largely fixes
  gt_artifact          the ground truth is wrong (misregistration, moving objects, a
                       smooth one-signed offset shared by all configurations)
  other

Examples:
  python scripts/failure_taxonomy.py attributes $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32_dsec_worst45 \\
      --out $OUTPUT_DIR/summaries/taxonomy_attributes_dsec.csv
  python scripts/failure_taxonomy.py summarize configs/failure_taxonomy_labels.csv \\
      --attributes $OUTPUT_DIR/summaries/taxonomy_attributes_*.csv --out $OUTPUT_DIR/summaries/taxonomy
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

from fseval.datasets import build_dataset, frame_key  # noqa: E402
from label_coverage import PredReader, depth_edges, unstable  # noqa: E402
from summarize import CONDITIONS_CSV  # noqa: E402

CATEGORIES = ["low_light", "glare_lights", "overexposure", "reflective", "thin_structures",
              "textureless", "occlusion_boundary", "spurious_blob", "gt_artifact", "other"]
DARK_LUMA = 16          # "dark" pixel
BRIGHT_LUMA = 245       # light source / saturated pixel; pixels within BRIGHT_RADIUS_PX are "near bright"
BRIGHT_RADIUS_PX = 15
FAR_M = {"dsec": 30.0, "argoverse": 50.0, "kitti2015": 30.0}


def outliers(pred, gt, metric):
    valid = gt > 0
    err = np.abs(pred - gt)
    if metric == "d1":
        return valid & (err > 3) & (err > 0.05 * gt), valid
    return valid & (err > 10) & (err > 0.1 * np.maximum(gt, 1)), valid


def attributes(args):
    with open(os.path.join(args.run_dir, "config.json")) as fh:
        config = json.load(fh)
    name = config["dataset"]
    metric = args.metric or ("bad10r10" if name == "argoverse" else "d1")
    reader = PredReader(args.run_dir)
    alt_readers = [PredReader(a) for a in args.alt]
    for a, rd in zip(args.alt, alt_readers):
        if set(rd.index) != set(reader.index):
            sys.exit(f"{a} has predictions for other frames than {args.run_dir}")
    extra = {"conditions_csv": CONDITIONS_CSV} if name == "dsec" else {}
    dataset = build_dataset(name, args.data_dir, config["split"], **extra)
    dataset.subset(frames=set(reader.index))
    k = 2 * BRIGHT_RADIUS_PX + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    rows = []
    for r in dataset.records:
        s = dataset.load(r)
        gt, pred = s["disp"], reader(frame_key(r)).astype(np.float32)
        luma = cv2.cvtColor(s["left"], cv2.COLOR_RGB2GRAY)
        bad, valid = outliers(pred, gt, metric)
        n_bad, n_valid = int(bad.sum()), int(valid.sum())
        z_gt = np.where(valid, s["focal"] * s["baseline"] / np.maximum(gt, 1e-6), 0)
        kinds = {
            "dark": luma < DARK_LUMA,
            "near_bright": cv2.dilate((luma >= BRIGHT_LUMA).astype(np.uint8), disk) > 0,
            "near_edge": depth_edges(pred),
            "far": z_gt > FAR_M.get(name, 30.0),
        }
        row = dict(key=frame_key(r), dataset=name, condition=s["meta"]["condition"], metric=metric,
                   outlier_pct=100 * n_bad / max(n_valid, 1), gt_density_pct=100 * n_valid / gt.size,
                   mean_luma=float(luma.mean()))
        for kind, m in kinds.items():
            row[f"{kind}_share_pct"] = 100 * int((bad & m).sum()) / max(n_bad, 1)   # of outliers
            row[f"{kind}_area_pct"] = 100 * int((valid & m).sum()) / max(n_valid, 1)  # of labelled px
        if alt_readers:
            alts = [rd(frame_key(r)).astype(np.float32) for rd in alt_readers]
            agree = np.logical_and.reduce([~unstable(pred, a) for a in alts])
            fixed = np.logical_or.reduce([~outliers(a, gt, metric)[0] for a in alts])
            row["models_agree_share_pct"] = 100 * int((bad & agree).sum()) / max(n_bad, 1)
            row["fixed_by_alt_share_pct"] = 100 * int((bad & fixed).sum()) / max(n_bad, 1)
        rows.append(row)
    table = pd.DataFrame(rows).sort_values(["condition", "outlier_pct"], ascending=[True, False])
    table.to_csv(args.out, index=False, float_format="%.2f")
    with pd.option_context("display.width", 250, "display.max_rows", 200):
        print(table.to_string(index=False, float_format=lambda v: f"{v:.1f}"))
    print(f"\nwrote {args.out} ({len(table)} frames, outliers = {metric})")


def summarize(args):
    labels = pd.read_csv(args.labels, dtype=str).fillna("")
    unknown = set(labels["primary"]) - set(CATEGORIES) | (set(labels["secondary"]) - set(CATEGORIES) - {""})
    if unknown:
        sys.exit(f"Unknown categories in {args.labels}: {sorted(unknown)}")
    attrs = pd.concat([pd.read_csv(p, dtype={"key": str}) for p in args.attributes], ignore_index=True)
    t = labels.merge(attrs, on="key", how="left", validate="one_to_one")
    missing = t["dataset"].isna().sum()
    if missing:
        sys.exit(f"{missing} labelled frames have no attributes row")
    t["group"] = np.where(t["dataset"] == "dsec", "DSEC " + t["condition"], t["dataset"].str.capitalize())
    primary = pd.crosstab(t["group"], t["primary"]).reindex(columns=CATEGORIES, fill_value=0)
    long = pd.concat([t[["group", "primary"]].rename(columns={"primary": "category"}),
                      t.loc[t["secondary"] != "", ["group", "secondary"]].rename(columns={"secondary": "category"})])
    any_ = pd.crosstab(long["group"], long["category"]).reindex(columns=CATEGORIES, fill_value=0)
    primary = primary.loc[:, (primary.sum() > 0) | (any_.sum() > 0)]
    any_ = any_[primary.columns]
    print("Primary category (frames):")
    print(primary.assign(frames=primary.sum(axis=1)).to_string())
    print("\nPrimary or secondary (frames):")
    print(any_.to_string())
    att_cols = [c for c in t.columns if c.endswith("_share_pct") or c.endswith("_area_pct")]
    print("\nMedian attributes per primary category:")
    print(t.groupby("primary")[["outlier_pct"] + att_cols].median().round(1).to_string())
    primary.to_csv(args.out + "_primary.csv")
    any_.to_csv(args.out + "_any.csv")
    t.to_csv(args.out + "_frames.csv", index=False, float_format="%.2f")
    print(f"\nwrote {args.out}_primary.csv, {args.out}_any.csv, {args.out}_frames.csv")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("attributes", help="Per-frame outlier attributes for a run with --save-pred")
    a.add_argument("run_dir")
    a.add_argument("--metric", choices=["d1", "bad10r10"], help="Default: bad10r10 on Argoverse, else d1")
    a.add_argument("--alt", nargs="*", default=[], help="Other runs on the same frames (with --save-pred)")
    a.add_argument("--out", required=True)
    a.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    s = sub.add_parser("summarize", help="Count labelled categories per dataset / condition")
    s.add_argument("labels")
    s.add_argument("--attributes", nargs="+", required=True)
    s.add_argument("--out", required=True, help="Output prefix")
    args = p.parse_args()
    attributes(args) if args.cmd == "attributes" else summarize(args)


if __name__ == "__main__":
    main()
