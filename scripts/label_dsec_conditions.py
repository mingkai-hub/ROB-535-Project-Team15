#!/usr/bin/env python3
"""Label DSEC sequences as day, dusk or night from image brightness, with a visual check.

For every sequence, the mean luma (0-255) of up to --samples evenly spaced left images
is computed. Sequences are split into day and night at the largest gap in the sorted
per-sequence values (the two are well separated), unless --threshold is given. Manual
labels in configs/dsec_conditions_overrides.csv (columns: sequence,condition[,note]) take
precedence; this is how the dusk sequences (twilight with street lights on) are labelled,
because their mean luma overlaps the day range.

Summaries re-read the labels from configs/dsec_conditions.csv (scripts/summarize.py), so
relabelling sequences does not require rerunning the evaluation.

Outputs:
  configs/dsec_conditions.csv             sequence,condition,mean_luma,frames,source  (read by Dsec)
  <out-root>/dsec_conditions_sheet.jpg    one thumbnail per sequence with its label, to verify

Example:
  python scripts/label_dsec_conditions.py
"""
import argparse
import csv
import glob
import os
import sys

import cv2
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fseval.io import ZipReader, decode_rgb  # noqa: E402


def sequence_luma(zips, left_zip, samples):
    names = sorted(zips.namelist(left_zip))
    picks = [names[i] for i in np.linspace(0, len(names) - 1, min(samples, len(names))).astype(int)]
    lumas, middle = [], None
    for k, name in enumerate(picks):
        rgb = decode_rgb(zips.read(left_zip, name))
        lumas.append(float(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).mean()))
        if k == len(picks) // 2:
            middle = rgb
    return float(np.mean(lumas)), middle, len(names)


def largest_gap_threshold(values):
    v = np.sort(np.asarray(values))
    gaps = np.diff(v)
    i = int(np.argmax(gaps))
    return float((v[i] + v[i + 1]) / 2), float(gaps[i])


def contact_sheet(items, path, cols=7, thumb_w=288):
    thumbs = []
    for seq, label, luma, rgb in items:
        h = int(rgb.shape[0] * thumb_w / rgb.shape[1])
        t = cv2.cvtColor(cv2.resize(rgb, (thumb_w, h)), cv2.COLOR_RGB2BGR)
        color = {"night": (0, 200, 255), "dusk": (255, 120, 255)}.get(label, (0, 255, 0))  # BGR
        cv2.rectangle(t, (0, 0), (thumb_w, 22), (0, 0, 0), -1)
        cv2.putText(t, f"{seq} {label} {luma:.0f}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        thumbs.append(t)
    h, w = thumbs[0].shape[:2]
    rows = (len(thumbs) + cols - 1) // cols
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for k, t in enumerate(thumbs):
        r, c = divmod(k, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = t[:h, :w]
    cv2.imwrite(path, sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    p.add_argument("--out-root", default=os.environ.get("OUTPUT_DIR"))
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--threshold", type=float, help="Fixed luma threshold instead of the largest gap")
    p.add_argument("--csv", default=os.path.join(REPO, "configs", "dsec_conditions.csv"))
    p.add_argument("--overrides", default=os.path.join(REPO, "configs", "dsec_conditions_overrides.csv"))
    args = p.parse_args()

    zips = ZipReader()
    rows, items = [], []
    for seq_dir in sorted(glob.glob(os.path.join(args.data_dir, "dsec", "train", "*", ""))):
        seq = os.path.basename(os.path.normpath(seq_dir))
        left_zip = os.path.join(seq_dir, "images", "left.zip")
        if not os.path.exists(left_zip):
            print(f"WARNING: {seq}: no images/left.zip yet, skipped")
            continue
        luma, middle, n = sequence_luma(zips, left_zip, args.samples)
        rows.append(dict(sequence=seq, mean_luma=round(luma, 2), frames=n))
        items.append([seq, None, luma, middle])

    if args.threshold is not None:
        threshold, gap = args.threshold, float("nan")
    else:
        threshold, gap = largest_gap_threshold([r["mean_luma"] for r in rows])
    overrides = {}
    if os.path.exists(args.overrides):
        with open(args.overrides) as fh:
            overrides = {r["sequence"]: r["condition"] for r in csv.DictReader(fh)}
    for r, item in zip(rows, items):
        auto = "night" if r["mean_luma"] < threshold else "day"
        r["condition"] = overrides.get(r["sequence"], auto)
        r["source"] = "override" if r["sequence"] in overrides else "luma"
        item[1] = r["condition"]

    os.makedirs(os.path.dirname(args.csv), exist_ok=True)
    with open(args.csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["sequence", "condition", "mean_luma", "frames", "source"])
        writer.writeheader()
        writer.writerows(rows)
    sheet = os.path.join(args.out_root, "dsec_conditions_sheet.jpg")
    contact_sheet(items, sheet)

    print(f"threshold {threshold:.1f} (largest gap {gap:.1f})")
    for r in sorted(rows, key=lambda r: r["mean_luma"]):
        print(f"  {r['sequence']:<20} {r['condition']:<6} luma {r['mean_luma']:6.1f}  frames {r['frames']:4d}  {r['source']}")
    for cond in sorted({r["condition"] for r in rows}):
        sel = [r for r in rows if r["condition"] == cond]
        print(f"{cond}: {len(sel)} sequences, {sum(r['frames'] for r in sel)} frames")
    print(f"wrote {args.csv} and {sheet}")


if __name__ == "__main__":
    main()
