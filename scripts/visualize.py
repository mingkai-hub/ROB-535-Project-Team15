#!/usr/bin/env python3
"""Render qualitative figures (image / prediction / ground truth / errors) for a run.

Needs a run produced with --save-pred. Each figure is a 2x2 panel:
  left image                    | predicted disparity
  ground-truth disparity         | error classes on valid ground truth:
  (sparse points enlarged)       |   green  ok
                                 |   orange D1 outlier   (> 3 px and > 5% of d_gt)
                                 |   red    also bad10r10 (> 10 px and > 10% of max(d_gt, 1))
Prediction and ground truth share one color scale (turbo, near = warm).

Frames are chosen explicitly (--frames / --frames-file) or ranked by a per-frame rate
from the metrics CSVs (--worst / --best N, e.g. for a failure taxonomy); otherwise the
first --limit frames of the prediction archive are drawn.

Examples:
  python scripts/visualize.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32_stride100_limit30 --limit 6
  python scripts/visualize.py RUN_DIR --worst 10 --metric bad10r10 --mask all
  python scripts/visualize.py RUN_DIR --frames zurich_city_00_a/000120 --out figures/
"""
import argparse
import glob
import io
import json
import os
import sys
import zipfile

import cv2
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from fseval.datasets import build_dataset, frame_key  # noqa: E402

PANEL_W = 960
GREEN, ORANGE, RED = (0, 200, 0), (0, 165, 255), (0, 0, 255)  # BGR


def load_predictions(run_dir):
    """Map '<sequence>/<frame>' -> (zip path, member) for every saved prediction."""
    index = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "pred_shard*.zip"))):
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                index[name[:-len(".npy")]] = (path, name)
    if not index:
        sys.exit(f"No pred_shard*.zip in {run_dir}; rerun run_eval.py with --save-pred")
    return index


def read_prediction(entry):
    path, name = entry
    with zipfile.ZipFile(path) as zf:
        return np.load(io.BytesIO(zf.read(name)))


def rank_frames(run_dir, metric, mask, n, worst):
    """Return frame keys sorted by the per-frame rate {mask}_{metric} / {mask}_n."""
    paths = sorted(glob.glob(os.path.join(run_dir, "metrics_shard*.csv")))
    frames = pd.concat([pd.read_csv(p, dtype={"frame": str, "sequence": str}) for p in paths])
    frames = frames[frames[f"{mask}_n"] > 0]
    rate = frames[f"{mask}_{metric}"] / frames[f"{mask}_n"]
    order = rate.sort_values(ascending=not worst).index[:n]
    return [f"{s}/{f}" for s, f in zip(frames.loc[order, "sequence"], frames.loc[order, "frame"])]


def colorize(disp, vmax):
    x = np.clip(disp / max(vmax, 1e-6), 0, 1)
    return cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_TURBO)


def label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(img, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def render(sample, pred):
    left = cv2.cvtColor(sample["left"], cv2.COLOR_RGB2BGR)
    gt = sample["disp"]
    valid = sample["masks"]["all"]
    err = np.abs(pred - gt)
    d1 = valid & (err > 3) & (err > 0.05 * gt)
    bad10 = valid & (err > 10) & (err > 0.1 * np.maximum(gt, 1))
    vmax = float(np.percentile(gt[valid], 99)) if valid.any() else float(np.percentile(pred, 99))

    # Sparse ground truth (e.g. Argoverse, ~1% of pixels) is enlarged to stay visible.
    density = valid.mean()
    k = 1 if density > 0.2 else (3 if density > 0.03 else 7)
    grow = (lambda m: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) if k > 1 else (lambda m: m)
    dim = (left * 0.35).astype(np.uint8)

    gt_panel = dim.copy()
    gt_color = colorize(cv2.dilate(gt, np.ones((k, k), np.float32)) if k > 1 else gt, vmax)
    shown = grow(valid)
    gt_panel[shown] = gt_color[shown]

    err_panel = dim.copy()
    for m, color in ((valid, GREEN), (d1, ORANGE), (bad10, RED)):
        err_panel[grow(m)] = color

    n = max(int(valid.sum()), 1)
    stats = (f"EPE {err[valid].mean() if valid.any() else float('nan'):.2f}px  "
             f"D1 {100 * d1.sum() / n:.1f}%  bad10r10 {100 * bad10.sum() / n:.1f}%  "
             f"GT density {100 * density:.1f}%")
    panels = [label(left, "left image"), label(colorize(pred, vmax), f"prediction (0-{vmax:.0f} px)"),
              label(gt_panel, "ground truth"), label(err_panel, "errors: ok / D1 / bad10r10")]
    h, w = gt.shape
    size = (PANEL_W, int(round(h * PANEL_W / w)))
    panels = [cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in panels]
    grid = np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])

    meta = sample["meta"]
    title = f"{meta['dataset']} {meta['sequence']}/{meta['frame']} [{meta.get('condition', '')}]  {stats}"
    header = np.zeros((40, grid.shape[1], 3), np.uint8)
    cv2.putText(header, title, (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([header, grid])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dir")
    p.add_argument("--frames", nargs="*", default=[], help="Frame keys '<sequence>/<frame>'")
    p.add_argument("--frames-file", help="Text file with one frame key per line")
    p.add_argument("--worst", type=int, default=0, help="Draw the N frames with the highest rate")
    p.add_argument("--best", type=int, default=0, help="Draw the N frames with the lowest rate")
    p.add_argument("--metric", default="d1", help="Rate used for --worst/--best (d1, bp3, bad10r10, ...)")
    p.add_argument("--mask", default="all", help="Mask used for --worst/--best")
    p.add_argument("--limit", type=int, default=8, help="Frames to draw when none are selected")
    p.add_argument("--out", help="Output directory (default: RUN_DIR/vis)")
    args = p.parse_args()

    with open(os.path.join(args.run_dir, "config.json")) as fh:
        config = json.load(fh)
    preds = load_predictions(args.run_dir)

    keys = list(args.frames)
    if args.frames_file:
        with open(args.frames_file) as fh:
            keys += [line.strip() for line in fh if line.strip()]
    if args.worst:
        keys += rank_frames(args.run_dir, args.metric, args.mask, args.worst, worst=True)
    if args.best:
        keys += rank_frames(args.run_dir, args.metric, args.mask, args.best, worst=False)
    if not keys:
        keys = sorted(preds)[:args.limit]
    keys = list(dict.fromkeys(keys))  # de-duplicate, keep order
    missing = [k for k in keys if k not in preds]
    if missing:
        print(f"WARNING: no saved prediction for {len(missing)} frame(s), e.g. {missing[:3]}")
    keys = [k for k in keys if k in preds]

    extra = {"conditions_csv": config.get("conditions_csv")} if config["dataset"] == "dsec" else {}
    dataset = build_dataset(config["dataset"], config["data_dir"], config["split"], **extra)
    dataset.subset(frames=set(keys))
    by_key = {frame_key(r): r for r in dataset.records}

    out_dir = args.out or os.path.join(args.run_dir, "vis")
    os.makedirs(out_dir, exist_ok=True)
    for key in keys:
        sample = dataset.load(by_key[key])
        fig = render(sample, read_prediction(preds[key]))
        path = os.path.join(out_dir, key.replace("/", "_") + ".jpg")
        cv2.imwrite(path, fig, [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
