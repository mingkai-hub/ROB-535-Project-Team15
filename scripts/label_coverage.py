#!/usr/bin/env python3
"""DSEC label coverage: where is there no ground truth, and what does that hide?

DSEC ground truth is accumulated LiDAR kept only where it agrees with SGM, so pixels that
are hard for classical matching may stay unlabelled, more so at night. From saved
predictions on a fixed frame subset (scripts/make_subset.py --per-condition), this script
measures inside the LiDAR field of view (pixels labelled in >= --fov-min of the frames,
after smoothing the labelling frequency over 31 x 31 px):

  coverage       share of pixels with ground truth, by predicted distance, by image
                 brightness (luma of the left image) and near / away from depth edges
  error          D1 and BAD10R10 outlier rates of the reference run on labelled pixels,
                 by the same factors
  instability    share of pixels where the reference prediction and an alternative one
                 (--alt: other input scale or other ViT) differ by > 3 px and > 5%, on
                 labelled pixels and on unlabelled pixels predicted closer than 50 m.
                 A label-free difficulty proxy, checked on labelled pixels: outlier rate
                 among unstable vs. stable pixels, and the share of outliers it flags.
  adjusted D1    D1 re-weighted from labelled pixels to all pixels predicted within 50 m,
                 assuming that within a stratum (distance bin x luma bin x stable or not)
                 unlabelled pixels fail as often as labelled ones. A sensitivity estimate
                 of what the coverage gap could hide, not a measurement.

All ratios are pooled over pixels; 95% intervals come from a sequence-level bootstrap
within each condition. Outputs (with --out PREFIX):
  PREFIX_frames.csv    per frame x factor x bin counts (everything else derives from it)
  PREFIX_summary.csv   value [lo, hi] for every reported quantity
  PREFIX_fov.png       the field-of-view mask used

Example:
  python scripts/label_coverage.py $OUTPUT_DIR/dsec_train/vitl_s1_h0_it32_dsec_cov300 \\
      --alt $OUTPUT_DIR/dsec_train/vitl_s0.75_h0_it16_dsec_cov300 $OUTPUT_DIR/dsec_train/vits_s1_h0_it32_dsec_cov300 \\
      --out $OUTPUT_DIR/summaries/coverage
"""
import argparse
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
sys.path.insert(0, os.path.join(REPO, "scripts"))

from fseval.datasets import build_dataset, frame_key  # noqa: E402
from fseval.io import decode_rgb  # noqa: E402
from summarize import CONDITIONS_CSV  # noqa: E402
from visualize import load_predictions  # noqa: E402

Z_EDGES = [5, 10, 20, 30, 40, 50]            # predicted depth bins (m); last bin = 50+
Z_NAMES = ["0-5", "5-10", "10-20", "20-30", "30-40", "40-50", "50+"]
NEAR_BINS = len(Z_EDGES)                      # bins 0..5 are closer than 50 m
L_EDGES = [8, 16, 32, 64, 128, 250]          # luma bins; last bin = saturated
L_NAMES = ["0-8", "8-16", "16-32", "32-64", "64-128", "128-250", "250+"]
EDGE_NAMES = ["away", "near edge"]
EDGE_GRAD_PX = 2.0                            # |grad disparity| (px per px) marking a depth edge
EDGE_DILATE_PX = 3
FACTORS = {"zpred": Z_NAMES, "luma": L_NAMES, "edge": EDGE_NAMES}


class PredReader:
    """Read saved predictions, keeping the shard zips open."""

    def __init__(self, run_dir):
        self.index = load_predictions(run_dir)
        self.zips = {}

    def __call__(self, key):
        path, name = self.index[key]
        if path not in self.zips:
            self.zips[path] = zipfile.ZipFile(path)
        return np.load(io.BytesIO(self.zips[path].read(name)))


def unstable(ref, alt):
    diff = np.abs(ref - alt)
    return (diff > 3) & (diff > 0.05 * ref)


def depth_edges(disp):
    gy, gx = np.gradient(disp)
    edge = np.hypot(gx, gy) > EDGE_GRAD_PX
    k = 2 * EDGE_DILATE_PX + 1
    return cv2.dilate(edge.astype(np.uint8), np.ones((k, k), np.uint8)) > 0


def frame_counts(gt, ref, alts, luma, fov, fb):
    """Per-factor-bin counts and the joint strata used for the adjusted D1."""
    lab = (gt > 0) & fov
    err = np.abs(ref - gt)
    d1 = lab & (err > 3) & (err > 0.05 * gt)
    bad10 = lab & (err > 10) & (err > 0.1 * np.maximum(gt, 1))
    zpred = fb / np.maximum(ref, 1e-3)
    zbin = np.digitize(zpred, Z_EDGES)
    near = fov & (zbin < NEAR_BINS)
    unlab_near = near & ~lab
    factor_idx = {"zpred": zbin, "luma": np.digitize(luma, L_EDGES), "edge": depth_edges(ref).astype(int)}
    flags = [unstable(ref, a) for a in alts]

    masks = {"n_fov": fov, "n_lab": lab, "n_d1": d1, "n_bad10": bad10, "n_unlab_near": unlab_near}
    for k, u in enumerate(flags):
        masks[f"u{k}_lab"] = lab & u
        masks[f"u{k}_lab_d1"] = d1 & u
        masks[f"u{k}_unlab_near"] = unlab_near & u
    tables = {}
    for factor, idx in factor_idx.items():
        size = len(FACTORS[factor])
        tables[factor] = {name: np.bincount(idx[m], minlength=size)[:size] for name, m in masks.items()}

    # Joint strata over pixels closer than 50 m: zbin (6) x luma bin (7) x unstable (2),
    # per alternative: counts of labelled, labelled D1, unlabelled pixels.
    n_cells = NEAR_BINS * len(L_NAMES) * 2
    strata = np.zeros((len(alts), 3, n_cells), np.int64)
    for k, u in enumerate(flags):
        cell = (zbin * len(L_NAMES) + factor_idx["luma"]) * 2 + u
        for j, m in enumerate((near & lab, near & d1, unlab_near)):
            strata[k, j] = np.bincount(cell[m], minlength=n_cells)[:n_cells]
    return tables, strata


def boot_weights(n, n_boot, rng):
    """Bootstrap weights ((n_boot + 1) x n); row 0 is all ones (the point estimate)."""
    w = rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(float)
    return np.vstack([np.ones(n), w])


def ratio(w, num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ num) / (w @ den)


def adjusted_d1(w, strata, min_px):
    """(adjusted D1, measured D1) in % per bootstrap row.

    strata: (seqs, 3, cells) labelled n / D1 / unlabelled n. Cells with fewer than min_px
    labelled pixels borrow the rate of their stability class.
    """
    lab, d1, unl = (np.einsum("bs,sc->bc", w, strata[:, j]) for j in range(3))
    with np.errstate(invalid="ignore", divide="ignore"):
        rate = d1 / lab
        cls = np.arange(lab.shape[1]) % 2                      # 0 stable, 1 unstable
        fallback = np.stack([d1[:, cls == c].sum(1) / lab[:, cls == c].sum(1) for c in (0, 1)], 1)
        rate = np.where(lab >= min_px, rate, fallback[:, cls])
        rate = np.nan_to_num(rate)
        total = lab + unl
        return 100 * (rate * total).sum(1) / total.sum(1), 100 * d1.sum(1) / lab.sum(1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ref", help="Reference run directory (with --save-pred)")
    p.add_argument("--alt", nargs="+", required=True, help="Alternative runs on the same frames (with --save-pred)")
    p.add_argument("--out", required=True, help="Output prefix, e.g. $OUTPUT_DIR/summaries/coverage")
    p.add_argument("--fov-min", type=float, default=0.05,
                   help="Field of view = pixels labelled in at least this share of the frames")
    p.add_argument("--min-stratum-px", type=int, default=2000)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    args = p.parse_args()

    with open(os.path.join(args.ref, "config.json")) as fh:
        config = json.load(fh)
    if config["dataset"] != "dsec":
        sys.exit("label_coverage.py is written for DSEC")
    ref_reader = PredReader(args.ref)
    alt_readers = [PredReader(a) for a in args.alt]
    alt_names = []
    for a in args.alt:
        with open(os.path.join(a, "config.json")) as fh:
            c = json.load(fh)
        alt_names.append(f"{c['vit_size']}_s{c['scale']:g}_it{c['iters']}")
    keys = set(ref_reader.index)
    for name, r in zip(alt_names, alt_readers):
        if set(r.index) != keys:
            sys.exit(f"{name} has predictions for other frames than the reference run")

    dataset = build_dataset("dsec", args.data_dir, "train", conditions_csv=CONDITIONS_CSV)
    dataset.subset(frames=keys)
    records = dataset.records
    print(f"{len(records)} frames; reference {config['run_name']}; alternatives {alt_names}", flush=True)

    # Pass 1: field of view from how often each pixel is labelled.
    count = None
    for r in records:
        valid = dataset.load_gt(r)["disp"] > 0
        count = valid.astype(np.int32) if count is None else count + valid
    # Smooth the labelling frequency (31 px box) so the mask is one region, not speckle.
    freq = cv2.blur(count.astype(np.float32) / len(records), (31, 31))
    fov = freq >= args.fov_min
    print(f"field of view: {100 * fov.mean():.1f}% of the image (labelled in >= {args.fov_min:.0%} of frames, "
          f"31 px smoothing); {100 * (count > 0)[fov].mean():.1f}% of it labelled at least once")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    cv2.imwrite(args.out + "_fov.png", (fov * 255).astype(np.uint8))

    # Pass 2: per-frame counts.
    rows, strata, seqs, conds = [], [], [], []
    for i, r in enumerate(records):
        key = frame_key(r)
        gt_sample = dataset.load_gt(r)
        luma = cv2.cvtColor(decode_rgb(dataset.zips.read(r["left_zip"], r["frame"] + ".png")), cv2.COLOR_RGB2GRAY)
        ref = ref_reader(key).astype(np.float32)
        alts = [rd(key).astype(np.float32) for rd in alt_readers]
        tables, s = frame_counts(gt_sample["disp"], ref, alts, luma, fov, r["focal"] * r["baseline"])
        meta = dict(sequence=r["sequence"], frame=r["frame"], condition=r["condition"])
        for factor, t in tables.items():
            for b, name in enumerate(FACTORS[factor]):
                rows.append(dict(meta, factor=factor, bin=name, **{c: int(v[b]) for c, v in t.items()}))
        strata.append(s)
        seqs.append(r["sequence"])
        conds.append(r["condition"])
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(records)} frames", flush=True)
    frames = pd.DataFrame(rows)
    frames.to_csv(args.out + "_frames.csv", index=False)
    strata = np.stack(strata)                     # (frames, alts, 3, cells)

    # Bootstrap per condition over sequences.
    rng = np.random.default_rng(args.seed)
    out = []

    def add(cond, quantity, factor, bin_, alt, stats, n_seq):
        out.append(dict(condition=cond, quantity=quantity, factor=factor, bin=bin_, alt=alt,
                        value=stats[0], lo=np.nanpercentile(stats[1:], 2.5),
                        hi=np.nanpercentile(stats[1:], 97.5), sequences=n_seq))

    seqs, conds = np.array(seqs), np.array(conds)
    for cond in sorted(set(conds)):
        cseqs = sorted(set(seqs[conds == cond]))
        w = boot_weights(len(cseqs), args.n_boot, rng)
        sub = frames[frames["condition"] == cond]
        for factor, names in FACTORS.items():
            g = sub[sub["factor"] == factor].groupby(["sequence", "bin"]).sum(numeric_only=True)
            fov_total = g["n_fov"].groupby(level="sequence").sum().reindex(cseqs, fill_value=0).to_numpy(float)
            for name in names:
                t = g.xs(name, level="bin").reindex(cseqs, fill_value=0)
                col = lambda c: t[c].to_numpy(float)  # noqa: E731
                add(cond, "share_of_fov_pct", factor, name, "", 100 * ratio(w, col("n_fov"), fov_total), len(cseqs))
                add(cond, "coverage_pct", factor, name, "", 100 * ratio(w, col("n_lab"), col("n_fov")), len(cseqs))
                add(cond, "d1_pct", factor, name, "", 100 * ratio(w, col("n_d1"), col("n_lab")), len(cseqs))
                add(cond, "bad10r10_pct", factor, name, "", 100 * ratio(w, col("n_bad10"), col("n_lab")), len(cseqs))
        # Totals (any factor gives the same totals; use zpred).
        tot = sub[sub["factor"] == "zpred"].groupby("sequence").sum(numeric_only=True).reindex(cseqs, fill_value=0)
        col = lambda c: tot[c].to_numpy(float)  # noqa: E731
        add(cond, "coverage_pct", "all", "all", "", 100 * ratio(w, col("n_lab"), col("n_fov")), len(cseqs))
        add(cond, "d1_pct", "all", "all", "", 100 * ratio(w, col("n_d1"), col("n_lab")), len(cseqs))
        near = sub[(sub["factor"] == "zpred") & sub["bin"].isin(Z_NAMES[:NEAR_BINS])]
        near = near.groupby("sequence").sum(numeric_only=True).reindex(cseqs, fill_value=0)
        ncol = lambda c: near[c].to_numpy(float)  # noqa: E731
        for k, alt in enumerate(alt_names):
            # Labelled and unlabelled pixels on the same footing: both predicted closer than 50 m.
            add(cond, "unstable_lab_pct", "all", "<50m", alt, 100 * ratio(w, ncol(f"u{k}_lab"), ncol("n_lab")),
                len(cseqs))
            add(cond, "unstable_unlab_pct", "all", "<50m", alt,
                100 * ratio(w, ncol(f"u{k}_unlab_near"), ncol("n_unlab_near")), len(cseqs))
            add(cond, "d1_given_unstable_pct", "all", "all", alt,
                100 * ratio(w, col(f"u{k}_lab_d1"), col(f"u{k}_lab")), len(cseqs))
            add(cond, "d1_given_stable_pct", "all", "all", alt,
                100 * ratio(w, col("n_d1") - col(f"u{k}_lab_d1"), col("n_lab") - col(f"u{k}_lab")), len(cseqs))
            add(cond, "d1_flagged_pct", "all", "all", alt,
                100 * ratio(w, col(f"u{k}_lab_d1"), col("n_d1")), len(cseqs))
            seq_strata = np.stack([strata[seqs == s_][:, k].sum(0) for s_ in cseqs])  # (seqs, 3, cells)
            adj, meas = adjusted_d1(w, seq_strata, args.min_stratum_px)
            add(cond, "d1_measured_lt50m_pct", "all", "<50m", alt, meas, len(cseqs))
            add(cond, "d1_adjusted_lt50m_pct", "all", "<50m", alt, adj, len(cseqs))
    summary = pd.DataFrame(out)
    summary.to_csv(args.out + "_summary.csv", index=False)

    fmt = lambda v: f"{v:.2f}"  # noqa: E731
    show = lambda t: print(t.to_string(index=False, float_format=fmt))  # noqa: E731
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        for factor in FACTORS:
            for q in ("share_of_fov_pct", "coverage_pct", "d1_pct", "bad10r10_pct"):
                t = summary[(summary["factor"] == factor) & (summary["quantity"] == q)]
                t = t.assign(ci=t["value"].map(fmt) + " [" + t["lo"].map(fmt) + ", " + t["hi"].map(fmt) + "]")
                print(f"\n{q} by {factor} (pooled over pixels in the field of view; 95% sequence bootstrap)")
                print(t.pivot(index="bin", columns="condition", values="ci").reindex(FACTORS[factor]).to_string())
        print("\nTotals, instability proxy and adjusted D1")
        show(summary[summary["factor"] == "all"][["condition", "quantity", "alt", "value", "lo", "hi", "sequences"]])
    print(f"wrote {args.out}_frames.csv, {args.out}_summary.csv, {args.out}_fov.png", file=sys.stderr)


if __name__ == "__main__":
    main()
