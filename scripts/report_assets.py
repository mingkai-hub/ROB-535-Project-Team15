#!/usr/bin/env python3
"""Figures and LaTeX tables for the final report (report/), generated from the results.

Figures (report/figures/), sized for the IEEE conference template (column 3.4 in, text 7.0 in):
  distance.pdf       depth AbsRel per distance bin, all datasets (column width)
  coverage.pdf       DSEC label coverage and D1 vs. brightness; measured vs. adjusted D1
  qualitative.pdf    prediction / errors for a typical frame and four failures
Tables (report/tables/):
  datasets.tex       evaluated frames, resolution, ground truth, focal length x baseline, cost
  main.tex           EPE, D1, BAD10R10 with 95% sequence-bootstrap intervals
  efficiency.tex     paired changes over the ViT size x scale x iterations grid
  taxonomy.tex       primary (+ secondary) failure categories of the worst frames

Inputs: the summary CSVs in $OUTPUT_DIR/summaries (see README) and, for the qualitative
figure, the saved predictions of the *_worst45 / *_worst20 runs.

Example:
  python scripts/report_assets.py
"""
import argparse
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import plot_results as pr  # noqa: E402
from fseval.datasets import build_dataset  # noqa: E402
from label_coverage import PredReader  # noqa: E402
from summarize import CONDITIONS_CSV, load_run  # noqa: E402
from visualize import colorize  # noqa: E402

COLUMN_IN, TEXT_IN = 3.4, 7.0

# Fig. 1 columns: (dataset, run under $OUTPUT_DIR, frame key, title). Column (a) is a typical
# day frame (frame D1 close to the day median); the others are characteristic failures.
CASES = [
    ("dsec", "dsec_train/vitl_s1_h0_it32_dsec_cases", "zurich_city_11_b/001876", "(a) DSEC day, typical"),
    ("dsec", "dsec_train/vitl_s1_h0_it32_dsec_worst45", "zurich_city_09_d/001288", "(b) DSEC night"),
    ("dsec", "dsec_train/vitl_s0.75_h0_it16_dsec_worst45", "zurich_city_09_d/001288", "(c) same, scale 0.75"),
    ("dsec", "dsec_train/vitl_s1_h0_it32_dsec_worst45", "interlaken_00_d/000584", "(d) DSEC day, branches"),
    ("argoverse", "argoverse_trainval/vitl_s1_h0_it32_argoverse_worst20",
     "15c802a9-0f0e-3c87-b516-a3fa02f1ecb0/315970756157055488", "(e) Argoverse, fence"),
]
TILE_ASPECT = 2.1  # width / height; crops sky and the bottom margin
TILE_PX = 420      # tile width in pixels, about 300 dpi at the printed width
CROP_TOP = {"dsec": 0.12, "argoverse": 0.2}  # first kept row, as a fraction of the image height
GROW_PX = {"dsec": 5, "argoverse": 11}        # enlarge sparse ground truth so it survives downscaling
# Error classes on ground-truth pixels, colour-vision-deficiency safe (Okabe-Ito sky blue,
# yellow, vermillion): correct, D1 outlier only, D1 and BAD10R10 outlier.
ERROR_COLORS = {"correct": (86, 180, 233), "D1": (240, 228, 66), "BAD10R10": (213, 94, 0)}  # RGB


def report_style():
    pr.style()
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.linewidth": 0.6, "grid.linewidth": 0.4, "lines.linewidth": 1.2,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                         "savefig.pad_inches": 0.02,  # tight crop: the page budget is full
                         "pdf.fonttype": 42})  # TrueType instead of Type 3 fonts in the PDFs


# ----------------------------------------------------------------------------- figures
def crop(img, top, px=TILE_PX):
    """Crop to TILE_ASPECT starting at row fraction `top` and resize to `px` wide."""
    h, w = img.shape[:2]
    keep = int(round(w / TILE_ASPECT))
    y0 = min(int(round(top * h)), h - keep)
    return cv2.resize(img[y0:y0 + keep], (px, int(round(px / TILE_ASPECT))), interpolation=cv2.INTER_AREA)


def qualitative(out_root, data_dir, path, width=TEXT_IN, title_fs=7, stats_fs=6, gap=0.05, title_h=0.15,
                tile_px=TILE_PX, ink=None, face="white", titles=None, stats_fmt=None, stats_weight="normal",
                group=None, stats_below=0.0):
    """Rows: predicted disparity (turbo, 0 to the 99th ground-truth percentile), errors over the image.

    width (in), font sizes (pt), tile resolution and colours are parameters so that the poster can
    reuse the figure at a larger size on its own background (scripts/poster_assets.py);
    stats_fmt(d1_pct, bad10r10_pct) -> str replaces the per-tile label. group = (first column, last
    column, text) draws a shared header with a bracket over those columns at the top of the title area
    (title_h must leave room for it above the column titles, which may span several lines).
    stats_below > 0 puts the per-tile label under the error map instead of over it, in a band of that
    height (in) added at the bottom of the figure."""
    ink = ink or pr.INK
    datasets, columns = {}, []
    for i, (name, run, key, title) in enumerate(CASES):
        title = titles[i] if titles else title
        if name not in datasets:
            extra = {"conditions_csv": CONDITIONS_CSV} if name == "dsec" else {}
            datasets[name] = build_dataset(name, data_dir, "train" if name == "dsec" else "trainval", **extra)
        ds = datasets[name]
        record = next(r for r in ds.records if f"{r['sequence']}/{r['frame']}" == key)
        s = ds.load(record)
        pred = PredReader(os.path.join(out_root, run))(key).astype(np.float32)
        gt, valid = s["disp"], s["disp"] > 0
        err = np.abs(pred - gt)
        d1 = valid & (err > 3) & (err > 0.05 * gt)
        bad10 = valid & (err > 10) & (err > 0.1 * np.maximum(gt, 1))
        vmax = float(np.percentile(gt[valid], 99))  # same frame, same range in (b) and (c)
        k = GROW_PX[name]
        grow = lambda m: cv2.dilate(m.astype(np.uint8), np.ones((k, k), np.uint8)) > 0  # noqa: E731
        err_img = (s["left"] * 0.6).astype(np.uint8)  # the dimmed image shows the scene
        for m, c in ((valid, "correct"), (d1, "D1"), (bad10, "BAD10R10")):
            err_img[grow(m)] = ERROR_COLORS[c]
        disp_img = cv2.cvtColor(colorize(pred, vmax), cv2.COLOR_BGR2RGB)
        n = max(int(valid.sum()), 1)
        d1_pct, bad10_pct = 100 * d1.sum() / n, 100 * bad10.sum() / n
        stats = stats_fmt(d1_pct, bad10_pct) if stats_fmt else f"D1 {d1_pct:.1f}%, BAD10R10 {bad10_pct:.1f}%"
        top = CROP_TOP[name]
        columns.append((title, stats, [crop(disp_img, top, tile_px), crop(err_img, top, tile_px)]))
        print(f"{title} {key}: D1 {d1_pct:.1f}%, BAD10R10 {bad10_pct:.1f}%")

    ncol = len(columns)
    tile_w = (width - gap * (ncol - 1)) / ncol
    tile_h = tile_w / TILE_ASPECT
    rows = len(columns[0][2])
    fig_h = title_h + rows * tile_h + (rows - 1) * gap + stats_below
    fig = plt.figure(figsize=(width, fig_h))
    for c, (title, stats, tiles) in enumerate(columns):
        x0 = c * (tile_w + gap) / width
        for r, img in enumerate(tiles):
            y0 = (fig_h - title_h - (r + 1) * tile_h - r * gap) / fig_h
            ax = fig.add_axes([x0, y0, tile_w / width, tile_h / fig_h])
            ax.imshow(img, interpolation="none")
            ax.set_axis_off()
            if r == 0:
                ax.set_title(title, fontsize=title_fs, loc="left", pad=title_fs / 3.5, color=ink)
            if r == rows - 1 and stats_below:  # error rates under the error map
                ax.annotate(stats, (0, 0), xycoords="axes fraction", xytext=(0, -stats_fs * 0.35),
                            textcoords="offset points", ha="left", va="top", fontsize=stats_fs, color=ink,
                            fontweight=stats_weight, linespacing=1.15)
            elif r == rows - 1:  # error rates in a box at the bottom left of the error map
                ax.text(0.015, 0.03, stats, transform=ax.transAxes, fontsize=stats_fs, color="white", fontweight=stats_weight,
                        va="bottom", bbox=dict(facecolor="black", alpha=0.75, pad=stats_fs / 5, linewidth=0))
    if group:
        first, last, text = group
        x0 = first * (tile_w + gap) / width
        x1 = (last * (tile_w + gap) + tile_w) / width
        top = 1 - 0.02 / fig_h
        fig.text((x0 + x1) / 2, top, text, ha="center", va="top", fontsize=title_fs, color=ink)
        y = top - (title_fs * 1.3 / 72) / fig_h  # bracket under the header, ticks pointing down
        tick = (title_fs * 0.35 / 72) / fig_h
        fig.add_artist(plt.Line2D([x0, x0, x1, x1], [y - tick, y, y, y - tick], transform=fig.transFigure,
                                  color=ink, linewidth=max(title_fs / 14, 0.6), solid_joinstyle="miter"))
    fig.savefig(path, dpi=300, facecolor=face)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- tables
def thousands(n):
    """LaTeX-safe thousands separator: 13202 -> 13{,}202."""
    return f"{int(n):,}".replace(",", "{,}")


def num(x, sign=False):
    """Two decimals with a typeset minus sign."""
    return (f"{x:+.2f}" if sign else f"{x:.2f}").replace("-", "$-$")


def ci(row, value="value", sign=False):
    return f"{num(row[value], sign)} {{\\scriptsize[{num(row['lo'])}, {num(row['hi'])}]}}"


def metric_rows(table, cond=None):
    t = table if cond is None else table[table["condition"] == cond]
    return t.set_index("metric")


def table_main(S, path):
    gap = pd.read_csv(os.path.join(S, "domain_gap_all.csv"))
    gap = gap[(gap["mask"] == "all") & (gap["agg"] == "pooled")].set_index("dataset")
    by_cond = pd.read_csv(os.path.join(S, "dsec_main_by_condition.csv"))
    by_cond = by_cond[(by_cond["mask"] == "all") & (by_cond["agg"] == "pooled")].set_index("condition")
    rows = [("KITTI 2015", gap.loc["kitti2015"], metric_rows(pd.read_csv(os.path.join(S, "ci_kitti_main.csv"))))]
    ci_dsec = pd.read_csv(os.path.join(S, "ci_dsec_main.csv"))
    for cond in pr.DSEC_CONDITIONS:
        rows.append((f"DSEC {cond}", by_cond.loc[cond], metric_rows(ci_dsec, cond)))
    rows.append(("Argoverse 1.1", gap.loc["argoverse"], metric_rows(pd.read_csv(os.path.join(S, "ci_argoverse_main.csv")))))
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r"Data & Frames & EPE (px) & D1 (\%) & BAD10R10 (\%) \\", r"\midrule"]
    for label, summary, cis in rows:
        if label == "Argoverse 1.1":
            lines.append(r"\addlinespace[2pt]")
        lines.append(f"{label} & {thousands(summary['frames'])} & {cis.loc['EPE', 'value']:.2f} & "
                     f"{ci(cis.loc['D1'])} & {ci(cis.loc['BAD10R10'])} \\\\")
    # Condition contrasts on DSEC (independent resampling of the two groups).
    con = pd.read_csv(os.path.join(S, "ci_dsec_main_contrasts.csv"))
    lines += [r"\midrule", r"\multicolumn{5}{@{}l}{\textit{DSEC differences (EPE in px, rates in pp)}} \\"]
    for contrast in ("night - day", "dusk - day", "night - dusk"):
        c = con[con["contrast"] == contrast].set_index("metric")
        label = contrast.capitalize().replace(" - ", r"$-$")
        lines.append(f"{label} & & {num(c.loc['EPE', 'diff'], True)} & {ci(c.loc['D1'], 'diff', True)} & "
                     f"{ci(c.loc['BAD10R10'], 'diff', True)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(path, lines)


def table_datasets(S, out_root, path):
    gap = pd.read_csv(os.path.join(S, "domain_gap_all.csv"))
    gap = gap[(gap["mask"] == "all") & (gap["agg"] == "pooled")].set_index("dataset")
    runs = {"kitti2015": "kitti2015_train/vitl_s1_h0_it32", "dsec": "dsec_train/vitl_s1_h0_it32",
            "argoverse": "argoverse_trainval/vitl_s1_h0_it32_stride2"}
    static = {"kitti2015": ("KITTI'15", "LiDAR+CAD", "80"),
              "dsec": ("DSEC", "LiDAR$\\cap$SGM", "50"),
              "argoverse": ("Argo 1.1", "LiDAR", "200")}
    lines = [r"\begin{tabular}{@{}lrrlrrrr@{}}", r"\toprule",
             r"Data & Frames & Size & GT & m & $fB$ & s & GiB \\", r"\midrule"]
    for name, run in runs.items():
        _, f = load_run(os.path.join(out_root, run))
        fb = (f["focal"] * f["baseline"]).median()
        label, gt, rng = static[name]
        frames = len(f)
        units = "" if name == "kitti2015" else f" ({f['sequence'].nunique()})"
        w, h = f.groupby(["width", "height"]).size().idxmax()  # most common size (KITTI varies slightly)
        lines.append(f"{label} & {thousands(frames)}{units} & {int(w)}$\\times${int(h)} & "
                     f"{gt} & {rng} & {thousands(round(fb))} & {gap.loc[name, 'runtime_med_s']:.2f} & "
                     f"{gap.loc[name, 'peak_mem_max_gib']:.1f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(path, lines)


# (vit, scale, iterations, hierarchical, label); rows missing from the summaries are skipped.
EFF_ROWS = [("vitl", 1.0, 32, 0, "ViT-L, 1.0, 32 (ref.)"), ("vitl", 1.0, 16, 0, "ViT-L, 1.0, 16"),
            ("vitl", 1.0, 8, 0, "ViT-L, 1.0, 8"), ("vitl", 1.0, 32, 1, "ViT-L, 1.0, 32, hierarchical"),
            ("vitl", 0.75, 16, 0, "ViT-L, 0.75, 16"), ("vitl", 0.5, 16, 0, "ViT-L, 0.5, 16"),
            ("vits", 1.0, 32, 0, "ViT-S, 1.0, 32"),
            ("sgm", 1.0, 0, 0, "SGM (CPU, 8 threads)")]  # classical baseline, scripts/run_sgm.py
EFF_GROUPS = [("dsec", "day"), ("dsec", "dusk"), ("dsec", "night"), ("argoverse", None)]


def table_efficiency(S, out_root, path):
    data = {}
    for name in ("dsec", "argoverse"):
        eff = pd.read_csv(os.path.join(S, f"efficiency_{name}.csv"))
        cis = pd.read_csv(os.path.join(S, f"ci_efficiency_{name}.csv"))
        data[name] = (eff, cis)

    def lookup(name, cond, vit, scale, iters, hiera):
        eff, cis = data[name]
        e = eff[(eff["vit"] == vit) & (eff["scale"] == scale) & (eff["iters"] == iters) & (eff["hiera"] == hiera)]
        c = cis[cis["run"] == e["run"].iloc[0]]
        if cond is not None:
            e, c = e[e["condition"] == cond], c[c["condition"] == cond]
        return e.iloc[0], c.set_index("metric")

    lines = [r"\begin{tabular}{@{}lrrr@{\hspace{10pt}}rrrr@{\hspace{10pt}}rrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{time (s)} & GiB & \multicolumn{4}{c}{$\Delta$D1 (pp)} & "
             r"\multicolumn{4}{c}{$\Delta$BAD10R10 (pp)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-8}\cmidrule(l){9-12}",
             r"ViT, scale, iterations & DSEC & Argo & Argo & day & dusk & night & Argo & day & dusk & night & Argo \\",
             r"\midrule"]
    for vit, scale, iters, hiera, label in EFF_ROWS:
        if not all(((d[0]["vit"] == vit) & (d[0]["scale"] == scale) & (d[0]["iters"] == iters)
                    & (d[0]["hiera"] == hiera)).any() for d in data.values()):
            print(f"skipped Table row {label}: not in the efficiency summaries")
            continue
        e_dsec, _ = lookup("dsec", "day", vit, scale, iters, hiera)
        e_argo, _ = lookup("argoverse", None, vit, scale, iters, hiera)
        _, frames = load_run(os.path.join(out_root, "dsec_train", e_dsec["run"]))  # median over all conditions
        gib = "--" if vit == "sgm" else f"{e_argo['peak_mem_max_gib']:.1f}"  # SGM runs on the CPU
        cells = [label, f"{frames['runtime_s'].median():.2f}", f"{e_argo['runtime_med_s']:.2f}", gib]
        for metric in ("D1", "BAD10R10"):
            for name, cond in EFF_GROUPS:
                e, c = lookup(name, cond, vit, scale, iters, hiera)
                if pd.isna(c.loc[metric, "diff"]):  # the reference run: absolute value
                    cells.append(f"\\textit{{{e[metric]:.2f}}}")
                else:
                    d = c.loc[metric]
                    s = "0.00" if abs(d["diff"]) < 0.005 else f"{d['diff']:+.2f}".replace("-", "$-$")
                    cells.append(f"\\textbf{{{s}}}" if d["diff_lo"] > 0 or d["diff_hi"] < 0 else s)
        lines.append(" & ".join(cells) + r" \\")
        if (vit, scale, iters, hiera) in (("vitl", 1.0, 32, 0), ("vits", 1.0, 32, 0)):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(path, lines)


# Every category of scripts/failure_taxonomy.py; rows that are zero in every group are left out.
TAX_ORDER = [("thin_structures", "Thin / see-through"), ("low_light", "Low light"),
             ("glare_lights", "Glare, light sources"), ("overexposure", "Over-exposure"),
             ("reflective", "Glass, reflections"), ("textureless", "Textureless"),
             ("occlusion_boundary", "Occlusion boundaries"), ("spurious_blob", "Spurious blob"),
             ("gt_artifact", "Ground-truth artifact"), ("other", "Other")]
TAX_GROUPS = [("DSEC day", "Day"), ("DSEC dusk", "Dusk"), ("DSEC night", "Night"), ("Argoverse", "Argo")]


def table_taxonomy(S, path):
    primary = pd.read_csv(os.path.join(S, "taxonomy_primary.csv"), index_col=0)
    any_ = pd.read_csv(os.path.join(S, "taxonomy_any.csv"), index_col=0)
    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             "Primary cause (+ secondary) & " + " & ".join(g[1] for g in TAX_GROUPS) + r" \\", r"\midrule"]
    for cat, label in TAX_ORDER:
        cells = []
        for g, _ in TAX_GROUPS:
            n = int(primary.loc[g, cat]) if cat in primary.columns else 0
            extra = (int(any_.loc[g, cat]) if cat in any_.columns else 0) - n
            cells.append((str(n) if n else "--") + (f" (+{extra})" if extra else ""))
        if any(c != "--" for c in cells):
            lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    # Frame counts per group (15 / 15 / 15 / 20) are in the caption, which saves a row.
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(path, lines)


def write(path, lines):
    with open(path, "w") as fh:
        fh.write("% Generated by scripts/report_assets.py; do not edit by hand.\n" + "\n".join(lines) + "\n")
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out_default = os.environ.get("OUTPUT_DIR", ".")
    p.add_argument("--summaries", default=os.path.join(out_default, "summaries"))
    p.add_argument("--out-root", default=out_default, help="Root of the run directories")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    p.add_argument("--report-dir", default=os.path.join(REPO, "report"))
    p.add_argument("--skip-qualitative", action="store_true")
    args = p.parse_args()
    fig_dir, tab_dir = os.path.join(args.report_dir, "figures"), os.path.join(args.report_dir, "tables")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    report_style()
    pr.fig_distance(pr.load_main(args.summaries), fig_dir, figsize=(COLUMN_IN, 1.15), name="distance",
                    title=False, fs=6.5, markersize=4, xlim=(4, 420), legend=False)
    pr.fig_label_coverage(args.summaries, fig_dir, figsize=(TEXT_IN, 1.55), name="coverage", fs=6.5,
                          markersize=4, titles=("(a) Ground-truth coverage", "(b) D1 on labeled pixels",
                                                "(c) Measured vs. coverage-adjusted D1"),
                          ylabels=("labeled share of FOV (%)", "D1 (%)"),
                          xlabel="left-image luma", tick_rotation=30,
                          proxy_labels=("adjusted (scale)", "adjusted (ViT-S)"),
                          legend_panel=1, legend_loc="outside right", cond_label="{}",
                          adjusted_legend_loc="outside right", adjusted_xmax=15, width_ratios=(0.9, 0.9, 1.2))
    for f in os.listdir(fig_dir):  # the report uses the PDFs only
        if f.endswith(".png"):
            os.remove(os.path.join(fig_dir, f))
    if not args.skip_qualitative:
        qualitative(args.out_root, args.data_dir, os.path.join(fig_dir, "qualitative.pdf"))

    table_datasets(args.summaries, args.out_root, os.path.join(tab_dir, "datasets.tex"))
    table_main(args.summaries, os.path.join(tab_dir, "main.tex"))
    table_efficiency(args.summaries, args.out_root, os.path.join(tab_dir, "efficiency.tex"))
    table_taxonomy(args.summaries, os.path.join(tab_dir, "taxonomy.tex"))


if __name__ == "__main__":
    main()
