#!/usr/bin/env python3
"""Figures and LaTeX tables of the poster (poster/), from the same summaries and runs as the report.

The poster is designed at 30 x 18 in (poster/main.tex). Figures are made at their printed size
with poster-sized fonts; if the poster size changes, the LaTeX scales them with the page, so
they need not be regenerated unless the column proportions change.

Outputs:
  poster/figures/qualitative.pdf   Fig. 1 of the report, on the tinted centre-column background
  poster/figures/coverage.pdf      label coverage by brightness and coverage-adjusted D1
  poster/figures/distance.pdf      depth AbsRel per distance bin
  poster/tables/gap.tex            zero-shot accuracy per dataset / condition
  poster/tables/speed.tex          speed / accuracy settings (paired changes vs. the reference)

Example:
  python scripts/poster_assets.py            # needs $OUTPUT_DIR and $DATA_DIR (source slurm/common.sh)
  python scripts/poster_assets.py --skip-qualitative
"""
import argparse
import os
import sys

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import plot_results as pr  # noqa: E402
import report_assets as ra  # noqa: E402
from summarize import load_run  # noqa: E402

CENTRE_BG = "#F0F3F8"   # centre-column tint, must match \definecolor{centrebg} in poster/main.tex
CENTRE_W = 12.0   # usable width of the centre column (in) at the design size
SIDE_W = 7.9      # usable width of a side column (in)


def poster_style():
    pr.style()
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "font.size": 16, "axes.labelsize": 16, "xtick.labelsize": 15, "ytick.labelsize": 15,
                         "axes.linewidth": 1.2, "grid.linewidth": 0.8, "lines.linewidth": 2.6,
                         "xtick.major.width": 1.2, "ytick.major.width": 1.2, "xtick.major.size": 5,
                         "ytick.major.size": 5, "savefig.pad_inches": 0.03, "pdf.fonttype": 42})


def fig_coverage(S, fig_dir, figsize=(SIDE_W, 3.2), fs=16, ms=10):
    """Two panels: labelled share of the LiDAR FOV by brightness; measured vs. coverage-adjusted D1.

    A poster-sized subset of the report's Fig. 2 (plot_results.fig_label_coverage), same data."""
    import numpy as np
    t = pd.read_csv(os.path.join(S, "coverage_summary.csv"), keep_default_na=False, na_values=[""])
    colors = {d[2]: d[3] for d in pr.DATASETS if d[2]}
    markers = {d[2]: d[4] for d in pr.DATASETS if d[2]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.15, 1]})
    q = t[(t["factor"] == "luma") & (t["quantity"] == "coverage_pct") & (t["bin"] != "250+")]
    bins = list(dict.fromkeys(q["bin"]))
    x = np.arange(len(bins))
    for cond in pr.DSEC_CONDITIONS:
        d = q[q["condition"] == cond].set_index("bin").loc[bins]
        ax.fill_between(x, d["lo"], d["hi"], color=colors[cond], alpha=0.15, linewidth=0)
        ax.plot(x, d["value"], color=colors[cond], marker=markers[cond], markeredgecolor=pr.SURFACE,
                markeredgewidth=ms / 5, markersize=ms, label=cond)
    ax.set_xticks(x, [b.split("-")[0] for b in bins])  # bins start at 0, 8, 16, ...: short, unrotated
    ax.set_xlabel("left-image luma (bin start)")
    ax.set_ylabel("labeled (%)")
    ax.set_ylim(0, None)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, fontsize=fs - 1,
              handlelength=1.6, columnspacing=1.0, borderaxespad=0)

    q = t[t["factor"] == "all"]
    rows = [("measured", "d1_measured_lt50m_pct", None, "o", pr.INK2, pr.INK2),
            ("adjusted (scale)", "d1_adjusted_lt50m_pct", "vitl_s0.75_it16", "D", "#eb6834", "#eb6834"),
            ("adjusted (ViT-S)", "d1_adjusted_lt50m_pct", "vits_s1_it32", "s", "#eb6834", pr.SURFACE)]
    y0 = np.arange(len(pr.DSEC_CONDITIONS))[::-1]
    for k, (label, quantity, alt, marker, edge, face) in enumerate(rows):
        sel = q[q["quantity"] == quantity]
        sel = sel[sel["alt"] == (alt or sel["alt"].iloc[0])].set_index("condition").loc[list(pr.DSEC_CONDITIONS)]
        y = y0 + (1 - k) * 0.24
        bx.errorbar(sel["value"], y, xerr=[sel["value"] - sel["lo"], sel["hi"] - sel["value"]], fmt="none",
                    ecolor=edge, elinewidth=1.6, capsize=ms / 3)
        bx.scatter(sel["value"], y, marker=marker, s=ms ** 2, facecolor=face, edgecolor=edge, linewidth=ms / 5,
                   zorder=3, label=label)
    bx.set_yticks(y0, list(pr.DSEC_CONDITIONS))
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="y", visible=False)
    bx.set_xlim(0, 15)
    bx.set_ylim(-1.05, 2.55)
    bx.set_xlabel("D1 (%), predicted < 50 m")
    # Direct labels on the night row instead of a legend (filled / open markers: see the poster text).
    night = q[(q["condition"] == "night")]
    meas = night[night["quantity"] == "d1_measured_lt50m_pct"]["value"].iloc[0]
    adj = night[(night["quantity"] == "d1_adjusted_lt50m_pct")]["value"].mean()
    bx.text(meas + 1.0, -0.5, "measured", ha="right", va="top", fontsize=fs - 1, color=pr.INK2)
    bx.text(adj - 1.5, -0.5, "adjusted", ha="left", va="top", fontsize=fs - 1, color="#c4501f")
    fig.tight_layout(w_pad=3.0)
    path = os.path.join(fig_dir, "coverage.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def write(path, lines):
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def table_gap(S, path):
    """Frames, D1 and BAD10R10 (pooled) per dataset and DSEC condition."""
    gap = pd.read_csv(os.path.join(S, "domain_gap_all.csv"))
    gap = gap[(gap["mask"] == "all") & (gap["agg"] == "pooled")].set_index("dataset")
    by_cond = pd.read_csv(os.path.join(S, "dsec_main_by_condition.csv"))
    by_cond = by_cond[(by_cond["mask"] == "all") & (by_cond["agg"] == "pooled")].set_index("condition")
    rows = [("KITTI 2015", gap.loc["kitti2015"])]
    rows += [(f"DSEC {c}", by_cond.loc[c]) for c in pr.DSEC_CONDITIONS]
    rows += [("Argoverse 1.1", gap.loc["argoverse"])]
    lines = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule", r"Data & Frames & D1 (\%) & BAD10R10 (\%) \\", r"\midrule"]
    for label, r in rows:
        lines.append(f"{label} & {ra.thousands(r['frames'])} & {r['D1']:.2f} & {r['BAD10R10']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(path, lines)


SPEED_ROWS = [("vitl", 1.0, 32, 0, "ViT-L, full res., 32 it. (ref.)"), ("vitl", 1.0, 16, 0, "16 iterations"),
              ("vitl", 1.0, 32, 1, "hierarchical"), ("vitl", 0.75, 16, 0, "scale 0.75, 16 it."),
              ("vits", 1.0, 32, 0, "ViT-S"), ("sgm", 1.0, 0, 0, "SGM (CPU)")]


def table_speed(S, out_root, path):
    """Time and paired changes of D1 (DSEC day / night) and BAD10R10 (Argoverse) vs. the reference."""
    data = {n: (pd.read_csv(os.path.join(S, f"efficiency_{n}.csv")), pd.read_csv(os.path.join(S, f"ci_efficiency_{n}.csv")))
            for n in ("dsec", "argoverse")}

    def lookup(name, cond, vit, scale, iters, hiera):
        eff, cis = data[name]
        e = eff[(eff["vit"] == vit) & (eff["scale"] == scale) & (eff["iters"] == iters) & (eff["hiera"] == hiera)]
        c = cis[cis["run"] == e["run"].iloc[0]]
        if cond is not None:
            e, c = e[e["condition"] == cond], c[c["condition"] == cond]
        return e.iloc[0], c.set_index("metric")

    def cell(name, cond, metric, key):
        e, c = lookup(name, cond, *key)
        if pd.isna(c.loc[metric, "diff"]):  # the reference: absolute value
            return f"\\textit{{{e[metric]:.2f}}}"
        d = c.loc[metric]
        s = "0.00" if abs(d["diff"]) < 0.005 else f"{d['diff']:+.2f}".replace("-", "$-$")
        return f"\\textbf{{{s}}}" if d["diff_lo"] > 0 or d["diff_hi"] < 0 else s

    lines = [r"\begin{tabular}{@{}lrrrr@{}}", r"\toprule",
             r" & time & \multicolumn{2}{c}{D1 change, DSEC} & BAD10R10 change \\",
             r"Setting & (s) & day & night & Argoverse \\", r"\midrule"]
    for vit, scale, iters, hiera, label in SPEED_ROWS:
        key = (vit, scale, iters, hiera)
        e_dsec, _ = lookup("dsec", "day", *key)
        _, frames = load_run(os.path.join(out_root, "dsec_train", e_dsec["run"]))  # median over all 200 frames
        lines.append(" & ".join([label, f"{frames['runtime_s'].median():.2f}", cell("dsec", "day", "D1", key),
                                 cell("dsec", "night", "D1", key), cell("argoverse", None, "BAD10R10", key)]) + r" \\")
        if key == ("vitl", 1.0, 32, 0):
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    write(path, lines)


def main():
    out_default = os.environ.get("OUTPUT_DIR", "")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summaries", default=os.path.join(out_default, "summaries"))
    p.add_argument("--out-root", default=out_default, help="Root of the run directories")
    p.add_argument("--data-dir", default=os.environ.get("DATA_DIR"))
    p.add_argument("--poster-dir", default=os.path.join(REPO, "poster"))
    p.add_argument("--skip-qualitative", action="store_true")
    args = p.parse_args()
    fig_dir, tab_dir = (os.path.join(args.poster_dir, d) for d in ("figures", "tables"))
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(tab_dir, exist_ok=True)

    poster_style()
    pr.fig_distance(pr.load_main(args.summaries), fig_dir, figsize=(SIDE_W, 3.1), name="distance",
                    title=False, fs=16, markersize=10, xlim=(4, 420), legend=False)
    fig_coverage(args.summaries, fig_dir)
    for f in os.listdir(fig_dir):  # the poster uses the PDFs only
        if f.endswith(".png"):
            os.remove(os.path.join(fig_dir, f))
    if not args.skip_qualitative:
        ra.qualitative(args.out_root, args.data_dir, os.path.join(fig_dir, "qualitative.pdf"), width=CENTRE_W,
                       title_fs=16, stats_fs=11, gap=0.08, title_h=0.36, tile_px=720,
                       face=CENTRE_BG, titles=("(a) DSEC day", "(b) DSEC night", "(c) (b), scale 0.75",
                                               "(d) day, branches", "(e) Argoverse, fence"))
    table_gap(args.summaries, os.path.join(tab_dir, "gap.tex"))
    table_speed(args.summaries, args.out_root, os.path.join(tab_dir, "speed.tex"))


if __name__ == "__main__":
    main()
