#!/usr/bin/env python3
"""Figures and LaTeX tables of the poster (poster/), from the same summaries and runs as the report.

The poster is designed at 30 x 18 in (poster/main.tex). Figures are made at their printed size
with poster-sized fonts (Nimbus Sans, the poster's Helvetica; labels 20 pt, ticks 18 pt); if the
poster size changes, the LaTeX scales them with the page, so they need not be regenerated unless
the column proportions change. Figures are saved at a fixed size (no tight bounding box), so equal
font sizes print equally large.

Outputs:
  poster/figures/qualitative.pdf   Fig. 1 of the report, on the tinted centre-column background
  poster/figures/speed.pdf         speed / accuracy settings: time and paired changes vs. the reference
  poster/figures/coverage.pdf      label coverage by brightness; measured vs. coverage-adjusted D1
  poster/figures/distance.pdf      relative depth error (AbsRel) per distance bin
  poster/figures/failures.pdf      primary cause of the worst frames per group
  poster/tables/gap.tex            data and zero-shot accuracy per dataset / condition

Example:
  python scripts/poster_assets.py            # needs $OUTPUT_DIR and $DATA_DIR (source slurm/common.sh)
  python scripts/poster_assets.py --skip-qualitative
"""
import argparse
import os
import sys

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "scripts"))

import plot_results as pr  # noqa: E402
import report_assets as ra  # noqa: E402
from summarize import load_run  # noqa: E402

CENTRE_BG = "#F0F3F8"   # centre-column tint, must match \definecolor{centrebg} in poster/main.tex
MBLUE = "#00274C"       # Michigan blue (poster navy)
MAIZE = "#FFCB05"       # Michigan maize
MAIZE_PALE = "#FFEFB0"  # row highlight
REF_GREY = "#7d7c78"    # references and baselines: KITTI, measured D1, SGM
ORANGE = "#d55e00"      # error / adjusted error (same hue as BAD10R10 in the error maps)
CENTRE_W = 12.0   # usable width of the centre column (in) at the design size
SIDE_W = 7.9      # usable width of a side column (in)
FS = 20           # label size (pt) at print; body text is 21 pt
# Poster-only marker overrides (the report keeps plot_results.DATASETS): DSEC night is a star, drawn
# larger and with a thinner white ring, since a star's thin points vanish under the usual ring.
MARKERS = {"DSEC night": ("*", 1.6, 0.35)}  # marker, size factor, ring-width factor


def marker(label, default, ms):
    """Marker, size and white-ring width for a series."""
    m, scale, ring = MARKERS.get(label, (default, 1.0, 1.0))
    return m, ms * scale, ms / 5 * ring
FS_TICK = 18


def poster_style():
    pr.style()
    plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "font.family": "Nimbus Sans", "font.size": FS, "axes.labelsize": FS,
                         "xtick.labelsize": FS_TICK, "ytick.labelsize": FS_TICK, "legend.fontsize": FS - 1,
                         "axes.linewidth": 1.2, "grid.linewidth": 0.8, "lines.linewidth": 2.8,
                         "xtick.major.width": 1.2, "ytick.major.width": 1.2, "xtick.major.size": 5,
                         "ytick.major.size": 5, "pdf.fonttype": 42})


def save(fig, fig_dir, name):
    path = os.path.join(fig_dir, f"{name}.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


# ----------------------------------------------------------------------------- right column
def fig_coverage(S, fig_dir, figsize=(SIDE_W, 3.6), ms=11):
    """Two panels: labelled share of the LiDAR FOV by brightness; measured vs. coverage-adjusted D1.

    A poster-sized subset of the report's Fig. 2 (plot_results.fig_label_coverage), same data. The
    adjusted D1 is the mean of the two stability proxies (scale 0.75, ViT-S); its bar spans both
    95% intervals."""
    t = pd.read_csv(os.path.join(S, "coverage_summary.csv"), keep_default_na=False, na_values=[""])
    colors = {d[2]: d[3] for d in pr.DATASETS if d[2]}
    markers = {d[2]: d[4] for d in pr.DATASETS if d[2]}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=figsize, gridspec_kw={"width_ratios": [1.2, 1]})
    q = t[(t["factor"] == "luma") & (t["quantity"] == "coverage_pct") & (t["bin"] != "250+")]
    bins = list(dict.fromkeys(q["bin"]))
    x = np.arange(len(bins))
    for cond in pr.DSEC_CONDITIONS:
        d = q[q["condition"] == cond].set_index("bin").loc[bins]
        ax.fill_between(x, d["lo"], d["hi"], color=colors[cond], alpha=0.15, linewidth=0)
        m, size, ring = marker(f"DSEC {cond}", markers[cond], ms)
        ax.plot(x, d["value"], color=colors[cond], marker=m, markeredgecolor="white",
                markeredgewidth=ring, markersize=size, label=cond)
    ax.set_xticks(x, [b.split("-")[0] for b in bins])  # doubling bins starting at 0, 8, 16, ...
    ax.set_xlabel("image brightness (0–255)")
    ax.set_ylabel("labeled pixels (%)")
    ax.set_ylim(0, 30)
    ax.set_yticks([0, 10, 20, 30])
    ax.legend(loc="lower left", bbox_to_anchor=(-0.04, 1.02), ncol=3, frameon=False, fontsize=FS_TICK,
              handlelength=1.5, handletextpad=0.3, columnspacing=0.6, borderaxespad=0)

    q = t[t["factor"] == "all"]
    conds = list(pr.DSEC_CONDITIONS)
    y0 = np.arange(len(conds))[::-1].astype(float)
    for y, cond in zip(y0, conds):
        c = q[q["condition"] == cond]
        meas = c[c["quantity"] == "d1_measured_lt50m_pct"].iloc[0]
        adj = c[c["quantity"] == "d1_adjusted_lt50m_pct"]
        a, a_lo, a_hi = adj["value"].mean(), adj["lo"].min(), adj["hi"].max()
        bx.errorbar(meas["value"], y, xerr=[[meas["value"] - meas["lo"]], [meas["hi"] - meas["value"]]],
                    fmt="none", ecolor=REF_GREY, elinewidth=1.8, capsize=ms / 3, zorder=2)
        bx.errorbar(a, y, xerr=[[a - a_lo], [a_hi - a]], fmt="none", ecolor=ORANGE, elinewidth=1.8,
                    capsize=ms / 3, zorder=2)
        bx.scatter(meas["value"], y, marker="o", s=ms ** 2, color=REF_GREY, edgecolor="white", linewidth=1.5, zorder=3)
        bx.scatter(a, y, marker="D", s=ms ** 2, color=ORANGE, edgecolor="white", linewidth=1.5, zorder=3)
        bx.text(a_hi + 0.5, y, f"×{a / meas['value']:.1f}", va="center", ha="left", color=pr.INK,
                fontsize=FS, fontweight="bold" if cond == "night" else "normal")
    bx.set_yticks(y0, conds)
    bx.tick_params(axis="y", length=0)
    bx.grid(axis="y", visible=False)
    bx.set_xlim(0, 17)
    bx.set_xticks([0, 5, 10, 15])
    bx.set_ylim(-0.6, 2.6)
    bx.set_xlabel("D1 (%), within 50 m")
    handles = [Line2D([], [], ls="none", marker="o", ms=ms, color=REF_GREY, label="Measured on labeled pixels"),
               Line2D([], [], ls="none", marker="D", ms=ms * 0.9, color=ORANGE, label="Estimated for all pixels")]
    bx.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.02, 1.02), ncol=1, frameon=False,
              fontsize=FS_TICK, handletextpad=0.2, labelspacing=0.25, borderaxespad=0)
    fig.tight_layout(pad=0.2, w_pad=2.0)
    save(fig, fig_dir, "coverage")


def fig_distance(S, fig_dir, figsize=(SIDE_W, 3.3), ms=11):
    """Relative depth error (AbsRel, %) per ground-truth distance bin, 95% bands (sequences; KITTI: frames).

    The poster version of plot_results.fig_distance: KITTI (the pipeline reference) in grey so that
    orange only means error, DSEC markers dodged sideways, the Argoverse peak annotated."""
    main = pr.load_main(S)
    t = main[main["metric"].str.startswith("AbsRel_")].copy()
    t["mid"] = t["metric"].map(pr.bin_mid)
    dodge = {"DSEC day": 0.95, "DSEC dusk": 1.0, "DSEC night": 1.05}
    fig, ax = plt.subplots(figsize=figsize)
    ends = []
    for label, _, _, color, default_marker in pr.DATASETS:
        color = REF_GREY if label == "KITTI 2015" else color
        d = t[t["label"] == label].sort_values("mid")
        xs = d["mid"] * dodge.get(label, 1.0)
        ax.fill_between(xs, 100 * d["lo"], 100 * d["hi"], color=color, alpha=0.15, linewidth=0)
        m, size, ring = marker(label, default_marker, ms)
        ax.plot(xs, 100 * d["value"], color=color, marker=m, markeredgecolor="white",
                markeredgewidth=ring, markersize=size)
        ends.append((xs.iloc[-1], 100 * d["value"].iloc[-1], label))
        if label == "Argoverse 1.1":
            peak = d.loc[d["value"].idxmax()]
            lo, hi = peak["metric"][len("AbsRel_"):-1].split("-")
            ax.annotate(f"{100 * peak['value']:.0f}% at {lo}–{hi} m", (peak["mid"], 100 * peak["value"]),
                        xytext=(-6, 8), textcoords="offset points", ha="right", va="bottom", fontsize=FS - 1,
                        color=pr.INK)
    ax.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(4, 470)
    ax.set_ylim(0, 27)
    pr.label_line_ends(ax, ends, gap_pt=FS * 1.15, fontsize=FS - 1, leader_lw=1.2)
    ax.text(0.02, 0.98, "bands: 95% CI", transform=ax.transAxes, ha="left", va="top", fontsize=FS - 2,
            color=pr.INK2)
    ax.set_xlabel("ground-truth distance (m, log scale)")
    ax.set_ylabel("depth error (%)")
    fig.tight_layout(pad=0.2)
    save(fig, fig_dir, "distance")


# ----------------------------------------------------------------------------- left column
# (label, taxonomy categories, fill, text colour, hatch). Only the two main causes get a hue; the
# others are a dark and a light grey, and label errors are hatched so that no two greys are close.
FAILURE_GROUPS = [
    ("thin / see-through", ["thin_structures"], MBLUE, "white", None),
    ("low light, glare", ["low_light", "glare_lights"], MAIZE, pr.INK, None),
    ("spurious blob", ["spurious_blob"], "#6b6a66", "white", None),
    ("occlusion, glass", ["occlusion_boundary", "reflective"], "#d2d1ca", pr.INK, None),
    ("label error", ["gt_artifact"], "white", pr.INK, "//"),
]


def fig_failures(S, fig_dir, figsize=(SIDE_W, 2.5)):
    """Stacked bars: primary cause of the worst frames (15 per DSEC condition, 20 on Argoverse)."""
    primary = pd.read_csv(os.path.join(S, "taxonomy_primary.csv"), index_col=0)
    rows = ["DSEC day", "DSEC dusk", "DSEC night", "Argoverse"]
    primary = primary.reindex(rows).fillna(0)
    known = {c for _, cats, _, _, _ in FAILURE_GROUPS for c in cats}
    if set(primary.columns) - known:
        raise ValueError(f"unmapped taxonomy categories: {set(primary.columns) - known}")
    fig, ax = plt.subplots(figsize=figsize)
    y = np.arange(len(rows))[::-1]
    left = np.zeros(len(rows))
    for label, cats, color, ink, hatch in FAILURE_GROUPS:
        n = primary[cats].sum(axis=1).to_numpy()
        if hatch:  # outlined and hatched in grey; the hatch takes the edge colour
            ax.barh(y, n, left=left, height=0.68, color=color, edgecolor=REF_GREY, linewidth=1.2, hatch=hatch,
                    label=label)
        else:
            ax.barh(y, n, left=left, height=0.68, color=color, edgecolor="white", linewidth=2, label=label)
        for yi, li, ni in zip(y, left, n):
            if ni >= 1:  # every non-empty segment; one frame is ~0.3 in wide
                ax.text(li + ni / 2, yi, f"{ni:.0f}", ha="center", va="center", fontsize=FS - 2, color=ink,
                        fontweight="bold")
        left += n
    ax.set_yticks(y, rows)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 20.3)
    ax.xaxis.set_visible(False)
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)
    fig.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=3, frameon=False, fontsize=FS_TICK,
               handlelength=1.0, handleheight=0.9, columnspacing=0.8, handletextpad=0.35, borderaxespad=0.1)
    h = figsize[1]  # the legend (two rows) takes a fixed height in inches
    fig.subplots_adjust(left=0.2, right=0.98, top=1 - 0.82 / h, bottom=0.04)
    save(fig, fig_dir, "failures")


def write(path, lines):
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"wrote {path}")


def table_gap(S, path):
    """Frames, label range, D1 and BAD10R10 (pooled) per dataset and DSEC condition.

    \\cite numbers follow the poster's reference list (poster/main.tex)."""
    gap = pd.read_csv(os.path.join(S, "domain_gap_all.csv"))
    gap = gap[(gap["mask"] == "all") & (gap["agg"] == "pooled")].set_index("dataset")
    by_cond = pd.read_csv(os.path.join(S, "dsec_main_by_condition.csv"))
    by_cond = by_cond[(by_cond["mask"] == "all") & (by_cond["agg"] == "pooled")].set_index("condition")
    rows = [(r"KITTI 2015 \cite{2}", gap.loc["kitti2015"], r"to 80\,m")]
    rows += [(r"DSEC day \cite{3}" if c == "day" else f"DSEC {c}", by_cond.loc[c],
              r"4.5--50\,m") for c in pr.DSEC_CONDITIONS]
    rows += [(r"Argoverse 1.1 \cite{4}", gap.loc["argoverse"], r"to 200\,m")]
    lines = [r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrlrr@{}}", r"\toprule",
             r"Data & Frames & Labels & D1 (\%) & BAD10R10 (\%) \\", r"\midrule"]
    for label, r, labels in rows:
        lines.append(f"{label} & {ra.thousands(r['frames'])} & {labels} & {r['D1']:.2f} & {r['BAD10R10']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular*}"]
    write(path, lines)


# ----------------------------------------------------------------------------- centre column
SPEED_REF = ("vitl", 1.0, 32, 0)
SPEED_ROWS = [(("vitl", 1.0, 16, 0), "16 iterations"), (("vitl", 1.0, 32, 1), "hierarchical"),
              (("vitl", 0.75, 16, 0), "75% scale, 16 it."), (("vits", 1.0, 32, 0), "ViT-S"),
              (("sgm", 1.0, 0, 0), "SGM (CPU)")]
SPEED_HIGHLIGHT = {"hierarchical", "75% scale, 16 it."}  # the two settings that removed the collapses
SPEED_PANELS = [("dsec", "day", "D1", "DSEC day", "D1"), ("dsec", "night", "D1", "DSEC night", "D1"),
                ("argoverse", None, "BAD10R10", "Argoverse", "BAD10R10")]


def speed_data(S, out_root):
    """Per setting: median time per DSEC frame and paired changes (diff, lo, hi) per panel; reference values."""
    data = {n: (pd.read_csv(os.path.join(S, f"efficiency_{n}.csv")), pd.read_csv(os.path.join(S, f"ci_efficiency_{n}.csv")))
            for n in ("dsec", "argoverse")}

    def lookup(name, cond, key):
        eff, cis = data[name]
        vit, scale, iters, hiera = key
        e = eff[(eff["vit"] == vit) & (eff["scale"] == scale) & (eff["iters"] == iters) & (eff["hiera"] == hiera)]
        c = cis[cis["run"] == e["run"].iloc[0]]
        if cond is not None:
            e, c = e[e["condition"] == cond], c[c["condition"] == cond]
        return e.iloc[0], c.set_index("metric")

    def runtime(key):
        e, _ = lookup("dsec", "day", key)
        _, frames = load_run(os.path.join(out_root, "dsec_train", e["run"]))  # median over all 200 frames
        return frames["runtime_s"].median()

    ref = {"time": runtime(SPEED_REF)}
    for name, cond, metric, _, _ in SPEED_PANELS:
        ref[(name, cond)] = lookup(name, cond, SPEED_REF)[0][metric]
    rows = []
    for key, label in SPEED_ROWS:
        row = {"label": label, "time": runtime(key), "sgm": key[0] == "sgm"}
        for name, cond, metric, _, _ in SPEED_PANELS:
            d = lookup(name, cond, key)[1].loc[metric]
            row[(name, cond)] = (d["diff"], d["diff_lo"], d["diff_hi"])
        rows.append(row)
    return ref, rows


def panel_title(ax, title, subtitle):
    """Title with a smaller grey subtitle line underneath, both above the axes."""
    ax.annotate(title, (0.5, 1), xycoords="axes fraction", xytext=(0, 24), textcoords="offset points",
                ha="center", va="bottom", fontsize=FS, color=pr.INK)
    ax.annotate(subtitle, (0.5, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points",
                ha="center", va="bottom", fontsize=FS_TICK - 1, color=pr.INK2)


def fig_speed(S, out_root, fig_dir, figsize=(CENTRE_W, 3.2), xlim=(-2.4, 1.6), ms=12):
    """Forest plot: time per frame, then paired changes (95% CI) of D1 / BAD10R10 vs. the reference.

    Filled dot: the interval excludes zero. Values beyond xlim (SGM) are drawn as an arrow with
    the value. The rows of the two settings that removed the night collapses are highlighted."""
    ref, rows = speed_data(S, out_root)
    plt.rcParams.update({"figure.facecolor": CENTRE_BG, "savefig.facecolor": CENTRE_BG})
    fig, axes = plt.subplots(1, 4, figsize=figsize, sharey=True,
                             gridspec_kw={"width_ratios": [0.8, 1, 1, 1], "wspace": 0.10})
    ys = np.arange(len(rows))[::-1]
    for ax in axes:
        for y, row in zip(ys, rows):
            if row["label"] in SPEED_HIGHLIGHT:
                ax.axhspan(y - 0.46, y + 0.46, color=MAIZE_PALE, zorder=0, lw=0)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)

    ax = axes[0]
    tmax = 4.4
    for y, row in zip(ys, rows):
        color = REF_GREY if row["sgm"] else MBLUE
        ax.barh(y, row["time"], height=0.56, color=color, zorder=2)
        inside = row["time"] > 1.5
        ax.text(row["time"] - 0.08 if inside else row["time"] + 0.08, y, f"{row['time']:.2f}",
                ha="right" if inside else "left", va="center", fontsize=FS_TICK,
                color="white" if inside else pr.INK, zorder=3)
    ax.axvline(ref["time"], color=pr.INK2, lw=1.8, zorder=3)
    ax.set_xlim(0, tmax)
    ax.set_xticks([0, 1, 2, 3, 4])
    panel_title(ax, "time per frame (s)", f"ref. {ref['time']:.2f} s (line)")
    ax.set_yticks(ys, [r["label"] for r in rows], fontsize=FS)

    for ax, (name, cond, metric, title, metric_label) in zip(axes[1:], SPEED_PANELS):
        ax.axvline(0, color=pr.INK2, lw=1.8, zorder=1)
        for y, row in zip(ys, rows):
            d, lo, hi = row[(name, cond)]
            color = REF_GREY if row["sgm"] else MBLUE
            if d > xlim[1]:  # off scale
                ax.annotate("", xy=(xlim[1] - 0.03, y), xytext=(xlim[1] - 0.32, y),
                            arrowprops=dict(arrowstyle="-|>", color=REF_GREY, lw=2.4, mutation_scale=22))
                ax.text(xlim[1] - 0.38, y, f"+{d:.1f}", ha="right", va="center", fontsize=FS_TICK, color=pr.INK)
                continue
            sig = lo > 0 or hi < 0
            ax.plot([lo, hi], [y, y], color=color, lw=2.8, solid_capstyle="round", zorder=3)
            ax.plot(d, y, marker="o", ms=ms, mew=2.4, mec=color, mfc=color if sig else "white", zorder=4)
        ax.set_xlim(*xlim)
        ax.set_xticks([-2, -1, 0, 1])
        ax.set_xticklabels(["−2", "−1", "0", "+1"])
        panel_title(ax, title, f"{metric_label}, ref. {ref[(name, cond)]:.2f}%")
    axes[2].set_xlabel("change vs. reference (pp); left is better")
    h = figsize[1]  # titles and x labels take fixed heights in inches
    fig.subplots_adjust(left=0.18, right=0.99, top=1 - 0.68 / h, bottom=0.66 / h)
    save(fig, fig_dir, "speed")
    plt.rcParams.update({"figure.facecolor": "white", "savefig.facecolor": "white"})


def pct(v):
    """One decimal below 10%, none above: 3.1%, 63%."""
    return f"{v:.0f}%" if v >= 10 else f"{v:.1f}%"


def tile_stats(d1, bad10):
    """Per-tile label of the poster's qualitative figure, printed in two lines under the error map."""
    return f"D1 {pct(d1)}\nBAD10R10 {pct(bad10)}"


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
    fig_coverage(args.summaries, fig_dir)
    fig_distance(args.summaries, fig_dir)
    fig_failures(args.summaries, fig_dir)
    fig_speed(args.summaries, args.out_root, fig_dir)
    if not args.skip_qualitative:
        ra.qualitative(args.out_root, args.data_dir, os.path.join(fig_dir, "qualitative.pdf"), width=CENTRE_W,
                       title_fs=FS - 2, stats_fs=FS - 2, gap=0.08, title_h=1.08, tile_px=720, face=CENTRE_BG,
                       stats_fmt=tile_stats, stats_below=0.66, group=(1, 2, "Same DSEC night frame"),
                       titles=("(a) DSEC day", "(b) Default settings,\n32 iterations", "(c) 75% input scale,\n16 iterations",
                               "(d) day, branches", "(e) Argoverse, fence"))
    table_gap(args.summaries, os.path.join(tab_dir, "gap.tex"))


if __name__ == "__main__":
    main()
