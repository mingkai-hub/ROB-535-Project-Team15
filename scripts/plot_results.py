#!/usr/bin/env python3
"""Poster / report figures from the summary CSVs in $OUTPUT_DIR/summaries.

  fig_headline_bad10r10   BAD10R10 per dataset (KITTI, DSEC day / dusk / night, Argoverse), 95% CI
  fig_absrel_vs_distance  depth AbsRel per ground-truth distance bin, 95% CI bands
  fig_speed_accuracy      runtime vs. paired change in BAD10R10 / D1 over the efficiency grid

Inputs (written by scripts/bootstrap_ci.py and scripts/efficiency_table.py):
  ci_kitti_main.csv, ci_dsec_main.csv, ci_argoverse_main.csv,
  efficiency_dsec.csv, efficiency_argoverse.csv, ci_efficiency_dsec.csv, ci_efficiency_argoverse.csv
Each figure is written as PNG (300 dpi) and PDF. The CSVs are the table view of every
plotted value.

Example:
  python scripts/plot_results.py --summaries $OUTPUT_DIR/summaries --out $OUTPUT_DIR/figures
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# Validated reference palette (light mode). DSEC day / dusk / night use the blue ordinal
# ramp (lighter = brighter scene); KITTI and Argoverse use categorical orange and aqua.
# The five colours pass the colour-vision-deficiency and normal-vision separation checks;
# the light blue and aqua are below 3:1 contrast, so every line is also labelled directly.
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ORDINAL = {0.5: "#86b6ef", 0.75: "#2a78d6", 1.0: "#104281"}

# (label, CSV, condition filter, colour, marker) for the main runs, in plotting order.
DATASETS = [
    ("KITTI 2015", "ci_kitti_main.csv", None, "#eb6834", "s"),
    ("DSEC day", "ci_dsec_main.csv", "day", "#86b6ef", "o"),
    ("DSEC dusk", "ci_dsec_main.csv", "dusk", "#2a78d6", "o"),
    ("DSEC night", "ci_dsec_main.csv", "night", "#104281", "o"),
    ("Argoverse 1.1", "ci_argoverse_main.csv", None, "#1baf7a", "D"),
]
DSEC_CONDITIONS = ("day", "dusk", "night")


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 10, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK2, "ytick.labelcolor": INK2, "legend.frameon": False,
        "lines.linewidth": 2, "lines.markersize": 6,
    })


def save(fig, out_dir, name):
    for ext in ("png", "pdf"):
        path = os.path.join(out_dir, f"{name}.{ext}")
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(f"wrote {path}")
    plt.close(fig)


def load_main(summaries):
    """Rows of the main-run CI tables, labelled per dataset / condition."""
    parts = []
    for label, name, cond, _, _ in DATASETS:
        t = pd.read_csv(os.path.join(summaries, name))
        if cond is not None:
            t = t[t["condition"] == cond]
        parts.append(t.assign(label=label))
    return pd.concat(parts, ignore_index=True)


def fig_headline(main, out_dir):
    t = main[main["metric"] == "BAD10R10"].set_index("label").loc[[d[0] for d in DATASETS]]
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    y = np.arange(len(t))[::-1]
    ax.barh(y, t["value"], height=0.55, color=[d[3] for d in DATASETS])
    ax.errorbar(t["value"], y, xerr=[t["value"] - t["lo"], t["hi"] - t["value"]],
                fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for yi, (_, r) in zip(y, t.iterrows()):
        ax.text(r["hi"] + 0.12, yi, f"{r['value']:.2f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, t.index)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(t["hi"]) * 1.25)
    ax.set_xlabel("BAD10R10 (%), error > 10 px and > 10% of GT; lower is better")
    ax.set_title("Zero-shot FoundationStereo (ViT-L, full resolution)", loc="left", fontsize=10, color=INK)
    ax.tick_params(axis="y", length=0)
    save(fig, out_dir, "fig_headline_bad10r10")


def bin_mid(metric):
    lo, hi = metric[len("AbsRel_"):-1].split("-")
    return (float(lo) + float(hi)) / 2


def label_line_ends(ax, ends, gap_pt=10.5, near_pt=80):
    """Direct labels right of each line's last point, nudged apart vertically where they
    would overlap (labels closer than near_pt horizontally keep gap_pt between them)."""
    ax.figure.canvas.draw()  # fix limits and transforms first
    to_pt = 72 / ax.figure.dpi
    pts = [(ax.transData.transform((x, y)) * to_pt, x, y, text) for x, y, text in ends]
    placed = []  # (x_pt, y_pt) of labels already placed
    for (xp, yp), x, y, text in sorted(pts, key=lambda p: p[0][1]):
        y_new = yp
        for px, py in placed:
            if abs(px - xp) < near_pt and y_new < py + gap_pt:
                y_new = py + gap_pt
        placed.append((xp, y_new))
        ax.annotate(text, (x, y), xytext=(6, y_new - yp), textcoords="offset points",
                    va="center", fontsize=8.5, color=INK2)


def fig_distance(main, out_dir):
    t = main[main["metric"].str.startswith("AbsRel_")].copy()
    t["mid"] = t["metric"].map(bin_mid)
    fig, ax = plt.subplots(figsize=(5.8, 3.6))
    handles, ends = [], []
    for label, _, _, color, marker in DATASETS:
        d = t[t["label"] == label].sort_values("mid")
        ax.fill_between(d["mid"], d["lo"], d["hi"], color=color, alpha=0.15, linewidth=0)
        h, = ax.plot(d["mid"], d["value"], color=color, marker=marker,
                     markeredgecolor=SURFACE, markeredgewidth=1.5, markersize=7, label=label)
        handles.append(h)
        ends.append((d["mid"].iloc[-1], d["value"].iloc[-1], label))
    ax.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(4, 330)
    ax.set_ylim(0, None)
    label_line_ends(ax, ends)
    ax.set_xlabel("ground-truth distance (m, bin centers, log scale)")
    ax.set_ylabel("depth AbsRel")
    ax.set_title("Depth AbsRel vs. distance, ViT-L full resolution (95% CI bands)",
                 loc="left", fontsize=10, color=INK)
    ax.legend(handles=handles, loc="upper left", fontsize=8.5)
    save(fig, out_dir, "fig_absrel_vs_distance")


def load_efficiency(summaries, name):
    """Efficiency table (runtime per config) joined with paired bootstrap differences."""
    eff = pd.read_csv(os.path.join(summaries, f"efficiency_{name}.csv"))
    ci = pd.read_csv(os.path.join(summaries, f"ci_efficiency_{name}.csv"))
    keys = ["run"] + (["condition"] if "condition" in eff.columns else [])
    ci = ci.pivot_table(index=keys, columns="metric", values=["diff", "diff_lo", "diff_hi"])
    ci.columns = [f"{m}_{s}" for s, m in ci.columns]
    t = eff.merge(ci.reset_index(), on=keys, how="left")
    for m in ("BAD10R10", "D1"):  # the reference run is the zero line
        for s in ("diff", "diff_lo", "diff_hi"):
            t[f"{m}_{s}"] = t[f"{m}_{s}"].fillna(0.0)
    return t


def fig_speed_accuracy(summaries, out_dir):
    dsec = load_efficiency(summaries, "dsec")
    argo = load_efficiency(summaries, "argoverse")
    panels = [(f"DSEC {c}", dsec[dsec["condition"] == c]) for c in DSEC_CONDITIONS]
    panels = [(f"{title} ({int(t['frames'].iloc[0])} frames)", t)
              for title, t in panels + [("Argoverse 1.1", argo)]]
    metrics = [("BAD10R10", "Δ BAD10R10 (pp)"), ("D1", "Δ D1 (pp)")]
    fig, axes = plt.subplots(len(metrics), len(panels), figsize=(13, 6), sharex="col")
    for col, (title, t) in enumerate(panels):
        for row, (metric, ylabel) in enumerate(metrics):
            ax = axes[row, col]
            ax.axhline(0, color=AXIS, linewidth=1, zorder=1)
            for (vit, scale), g in t.groupby(["vit", "scale"]):
                g = g.sort_values("iters")
                color = ORDINAL[float(scale)]
                filled = vit == "vitl"
                x, y = g["runtime_med_s"], g[f"{metric}_diff"]
                ax.errorbar(x, y, yerr=[y - g[f"{metric}_diff_lo"], g[f"{metric}_diff_hi"] - y],
                            fmt="none", ecolor=color, elinewidth=0.8, alpha=0.45, zorder=2)
                ax.plot(x, y, color=color, linewidth=1.2, zorder=3, alpha=1 if filled else 0.7)
                ax.scatter(x, y, s=[18 + 6 * (i // 8) for i in g["iters"]],
                           marker="o" if filled else "s", zorder=4,
                           facecolor=color if filled else SURFACE, edgecolor=color, linewidth=1.5)
            ref = t[(t["vit"] == "vitl") & (t["scale"] == 1.0) & (t["iters"] == 32)]
            if len(ref):
                ax.annotate("reference", (ref["runtime_med_s"].iloc[0], 0), xytext=(7, 0),
                            textcoords="offset points", fontsize=7.5, color=INK2, va="center")
            pick = t[(t["vit"] == "vitl") & (t["scale"] == 0.75) & (t["iters"] == 16)]
            ax.scatter(pick["runtime_med_s"], pick[f"{metric}_diff"], s=150, marker="o", zorder=5,
                       facecolor="none", edgecolor=INK, linewidth=1)
            ax.set_xscale("log")
            ticks = [0.3, 0.5, 1, 2, 5, 10]
            ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
            ax.minorticks_off()
            if row == 0:
                ax.set_title(title, loc="left", fontsize=10, color=INK)
            if row == len(metrics) - 1:
                ax.set_xlabel("runtime per frame (s, A40, log scale)")
            if col == 0:
                ax.set_ylabel(ylabel)
    legend = [Line2D([], [], color=ORDINAL[s], marker="o", linestyle="-", markersize=6,
                     label=f"scale {s:g}") for s in ORDINAL]
    legend += [Line2D([], [], color=INK2, marker="o", linestyle="none", markersize=6, label="ViT-L"),
               Line2D([], [], color=INK2, marker="s", markerfacecolor=SURFACE, linestyle="none",
                      markersize=6, label="ViT-S"),
               Line2D([], [], color=INK, marker="o", markerfacecolor="none", markersize=10,
                      linestyle="none", label="ViT-L 0.75 / 16 it"),
               Line2D([], [], color="none", label="along a line: 8 / 16 / 32 iterations")]
    fig.legend(handles=legend, loc="upper center", ncol=7, fontsize=8.5, bbox_to_anchor=(0.5, 1.04))
    fig.text(0.5, 1.075, "Change vs. ViT-L / scale 1 / 32 iterations on the same frames "
             "(paired sequence bootstrap, 95% CI); below 0 = better", ha="center", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, out_dir, "fig_speed_accuracy")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    out_default = os.environ.get("OUTPUT_DIR", ".")
    p.add_argument("--summaries", default=os.path.join(out_default, "summaries"))
    p.add_argument("--out", default=os.path.join(out_default, "figures"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    main_runs = load_main(args.summaries)
    fig_headline(main_runs, args.out)
    fig_distance(main_runs, args.out)
    fig_speed_accuracy(args.summaries, args.out)


if __name__ == "__main__":
    main()
