#!/usr/bin/env python3
"""Overview figures from the summary CSVs in $OUTPUT_DIR/summaries.

The report and poster figures are made by scripts/report_assets.py and scripts/poster_assets.py,
which reuse the plotting functions of this module at their own sizes.

  fig_headline_bad10r10   BAD10R10 per dataset (KITTI, DSEC day / dusk / night, Argoverse), 95% CI
  fig_absrel_vs_distance  depth AbsRel per ground-truth distance bin, 95% CI bands
  fig_speed_accuracy      runtime vs. paired change in BAD10R10 / D1 over the efficiency grid
  fig_label_coverage      DSEC label coverage and D1 vs. image brightness; measured vs.
                          coverage-adjusted D1 (only if coverage_summary.csv exists)
  fig_failure_taxonomy    frames per primary failure category and dataset / condition
                          (only if taxonomy_primary.csv exists)

Inputs (written by scripts/bootstrap_ci.py and scripts/efficiency_table.py):
  ci_kitti_main.csv, ci_dsec_main.csv, ci_argoverse_main.csv,
  efficiency_dsec.csv, efficiency_argoverse.csv, ci_efficiency_dsec.csv, ci_efficiency_argoverse.csv,
  coverage_summary.csv (scripts/label_coverage.py),
  taxonomy_primary.csv (scripts/failure_taxonomy.py summarize)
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

SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ORDINAL = {0.5: "#86b6ef", 0.75: "#2a78d6", 1.0: "#104281"}  # input scale, light to dark

# (label, CSV, condition filter, colour, marker) for the main runs, in plotting order. DSEC
# conditions use a light-to-dark blue ramp; lines are also labelled directly because the
# light colours have low contrast on white.
DATASETS = [
    ("KITTI 2015", "ci_kitti_main.csv", None, "#eb6834", "s"),
    ("DSEC day", "ci_dsec_main.csv", "day", "#86b6ef", "o"),
    ("DSEC dusk", "ci_dsec_main.csv", "dusk", "#2a78d6", "^"),
    ("DSEC night", "ci_dsec_main.csv", "night", "#104281", "v"),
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


def label_line_ends(ax, ends, gap_pt=10.5, near_pt=80, fontsize=8.5, leader_lw=0.4):
    """Direct labels right of each line's last point. Labels that would overlap (closer than
    near_pt horizontally and gap_pt vertically) are spread symmetrically around the mean of
    their line ends, so each stays as close as possible to its own line; a thin leader line
    joins a moved label to its line end."""
    ax.figure.canvas.draw()  # fix limits and transforms first
    to_pt = 72 / ax.figure.dpi
    pts = sorted([(ax.transData.transform((x, y)) * to_pt, x, y, text) for x, y, text in ends],
                 key=lambda p: p[0][1])
    # Groups of mutually close labels, merged until no two neighbouring groups overlap.
    groups = [[i] for i in range(len(pts))]
    target = [p[0][1] for p in pts]

    def layout(g):
        centre = sum(target[i] for i in g) / len(g)
        return [centre + (k - (len(g) - 1) / 2) * gap_pt for k in range(len(g))]

    merged = True
    while merged:
        merged = False
        for a_, b_ in zip(groups, groups[1:]):
            top_a, bottom_b = layout(a_)[-1], layout(b_)[0]
            near = any(abs(pts[i][0][0] - pts[j][0][0]) < near_pt for i in a_ for j in b_)
            if near and bottom_b - top_a < gap_pt:
                groups[groups.index(a_)] = a_ + b_
                groups.remove(b_)
                merged = True
                break
    floor = ax.transAxes.transform((0, 0))[1] * to_pt + gap_pt / 2  # keep labels inside the axes
    for g in groups:
        ys = layout(g)
        shift = max(0.0, floor - ys[0])
        for i, y_new in zip(g, ys):
            (xp, yp), x, y, text = pts[i]
            dy = y_new + shift - yp
            ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", va="center",
                        fontsize=fontsize, color=INK2,
                        arrowprops=dict(arrowstyle="-", color=MUTED, lw=leader_lw, shrinkA=0, shrinkB=2)
                        if abs(dy) > fontsize * 0.4 else None)


def fig_distance(main, out_dir, figsize=(5.8, 3.6), name="fig_absrel_vs_distance", title=True, fs=8.5,
                 markersize=7, xlim=(4, 330), legend=True):
    """Depth AbsRel per distance bin; figsize / fs / title / legend let the report reuse it at column width."""
    t = main[main["metric"].str.startswith("AbsRel_")].copy()
    t["mid"] = t["metric"].map(bin_mid)
    fig, ax = plt.subplots(figsize=figsize)
    handles, ends = [], []
    for label, _, _, color, marker in DATASETS:
        d = t[t["label"] == label].sort_values("mid")
        ax.fill_between(d["mid"], d["lo"], d["hi"], color=color, alpha=0.15, linewidth=0)
        h, = ax.plot(d["mid"], d["value"], color=color, marker=marker, markeredgecolor=SURFACE,
                     markeredgewidth=markersize / 5, markersize=markersize, label=label)
        handles.append(h)
        ends.append((d["mid"].iloc[-1], d["value"].iloc[-1], label))
    ax.set_xscale("log")
    ticks = [5, 10, 20, 50, 100, 200]
    ax.set_xticks(ticks, [str(v) for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(*xlim)
    ax.set_ylim(0, None)
    label_line_ends(ax, ends, gap_pt=fs * 1.25, fontsize=fs)
    ax.set_xlabel("ground-truth distance (m, bin centers, log scale)")
    ax.set_ylabel("depth AbsRel")
    if title:
        ax.set_title("Depth AbsRel vs. distance, ViT-L full resolution (95% CI bands)",
                     loc="left", fontsize=fs + 1.5, color=INK)
    if legend:  # the lines are also labelled at their ends
        ax.legend(handles=handles, loc="upper left", fontsize=fs)
    save(fig, out_dir, name)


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


def fig_label_coverage(summaries, out_dir, figsize=(13, 3.6), name="fig_label_coverage", fs=8.5, markersize=7,
                       titles=("Ground-truth coverage", "Error on labelled pixels", "What the missing labels may hide"),
                       ylabels=("labelled pixels in the LiDAR field of view (%)", "D1 on labelled pixels (%)"),
                       xlabel="image brightness (left-image luma; saturated 250+ omitted)", tick_rotation=0,
                       proxy_labels=("adjusted, scale-disagreement proxy", "adjusted, ViT-S-disagreement proxy"),
                       legend_panel=0, legend_loc="upper right", legend_headroom=1.0, adjusted_legend_loc="upper right",
                       adjusted_xmax=None, legend_ncol=1, cond_label="DSEC {}", width_ratios=(1, 1, 1.05)):
    """Coverage and D1 vs. brightness per DSEC condition; measured vs. coverage-adjusted D1."""
    path = os.path.join(summaries, "coverage_summary.csv")
    if not os.path.exists(path):
        print(f"skipped fig_label_coverage: no {path}")
        return
    t = pd.read_csv(path, keep_default_na=False, na_values=[""])
    colors = {d[2]: d[3] for d in DATASETS if d[2]}
    markers = {d[2]: d[4] for d in DATASETS if d[2]}
    fig, axes = plt.subplots(1, 3, figsize=figsize, gridspec_kw={"width_ratios": list(width_ratios)})
    for ax, quantity, ylabel, title in zip(axes, ("coverage_pct", "d1_pct"), ylabels, titles):
        # Saturated pixels (250+) are < 1% of the field of view in every condition: omitted.
        q = t[(t["factor"] == "luma") & (t["quantity"] == quantity) & (t["bin"] != "250+")]
        bins = list(dict.fromkeys(q["bin"]))
        x = np.arange(len(bins))
        for cond in DSEC_CONDITIONS:
            d = q[q["condition"] == cond].set_index("bin").loc[bins]
            ax.fill_between(x, d["lo"], d["hi"], color=colors[cond], alpha=0.15, linewidth=0)
            ax.plot(x, d["value"], color=colors[cond], marker=markers[cond], markeredgecolor=SURFACE,
                    markeredgewidth=markersize / 5, markersize=markersize, label=cond_label.format(cond))
        ax.set_xticks(x, bins, fontsize=fs, rotation=tick_rotation, ha="right" if tick_rotation else "center",
                      rotation_mode="anchor")
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, None)
        ax.set_title(title, loc="left", fontsize=fs + 1.5, color=INK)
    legend_ax = axes[legend_panel]
    handles = axes[0].get_legend_handles_labels()[0]
    if legend_loc == "outside right":  # beside the panel, so the axis ranges fit the data
        legend_ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=fs,
                         ncol=legend_ncol, handlelength=1.5, frameon=False, borderaxespad=0)
    else:
        legend_ax.set_ylim(0, legend_ax.get_ylim()[1] * legend_headroom)  # room for the legend above the data
        legend_ax.legend(handles=handles, loc=legend_loc, fontsize=fs, ncol=legend_ncol, handlelength=1.5,
                         columnspacing=1.0)

    ax = axes[2]
    q = t[t["factor"] == "all"]
    rows = [("measured", "d1_measured_lt50m_pct", None, "o", INK2, INK2),
            (proxy_labels[0], "d1_adjusted_lt50m_pct", "vitl_s0.75_it16", "D", "#eb6834", "#eb6834"),
            (proxy_labels[1], "d1_adjusted_lt50m_pct", "vits_s1_it32", "s", "#eb6834", SURFACE)]
    y0 = np.arange(len(DSEC_CONDITIONS))[::-1]
    for k, (label, quantity, alt, marker, edge, face) in enumerate(rows):
        sel = q[q["quantity"] == quantity]
        sel = sel[sel["alt"] == (alt or sel["alt"].iloc[0])].set_index("condition").loc[list(DSEC_CONDITIONS)]
        y = y0 + (1 - k) * 0.22
        ax.errorbar(sel["value"], y, xerr=[sel["value"] - sel["lo"], sel["hi"] - sel["value"]], fmt="none",
                    ecolor=edge, elinewidth=1, capsize=markersize / 3)
        ax.scatter(sel["value"], y, marker=marker, s=markersize ** 2, facecolor=face, edgecolor=edge,
                   linewidth=markersize / 5, zorder=3, label=label)
    ax.set_yticks(y0, [cond_label.format(c) for c in DSEC_CONDITIONS])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, adjusted_xmax)  # adjusted_xmax: room for the legend beside the rows
    ax.set_xlabel("D1 (%), pixels predicted closer than 50 m")
    ax.set_title(titles[2], loc="left", fontsize=fs + 1.5, color=INK)
    if adjusted_legend_loc == "outside right":
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=fs, frameon=False, borderaxespad=0,
                  handletextpad=0.3)
    else:  # framed, so that its markers are not read as data points next to the rows
        ax.legend(loc=adjusted_legend_loc, fontsize=fs - 0.5, frameon=True, edgecolor=AXIS, framealpha=1,
                  fancybox=False)
    fig.tight_layout()
    save(fig, out_dir, name)


CATEGORY_LABELS = {
    "low_light": "low light", "glare_lights": "glare /\nlight sources", "overexposure": "over-\nexposure",
    "reflective": "glass /\nreflections", "thin_structures": "thin / see-\nthrough", "textureless": "texture-\nless",
    "occlusion_boundary": "occlusion /\nboundaries", "spurious_blob": "spurious\nblob", "gt_artifact": "ground-truth\nartifact",
    "other": "other"}


def fig_failure_taxonomy(summaries, out_dir):
    path = os.path.join(summaries, "taxonomy_primary.csv")
    if not os.path.exists(path):
        print(f"skipped fig_failure_taxonomy: no {path}")
        return
    primary = pd.read_csv(path, index_col=0)
    any_ = pd.read_csv(os.path.join(summaries, "taxonomy_any.csv"), index_col=0)
    rows = [g for g in ["DSEC day", "DSEC dusk", "DSEC night", "Argoverse"] if g in primary.index]
    primary, any_ = primary.loc[rows], any_.reindex(index=rows, columns=primary.columns, fill_value=0)
    share = primary.div(primary.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(1.0 * len(primary.columns) + 2.2, 0.55 * len(rows) + 1.3))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("ramp", [SURFACE, "#86b6ef", "#2a78d6", "#104281"])
    ax.imshow(share.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i, g in enumerate(rows):
        for j, c in enumerate(primary.columns):
            n, extra = int(primary.loc[g, c]), int(any_.loc[g, c] - primary.loc[g, c])
            if n or extra:
                text = (str(n) if n else "") + (f" +{extra}" if extra else "")
                ax.text(j, i, text.strip(), ha="center", va="center", fontsize=9,
                        color=SURFACE if share.loc[g, c] > 0.45 else INK)
    ax.set_xticks(range(len(primary.columns)), [CATEGORY_LABELS.get(c, c) for c in primary.columns], fontsize=8.5)
    ax.set_yticks(range(len(rows)), [f"{g} ({int(primary.loc[g].sum())})" for g in rows])
    ax.tick_params(length=0)
    ax.grid(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Primary cause of the worst frames (number; +n = also a secondary cause)",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out_dir, "fig_failure_taxonomy")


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
    fig_label_coverage(args.summaries, args.out)
    fig_failure_taxonomy(args.summaries, args.out)


if __name__ == "__main__":
    main()
