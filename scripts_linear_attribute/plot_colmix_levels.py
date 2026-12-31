#!/usr/bin/env python3
"""
Figure 5 heatmaps split by column-shuffle level: one column per level d (0 = natural),
one row per rule (Novelty, Residual). Plotting only, from a run_awa2_panel.py reweighting
CSV made with --der-kind column (the level is the `t` column).

All panels share the (rho_a, rho_b) grid of the FULL run, so a cell is the same region in
every column, and each rule has one colour scale across its row (every drawn cell sets it,
as with --scale-all-cells, unless --scale-min-count restricts it). The per-pair scalar and gap are the paper's: Grel, window mean
over u in [--u-lo, --u-hi].

Usage:
    python scripts_linear_attribute/plot_colmix_levels.py \
        --input results/attribute/awa2_reweight_k85.csv --rho-b-alpha 0.5 --short-titles --min-count 1
writes Fig. 19 to figs_paper/fig19_awa2_permutation_levels.pdf (--output to change it).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator

import plot_new_fig5 as f5
from plot_new_fig5 import f6, cell_means, RULES, RULE_COLOR, BOUNDARY, FS, SCALE_MARGIN
from src.plot_utils import setup_rcparams, savefig_pdf
from src.panel_common import PAPER_PCA_RANK


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", default="figs_paper/fig19_awa2_permutation_levels.pdf")
    p.add_argument("--bins", type=int, default=6)
    p.add_argument("--u-lo", type=float, default=0.4)
    p.add_argument("--u-hi", type=float, default=0.6)
    p.add_argument("--min-count", type=int, default=1, help="cells with fewer pairs are blank")
    p.add_argument("--scale-min-count", type=int, default=None,
                   help="cells allowed to set the colour scale (default: every drawn cell). "
                        "e.g. 10 draws thin cells but keeps them from stretching the range")
    p.add_argument("--label", default="", help="prefix for the column titles, e.g. 'K=8'")
    p.add_argument("--rho-b-alpha", type=float, default=None,
                   help="bin on hat rho_b / sqrt(alpha), as plot_new_fig5.py --rho-b-alpha")
    p.add_argument("--pca-rank", type=int, default=PAPER_PCA_RANK,
                   help="stop unless the CSV was solved at this PCA rank (0 skips the check)")
    p.add_argument("--score-rank", type=int, default=None,
                   help="novelty-score rank the CSV must have (default: --pca-rank)")
    p.add_argument("--short-titles", action="store_true",
                   help="titles are just 'd/K shuffled' and the pair count (rows are told "
                        "apart by title colour), with a little more room between the rows")
    a = p.parse_args()
    setup_rcparams()
    f5.GAP = "grel"
    f5.RHO_B_ALPHA = a.rho_b_alpha
    f5.PCA_RANK = a.pca_rank
    f5.SCORE_RANK = a.score_rank
    cfg = dict(f5.DATASETS["awa2"], rho_a="rho_a", rho_b="rho_b")
    d = f5.load(a.input, cfg, a.u_lo, a.u_hi)
    nb = f6.N_GRID_BINS = a.bins
    ae = np.linspace(d.ra.min(), d.ra.max(), nb + 1)
    be = np.linspace(d.rb.min(), d.rb.max(), nb + 1)
    levels = sorted(d.t.unique())
    K = int(max(levels))

    # Each row's colour bar sits horizontally under that row, label running along it.
    col_pad = 0.2 if a.short_titles else 1.2      # short titles: tighter columns
    cb_room = 1.0                                  # inches per row for the bar + its label
    fig_w = len(levels) * (f6.PANEL_SIZE + col_pad) + 0.8
    fig_h = 2 * (f6.PANEL_SIZE + 1.2 + cb_room)
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(2, len(levels), figure=fig,
                  wspace=0.15 if a.short_titles else 0.30, hspace=0.70 if a.short_titles else 0.50,
                  left=0.05, right=0.98, bottom=0.13, top=0.94)
    for i, (rule, rlab) in enumerate(RULES):
        g_all = d[d.method == rule]
        scale_min = a.min_count if a.scale_min_count is None else a.scale_min_count
        v = max(np.abs(np.concatenate([cell_means(g_all[g_all.t == t], "mean", ae, be, nb, scale_min)
                                       for t in levels])).max() * SCALE_MARGIN, 1e-6)
        print(f"{rlab}: shared scale +/-{v:.4f}")
        row_axes = []
        for j, t in enumerate(levels):
            g = g_all[g_all.t == t].rename(columns={"ra": "rho_a", "rb": "rho_b"}).copy()
            g["diff"], g["budget"] = g["mean"], 1.0
            ax = fig.add_subplot(gs[i, j])
            row_axes.append(ax)
            im = f6.draw_heatmap_panel(ax, g, 1.0, ae, be, -v, v, show_ylabel=(j == 0), cmap="RdBu",
                                       diverging=True, min_count=a.min_count, cell_fontweight="normal",
                                       show_boundary=BOUNDARY[rule]["line"], boundary_lw=f5.BOUNDARY_LW,
                                       cell_fontsize=FS["cell"] - 0.3, count_fontsize=FS["count"],
                                       axis_label_fontsize=FS["axis"] - 2, tick_fontsize=FS["tick"] - 2)
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            ax.set_box_aspect(1)
            head = "natural (d = 0)" if t == 0 else f"{int(t)} of {K} shuffled"
            if a.short_titles:
                head = f"{int(t)}/{K} shuffled"
            ax.set_title((f"{head}\n(n = {len(g)} pairs)" if a.short_titles else
                          f"{rlab}: {a.label + ', ' if a.label else ''}{head}\n(n = {len(g)} pairs)"),
                         fontsize=FS["title"] - 7, color=RULE_COLOR[rule])
            c = g[g.rho_b < g.rho_a / 2]
            print(f"    d={int(t):3d}  n={len(g):5d}  conflict n={len(c):5d}  {c['diff'].mean():+.4f} "
                  f"[{100 * (c['diff'] > 0).mean():3.0f}% > 0]")
        # Horizontal bar under the row: middle ~22% of the row's width, below the x-axis labels.
        for ax in row_axes:
            ax.apply_aspect()
        p0, p1 = row_axes[0].get_position(), row_axes[-1].get_position()
        span = p1.x1 - p0.x0
        cb_h, cb_gap = 0.14 / fig_h, 0.72 / fig_h      # bar height, gap below the axes (fig units)
        cax = fig.add_axes([p0.x0 + 0.39 * span, p0.y0 - cb_gap - cb_h, 0.22 * span, cb_h])
        cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.ax.xaxis.set_major_locator(MaxNLocator(nbins=4, symmetric=True))
        cb.ax.tick_params(labelsize=FS["cbar_tick"] - 2)
        cb.set_label(r"relative retention gap $G_{\mathrm{rel}}$" if a.short_titles else
                     f"relative retention gap (mean, u in [{a.u_lo:g}, {a.u_hi:g}])", fontsize=FS["cbar"] - 3)
    savefig_pdf(fig, a.output)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
