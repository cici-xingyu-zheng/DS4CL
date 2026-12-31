#!/usr/bin/env python3
"""
Figure 5 and supplements: plotting only, from the CSVs run_new_fig5.py wrote.

Reads results/attribute/. --panel {5b,5c,17,18a,18b} draws that paper panel with the
paper's settings and writes it to figs_paper/ under its figure name (PANELS below).
Without --panel the output goes to figs_all/attribute_*.pdf, named from the options. No solving here,
so the plots can be re-cut without touching the runs.

What it draws, per dataset (CUB-200 and AwA2):

  reweighting     (rho_a, rho_b) heatmap, novelty and residual, of the per-pair window
                  mean of the matched-eps2 curve
  hard selection  the same heatmap, one column per budget (0.3 / 0.5 / 0.7)

--max-win adds the MAX-inside-the-window version of every figure as a sibling file.

The reweighting reference is the uniform-weight arm; the hard-selection reference is
random keep-sets of the same size. The scalar window is fixed at U_WINDOW for both
datasets so the panels are directly comparable (the per-dataset derived u_lo differs).

Note on the MAX panels: the maximum of a noisy curve is upward biased. The size of that
bias is printed from the control arm (residual-permuted for reweighting, random-vs-random
for selection).

Usage:
    python scripts_linear_attribute/plot_new_fig5.py --panel 5b
    python scripts_linear_attribute/plot_new_fig5.py --cub-bins 10 --only cub
"""
import argparse
import itertools
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import FuncFormatter

from src.plot_utils import setup_rcparams, savefig_pdf
from src.reweight import U_GRID, U_WINDOW, window_scalar, window_max
from src.panel_common import PAPER_PCA_RANK
import plot_fig6_cub as f6

RG = [f"retgap_u{k:02d}" for k in range(len(U_GRID))]
# which per-u gap the heatmaps summarize: G / eps1[W0] (retgap) or G / eps1_ref(u) (Grel).
# Hard-selection CSVs written before Grel was added to that solve carry retgap alone.
GAP_COLS = {"retgap": RG, "grel": [f"Grel_u{k:02d}" for k in range(len(U_GRID))]}
GAP_LABEL = {"retgap": "retention gap", "grel": "relative retention gap"}
GAP = "retgap"
RULES = [("score_c_norm", "Novelty"), ("score_a_norm", "Residual")]
CTRL = {"reweight": "score_a_perm", "hardsel": "random"}
SCALAR_LAB = {"mean": "window mean", "max_win": "MAX in window"}

DATASETS = {
    "cub": dict(label="CUB-200", reweight="cub200_reweight.csv", hardsel="cub200_hardsel.csv",
                rho_a="rho_a", rho_b="rho_b", ref="uniform"),
    "awa2": dict(label="AwA2", reweight="awa2_reweight.csv", hardsel="awa2_hardsel.csv",
                 rho_a="rho_a_fixed", rho_b="rho_b_fixed", ref="uniform"),
}


CTX_KEYS = {"cub": ["supergroup_A", "supergroup_B", "attr_group_pair", "partner_idx"],
            "awa2": ["pair"]}


def subsample(d, key, n, seed):
    """Keep a random n of the CONTEXTS, with every method/budget row for each.

    Sampling whole contexts (not rows) keeps each rule paired with its own reference, so
    the gap is unaffected -- only the number of pairs behind each cell changes.
    """
    cols = [c for c in CTX_KEYS[key] if c in d.columns]
    ids = d[cols].astype(str).agg("|".join, axis=1)
    uniq = pd.unique(ids)
    if n >= len(uniq):
        return d, len(uniq)
    keep = set(np.random.RandomState(seed).choice(uniq, size=n, replace=False))
    return d[ids.isin(keep)].copy(), n


ROUTE = "all"
RHO_B_ALPHA = None       # --rho-b-alpha: bin on hat rho_b / sqrt(alpha), still labelled hat rho_b
PCA_RANK = None          # --pca-rank: refuse a CSV solved at another rank (the paper presets set it)
SCORE_RANK = None        # --score-rank: the novelty-score rank the CSV must have (default: PCA_RANK)


def check_rank(d, path):
    """Stop unless every row of the solve CSV has pca_rank == PCA_RANK and
    score_rank == SCORE_RANK (PCA_RANK when --score-rank is not given)."""
    if not PCA_RANK:
        return
    for col, want in (("pca_rank", PCA_RANK), ("score_rank", SCORE_RANK or PCA_RANK)):
        found = sorted(int(v) for v in d[col].unique()) if col in d.columns else "no such column"
        if found != [want]:
            sys.exit(f"{path}: {col} is {found}, expected {want}.\n"
                     f"Solve it again with --pca-rank {PCA_RANK} --score-rank {SCORE_RANK or PCA_RANK}, or pass "
                     f"--pca-rank / --score-rank with the ranks of this file (--pca-rank 0 skips the check) "
                     f"to plot it as it is.")


def load(path, cfg, u_lo, u_hi, mean_u_lo=None):
    d = pd.read_csv(path)
    check_rank(d, path)
    if ROUTE != "all" and "kind" in d.columns:
        n0 = d["pair"].nunique() if "pair" in d.columns else len(d)
        d = d[d["kind"] == ROUTE].copy()
        n1 = d["pair"].nunique() if "pair" in d.columns else len(d)
        print(f"    route = {ROUTE}: kept {n1} of {n0} pairs")
    drop = [c for c in ("rho_a", "rho_b") if c in d.columns and c != cfg["rho_a"] and c != cfg["rho_b"]]
    d = d.drop(columns=drop).rename(columns={cfg["rho_a"]: "ra", cfg["rho_b"]: "rb"})
    if RHO_B_ALPHA is not None:
        d["rb"] = d.rb / np.sqrt(RHO_B_ALPHA)    # hat rho_b ~ sqrt(alpha) rho_b: undo the shrinkage
    V = d[GAP_COLS[GAP]].values.copy()
    d["mean"] = window_scalar(V, u_lo if mean_u_lo is None else mean_u_lo, u_hi)
    d["max_win"] = window_max(V, u_lo, u_hi)
    d["conflict"] = d.rb < d.ra / 2
    return d


def cell_means(g, col, ae, be, nb, min_count):
    ai = np.clip(np.digitize(g.ra, ae) - 1, 0, nb - 1)
    bi = np.clip(np.digitize(g.rb, be) - 1, 0, nb - 1)
    t = pd.DataFrame(dict(ai=ai, bi=bi, v=g[col].values)).groupby(["bi", "ai"]).agg(
        n=("v", "size"), mean=("v", "mean"))
    return t[t.n >= min_count]["mean"].values


SCALE_MARGIN = 1.08      # colour-scale end as a multiple of the largest cell mean
BOUNDARY_LW = 1.6        # the rho_b = rho_a/2 dashed line
CBAR_TICKS = 5           # ticks at -v, -v/2, 0, +v/2, +v: both ends and zero always shown
CBAR_SHRINK = 0.6        # bar length as a fraction of the panel width
CBAR_TICK_ROT = 30       # tick labels are long relative to the shortened bar
RULE_COLOR = {"score_c_norm": "#0072B2", "score_a_norm": "#D55E00"}
SUPP_TITLE_FS = 17       # stand-alone panels are narrower, so the title runs a bit smaller

FS = dict(cell=9.5, count=8.0, axis=16, tick=13, title=20, cbar=15, cbar_tick=12, legend=10)


# per-rule boundary decoration: the dashed rho_b = rho_a/2 line and the calibration bands
BOUNDARY = {"score_c_norm": dict(line=False, band=False),
            "score_a_norm": dict(line=True, band=False)}


def heat_grid(fig, gs, i, j, g, col, ae, be, nb, min_count, band, title, show_y,
              scale_min=None, label_cbar=True, show_line=True, title_color="black"):
    """min_count = cells drawn; scale_min = cells allowed to set the colour scale.

    They differ on the MAX panels, which draw every occupied cell (including 1-pair ones)
    but take the scale from cells with enough pairs to be meaningful -- otherwise a single
    thin cell stretches the range and flattens everything else.
    """
    cm = cell_means(g, col, ae, be, nb, scale_min if scale_min is not None else min_count)
    # end the ramp just BEYOND the most extreme displayed cell, so nothing saturates and
    # the two halves of the diverging map stay balanced around zero
    v = max(np.abs(cm).max() * SCALE_MARGIN, 1e-6) if len(cm) else 1e-6
    ax = fig.add_subplot(gs[i, j])
    h = g.rename(columns={"ra": "rho_a", "rb": "rho_b"}).copy()
    h["diff"] = h[col]
    h["budget"] = 1.0        # draw_heatmap_panel selects on this; subsetting is done upstream
    im = f6.draw_heatmap_panel(ax, h, 1.0, ae, be, -v, v, show_ylabel=show_y,
                               cmap="RdBu", diverging=True, band=band, min_count=min_count,
                               cell_fontweight="normal", show_boundary=show_line,
                               boundary_lw=BOUNDARY_LW,
                               cell_fontsize=FS["cell"], count_fontsize=FS["count"],
                               axis_label_fontsize=FS["axis"], tick_fontsize=FS["tick"],
                               legend_fontsize=FS["legend"])
    ax.set_box_aspect(1)          # nb x nb bins in a square box => every cell is square
    ax.set_title(title, fontsize=FS["title"], color=title_color)
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    # horizontal bar under each panel, below the x label, with few ticks
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.055, pad=0.17,
                      shrink=CBAR_SHRINK, ticks=np.linspace(-v, v, CBAR_TICKS))
    cb.ax.tick_params(labelsize=FS["cbar_tick"])
    for t in cb.ax.get_xticklabels():
        t.set_rotation(CBAR_TICK_ROT)
        t.set_ha("right")
        t.set_rotation_mode("anchor")
    # zero prints as "0", not "0.000"; the rest to two significant figures
    cb.ax.xaxis.set_major_formatter(
        FuncFormatter(lambda x, _: "0" if abs(x) < v * 1e-6 else f"{x:.2g}"))
    if label_cbar:
        cb.set_label(GAP_LABEL[GAP], fontsize=FS["cbar"], labelpad=4)
    return ax, v


def budget_label(b):
    return f"Budget = {100 * b:.0f}%"


def panel_fig(d, cols_spec, nb, min_count, band, suptitle, out, col_title, scale_min=None,
              head_only=False):
    """cols_spec: list of (subset dataframe, value column, column heading)."""
    ae = np.linspace(d.ra.min(), d.ra.max(), nb + 1)
    be = np.linspace(d.rb.min(), d.rb.max(), nb + 1)
    # one column of conditions (the reweighting figures) reads better with the two rules
    # side by side than stacked
    transpose = len(cols_spec) == 1
    nr, nc = (1, len(RULES)) if transpose else (len(RULES), len(cols_spec))
    top_in, bot_in = 0.45, 1.45      # room for the horizontal colourbar under each panel
    # head_only: tighter columns, more room between the rows, no colourbar label
    col_pad, row_pad, hspace = (0.7, 1.5, 0.35) if head_only else (1.9, 0.7, 0.50)
    if head_only:
        bot_in = 1.1
    fig_w = nc * (f6.PANEL_SIZE + col_pad) + 0.4  # a little wider, so the square box fits
    fig_h = nr * (f6.PANEL_SIZE + row_pad) + top_in + bot_in
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = GridSpec(nr, nc, figure=fig, left=0.08, right=0.97,
                  bottom=bot_in / fig_h, top=1 - top_in / fig_h, wspace=0.22 if head_only else 0.34, hspace=hspace)
    for i, (rule, rlab) in enumerate(RULES):
        for j, (sub, col, head) in enumerate(cols_spec):
            g = sub[sub.method == rule]
            gi, gj = (0, i) if transpose else (i, j)
            # single column (the reweighting figures): the scalar is in the caption, not
            # the title. Several columns (budgets): the column must still be identified.
            t = f"{rlab} vs {col_title}" if transpose else f"{rlab} vs {col_title}, {head}"
            if head_only and not transpose:
                t = head         # rows are told apart by the title colour and the caption
            dec = BOUNDARY.get(rule, dict(line=True, band=True))
            _, v = heat_grid(fig, gs, gi, gj, g, col, ae, be, nb, min_count,
                             band if dec["band"] else None, t, gj == 0, scale_min,
                             label_cbar=not head_only, show_line=dec["line"],
                             title_color=RULE_COLOR.get(rule, "black"))
            c = g[g.conflict]
            print(f"    {rlab:9s} {head:22s} scale +/-{v:.4f} | conflict n={len(c):6d} "
                  f"{c[col].mean():+.5f} [{100 * (c[col] > 0).mean():3.0f}% > 0]")
    savefig_pdf(fig, out)          # no suptitle: the caption carries it


def supp_single(d, col, rule, rlab, nb, min_count, band, ref, out, scale_min=None,
                head=None):
    """One rule, one panel, on its own: vertical colourbar on the right, black title.

    The multi-panel figures share a horizontal bar under each subplot and colour their
    titles by rule; a stand-alone supplement figure has no neighbours to be consistent
    with, so it goes back to the older arrangement.
    """
    g = d[d.method == rule].dropna(subset=[col])
    ae = np.linspace(d.ra.min(), d.ra.max(), nb + 1)
    be = np.linspace(d.rb.min(), d.rb.max(), nb + 1)
    cm = cell_means(g, col, ae, be, nb, scale_min if scale_min is not None else min_count)
    v = max(np.abs(cm).max() * SCALE_MARGIN, 1e-6) if len(cm) else 1e-6

    fig = plt.figure(figsize=(f6.PANEL_SIZE + 2.0, f6.PANEL_SIZE + 1.0))
    ax = fig.add_subplot(111)
    h = g.rename(columns={"ra": "rho_a", "rb": "rho_b"}).copy()
    h["diff"] = h[col]; h["budget"] = 1.0
    dec = BOUNDARY.get(rule, dict(line=True, band=True))
    im = f6.draw_heatmap_panel(ax, h, 1.0, ae, be, -v, v, show_ylabel=True,
                               cmap="RdBu", diverging=True,
                               band=band if dec["band"] else None, min_count=min_count,
                               cell_fontweight="normal", show_boundary=dec["line"],
                               boundary_lw=BOUNDARY_LW, cell_fontsize=FS["cell"],
                               count_fontsize=FS["count"], axis_label_fontsize=FS["axis"],
                               tick_fontsize=FS["tick"], legend_fontsize=FS["legend"])
    ax.set_box_aspect(1)
    ax.set_title(f"{rlab} vs {ref}" + (f", {head}" if head else ""),
                 fontsize=SUPP_TITLE_FS, color="black")
    if ax.get_legend() is not None:
        ax.get_legend().remove()
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                      ticks=np.linspace(-v, v, CBAR_TICKS))
    cb.ax.tick_params(labelsize=FS["cbar_tick"])
    cb.ax.yaxis.set_major_formatter(
        FuncFormatter(lambda x, _: "0" if abs(x) < v * 1e-6 else f"{x:.2g}"))
    cb.set_label(GAP_LABEL[GAP], fontsize=FS["cbar"], rotation=270, labelpad=18)
    c = g[g.conflict]
    print(f"    {rlab:9s} scale +/-{v:.4f} | conflict n={len(c):6d} {c[col].mean():+.5f} "
          f"[{100 * (c[col] > 0).mean():3.0f}% > 0]  -> {os.path.basename(out)}")
    fig.tight_layout()
    savefig_pdf(fig, out)


# Paper panels: output name in figs_paper/ and the options that select the data.
# PANEL_COMMON is the protocol shared by all of them (G_rel, mean over
# u in [0.4, 0.6], rho_b / sqrt(0.5), every occupied cell drawn and allowed
# to set the colour scale; only empty cells are blank).
PANEL_COMMON = ["--gap", "grel", "--mean-u-lo", "0.4", "--rho-b-alpha", "0.5",
                "--draw-min-count", "1", "--min-count", "1", "--pca-rank", str(PAPER_PCA_RANK)]
PANELS = {
    "5b": ("fig5b_cub_reweight",
           ["--only", "cub", "--parts", "reweight", "--csv-tag", "cub", "_k8", "--cub-bins", "6"]),
    "5c": ("fig5c_awa2_reweight",
           ["--only", "awa2", "--parts", "reweight", "--csv-tag", "awa2", "_k8",
            "--subsample", "awa2", "3000", "--coords", "awa2", "sweep"]),
    "17": ("fig17_awa2_hardsel",
           ["--only", "awa2", "--parts", "hardsel", "--csv-tag", "awa2", "_k8",
            "--subsample", "awa2", "3000", "--coords", "awa2", "sweep", "--budget-only-title"]),
    "18a": ("fig18a_cub_15_outputs",
            ["--only", "cub", "--parts", "reweight", "--csv-tag", "cub", "_k15", "--cub-bins", "6"]),
    "18b": ("fig18b_awa2_85_outputs",
            ["--only", "awa2", "--parts", "reweight", "--csv-tag", "awa2", "_k85",
             "--coords", "awa2", "sweep"]),
}

# The solve that writes each panel's CSV, named when that CSV is missing. $CUB and $AWA
# are the option sets defined under "Solves" in scripts_linear_attribute/README.md.
_ATTR8 = "--attr-indices 53 73 75 18 36 74 45 19"
PANEL_SOLVE = {
    "5b": "PYTHONHASHSEED=0 python scripts_linear_attribute/run_matched_eps2_cub.py $CUB",
    "5c": f"python scripts_linear_attribute/run_awa2_panel.py $AWA {_ATTR8}",
    "17": f"python scripts_linear_attribute/run_awa2_panel.py $AWA {_ATTR8} "
          "--hardsel-budgets 0.3 0.5 0.7",
    "18a": "PYTHONHASHSEED=0 python scripts_linear_attribute/run_matched_eps2_cub.py $CUB "
           "--output-dim 15",
    "18b": "python scripts_linear_attribute/run_awa2_panel.py $AWA --attr-indices $(seq 0 84) "
           "--der-grades 21 43 64 85",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/attribute")
    p.add_argument("--panel", choices=list(PANELS), default=None,
                   help="draw this paper panel with the paper's settings and write it to "
                        "figs_paper/ under its figure name; later options override the preset")
    p.add_argument("--figdir", default=None,
                   help="default figs_paper with --panel, figs_all otherwise")
    p.add_argument("--only", nargs="+", choices=["cub", "awa2"], default=["cub", "awa2"])
    p.add_argument("--cub-bins", type=int, default=10)
    p.add_argument("--awa2-bins", type=int, default=6)
    p.add_argument("--min-count", type=int, default=10,
                   help="cells allowed to set the colour scale. Thinner cells are still "
                        "drawn (see --draw-min-count) but cannot stretch the range")
    p.add_argument("--route", choices=["all", "natural", "deranged"], default="all",
                   help="AwA2 only: keep all pairs, or only the natural / deranged route "
                        "(the derangement assigns task-2 images another class's value on "
                        "2-8 of the 8 attributes, on a third of pairs)")
    p.add_argument("--supp", action="store_true",
                   help="emit one stand-alone single-rule figure per panel instead of the "
                        "multi-panel layout: vertical colourbar on the right, black title, "
                        "named attribute_supp_*")
    p.add_argument("--hardsel-supp-scalars", nargs="+", choices=["max_win", "mean"],
                   default=["mean"], help="per-pair summaries drawn as stand-alone "
                   "hard-selection panels under --supp (the mean uses --mean-u-lo)")
    p.add_argument("--max-win", action="store_true",
                   help="also write the MAX-inside-the-window figures (attribute_*_max_win*). "
                        "Off by default: only the window-mean figures are written")
    p.add_argument("--no-budget-title", action="store_true",
                   help="drop the ', budget b' part of the stand-alone hard-selection titles "
                        "(the budget stays in the filename)")
    p.add_argument("--budget-only-title", action="store_true",
                   help="multi-panel hard-selection figures: title each panel with just "
                        "'Budget = 30%%', dropping the '<rule> - random' part")
    p.add_argument("--budgets", nargs="+", type=float, default=None,
                   help="restrict the hard-selection panels to these budgets")
    p.add_argument("--scale-all-cells", action="store_true",
                   help="let EVERY drawn cell set the colour scale, so nothing saturates. "
                        "Off by default because a one-pair cell can then stretch the range "
                        "and flatten the bulk")
    p.add_argument("--draw-min-count", type=int, default=1,
                   help="cells drawn, on every panel (1 = show every occupied cell, "
                        "thin ones included). Set to --min-count to blank the thin ones")
    p.add_argument("--u-lo", type=float, default=U_WINDOW[0])
    p.add_argument("--coords", nargs=2, action="append", metavar=("DATASET", "KIND"),
                   default=[], help="which estimator's coordinates to bin on: "
                                    "'sweep' (the Experiment-1 estimators, fixed rank 50) or "
                                    "'fixed' (noise-floor rank, CCA-restricted rho_b). "
                                    "Defaults: cub sweep, awa2 fixed. e.g. --coords awa2 sweep")
    p.add_argument("--subsample", nargs=2, action="append", metavar=("DATASET", "N"),
                   default=[], help="down-sample a dataset to N contexts before plotting, "
                                    "e.g. --subsample cub 1500. Repeatable.")
    p.add_argument("--subsample-seed", type=int, default=0)
    p.add_argument("--csv-tag", nargs=2, action="append", metavar=("DATASET", "TAG"),
                   default=[], help="read <name><TAG>.csv instead of <name>.csv for that "
                                    "dataset, e.g. --csv-tag cub _draw3000")
    p.add_argument("--parts", nargs="+", choices=["reweight", "hardsel"],
                   default=["reweight", "hardsel"], help="which figure families to draw")
    p.add_argument("--suffix", default="", help="appended to every output filename")
    p.add_argument("--mean-u-lo", type=float, default=None,
                   help="lower edge of the window for the MEAN panels only, if it should "
                        "differ from --u-lo. Files then get a _u<lo> suffix so both "
                        "versions can coexist.")
    p.add_argument("--u-hi", type=float, default=U_WINDOW[1])
    p.add_argument("--gap", choices=list(GAP_COLS), default="retgap",
                   help="retgap = G / eps1[W0] (default); grel = G / eps1 of the reference "
                        "(uniform weights, or the random keep-sets) at the same u. grel adds "
                        "a _grel filename suffix. A hard-selection CSV without Grel columns "
                        "is skipped")
    p.add_argument("--pca-rank", type=int, default=None,
                   help="stop unless the CSVs were solved with this PCA rank for the novelty score and "
                        f"both similarity estimates (the --panel presets set {PAPER_PCA_RANK}; 0 skips the check)")
    p.add_argument("--score-rank", type=int, default=None,
                   help="novelty-score rank the CSVs must have (default: --pca-rank); for files solved "
                        "with different ranks for the score and the similarity estimates")
    p.add_argument("--rho-b-alpha", type=float, default=None,
                   help="correct the rho_b under-estimate: hat rho_b ~ sqrt(alpha) rho_b, so "
                        "bin (and classify conflict) on hat rho_b / sqrt(alpha). Adds a "
                        "_rbalpha<alpha> filename suffix")
    p.add_argument("--band", nargs="+", type=float, default=[0.06, 0.18])
    a = p.parse_args()
    panel_name = None
    if a.panel:
        # the preset first, then the command line, so explicit options win
        panel_name, preset = PANELS[a.panel]
        a = p.parse_args(preset + PANEL_COMMON + sys.argv[1:])
        if a.supp or a.max_win:
            p.error("--panel writes one file; it cannot be combined with --supp or --max-win")
    if a.figdir is None:
        a.figdir = "figs_paper" if panel_name else "figs_all"

    def main_out(default_name):
        """Path of a main figure: the paper name with --panel, else named from the options."""
        return os.path.join(a.figdir, f"{panel_name}.pdf" if panel_name else default_name)

    global ROUTE, GAP, RHO_B_ALPHA, PCA_RANK, SCORE_RANK
    ROUTE, GAP, RHO_B_ALPHA, PCA_RANK, SCORE_RANK = a.route, a.gap, a.rho_b_alpha, a.pca_rank, a.score_rank
    if GAP != "retgap":
        a.suffix += f"_{GAP}"
    if RHO_B_ALPHA is not None:
        a.suffix += f"_rbalpha{RHO_B_ALPHA:g}"
    setup_rcparams()
    scalars = ("mean", "max_win") if a.max_win else ("mean",)
    band = list(zip(a.band, ["boundary $\\pm$%.2f (1$\\sigma$, calibration)" % a.band[0],
                             "boundary $\\pm$%.2f (95%%, calibration)" % a.band[1]][:len(a.band)]))

    for key in a.only:
        cfg = dict(DATASETS[key])
        kind = next((v for k, v in a.coords if k == key), None)
        if kind:
            cfg["rho_a"], cfg["rho_b"] = (("rho_a", "rho_b") if kind == "sweep"
                                          else ("rho_a_fixed", "rho_b_fixed"))
            print(f"\n{cfg['label']}: binning on the {kind} estimators "
                  f"({cfg['rho_a']}, {cfg['rho_b']})")
        tag = next((t for k, t in a.csv_tag if k == key), "")
        for part in ("reweight", "hardsel"):
            cfg[part] = cfg[part].replace(".csv", f"{tag}.csv")
        nb = a.cub_bins if key == "cub" else a.awa2_bins
        lab = cfg["label"]
        f6.N_GRID_BINS = nb

        sub_n = next((int(n) for k, n in a.subsample if k == key), None)

        rw = os.path.join(a.results, cfg["reweight"])
        if panel_name:
            # a paper panel is one file from one CSV: fail loudly if that CSV is absent
            for part in a.parts:
                need = os.path.join(a.results, cfg[part])
                if not os.path.exists(need):
                    sys.exit(f"plot_new_fig5.py --panel {a.panel}: missing {need}\n"
                             f"Make it first with:\n"
                             f"    {PANEL_SOLVE[a.panel]} --output {need}\n"
                             f"($CUB and $AWA are defined under \"Solves\" in "
                             f"scripts_linear_attribute/README.md)")
        if "reweight" in a.parts and os.path.exists(rw):
            d = load(rw, cfg, a.u_lo, a.u_hi, a.mean_u_lo)
            if sub_n:
                d, got = subsample(d, key, sub_n, a.subsample_seed)
                print(f"\n{lab} reweighting: down-sampled to {got} contexts "
                      f"(seed {a.subsample_seed})")
            ctrl = d[d.method == CTRL["reweight"]]
            for sc in scalars:
                lo = a.mean_u_lo if (sc == "mean" and a.mean_u_lo is not None) else a.u_lo
                sfx = f"_u{int(round(lo * 100)):02d}" if lo != a.u_lo else ""
                print(f"\n{lab} reweighting, {SCALAR_LAB[sc]} over u in [{lo}, {a.u_hi}] "
                      f"({nb}x{nb} bins):")
                if not ctrl.empty:
                    print(f"    control (permuted residual) {ctrl[ctrl.conflict][sc].mean():+.5f}"
                          f"  <- the bias floor for this summary")
                if a.supp:
                    for rule, rlab in RULES:
                        supp_single(d, sc, rule, rlab, nb, a.draw_min_count, band, "uniform",
                                    os.path.join(a.figdir,
                                                 f"attribute_supp_{key}_reweight_{sc}"
                                                 f"_{rlab.lower()}{sfx}{a.suffix}.pdf"),
                                    scale_min=(a.draw_min_count if a.scale_all_cells else a.min_count))
                    continue
                panel_fig(d, [(d, sc, SCALAR_LAB[sc])], nb, a.draw_min_count, band,
                          f"{lab}: reweighting at matched $\\epsilon_2$, $\\beta$=1 "
                          f"({SCALAR_LAB[sc]} over u$\\in$[{lo:g},{a.u_hi:g}])",
                          main_out(f"attribute_{key}_reweight_{sc}{sfx}{a.suffix}.pdf"), "uniform",
                          scale_min=(a.draw_min_count if a.scale_all_cells else a.min_count))

        hs = os.path.join(a.results, cfg["hardsel"])
        if "hardsel" not in a.parts:
            pass
        elif os.path.exists(hs) and not set(GAP_COLS[GAP]) <= set(pd.read_csv(hs, nrows=0).columns):
            print(f"\n{lab} hard selection: skipped, {cfg['hardsel']} has no {GAP} columns "
                  f"(re-run the solve to add them)")
        elif os.path.exists(hs):
            d = load(hs, cfg, a.u_lo, a.u_hi, a.mean_u_lo)
            if sub_n:
                d, got = subsample(d, key, sub_n, a.subsample_seed)
                print(f"\n{lab} hard selection: down-sampled to {got} contexts")
            budgets = sorted(d.budget.unique())
            if a.budgets:
                budgets = [b for b in budgets
                           if any(np.isclose(b, x) for x in a.budgets)]
            ctrl = d[d.method == CTRL["hardsel"]]
            for b in budgets:
                c = ctrl[np.isclose(ctrl.budget, b) & ctrl.conflict]
                print(f"    budget {b:g}: control (random vs random) mean {c['mean'].mean():+.5f}"
                      f" | MAX {c['max_win'].mean():+.5f}")
            if a.supp:
                for sc, b, (rule, rlab) in itertools.product(a.hardsel_supp_scalars, budgets, RULES):
                    # MAX keeps the original filename; the mean gets its scalar (and _u<lo>)
                    lo = a.mean_u_lo if (sc == "mean" and a.mean_u_lo is not None) else a.u_lo
                    tag = "" if sc == "max_win" else (
                        f"_mean_u{int(round(lo * 100)):02d}" if lo != a.u_lo else "_mean")
                    supp_single(d[np.isclose(d.budget, b)], sc, rule, rlab, nb,
                                a.draw_min_count, band, "random",
                                os.path.join(a.figdir,
                                             f"attribute_supp_{key}_hardsel_b{int(round(b*100)):02d}"
                                             f"{tag}_{rlab.lower()}{a.suffix}.pdf"),
                                scale_min=(a.draw_min_count if a.scale_all_cells else a.min_count),
                                head=None if a.no_budget_title else budget_label(b))
                continue
            for sc in scalars:
                # --mean-u-lo narrows the MEAN window only, exactly as for reweighting
                lo = a.mean_u_lo if (sc == "mean" and a.mean_u_lo is not None) else a.u_lo
                sfx = f"_u{int(round(lo * 100)):02d}" if lo != a.u_lo else ""
                print(f"\n{lab} hard selection, {SCALAR_LAB[sc]} over u in [{lo}, {a.u_hi}] "
                      f"({nb}x{nb} bins):")
                panel_fig(d, [(d[np.isclose(d.budget, b)], sc, budget_label(b)) for b in budgets],
                          nb, a.draw_min_count, band,
                          f"{lab}: hard selection at matched $\\epsilon_2$ ({SCALAR_LAB[sc]}, vs random)",
                          main_out(f"attribute_{key}_hardsel_{sc}{sfx}{a.suffix}.pdf"), "random",
                          scale_min=(a.draw_min_count if a.scale_all_cells else a.min_count),
                          head_only=a.budget_only_title)


if __name__ == "__main__":
    main()
