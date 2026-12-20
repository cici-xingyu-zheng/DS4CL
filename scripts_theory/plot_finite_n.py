#!/usr/bin/env python3
"""
Figures for the finite-sample validation (scripts_theory/run_finite_n.py).

  figs_paper/ + figs_all/  fig6_finite_n            one panel: the two
                           reweighting schemes on a linear axis, where the
                           novelty sign flip is legible. --annotated also
                           writes fig6_finite_n_annotated, with the n -> infinity
                           values labelled.

Reads results/finite_n_gap.csv, so styling can be changed without rerunning.
Error bars are the t-based 95% CI of the mean over pools
(mean +/- t_{0.975, n_pools - 1} SE), matching fig4b/c. Dashed horizontals are the
infinite-sample asymptotes (C = I + 2M/tr(M), Lemma 1).

Usage:
    python scripts_theory/plot_finite_n.py
"""

import argparse
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as _t

mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8, "lines.linewidth": 1.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS_PAPER = os.path.join(_REPO, "figs_paper")
FIGS_ALL = os.path.join(_REPO, "figs_all")
CSV = os.path.join(_REPO, "results", "finite_n_gap.csv")

C_NOV, C_RES = "#0072B2", "#D55E00"      # same hexes as fig2_model / plot_utils
C_TOP = "#08306b"                        # darkest Blues: novelty-based hard selection
C_UNIF = "#7f7f7f"
UNITS = 1e-4                             # y is plotted in units of 1e-4

LABEL = {"rw_novelty": "novelty, reweighted", "rw_residual": "residual, reweighted",
         "top25_novelty": "novelty, top 25%", "unif_vs_inf": "uniform: finite vs infinite $n$"}
COLOR = {"rw_novelty": C_NOV, "rw_residual": C_RES,
         "top25_novelty": C_TOP, "unif_vs_inf": C_UNIF}


def save(fig, name, paper=True, outdir=None):
    dirs = [outdir] if outdir else ([FIGS_PAPER, FIGS_ALL] if paper else [FIGS_ALL])
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        for ext in ("pdf", "png"):
            p = os.path.join(d, f"{name}.{ext}")
            fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
            print(f"  wrote {p}")
    plt.close(fig)


def stats(df, scheme):
    """(n/Ns, mean, 95% CI half-width) over pools, finite n only, in units of UNITS.

    Half-width = t_{0.975, count - 1} * SE (t-based, as in fig4b/c)."""
    d = df[(df.scheme == scheme) & np.isfinite(df.n_over_ns)]
    g = d.groupby("n_over_ns").gap
    k = np.array(sorted(d.n_over_ns.unique()))
    m = g.mean().reindex(k).values / UNITS
    se = (g.std(ddof=1) / np.sqrt(g.count())).reindex(k).values / UNITS
    tcrit = _t.ppf(0.975, np.maximum(g.count().reindex(k).values - 1, 1))
    return k, m, tcrit * se


def asym(df, scheme):
    d = df[(df.scheme == scheme) & ~np.isfinite(df.n_over_ns)]
    return float(d.gap.iloc[0]) / UNITS if len(d) else np.nan


def panel_main(ax, df, annot=True):
    for s in ("rw_novelty", "rw_residual"):
        k, m, e = stats(df, s)
        ax.errorbar(k, m, yerr=e, marker="o", ms=6, capsize=4, lw=1.8,
                    elinewidth=1.5, capthick=1.5,
                    color=COLOR[s], label=LABEL[s], zorder=3)
        a = asym(df, s)
        ax.axhline(a, color=COLOR[s], ls="--", lw=1.0, alpha=0.75, zorder=2)
        if annot:
            ax.annotate(rf"$n\to\infty$: {a:+.2f}", xy=(k[-1], a), xytext=(-4, 5),
                        textcoords="offset points", ha="right", fontsize=7,
                        color=COLOR[s])
    ax.axhline(0.0, color="black", lw=0.8, zorder=1)
    ax.set_xscale("log")
    ax.set_xlabel(r"$n / N_s$   (pool samples per latent dimension)")
    ax.set_ylabel(r"retention gap $G$ at matched $\mathcal{L}_2$   ($\times 10^{-4}$)")
    ax.legend(frameon=False, loc="lower right")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--outdir", default=None, help="override both dirs (testing)")
    ap.add_argument("--annotated", action="store_true",
                    help="also write fig6_finite_n_annotated with the n -> infinity labels")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)

    # the paper panel is the annotation-free one
    for suf, annot in ((("", False),) + ((("_annotated", True),) if a.annotated else ())):
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        panel_main(ax, df, annot=annot)
        if not annot:
            ax.set_title("")
        fig.tight_layout()
        save(fig, f"fig6_finite_n{suf}", paper=True, outdir=a.outdir)


if __name__ == "__main__":
    main()
