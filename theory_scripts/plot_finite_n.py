#!/usr/bin/env python3
"""
Figures for the finite-sample validation (theory_scripts/run_finite_n.py).

  figs_paper/ + figs_all/  fig_supp_finite_n  one panel: the two reweighting
                           schemes on a linear axis, where the novelty sign
                           flip is legible. Also written as fig_supp_finite_n_clean
                           with the n -> infinity labels removed. Top-25%
                           selection is ~400x larger and lives in the full
                           figure instead.
  figs_all/                fig_supp_finite_n_full  that panel plus the diagnostic:
                           the finite-pool common-mode cost against a 1/n
                           guide, and the top-25% curve, both on symlog.

Reads results/finite_n_gap.csv, so styling can be changed without rerunning.
Error bars are the t-based 95% CI of the mean over pools
(mean +/- t_{0.975, n_pools - 1} SE), matching fig4b/c. Dashed horizontals are the
infinite-sample asymptotes (C = I + 2M/tr(M), Lemma 1).

Usage:
    python theory_scripts/plot_finite_n.py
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


def panel_diag(ax, df):
    k, m, e = stats(df, "unif_vs_inf")
    ax.errorbar(k, m, yerr=e, marker="s", ms=6, capsize=4, lw=1.8,
                elinewidth=1.5, capthick=1.5,
                color=C_UNIF, label=LABEL["unif_vs_inf"], zorder=3)
    guide = m[0] * (k[0] / k)                      # 1/n through the first point
    ax.plot(k, guide, ls=":", lw=1.2, color="black", alpha=0.7,
            label=r"$\propto 1/n$ guide", zorder=2)
    k2, m2, e2 = stats(df, "top25_novelty")
    ax.errorbar(k2, m2, yerr=e2, marker="o", ms=6, capsize=4, lw=1.8,
                elinewidth=1.5, capthick=1.5,
                color=C_TOP, label=LABEL["top25_novelty"], zorder=3)
    ax.axhline(0.0, color="black", lw=0.8, zorder=1)
    ax.set_xscale("log"); ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel(r"$n / N_s$")
    ax.set_ylabel(r"$G$ at matched $\mathcal{L}_2$   ($\times 10^{-4}$, symlog)")
    ax.legend(frameon=False, loc="lower right")


def write_caption(name, df, dirs):
    n_pools = int(df[np.isfinite(df.n_over_ns)].groupby(["n_over_ns", "scheme"]).size().max())
    lines = [
        f"{name}.{{pdf,png}} -- finite-sample validation of the matched-loss retention gap. "
        f"x is n/N_s, the pool size in samples per latent dimension; that is the scale on which "
        f"empirical-covariance noise is dimensionless, since it scales as sqrt(N_s/n). "
        f"y is G at the matched task-2 loss L2* = {df.L2_star.iloc[0]:.6f} (the p_s = 2/3 point), "
        f"in units of 1e-4. Positive G means the scheme forgets less than uniform at the same "
        f"task-2 loss.",
        f"Model: Ns = 200, gamma = 0.05 (Nx = 4000), Ny = 1600, alpha = 0.5, rho_a = 0.8, "
        f"rho_b = 0.2, so eta_s = {df.eta_s.iloc[0]:.2f}, the residual-harmful regime. One map "
        f"draw (seed 0); {n_pools} independent latent pools per n (seeds 1000+). Points are the "
        f"mean over pools, bars are the t-based 95% CI of the mean (resampling unit = pool).",
        "Each reweighting scheme is compared against uniform ON THE SAME POOL, so the common-mode "
        "cost of a finite pool cancels. That cost is shown separately as 'uniform: finite vs "
        "infinite n', which decays as 1/n.",
        "Losses are exact population quantities given the training covariance: only the pool is "
        "random, and there is no test-set sampling. Dashed horizontals are the infinite-sample "
        "asymptotes from the exact reweighted covariance C = I + 2M/tr(M).",
        "Reading: the reweighting gaps converge to their asymptotes from below and the novelty "
        "gap CHANGES SIGN below roughly n/Ns = 5, so at small pools score-proportional "
        "reweighting hurts retention rather than helping. Top-25% hard selection is far more "
        "fragile still, at about -1.4e-1 at n/Ns = 2.",
    ]
    for d in dirs:
        p = os.path.join(d, f"{name}_caption.txt")
        with open(p, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"  wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--outdir", default=None, help="override both dirs (testing)")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)

    # annotated (default) and annotation-free, as fig2_model does with _clean
    for suf, annot in (("", True), ("_clean", False)):
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        panel_main(ax, df, annot=annot)
        if not annot:
            ax.set_title("")
        fig.tight_layout()
        save(fig, f"fig_supp_finite_n{suf}", paper=True, outdir=a.outdir)
    write_caption("fig_supp_finite_n", df, [a.outdir] if a.outdir else [FIGS_PAPER, FIGS_ALL])

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    panel_main(axes[0], df)
    panel_diag(axes[1], df)
    axes[0].set_title("(a) reweighting", fontsize=10)
    axes[1].set_title("(b) finite-pool cost and hard selection", fontsize=10)
    fig.tight_layout()
    save(fig, "fig_supp_finite_n_full", paper=False, outdir=a.outdir)


if __name__ == "__main__":
    main()
