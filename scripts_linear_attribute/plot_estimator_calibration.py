#!/usr/bin/env python3
"""
Estimator calibration figures: true (rho_a, rho_b) -> estimated, on the theory's generative
model. Plotting only; reads the per-run CSV that check_estimator_calibration.py writes.

The noise figure is Fig. 9 and is written to figs_paper/fig9_estimator_calibration.pdf.
The others are diagnostics, named after the input CSV (<stem>_*.pdf in figs_all/).
--figdir sends everything to one directory.

By default only the Fig. 5 ("sweep") estimators are drawn: fixed rank k = 50, rho_b in all
of V1. --estimators sweep fixed overlays the noise-floor-rank / shared-direction variant.

  recovery   rows rho_a / rho_b, one column per estimator pair. x = truth, y = mean
             +/- sd over seeds and the other grid factors; rho_a coloured by latent dim Ns,
             rho_b by the shared fraction alpha.
  rank       fixed-rank rho_a_hat against k / Ns, one panel per true rho_a, one line per Ns.
             Needs the *_k<k> columns (run with --k-sweep or a --preset). The estimator is
             exact only at k = Ns: above it the surplus noise directions pass the 0.3
             threshold and pull rho_a_hat up, below it the shared block is truncated.
  scatter    1 x 2: every run's estimated rho_a and rho_b against the truth, estimator pairs
             overlaid (x jittered so the grid columns do not stack into one line).
  corr       the paper's corrected hat rho_b (sweep estimator / sqrt(--rho-b-alpha)) against
             the truth, one panel per shared fraction alpha, Pearson r per latent dim Ns.
  noise      2 x 2, alpha = --rho-b-alpha only: Pearson r of hat rho_a and corrected hat rho_b
             against the truth across every sigma_x in the CSV (top), and every run's estimate
             against the truth at --scatter-sigma-x with the diagonal (bottom); named
             fig9_estimator_calibration.pdf.
  margin     the boundary margin rho_b - rho_a/2: estimated vs true (left), and the error
             distribution with the sd (1 sigma) and 95th-pct |error| bands (right).

Usage:
    python scripts_linear_attribute/plot_estimator_calibration.py --input results/estimator_calibration_cub.csv
    python scripts_linear_attribute/plot_estimator_calibration.py --input results/estimator_calibration.csv --sigma-x 0.0
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.plot_utils import setup_rcparams, savefig_pdf

# Okabe-Ito pair, CVD-safe: the Fig. 5 estimators vs the recalibrated ones
EST = {"sweep": dict(ra="rho_a_hat", rb="rho_b_hat", color="#D55E00",
                     label="Fig. 5 estimators (k = 50, $\\rho_b$ in $V_1$)"),
       "fixed": dict(ra="rho_a_hat_korac", rb="rho_b_hat_shared", color="#0072B2",
                     label="recalibrated (noise-floor k, $\\rho_b$ in shared dirs)")}
ALPHA_COLOR = {0.5: "#009E73", 1.0: "#CC79A7"}


def seq_colors(n):
    """One-hue sequential ramp (light -> dark), so Ns reads as a magnitude."""
    return [plt.cm.Blues(x) for x in np.linspace(0.4, 0.95, n)]


def identity(ax, lo, hi):
    ax.plot([lo, hi], [lo, hi], color="0.35", ls="--", lw=1, zorder=1)
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")


def errorbar_series(ax, g, xcol, ycol, color, label, dx):
    s = g.dropna(subset=[ycol]).groupby(xcol)[ycol].agg(["mean", "std"])
    ax.errorbar(s.index + dx, s["mean"], yerr=s["std"], color=color, marker="o", ms=5, lw=1.4,
                capsize=2.5, label=label, zorder=3)


def fig_recovery(d, out, title):
    fig, axes = plt.subplots(len(EST), 2, figsize=(8.4, 4.4 * len(EST)), squeeze=False)
    ns_vals = sorted(d.Ns.unique()); ns_col = dict(zip(ns_vals, seq_colors(len(ns_vals))))
    for j, (est, cfg) in enumerate(EST.items()):
        ax = axes[j, 0]
        for i, ns in enumerate(ns_vals):
            dx = (i - (len(ns_vals) - 1) / 2) * 0.008
            errorbar_series(ax, d[d.Ns == ns], "rho_a", cfg["ra"], ns_col[ns], f"$N_s$ = {ns}", dx)
        identity(ax, 0.3, 1.0)
        ax.set_xlabel(r"true $\rho_a$"); ax.set_ylabel(r"estimated $\hat\rho_a$")
        if len(EST) > 1:
            ax.set_title(cfg["label"], fontsize=9.5)
        ax.legend(loc="upper left", fontsize=8)
        ax = axes[j, 1]
        for i, al in enumerate(sorted(d.alpha.unique())):
            errorbar_series(ax, d[d.alpha == al], "rho_b", cfg["rb"], ALPHA_COLOR.get(al, "0.3"),
                            f"$\\alpha$ = {al:g}", (i - 0.5) * 0.012)
        identity(ax, -0.1, 0.9)
        ax.set_xlabel(r"true $\rho_b$"); ax.set_ylabel(r"estimated $\hat\rho_b$")
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(title if len(EST) > 1 else f"{title}\n{EST[next(iter(EST))]['label']}", fontsize=11)
    fig.tight_layout()
    savefig_pdf(fig, out)


def fig_rank(d, out, title):
    ks = sorted(int(m.group(1)) for c in d.columns if (m := re.fullmatch(r"rho_a_hat_k(\d+)", c)))
    if not ks:
        print("  no rho_a_hat_k<k> columns (run the check with --k-sweep); skipping the rank figure")
        return
    ras = sorted(d.rho_a.unique()); ns_vals = sorted(d.Ns.unique())
    ns_col = dict(zip(ns_vals, seq_colors(len(ns_vals))))
    fig, axes = plt.subplots(1, len(ras), figsize=(3.3 * len(ras), 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, ra in zip(axes, ras):
        g = d[d.rho_a == ra]
        for ns in ns_vals:
            gg = g[g.Ns == ns]
            m = np.array([gg[f"rho_a_hat_k{k}"].mean() for k in ks])
            s = np.array([gg[f"rho_a_hat_k{k}"].std() for k in ks])
            x = np.array(ks) / ns
            ax.plot(x, m, color=ns_col[ns], marker="o", ms=4, label=f"$N_s$ = {ns}", zorder=3)
            ax.fill_between(x, m - s, m + s, color=ns_col[ns], alpha=0.2, lw=0, zorder=2)
            if "fixed" not in EST:
                continue
            kf = gg.k_fixed.mean()          # where the noise-floor rule lands
            ax.plot(kf / ns, gg.rho_a_hat_korac.mean(), marker="*", ms=11, color=ns_col[ns],
                    mec="black", mew=0.6, ls="none", zorder=4)
        ax.axhline(ra, color="0.35", ls="--", lw=1, zorder=1)
        ax.axvline(1, color="0.6", ls=":", lw=1, zorder=1)
        ax.set_xscale("log")
        ticks = [t for t in (0.2, 0.25, 0.5, 1, 2, 4, 8) if min(ks) / max(ns_vals) <= t <= max(ks) / min(ns_vals)]
        ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
        ax.set_xlabel(r"PCA rank / latent dim  $k / N_s$")
        ax.set_title(f"true $\\rho_a$ = {ra:g}")
    axes[0].set_ylabel(r"$\hat\rho_a$ at fixed rank $k$")
    axes[0].set_ylim(0, 1)
    h, l = axes[-1].get_legend_handles_labels()
    if "fixed" in EST:
        h.append(plt.Line2D([], [], marker="*", ms=11, color="0.6", mec="black", mew=0.6, ls="none"))
        l.append("noise-floor rank")
    axes[0].legend(h, l, loc="lower right", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    savefig_pdf(fig, out)


def fig_scatter(d, out, title, seed=0):
    rng = np.random.RandomState(seed)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.6))
    for ax, (truth, key, lo, hi, sym) in zip(axes, (("rho_a", "ra", 0.0, 1.0, "a"),
                                                    ("rho_b", "rb", -0.15, 0.95, "b"))):
        step = np.diff(np.sort(d[truth].unique())).min()
        for k, (est, cfg) in enumerate(EST.items()):
            y = d[cfg[key]]; ok = y.notna()
            x = d[truth][ok] + (k - (len(EST) - 1) / 2) * 0.3 * step + rng.uniform(-0.1, 0.1, ok.sum()) * step
            ax.scatter(x, y[ok], s=10, alpha=0.4, color=cfg["color"], lw=0, label=cfg["label"], zorder=2 + k)
        identity(ax, lo, hi)
        ax.set_xlabel(f"true $\\rho_{sym}$"); ax.set_ylabel(f"estimated $\\hat\\rho_{sym}$")
        ax.legend(loc="upper left", fontsize=7.5, markerscale=2)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    savefig_pdf(fig, out)


def fig_margin(d, out, title):
    true_m = d.rho_b - d.rho_a / 2
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    lo, hi = -0.55, 0.65
    ax0.axhspan(0, hi, xmin=0, xmax=(0 - lo) / (hi - lo), color="0.85", lw=0, zorder=0)
    ax0.axhspan(lo, 0, xmin=(0 - lo) / (hi - lo), xmax=1, color="0.85", lw=0, zorder=0)
    bins = np.linspace(-0.75, 0.25, 51)
    for k, (est, cfg) in enumerate(EST.items()):
        em = d[cfg["rb"]] - d[cfg["ra"]] / 2
        ok = em.notna()
        ax0.scatter(true_m[ok], em[ok], s=9, alpha=0.35, color=cfg["color"], lw=0, label=cfg["label"],
                    zorder=2 + k)
        err = (em - true_m)[ok]
        sd, q95, bias = err.std(), err.abs().quantile(0.95), err.mean()
        acc = ((em[ok] >= 0) == (true_m[ok] >= 0)).mean()
        ax1.hist(err, bins=bins, color=cfg["color"], alpha=0.55, label=(
            f"{'Fig. 5' if est == 'sweep' else 'recalibrated'}: bias {bias:+.2f}, sd {sd:.2f}, "
            f"95% |err| {q95:.2f}, regime sign {100 * acc:.0f}% right"))
        ax1.axvline(bias, color=cfg["color"], lw=1.4)
    identity(ax0, lo, hi)
    ax0.axhline(0, color="0.5", lw=0.8); ax0.axvline(0, color="0.5", lw=0.8)
    ax0.set_xlabel(r"true margin  $\rho_b - \rho_a/2$")
    ax0.set_ylabel(r"estimated margin  $\hat\rho_b - \hat\rho_a/2$")
    ax0.set_title("grey = regime misclassified", fontsize=9.5)
    ax0.legend(loc="upper left", fontsize=7.5, markerscale=2)
    if "fixed" in EST:     # the +/-0.06 / +/-0.18 bands were derived from the 'fixed' estimators
        for hw, a in ((0.18, 0.10), (0.06, 0.18)):
            ax1.axvspan(-hw, hw, color="black", alpha=a, lw=0, zorder=0)
        band_title = r"shaded: the $\pm$0.06 / $\pm$0.18 bands"
    else:                  # this estimator's own central 95% / 68% of the error
        for (ql, qh), a in (((0.025, 0.975), 0.10), ((0.16, 0.84), 0.18)):
            ax1.axvspan(err.quantile(ql), err.quantile(qh), color="black", alpha=a, lw=0, zorder=0)
        band_title = "shaded: central 68% / 95% of the error"
    ax1.axvline(0, color="0.35", ls="--", lw=1)
    ax1.set_xlabel("margin error  (estimated - true)")
    ax1.set_ylabel("runs")
    ax1.set_title(band_title, fontsize=9.5)
    ax1.set_ylim(0, ax1.get_ylim()[1] * 1.3)
    ax1.legend(loc="upper left", fontsize=7.5)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    savefig_pdf(fig, out)


def fig_corr(d, out, title):
    """Corrected hat rho_b (sweep estimator / sqrt(RHO_B_ALPHA)) vs true rho_b, one panel per
    shared fraction alpha, one series per Ns; Pearson r per series in the legend."""
    rb = d.rho_b_hat / np.sqrt(RHO_B_ALPHA)
    als = sorted(d.alpha.unique()); ns_vals = sorted(d.Ns.unique())
    ns_col = dict(zip(ns_vals, seq_colors(len(ns_vals))))
    rng = np.random.RandomState(0)
    fig, axes = plt.subplots(1, len(als), figsize=(4.4 * len(als), 4.4), squeeze=False)
    for ax, al in zip(axes[0], als):
        g = d[d.alpha == al]
        for i, ns in enumerate(ns_vals):
            gg = g[g.Ns == ns]; y = rb[gg.index]
            dx = (i - (len(ns_vals) - 1) / 2) * 0.02
            ax.scatter(gg.rho_b + dx + rng.uniform(-0.006, 0.006, len(gg)), y, s=10, alpha=0.35,
                       color=ns_col[ns], lw=0, zorder=2)
            s = y.groupby(gg.rho_b).agg(["mean", "std"])
            r = np.corrcoef(gg.rho_b, y)[0, 1]
            ax.errorbar(s.index + dx, s["mean"], yerr=s["std"], color=ns_col[ns], marker="o", ms=5,
                        lw=1.4, capsize=2.5, label=f"$N_s$ = {ns}  (r = {r:.2f})", zorder=3)
        r_all = np.corrcoef(g.rho_b, rb[g.index])[0, 1]
        mae = (rb[g.index] - g.rho_b).abs().mean()
        identity(ax, -0.1, 1.2)
        ax.set_xlabel(r"true $\rho_b$"); ax.set_ylabel(r"estimated $\hat\rho_b$")
        ax.set_title(f"$\\alpha$ = {al:g}{'  (assumed)' if np.isclose(al, RHO_B_ALPHA) else ''}:  "
                     f"pooled r = {r_all:.2f}, MAE = {mae:.2f}", fontsize=9.5)
        ax.legend(loc="upper left", fontsize=8)
    fig.suptitle(f"{title}, k = {d.k.iloc[0]}\n"
                 f"$\\hat\\rho_b$ = cos($W_1 V_1$, $W_2 V_1$) / $\\sqrt{{{RHO_B_ALPHA:g}}}$", fontsize=11)
    fig.tight_layout()
    savefig_pdf(fig, out)


def fig_noise(d, out, title):
    """Estimator quality at the assumed shared fraction alpha = RHO_B_ALPHA only, hat rho_a (left
    column) and corrected hat rho_b = sweep estimator / sqrt(RHO_B_ALPHA) (right column), one colour
    per latent dim Ns. Top row: Pearson r against the truth across every sigma_x in the CSV.
    Bottom row: every run's estimate against the truth at sigma_x = SCATTER_SX, with the diagonal."""
    d = d[np.isclose(d.alpha, RHO_B_ALPHA)].assign(rbc=d.rho_b_hat / np.sqrt(RHO_B_ALPHA))
    ns_vals = sorted(d.Ns.unique()); ns_col = dict(zip(ns_vals, seq_colors(len(ns_vals))))
    sxs = sorted(d.sigma_x.unique())
    sx_sc = sxs[int(np.argmin(np.abs(np.array(sxs) - SCATTER_SX)))]
    rng = np.random.RandomState(0)
    fs = 16
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 10.6))
    cols = (("rho_a", "rho_a_hat", "a", (0.3, 1.0)), ("rho_b", "rbc", "b", (-0.15, 0.95)))
    for j, (truth, est, sym, (lo, hi)) in enumerate(cols):
        ax = axes[0, j]
        for ns in ns_vals:
            r = d[d.Ns == ns].groupby("sigma_x").apply(lambda g: np.corrcoef(g[truth], g[est])[0, 1])
            ax.plot(r.index, r.values, color=ns_col[ns], marker="o", ms=7, lw=2, label=f"$N_s$ = {ns}",
                    clip_on=False, zorder=3)
        ax.set_ylim(0.5, 1.05); ax.set_box_aspect(1)
        ax.axhline(1, color="0.35", ls="--", lw=1.2, zorder=1)
        ax.set_title(f"$\\hat\\rho_{sym}$ estimation vs true $\\rho_{sym}$", fontsize=fs + 1, pad=14)
        ax.set_xlabel("feature noise size", fontsize=fs)
        ax.set_xticks(sxs); ax.set_xticklabels([f"{s:g}" for s in sxs])
        ax.set_ylabel("Pearson r", fontsize=fs)
        ax.tick_params(labelsize=fs - 2)

        ax = axes[1, j]
        g = d[d.sigma_x == sx_sc]
        step = np.diff(sorted(g[truth].unique())).min()
        for i, ns in enumerate(ns_vals):
            gg = g[g.Ns == ns]
            dx = (i - (len(ns_vals) - 1) / 2) * 0.06 * step + rng.uniform(-0.02, 0.02, len(gg)) * step
            ax.scatter(gg[truth] + dx, gg[est], s=26, alpha=0.6, color=ns_col[ns], lw=0,
                       label=f"$N_s$ = {ns}", zorder=3)
        ax.plot([lo, hi], [lo, hi], color="0.35", ls="--", lw=1.2, zorder=1)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
        ax.set_title(f"feature noise size {sx_sc:g}", fontsize=fs + 1, pad=14)
        ax.set_xlabel(f"true $\\rho_{sym}$", fontsize=fs)
        ax.set_ylabel(f"estimated $\\hat\\rho_{sym}$", fontsize=fs)
        ax.tick_params(labelsize=fs - 2)
    axes[0, 1].legend(loc="lower left", fontsize=fs - 2)
    fig.tight_layout(w_pad=4, h_pad=3)
    savefig_pdf(fig, out)


SCATTER_SX = 0.3

RHO_B_ALPHA = 0.5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/attribute/estimator_calibration.csv")
    p.add_argument("--sigma-x", type=float, default=0.3,
                   help="feature-noise level to plot (the CSV holds several)")
    p.add_argument("--figdir", default=None,
                   help="default: figs_paper for the noise figure (Fig. 9), figs_all for the rest")
    p.add_argument("--figs", nargs="+", choices=["recovery", "rank", "scatter", "margin", "corr", "noise"],
                   default=["recovery", "rank", "margin"])
    p.add_argument("--estimators", nargs="+", choices=["sweep", "fixed"], default=["sweep"],
                   help="sweep = the Fig. 5 estimators (default, alone); add 'fixed' to overlay the "
                        "noise-floor-rank / shared-direction variant")
    p.add_argument("--scatter-sigma-x", type=float, default=0.3,
                   help="noise figure: the sigma_x whose runs fill the estimated-vs-true scatter row")
    p.add_argument("--rho-b-alpha", type=float, default=0.5,
                   help="corr figure: hat rho_b = sweep estimator / sqrt(alpha), the paper's correction")
    a = p.parse_args()
    setup_rcparams()
    global EST, RHO_B_ALPHA, SCATTER_SX
    RHO_B_ALPHA, SCATTER_SX = a.rho_b_alpha, a.scatter_sigma_x
    EST = {k: v for k, v in EST.items() if k in a.estimators}
    d = pd.read_csv(a.input)
    setting = d.setting.iloc[0] if "setting" in d.columns else "default"
    if "noise" in a.figs:
        fig_noise(d, os.path.join(a.figdir or "figs_paper", "fig9_estimator_calibration.pdf"), f"{setting}: D = {d.D.iloc[0]}, N = {d.N.iloc[0]} per task, "
                  f"{d.seed.nunique()} seeds")
        a.figs = [f for f in a.figs if f != "noise"]
    sx = d.sigma_x.unique()[np.argmin(np.abs(d.sigma_x.unique() - a.sigma_x))]
    d = d[d.sigma_x == sx]
    setting = d.setting.iloc[0] if "setting" in d.columns else "default"
    title = (f"{setting}: D = {d.D.iloc[0] if 'D' in d.columns else 100}, "
             f"N = {d.N.iloc[0] if 'N' in d.columns else 300} per task, $\\sigma_x$ = {sx:g}, "
             f"{d.seed.nunique()} seeds")
    stem = os.path.join(a.figdir or "figs_all", os.path.splitext(os.path.basename(a.input))[0] + f"_sx{sx:g}")
    print(f"{a.input}: {len(d)} runs at sigma_x = {sx:g}")
    for f in a.figs:
        globals()[f"fig_{f}"](d, f"{stem}_{f}.pdf", title)


if __name__ == "__main__":
    main()
