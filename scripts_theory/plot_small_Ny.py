#!/usr/bin/env python3
"""
Figures for the small-N_y residual check (scripts_theory/run_small_Ny.py).

  figs_paper/ + figs_all/
    fig7a_residual_gap      mean residual gap G vs N_y / N_s, conflict and
                          agreement pairs, 95% CI (1.96 SEM over draws);
                          dashed = block-mean approximation, Eq. (25)
    fig7b_sign_accuracy     per-draw sign accuracy vs N_y / N_s (N_y = 1 left
                          out: G = 0 identically, sign undefined)
    fig7c_similarity_plane  mean G over the (rho_a, rho_b) plane for
                          N_y in {1, 2, 5, 20, 200}; dashed = rho_b = rho_a / 2

Reads results/small_Ny.json, so styling can be changed without rerunning.
Colours: the two regimes are the residual shade pair of fig3
(agreement #fd8d3c, conflict #7f2704).

Usage:
    python scripts_theory/plot_small_Ny.py [--outdir DIR]
"""

import argparse
import json
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm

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
JSON = os.path.join(_REPO, "results", "small_Ny.json")

COLOR = {"conflict": "#7f2704", "agreement": "#fd8d3c"}   # fig3 residual shades


def save(fig, name, outdir=None):
    dirs = [outdir] if outdir else [FIGS_PAPER, FIGS_ALL]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        for ext in ("pdf", "png"):
            p = os.path.join(d, f"{name}.{ext}")
            fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
            print(f"  wrote {p}")
    plt.close(fig)


def _label(res, n):
    ra, rb = res["pairs"][n]
    return rf"{n} ($\rho_a$={ra}, $\rho_b$={rb})"


def panel_a(res, outdir):
    Ns = res["Ns"]
    Ny = np.array(res["Ny_sweep"])
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for n in res["sweep"]:
        rows = res["sweep"][n]
        m = np.array([r["mean_rw"] for r in rows])
        se = np.array([r["sem_rw"] for r in rows])
        ax.errorbar(Ny / Ns, m * 1e3, 1.96 * se * 1e3, marker="o", ms=4,
                    color=COLOR[n], label=_label(res, n))
        ax.axhline(rows[0]["block"] * 1e3, ls="--", lw=1, color=COLOR[n])
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(1, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"$N_y/N_s$")
    ax.set_ylabel(r"residual retention gap $G\times10^{3}$")
    ax.set_title(r"Mean gap at matched task-2 loss ($p_s=2/3$)")
    save(fig, "fig7a_residual_gap", outdir)


def panel_b(res, outdir):
    Ns = res["Ns"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    for n in res["sweep"]:
        rows = [r for r in res["sweep"][n] if np.isfinite(r["signacc_rw"])]
        ax.plot([r["Ny"] / Ns for r in rows], [r["signacc_rw"] for r in rows],
                marker="o", ms=4, color=COLOR[n], label=_label(res, n))
    ax.axhline(0.5, color="k", lw=0.6, ls="--")
    ax.axvline(1, color="gray", lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_ylim(0.4, 1.03)
    ax.set_xlabel(r"$N_y/N_s$")
    ax.set_ylabel("fraction of draws with predicted sign")
    ax.set_title("Per-draw sign reliability")
    ax.legend(loc="center right", frameon=False, fontsize=9.5)   # the one legend for a and b
    save(fig, "fig7b_sign_accuracy", outdir)


def panel_c(res, outdir):
    Ns = res["Ns"]
    ra, rb = np.array(res["ra_grid"]), np.array(res["rb_grid"])
    dra, drb = ra[1] - ra[0], rb[1] - rb[0]
    keys = [str(k) for k in res["Ny_plane"]]
    vmax = max(np.abs(np.array(res["plane"][k]["G"])).max() for k in keys) * 1e3
    # heatmaps: keep all four spines (full frame) and use smaller tick labels
    with mpl.rc_context({"axes.spines.top": True, "axes.spines.right": True,
                         "xtick.labelsize": 7, "ytick.labelsize": 7}):
        fig, axes = plt.subplots(1, len(keys), figsize=(2.3 * len(keys) + 0.8, 2.9))
        cax = fig.add_axes([0.915, 0.2, 0.012, 0.6])
    for ax, k in zip(axes, keys):
        G = np.array(res["plane"][k]["G"]) * 1e3
        im = ax.imshow(G, origin="lower", cmap="RdBu", norm=TwoSlopeNorm(0, -vmax, vmax),
                       aspect="auto", extent=[ra[0] - dra / 2, ra[-1] + dra / 2,
                                              rb[0] - drb / 2, rb[-1] + drb / 2])
        ax.plot(ra, ra / 2, "k--", lw=1)
        ax.set_box_aspect(1)
        S = np.array(res["plane"][k]["signacc"], dtype=float)
        sa = np.nanmean(S) if np.isfinite(S).any() else np.nan     # Ny = 1: all NaN
        ax.set_title(f"$N_y={k}$  ($N_y/N_s={int(k) / Ns:g}$)\n"
                     + (f"sign acc. {sa:.2f}" if np.isfinite(sa) else r"$G\equiv 0$"))
        ax.set_xlabel(r"$\rho_a$")
        ax.set_xticks([0.1, 0.5, 0.9])
    axes[0].set_ylabel(r"$\rho_b$")
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.subplots_adjust(wspace=0.15, right=0.9)
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"mean $G\times10^{3}$ (uniform $-$ residual $\mathcal{L}_1$)", fontsize=8)
    save(fig, "fig7c_similarity_plane", outdir)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=JSON)
    ap.add_argument("--outdir", default=None, help="override both dirs (testing)")
    a = ap.parse_args()
    with open(a.json) as fh:
        res = json.load(fh)
    panel_a(res, a.outdir)
    panel_b(res, a.outdir)
    panel_c(res, a.outdir)


if __name__ == "__main__":
    main()
