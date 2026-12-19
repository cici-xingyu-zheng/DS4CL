#!/usr/bin/env python3
"""
Figures for the small-N_y residual check (scripts_theory/run_small_Ny.py).

  figs_paper/ + figs_all/
    fig_supp_small_Ny_a   mean residual gap G vs N_y / N_s, conflict and
                          agreement pairs, 95% CI (1.96 SEM over draws);
                          dashed = block-mean approximation, Eq. (25)
    fig_supp_small_Ny_b   per-draw sign accuracy vs N_y / N_s (N_y = 1 left
                          out: G = 0 identically, sign undefined)
    fig_supp_small_Ny_c   mean G over the (rho_a, rho_b) plane for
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
STEM = "fig_supp_small_Ny"


def save(fig, name, outdir=None):
    dirs = [outdir] if outdir else [FIGS_PAPER, FIGS_ALL]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        for ext in ("pdf", "png"):
            p = os.path.join(d, f"{name}.{ext}")
            fig.savefig(p, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
            print(f"  wrote {p}")
    plt.close(fig)


def write_caption(name, lines, outdir=None):
    for d in ([outdir] if outdir else [FIGS_PAPER, FIGS_ALL]):
        p = os.path.join(d, f"{name}_caption.txt")
        with open(p, "w") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"  wrote {p}")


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
    save(fig, f"{STEM}_a", outdir)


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
    save(fig, f"{STEM}_b", outdir)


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
    save(fig, f"{STEM}_c", outdir)


def captions(res, outdir):
    Ns, alpha = res["Ns"], res["alpha"]
    sw = res["sweep"]
    model = (f"Model: leading-order latent-space computation (feature Gram A^T A ~ gamma^-1 I, "
             f"Eqs. 12-13), Ns = {Ns}, alpha = {alpha}. The realized rank-Ny residual score "
             f"matrix R = E^T E is kept (NOT its block mean, App. A.4) and enters through the "
             f"exact Lemma-1 covariance C = I + 2R/tr(R) in the exact reweighted solution "
             f"(Eq. 21). Uniform is C = I. G = L1_unif - L1_residual at matched task-2 loss, "
             f"uniform read at shared gain p_s = 2/3. One generator, seed 0 "
             f"(scripts_theory/run_small_Ny.py -> results/small_Ny.json).")
    def g3(v):                                  # Ny = 1 is 0 up to round-off
        return "0" if abs(v) < 1e-12 else f"{1e3 * v:+.2f}"
    tab = "; ".join(
        f"Ny = {r['Ny']}: conflict {g3(r['mean_rw'])}, agreement {g3(a['mean_rw'])}"
        for r, a in zip(sw["conflict"], sw["agreement"]))
    c_big, a_big = sw["conflict"][-1], sw["agreement"][-1]
    write_caption(f"{STEM}_a", [
        f"{STEM}_a.{{pdf,png}} -- mean residual retention gap G (x 1e3) against Ny/Ns for a "
        f"conflict pair (rho_a, rho_b) = {tuple(res['pairs']['conflict'])} and an agreement pair "
        f"{tuple(res['pairs']['agreement'])}, {res['n_draw_sweep']} readout draws per point; "
        f"bars are 95% CI (1.96 SEM over draws). Dashed horizontals: block theory, Eq. (25), "
        f"i.e. R replaced by its block mean. Dotted vertical: Ny = Ns. Legend in _b (same "
        f"colours).",
        model,
        f"Means (x 1e3): {tab}. Block theory: conflict {1e3 * sw['conflict'][0]['block']:+.2f}, "
        f"agreement {1e3 * sw['agreement'][0]['block']:+.2f}.",
        "Reading: G = 0 identically at Ny = 1 (R is rank one and reweighting only rescales the "
        "single update direction); for every Ny >= 2 the mean gap at these two pairs has the "
        "predicted sign. For Ny >~ Ns both curves approach a plateau with the block-theory sign "
        f"but smaller in magnitude (at Ny = {c_big['Ny']}, the largest in the sweep: conflict "
        f"{1e3 * c_big['mean_rw']:+.2f} vs block {1e3 * c_big['block']:+.2f}, agreement "
        f"{1e3 * a_big['mean_rw']:+.2f} vs block {1e3 * a_big['block']:+.2f}), so Eq. (25) is the "
        "block-mean approximation, not the exact large-Ny limit. Under conflict the gap "
        "overshoots that plateau around Ny ~ 5; under agreement it rises monotonically.",
    ], outdir)
    acc = "; ".join(
        f"Ny = {r['Ny']}: {r['signacc_rw']:.2f} / {a['signacc_rw']:.2f}"
        for r, a in zip(sw["conflict"], sw["agreement"]) if np.isfinite(r["signacc_rw"]))
    write_caption(f"{STEM}_b", [
        f"{STEM}_b.{{pdf,png}} -- fraction of individual readout draws whose G has the sign "
        f"predicted by sign(rho_b - rho_a/2), same draws as {STEM}_a. Ny = 1 is omitted "
        f"(G = 0 identically, sign undefined). Dashed: chance (0.5).",
        model,
        f"Sign accuracy, conflict / agreement: {acc}.",
        "Reading: small Ny costs per-pair reliability, not the expected sign; reliability "
        "reaches ~1 once Ny >~ Ns, and is lower under agreement, where the leading-order gap is "
        "smaller. This is why the empirical sections average over many task pairs.",
    ], outdir)
    ra_g, rb_g = np.array(res["ra_grid"]), np.array(res["rb_grid"])
    pred = np.sign(rb_g[None, :] - ra_g[:, None] / 2)

    def n_agree(k):
        G = np.array(res["plane"][k]["G"], dtype=float)
        if G.shape != pred.shape:
            G = G.T
        m = pred != 0
        return f"{int(np.sum(m & (np.sign(G) == pred)))}/{int(m.sum())}"
    agree = "; ".join(f"Ny = {k}: {n_agree(k)}" for k in map(str, res["Ny_plane"][1:]))
    planes = "; ".join(
        f"Ny = {k}: {np.nanmean(np.array(res['plane'][k]['signacc'], dtype=float)):.2f}"
        for k in map(str, res["Ny_plane"][1:]))
    write_caption(f"{STEM}_c", [
        f"{STEM}_c.{{pdf,png}} -- mean residual gap G = L1_unif - L1_residual (x 1e3; "
        f"positive = residual forgets less) over a {len(res['ra_grid'])} x "
        f"{len(res['rb_grid'])} grid of (rho_a, rho_b) in [0.1, 0.9] x [0, 1], "
        f"{res['n_draw_plane']} draws per cell, for Ny in "
        f"{res['Ny_plane']}. Dashed: the predicted boundary rho_b = rho_a/2. Shared diverging "
        f"colour scale (RdBu, centred at 0). Panel titles give the per-draw sign accuracy "
        f"averaged over off-boundary cells.",
        model,
        f"Mean sign accuracy over the plane: {planes}.",
        f"Off-boundary cells whose mean G has the sign of rho_b - rho_a/2: {agree}.",
        "Reading: the mean gap is never positive below the boundary (conflict side), at any Ny. "
        "Above it the predicted sign holds only once Ny is large: every disagreement is an "
        "agreement-side cell with G < 0, i.e. at small Ny the zero crossing of the mean gap sits "
        "above rho_b = rho_a/2 and moves down onto it as Ny grows (Ny = 1: G = 0 identically).",
    ], outdir)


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
    captions(res, a.outdir)


if __name__ == "__main__":
    main()
