"""
Figure 1 (reweighting): what reweighting and hard selection do to the latent
population.

Outputs:
  fig1b_1d -> figs_paper/ (final panel) and figs_all/
  fig1b_2d -> figs_all/ ONLY; it is an alternative candidate that the paper
              does not use, so it must not land in figs_paper/.

  fig1b_2d : 2D latent (shared, specific), analytic densities.
             uniform | score-proportional reweighting | hard top-k cutoff,
             with 1-sigma covariance ellipses and per-axis variances.
  fig1b_1d : 1D latent, score sigma(s) = s^2.
             top: hard cutoff (keep top 20%); bottom: score-proportional
             reweighting q(s) = s^2 phi(s); variance inflation annotated.

The two are alternative candidates for the same panel (Figure 1B), not two
panels of one figure.

NOTE ON THE SECTION SPLIT: this figure carries NO Monte-Carlo simulation.
Both panels are exact analytic densities evaluated on a grid, so section 1 is
named COMPUTATION rather than SIMULATION; it holds the quadrature that used to
be interleaved with the plotting calls.

Layout of this file:
    1. COMPUTATION    densities, thresholds, variances. No plotting.
    2. FIGURES        plotting only; consumes the dicts from section 1.
    3. MAIN

Run from the repo root:
    python theory_scripts/fig1_reweighting.py            # -> figs_paper/ + figs_all/
    python theory_scripts/fig1_reweighting.py <outdir>   # override both (testing)
"""

import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

mpl.rcParams.update({
    "font.size": 10, "axes.labelsize": 11, "axes.titlesize": 11,
    "legend.fontsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "axes.linewidth": 0.8, "lines.linewidth": 1.3,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})
# fig1b_1d roles. Both are Okabe-Ito, so the pair stays colourblind-safe.
C_HARD = "#0072B2"                     # hard cutoff: blue
C_REW = "#009E73"                      # reweighting: bluish green
CMAP = "Blues"                         # fig1b_2d densities

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS_PAPER = os.path.join(_REPO, "figs_paper")   # final paper panels
FIGS_ALL = os.path.join(_REPO, "figs_all")       # working copies


# =====================================================================
# 1. COMPUTATION -- analytic densities on a grid. No plotting.
# =====================================================================

def compute_2d(ms=0.2, mp=1.0, keep=0.10):
    """2D latent (shared s_s, specific s_p) under score sigma = ms s_s^2 + mp s_p^2.

    Returns the three densities (uniform / reweighted / hard cutoff), each
    normalised on the grid, with their per-axis variances.
    """
    L, n = 4.0, 601
    x = np.linspace(-L, L, n)
    X, Y = np.meshgrid(x, x)                      # X = shared, Y = specific
    dA = (x[1] - x[0]) ** 2
    phi = np.exp(-(X ** 2 + Y ** 2) / 2) / (2 * np.pi)
    score = ms * X ** 2 + mp * Y ** 2

    dens_u = phi
    dens_r = score * phi
    dens_r = dens_r / (dens_r.sum() * dA)

    # hard cutoff: threshold so that a fraction `keep` of mass is retained
    s_flat = score.ravel(); w_flat = (phi * dA).ravel()
    order = np.argsort(s_flat)
    cmass = np.cumsum(w_flat[order])
    tau = s_flat[order][np.searchsorted(cmass, 1 - keep)]
    mask = score > tau
    dens_h = phi * mask
    dens_h = dens_h / (dens_h.sum() * dA)

    def variances(d):
        vx = (d * X ** 2).sum() * dA
        vy = (d * Y ** 2).sum() * dA
        return vx, vy

    panels = [
        ("Uniform", dens_u, variances(dens_u)),
        ("Reweighting:  sample $\\propto \\sigma$", dens_r, variances(dens_r)),
        (f"Hard cutoff:  top {int(keep*100)}%", dens_h, variances(dens_h)),
    ]
    return dict(X=X, Y=Y, L=L, panels=panels, vmax=dens_u.max(),
                ms=ms, mp=mp, keep=keep, tau=tau)


def compute_1d(keep=0.20):
    """1D latent under sigma(s) = s^2: hard cutoff vs score-proportional reweighting.

    Returns the uniform density phi, the reweighted density q, the cutoff tau,
    and the second moment <s^2> under each scheme (var_soft = 3 analytically).
    """
    x = np.linspace(-4, 4, 1201)
    dx = x[1] - x[0]
    phi = np.exp(-x ** 2 / 2) / np.sqrt(2 * np.pi)
    q = x ** 2 * phi                       # normalizer <s^2> = 1, already normalized
    # hard cutoff: keep top `keep` by score s^2  <=>  |s| > tau
    from math import erf

    def tail(t):                            # P(|s|>t)
        return 1 - erf(t / np.sqrt(2))
    lo, hi = 0.0, 4.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if tail(mid) > keep:
            lo = mid
        else:
            hi = mid
    tau = 0.5 * (lo + hi)
    kept = phi * (np.abs(x) > tau)
    kept_n = kept / (kept.sum() * dx)
    var_hard = (kept_n * x ** 2).sum() * dx
    var_soft = (q * x ** 2).sum() * dx      # = 3 analytically
    return dict(x=x, phi=phi, q=q, tau=tau, var_hard=var_hard,
                var_soft=var_soft, keep=keep)


# =====================================================================
# 2. FIGURES -- plotting only.
# =====================================================================

def save(fig, name, outdir=None, paper=True):
    """Write <name>.{png,pdf} to figs_paper/ (final) and figs_all/ (working copy),
    the repo convention. `outdir` overrides both, for testing.

    paper=False sends the figure to figs_all/ ONLY. Used for fig1b_2d, which is
    not a panel of the paper: figs_paper/ must stay exactly the panels that are,
    or a rerun would silently put it back.

    dpi comes from rcParams savefig.dpi (300) as it always has."""
    dirs = [outdir] if outdir else ([FIGS_PAPER, FIGS_ALL] if paper else [FIGS_ALL])
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        for ext in ("png", "pdf"):
            path = os.path.join(d, f"{name}.{ext}")
            fig.savefig(path, bbox_inches="tight")
            print(f"  wrote {path}")
    plt.close(fig)


def plot_2d(data):
    """Three-panel density comparison; consumes compute_2d()."""
    X, Y, L = data["X"], data["Y"], data["L"]
    ms, mp, vmax = data["ms"], data["mp"], data["vmax"]

    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.95),
                             gridspec_kw=dict(wspace=0.18, left=0.07,
                                              right=0.99, top=0.86, bottom=0.22))
    for k, (ax, (ttl, d, (vx, vy))) in enumerate(zip(axes, data["panels"])):
        ax.pcolormesh(X, Y, d, cmap=CMAP, vmin=0, vmax=vmax * 0.9,
                      shading="auto", rasterized=True)
        # unit circle = uniform 1-sigma reference
        th = np.linspace(0, 2 * np.pi, 200)
        ax.plot(np.cos(th), np.sin(th), "--", color="0.45", lw=1.0)
        # 1-sigma ellipse of this density
        ax.add_patch(Ellipse((0, 0), 2 * np.sqrt(vx), 2 * np.sqrt(vy),
                             fill=False, ec="k", lw=1.3))
        ax.set_xlim(-L, L); ax.set_ylim(-L, L)
        ax.set_aspect("equal")
        ax.set_xticks([-3, 0, 3]); ax.set_yticks([-3, 0, 3])
        ax.set_xlabel(r"shared  $s_s$")
        if k == 0:
            ax.set_ylabel(r"specific  $s_p$")
        ax.set_title(ttl, fontsize=10)
        ax.text(0.5, -0.34,
                rf"$(\mathrm{{var}}(s_s),\, \mathrm{{var}}(s_p)) = ({vx:.2f},\ {vy:.2f})$",
                transform=ax.transAxes, ha="center", fontsize=9.375)
        if k == 2:
            ax.text(0, 0, "discarded", ha="center", va="center",
                    fontsize=8.125, color="0.45")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
    # arrows between panels
    for xf in (0.365, 0.685):
        fig.text(xf, 0.55, r"$\rightarrow$", fontsize=16.25, ha="center")
    fig.text(0.07, 0.955,
             rf"score $\sigma(\mathbf{{s}}) = m_s s_s^2 + m_p s_p^2$,"
             rf"  $m_s/m_p = {ms/mp:.1f}$  (specific favored)",
             fontsize=10)
    return fig


def plot_1d(data):
    """Two-row hard-cutoff vs reweighting comparison; consumes compute_1d()."""
    x, phi, q = data["x"], data["phi"], data["q"]
    tau, keep = data["tau"], data["keep"]
    var_hard, var_soft = data["var_hard"], data["var_soft"]

    fig, axes = plt.subplots(2, 1, figsize=(3.6, 3.4), sharex=True,
                             gridspec_kw=dict(hspace=0.32, left=0.14,
                                              right=0.97, top=0.90, bottom=0.13))
    # score curve (shared, light)
    for ax in axes:
        ax.plot(x, 0.045 * x ** 2, ":", color="0.6", lw=1.0)
    axes[0].text(2.9, 0.33, r"$\sigma(s)=s^2$", fontsize=8.75, color="0.45")

    # top: hard cutoff (budget)
    ax = axes[0]
    ax.plot(x, phi, color="0.3", lw=1.2, label=r"uniform $\varphi(s)$")
    ax.fill_between(x, 0, phi, where=np.abs(x) > tau, color=C_HARD, alpha=0.55, lw=0)
    ax.axvline(tau, color="k", lw=0.7, ls="--")
    ax.axvline(-tau, color="k", lw=0.7, ls="--")
    ax.text(tau + 0.12, 0.30, r"$\tau$", fontsize=10)
    ax.set_title(rf"Hard cutoff: keep top {int(keep*100)}%", fontsize=10)
    ax.text(0.02, 0.82, rf"$\langle s^2 \rangle = {var_hard:.1f}$",
            transform=ax.transAxes, fontsize=9.375, color=C_HARD)
    ax.set_ylabel("density")
    ax.legend(frameon=False, loc="upper right")

    # bottom: reweighting
    ax = axes[1]
    ax.plot(x, phi, color="0.3", lw=1.2)
    ax.plot(x, q, color=C_REW, lw=1.4)
    ax.fill_between(x, 0, q, color=C_REW, alpha=0.35, lw=0)
    ax.set_title(r"Reweighting: $q(s) \propto \sigma(s)\,\varphi(s)$", fontsize=10)
    ax.text(0.02, 0.82, rf"$\langle s^2 \rangle = {var_soft:.1f}$",
            transform=ax.transAxes, fontsize=9.375, color=C_REW)
    ax.set_xlabel(r"latent $s$")
    ax.set_ylabel("density")
    return fig


# =====================================================================
# 3. MAIN
# =====================================================================

if __name__ == "__main__":
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else None
    print("computing 2d densities...")
    save(plot_2d(compute_2d()), "fig1b_2d", outdir, paper=False)   # not in the paper
    print("computing 1d densities...")
    save(plot_1d(compute_1d()), "fig1b_1d", outdir)
    print("done")
