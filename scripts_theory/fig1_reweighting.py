"""
Figure 1 (reweighting): what reweighting and hard selection do to the latent
population.

Output: fig1d_sampling_schemes -> figs_paper/ (final panel) and figs_all/

  fig1d_sampling_schemes : 1D latent, score sigma(s) = s^2.
             top: hard cutoff (keep top 20%); bottom: score-proportional
             reweighting q(s) = s^2 phi(s); variance inflation annotated.

This figure carries no Monte-Carlo simulation: the panel shows exact analytic
densities evaluated on a grid (section 1, COMPUTATION).

Layout of this file:
    1. COMPUTATION    densities, thresholds, variances. No plotting.
    2. FIGURES        plotting only; consumes the dicts from section 1.
    3. MAIN

Run from the repo root:
    python scripts_theory/fig1_reweighting.py            # -> figs_paper/ + figs_all/
    python scripts_theory/fig1_reweighting.py <outdir>   # override both (testing)
"""

import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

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
# fig1d_sampling_schemes roles. Both are Okabe-Ito, so the pair stays colourblind-safe.
C_HARD = "#0072B2"                     # hard cutoff: blue
C_REW = "#009E73"                      # reweighting: bluish green

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS_PAPER = os.path.join(_REPO, "figs_paper")   # final paper panels
FIGS_ALL = os.path.join(_REPO, "figs_all")       # working copies


# =====================================================================
# 1. COMPUTATION -- analytic densities on a grid. No plotting.
# =====================================================================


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

    dpi comes from rcParams savefig.dpi (300). PDFs carry no creation date, so
    reruns are byte-identical."""
    dirs = [outdir] if outdir else ([FIGS_PAPER, FIGS_ALL] if paper else [FIGS_ALL])
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        for ext in ("png", "pdf"):
            path = os.path.join(d, f"{name}.{ext}")
            fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
            print(f"  wrote {path}")
    plt.close(fig)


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
    print("computing 1d densities...")
    save(plot_1d(compute_1d()), "fig1d_sampling_schemes", outdir)
    print("done")
