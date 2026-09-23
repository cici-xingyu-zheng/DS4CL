"""
Figure 3 (selection): the "altD" style scheme, fully self-contained.

Outputs (figs_paper/ final + figs_all/ working copy): fig3.{pdf,png}

Protocol (identical to the draft's Fig 2d setting):
  Nx=2000, Ns=50, d=25 (alpha=0.5, gamma=0.025), Ny=120; maps seed 1,
  latent pool 2e5 seed 0.
  Gap panels: rho_a=0.9; task-agreement pair rho_b=0.8 (eta_s=0.37),
  task-conflict rho_b=0.1 (eta_s=1.63).
  Dial panel: novelty score across rho_a in {0.3, 0.5, 0.7, 0.9}
  (rho_b-independent).

Encoding:
  Gap panels -- color = task pair (light shade agreement, dark shade conflict,
  within each score's hue: blues for novelty, oranges for residual); line style
  = scheme (dashed = reweighting, solid = hard selection at B=0.3); markers =
  simulation.
  Dial panel -- crest palette over rho_a (darker = larger feature overlap);
  solid = family theory at moment-matched theta, markers = measured survivor
  covariances, dashed horizontals = reweighting (budget-free).

All theory lines are parameter-free: theta is calibrated by matching the kept
set's mean score. Block inflations (theory and measurement) are
coordinate-block averages of the covariance diagonal, the object the
blocked-loss pipeline consumes.

Layout of this file:
    1. MODEL          constants and the map construction. No sampling.
    2. SIMULATION     latent pool, tilt machinery, losses -> simulate() dict.
    3. FIGURE         make_figure() consumes that dict; plotting only.
    4. MAIN

Sampling order inside simulate() is load-bearing: the maps generator (seed 1)
and the latent pool generator (seed 0) are drawn in a fixed sequence, so
reordering the statements changes the figure.

Run from the repo root:
    python theory_scripts/fig3_selection.py            # -> figs_paper/ + figs_all/
    python theory_scripts/fig3_selection.py <outdir>   # override both (testing)
"""

import os

import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGS_PAPER = os.path.join(_REPO, "figs_paper")   # final paper panels
FIGS_ALL = os.path.join(_REPO, "figs_all")       # working copies


# =====================================================================
# 1. MODEL -- constants and map construction. No sampling of the latent pool.
# =====================================================================

# Ns = 50, and deliberately NOT fig2's 8. fig2's closed form is exact, so it
# can afford a small latent dimension (and needs one: its curve separation
# decays like 1/Ns). fig3 has no closed form for hard selection and instead
# calibrates an exponential-tilt family by moment matching, and THAT
# approximation needs a large Ns. Family prediction vs the measured survivor
# covariance ratio c_p/c_s, novelty, rho_a = 0.9:
#
#     budget      Ns = 50                    Ns = 8
#     0.5    1.175 vs 1.167  (err 0.008)  1.428 vs 1.357  (err 0.071)
#     0.1    1.435 vs 1.433  (err 0.002)  2.261 vs 2.185  (err 0.076)
#
# About 10x worse at Ns = 8, and systematic: the family over-predicts at every
# budget. Since the panel's claim is that the theory lines are parameter-free
# and land on the markers, that offset would be visible and would undercut it.
#
# Note also that unlike fig2, which averages 32 map draws, everything here
# comes from ONE map draw (SEED_MAPS) and one latent pool (SEED_POOL), so the
# markers carry map-realisation noise rather than a seed average.
Nx, Ns, d, Ny = 2000, 50, 25, 120
alpha, gamma = d / Ns, Ns / Nx
ginv = 1.0 / gamma
rho_a_main = 0.9
pairs = {"agree": 0.8, "conflict": 0.1}
eta = {k: 1 - 2 * rho_a_main * rb + rho_a_main**2 for k, rb in pairs.items()}
B_main = 0.3
rho_as_dial = [0.3, 0.5, 0.7, 0.9]

# lambda grids: sparse for the simulation markers, dense for the uniform reference
p_targets = np.linspace(0.10, 0.90, 12)
lams = ginv * (1 - p_targets) / p_targets
p_dense = np.linspace(0.02, 0.98, 40)
lams_dense = ginv * (1 - p_dense) / p_dense

# dial sampling of the budget axis
B_dense = np.geomspace(0.02, 0.98, 40)
B_marks = np.array([0.7, 0.5, 0.3, 0.1, 0.03])

N_POOL = 200_000
SEED_MAPS, SEED_POOL = 1, 0


def build_maps(seed=SEED_MAPS):
    """The four random maps, drawn in a fixed order from one generator."""
    rng_maps = np.random.default_rng(seed)
    A1 = rng_maps.normal(0, np.sqrt(1 / Ns), (Nx, Ns))
    A2f = rng_maps.normal(0, np.sqrt(1 / Ns), (Nx, Ns))
    B1 = rng_maps.normal(0, np.sqrt(1 / Ns), (Ny, Ns))
    B2f = rng_maps.normal(0, np.sqrt(1 / Ns), (Ny, Ns))
    return A1, A2f, B1, B2f


def couple_A2(A1, A2f, rho_a):
    """Couple task 2's shared block to task 1's at feature overlap rho_a."""
    A2 = A2f.copy()
    A2[:, :d] = rho_a * A1[:, :d] + np.sqrt(1 - rho_a**2) * A2f[:, :d]
    return A2


# =====================================================================
# 2. SIMULATION -- latent pool, tilt machinery, losses.
# =====================================================================

def scores(S, M):
    return np.einsum("ij,jk,ik->i", S, M, S)


def matched_theta(m, target):
    f = lambda th: (m / (1 - 2 * th * m)).sum() - target
    return brentq(f, 0.0, (1 - 1e-10) / (2 * m.max()))


def family_c(m, V, th):                       # coordinate-block averages of the family diagonal
    v = np.diag((V * (1.0 / (1 - 2 * th * m))) @ V.T)
    return v[:d].mean(), v[d:].mean()


def rw_c(M):                                  # exact: C_rw = I + 2M/tr(M)
    v = 1 + 2 * np.diag(M) / np.trace(M)
    return v[:d].mean(), v[d:].mean()


def hard_stats(S, sig, B):
    keep = sig > np.quantile(sig, 1 - B)
    Chat = S[keep].T @ S[keep] / keep.sum()
    return Chat, sig[keep].mean()


def soft_cov(S, sig):
    w = sig / sig.sum()
    return (S * w[:, None]).T @ S


def sim_losses(Ek, Chat, G22, G12, lam_grid=None):
    L2s, L1s = [], []
    for lam in (lams if lam_grid is None else lam_grid):
        X = np.linalg.solve(Chat @ G22 + lam * np.eye(Ns), Chat)
        L2s.append(np.linalg.norm(Ek @ X @ G22 - Ek, "fro") ** 2 / Ny)
        L1s.append(np.linalg.norm(Ek @ X @ G12.T, "fro") ** 2 / Ny)
    return np.array(L2s), np.array(L1s)


def L1_unif(L2, et):
    p = 1 - np.sqrt(np.clip(L2 / (alpha * et + (1 - alpha)), 0, 1))
    return alpha * rho_a_main**2 * et * p**2


def theory_gap(cs, cp, et):
    u = np.linspace(1e-3, 0.999, 400)
    omp = u / ((cp / cs) * (1 - u) + u)
    L2 = alpha * et * u**2 + (1 - alpha) * omp**2
    return L2, L1_unif(L2, et) - alpha * rho_a_main**2 * et * (1 - u) ** 2


def gap_markers(Ek, Chat, unif_ref_k, G22, G12):
    L2s, L1s = sim_losses(Ek, Chat, G22, G12)
    L2u, L1u = unif_ref_k
    return L2s, np.interp(L2s, L2u, L1u) - L1s


def simulate():
    """Everything numeric. Returns the dict make_figure() consumes.

    Statement order matches the original script exactly, because both
    generators are consumed in sequence.
    """
    A1, A2f, B1, B2f = build_maps()
    A2 = couple_A2(A1, A2f, rho_a_main)
    G11, G22, G12 = A1.T @ A1, A2.T @ A2, A1.T @ A2
    W1A2 = B1 @ np.linalg.solve(G11, G12)
    M_nov = G22 - G12.T @ np.linalg.solve(G11, G12)

    E, M_res = {}, {}
    for k, rb in pairs.items():
        B2 = rb * B1 + np.sqrt(1 - rb**2) * B2f
        E[k] = B2 - W1A2
        M_res[k] = E[k].T @ E[k]

    rng_pool = np.random.default_rng(SEED_POOL)
    S = rng_pool.normal(size=(N_POOL, Ns))

    C_pool = S.T @ S / N_POOL
    unif_ref = {}
    for k in pairs:
        L2u, L1u = sim_losses(E[k], C_pool, G22, G12, lams_dense)
        o = np.argsort(L2u)
        unif_ref[k] = (L2u[o], L1u[o])

    # gap curves per score / pair
    gaps = {}
    for score in ["nov", "res"]:
        for k in pairs:
            M = M_nov if score == "nov" else M_res[k]
            m, V = np.linalg.eigh(M)
            sig = scores(S, M)
            cs_rw, cp_rw = rw_c(M)
            Chat_h, kept_mean = hard_stats(S, sig, B_main)
            cs_h, cp_h = family_c(m, V, matched_theta(m, kept_mean))
            entry = {}
            for scheme, (cs, cp, Chat) in [("rw", (cs_rw, cp_rw, soft_cov(S, sig))),
                                           ("sel", (cs_h, cp_h, Chat_h))]:
                L2, Gp = theory_gap(cs, cp, eta[k])
                L2m, Gm = gap_markers(E[k], Chat, unif_ref[k], G22, G12)
                entry[scheme] = (L2, 100 * Gp, L2m, 100 * Gm)
            gaps[(score, k)] = entry

    # dial data: novelty across rho_a
    dial = {}
    for ra in rho_as_dial:
        A2r = couple_A2(A1, A2f, ra)
        G12r = A1.T @ A2r
        M = A2r.T @ A2r - G12r.T @ np.linalg.solve(G11, G12r)
        m, V = np.linalg.eigh(M)
        sig = scores(S, M)
        r_line = []
        for B in B_dense:
            km = sig[sig > np.quantile(sig, 1 - B)].mean()
            cs, cp = family_c(m, V, matched_theta(m, km))
            r_line.append(cp / cs)
        r_meas = []
        for B in B_marks:
            Chat, _ = hard_stats(S, sig, B)
            v = np.diag(Chat)
            r_meas.append(v[d:].mean() / v[:d].mean())
        cs_rw, cp_rw = rw_c(M)
        dial[ra] = (np.array(r_line), np.array(r_meas), cp_rw / cs_rw)

    return dict(gaps=gaps, dial=dial)


# =====================================================================
# 3. FIGURE -- plotting only.
# =====================================================================

# Gap-panel colors (ColorBrewer sequential shades, one hue per score):
#   novelty:  agreement #6baed6 (Blues),   conflict #08306b (Blues, darkest)
#   residual: agreement #fd8d3c (Oranges), conflict #7f2704 (Oranges, darkest)
PAIRCOL = {("nov", "agree"): "#6baed6", ("nov", "conflict"): "#08306b",
           ("res", "agree"): "#fd8d3c", ("res", "conflict"): "#7f2704"}
LS = {"rw": (0, (5, 3)), "sel": "-"}
LW = {"rw": 1.8, "sel": 2.4}


def save(fig, name, outdir=None):
    """Write <name>.{pdf,png} to figs_paper/ (final) and figs_all/ (working copy),
    the repo convention. `outdir` overrides both, for testing.
    The png keeps its original dpi=160; the pdf is vector."""
    dirs = [outdir] if outdir else [FIGS_PAPER, FIGS_ALL]
    for dd in dirs:
        os.makedirs(dd, exist_ok=True)
        fig.savefig(os.path.join(dd, f"{name}.pdf"))
        print(f"  wrote {os.path.join(dd, name)}.pdf")
        fig.savefig(os.path.join(dd, f"{name}.png"), dpi=160)
        print(f"  wrote {os.path.join(dd, name)}.png")
    plt.close(fig)


def make_figure(data):
    """Three panels: novelty gap, residual gap, inflation-ratio dial."""
    gaps, dial = data["gaps"], data["dial"]

    plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4))

    for ax, score in [(axes[0], "nov"), (axes[1], "res")]:
        for k in pairs:
            col = PAIRCOL[(score, k)]
            for scheme in ["rw", "sel"]:
                L2, Gp, L2m, Gm = gaps[(score, k)][scheme]
                ax.plot(L2, Gp, color=col, ls=LS[scheme], lw=LW[scheme])
                ax.plot(L2m, Gm, "o", ms=4.5, color=col, alpha=0.85, mec="none")
        ax.axhline(0, color="0.2", lw=0.8)
        ax.set_xlabel(r"matched task-2 loss  $\mathcal{L}_2$")
        ax.set_ylabel(r"retention gap  $G\times 10^2$")

    h = [mlines.Line2D([], [], color=PAIRCOL[("nov", "agree")], lw=2.4, label=r"agreement ($\eta_s{=}0.37$)"),
         mlines.Line2D([], [], color=PAIRCOL[("nov", "conflict")], lw=2.4, label=r"conflict ($\eta_s{=}1.63$)"),
         mlines.Line2D([], [], color="0.3", lw=2.2, ls="-", label=r"selection $B{=}0.3$"),
         mlines.Line2D([], [], color="0.3", lw=1.6, ls=(0, (5, 3)), label="reweighting")]
    axes[0].legend(handles=h, frameon=False, fontsize=10, loc="upper right")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.35)
    h2 = [mlines.Line2D([], [], color=PAIRCOL[("res", "agree")], lw=2.4, label="agreement"),
          mlines.Line2D([], [], color=PAIRCOL[("res", "conflict")], lw=2.4, label="conflict"),
          mlines.Line2D([], [], color="0.3", lw=2.2, ls="-", label=r"selection $B{=}0.3$"),
          mlines.Line2D([], [], color="0.3", lw=1.6, ls=(0, (5, 3)), label="reweighting")]
    axes[1].legend(handles=h2, frameon=False, fontsize=10, loc="upper right")

    ax = axes[2]
    pal = sns.color_palette("crest", len(rho_as_dial))
    for ra, col in zip(rho_as_dial, pal):
        r_line, r_meas, r_rw = dial[ra]
        ax.plot(B_dense, r_line, color=col, lw=2.2, label=rf"$\rho_a = {ra}$")
        ax.plot(B_marks, r_meas, "o", ms=5, color=col, mec="none")
        ax.axhline(r_rw, color=col, ls="--", lw=1.1, alpha=0.8)
    ax.axhline(1.0, color="0.45", lw=1.2)
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xlabel(r"budget $B$   (stronger selection $\rightarrow$)")
    ax.set_ylabel(r"inflation ratio  $c_p/c_s$")
    ax.legend(frameon=False, fontsize=10, loc="upper left")
    ax.text(0.03, 0.62, "dashed: reweighting", transform=ax.transAxes,
            fontsize=9, color="0.35")

    fig.tight_layout()
    print("crest palette hexes:", [matplotlib.colors.to_hex(c) for c in pal])
    return fig


# =====================================================================
# 4. MAIN
# =====================================================================

if __name__ == "__main__":
    import sys
    outdir = sys.argv[1] if len(sys.argv) > 1 else None
    print("simulating...")
    data = simulate()
    print("rendering...")
    save(make_figure(data), "fig3", outdir)
    print("done")
