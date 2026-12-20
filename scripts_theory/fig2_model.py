"""
Figure 2 (model): theory panels, written separately, one file per panel
(fig2a_uniform_tradeoff, fig2b_agreement, fig2c_conflict, fig2d_retention_gap,
fig2e_novelty_plane, fig2f_residual_plane).

a : uniform trade-off curves, eta_s sweep (viridis).          theory only
b : selection curves, task-agreement regime.                  theory + simulation
c : selection curves, task-conflict regime.                   theory + simulation
d : retention gap at matched task-2 loss, both regimes.       theory + simulation
e : task plane, novelty specific-block preference.            theory only
f : task plane, residual specific-block preference.           theory only

Simulation = full pipeline on realized maps (open circles, mean +/- sem over
seeds; all sampling rules share maps and latent pool within a seed).

The paper panels carry no on-figure annotations. Pass --annotated to also
write the versions with annotations (same names with an _annotated suffix).

Layout of this file:
    1. MODEL          closed-form theory (no plotting, no sampling)
    2. SIMULATION     realized maps + latent pool -> loss curves
    3. FIGURES        plotting only; every panel ends in save()
    4. MAIN

Run from the repo root:
    python scripts_theory/fig2_model.py            # -> figs_paper/ + figs_all/
    python scripts_theory/fig2_model.py <outdir>   # override both (testing)
"""

import os

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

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
FIGS_PAPER = os.path.join(_REPO, "figs_paper")   # final paper panels
FIGS_ALL = os.path.join(_REPO, "figs_all")       # working copies

C_UNIF = "#7f7f7f"
C_NOV  = "#0072B2"
C_RES  = "#D55E00"
# Diverging, symmetric about G = 0 (vmin = -vmax in panel_plane): red = unsafe
# (G < 0), blue = safe (G > 0). RdBu runs red -> white -> blue low to high, so
# the polarity matches the custom orange/blue map this replaced.
CMAP_PLANE = "RdBu"

# =====================================================================
# 1. MODEL -- closed-form theory. No sampling, no plotting.
# =====================================================================
# NS = 8, deliberately NOT fig3's 50. The block inflation is
# c = 1 + 2m/(NS mbar), so the tilt c_p/c_s that separates the three curves
# decays like 1/NS: 1.32 at NS = 8, 1.05 at NS = 50. At NS = 50 the curves in
# panels b and c very nearly coincide and their ordering is legible only in
# the zoom inset, so those panels stop showing what they exist to show.
# fig2 and fig3 therefore report the same axis at scales ~5x apart. Signs, the residual sign flip between regimes and
# the novelty-over-residual ordering are identical at both dimensions; only
# the scale differs.
#
# GAMMA must stay small (0.002): it is the asymptotic parameter the closed
# form relies on. Setting it to fig3's 0.025 with NY 120 moved
# RMS(sim - theory) on L1 from 0.006 to 0.039.
GAMMA = 0.002
NS, ALPHA = 8, 0.5
NX = int(NS / GAMMA)
NY = 256
D = int(ALPHA * NS)
LAM = (1.0 / GAMMA) * np.logspace(-3.0, 3.0, 41)
RA = 0.9
RB_AGREE, RB_CONF = 0.7, 0.1
N_SEED = 32
FIGSIZE = (3.4, 3.1)
ANNOT = True     # on-figure annotations (lambda limits, G arrow, region labels)
SUF = ""        # filename suffix ("_annotated" for the annotated version)

def eta_s(ra, rb):
    return 1.0 - 2.0 * ra * rb + ra ** 2

def block_weights(score, ra, rb):
    if score == "nov":
        return 1.0 - ra ** 2, 1.0
    if score == "res":
        return eta_s(ra, rb), 1.0
    return 1.0, 1.0

def inflations(score, ra, rb, Ns=NS, alpha=ALPHA):
    ms, mp = block_weights(score, ra, rb)
    mbar = alpha * ms + (1 - alpha) * mp
    return 1 + 2 * ms / (Ns * mbar), 1 + 2 * mp / (Ns * mbar)

def theory_losses(score, ra, rb, lam=LAM, Ns=NS, alpha=ALPHA, gamma=GAMMA):
    cs, cp = inflations(score, ra, rb, Ns, alpha)
    ps = cs / gamma / (cs / gamma + lam)
    pp = cp / gamma / (cp / gamma + lam)
    eta = eta_s(ra, rb)
    L2 = alpha * eta * (1 - ps) ** 2 + (1 - alpha) * (1 - pp) ** 2
    L1 = alpha * ra ** 2 * eta * ps ** 2
    return L2, L1

def hr(u, r):
    return u / (r * (1 - u) + u)

def theory_gap_matched(score, ra, rb, u_unif, Ns=NS, alpha=ALPHA):
    eta = eta_s(ra, rb)
    cs, cp = inflations(score, ra, rb, Ns, alpha)
    r = cp / cs
    L2_star = (alpha * eta + 1 - alpha) * u_unif ** 2
    lo, hi = 1e-9, 1 - 1e-9
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if alpha * eta * mid ** 2 + (1 - alpha) * hr(mid, r) ** 2 < L2_star:
            lo = mid
        else:
            hi = mid
    u_s = 0.5 * (lo + hi)
    return alpha * ra ** 2 * eta * ((1 - u_unif) ** 2 - (1 - u_s) ** 2)

# =====================================================================
# 2. SIMULATION -- realized maps and latent pool -> loss curves.
# =====================================================================
def make_maps(ra, rb, rng):
    sd = 1.0 / np.sqrt(NS)
    A1 = rng.normal(0, sd, (NX, NS))
    A2 = rng.normal(0, sd, (NX, NS))
    A2[:, :D] = ra * A1[:, :D] + np.sqrt(1 - ra ** 2) * A2[:, :D]
    B1 = rng.normal(0, sd, (NY, NS))
    B2 = rb * B1 + np.sqrt(1 - rb ** 2) * rng.normal(0, sd, (NY, NS))
    return A1, A2, B1, B2

def sim_curves(ra, rb, rng, n_pool=300_000, n_keep=150_000):
    A1, A2, B1, B2 = make_maps(ra, rb, rng)
    G1 = A1.T @ A1
    T = A1.T @ A2
    Sig_perp = A2.T @ A2 - T.T @ np.linalg.solve(G1, T)
    E = B2 - B1 @ np.linalg.solve(G1, T)
    R = E.T @ E
    G2 = A2.T @ A2
    X12 = A2.T @ A1
    S = rng.normal(0, 1.0, (n_pool, NS))
    out = {}
    for name, M in (("unif", None), ("nov", Sig_perp), ("res", R)):
        if M is None:
            sel = S[:n_keep]
        else:
            w = np.clip(np.einsum("ij,jk,ik->i", S, M, S), 0, None)
            sel = S[rng.choice(n_pool, size=n_keep, p=w / w.sum())]
        Chat = sel.T @ sel / n_keep
        CG = Chat @ G2
        L2s, L1s = [], []
        for lam in LAM:
            K = np.linalg.solve(CG + lam * np.eye(NS), Chat)
            L2s.append(np.sum((E @ (K @ G2 - np.eye(NS))) ** 2) / NY)
            L1s.append(np.sum((E @ (K @ X12)) ** 2) / NY)
        out[name] = (np.array(L2s), np.array(L1s))
    return out

def run_seeds(ra, rb, n_seed=N_SEED, seed0=1):
    res = {k: {"L2": [], "L1": []} for k in ("unif", "nov", "res")}
    for s in range(n_seed):
        out = sim_curves(ra, rb, np.random.default_rng(seed0 + s))
        for k in res:
            res[k]["L2"].append(out[k][0])
            res[k]["L1"].append(out[k][1])
    for k in res:
        res[k]["L2"] = np.array(res[k]["L2"])
        res[k]["L1"] = np.array(res[k]["L1"])
    return res

def gap_at_matched_L2(L2u, L1u, L2s, L1s, grid):
    iu, isc = np.argsort(L2u), np.argsort(L2s)
    return np.interp(grid, L2u[iu], L1u[iu]) - np.interp(grid, L2s[isc], L1s[isc])

def save(fig, name, outdir=None):
    """Write <name><SUF>.{png,pdf} to figs_paper/ (final) and figs_all/ (working
    copy), the repo convention. `outdir` overrides both, for testing.
    dpi comes from rcParams savefig.dpi (300). PDFs carry no creation date, so
    reruns are byte-identical."""
    dirs = [outdir] if outdir else [FIGS_PAPER, FIGS_ALL]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        for ext in ("png", "pdf"):
            path = os.path.join(d, f"{name}{SUF}.{ext}")
            fig.savefig(path, bbox_inches="tight", metadata={"CreationDate": None} if ext == "pdf" else None)
            print(f"  wrote {path}")
    plt.close(fig)

# =====================================================================
# 3. FIGURES -- plotting only. Every panel ends in save().
# =====================================================================
def panel_a(outdir):
    fig, ax = plt.subplots(figsize=FIGSIZE)
    rbs = (0.1, RA / 2, 0.9)
    cols = ["0.15", "0.45", "0.68"]        # dark -> light gray with eta_s
    for rb, col in zip(rbs, cols):
        L2, L1 = theory_losses("unif", RA, rb)
        ax.plot(L2, L1, color=col,
                label=rf"$\rho_b={rb:.2f}$  ($\eta_s={eta_s(RA, rb):.2f}$)")
        ax.plot(L2[0], L1[0], "o", ms=4, color=col)
        ax.plot(L2[-1], L1[-1], "s", ms=4, color=col)
    if ANNOT:
        ax.annotate(r"$\lambda\to\infty$", xy=(0.98, 0.035), fontsize=8, color="0.35")
        ax.annotate(r"$\lambda\to 0$", xy=(0.03, 0.60), fontsize=8, color="0.35")
    ax.set_xlabel(r"task-2 loss  $\mathcal{L}_2$")
    ax.set_ylabel(r"task-1 loss  $\mathcal{L}_1$")
    ax.legend(frameon=False, loc="upper right", handlelength=1.4,
              title=rf"Uniform sampling, $\rho_a={RA}$", title_fontsize=9)
    save(fig, "fig2a_uniform_tradeoff", outdir)

def _selection_panel(sim, rb, outdir, name, show_legend):
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    eta = eta_s(RA, rb)
    L2max = ALPHA * eta + 1 - ALPHA
    x_lo, x_hi = 0.12 * L2max, 0.28 * L2max          # narrow zoom window (max separation)
    # theory curves in the main axes (dense lambda grid so the zoom is smooth)
    lam_dense = (1.0 / GAMMA) * np.logspace(-3.0, 3.0, 600)
    curves = {}
    for rule, col in (("unif", C_UNIF), ("nov", C_NOV), ("res", C_RES)):
        L2t, L1t = theory_losses(rule, RA, rb, lam=lam_dense)
        curves[rule] = (L2t, L1t, col)
        ax.plot(L2t, L1t, color=col, zorder=2)
    ax.set_xlabel(r"task-2 loss  $\mathcal{L}_2$")
    ax.set_ylabel(r"task-1 loss  $\mathcal{L}_1$")
    # large zoom inset: theory + simulation restricted to the window
    axi = ax.inset_axes([0.40, 0.38, 0.58, 0.60])
    y_vals = []
    for rule, (L2t, L1t, col) in curves.items():
        axi.plot(L2t, L1t, color=col, lw=1.5)
        inwin = (L2t >= x_lo) & (L2t <= x_hi)
        y_vals += [L1t[inwin].min(), L1t[inwin].max()]
        m2 = sim[rule]["L2"].mean(0)
        m1 = sim[rule]["L1"].mean(0)
        e1 = sim[rule]["L1"].std(0) / np.sqrt(sim[rule]["L1"].shape[0])
        pick = (m2 >= x_lo) & (m2 <= x_hi)
        axi.errorbar(m2[pick], m1[pick], yerr=e1[pick], fmt="o", ms=3.6,
                     mfc="white", mec=col, ecolor=col, elinewidth=0.8,
                     capsize=0, zorder=3, lw=0)
    pad = 0.07 * (max(y_vals) - min(y_vals))
    axi.set_xlim(x_lo, x_hi)
    axi.set_ylim(min(y_vals) - pad, max(y_vals) + pad)
    axi.set_xticks([]); axi.set_yticks([])
    for sp in axi.spines.values():
        sp.set_visible(True); sp.set_linewidth(0.7); sp.set_color("0.5")
    ax.indicate_inset_zoom(axi, edgecolor="0.5", lw=0.8)
    if show_legend and ANNOT:             # first panel: define G graphically
        L2u, L1u, _ = curves["unif"]
        L2n, L1n, _ = curves["nov"]
        xstar = x_lo + 0.22 * (x_hi - x_lo)
        yu = np.interp(xstar, np.sort(L2u), L1u[np.argsort(L2u)])
        yn = np.interp(xstar, np.sort(L2n), L1n[np.argsort(L2n)])
        axi.annotate("", xy=(xstar, yn), xytext=(xstar, yu),
                     arrowprops=dict(arrowstyle="<->", color="k", lw=1.0))
        axi.text(xstar * 1.03, 0.5 * (yu + yn), r"$G$", fontsize=10)
    if show_legend:
        hnd = [plt.Line2D([], [], color=C_UNIF, label="uniform"),
               plt.Line2D([], [], color=C_NOV, label="novelty"),
               plt.Line2D([], [], color=C_RES, label="residual"),
               plt.Line2D([], [], color="k", label="theory"),
               plt.Line2D([], [], color="k", marker="o", mfc="white", lw=0,
                          ms=3.4, label="simulation")]
        ax.legend(handles=hnd, frameon=False, loc="upper center",
                  bbox_to_anchor=(0.5, -0.18), ncol=3, handlelength=1.3,
                  columnspacing=1.0)
    regime = "task agreement" if eta_s(RA, rb) < 1 else "task conflict"
    ax.set_title(rf"{regime.capitalize()}:  $\rho_a={RA}$, $\rho_b={rb}$", fontsize=11)
    save(fig, name, outdir)

def panel_d(sim_agree, sim_conf, outdir):
    """Retention gap vs matched task-2 loss; regimes coded by shade, not linestyle."""
    fig, ax = plt.subplots(figsize=FIGSIZE)
    SHADE = {("nov", "agree"): "#6baed6", ("nov", "conf"): "#08306b",
             ("res", "agree"): "#fd8d3c", ("res", "conf"): "#7f2704"}
    for sim, rb, regime in ((sim_agree, RB_AGREE, "agree"),
                            (sim_conf, RB_CONF, "conf")):
        eta = eta_s(RA, rb)
        L2max = ALPHA * eta + 1 - ALPHA
        grid = np.linspace(0.05, 0.90, 120) * L2max
        u_unif = np.sqrt(grid / L2max)
        for rule in ("nov", "res"):
            col = SHADE[(rule, regime)]
            Gt = np.array([theory_gap_matched(rule, RA, rb, u) for u in u_unif])
            ax.plot(grid, 1e2 * Gt, color=col)
            Gs = np.array([gap_at_matched_L2(sim["unif"]["L2"][s], sim["unif"]["L1"][s],
                                             sim[rule]["L2"][s], sim[rule]["L1"][s],
                                             grid)
                           for s in range(sim[rule]["L2"].shape[0])])
            sl = slice(12, None, 10)
            ax.errorbar(grid[sl], 1e2 * Gs.mean(0)[sl],
                        yerr=1e2 * Gs.std(0)[sl] / np.sqrt(Gs.shape[0]),
                        fmt="o", ms=3.2, mfc="white", mec=col, ecolor=col,
                        elinewidth=0.8, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    # headroom at the top so the p_s label and the upper-right legend clear the
    # curves and their simulation markers instead of sitting on them
    _lo, _hi = ax.get_ylim()
    ax.set_ylim(_lo, _hi + 0.20 * (_hi - _lo))
    if ANNOT:                              # budget used by the task-plane maps
        for rb in (RB_AGREE, RB_CONF):
            ax.axvline((ALPHA * eta_s(RA, rb) + 1 - ALPHA) / 9,
                       color="0.55", lw=0.8, ls=":", zorder=1)
        # y in AXES fraction, x in data: the gap scale depends on NS (it decays
        # like 1/NS), so a hardcoded data y would blow the y-limits open.
        ax.text((ALPHA * eta_s(RA, RB_CONF) + 1 - ALPHA) / 9 + 0.09, 0.96,
                r"$p_s = 2/3$", fontsize=8, color="0.4",
                transform=ax.get_xaxis_transform(), va="top")
    ax.set_xlabel(r"matched task-2 loss  $\mathcal{L}_2$")
    ax.set_ylabel(r"retention gap  $G \times 10^{2}$")
    hnd = [plt.Line2D([], [], color=SHADE[("nov", "agree")], label="novelty, agreement"),
           plt.Line2D([], [], color=SHADE[("nov", "conf")], label="novelty, conflict"),
           plt.Line2D([], [], color=SHADE[("res", "agree")], label="residual, agreement"),
           plt.Line2D([], [], color=SHADE[("res", "conf")], label="residual, conflict"),
           plt.Line2D([], [], color="k", marker="o", mfc="white", lw=0, ms=3.2,
                      label="simulation")]
    ax.legend(handles=hnd, frameon=False, loc="upper right", handlelength=1.5)
    save(fig, "fig2d_retention_gap", outdir)
def theory_gap_grid(score, RAg, RBg, u=1/3, Ns=NS, alpha=ALPHA):
    """Exact matched-L2 gap G on a (rho_a, rho_b) grid, at the budget u maximizing it."""
    eta = 1 - 2 * RAg * RBg + RAg ** 2
    if score == "nov":
        ms, mp = 1 - RAg ** 2, np.ones_like(RAg)
    else:
        ms, mp = eta, np.ones_like(RAg)
    mbar = alpha * ms + (1 - alpha) * mp
    cs = 1 + 2 * ms / (Ns * mbar)
    cp = 1 + 2 * mp / (Ns * mbar)
    r = cp / cs
    L2star = (alpha * eta + 1 - alpha) * u ** 2
    lo = np.full_like(RAg, 1e-9)
    hi = np.full_like(RAg, 1 - 1e-9)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = alpha * eta * mid ** 2 + (1 - alpha) * (mid / (r * (1 - mid) + mid)) ** 2
        below = val < L2star
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    u_s = 0.5 * (lo + hi)
    return alpha * RAg ** 2 * eta * ((1 - u) ** 2 - (1 - u_s) ** 2)

def panel_plane(score, outdir, name):
    """Task-plane heatmap of the exact gap G (at mid trade-off)."""
    n = 201
    ras = np.linspace(0.0, 0.95, n)
    rbs = np.linspace(0.0, 0.95, n)
    RAg, RBg = np.meshgrid(ras, rbs)
    G = theory_gap_grid(score, RAg, RBg)
    ttl = "Novelty selection" if score == "nov" else "Residual selection"
    fig, ax = plt.subplots(figsize=(3.7, 3.1))
    vmax = np.abs(G).max() * 1e2
    im = ax.pcolormesh(RAg, RBg, 1e2 * G, cmap=CMAP_PLANE, vmin=-vmax, vmax=vmax,
                       shading="auto", rasterized=True)
    cb = plt.colorbar(im, ax=ax, pad=0.02)
    cb.set_label(r"retention gap  $G \times 10^{2}$", fontsize=8.5)
    cb.ax.tick_params(labelsize=7.5)
    if score == "res":
        ax.plot(ras, ras / 2, "k--", lw=1.1)
        if ANNOT:
            ax.text(0.47, 0.175, r"$\rho_b=\rho_a/2$:  $\eta_s=1$, $G=0$",
                    fontsize=7, rotation=20)
            ax.text(0.42, 0.80, "agreement\n($G>0$)", fontsize=8, ha="center")
            ax.text(0.76, 0.07, "conflict\n($G<0$)", fontsize=8, ha="center")
    elif ANNOT:
        ax.text(0.42, 0.5, "$G>0$ everywhere", fontsize=8.5, ha="center")
    ax.set_xlabel(r"feature similarity  $\rho_a$")
    ax.set_ylabel(r"readout similarity  $\rho_b$")
    ax.set_title(ttl, fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)
    save(fig, name, outdir)

if __name__ == "__main__":
    import sys
    args = [a for a in sys.argv[1:] if a != "--annotated"]
    outdir = args[0] if args else None
    variants = ((False, ""),) + (((True, "_annotated"),) if "--annotated" in sys.argv else ())
    print("simulating agreement...")
    sim_agree = run_seeds(RA, RB_AGREE)
    print("simulating conflict...")
    sim_conf = run_seeds(RA, RB_CONF)
    for annot, suf in variants:
        ANNOT, SUF = annot, suf       # module globals read by the panel functions
        print(f"rendering panels ({'annotated' if annot else 'paper'})...")
        panel_a(outdir)
        _selection_panel(sim_agree, RB_AGREE, outdir, "fig2b_agreement", True)
        _selection_panel(sim_conf, RB_CONF, outdir, "fig2c_conflict", False)
        panel_d(sim_agree, sim_conf, outdir)
        panel_plane("nov", outdir, "fig2e_novelty_plane")
        panel_plane("res", outdir, "fig2f_residual_plane")
    print("done")
