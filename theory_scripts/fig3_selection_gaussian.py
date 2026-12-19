"""
Figure 3: direct Gaussian covariance prediction, without moment calibration.

One fixed map draw (seed 1) and one latent pool (seed 0); the statement order
inside simulate() fixes how the two generators are consumed, so reordering it
changes the figure.

Hard-selection theory uses only the realized score matrix M and budget B:
    z_B = Phi^{-1}(1-B)
    beta_G = phi(z_B) / (B * sqrt(2*tr(M@M)))
    C_sel_G = I + 2*beta_G*M.
Reweighting uses C_rw = I + 2*M/tr(M). Coordinate-block means of each
covariance diagonal feed the original block-loss formulas. Neither empirical
retained moments nor observed losses/ratios calibrate the theory lines.
Simulation markers use empirical selected or reweighted second moments.

This is an approximation, not an exact selected covariance or Gaussian latent
law. For the block-sum justification, both block sizes must be sufficiently
large. Extreme budgets may need separate tail analysis. The original budget
range (0.02 to 0.98) is retained for comparison, without choosing a range after
seeing agreement. One fixed map draw and one latent pool are used, not a seed
average. This figure alone does not establish robustness across dimensions,
map realizations, or budgets.

Run from the repo root:
    python theory_scripts/fig3_selection_gaussian.py [output_directory]
Default output: the figure fig3_gaussian.pdf/png goes to figs_all/ (working
copy only, never figs_paper/), and the numerics diagnostics.csv,
curve_data.npz, metadata.json go to results/fig3_gaussian/. Passing an
output_directory sends all of them there instead. No paper figure or
manuscript is overwritten. Requires NumPy, SciPy, Matplotlib and Seaborn.
"""

import os
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import norm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figs_all"
DATA_DIR = REPO_ROOT / "results" / "fig3_gaussian"


# =====================================================================
# 1. MODEL -- constants and map construction. No sampling of the latent pool.
# =====================================================================

# Original Figure 3 dimensions and seeds, unchanged for comparison.
# This is a single map realization, not an average over map seeds.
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
# 2. SIMULATION -- latent pool, direct covariance prediction, losses.
# =====================================================================

def scores(S, M):
    return np.einsum("ij,jk,ik->i", S, M, S)


def gaussian_beta(M, B):
    """Analytic Gaussian strength; never reads simulated selection statistics."""
    if not 0 < B < 1:
        raise ValueError("The retained fraction B must lie strictly between 0 and 1.")
    score_variance = 2 * np.sum(M * M)  # 2 tr(M^2), for symmetric M
    if score_variance <= 0:
        raise ValueError("The score matrix must be nonzero.")
    z_B = norm.isf(B)
    return norm.pdf(z_B) / (B * np.sqrt(score_variance))


def gaussian_c(M, B):
    """Block means of diag(I + 2 beta_G M), without a tilt inverse or fit."""
    v = 1 + 2 * gaussian_beta(M, B) * np.diag(M)
    return v[:d].mean(), v[d:].mean()


def rw_c(M):                                  # exact: C_rw = I + 2M/tr(M)
    v = 1 + 2 * np.diag(M) / np.trace(M)
    return v[:d].mean(), v[d:].mean()


def hard_stats(S, sig, B):
    keep = sig > np.quantile(sig, 1 - B)
    Chat = S[keep].T @ S[keep] / keep.sum()
    return Chat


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

    Random draws retain the original order so that map realizations and
    simulation markers can be compared directly with the original script.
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
    diagnostics = []
    for score in ["nov", "res"]:
        for k in pairs:
            M = M_nov if score == "nov" else M_res[k]
            sig = scores(S, M)
            cs_rw, cp_rw = rw_c(M)
            Chat_h = hard_stats(S, sig, B_main)
            cs_h, cp_h = gaussian_c(M, B_main)
            entry = {}
            for scheme, (cs, cp, Chat) in [("rw", (cs_rw, cp_rw, soft_cov(S, sig))),
                                           ("sel", (cs_h, cp_h, Chat_h))]:
                L2, Gp = theory_gap(cs, cp, eta[k])
                L2m, Gm = gap_markers(E[k], Chat, unif_ref[k], G22, G12)
                entry[scheme] = (L2, 100 * Gp, L2m, 100 * Gm)
                measured_diag = np.diag(Chat)
                cs_measured = measured_diag[:d].mean()
                cp_measured = measured_diag[d:].mean()
                inside = (L2m >= L2.min()) & (L2m <= L2.max())
                gap_error = np.interp(L2m[inside], L2, 100 * Gp) - 100 * Gm[inside]
                uniform_inside = (L2m >= unif_ref[k][0].min()) & (L2m <= unif_ref[k][0].max())
                diagnostics.append(dict(
                    panel="gap", score=score, pair=k, rho_a=rho_a_main,
                    scheme=scheme, budget=B_main if scheme == "sel" else "",
                    beta=gaussian_beta(M, B_main) if scheme == "sel" else 1 / np.trace(M),
                    cs_predicted=cs, cp_predicted=cp,
                    cs_measured=cs_measured, cp_measured=cp_measured,
                    ratio_predicted=cp / cs, ratio_measured=cp_measured / cs_measured,
                    ratio_error=cp / cs - cp_measured / cs_measured,
                    gap_rmse_x100=float(np.sqrt(np.mean(gap_error**2))) if inside.any() else "",
                    gap_markers_in_theory_range=int(inside.sum()),
                    uniform_reference_extrapolations=int((~uniform_inside).sum()),
                    largest_direction_sd_fraction=float(np.linalg.eigvalsh(M)[-1] / np.sqrt(2*np.sum(M*M))),
                ))
            gaps[(score, k)] = entry

    # dial data: novelty across rho_a
    dial = {}
    for ra in rho_as_dial:
        A2r = couple_A2(A1, A2f, ra)
        G12r = A1.T @ A2r
        M = A2r.T @ A2r - G12r.T @ np.linalg.solve(G11, G12r)
        sig = scores(S, M)
        r_line = []
        for B in B_dense:
            cs, cp = gaussian_c(M, B)
            r_line.append(cp / cs)
        r_meas = []
        for B in B_marks:
            Chat = hard_stats(S, sig, B)
            v = np.diag(Chat)
            r_meas.append(v[d:].mean() / v[:d].mean())
            cs, cp = gaussian_c(M, B)
            diagnostics.append(dict(
                panel="dial", score="nov", pair="", rho_a=ra,
                scheme="sel", budget=B, beta=gaussian_beta(M, B),
                cs_predicted=cs, cp_predicted=cp,
                cs_measured=v[:d].mean(), cp_measured=v[d:].mean(),
                ratio_predicted=cp/cs, ratio_measured=r_meas[-1],
                ratio_error=cp/cs-r_meas[-1], gap_rmse_x100="",
                gap_markers_in_theory_range="", uniform_reference_extrapolations="",
                largest_direction_sd_fraction=float(np.linalg.eigvalsh(M)[-1] / np.sqrt(2*np.sum(M*M))),
            ))
        cs_rw, cp_rw = rw_c(M)
        dial[ra] = (np.array(r_line), np.array(r_meas), cp_rw / cs_rw)

    return dict(gaps=gaps, dial=dial, diagnostics=diagnostics)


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


def save(fig, name, outdir):
    """Save separate comparison artifacts; never overwrite the original Figure 3."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf")
    fig.savefig(outdir / f"{name}.png", dpi=160)
    plt.close(fig)


def save_numeric(data, outdir):
    """Save predictions and measurements separately for a reproducible audit."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "diagnostics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data["diagnostics"][0]))
        writer.writeheader()
        writer.writerows(data["diagnostics"])
    arrays = dict(B_dense=B_dense, B_marks=B_marks, lambdas=lams,
                  reference_lambdas=lams_dense)
    for (score, pair), schemes in data["gaps"].items():
        for scheme, values in schemes.items():
            for label, value in zip(("loss_theory", "gap_theory_x100", "loss_measured", "gap_measured_x100"), values):
                arrays[f"{score}_{pair}_{scheme}_{label}"] = value
    for ra, values in data["dial"].items():
        for label, value in zip(("ratio_theory", "ratio_measured", "ratio_rw"), values):
            arrays[f"dial_{ra}_{label}"] = value
    np.savez_compressed(outdir / "curve_data.npz", **arrays)
    metadata = dict(
        Nx=Nx, Ns=Ns, d=d, Ny=Ny, N_POOL=N_POOL,
        SEED_MAPS=SEED_MAPS, SEED_POOL=SEED_POOL, B_main=B_main,
        rho_a_main=rho_a_main, pairs=pairs, rho_as_dial=rho_as_dial,
        budget_min=float(B_dense.min()), budget_max=float(B_dense.max()),
        hard_selection_theory="I + 2 beta_G M",
        beta_G="norm.pdf(norm.isf(B)) / (B * sqrt(2*tr(M@M)))",
        calibration="none; no measured selected moments enter theory",
        replication="one fixed map realization and one latent pool",
        numpy_version=np.__version__,
    )
    (outdir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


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
    if len(sys.argv) > 1:
        fig_dir = data_dir = Path(sys.argv[1])
    else:
        fig_dir, data_dir = FIG_DIR, DATA_DIR
    print("simulating...")
    data = simulate()
    save_numeric(data, data_dir)
    print("rendering...")
    save(make_figure(data), "fig3_gaussian", fig_dir)
    print(f"done: figure -> {fig_dir.resolve()}, numerics -> {data_dir.resolve()}")
