"""
Exploration for Fig. 3c: retention gap G against retained fraction B.

The current panel 3c shows the inflation ratio c_p / c_s against B. This script
asks what the same sweep looks like in the quantity the other two panels use,
the retention gap at matched task-2 loss.

For each feature similarity rho_a (the four of panel 3c), each task pair
(agreement rho_b = 0.8, conflict rho_b = 0.1) and each budget B:
  * hard-select the top-B fraction of the latent pool by score,
  * solve for the ridge strength lambda at which the task-2 loss equals a
    FIXED target, a fraction f of the initial task-2 loss L2(W1),
  * solve for uniform's lambda at that same target,
  * G = L1_uniform - L1_selected at that common task-2 loss.
Score-proportional reweighting is the B-independent baseline.

Theory uses the Gaussian covariance fit of fig3_selection_gaussian.py,
C_sel = I + 2 beta_G M with beta_G = phi(z_B) / (B sqrt(2 tr M^2)), and
C_rw = I + 2 M / tr(M); block means of the diagonal feed the block-loss
formulas. No exponential tilting, no moment calibration. Simulation uses the
empirical selected / reweighted second moment on the same maps (seed 1) and
latent pool (seed 0) as Fig. 3.

A third value per point, "block formula with MEASURED block means", separates
the two sources of theory error: Gaussian-fit error in (c_s, c_p) versus the
block-mean reduction itself.

Layout:
    1. MODEL          block-loss theory at a matched task-2 loss
    2. SIMULATION     realized maps + latent pool, lambda root-finding
    3. FIGURES        plotting only
    4. MAIN

Run from the repo root:
    python theory_scripts/fig3c_gap_vs_budget.py [output_directory]
Default: figures fig3c_G_* -> figs_all/ (working copies only), numerics ->
results/fig3c_G/. The assembled three-panel fig3_gaussian_GvsB (panels a, b of
fig3_gaussian, panel c replaced by G vs B) goes to figs_paper/ and figs_all/.
An output_directory receives everything instead.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fig3_selection_gaussian as fig3g
from fig3_selection_gaussian import (          # same maps, pool and covariance fit
    Ns, d, Ny, alpha, ginv, pairs, rho_as_dial, B_marks, N_POOL, SEED_MAPS, SEED_POOL,
    build_maps, couple_A2, scores, gaussian_c, rw_c, hard_stats, soft_cov)

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "figs_all"
DATA_DIR = REPO_ROOT / "results" / "fig3c_G"

TARGETS = (0.10, 0.25, 0.50)                    # fractions of the initial task-2 loss
B_LINE = np.geomspace(0.02, 0.98, 60)           # theory lines
B_SIM = np.sort(np.concatenate([B_marks, [0.9, 0.2, 0.05]]))[::-1]   # simulation markers
B_HM = np.geomspace(0.02, 0.98, 25)             # heatmap budget axis
F_HM = np.linspace(0.04, 0.92, 23)              # heatmap target axis
SCORES = ("nov", "res")
# The candidate main-text panel: conflict pair (rho_b = 0.1) at the Fig. 2e-f
# operating point, L2* = L2(W1) / 9, i.e. uniform gain p_unif = 2/3.
MAIN_PAIR, MAIN_TARGET = "conflict", 1.0 / 9.0
LINE_TARGETS = TARGETS + (MAIN_TARGET,)         # targets that get lines, markers, csv rows


# =====================================================================
# 1. MODEL -- block-loss theory at a matched task-2 loss.
# =====================================================================

def eta_s(ra, rb):
    return 1 - 2 * ra * rb + ra**2


def L2_init_theory(et):
    return alpha * et + (1 - alpha)


def theory_gap_at(cs, cp, ra, et, target):
    """G at task-2 loss `target` for block inflations (cs, cp); uniform is (1, 1).

    u = 1 - p_s is the unlearned shared fraction. The specific block follows as
    u / (r (1 - u) + u) with r = cp / cs, exactly as theory_gap() in Fig. 3."""
    r = cp / cs
    f = lambda u: alpha * et * u**2 + (1 - alpha) * (u / (r * (1 - u) + u))**2 - target
    u_m = brentq(f, 1e-12, 1.0)
    u_u = np.sqrt(target / L2_init_theory(et))
    return alpha * ra**2 * et * ((1 - u_u)**2 - (1 - u_m)**2)


# =====================================================================
# 2. SIMULATION -- realized maps + latent pool, lambda matched by root-finding.
# =====================================================================

def losses(E, Chat, G22, G12, lam):
    X = np.linalg.solve(Chat @ G22 + lam * np.eye(Ns), Chat)
    L2 = np.linalg.norm(E @ X @ G22 - E, "fro")**2 / Ny
    L1 = np.linalg.norm(E @ X @ G12.T, "fro")**2 / Ny
    return L2, L1


def matched(E, Chat, G22, G12, target):
    """(lambda, L1) at which the task-2 loss equals `target`; L2 rises with lambda."""
    f = lambda t: losses(E, Chat, G22, G12, ginv * 10.0**t)[0] - target
    t = brentq(f, -9.0, 9.0, xtol=1e-12, rtol=1e-12)
    lam = ginv * 10.0**t
    return lam, losses(E, Chat, G22, G12, lam)[1]


def block_means(v):
    return v[:d].mean(), v[d:].mean()


def simulate():
    """Everything numeric. Draw order matches fig3_selection_gaussian.simulate()."""
    A1, A2f, B1, B2f = build_maps()
    G11 = A1.T @ A1
    S = np.random.default_rng(SEED_POOL).normal(size=(N_POOL, Ns))
    C_pool = S.T @ S / N_POOL
    f_all = np.unique(np.concatenate([LINE_TARGETS, F_HM]))
    B_all = np.unique(np.concatenate([B_SIM, B_HM]))

    out, rows = {}, []
    for ra in rho_as_dial:
        A2 = couple_A2(A1, A2f, ra)
        G22, G12 = A2.T @ A2, A1.T @ A2
        W1A2 = B1 @ np.linalg.solve(G11, G12)
        M_nov = G22 - G12.T @ np.linalg.solve(G11, G12)
        for pair, rb in pairs.items():
            E = rb * B1 + np.sqrt(1 - rb**2) * B2f - W1A2
            et = eta_s(ra, rb)
            L0_sim, L0_th = np.linalg.norm(E, "fro")**2 / Ny, L2_init_theory(et)
            unif = {f: matched(E, C_pool, G22, G12, f * L0_sim) for f in f_all}
            for score in SCORES:
                M = M_nov if score == "nov" else E.T @ E
                sig = scores(S, M)
                res = dict(et=et, L0_sim=L0_sim, L0_th=L0_th)

                # reweighting baseline (no budget)
                c_rw, C_rw = rw_c(M), soft_cov(S, sig)
                res["rw_th"] = {f: theory_gap_at(*c_rw, ra, et, f * L0_th) for f in f_all}
                res["rw_sim"] = {f: unif[f][1] - matched(E, C_rw, G22, G12, f * L0_sim)[1]
                                 for f in f_all}

                # hard selection: theory on every budget that is plotted
                th = lambda B, f: theory_gap_at(*gaussian_c(M, B), ra, et, f * L0_th)
                res["line_th"] = {f: np.array([th(B, f) for B in B_LINE]) for f in LINE_TARGETS}
                res["hm_th"] = np.array([[th(B, f) for B in B_HM] for f in F_HM])

                # hard selection: simulation
                sim, blk = {}, {}
                for B in B_all:
                    Chat = hard_stats(S, sig, B)
                    c_meas = block_means(np.diag(Chat))
                    c_pred = gaussian_c(M, B)
                    for f in f_all:
                        lam, L1 = matched(E, Chat, G22, G12, f * L0_sim)
                        sim[(B, f)] = unif[f][1] - L1
                        blk[(B, f)] = theory_gap_at(*c_meas, ra, et, f * L0_th)
                        if B in B_SIM and f in LINE_TARGETS:
                            rows.append(dict(
                                score=score, pair=pair, rho_a=ra, rho_b=rb, eta_s=et,
                                target_fraction=f, budget=B,
                                L2_init_sim=L0_sim, L2_init_theory=L0_th,
                                lambda_selected=lam, lambda_uniform=unif[f][0],
                                gap_sim=sim[(B, f)], gap_gaussian_theory=th(B, f),
                                gap_block_measured_c=blk[(B, f)],
                                gap_rw_sim=res["rw_sim"][f], gap_rw_theory=res["rw_th"][f],
                                ratio_predicted=c_pred[1] / c_pred[0],
                                ratio_measured=c_meas[1] / c_meas[0]))
                res["line_sim"] = {f: np.array([sim[(B, f)] for B in B_SIM]) for f in LINE_TARGETS}
                res["line_blk"] = {f: np.array([blk[(B, f)] for B in B_SIM]) for f in LINE_TARGETS}
                res["hm_sim"] = np.array([[sim[(B, f)] for B in B_HM] for f in F_HM])
                out[(score, pair, ra)] = res
            print(f"  rho_a = {ra}, {pair}: done")
    return dict(res=out, rows=rows)


# =====================================================================
# 3. FIGURES -- plotting only.
# =====================================================================

SCALE = 1e2                                     # gaps are drawn in units of 1e-2
SCORE_NAME = {"nov": "novelty", "res": "residual"}
PAIR_NAME = {"agree": "agreement", "conflict": "conflict"}


def save(fig, name, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fig.savefig(outdir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(outdir / f"{name}.png", dpi=160, bbox_inches="tight")
    print(f"  wrote {outdir / name}.{{pdf,png}}")
    plt.close(fig)


def _scale_note(ax, fs=12, ha="left"):
    """Scale factor at the top of the y axis; ha="center" sits it right above the spine."""
    ax.text(0.0, 1.02, r"$\times 10^{-2}$", transform=ax.transAxes,
            fontsize=fs, ha=ha, va="bottom")


def _budget_axis(ax):
    ax.set_xscale("log")
    ax.set_xlim(1.25, 0.017)                    # inverted, as in panel 3c
    ax.set_xticks([1, 0.3, 0.1, 0.03])
    ax.set_xticklabels(["1", "0.3", "0.1", "0.03"])
    ax.minorticks_off()


def _gap_panel(ax, res, score, pair, f, pal, rw_sim=True):
    for ra, col in zip(rho_as_dial, pal):
        r = res[(score, pair, ra)]
        ax.plot(B_LINE, SCALE * r["line_th"][f], color=col, lw=2.2)
        ax.plot(B_SIM, SCALE * r["line_sim"][f], "o", ms=5, color=col, mec="none")
        ax.axhline(SCALE * r["rw_th"][f], color=col, ls="--", lw=1.1, alpha=0.8)
        if rw_sim:
            ax.plot([1.0], [SCALE * r["rw_sim"][f]], "D", ms=5, mfc="white", mec=col, mew=1.3,
                    clip_on=False, zorder=4)
    ax.axhline(0.0, color="0.45", lw=1.0)
    _budget_axis(ax)


def _legend_handles(pal):
    h = [mlines.Line2D([], [], color=c, lw=2.2, label=rf"$\rho_a = {ra}$")
         for ra, c in zip(rho_as_dial, pal)]
    h += [mlines.Line2D([], [], color="0.3", lw=2.2, label="selection, Gaussian fit"),
          mlines.Line2D([], [], color="0.3", ls="none", marker="o", ms=5, label="selection, simulation"),
          mlines.Line2D([], [], color="0.3", ls="--", lw=1.1, label="reweighting, theory"),
          mlines.Line2D([], [], color="0.3", ls="none", marker="D", ms=5, mfc="white",
                        mew=1.3, label="reweighting, simulation")]
    return h


def fig_lines(res, score):
    """Rows: task pair. Columns: target task-2 loss. One line per rho_a."""
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    pal = sns.color_palette("crest", len(rho_as_dial))
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharex=True, sharey="row")
    for i, pair in enumerate(pairs):
        for j, f in enumerate(TARGETS):
            ax = axes[i, j]
            _gap_panel(ax, res, score, pair, f, pal)
            if i == 0:
                ax.set_title(rf"target $\mathcal{{L}}_2$ = {100 * f:.0f}% of initial", pad=22)
            if i == 1:
                ax.set_xlabel(r"budget $B$   (stronger selection $\rightarrow$)")
        axes[i, 0].set_ylabel(rf"retention gap  $G$   ({PAIR_NAME[pair]}, $\rho_b={pairs[pair]}$)")
        _scale_note(axes[i, 0])
    fig.legend(handles=_legend_handles(pal), frameon=False, fontsize=10, ncol=8,
               loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.4)
    fig.suptitle(f"{SCORE_NAME[score].capitalize()} score: retention gap at a fixed task-2 loss",
                 y=1.045, fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return fig


def fig_heatmap(res, score, pair):
    """Rows: Gaussian-fit theory, simulation, theory - simulation. Columns: rho_a."""
    plt.rcParams.update({"font.size": 11, "axes.spines.top": True, "axes.spines.right": True})
    n = len(rho_as_dial)
    fig, axes = plt.subplots(3, n, figsize=(3.5 * n + 1.2, 9.0), sharex=True, sharey=True)
    R = [res[(score, pair, ra)] for ra in rho_as_dial]
    vmax = SCALE * max(max(np.abs(r["hm_th"]).max(), np.abs(r["hm_sim"]).max()) for r in R)
    emax = SCALE * max(np.abs(r["hm_th"] - r["hm_sim"]).max() for r in R)
    for j, (ra, r) in enumerate(zip(rho_as_dial, R)):
        for i, (Z, vm) in enumerate(((r["hm_th"], vmax), (r["hm_sim"], vmax),
                                     (r["hm_th"] - r["hm_sim"], emax))):
            ax = axes[i, j]
            im = ax.pcolormesh(B_HM, 100 * F_HM, SCALE * Z, cmap="RdBu" if i < 2 else "PuOr",
                               vmin=-vm, vmax=vm, shading="nearest", rasterized=True)
            if i < 2:
                k = np.unravel_index(np.argmax(np.abs(Z)), Z.shape)
                ax.plot(B_HM[k[1]], 100 * F_HM[k[0]], "k+", ms=9, mew=1.6)
            for f in TARGETS:
                ax.axhline(100 * f, color="0.25", lw=0.6, ls=":")
            ax.set_xscale("log")
            ax.set_xlim(0.98, 0.02)
            ax.set_xticks([0.9, 0.3, 0.1, 0.03])
            ax.set_xticklabels(["0.9", "0.3", "0.1", "0.03"])
            ax.minorticks_off()
            if j == n - 1:
                cb = fig.colorbar(im, ax=axes[i, :], pad=0.015, shrink=0.82, aspect=18)
                cb.ax.set_title(r"$\times 10^{-2}$", fontsize=9, pad=4, loc="left")
                cb.set_label(("retention gap $G$", "retention gap $G$",
                              "theory $-$ simulation")[i], fontsize=10)
        axes[0, j].set_title(rf"$\rho_a = {ra}$   ($\eta_s = {r['et']:.2f}$)")
        axes[2, j].set_xlabel(r"budget $B$")
    for i, lab in enumerate(("Gaussian fit", "simulation", "difference")):
        axes[i, 0].set_ylabel(lab + "\n" + r"target $\mathcal{L}_2$ (% of initial)")
    fig.suptitle(f"{SCORE_NAME[score].capitalize()} selection, {PAIR_NAME[pair]} "
                 rf"($\rho_b = {pairs[pair]}$): retention gap over budget and target loss"
                 "   (+ = largest |G|)", x=0.45, y=0.94, fontsize=12)
    return fig


def fig_main(res):
    """Candidate replacement for panel 3c: one target, one task pair, novelty."""
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    pal = sns.color_palette("crest", len(rho_as_dial))
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    _main_panel(ax, res, pal)
    fig.tight_layout()
    return fig


def _main_panel(ax, res, pal):
    _gap_panel(ax, res, "nov", MAIN_PAIR, MAIN_TARGET, pal, rw_sim=False)
    ax.set_xlabel(r"retained fraction $B$")
    ax.set_ylabel(r"retention gap $G$")
    _scale_note(ax, ha="center")
    h = [mlines.Line2D([], [], color=c, lw=2.2, label=rf"$\rho_a = {ra}$")
         for ra, c in zip(rho_as_dial, pal)]
    ax.legend(handles=h, frameon=False, fontsize=10, loc="upper left")
    ax.text(0.03, 0.65, "dashed: reweighting", transform=ax.transAxes, fontsize=9, color="0.35")


def fig_assembled(res, data3):
    """fig3_gaussian with panel c replaced by the G-vs-B panel.

    Panels a and b are drawn by fig3_selection_gaussian.make_figure() itself, so
    they cannot drift from that script; only their scale factor moves from the
    y label to the top of the axis, to match panel c."""
    fig = fig3g.make_figure(data3)
    a, b, c = fig.axes
    for ax in (a, b):
        ax.set_ylabel(r"retention gap  $G$")
        _scale_note(ax, ha="center")
    c.clear()
    _main_panel(c, res, sns.color_palette("crest", len(rho_as_dial)))
    fig.tight_layout()
    return fig


def save_assembled(fig, name, dirs):
    """fig3's own save convention: no tight bbox, png at dpi = 160."""
    for dd in dirs:
        Path(dd).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(dd) / f"{name}.pdf")
        fig.savefig(Path(dd) / f"{name}.png", dpi=160)
        print(f"  wrote {Path(dd) / name}.{{pdf,png}}")
    plt.close(fig)


def write_main_caption(res, outdir):
    rb = pairs[MAIN_PAIR]
    R = {ra: res[("nov", MAIN_PAIR, ra)] for ra in rho_as_dial}
    k03 = int(np.argmin(np.abs(B_SIM - 0.3)))
    vals = "; ".join(
        f"rho_a = {ra}: selection {SCALE * R[ra]['line_sim'][MAIN_TARGET][k03]:.2f} at B = 0.3 and "
        f"{SCALE * R[ra]['line_sim'][MAIN_TARGET][-1]:.2f} at B = {B_SIM[-1]:g}, "
        f"reweighting (theory) {SCALE * R[ra]['rw_th'][MAIN_TARGET]:.2f}" for ra in rho_as_dial)
    lines = [
        "fig3c_G_main_candidate.{pdf,png} -- panel c of fig3_gaussian_GvsB on its own (the "
        "assembled fig3_gaussian is not touched).",
        f"Retention gap G against retained fraction B for novelty-based hard selection, at fixed "
        f"readout similarity rho_b = {rb} and feature similarities rho_a = "
        f"{', '.join(str(r) for r in rho_as_dial)}. Stronger selection (smaller B) is toward the "
        f"right. G is evaluated at a fixed target task-2 loss L2* = L2(W1)/9, one ninth of the "
        f"initial task-2 loss, which is the loss uniform sampling reaches at gain p_unif = 2/3 "
        f"(the operating point of Fig. 2e-f). At every budget the scored method's regularization "
        f"strength is adjusted separately so that its task-2 loss equals L2*, and G = "
        f"L1(uniform) - L1(method) at that common loss; positive G means the method forgets less.",
        "Solid lines: full block equations with the Gaussian hard-selection covariance "
        "C = I + 2 beta_G M, beta_G = phi(z_B) / (B sqrt(2 tr M^2)), no calibration. Filled "
        "circles: simulation with the empirical second moment of the top-B fraction of the latent "
        "pool, regularization found by root-finding. Dashed horizontals: score-proportional "
        "reweighting, C = I + 2M/tr(M), which uses the whole pool and so does not depend on B.",
        f"Model as in Fig. 3: Ns = {Ns}, d = {d}, Ny = {Ny}, one map draw (seed {SEED_MAPS}), one "
        f"latent pool of {N_POOL} (seed {SEED_POOL}); not a seed average. Simulation targets use "
        f"the realized initial loss ||E||_F^2 / Ny, theory uses alpha eta_s + 1 - alpha.",
        f"G (x 1e-2), selection values from simulation: {vals}.",
    ]
    p = Path(outdir) / "fig3c_G_main_candidate_caption.txt"
    p.write_text("\n".join(lines) + "\n")
    print(f"  wrote {p}")


def save_numeric(data, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    with (outdir / "gap_vs_budget.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(data["rows"][0]))
        w.writeheader()
        w.writerows(data["rows"])
    arrays = dict(B_LINE=B_LINE, B_SIM=B_SIM, B_HM=B_HM, F_HM=F_HM, TARGETS=np.array(TARGETS))
    for (score, pair, ra), r in data["res"].items():
        key = f"{score}_{pair}_{ra}"
        arrays[f"{key}_hm_theory"], arrays[f"{key}_hm_sim"] = r["hm_th"], r["hm_sim"]
        for f in LINE_TARGETS:
            arrays[f"{key}_f{f:.4f}_line_theory"] = r["line_th"][f]
            arrays[f"{key}_f{f:.4f}_sim"] = r["line_sim"][f]
    np.savez_compressed(outdir / "curve_data.npz", **arrays)
    meta = dict(Ns=Ns, d=d, Ny=Ny, N_POOL=N_POOL, SEED_MAPS=SEED_MAPS, SEED_POOL=SEED_POOL,
                pairs=pairs, rho_as=rho_as_dial, targets=list(TARGETS),
                target_definition="fraction of the initial task-2 loss L2(W1); simulation uses "
                                  "||E||_F^2 / Ny, theory uses alpha eta_s + 1 - alpha",
                hard_selection_theory="I + 2 beta_G M (Gaussian fit, no tilting, no calibration)",
                main_candidate=dict(pair=MAIN_PAIR, target=MAIN_TARGET),
                replication="one fixed map realization and one latent pool")
    (outdir / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"  wrote numerics to {outdir}")


# =====================================================================
# 4. MAIN
# =====================================================================

if __name__ == "__main__":
    if len(sys.argv) > 1:
        fig_dir = data_dir = Path(sys.argv[1])
    else:
        fig_dir, data_dir = FIG_DIR, DATA_DIR
    print("simulating...")
    data = simulate()
    save_numeric(data, data_dir)
    print("rendering...")
    for score in SCORES:
        save(fig_lines(data["res"], score), f"fig3c_G_vs_B_{SCORE_NAME[score]}", fig_dir)
        for pair in pairs:
            save(fig_heatmap(data["res"], score, pair),
                 f"fig3c_G_heatmap_{SCORE_NAME[score]}_{PAIR_NAME[pair]}", fig_dir)
    save(fig_main(data["res"]), "fig3c_G_main_candidate", fig_dir)
    write_main_caption(data["res"], fig_dir)
    print("assembling fig3_gaussian_GvsB (panels a, b from fig3_selection_gaussian)...")
    dirs = [fig_dir] if len(sys.argv) > 1 else [REPO_ROOT / "figs_paper", FIG_DIR]
    save_assembled(fig_assembled(data["res"], fig3g.simulate()), "fig3_gaussian_GvsB", dirs)
    print("done")
