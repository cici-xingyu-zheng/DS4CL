#!/usr/bin/env python3
"""
Where the five-task uniform-reference settings sit on the ORIGINAL two-task
experiment (Fig. 4), in Fig. 4b's own conventions.

Inputs: results/reweight/lambda_sweep.csv (the Fig. 4 sweep, 50 pairs),
        results/reweight/gap_edge_u_lo.txt (Fig. 4b's u_lo),
        configs/five_task_cifar.json, results/five_task_cifar/meta.json.

For every pair the uniform run's monotone branch gives Fig. 4b's normalisation
    u = (eps2 - eps2_min) / (eps2_max - eps2_min)
(src.reweight.matched_gap: eps2_max = W1, eps2_min = best task-2 test fit on the
branch). Each setting lambda = ratio * lambda_0, lambda_0 = 1e-2 tr(X2^T X2)/D =
the fixed lambda of Fig. 4c, is located at the uniform run's eps2 at that ratio.
Fig. 4b's reliable matched range is u in [max(0.15, u_lo), U_WINDOW[1]] =
[0.15, 0.6] (make_fig4.fig4b window; u_lo from diagnose_gap_edge.py).

Panel a: u(lambda) for the 50 pairs, the reliable band, the Fig. 4c value and
the settings. Panel b: Fig. 4b's reweighting curves (beta = 1, mean +- 95% CI over
pairs, computed with the same gap_grid / mean_band code as make_fig4.fig4b) with
the per-pair u range of each setting marked.

Writes figs_all/5tasks_cifar_settings_fig4b.{pdf,png} + _caption.tex,
results/five_task_cifar/settings_u.csv and settings_check.txt.

Usage (repo root):  python scripts_linear_cifar/plot_5task_cifar_settings.py
"""

import json
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_REPO)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.reweight import U_GRID, sweep_branch
from src.plot_utils import COLORS, RULE_LABEL
from reweight_common import load_sweep, run_slice, gap_grid, mean_band, U_WINDOW, save_both

CFG = json.load(open("configs/five_task_cifar.json"))
META = json.load(open("results/five_task_cifar/meta.json"))
U_LO = float(open("results/reweight/gap_edge_u_lo.txt").read().strip())
WIN = (max(0.15, U_LO), U_WINDOW[1])          # make_fig4.fig4b reporting window
OUT = "results/five_task_cifar"
MULT = CFG["lambda_ref_multiplier"]           # 1e-2: lambda_0 = MULT tr(X2^T X2)/D
MAIN = list(CFG["plot_reference_ratios_log10"])
ALL = list(CFG["reference_ratios_log10"])
_NPZ = np.load(os.path.join("results", "five_task_cifar", "losses.npz"))
LREF, REF_NPZ = _NPZ["L_unif_ref"], _NPZ["ref_log10"]
SEQ_INDEX = {str(n): i for i, n in enumerate(_NPZ["seqs"])}
MK = dict(zip(MAIN, ["o", "s", "^", "D"]))
STYLE = {"font.size": 10, "axes.labelsize": 10.5, "axes.titlesize": 10.5,
         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9,
         "axes.spines.top": False, "axes.spines.right": False,
         "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
         "mathtext.fontset": "dejavusans"}


def c_of(rl):
    return 10.0 ** rl * MULT


def c_txt(rl):
    c = c_of(rl)
    return "%g" % float("%.3g" % c)


def per_pair_u(df, pairs, ratios_log10):
    rows, curves = [], {}
    for p in pairs:
        s = run_slice(df, p, "reweight", "uniform", 0.0, 1.0, 0)
        lam_b, _, e2_b = sweep_branch(s)
        mn, mx = e2_b.min(), e2_b.max()
        fin = s[np.isfinite(s.lam_ratio) & (s.lam_ratio > 0)].sort_values("lam_ratio")
        onb = np.array([np.any(np.isclose(lam_b, l, rtol=1e-12)) for l in fin.lam])
        curves[p] = (fin.lam_ratio.to_numpy(), (fin.eps2.to_numpy() - mn) / (mx - mn), onb)
        lam0 = float(fin.lam_ref.iloc[0])
        si = SEQ_INDEX[p]
        for rl in ratios_log10:
            h = fin[np.isclose(np.log10(fin.lam_ratio), rl, atol=1e-9)]
            k = np.where(np.isclose(REF_NPZ, rl, atol=1e-9))[0]
            e2_5 = float(LREF[si, k[0], 1, 1]) if len(k) else np.nan   # five-task stage-2 uniform
            if len(h) == 1:                       # on the Fig. 4 grid: use the Fig. 4 CSV
                e2, src = float(h.eps2.iloc[0]), "fig4_csv"
                onb = bool(np.any(np.isclose(lam_b, float(h.lam.iloc[0]), rtol=1e-12)))
            else:                                 # off-grid (e.g. 50 tr/D): the identical model,
                assert len(k) == 1, (p, rl)       # run directly in the five-task code at stage 2
                e2, src = e2_5, "five_task_stage2"
                lo = fin[fin.lam_ratio < 10.0 ** rl].iloc[-1]
                hi = fin[fin.lam_ratio > 10.0 ** rl].iloc[0]
                onb = bool(np.any(np.isclose(lam_b, lo.lam, rtol=1e-12)) and
                           np.any(np.isclose(lam_b, hi.lam, rtol=1e-12)) and lo.eps2 <= e2 <= hi.eps2)
            u = (e2 - mn) / (mx - mn)
            rows.append(dict(pair=p, ratio_log10=rl, multiple_of_fig4c=10.0 ** rl,
                             c_tr_over_D=c_of(rl), lam_abs=10.0 ** rl * lam0, lam_fig4c=lam0,
                             eps2=e2, eps2_min=mn, eps2_max=mx, u=u, pct_reduction=100.0 * (1.0 - u),
                             eps2_source=src, eps2_fig4_vs_fivetask_rel=(abs(e2 - e2_5) / e2 if src == "fig4_csv"
                                                                        and np.isfinite(e2_5) else np.nan),
                             on_branch=onb, in_window=bool(WIN[0] <= u <= WIN[1]),
                             below_window=bool(u < WIN[0]), above_window=bool(u > WIN[1])))
    return pd.DataFrame(rows), curves


def main():
    df = load_sweep()
    pairs = sorted(df.pair_name.unique(), key=lambda s: int(s.split("_s")[-1]))
    U, curves = per_pair_u(df, pairs, [0.0] + ALL)
    U.to_csv(os.path.join(OUT, "settings_u.csv"), index=False)
    grids = {r: gap_grid(df, pairs, "reweight", r, 1.0, 1.0, key="G_rel") for r in ("novelty", "residual")}
    band = {r: mean_band(g, "ci95") for r, g in grids.items()}

    # ---- checks / table ----
    lam_ref5 = np.array(META["lam_ref"])
    lam_ref4 = (df.drop_duplicates("pair_name").assign(i=lambda d: d.pair_name.str.split("_s").str[-1].astype(int))
                .sort_values("i").lam_ref.to_numpy())
    lines = [
        "Normalisation (five-task vs Fig. 4 two-task):",
        "  both call src.training._adaptive_reg(X2_train_fh, multiplier=1e-2) = 1e-2 * sum_ij X2_ij^2 / D,",
        "  X2 = FULL task-2 TRAIN features (2500 x 768), D = 768, tr(X2^T X2) a plain sum over samples (no 1/N);",
        "  the data term is sum_i w_i ||W x_i - y_i||^2 with weights of mean 1 (no 1/N) in both codes;",
        "  the task-1 head uses X1: 1e-3 tr(X1^T X1)/D in both (stage 2 reproduces lambda_sweep.csv to 6e-8).",
        "  lambda_0 per pair: five-task vs Fig. 4 CSV max rel diff %.1e; range %.1f..%.1f (median %.1f)."
        % (np.max(np.abs(lam_ref5 - lam_ref4) / lam_ref4), lam_ref4.min(), lam_ref4.max(), np.median(lam_ref4)),
        "Fig. 4c fixed lambda = lambda_0 = 1e-2 tr(X2^T X2)/D (lam_ratio = 1).",
        "Fig. 4b reliable matched range: u in [%.2f, %.2f] (u_lo = %.3f, window upper end %.2f)." % (
            WIN[0], WIN[1], U_LO, U_WINDOW[1]), "",
        "u = 0: best uniform task-2 test fit; u = 1: no learning on task 2 (task-1 head).",
        "100 (1 - u) = % of the available task-2 test-loss reduction (task-1 head -> best uniform fit) achieved.",
        "u and 100 (1 - u) describe STAGE 2 (the two-task problem).",
        "eps2 source: Fig. 4 CSV for grid ratios; ratio 5000 (50 tr/D) is off the Fig. 4 grid and uses the identical",
        "  model run in the five-task code (stage-2 uniform at exactly that lambda); on grid ratios the two agree to "
        "%.1e (max rel)." % np.nanmax(U.eps2_fig4_vs_fivetask_rel), "",
        "%-12s %-9s %-8s %-22s %-24s %-9s %-6s %-6s %-9s" % (
            "ratio", "x Fig.4c", "c", "u median [min, max]", "100(1-u) med [min, max]",
            "in range", "below", "above", "on branch")]
    for rl in [0.0] + ALL:
        g = U[np.isclose(U.ratio_log10, rl)]
        lines.append("%-12s %-9.0f %-8s %.3f [%.3f, %.3f]   %5.1f [%5.1f, %5.1f]      %2d/50     %2d     %2d     %2d/50%s" % (
            "10^%.4g" % rl, 10.0 ** rl, c_txt(rl), g.u.median(), g.u.min(), g.u.max(),
            g.pct_reduction.median(), g.pct_reduction.min(), g.pct_reduction.max(),
            g.in_window.sum(), g.below_window.sum(), g.above_window.sum(), g.on_branch.sum(),
            "   <- main figure" if rl in MAIN else ""))
    lines.append("")
    for rl in MAIN:
        g = U[np.isclose(U.ratio_log10, rl)]
        out = g[~g.in_window]
        lines.append("c = %s: pairs outside [%.2f, %.2f]: %s" % (
            c_txt(rl), WIN[0], WIN[1], ", ".join("%s (u = %.3f)" % (r.pair, r.u) for r in out.itertuples()) or "none"))
    lines.append("")
    lines.append("Fig. 4b pairs contributing (n of 50) at grid u inside each setting's per-pair u range:")
    for rl in MAIN:
        g = U[np.isclose(U.ratio_log10, rl)]
        m = (U_GRID >= g.u.min() - 1e-12) & (U_GRID <= g.u.max() + 1e-12)
        ns = {r: int(np.min(band[r][2][m])) for r in band}
        lines.append("  10^%.4g: u grid %s -> min n novelty %d, residual %d" % (
            rl, np.round(U_GRID[m], 3).tolist(), ns["novelty"], ns["residual"]))
    open(os.path.join(OUT, "settings_check.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    # ---- figure ----
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.8))
        a.axhspan(*WIN, color="#2ca02c", alpha=0.10, lw=0)
        for p in pairs:
            r, u, onb = curves[p]
            x = r * MULT
            a.plot(x[onb], u[onb], color="0.6", lw=0.5, alpha=0.6, zorder=1)
        rgrid = np.array(sorted(set(np.round(np.log10(curves[pairs[0]][0]), 6))))
        med = [np.median([np.interp(rv, np.log10(curves[p][0]), curves[p][1]) for p in pairs]) for rv in rgrid]
        a.plot(10.0 ** rgrid * MULT, med, color="k", lw=1.4, zorder=2, label="median over 50 pairs")
        a.axvline(MULT, color="0.3", ls="--", lw=1.0, zorder=2)
        a.text(MULT * 1.25, 0.97, "Fig. 4c\nfixed $\\lambda$", fontsize=8.5, va="top", color="0.3")
        for rl in MAIN:
            g = U[np.isclose(U.ratio_log10, rl)]
            a.errorbar([c_of(rl)], [g.u.median()], yerr=[[g.u.median() - g.u.min()], [g.u.max() - g.u.median()]],
                       fmt=MK[rl], color="k", ms=6, mfc="white", mew=1.3, elinewidth=1.3, capsize=0, zorder=4,
                       label=r"$\lambda = %s\,\mathrm{tr}(X_2^\top X_2)/D$" % c_txt(rl))
        a.set_xscale("log")
        a.set_xlim(MULT * 0.3, 10.0 ** 6 * MULT)
        a.set_ylim(0, 1)
        a.set_xlabel(r"$\lambda$ / $[\mathrm{tr}(X_2^\top X_2)/D]$  (log)")
        a.set_ylabel("uniform's normalized task-2 error $u$\n(Fig. 4b convention)")
        a.set_title("a   Settings on the two-task uniform trade-off", loc="left")
        a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.14, 0.86), fontsize=8.5)

        b.axvspan(0, U_LO, color="black", alpha=0.08, lw=0)
        b.axvspan(*WIN, color="#2ca02c", alpha=0.10, lw=0)
        b.axhline(0, color="k", lw=0.8)
        for r in ("novelty", "residual"):
            mu, hw, _ = band[r]
            b.plot(U_GRID, 100 * mu, color=COLORS[r], lw=1.8, ls=(0, (4, 2)), label=RULE_LABEL[r] + " (reweighting)")
            b.fill_between(U_GRID, 100 * (mu - hw), 100 * (mu + hw), color=COLORS[r], alpha=0.15, lw=0)
        y0, y1 = b.get_ylim()
        span = y1 - y0
        b.set_ylim(y0, y1 + 0.30 * span)
        for k, rl in enumerate(MAIN):
            g = U[np.isclose(U.ratio_log10, rl)]
            yy = y1 + (0.07 + 0.08 * k) * span
            b.plot([g.u.min(), g.u.max()], [yy, yy], color="k", lw=1.3)
            b.plot([g.u.median()], [yy], MK[rl], color="k", ms=6, mfc="white", mew=1.3)
            b.text(g.u.max() + 0.015, yy, c_txt(rl), fontsize=8, va="center")
        b.set_xlim(0, 1)
        b.set_xlabel(r"normalized task-2 error $u$")
        b.set_ylabel(r"Fig. 4b $G_\mathrm{rel}$ (%)")
        b.set_title("b   Settings on Fig. 4b (two tasks)", loc="left")
        b.legend(frameon=False, loc="lower right", fontsize=8.5)
        fig.tight_layout(w_pad=2.0)
        save_both(fig, "5tasks_cifar_settings_fig4b")

    rng = {rl: U[np.isclose(U.ratio_log10, rl)].u for rl in MAIN}
    g0 = U[np.isclose(U.ratio_log10, 0.0)].u
    txt = (
        r"Placement of the five-task uniform-reference settings on the original two-task experiment (Fig. 4). "
        r"All $\lambda$ use the normalisation of Fig. 4, $\lambda = c\,\mathrm{tr}(X_2^\top X_2)/D$ with $X_2$ the full "
        r"task-2 training features of each pair and no division by the sample count; the fixed value of Fig. 4c is "
        r"$c = 0.01$. The settings are $c = " + ", ".join(c_txt(rl) for rl in MAIN) + r"$, i.e. " +
        ", ".join("%.0f" % (10.0 ** rl) for rl in MAIN) + r" times the Fig. 4c value. "
        r"(a) Uniform's normalised task-2 test error $u = (\epsilon_2 - \epsilon_2^{\min})/(\epsilon_2^{\max} - "
        r"\epsilon_2^{\min})$, exactly as on the horizontal axis of Fig. 4b (endpoints from each pair's uniform "
        r"monotone branch: $u = 0$ best task-2 test fit, $u = 1$ the task-1 head), along the $\lambda$ sweep of the "
        r"two-task experiment; grey: the 50 task pairs (monotone branch only), black: median. Markers: median and "
        r"min--max over pairs of $u$ at each setting. Green band: the reliable matched-loss range of Fig. 4b, "
        r"$u \in [%.2f, %.2f]$ (left edge from the edge diagnostic, right edge the end of the Fig. 4b averaging "
        r"window). The Fig. 4c fixed $\lambda$ sits at $u = %.3f$ (median; max $%.3f$) on the non-monotone side of "
        r"the task-2 test loss, outside the range where matched-loss comparisons are defined. "
        % (WIN[0], WIN[1], g0.median(), g0.max()) +
        r"(b) The Fig. 4b reweighting curves ($\beta = 1$; relative task-1 gap at matched task-2 error, mean and "
        r"95\% confidence band over the 50 pairs; grey: $u < u_{\mathrm{lo}}$) with the per-pair $u$ range of each "
        r"setting (bars, labelled by $c$). Medians and ranges: " +
        "; ".join(r"$c = %s$: $%.2f$ [$%.2f$, $%.2f$], %d of 50 pairs inside the reliable range"
                  % (c_txt(rl), v.median(), v.min(), v.max(), int(((v >= WIN[0]) & (v <= WIN[1])).sum()))
                  for rl, v in rng.items()) + "."
    )
    open("figs_all/5tasks_cifar_settings_fig4b_caption.tex", "w").write(txt + "\n")
    print("  wrote figs_all/5tasks_cifar_settings_fig4b_caption.tex")


if __name__ == "__main__":
    main()
