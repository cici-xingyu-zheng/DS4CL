#!/usr/bin/env python3
"""
Left-edge diagnostics for the matched-eps2 gap figure.

(1) n(u): number of pairs contributing at each u-grid point, per rule and beta
    (a pair drops out where the score run's eps2 overlap with uniform ends).
(2) local slope |d eps1 / d eps2| along uniform's monotone branch, mapped onto
    u (median over pairs, with the 25-75 % band): as u -> 0 the branch turns
    vertical, so a small eps2 mismatch maps to a large eps1 difference and the
    matched gap becomes ill-conditioned.
(3) u_lo: the smallest grid u at which (a) every (rule, beta) has all pairs
    contributing and (b) the median slope has fallen below SLOPE_FACTOR times
    its median over the averaging window u in [0.1, 0.6]. Written to
    results/reweight/gap_edge_u_lo.txt and read by make_fig4.py.

Nothing here changes the averaging window or any reported gap number.

Outputs: results/reweight/gap_edge_diag.csv, results/reweight/gap_edge_u_lo.txt
         working figure figs_all/reweight_gap_edge_diag.{pdf,png}

Usage:
    python scripts_linear_cifar/diagnose_gap_edge.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from src.reweight import BETAS, U_GRID, sweep_branch
from src.plot_utils import COLORS, RULE_LABEL, setup_rcparams
from reweight_common import (load_sweep, run_slice, gap_grid, RULES, U_WINDOW, save_both,
                             branch_slope_on_grid, pick_u_lo, SLOPE_FACTOR)
U_LO_TXT = "results/reweight/gap_edge_u_lo.txt"
DIAG_CSV = "results/reweight/gap_edge_diag.csv"
LS = {1.0: "-", 2.0: "--", 4.0: ":"}


def uniform_slope_on_grid(df, pair):
    """|d eps1 / d eps2| along uniform's branch, interpolated onto U_GRID."""
    return branch_slope_on_grid(sweep_branch(run_slice(df, pair, "reweight", "uniform", 0.0, 1.0, 0)))


def main():
    setup_rcparams()
    df = load_sweep()
    pairs = sorted(df.pair_name.unique(), key=lambda s: int(s.split("_s")[-1]))
    n_pairs = len(pairs)

    # (1) n(u)
    counts = {}
    for beta in BETAS:
        for rule in RULES:
            g = gap_grid(df, pairs, "reweight", rule, beta, 1.0, key="G_rel")
            counts[(beta, rule)] = np.sum(~np.isnan(g), axis=0)

    # (2) slope
    S = np.stack([uniform_slope_on_grid(df, p) for p in pairs])
    med = np.nanmedian(S, axis=0)
    q25 = np.nanpercentile(S, 25, axis=0)
    q75 = np.nanpercentile(S, 75, axis=0)
    # (3) u_lo (shared rule, reweight_common.pick_u_lo)
    u_lo, med_win = pick_u_lo(list(counts.values()), med, n_pairs)

    # ---- console + csv ----
    tab = pd.DataFrame({"u": U_GRID, "slope_median": med, "slope_q25": q25, "slope_q75": q75})
    for (beta, rule), c in counts.items():
        tab[f"n_{rule}_beta{beta:g}"] = c
    os.makedirs(os.path.dirname(DIAG_CSV), exist_ok=True)
    tab.to_csv(DIAG_CSV, index=False)
    print(f"  wrote {DIAG_CSV}")
    print(f"u_lo = {u_lo:.3f}  (first grid u from which all (rule, beta) have n = {n_pairs} and "
          f"median |d eps1/d eps2| <= {SLOPE_FACTOR:g} x its window median {med_win:.3g}, through u = {U_WINDOW[1]})")
    print(f"{'u':>6s} {'slope_med':>10s} " + " ".join(f"{'n_' + r[:3] + '_b' + f'{b:g}':>9s}" for (b, r) in counts))
    for i in range(0, 13):
        print(f"{U_GRID[i]:6.3f} {med[i]:10.3g} " + " ".join(f"{c[i]:9d}" for c in counts.values())
              + ("   <- u_lo" if np.isclose(U_GRID[i], u_lo) else ""))
    open(U_LO_TXT, "w").write(f"{u_lo:.6f}\n")
    print(f"  wrote {U_LO_TXT}")

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0))
    ax = axes[0]
    for (beta, rule), c in counts.items():
        ax.plot(U_GRID, c, color=COLORS[rule], ls=LS[beta], lw=1.6)
    ax.axhline(n_pairs, color="black", lw=0.7, alpha=0.5)
    ax.axvline(u_lo, color="black", lw=0.9, ls="-.")
    ax.axvspan(0, u_lo, color="black", alpha=0.06, zorder=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n_pairs + 3)
    ax.set_xlabel(r"$u$")
    ax.set_ylabel(r"$n(u)$: pairs contributing")
    ax.set_title("(1) pairs inside the $\\epsilon_2$ overlap", fontsize=10)
    ax.set_box_aspect(1)
    handles = [Line2D([], [], color=COLORS[r], lw=1.6, label=RULE_LABEL[r]) for r in RULES]
    handles += [Line2D([], [], color="0.3", ls=LS[b], lw=1.6, label=f"$\\beta$ = {b:g}") for b in BETAS]
    handles.append(Line2D([], [], color="black", ls="-.", lw=0.9, label=f"$u_{{lo}}$ = {u_lo:.3f}"))
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False, ncol=2)

    ax = axes[1]
    ax.plot(U_GRID, med, color="black", lw=1.8, label="median over pairs")
    ax.fill_between(U_GRID, q25, q75, color="black", alpha=0.15, lw=0, label="25-75 %")
    ax.axhline(med_win, color=COLORS["uniform"], lw=1.0, ls="--", label=f"window median = {med_win:.2f}")
    ax.axhline(SLOPE_FACTOR * med_win, color=COLORS["uniform"], lw=1.0, ls=":",
               label=f"{SLOPE_FACTOR:g} x window median")
    ax.axvline(u_lo, color="black", lw=0.9, ls="-.")
    ax.axvspan(0, u_lo, color="black", alpha=0.06, zorder=0)
    ax.axvspan(*U_WINDOW, color="black", alpha=0.03, zorder=0)
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"$u$")
    ax.set_ylabel(r"$|d\epsilon_1/d\epsilon_2|$ along uniform's branch")
    ax.set_title("(2) conditioning of the $\\epsilon_2$ matching", fontsize=10)
    ax.set_box_aspect(1)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")

    fig.suptitle(f"Left-edge diagnostics of the matched-$\\epsilon_2$ gap, {n_pairs} random pairs; "
                 f"shaded: $u < u_{{lo}}$", fontsize=10.5, y=1.0)
    fig.tight_layout()
    save_both(fig, "reweight_gap_edge_diag")


if __name__ == "__main__":
    main()
