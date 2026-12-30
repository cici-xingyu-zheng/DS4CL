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

Usage:
    python scripts_linear_cifar/diagnose_gap_edge.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from src.reweight import BETAS, U_GRID, sweep_branch
from src.plot_utils import setup_rcparams
from reweight_common import load_sweep, run_slice, gap_grid, RULES, U_WINDOW, branch_slope_on_grid, pick_u_lo, SLOPE_FACTOR
U_LO_TXT = "results/reweight/gap_edge_u_lo.txt"
DIAG_CSV = "results/reweight/gap_edge_diag.csv"


def uniform_slope_on_grid(df, pair):
    """|d eps1 / d eps2| along uniform's branch, interpolated onto U_GRID."""
    return branch_slope_on_grid(sweep_branch(run_slice(df, pair, "reweight", "uniform", 0.0, 1.0, 0)))


def reweight_edge(df, pairs):
    """Steps (1)-(3) for a reweighting sweep: (counts, slope median, q25, q75, u_lo, window median)."""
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
    u_lo, med_win = pick_u_lo(list(counts.values()), med, len(pairs))
    return counts, med, q25, q75, u_lo, med_win


def main():
    setup_rcparams()
    df = load_sweep()
    pairs = sorted(df.pair_name.unique(), key=lambda s: int(s.split("_s")[-1]))
    n_pairs = len(pairs)
    counts, med, q25, q75, u_lo, med_win = reweight_edge(df, pairs)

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



if __name__ == "__main__":
    main()
