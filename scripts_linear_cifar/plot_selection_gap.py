#!/usr/bin/env python3
"""
Matched-eps2 gap for HARD selection, B in {0.7, 0.5, 0.3} (reads results/reweight/selection_sweep.csv from
run_selection_sweep.py).

Per (pair, B, rule): reference = uniform-at-B with seed = pair index; score run
= top-k by percentile rank; standard machinery (monotone-branch trim, overlap
with the 1e-9 tolerance, uniform's eps1 interpolated at the score run's eps2,
u from uniform-at-B's branch anchors, 41-point grid).

Edge diagnostic per B (n(u) per rule, median |d eps1/d eps2| of uniform-at-B's
branch) with the same u_lo rule as diagnose_gap_edge.py.

Also printed: headline G_rel at u in {0.1, 0.3, 0.6}; the
[max(0.15, u_lo), 0.6] window mean; the seed-sensitivity check (5 pairs,
B = 0.3, uniform-at-B seeds {pair index, 1000, 2000, 3000}); and the
soft-vs-hard table of window means (beta in {1, 2, 4} from lambda_sweep.csv
next to B in {70, 50, 30} %).

Outputs: results/reweight/selection_gap_edge.csv, selection_gap_u_lo.txt (read by
         make_fig4.py), selection_seed_sensitivity.csv, soft_vs_hard_window_means.csv.
Also the helper module for make_fig4.py (pair_index, sel_grid).

Usage:
    python scripts_linear_cifar/plot_selection_gap.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from src.reweight import BETAS, U_GRID, sweep_branch, matched_gap, gap_on_grid
from reweight_common import load_sweep, run_slice, gap_grid, mean_sem, window_scalar, branch_slope_on_grid, pick_u_lo, SLOPE_FACTOR, RULES, U_WINDOW
import argparse

SEL_CSV = "results/reweight/selection_sweep.csv"
RW_CSV = "results/reweight/lambda_sweep.csv"
RW_U_LO_TXT = "results/reweight/gap_edge_u_lo.txt"
BUDGETS = [0.7, 0.5, 0.3]
SENS_BUDGET = 0.3
SENS_SEEDS = [1000, 2000, 3000]
OUT_DIR = "results/reweight"


def pair_index(p):
    return int(p.split("_s")[-1])


def sel_gap(df, p, B, rule, ref_seed):
    ref = sweep_branch(run_slice(df, p, "budget", "uniform", 0.0, B, ref_seed))
    run = sweep_branch(run_slice(df, p, "budget", rule, 0.0, B, 0))
    return matched_gap(ref, run)


def sel_grid(df, pairs, B, rule, key="G_rel"):
    return np.stack([gap_on_grid(sel_gap(df, p, B, rule, pair_index(p)), key) for p in pairs])


def budget_edge(df, pairs, B):
    """Edge diagnostic at one budget: ({rule: gap grid}, {rule: n(u)}, (slope
    median, q25, q75), u_lo, window median slope)."""
    grids = {rule: sel_grid(df, pairs, B, rule) for rule in RULES}
    counts = {rule: np.sum(~np.isnan(grids[rule]), axis=0) for rule in RULES}
    S = np.stack([branch_slope_on_grid(sweep_branch(
        run_slice(df, p, "budget", "uniform", 0.0, B, pair_index(p)))) for p in pairs])
    slopes = (np.nanmedian(S, axis=0), np.nanpercentile(S, 25, axis=0), np.nanpercentile(S, 75, axis=0))
    u_lo, med_win = pick_u_lo([counts[r] for r in RULES], slopes[0], len(pairs))
    return grids, counts, slopes, u_lo, med_win


def scalar_stats(grid, lo, hi):
    sc = window_scalar(grid, lo, hi)
    k = int(np.sum(~np.isnan(sc)))
    return float(np.nanmean(sc)), float(np.nanstd(sc, ddof=1) / np.sqrt(k)), k


def main():
    argparse.ArgumentParser(description=__doc__.splitlines()[1]).parse_args()
    df = load_sweep(SEL_CSV)
    pairs = sorted(df.pair_name.unique(), key=pair_index)
    n_pairs = len(pairs)
    os.makedirs(OUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # gaps, counts, slopes, u_lo per B
    # ------------------------------------------------------------------
    grids, counts, slopes, u_lo, med_win = {}, {}, {}, {}, {}
    for B in BUDGETS:
        g, c, slopes[B], u_lo[B], med_win[B] = budget_edge(df, pairs, B)
        for rule in RULES:
            grids[(B, rule)], counts[(B, rule)] = g[rule], c[rule]

    tab = pd.DataFrame({"u": U_GRID})
    for B in BUDGETS:
        tab[f"slope_median_B{B:g}"] = slopes[B][0]
        for rule in RULES:
            tab[f"n_{rule}_B{B:g}"] = counts[(B, rule)]
    tab.to_csv(os.path.join(OUT_DIR, "selection_gap_edge.csv"), index=False)
    with open(os.path.join(OUT_DIR, "selection_gap_u_lo.txt"), "w") as fh:
        for B in BUDGETS:
            fh.write(f"{B:g} {u_lo[B]:.6f}\n")

    print("== edge diagnostic per B (u_lo rule: all pairs contribute and median |d eps1/d eps2| "
          f"<= {SLOPE_FACTOR:g} x window median, through u = {U_WINDOW[1]}) ==")
    for B in BUDGETS:
        print(f"B = {B:g}: u_lo = {u_lo[B]:.3f}, window median slope = {med_win[B]:.3g}")
        print(f"  {'u':>6s} {'slope':>8s} {'n_nov':>6s} {'n_res':>6s}")
        for i in range(0, 11):
            print(f"  {U_GRID[i]:6.3f} {slopes[B][0][i]:8.3g} {counts[(B, 'novelty')][i]:6d} "
                  f"{counts[(B, 'residual')][i]:6d}" + ("   <- u_lo" if np.isclose(U_GRID[i], u_lo[B]) else ""))

    # ------------------------------------------------------------------
    # headline numbers
    # ------------------------------------------------------------------
    print("\n== G_rel, hard selection vs uniform-at-B (mean +- SEM over pairs) ==")
    head = {}
    for B in BUDGETS:
        lo = max(0.15, u_lo[B])
        for rule in RULES:
            g = grids[(B, rule)]
            mu, sem, n = mean_sem(g)
            parts = []
            for u in (0.1, 0.3, 0.6):
                i = int(np.argmin(np.abs(U_GRID - u)))
                parts.append(f"u={u}: {mu[i]:+.4f} +- {sem[i]:.4f} (n={n[i]})")
            m, s, k = scalar_stats(g, lo, U_WINDOW[1])
            head[(B, rule)] = (m, s, k, lo)
            print(f"  B = {B:g} {rule:9s}: " + " | ".join(parts) + f" | mean [{lo:.2f},{U_WINDOW[1]}]: {m:+.4f} +- {s:.4f} (n={k})")

    # ------------------------------------------------------------------
    # seed sensitivity (5 pairs, B = 0.3, uniform-at-B seeds pair index + SENS_SEEDS)
    # ------------------------------------------------------------------
    print(f"\n== seed sensitivity: uniform-at-B reference at B = {SENS_BUDGET:g}, G_rel at u = 0.3 ==")
    i3 = int(np.argmin(np.abs(U_GRID - 0.3)))
    sens_pairs = [p for p in pairs if (df[(df.pair_name == p) & (df.seed == SENS_SEEDS[0])].shape[0] > 0)]
    rows = []
    for rule in RULES:
        vals_all = []
        print(f"  {rule}:")
        print(f"    {'pair':14s} " + " ".join(f"{'seed=' + str(s):>10s}" for s in ["pair"] + SENS_SEEDS)
              + f" {'mean':>9s} {'SD':>8s}")
        for p in sens_pairs:
            seeds = [pair_index(p)] + SENS_SEEDS
            vals = [gap_on_grid(sel_gap(df, p, SENS_BUDGET, rule, s))[i3] for s in seeds]
            vals_all.append(vals)
            print(f"    {p:14s} " + " ".join(f"{v:+10.4f}" for v in vals)
                  + f" {np.nanmean(vals):+9.4f} {np.nanstd(vals, ddof=1):8.4f}")
            for s, v in zip(seeds, vals):
                rows.append(dict(pair_name=p, rule=rule, budget=SENS_BUDGET, ref_seed=s, G_rel_u03=v))
        vals_all = np.array(vals_all)
        within = np.sqrt(np.nanmean(np.nanvar(vals_all, axis=1, ddof=1)))
        g = grids[(SENS_BUDGET, rule)]
        across_sd = float(np.nanstd(g[:, i3], ddof=1))
        across_sem = across_sd / np.sqrt(np.sum(~np.isnan(g[:, i3])))
        print(f"    RMS within-pair SD over seeds = {within:.4f}; across-pair SD at u=0.3 = {across_sd:.4f}, "
              f"SEM = {across_sem:.4f}; seed noise / pair spread = {within / across_sd:.2f}")
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, "selection_seed_sensitivity.csv"), index=False)

    # ------------------------------------------------------------------
    # soft-vs-hard table
    # ------------------------------------------------------------------
    rw = load_sweep(RW_CSV)
    rw_pairs = sorted(rw.pair_name.unique(), key=pair_index)
    rw_u_lo = float(open(RW_U_LO_TXT).read().strip()) if os.path.exists(RW_U_LO_TXT) else U_WINDOW[0]
    rw_lo = max(0.15, rw_u_lo)
    print(f"\n== soft (beta) vs hard (B) window means of G_rel, mean +- SEM over {n_pairs} pairs ==")
    print(f"   soft window [{rw_lo:.2f}, {U_WINDOW[1]}] (u_lo = {rw_u_lo:.3f}); hard window [max(0.15, u_lo_B), {U_WINDOW[1]}]")
    print(f"   {'condition':16s} {'window':12s} {'novelty':>18s} {'residual':>18s}")
    trows = []
    for beta in BETAS:
        cells = []
        for rule in RULES:
            g = gap_grid(rw, rw_pairs, "reweight", rule, beta, 1.0, key="G_rel")
            m, s, k = scalar_stats(g, rw_lo, U_WINDOW[1])
            cells.append((m, s))
            trows.append(dict(kind="soft", level=beta, rule=rule, window_lo=rw_lo, window_hi=U_WINDOW[1], mean=m, sem=s, n=k))
        print(f"   {'reweight beta=' + f'{beta:g}':16s} [{rw_lo:.2f}, {U_WINDOW[1]}]  "
              + "  ".join(f"{m:+9.4f} +- {s:.4f}" for m, s in cells))
    for B in BUDGETS:
        cells = []
        for rule in RULES:
            m, s, k, lo = head[(B, rule)]
            cells.append((m, s))
            trows.append(dict(kind="hard", level=B, rule=rule, window_lo=lo, window_hi=U_WINDOW[1], mean=m, sem=s, n=k))
        print(f"   {'select B=' + f'{int(round(B * 100))}%':16s} [{head[(B, 'novelty')][3]:.2f}, {U_WINDOW[1]}]  "
              + "  ".join(f"{m:+9.4f} +- {s:.4f}" for m, s in cells))
    pd.DataFrame(trows).to_csv(os.path.join(OUT_DIR, "soft_vs_hard_window_means.csv"), index=False)



if __name__ == "__main__":
    main()
