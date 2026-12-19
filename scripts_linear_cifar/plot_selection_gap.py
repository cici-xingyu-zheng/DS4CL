#!/usr/bin/env python3
"""
Matched-eps2 gap for HARD selection, B in {0.7, 0.5, 0.3} (reads results/reweight/selection_sweep.csv from
run_selection_sweep.py).

Per (pair, B, rule): reference = uniform-at-B with seed = pair index; score run
= top-k by percentile rank; standard machinery (monotone-branch trim, overlap
with the 1e-9 tolerance, uniform's eps1 interpolated at the score run's eps2,
u from uniform-at-B's branch anchors, 41-point grid).

Edge diagnostic per B (n(u) per rule, median |d eps1/d eps2| of uniform-at-B's
branch) with the same u_lo rule as diagnose_gap_edge.py; u < u_lo is shaded and
the mean dashed there.

Also printed: headline G_rel at u in {0.1, 0.3, 0.6}; the
[max(0.15, u_lo), 0.6] window mean; the seed-sensitivity check (5 pairs,
B = 0.3, uniform-at-B seeds {pair index, 1000, 2000, 3000}); and the
soft-vs-hard table of window means (beta in {1, 2, 4} from lambda_sweep.csv
next to B in {70, 50, 30} %).

Outputs: results/reweight/selection_gap_edge.csv, selection_gap_u_lo.txt (read by
         make_fig4.py), selection_seed_sensitivity.csv, soft_vs_hard_window_means.csv
         (the last two are skipped with --figure-only); working figures
         figs_all/selection_gap_rel.{pdf,png} + _caption.txt and
         figs_all/selection_gap_edge_diag.{pdf,png}

Usage:
    python scripts_linear_cifar/plot_selection_gap.py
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

from src.reweight import BETAS, U_GRID, sweep_branch, matched_gap, gap_on_grid
from src.plot_utils import COLORS, RULE_LABEL, setup_rcparams
from reweight_common import (out_dirs, load_sweep, run_slice, gap_grid, mean_sem, mean_band, scalar_band, BAND_LABEL,
                             window_scalar, branch_slope_on_grid, pick_u_lo, SLOPE_FACTOR,
                             RULES, U_WINDOW, save_both)
import argparse

SEL_CSV = "results/reweight/selection_sweep.csv"
RW_CSV = "results/reweight/lambda_sweep.csv"
RW_U_LO_TXT = "results/reweight/gap_edge_u_lo.txt"
BUDGETS = [0.7, 0.5, 0.3]
SENS_BUDGET = 0.3
SENS_SEEDS = [1000, 2000, 3000]
LS_B = {0.7: "-", 0.5: "--", 0.3: ":"}
OUT_DIR = "results/reweight"


def pair_index(p):
    return int(p.split("_s")[-1])


def sel_gap(df, p, B, rule, ref_seed):
    ref = sweep_branch(run_slice(df, p, "budget", "uniform", 0.0, B, ref_seed))
    run = sweep_branch(run_slice(df, p, "budget", rule, 0.0, B, 0))
    return matched_gap(ref, run)


def sel_grid(df, pairs, B, rule, key="G_rel"):
    return np.stack([gap_on_grid(sel_gap(df, p, B, rule, pair_index(p)), key) for p in pairs])


def scalar_stats(grid, lo, hi):
    sc = window_scalar(grid, lo, hi)
    k = int(np.sum(~np.isnan(sc)))
    return float(np.nanmean(sc)), float(np.nanstd(sc, ddof=1) / np.sqrt(k)), k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", choices=list(BAND_LABEL), default="sem")
    ap.add_argument("--stem", default="selection_gap_rel")
    ap.add_argument("--figure-only", action="store_true", help="skip console diagnostics / seed check / tables")
    args = ap.parse_args()
    band, stem = args.band, args.stem
    setup_rcparams()
    df = load_sweep(SEL_CSV)
    pairs = sorted(df.pair_name.unique(), key=pair_index)
    n_pairs = len(pairs)
    os.makedirs(OUT_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # gaps, counts, slopes, u_lo per B
    # ------------------------------------------------------------------
    grids, counts, slopes, u_lo, med_win = {}, {}, {}, {}, {}
    for B in BUDGETS:
        for rule in RULES:
            grids[(B, rule)] = sel_grid(df, pairs, B, rule)
            counts[(B, rule)] = np.sum(~np.isnan(grids[(B, rule)]), axis=0)
        S = np.stack([branch_slope_on_grid(sweep_branch(
            run_slice(df, p, "budget", "uniform", 0.0, B, pair_index(p)))) for p in pairs])
        slopes[B] = (np.nanmedian(S, axis=0), np.nanpercentile(S, 25, axis=0), np.nanpercentile(S, 75, axis=0))
        u_lo[B], med_win[B] = pick_u_lo([counts[(B, r)] for r in RULES], slopes[B][0], n_pairs)

    tab = pd.DataFrame({"u": U_GRID})
    for B in BUDGETS:
        tab[f"slope_median_B{B:g}"] = slopes[B][0]
        for rule in RULES:
            tab[f"n_{rule}_B{B:g}"] = counts[(B, rule)]
    tab.to_csv(os.path.join(OUT_DIR, "selection_gap_edge.csv"), index=False)
    with open(os.path.join(OUT_DIR, "selection_gap_u_lo.txt"), "w") as fh:
        for B in BUDGETS:
            fh.write(f"{B:g} {u_lo[B]:.6f}\n")

    if args.figure_only:
        head = {}
        for B in BUDGETS:
            lo = max(0.15, u_lo[B])
            for rule in RULES:
                m, s_, k = scalar_stats(grids[(B, rule)], lo, U_WINDOW[1])
                head[(B, rule)] = (m, s_, k, lo)
    if not args.figure_only:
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

    # ------------------------------------------------------------------
    # main figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, len(BUDGETS), figsize=(3.9 * len(BUDGETS), 4.0), sharey=False)
    for ax, B in zip(axes, BUDGETS):
        ax.set_box_aspect(1)
        for rule in RULES:
            g = grids[(B, rule)]
            c = COLORS[rule]
            for row in g:
                ax.plot(U_GRID, row, color=c, lw=0.5, alpha=0.18, zorder=1)
            mu, sem, n = mean_band(g, band)
            left = U_GRID <= u_lo[B] + 1e-12
            right = U_GRID >= u_lo[B] - 1e-12
            ax.plot(U_GRID[left], mu[left], color=c, lw=2.0, ls=(0, (2.5, 1.5)), zorder=4)
            ax.plot(U_GRID[right], mu[right], color=c, lw=2.4, zorder=4)
            ax.fill_between(U_GRID, mu - sem, mu + sem, color=c, alpha=0.28, lw=0, zorder=3)
        ax.axhline(0, color="black", ls="--", lw=0.9, zorder=2)
        ax.axvspan(*U_WINDOW, color="black", alpha=0.04, zorder=0)
        ax.axvspan(0, u_lo[B], color="black", alpha=0.10, zorder=0)
        ax.axvline(u_lo[B], color="black", lw=0.7, ls="-.", alpha=0.7, zorder=2)
        ax.set_title(f"B = {int(round(B * 100))}%   ($u_{{lo}}$ = {u_lo[B]:.3f})")
        ax.set_xlabel(r"$u = (\epsilon_2-\epsilon_2^{\min})/(\epsilon_2^{\max}-\epsilon_2^{\min})$")
        ax.set_xlim(0, 1)
        ax.set_ylabel(r"$G_{\rm rel} = (\epsilon_1^{\rm unif@B}-\epsilon_1^{\rm score})/\epsilon_1^{\rm unif@B}$")
    handles = [Line2D([], [], color=COLORS[r], lw=2.4, label=RULE_LABEL[r]) for r in RULES]
    handles.append(Line2D([], [], color="black", ls="--", lw=0.9, label="uniform-at-B (zero)"))
    handles.append(Line2D([], [], color="0.3", lw=2.0, ls=(0, (2.5, 1.5)), label=r"mean, $u < u_{lo}$ (unreliable)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False)
    fig.suptitle(f"Matched-$\\epsilon_2$ gap vs uniform-at-B, hard selection, {n_pairs} random pairs "
                 f"(thin: pairs; bold: mean $\\pm$ {BAND_LABEL[band]})", fontsize=10.5, y=1.02)
    fig.tight_layout()
    save_both(fig, stem)

    # ------------------------------------------------------------------
    # edge-diagnostic figure
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 4.0))
    ax = axes[0]
    for B in BUDGETS:
        for rule in RULES:
            ax.plot(U_GRID, counts[(B, rule)], color=COLORS[rule], ls=LS_B[B], lw=1.6)
    ax.axhline(n_pairs, color="black", lw=0.7, alpha=0.5)
    for B in BUDGETS:
        ax.axvline(u_lo[B], color="black", lw=0.8, ls=LS_B[B], alpha=0.7)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, n_pairs + 3)
    ax.set_xlabel(r"$u$")
    ax.set_ylabel(r"$n(u)$: pairs contributing")
    ax.set_title("(1) pairs inside the $\\epsilon_2$ overlap", fontsize=10)
    ax.set_box_aspect(1)
    handles = [Line2D([], [], color=COLORS[r], lw=1.6, label=RULE_LABEL[r]) for r in RULES]
    handles += [Line2D([], [], color="0.3", ls=LS_B[B], lw=1.6,
                       label=f"B = {int(round(B * 100))}% ($u_{{lo}}$ = {u_lo[B]:.3f})") for B in BUDGETS]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, frameon=False)
    ax = axes[1]
    for B in BUDGETS:
        med, q25, q75 = slopes[B]
        ax.plot(U_GRID, med, color="black", ls=LS_B[B], lw=1.6, label=f"B = {int(round(B * 100))}% median")
        ax.fill_between(U_GRID, q25, q75, color="black", alpha=0.08, lw=0)
        ax.axvline(u_lo[B], color="black", lw=0.8, ls=LS_B[B], alpha=0.7)
    ax.axvspan(*U_WINDOW, color="black", alpha=0.03, zorder=0)
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"$u$")
    ax.set_ylabel(r"$|d\epsilon_1/d\epsilon_2|$ along uniform-at-B's branch")
    ax.set_title("(2) conditioning of the $\\epsilon_2$ matching", fontsize=10)
    ax.set_box_aspect(1)
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    fig.suptitle(f"Left-edge diagnostics, hard selection, {n_pairs} random pairs (bands: 25-75 %)",
                 fontsize=10.5, y=1.0)
    fig.tight_layout()
    if not args.figure_only:
        save_both(fig, "selection_gap_edge_diag")
    else:
        plt.close(fig)

    # ------------------------------------------------------------------
    # caption sidecar
    # ------------------------------------------------------------------
    lines = [
        f"{stem}.{{pdf,png}} -- matched-eps2 gap vs uniform-at-B, HARD selection, {n_pairs} random-class "
        "CIFAR-100 pairs (ViT-B/16 CLS features), one panel per budget B in {70, 50, 30} %.",
        "Per (pair, B, rule): score run = top-k task-2 train samples by percentile rank of the score, k = int(B N); "
        "reference = uniform random subset of size k with ONE fixed seed per pair (seed = pair index). Anchored ridge "
        "(X_sel^T X_sel + lambda I) V = X_sel^T Y_sel + lambda V1 swept over lambda = 1e4 .. 1e-5 x tr(X2_full^T X2_full)/D (8/decade) plus "
        "exact lambda = inf / 0 brackets, with the same PAIR-LEVEL grid for every rule. "
        "Single shared 5-neuron head; W1 ridge 1e-3 tr(X1^T X1)/D.",
        "y = G_rel = (eps1_unif@B - eps1_score)/eps1_unif@B at matched task-2 test loss (monotone-branch trim, overlap "
        "with 1e-9 relative tolerance, uniform-at-B's eps1 interpolated at the score run's eps2); x = u from "
        f"uniform-at-B's branch anchors, 41-point grid. Thin: pairs; bold: mean; band: +-{BAND_LABEL[band]} (resampling unit = task pair); dashed black: "
        f"uniform-at-B (zero). Light shading: u in [{U_WINDOW[0]}, {U_WINDOW[1]}].",
        "Colors: novelty #0072B2, residual #D55E00, uniform #7F7F7F.",
        "",
        "Left of u_lo (darker shading, mean dashed): <50 pairs contribute and/or the eps1-vs-eps2 matching is "
        f"ill-conditioned (median |d eps1/d eps2| > {SLOPE_FACTOR:g} x its window median); the mean there is unreliable. "
        "n(u) per rule at u = 0.025 / 0.05 / 0.1 / 0.15 / 0.3 and u_lo per B:",
    ]
    for B in BUDGETS:
        for rule in RULES:
            c = counts[(B, rule)]
            idx = [int(np.argmin(np.abs(U_GRID - v))) for v in (0.025, 0.05, 0.1, 0.15, 0.3)]
            lines.append(f"  B = {int(round(B * 100)):2d}% {rule:9s} n = " + " / ".join(str(c[i]) for i in idx)
                         + f"   (u_lo = {u_lo[B]:.3f}; window median slope {med_win[B]:.3g})")
    lines += ["", f"Window means (per-pair mean over u in [max(0.15, u_lo_B), {U_WINDOW[1]}]; mean +- {BAND_LABEL[band]} over pairs):"]
    for B in BUDGETS:
        for rule in RULES:
            m, _, k, lo = head[(B, rule)]
            _, hw, _ = scalar_band(window_scalar(grids[(B, rule)], lo, U_WINDOW[1]), band)
            lines.append(f"  B = {int(round(B * 100)):2d}% {rule:9s} [{lo:.2f}, {U_WINDOW[1]}]: {m:+.4f} +- {hw:.4f} (n = {k})")
    lines += ["", f"Seed sensitivity (uniform-at-B seeds {{pair index, {', '.join(map(str, SENS_SEEDS))}}}, B = {SENS_BUDGET:g}, "
              "G_rel at u = 0.3, first 5 pairs): see results/reweight/selection_seed_sensitivity.csv.",
              "Diagnostics: selection_gap_edge_diag.{pdf,png}, results/reweight/selection_gap_edge.csv."]
    txt = "\n".join(lines) + "\n"
    for d in out_dirs(stem):
        path = os.path.join(d, f"{stem}_caption.txt")
        open(path, "w").write(txt)
        print(f"  wrote {path}")


if __name__ == "__main__":
    main()
