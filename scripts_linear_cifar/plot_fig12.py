#!/usr/bin/env python3
"""
Fig. 12: the Fig. 4a / 4b panels with 50 classes per task (written to
figs_paper/ and figs_all/).

Each of the 50 random pairs (generate_random_pairs, seed 0) splits the 100
CIFAR-100 classes into two tasks of 50, sharing one 50-output head; every
task has all 500 training and all 100 test images of each of its classes.
Everything else is the Fig. 4 protocol, and both panels are drawn by the
Fig. 4 functions of make_fig4.py:

  fig12a_tradeoff     eps1 vs eps2 along the lambda sweep for one pair
                      (--pair, default randpair_s2), uniform / novelty /
                      residual reweighting at beta = 1.
  fig12b_matched_gap  G_rel at matched task-2 error, reweighting (dashed) and
                      hard selection at B = 70% (solid), mean and 95% CI over
                      the 50 pairs. The shaded left edge is computed here from
                      the two sweeps, with the rule of diagnose_gap_edge.py and
                      plot_selection_gap.py.

Needs the two sweeps (feature cache required):
    python scripts_linear_cifar/run_reweight_sweep.py --classes-per-task 50 \
        --output results/fig12/lambda_sweep.csv
    python scripts_linear_cifar/run_selection_sweep.py --classes-per-task 50 \
        --budgets 0.7 --output results/fig12/selection_sweep.csv

Usage:
    python scripts_linear_cifar/plot_fig12.py [--pair randpair_sN] [--out-dir DIR]

--out-dir writes the panels to DIR only.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from src.reweight import U_GRID
from src.plot_utils import setup_rcparams
from reweight_common import load_sweep, save_both
import plot_reweight_tradeoff as tr
import plot_selection_gap as sg
import diagnose_gap_edge as dg
import make_fig4 as m4

RW_CSV = "results/fig12/lambda_sweep.csv"
SEL_CSV = "results/fig12/selection_sweep.csv"
PAIR = "randpair_s2"
BUDGET = 0.7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default=PAIR, help="pair of panel a")
    ap.add_argument("--reweight-csv", default=RW_CSV)
    ap.add_argument("--selection-csv", default=SEL_CSV)
    ap.add_argument("--out-dir", default=None, help="write here instead of figs_paper/ and figs_all/")
    args = ap.parse_args()
    setup_rcparams()

    def save(fig, stem):
        save_both(fig, stem, dirs=None if args.out_dir is None else (args.out_dir,))

    # panel a
    m4.fig4a(args.pair, stem="fig12a_tradeoff", rw_csv=args.reweight_csv, save=save)
    df = tr.load_dense(args.reweight_csv)
    print(f"  {'rule':9s} {'start eps2':>11s} {'start eps1':>11s} {'end eps2':>11s} {'end eps1':>11s}")
    for rule in tr.RULE_ORDER:
        _, e1, e2 = tr.curve(df, args.pair, rule)
        print(f"  {rule:9s} {e2[0]:11.5f} {e1[0]:11.5f} {e2[-1]:11.5f} {e1[-1]:11.5f}")

    # panel b
    rw = load_sweep(args.reweight_csv)
    sel = load_sweep(args.selection_csv)
    pairs = sorted(rw.pair_name.unique(), key=sg.pair_index)
    u_lo_rw = dg.reweight_edge(rw, pairs)[4]
    u_lo_sel = sg.budget_edge(sel, pairs, BUDGET)[3]
    u_lo = max(u_lo_rw, u_lo_sel)
    print(f"left edge: reweighting {u_lo_rw:.3f}, selection B = {BUDGET:g} {u_lo_sel:.3f} -> shaded up to {u_lo:.3f}")
    stats = m4.fig4b(rw_csv=args.reweight_csv, sel_csv=args.selection_csv, u_lo=u_lo,
                     stem="fig12b_matched_gap", save=save)
    us = (0.05, 0.125, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
    print("  mean G_rel at u = " + " ".join(f"{u:>7g}" for u in us))
    for (mode, rule), (mu, _, _) in stats.items():
        print(f"  {mode:9s} {rule:9s} " + " ".join(f"{mu[int(np.argmin(np.abs(U_GRID - u)))]:+7.4f}" for u in us))


if __name__ == "__main__":
    main()
