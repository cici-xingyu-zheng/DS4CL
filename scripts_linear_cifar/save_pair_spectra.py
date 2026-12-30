#!/usr/bin/env python3
"""
Canonical correlations of the 50 CIFAR-100 task pairs of Fig. 4, with each pair's
window-mean retention gaps, for the estimator comparison of
scripts_linear_attribute/compare_similarity_estimators.py.

The spectra are computed as src.pair_context.prepare_pair_context computes rho_a (top-20
principal subspaces of the two tasks' training features) and must reproduce the rho_a
column of results/reweight/lambda_sweep.csv. The gaps are G_rel averaged over the
manuscript window u in [0.15, 0.6], for reweighting (beta = 1) and hard selection at
B = 0.7, from the committed sweeps.

Needs cache/dino_features.pt. Writes results/reweight/pair_spectra.csv (committed, so
the comparison runs without the cache).

Usage:
    python scripts_linear_cifar/save_pair_spectra.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd

from src.utils import load_config, set_seed
from src.data import generate_random_pairs, get_task_data
from src.subspace import estimate_rho_a, estimate_rho_a_corrected
from src.pair_context import load_feature_cache, DEFAULT_PCA_RANK, PAIR_CTX_SEED, RHO_A_THRESHOLD
from reweight_common import load_sweep, gap_grid, window_scalar, U_WINDOW
import plot_selection_gap as sg

RW_CSV = "results/reweight/lambda_sweep.csv"
SEL_CSV = "results/reweight/selection_sweep.csv"
OUT_CSV = "results/reweight/pair_spectra.csv"
WINDOW = (0.15, U_WINDOW[1])          # make_fig4.py: [max(0.15, u_lo), 0.6] with u_lo = 0.15


def main():
    cfg = load_config("configs/default.yaml")
    trf, trl, _, _ = load_feature_cache(cfg["paths"]["feature_cache"])
    rw, sel = load_sweep(RW_CSV), load_sweep(SEL_CSV)
    ref = rw.groupby("pair_name")[["rho_a", "rho_b"]].first()
    rows, worst = [], 0.0
    for pr in generate_random_pairs(n_pairs=50, classes_per_task=5, seed=0):
        set_seed(PAIR_CTX_SEED)
        X1, _, _ = get_task_data(trf, trl, pr.task1)
        X2, _, _ = get_task_data(trf, trl, pr.task2)
        _, cc, _, _ = estimate_rho_a(X1, X2, DEFAULT_PCA_RANK)
        worst = max(worst, abs(estimate_rho_a_corrected(cc, RHO_A_THRESHOLD) - ref.rho_a[pr.name]))
        rows.append(dict(pair_name=pr.name, rho_a=ref.rho_a[pr.name], rho_b=ref.rho_b[pr.name],
                         **{f"cc{j + 1:02d}": float(c) for j, c in enumerate(cc)}))
    assert worst < 2e-6, f"spectra do not reproduce the committed rho_a (largest difference {worst:.2e})"
    t = pd.DataFrame(rows)
    pairs = list(t.pair_name)
    for short, rule in (("nov", "novelty"), ("res", "residual")):
        t.insert(3, f"G_{short}_B0.7", window_scalar(sg.sel_grid(sel, pairs, 0.7, rule), *WINDOW))
        t.insert(3, f"G_{short}", window_scalar(gap_grid(rw, pairs, "reweight", rule, 1.0, 1.0, key="G_rel"), *WINDOW))
    t.to_csv(OUT_CSV, index=False, float_format="%.8g")
    print(f"wrote {OUT_CSV} ({len(t)} pairs); largest |threshold estimate - committed rho_a| = {worst:.1e}")


if __name__ == "__main__":
    main()
