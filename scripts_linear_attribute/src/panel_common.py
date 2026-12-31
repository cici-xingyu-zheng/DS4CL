"""
Shared protocol constants for the random-pair panel runs.

These define the rule set and the on-disk schema that the AwA2 panel runner writes.

The column order is load-bearing: `CSVAppender` writes rows positionally.
"""
import os

import pandas as pd

from src.reweight import U_GRID

# Rank of the task PCA subspaces in every CUB-200 and AwA2 paper run: the leading 50
# principal components of a task's features (in the 100-dimensional projected space)
# define the novelty score and both similarity estimates. It is the default of --pca-rank
# in the runners (--score-rank follows it), and the paper presets of the plotting and
# table scripts refuse a CSV solved at another rank or a spectrum of another length.
PAPER_PCA_RANK = 50


def spectra_path(output: str) -> str:
    return os.path.splitext(output)[0] + "_spectra.csv"


def write_spectra(output: str, rows) -> str:
    """Write the canonical correlations behind rho_a next to a solve CSV:
    <output stem>_spectra.csv, one row per task pair (its key columns, then cc01..cck)."""
    path = spectra_path(output)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path

# rule name -> the score column it weights by; None means uniform weights.
# `score_a_perm` is the control: residual weights randomly permuted across samples,
# which keeps the weight DISTRIBUTION and destroys its alignment with the data.
RULES = {
    "uniform": None,
    "score_c_norm": "score_c_norm",      # novelty
    "score_a_norm": "score_a_norm",      # residual
    "score_a_perm": "score_a_norm",      # residual, permuted (control)
}

NU = len(U_GRID)        # number of points on the matched-eps2 u-grid

# pair identity and both estimator coordinate sets
ID = ["pair", "kind", "t", "direction", "seed_id", "draw_id", "classes", "N1", "N2",
      "rho_a", "rho_a_raw", "rho_b", "margin", "regime",
      "rho_a_fixed", "rho_b_fixed", "k_fixed", "n_shared", "alpha_fixed", "margin_fixed",
      "acc1_W1", "acc2_W1"]

# score-health diagnostics, written once per (pair, method)
HEALTH = ["cv_score_a_norm", "cv_score_c_norm", "mean_score_a_norm", "mean_score_c_norm",
          "eps2_W1_rel", "neff_frac"]

CSV_COLUMNS = (ID + ["method", "beta", "lam_ref"] + HEALTH
               + ["eps1_W0", "eps2_W0", "ret_lamref", "t2_lamref", "eps2_min_ref", "eps2_max_ref",
                  "n_branch_ref", "n_branch_run", "n_overlap", "u_min", "u_max"]
               + [f"retgap_u{k:02d}" for k in range(NU)] + [f"Grel_u{k:02d}" for k in range(NU)]
               + [f"slope_u{k:02d}" for k in range(NU)])
