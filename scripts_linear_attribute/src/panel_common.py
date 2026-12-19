"""
Shared protocol constants for the random-pair panel runs.

These define the rule set and the on-disk schema that the AwA2 panel runner writes.

The column order is load-bearing: `CSVAppender` writes rows positionally.
"""
from src.reweight import U_GRID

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
