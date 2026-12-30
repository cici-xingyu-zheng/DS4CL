#!/usr/bin/env python3
"""
Matched-eps2 reweighting gap for Experiment 4 pairs (CUB-200).

For every (A, B, partner) context (same enumeration as run_reweight_exp4_cub.py)
and every rule x beta, run the full anchored lambda sweep
(lam = {inf} + LAM_RATIOS * lam_ref + {0}, 75 heads from one spectrum), take
the monotone branch of (eps1, eps2) (running minima of eps2 scanning from high
lambda), and compare the rule's branch to the uniform branch AT MATCHED
TASK-2 TEST ERROR:

    G(eps2)   = eps1_uniform(eps2) - eps1_rule(eps2)     (interpolated on the uniform branch)
    ret_gap   = G / eps1_W0                               (retention gap at matched eps2)
    u         = (eps2 - eps2_min_ref) / (eps2_max_ref - eps2_min_ref)

Both are written on the 41-point U_GRID. Uniform rows carry the branch's
|d eps1/d eps2| on the grid (for the u_lo rule) and ret_gap == 0 (self check).

Output: one wide row per (context, method, beta): identity columns,
eps2_min/max of the uniform branch, branch sizes, then retgap_u00..u40,
Grel_u00..u40, slope_u00..u40. The plot lives in
plot_new_fig5.py. The canonical correlations behind rho_a go to
<output stem>_spectra.csv, one row per pair of species groups.

Usage:
    PYTHONHASHSEED=0 python scripts_linear_attribute/run_matched_eps2_cub.py \\
        --cub-dir data/CUB_200_2011/CUB_200_2011 --model dino_vits16 \\
        --random --n-random-groups 50 --n-partners 10 --min-group-size 15 \\
        --betas 1 2 4 --output results/attribute/cub200_reweight.csv
"""

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import torch

from src.reweight import (
    LAM_RATIOS, U_GRID, lambda_ref, lambda_grid, weighted_spectrum, solve_anchored,
    effective_sample_size, monotone_branch, matched_gap, gap_on_grid,
    branch_slope_on_grid, eps_curves,
)
from src.data_cub import load_class_attributes
from src.panel_common import write_spectra
from run_sweep_exp4_cub import CSVAppender
from run_reweight_exp4_cub import (
    add_common_args, warn_hashseed, plan, load_features, iter_pair_contexts,
    ctx_identity, weights_for,
)

NU = len(U_GRID)
ID_COLS = ["supergroup_A", "supergroup_B", "attr_group_A", "attr_group_B", "attr_group_pair",
           "output_dim", "binarize", "rho_a", "rho_a_raw", "rho_b", "eta_s", "regime", "partner_idx"]
CSV_COLUMNS = (ID_COLS + ["method", "beta", "lam_ref", "N2", "neff_frac", "eps1_W0", "eps2_W0",
                          "eps2_min_ref", "eps2_max_ref", "n_branch_ref", "n_branch_run",
                          "n_overlap", "u_min", "u_max"]
               + [f"retgap_u{k:02d}" for k in range(NU)]
               + [f"Grel_u{k:02d}" for k in range(NU)]
               + [f"slope_u{k:02d}" for k in range(NU)]
               + ["pca_rank", "score_rank"])     # estimator rank and novelty-score rank, as run


def parse_args():
    p = argparse.ArgumentParser(description="Matched-eps2 reweighting gap, CUB exp4 pairs")
    add_common_args(p)
    p.add_argument("--output", default="results/attribute/cub200_reweight.csv")
    p.add_argument("--rules", nargs="+", default=["score_c_norm", "score_a_norm"])
    p.add_argument("--betas", nargs="+", type=float, default=[1.0])
    return p.parse_args()


def main():
    args = parse_args()
    warn_hashseed(args)
    superclasses, random_groups, qualifying, n_partners_per = plan(args)
    n_ctx = len(superclasses) * len(qualifying) * n_partners_per
    print(f"matched-eps2: {n_ctx} contexts x (1 + {len(args.rules)} x {len(args.betas)}) sweeps of "
          f"{len(LAM_RATIOS) + 2} lambdas -> {args.output}; PCA rank = {args.pca_rank} "
          f"(novelty score: {args.pca_rank if args.score_rank is None else args.score_rank})")
    if args.dry_run:
        return
    if os.path.exists(args.output):
        raise SystemExit(f"{args.output} exists; this runner is not resumable, remove it first")

    attributes = load_class_attributes(args.cub_dir)
    if args.binarize:
        attributes = (attributes > 0).astype(np.float32)
    feats = load_features(args)
    writer = CSVAppender(args.output, CSV_COLUMNS)
    t0, n_rows = time.time(), 0
    worst_self = 0.0
    spectra = {}
    try:
        for ctx, p_idx in iter_pair_contexts(args, feats, superclasses, random_groups,
                                             qualifying, attributes):
            X2, Y2, W1 = ctx.X2_train, ctx.Y2_train, ctx.W1
            N2 = X2.shape[0]
            lam_ref = lambda_ref(X2)
            lams = lambda_grid(lam_ref)
            X1t, Y1t = ctx.X1_test.double(), ctx.Y1_test.double()
            X2t, Y2t = ctx.X2_test.double(), ctx.Y2_test.double()
            e1_0 = float((Y1t ** 2).mean())
            e2_0 = float((Y2t ** 2).mean())
            ident = ctx_identity(ctx, p_idx)
            spectra.setdefault((ctx.supergroup_A, ctx.supergroup_B), ctx.canonical_corrs)
            ident.update(pca_rank=args.pca_rank,       # after load_features, which may clamp it
                         score_rank=args.pca_rank if args.score_rank is None else args.score_rank)

            # uniform reference branch
            spec_u = weighted_spectrum(X2, Y2, W1, None)
            e1u, e2u = eps_curves(spec_u, lams, X1t, Y1t, X2t, Y2t)
            ref = monotone_branch(lams, e1u, e2u)
            self_gap = matched_gap(ref, ref)
            worst_self = max(worst_self, float(np.max(np.abs(self_gap["G"]))))
            slope = branch_slope_on_grid(ref)

            def emit(method, beta, spec, run, neff):
                g = matched_gap(ref, run)
                retgap = gap_on_grid(g, "G") / e1_0
                grel = gap_on_grid(g, "G_rel")
                row = dict(ident)
                row.update(method=method, beta=beta, lam_ref=lam_ref, N2=N2, neff_frac=neff,
                           eps1_W0=e1_0, eps2_W0=e2_0,
                           eps2_min_ref=g["eps2_min"], eps2_max_ref=g["eps2_max"],
                           n_branch_ref=len(ref[0]), n_branch_run=len(run[0]),
                           n_overlap=len(g["u"]),
                           u_min=float(g["u"].min()) if len(g["u"]) else np.nan,
                           u_max=float(g["u"].max()) if len(g["u"]) else np.nan)
                for k in range(NU):
                    row[f"retgap_u{k:02d}"] = retgap[k]
                    row[f"Grel_u{k:02d}"] = grel[k]
                    row[f"slope_u{k:02d}"] = slope[k] if method == "uniform" else np.nan
                writer.append(row)

            emit("uniform", 0.0, spec_u, ref, 1.0)
            n_rows += 1
            for rule in args.rules:
                for beta in args.betas:
                    w = weights_for(ctx, rule, beta)
                    spec = weighted_spectrum(X2, Y2, W1, w)
                    e1r, e2r = eps_curves(spec, lams, X1t, Y1t, X2t, Y2t)
                    emit(rule, beta, spec, monotone_branch(lams, e1r, e2r),
                         effective_sample_size(w) / N2)
                    n_rows += 1
    finally:
        writer.close()
    print(f"wrote " + write_spectra(args.output, [
        dict(supergroup_A=a_, supergroup_B=b_, **{f"cc{j + 1:02d}": float(c) for j, c in enumerate(cc)})
        for (a_, b_), cc in spectra.items()]))
    print(f"Done. Wrote {n_rows} rows in {time.time() - t0:.1f}s. "
          f"Uniform-vs-uniform self check: max|G| = {worst_self:.1e} (must be 0).")


if __name__ == "__main__":
    main()
