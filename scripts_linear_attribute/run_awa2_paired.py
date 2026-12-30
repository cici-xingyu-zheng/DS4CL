#!/usr/bin/env python3
"""
Paired output-permutation replay on AwA2.

In the AwA2 design (run_awa2_panel.py) every case draws its own number of permuted
task-2 target columns, so the graded-permutation figure compares DIFFERENT cases at
different levels. This script takes every fully permuted case of an existing solve
(t = all K target columns) and solves it twice:

    full      with the cyclic column permutation the case was run with
    natural   with task 2's own, unpermuted targets

Class subsets, sampled images, the joint 100-dimensional projection, the task PCA
subspaces, the task-1 head, the seeds and the lambda grid are identical in the two
conditions; they are rebuilt from the case's draw_id and seed_id with the runner's own
draw_pair() and draw_permutation(). Each condition gets its own uniform, novelty and
residual reweighting solve at beta = 1 and its own matched-eps2 comparison, and the
relative gap is averaged over u in [0.4, 0.6] (the nine central grid points), as in the
paper's heatmaps.

The `full` replay must reproduce the source solve: rho_b and all nine G_rel values of
both rules are compared case by case, and the run stops if any differs by more than
CHECK_TOL. (Identical thread count gives agreement to round-off; another thread count
changes the last digits, at most about 1e-5 in a gap value, see the README.)

Pass the options of the source solve ($AWA and the attribute selection), then:
    --source   the solve CSV to replay (its fully permuted cases are used)
    --output   one row per case: gaps and rho_b_hat in both conditions

Usage:
    python scripts_linear_attribute/run_awa2_paired.py $AWA --attr-indices 53 73 75 18 36 74 45 19 \\
        --source results/attribute/awa2_reweight_k8.csv --output results/attribute/awa2_paired_k8.csv
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd

import run_awa2_panel as rp
from run_awa2_panel import (draw_pair, draw_permutation, targets, compute_supergroup_pca, SupergroupData,
                            estimate_rho_a, estimate_rho_a_corrected, estimate_rho_b, train_from_zero,
                            compute_all_scores, set_seed, lambda_ref, lambda_grid, weighted_spectrum,
                            raw_power_weights, eps_curves, monotone_branch, matched_gap, gap_on_grid,
                            PAIR_CTX_SEED, RHO_A_THRESHOLD, U_GRID)

U_LO, U_HI = 0.4, 0.6                 # the paper's window for CUB-200 and AwA2
CHECK_TOL = 1e-5
RULES = {"nov": "score_c_norm", "res": "score_a_norm"}
COLUMNS = (["pair", "draw_id", "seed_id", "mode", "outputs", "rho_a", "rb_full", "rb_natural"]
           + [f"{r}{s}_{c}" for c in ("full", "natural") for r in RULES for s in ("", "_abs")]
           + ["max_check_error", "pca_rank", "score_rank"])


def main():
    p = rp.build_parser()
    p.add_argument("--source", required=True, help="reweighting solve CSV whose fully permuted cases are replayed")
    a = p.parse_args()
    if a.score_rank is None:
        a.score_rank = a.pca_rank
    if a.output is None:
        raise SystemExit("--output is required")
    if os.path.exists(a.output):
        raise SystemExit(f"{a.output} exists; remove it first (not resumable)")
    if a.unit_scale or a.der_kind != "column" or a.hardsel_budgets:
        raise SystemExit("the paired replay covers the paper design: --der-kind column, no --unit-scale, reweighting")

    Xtr, ytr, Xte, yte, attributes, names, _, sel, clusters = rp.load_inputs(a)
    K = a.output_dim
    G = [f"Grel_u{k:02d}" for k in range(len(U_GRID))]
    win = (U_GRID >= U_LO - 1e-12) & (U_GRID <= U_HI + 1e-12)
    src = pd.read_csv(a.source)
    if not ((src.pca_rank == a.pca_rank).all() and (src.score_rank == a.score_rank).all()):
        raise SystemExit(f"{a.source} was solved at rank {sorted(src.pca_rank.unique())} / "
                         f"{sorted(src.score_rank.unique())}, not --pca-rank {a.pca_rank} / --score-rank {a.score_rank}")
    full = src[src.t == K].set_index(["pair", "method"]).sort_index()
    ids = full.index.get_level_values(0).unique()
    print(f"{len(ids)} fully permuted cases (t = {K}) of {src.pair.nunique()} in {a.source}; "
          f"PCA rank {a.pca_rank}, window u in [{U_LO}, {U_HI}] = {int(win.sum())} grid points", flush=True)

    rows, t0, worst = [], time.time(), 0.0
    for n, pid in enumerate(ids):
        ref_row = full.loc[(pid, "uniform")]
        tried = int(ref_row.draw_id) * max(a.n_seeds, 1) + int(ref_row.seed_id) + 1
        pr = draw_pair(a, tried, Xtr, ytr, Xte, yte, clusters, attributes)
        assert pr is not None and (pr.draw_id, pr.seed_id) == (int(ref_row.draw_id), int(ref_row.seed_id))
        label = f"{pr.closeness}|{'+'.join(names[c] for c in pr.C1)}|{'+'.join(names[c] for c in pr.C2)}"
        assert label == ref_row.classes, (pid, label, ref_row.classes)
        X1, X2, X1t, X2t = pr.X1, pr.X2, pr.X1t, pr.X2t

        # shared by both conditions, exactly as run_awa2_panel.main builds them
        Y1, Y1t = targets(pr.y1, attributes, sel), targets(pr.y1t, attributes, sel)
        set_seed(PAIR_CTX_SEED)
        W1 = train_from_zero(X1, Y1)
        V1, V1_np = compute_supergroup_pca(SupergroupData("a", X1, X1t, pr.y1, pr.y1t), a.pca_rank)
        X1t_, Y1td = X1t.double(), Y1t.double()
        e1_0 = float((Y1td ** 2).mean())
        _, cc, _, _ = estimate_rho_a(X1, X2, k=a.pca_rank)
        rho_a = estimate_rho_a_corrected(cc, RHO_A_THRESHOLD)
        lams = lambda_grid(lambda_ref(X2))
        d, _, _, _, col_src = draw_permutation(pr.rng, K, a)
        assert d == K and col_src is not None and len(col_src) == K, (pid, d)
        V1s = V1 if a.score_rank == a.pca_rank else compute_supergroup_pca(
            SupergroupData("a", X1, X1t, pr.y1, pr.y1t), a.score_rank)[0]
        X2t_ = X2t.double()

        row = dict(pair=pid, draw_id=pr.draw_id, seed_id=pr.seed_id, mode=pr.closeness, outputs=K, rho_a=rho_a,
                   pca_rank=a.pca_rank, score_rank=a.score_rank)
        err = abs(rho_a - ref_row.rho_a)
        for cond, perm in (("full", col_src), ("natural", None)):
            Y2 = targets(pr.y2, attributes, sel, col_src=perm)
            Y2td = targets(pr.y2t, attributes, sel, col_src=perm).double()
            set_seed(PAIR_CTX_SEED)
            W2 = train_from_zero(X2, Y2)
            rho_b = float(estimate_rho_b(W1, W2, V1_np))
            row[f"rb_{cond}"] = rho_b * np.sqrt(2.0)        # the plotting normalisation (--rho-b-alpha 0.5)
            sc = compute_all_scores(X2, Y2, W1, V1s)

            def branch(w):
                e1, e2 = eps_curves(weighted_spectrum(X2, Y2, W1, w), lams, X1t_, Y1td, X2t_, Y2td)
                return monotone_branch(lams, e1, e2)

            ref = branch(None)
            if perm is not None:
                err = max(err, abs(rho_b - ref_row.rho_b))
            for tag, key in RULES.items():
                g = matched_gap(ref, branch(raw_power_weights(sc[key], a.beta)))
                grel = gap_on_grid(g, "G_rel")
                assert np.isfinite(grel[win]).all(), (pid, cond, tag)
                row[f"{tag}_{cond}"] = float(np.mean(grel[win]))
                row[f"{tag}_abs_{cond}"] = float(np.mean(gap_on_grid(g, "G")[win]) / e1_0)
                if perm is not None:
                    old = full.loc[(pid, key), G].to_numpy(float)
                    err = max(err, float(np.max(np.abs(old[win] - grel[win]))))
        if err > CHECK_TOL:
            raise SystemExit(f"pair {pid}: the full-permutation replay differs from {a.source} by {err:.2e} "
                             f"(tolerance {CHECK_TOL:g})")
        row["max_check_error"] = err
        worst = max(worst, err)
        rows.append(row)
        if (n + 1) % 100 == 0:
            print(f"  {n + 1} cases ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.output)), exist_ok=True)
    pd.DataFrame(rows, columns=COLUMNS).to_csv(a.output, index=False)
    print(f"Done. {len(rows)} cases in {time.time() - t0:.1f}s -> {a.output}. "
          f"Full-permutation replay vs source: max |difference| = {worst:.1e} (tolerance {CHECK_TOL:g}).")


if __name__ == "__main__":
    main()
