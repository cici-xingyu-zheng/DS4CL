#!/usr/bin/env python3
"""
Lambda sweeps for soft score reweighting vs hard budget selection.

For each of the first 50 random-class pairs (generate_random_pairs, seed 0,
named randpair_s0 .. randpair_s49).
Default conventions follow the paper experiments: single shared 5-neuron head
(--head single), raw-score power weights (--weights raw), task-1 ridge
1e-3 tr(X1^T X1)/D (--w1-multiplier 1e-3). The Fig-4a multi-head / rank-weight
/ 1e-2 setting is reproduced with --head multi --weights rank --w1-multiplier 1e-2.

  mode = "reweight"  (all N2 task-2 samples kept)
      rule uniform            w == 1                          (beta = 0)
      rule novelty/residual   w_i = u_i^beta / mean, beta in {1, 2, 4}
  mode = "budget"    (hard top-k selection, k = B * N2, B in {0.7, 0.5, 0.3})
      rule uniform            random subset, seeds 0..4  (uniform-at-B reference)
      rule novelty/residual   top-k by score (deterministic, seed 0)

Every run is the anchored solve
    min_W sum_i w_i ||W phi(x_i) - y_i||^2 + lambda ||W - W1||_F^2
swept over lambda / lambda_ref at 73 log-spaced points from 1e6 to 1e-3 (8 per
decade; see LAM_RATIOS in src/reweight.py) and bracketed by the endpoints lambda -> inf (W1) and lambda -> 0 (weighted LS).
lambda_ref is the FIXED-schedule default lambda of the main sweep: computed once per
pair on the full task-2 training features (1e-2 * tr(X2.T X2) / D) and shared
by every rule / beta / budget. eps1, eps2 are the task-1 / task-2 TEST MSEs.

Output: one row per (pair, mode, rule, beta, budget, seed, lam_ratio) in
results/reweight/lambda_sweep.csv. Resumable per pair.

Usage:
    python scripts/run_reweight_sweep.py                  # 50 pairs
    python scripts/run_reweight_sweep.py --limit-pairs 3  # smoke
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import torch
from tqdm import tqdm

from src.utils import load_config, ensure_dir
from src.data import generate_random_pairs
from src.selection import select_topk, select_random
from src.reweight import (
    BETAS, LAM_RATIOS, WEIGHT_MODES, DEFAULT_WEIGHT_MODE,
    score_to_weights, uniform_weights, anchored_sweep,
)
from src.training import _adaptive_reg
from src.plot_utils import SCORE_RULES
from run_sweep_exp1 import prepare_pair_context, _as_single_head   # same default lambda / scores code as exp1

N_PAIRS = 50
BUDGETS = [0.7, 0.5, 0.3]
N_UNIFORM_SEEDS = 5
OUT_CSV = "results/reweight/lambda_sweep.csv"

COLUMNS = ["pair_name", "rho_a", "rho_b", "regime", "N2", "C", "lam_ref", "lam_w1",
           "head_mode", "weight_mode", "mode", "rule", "beta", "budget", "seed", "k",
           "lam_ratio", "lam", "eps1", "eps2", "acc1", "acc2", "eps2_train"]


def sweep_rows(ctx, mode, rule, beta, budget, seed, X, Y, w, meta):
    es = {
        "t1": (ctx.X1_test_fh, ctx.Y1_test_fh, ctx.y1_local_test, ctx.task1_offset, ctx.n_classes_1),
        "t2": (ctx.X2_test_fh, ctx.Y2_test_fh, ctx.y2_local_test, ctx.task2_offset, ctx.n_classes_2),
        "t2tr": (X, Y),
    }
    res = anchored_sweep(ctx.W1, X, Y, w, ctx.ridge_lambda, LAM_RATIOS, eval_sets=es)
    rows = []
    for i in range(len(res["lam_ratio"])):
        rows.append(dict(
            pair_name=ctx.pair_name, rho_a=ctx.rho_a, rho_b=ctx.rho_b, regime=ctx.regime,
            N2=ctx.N2, C=ctx.W1.shape[0], lam_ref=ctx.ridge_lambda, lam_w1=meta["lam_w1"],
            head_mode=meta["head_mode"], weight_mode=meta["weight_mode"], mode=mode, rule=rule, beta=beta, budget=budget, seed=seed, k=X.shape[0],
            lam_ratio=res["lam_ratio"][i], lam=res["lam"][i],
            eps1=res["eps_t1"][i], eps2=res["eps_t2"][i],
            acc1=res["acc_t1"][i], acc2=res["acc_t2"][i],
            eps2_train=res["eps_t2tr"][i],
        ))
    return rows


def run_pair(ctx, meta, betas=BETAS, budgets=BUDGETS):
    X, Y = ctx.X2_train_fh, ctx.Y2_train_fh
    N = X.shape[0]
    rows = []
    # --- soft reweighting on the full sample ---
    rows += sweep_rows(ctx, "reweight", "uniform", 0.0, 1.0, 0, X, Y, uniform_weights(N), meta)
    for rule in SCORE_RULES:
        for beta in betas:
            w = score_to_weights(ctx.all_scores[rule], beta, mode=meta["weight_mode"])
            rows += sweep_rows(ctx, "reweight", rule, beta, 1.0, 0, X, Y, w, meta)
    # --- hard budgets ---
    for B in budgets:
        k = max(1, int(B * N))
        for s in range(N_UNIFORM_SEEDS):
            idx = select_random(N, k, seed=s)
            rows += sweep_rows(ctx, "budget", "uniform", 0.0, B, s, X[idx], Y[idx], uniform_weights(k), meta)
        for rule in SCORE_RULES:
            idx = select_topk(ctx.all_scores[rule], k)
            rows += sweep_rows(ctx, "budget", rule, 0.0, B, 0, X[idx], Y[idx], uniform_weights(k), meta)
    return rows


def done_pairs(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    with open(path) as fh:
        return {r["pair_name"] for r in csv.DictReader(fh)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--output", default=OUT_CSV)
    p.add_argument("--limit-pairs", type=int, default=None)
    p.add_argument("--head", choices=["single", "multi"], default="single",
                   help="single: shared 5-neuron head (paper convention); multi: disjoint 10-neuron head (Fig 4a)")
    p.add_argument("--weights", choices=list(WEIGHT_MODES), default=DEFAULT_WEIGHT_MODE,
                   help="raw: score^beta (paper convention); rank: percentile-rank^beta")
    p.add_argument("--w1-multiplier", type=float, default=1e-3,
                   help="task-1 head ridge = mult * tr(X1^T X1)/D (paper: 1e-3; main sweep: 1e-2)")
    p.add_argument("--betas", type=float, nargs="+", default=BETAS)
    p.add_argument("--budgets", type=float, nargs="+", default=BUDGETS)
    args = p.parse_args()

    cfg = load_config(args.config)
    pairs = generate_random_pairs(n_pairs=N_PAIRS, classes_per_task=5, seed=0)
    if args.head == "single":
        pairs = [_as_single_head(pr) for pr in pairs]
    if args.limit_pairs is not None:
        pairs = pairs[: args.limit_pairs]

    done = done_pairs(args.output)
    todo = [pr for pr in pairs if pr.name not in done]
    print(f"pairs: {len(pairs)}  done: {len(done)}  todo: {len(todo)}  -> {args.output}")
    if not todo:
        return

    cache = torch.load(cfg["paths"]["feature_cache"], weights_only=False)
    train_feats = cache["train_features"].float()
    train_labels = cache["train_labels"]
    test_feats = cache["test_features"].float()
    test_labels = cache["test_labels"]

    ensure_dir(os.path.dirname(os.path.abspath(args.output)))
    new_file = not os.path.exists(args.output) or os.path.getsize(args.output) == 0
    t0 = time.time()
    with open(args.output, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new_file:
            wr.writeheader()
        for pr in tqdm(todo, unit="pair"):
            ctx = prepare_pair_context(pr, "random", train_feats, train_labels,
                                       test_feats, test_labels,
                                       ridge_schedule="fixed", lambda_multiplier=1e-2,
                                       w1_multiplier=args.w1_multiplier)
            meta = dict(head_mode=args.head, weight_mode=args.weights,
                        lam_w1=_adaptive_reg(ctx.X1_train_fh, multiplier=args.w1_multiplier))
            for row in run_pair(ctx, meta, betas=args.betas, budgets=args.budgets):
                wr.writerow(row)
            fh.flush()
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
