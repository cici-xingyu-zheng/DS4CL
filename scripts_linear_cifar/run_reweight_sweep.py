#!/usr/bin/env python3
"""
Lambda sweeps for soft score reweighting.

For each of the 50 random-class pairs (generate_random_pairs, seed 0, named
randpair_s0 .. randpair_s49): single shared 5-neuron head, task-1 ridge
1e-3 tr(X1^T X1)/D, and every task-2 sample kept with weight

      rule uniform            w == 1                          (beta = 0)
      rule novelty/residual   w_i = score_i^beta / mean, beta in {1, 2, 4}

Every run is the anchored solve
    min_W sum_i w_i ||W phi(x_i) - y_i||^2 + lambda ||W - W1||_F^2
swept over lambda / lambda_ref at 73 log-spaced points from 1e6 to 1e-3 (8 per
decade; see LAM_RATIOS in src/reweight.py) and bracketed by the endpoints
lambda -> inf (W1) and lambda -> 0 (weighted LS). lambda_ref is the default
lambda, computed once per pair on the full task-2 training features
(1e-2 * tr(X2.T X2) / D) and shared by every rule / beta. eps1, eps2 are the
task-1 / task-2 TEST MSEs. Hard selection is in run_selection_sweep.py.

Output: one row per (pair, rule, beta, lam_ratio) in
results/reweight/lambda_sweep.csv. Resumable per pair: pairs already in the
output file are skipped, so delete the file (or pass --output) to recompute.

--classes-per-task C changes the number of classes of each task (and of the
shared head) and --train-per-class n keeps n training images of every class
(src.data.subsample_per_class, seed 0); test images are never subsampled. The
defaults are the setting above. A run with other settings needs its own
--output, because of the resume rule.

Usage:
    python scripts_linear_cifar/run_reweight_sweep.py                  # 50 pairs
    python scripts_linear_cifar/run_reweight_sweep.py --limit-pairs 3  # smoke
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tqdm import tqdm

from src.utils import load_config, ensure_dir
from src.data import generate_random_pairs, subsample_per_class
from src.reweight import BETAS, LAM_RATIOS, raw_power_weights, uniform_weights, anchored_sweep
from src.training import _adaptive_reg
from src.plot_utils import SCORE_RULES
from src.pair_context import prepare_pair_context, load_feature_cache

N_PAIRS = 50
W1_MULTIPLIER = 1e-3
SUBSAMPLE_SEED = 0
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


def run_pair(ctx, meta, betas=BETAS):
    X, Y = ctx.X2_train_fh, ctx.Y2_train_fh
    N = X.shape[0]
    rows = sweep_rows(ctx, "reweight", "uniform", 0.0, 1.0, 0, X, Y, uniform_weights(N), meta)
    for rule in SCORE_RULES:
        for beta in betas:
            w = raw_power_weights(ctx.all_scores[rule], beta)
            rows += sweep_rows(ctx, "reweight", rule, beta, 1.0, 0, X, Y, w, meta)
    return rows


def done_pairs(path):
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    with open(path) as fh:
        return {r["pair_name"] for r in csv.DictReader(fh)}


def add_setting_args(p):
    """Task-size options shared with run_selection_sweep.py."""
    p.add_argument("--classes-per-task", type=int, default=5,
                   help="classes per task = outputs of the shared head (default 5)")
    p.add_argument("--train-per-class", type=int, default=None,
                   help="training images kept per class (default: all 500)")


def load_features(cfg, args):
    """The feature cache, with the training set subsampled per class if asked."""
    trf, trl, tef, tel = load_feature_cache(cfg["paths"]["feature_cache"])
    if args.train_per_class is not None:
        idx = subsample_per_class(trl, args.train_per_class, seed=SUBSAMPLE_SEED)
        trf, trl = trf[idx], trl[idx]
    return trf, trl, tef, tel


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--output", default=OUT_CSV)
    p.add_argument("--limit-pairs", type=int, default=None)
    add_setting_args(p)
    args = p.parse_args()

    cfg = load_config(args.config)
    pairs = generate_random_pairs(n_pairs=N_PAIRS, classes_per_task=args.classes_per_task, seed=0)
    if args.limit_pairs is not None:
        pairs = pairs[: args.limit_pairs]

    done = done_pairs(args.output)
    todo = [pr for pr in pairs if pr.name not in done]
    print(f"pairs: {len(pairs)}  done: {len(done)}  todo: {len(todo)}  -> {args.output}")
    if not todo:
        return

    train_feats, train_labels, test_feats, test_labels = load_features(cfg, args)

    ensure_dir(os.path.dirname(os.path.abspath(args.output)))
    new_file = not os.path.exists(args.output) or os.path.getsize(args.output) == 0
    t0 = time.time()
    with open(args.output, "a", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new_file:
            wr.writeheader()
        for pr in tqdm(todo, unit="pair"):
            ctx = prepare_pair_context(pr, train_feats, train_labels, test_feats, test_labels,
                                       lambda_multiplier=1e-2, w1_multiplier=W1_MULTIPLIER)
            meta = dict(head_mode="single", weight_mode="raw",
                        lam_w1=_adaptive_reg(ctx.X1_train_fh, multiplier=W1_MULTIPLIER))
            for row in run_pair(ctx, meta):
                wr.writerow(row)
            fh.flush()
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
