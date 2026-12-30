#!/usr/bin/env python3
"""
Lambda sweeps for HARD selection at budgets B in {0.7, 0.5, 0.3}, for the
matched-eps2 gap analysis (companion of run_reweight_sweep.py).

Per (pair, B, rule):
  novelty / residual : top-k task-2 train samples by PERCENTILE RANK of the
                       score (k = int(B * N2))
  uniform-at-B       : uniform random subset of size k, ONE fixed seed per pair,
                       seed = pair index (randpair_s<i> -> seed i)
Then the anchored ridge sweep on the selected subset with the dense grid and
the exact lambda = inf / 0 brackets, keeping the PAIR-LEVEL lambda_ref
(1e-2 tr(X2_full^T X2_full)/D) so rules are comparable.

Seed-sensitivity block: for the first SENS_N_PAIRS pairs, uniform-at-B at
B = 0.3 is repeated with seeds SENS_SEEDS (summarised by plot_selection_gap.py
in results/reweight/selection_seed_sensitivity.csv).

Same conventions as run_reweight_sweep.py: single shared 5-neuron
head, W1 ridge 1e-3 tr(X1^T X1)/D, lambda_ref = 1e-2 tr(X2^T X2)/D.

Output: results/reweight/selection_sweep.csv (nothing from the reweighting
analysis is touched).

Not resumable: the output is rewritten from scratch on every run.

--classes-per-task is that of run_reweight_sweep.py; --budgets replaces the list of budgets (the seed-sensitivity block runs only
if 0.3 is among them). The defaults are the setting above.

Usage:
    python scripts_linear_cifar/run_selection_sweep.py                  # 50 pairs
    python scripts_linear_cifar/run_selection_sweep.py --limit-pairs 2  # smoke
"""

import argparse
import csv
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from tqdm import tqdm

from src.utils import load_config, ensure_dir
from src.data import generate_random_pairs
from src.selection import select_random
from src.training import _adaptive_reg
from src.reweight import percentile_ranks, uniform_weights
from src.plot_utils import SCORE_RULES
from src.pair_context import prepare_pair_context, load_feature_cache
from run_reweight_sweep import sweep_rows, COLUMNS, N_PAIRS, add_setting_args

BUDGETS = [0.7, 0.5, 0.3]
SENS_N_PAIRS = 5
SENS_BUDGET = 0.3
SENS_SEEDS = [1000, 2000, 3000]
OUT_CSV = "results/reweight/selection_sweep.csv"


def topk_by_rank(scores, k):
    """Indices of the k largest percentile ranks (ties: average ranks, then torch.topk order)."""
    u = torch.from_numpy(percentile_ranks(scores))
    return torch.topk(u, k).indices


def run_pair(ctx, pair_index, meta, sens=False, budgets=BUDGETS):
    X, Y = ctx.X2_train_fh, ctx.Y2_train_fh
    N = X.shape[0]
    rows = []
    for B in budgets:
        k = max(1, int(B * N))
        idx = select_random(N, k, seed=pair_index)
        rows += sweep_rows(ctx, "budget", "uniform", 0.0, B, pair_index, X[idx], Y[idx], uniform_weights(k), meta)
        for rule in SCORE_RULES:
            idx = topk_by_rank(ctx.all_scores[rule], k)
            rows += sweep_rows(ctx, "budget", rule, 0.0, B, 0, X[idx], Y[idx], uniform_weights(k), meta)
    if sens:
        k = max(1, int(SENS_BUDGET * N))
        for s in SENS_SEEDS:
            idx = select_random(N, k, seed=s)
            rows += sweep_rows(ctx, "budget", "uniform", 0.0, SENS_BUDGET, s, X[idx], Y[idx], uniform_weights(k), meta)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--output", default=OUT_CSV)
    p.add_argument("--w1-multiplier", type=float, default=1e-3)
    p.add_argument("--limit-pairs", type=int, default=None, help="first N pairs only (smoke)")
    p.add_argument("--budgets", type=float, nargs="+", default=BUDGETS,
                   help="hard-selection budgets (default 0.7 0.5 0.3)")
    add_setting_args(p)
    args = p.parse_args()

    cfg = load_config(args.config)
    pairs = generate_random_pairs(n_pairs=N_PAIRS, classes_per_task=args.classes_per_task, seed=0)
    if args.limit_pairs is not None:
        pairs = pairs[: args.limit_pairs]

    trf, trl, tef, tel = load_feature_cache(cfg["paths"]["feature_cache"])
    sens_on = SENS_BUDGET in args.budgets

    ensure_dir(os.path.dirname(os.path.abspath(args.output)))
    t0 = time.time()
    with open(args.output, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        wr.writeheader()
        for i, pr in enumerate(tqdm(pairs, unit="pair")):
            assert pr.name == f"randpair_s{i}"
            ctx = prepare_pair_context(pr, trf, trl, tef, tel,
                                       lambda_multiplier=1e-2, w1_multiplier=args.w1_multiplier)
            meta = dict(head_mode="single", weight_mode="topk_rank",
                        lam_w1=_adaptive_reg(ctx.X1_train_fh, multiplier=args.w1_multiplier))
            for row in run_pair(ctx, i, meta, sens=(sens_on and i < SENS_N_PAIRS), budgets=args.budgets):
                wr.writerow(row)
            fh.flush()
    print(f"done in {time.time() - t0:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
