#!/usr/bin/env python3
"""
Experiment 1 sweep: continual learning across CIFAR-100 task pairs.

Iterates over:
  - Task pairs: 190 unordered superclass pairs + 50 random fine-class pairs
  - Budget fractions: default [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
  - Selection methods: random, residual, novelty
  - Seeds: default 5

Writes one row per (pair, budget, method, seed) to a single CSV. The
script is resumable: rerunning with the same --output picks up where a
previous run left off, keyed on (pair_name, budget, method, seed).

The pair-level work (PCA, W1 training, rho_a/b computation, scoring all
Task 2 samples) is invariant across (budget, method, seed) and is done
ONCE per pair. Only the cheap per-condition step (select, train W2,
evaluate) repeats. This makes the 33600-condition sweep tractable on
a single process.

Usage:
    # Quick count check (no cache loaded)
    python scripts/run_sweep_exp1.py --dry-run

    # Smoke test
    python scripts/run_sweep_exp1.py \\
        --limit-pairs 2 --budgets 0.1 0.5 --n-seeds 1 \\
        --output results/exp1_sweep_smoke.csv

    # Full sweep
    python scripts/run_sweep_exp1.py --output results/exp1_sweep.csv
"""

import argparse
import csv
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple  # noqa: F811

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from tqdm import tqdm

from src.utils import load_config, set_seed, ensure_dir
from src.data import (
    TaskPair,
    TaskSplit,
    generate_all_superclass_pairs,
    generate_random_pairs,
    get_task_data,
    get_full_head_targets,
)
from src.subspace import (
    estimate_rho_a,
    estimate_rho_b,
    estimate_rho_a_corrected,
)
from src.scores import compute_all_scores
from src.selection import run_selection, apply_selection
from src.training import train_from_zero, train_sequential, _adaptive_reg
from src.evaluation import evaluate_continual


# =====================================================================
# Configuration constants
# =====================================================================

DEFAULT_METHODS = ["random", "residual", "novelty"]
DEFAULT_BUDGETS = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]
DEFAULT_N_SEEDS = 5
DEFAULT_PCA_RANK = 50
RHO_A_THRESHOLD = 0.3

CSV_COLUMNS: List[str] = [
    "pair_name", "task1", "task2", "pair_type", "head_mode", "ridge_schedule", "lambda_multiplier",
    "rho_a", "rho_a_raw", "rho_b", "eta_s", "regime",
    "budget", "method", "seed",
    "eps1_W0", "eps1_W1", "eps1_W2",
    "eps2_W0", "eps2_W1", "eps2_W2",
    "retention", "task2_perf", "transfer", "joint_J",
    "acc1_W1", "acc1_W2", "acc2_W2",
    "eps2_W2_train", "eps1_W2_train",
]

RESUME_KEY: Tuple[str, ...] = ("pair_name", "budget", "method", "seed", "head_mode", "ridge_schedule")


# =====================================================================
# Pair context: everything invariant across (budget, method, seed)
# =====================================================================

@dataclass
class PairContext:
    pair_name: str
    pair_type: str
    task1_label: str
    task2_label: str

    # Training data for Task 1 (for train-side retention MSE)
    X1_train_fh: torch.Tensor
    Y1_train_fh: torch.Tensor

    # Training pool for Task 2 (selection happens over this)
    X2_train_fh: torch.Tensor
    Y2_train_fh: torch.Tensor
    N2: int

    # Test data
    X1_test_fh: torch.Tensor
    Y1_test_fh: torch.Tensor
    y1_local_test: torch.Tensor
    X2_test_fh: torch.Tensor
    Y2_test_fh: torch.Tensor
    y2_local_test: torch.Tensor

    task1_offset: int
    task2_offset: int
    n_classes_1: int
    n_classes_2: int

    # Head after Task 1 training
    W1: torch.Tensor

    # Subspace quantities
    rho_a: float          # corrected (used for eta_s and regime)
    rho_a_raw: float      # mean of all k, for logging
    rho_b: float
    eta_s: float
    regime: str

    # Fixed ridge lambda computed on full Task 2 features (None = adaptive)
    ridge_lambda: Optional[float] = None

    # All scores for Task 2 training samples (dict: name -> [N2] tensor)
    all_scores: Dict[str, torch.Tensor] = field(default_factory=dict)


def _pair_type_labels(pair: TaskPair, pair_type: str) -> Tuple[str, str]:
    """Return (task1, task2) identifier strings for the CSV."""
    if pair_type == "superclass" and "__vs__" in pair.name:
        sc1, sc2 = pair.name.split("__vs__")
        return sc1, sc2
    # Random pairs (or anything else): use the inner TaskSplit names.
    return pair.task1.name, pair.task2.name


PAIR_CTX_SEED = 0  # fixed seed for pair-level work (PCA randomized SVD etc.)


def prepare_pair_context(
    pair: TaskPair,
    pair_type: str,
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    pca_rank: int = DEFAULT_PCA_RANK,
    ridge_schedule: str = "fixed",
    lambda_multiplier: float = 1e-2,
    w1_multiplier: float = 1e-2,
) -> PairContext:
    """Do all the work that's invariant across (budget, method, seed).

    w1_multiplier: ridge multiplier for the task-1 head (lambda_1 =
    w1_multiplier * tr(X1^T X1) / D). 1e-2 reproduces the main sweep;
    the reweighting experiment uses 1e-3 (paper-experiment convention).

    Uses a fixed seed so sklearn's randomized-SVD PCA (and any other
    stochastic step in the pair-level pipeline) is reproducible across
    runs and matches the behaviour of run_pairs.py when called with
    --seed 0. Per-condition stochasticity comes from set_seed(seed)
    inside run_one_condition.
    """
    set_seed(PAIR_CTX_SEED)
    C = pair.n_output_neurons

    # Task data for subspace analysis (raw features, ignoring labels)
    X1_train, _, _ = get_task_data(train_feats, train_labels, pair.task1)
    X2_train, _, _ = get_task_data(train_feats, train_labels, pair.task2)

    # Full-head targets for training / evaluation
    X1_train_fh, Y1_train_fh = get_full_head_targets(
        train_feats, train_labels, pair.task1, C)
    X2_train_fh, Y2_train_fh = get_full_head_targets(
        train_feats, train_labels, pair.task2, C)
    X1_test_fh, Y1_test_fh = get_full_head_targets(
        test_feats, test_labels, pair.task1, C)
    X2_test_fh, Y2_test_fh = get_full_head_targets(
        test_feats, test_labels, pair.task2, C)

    # Local labels for accuracy computation
    _, y1_local_test, _ = get_task_data(test_feats, test_labels, pair.task1)
    _, y2_local_test, _ = get_task_data(test_feats, test_labels, pair.task2)

    # Fixed ridge: lambda from full Task 2 features (invariant to selection)
    ridge_lambda = _adaptive_reg(X2_train_fh, multiplier=lambda_multiplier) if ridge_schedule == "fixed" else None

    # Train W1 on Task 1 (ridge toward 0, w1_multiplier * tr(X1^T X1) / D)
    W1 = train_from_zero(X1_train_fh, Y1_train_fh,
                         ridge_lambda=_adaptive_reg(X1_train_fh, multiplier=w1_multiplier))

    # Subspace analysis
    rho_a_raw, canonical_corrs, V1_np, _ = estimate_rho_a(X1_train, X2_train, pca_rank)
    rho_a = estimate_rho_a_corrected(canonical_corrs, threshold=RHO_A_THRESHOLD)
    V1 = torch.from_numpy(V1_np).float()

    # rho_b: train an independent W2 from scratch for head alignment
    W2_independent = train_from_zero(X2_train_fh, Y2_train_fh, ridge_lambda=ridge_lambda)
    rho_b = estimate_rho_b(W1, W2_independent, V1_np)

    eta_s = 1.0 - 2.0 * rho_a * rho_b + rho_a ** 2
    regime = "catastrophic" if rho_b < rho_a / 2 else "benign"

    # Score all Task 2 samples (invariant across budget / method / seed)
    all_scores = compute_all_scores(X2_train_fh, Y2_train_fh, W1, V1)

    # Neuron offsets for accuracy
    t1_offset = min(pair.task1.local_labels.values())
    t2_offset = min(pair.task2.local_labels.values())

    task1_label, task2_label = _pair_type_labels(pair, pair_type)

    return PairContext(
        pair_name=pair.name,
        pair_type=pair_type,
        task1_label=task1_label,
        task2_label=task2_label,
        X1_train_fh=X1_train_fh,
        Y1_train_fh=Y1_train_fh,
        X2_train_fh=X2_train_fh,
        Y2_train_fh=Y2_train_fh,
        N2=X2_train_fh.shape[0],
        X1_test_fh=X1_test_fh,
        Y1_test_fh=Y1_test_fh,
        y1_local_test=y1_local_test,
        X2_test_fh=X2_test_fh,
        Y2_test_fh=Y2_test_fh,
        y2_local_test=y2_local_test,
        task1_offset=t1_offset,
        task2_offset=t2_offset,
        n_classes_1=pair.task1.n_classes,
        n_classes_2=pair.task2.n_classes,
        W1=W1,
        rho_a=rho_a,
        rho_a_raw=rho_a_raw,
        rho_b=rho_b,
        eta_s=eta_s,
        regime=regime,
        ridge_lambda=ridge_lambda,
        all_scores=all_scores,
    )


# =====================================================================
# Per-condition inner loop
# =====================================================================

def run_one_condition(
    ctx: PairContext,
    budget: float,
    method: str,
    seed: int,
    head_mode: str = "multi",
    ridge_schedule: str = "fixed",
    lambda_multiplier: float = 1e-2,
) -> Dict:
    """Run one (budget, method, seed) condition on a prepared pair context."""
    set_seed(seed)

    k = max(1, int(budget * ctx.N2))
    indices, _ = run_selection(ctx.all_scores, method, k, seed=seed)
    X2_sel, Y2_sel = apply_selection(ctx.X2_train_fh, ctx.Y2_train_fh, indices)

    W2 = train_sequential(ctx.W1, X2_sel, Y2_sel, ridge_lambda=ctx.ridge_lambda)

    metrics = evaluate_continual(
        W1=ctx.W1, W2=W2,
        X1_test=ctx.X1_test_fh, Y1_test=ctx.Y1_test_fh, y1_local=ctx.y1_local_test,
        X2_test=ctx.X2_test_fh, Y2_test=ctx.Y2_test_fh, y2_local=ctx.y2_local_test,
        task1_offset=ctx.task1_offset, task2_offset=ctx.task2_offset,
        n_classes_1=ctx.n_classes_1, n_classes_2=ctx.n_classes_2,
        X2_train=X2_sel, Y2_train=Y2_sel,
        X1_train=ctx.X1_train_fh, Y1_train=ctx.Y1_train_fh,
    )

    return {
        "pair_name":  ctx.pair_name,
        "task1":      ctx.task1_label,
        "task2":      ctx.task2_label,
        "pair_type":  ctx.pair_type,
        "head_mode":  head_mode,
        "ridge_schedule": ridge_schedule,
        "lambda_multiplier": lambda_multiplier,
        "rho_a":      ctx.rho_a,
        "rho_a_raw":  ctx.rho_a_raw,
        "rho_b":      ctx.rho_b,
        "eta_s":      ctx.eta_s,
        "regime":     ctx.regime,
        "budget":     budget,
        "method":     method,
        "seed":       seed,
        "eps1_W0":    metrics.task1_loss_baseline,
        "eps1_W1":    metrics.task1_loss_before,
        "eps1_W2":    metrics.task1_loss_after,
        "eps2_W0":    metrics.task2_loss_baseline,
        "eps2_W1":    metrics.task2_loss_before,
        "eps2_W2":    metrics.task2_loss_after,
        "retention":  metrics.retention,
        "task2_perf": metrics.task2_perf,
        "transfer":   metrics.transfer,
        "joint_J":    metrics.joint_J,
        "acc1_W1":    metrics.task1_acc_before,
        "acc1_W2":    metrics.task1_acc_after,
        "acc2_W2":    metrics.task2_acc_after,
        "eps2_W2_train": metrics.task2_train_loss,
        "eps1_W2_train": metrics.task1_train_loss,
    }


# =====================================================================
# CSV append + checkpointing
# =====================================================================

class CSVAppender:
    """Incrementally append rows to a CSV. Writes header on first row."""

    def __init__(self, path: str, columns: List[str]):
        self.path = path
        self.columns = columns
        ensure_dir(os.path.dirname(os.path.abspath(path)) or ".")
        self._needs_header = not os.path.exists(path) or os.path.getsize(path) == 0
        self._fh = open(path, "a", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=columns, extrasaction="ignore")
        if self._needs_header:
            self._writer.writeheader()
            self._fh.flush()
            self._needs_header = False

    def append(self, row: Dict) -> None:
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def load_completed_keys(path: str) -> Set[Tuple]:
    """Read the existing CSV (if any) and return the set of completed keys."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    done: Set[Tuple] = set()
    with open(path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                key = (
                    row["pair_name"],
                    float(row["budget"]),
                    row["method"],
                    int(row["seed"]),
                    row.get("head_mode", "multi"),
                    row.get("ridge_schedule", "adaptive"),
                )
            except (KeyError, ValueError):
                # Corrupt / old-schema row -- skip safely.
                continue
            done.add(key)
    return done


# =====================================================================
# Condition construction
# =====================================================================

def _as_single_head(pair: TaskPair) -> TaskPair:
    """Rebuild a TaskPair with single_head readout (shared neurons)."""
    return TaskPair(
        name=pair.name,
        task1=TaskSplit(name=pair.task1.name, fine_classes=pair.task1.fine_classes),
        task2=TaskSplit(name=pair.task2.name, fine_classes=pair.task2.fine_classes),
        readout_config="single_head",
    )


def build_pair_list(args) -> List[Tuple[str, TaskPair]]:
    pairs: List[Tuple[str, TaskPair]] = []
    if not args.random_only:
        for p in generate_all_superclass_pairs():
            pairs.append(("superclass", p))
    if not args.superclass_only:
        for p in generate_random_pairs(n_pairs=200, classes_per_task=5, seed=0):
            pairs.append(("random", p))
    if args.limit_pairs is not None:
        pairs = pairs[: args.limit_pairs]
    if args.head_mode == "single":
        pairs = [(pt, _as_single_head(p)) for pt, p in pairs]
    return pairs


def pair_fully_done(
    pair_name: str,
    budgets: List[float],
    methods: List[str],
    seeds: List[int],
    done: Set[Tuple],
    head_mode: str = "multi",
    ridge_schedule: str = "fixed",
) -> bool:
    for b in budgets:
        for m in methods:
            for s in seeds:
                if (pair_name, float(b), m, int(s), head_mode, ridge_schedule) not in done:
                    return False
    return True


# =====================================================================
# Main
# =====================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Experiment 1 sweep runner")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--output", default="results/exp1_sweep.csv",
                   help="CSV output path (resumable)")
    p.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--budgets", nargs="+", type=float, default=DEFAULT_BUDGETS)
    p.add_argument("--pca-rank", type=int, default=DEFAULT_PCA_RANK)
    p.add_argument("--superclass-only", action="store_true")
    p.add_argument("--random-only", action="store_true")
    p.add_argument("--limit-pairs", type=int, default=None,
                   help="Cap the number of pairs (for smoke tests)")
    p.add_argument("--head-mode", default="multi",
                   choices=["multi", "single"],
                   help="multi = disjoint head (default), single = shared head")
    p.add_argument("--ridge-schedule", default="fixed",
                   choices=["fixed", "adaptive"],
                   help="fixed = ridge from full X2 (default), adaptive = ridge from selected subset")
    p.add_argument("--lambda-multiplier", type=float, default=None,
                   help="Ridge multiplier (default: 1e-2)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print condition counts and exit; no cache load")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()

    # Uniform lambda default (1e-2 for both head modes)
    if args.lambda_multiplier is None:
        args.lambda_multiplier = 1e-2

    cfg = load_config(args.config)
    pairs = build_pair_list(args)
    budgets = list(args.budgets)
    methods = list(args.methods)
    seeds = list(range(args.n_seeds))

    total_conditions = len(pairs) * len(budgets) * len(methods) * len(seeds)

    superclass_n = sum(1 for pt, _ in pairs if pt == "superclass")
    random_n = sum(1 for pt, _ in pairs if pt == "random")

    # Always show the plan summary
    print("=" * 60)
    print("Experiment 1 sweep")
    print("=" * 60)
    print(f"  pairs:      {len(pairs):>6}  ({superclass_n} superclass + {random_n} random)")
    print(f"  budgets:    {len(budgets):>6}  {budgets}")
    print(f"  methods:    {len(methods):>6}  {methods}")
    print(f"  seeds:      {len(seeds):>6}  {seeds}")
    print(f"  conditions: {total_conditions:>6}")
    print(f"  head_mode:  {args.head_mode}")
    print(f"  ridge:      {args.ridge_schedule}")
    print(f"  lambda_mul: {args.lambda_multiplier:.0e}")
    print(f"  output:     {args.output}")

    done_keys = load_completed_keys(args.output)
    print(f"  already completed: {len(done_keys)}")
    print(f"  remaining:         {total_conditions - len(done_keys)}")
    print("=" * 60)

    if args.dry_run:
        return

    # Load feature cache ONCE
    cache_path = cfg["paths"]["feature_cache"]
    print(f"Loading feature cache from {cache_path} ...")
    cache = torch.load(cache_path, weights_only=False)
    train_feats = cache["train_features"].float()
    train_labels = cache["train_labels"]
    test_feats = cache["test_features"].float()
    test_labels = cache["test_labels"]
    print(f"  train: {tuple(train_feats.shape)}, test: {tuple(test_feats.shape)}")

    writer = CSVAppender(args.output, CSV_COLUMNS)
    t_start = time.time()
    n_new = 0

    try:
        pbar_pairs = tqdm(pairs, desc="pairs", unit="pair")
        for pair_type, pair in pbar_pairs:
            pbar_pairs.set_postfix_str(pair.name[:40])

            # Skip the pair entirely if all (budget, method, seed) are done
            if pair_fully_done(pair.name, budgets, methods, seeds, done_keys,
                               head_mode=args.head_mode,
                               ridge_schedule=args.ridge_schedule):
                continue

            try:
                ctx = prepare_pair_context(
                    pair, pair_type,
                    train_feats, train_labels, test_feats, test_labels,
                    pca_rank=args.pca_rank,
                    ridge_schedule=args.ridge_schedule,
                    lambda_multiplier=args.lambda_multiplier,
                )
            except Exception as e:
                print(f"\n[WARN] prepare_pair_context failed for {pair.name}: {e}")
                continue

            inner_total = len(budgets) * len(methods) * len(seeds)
            pbar_inner = tqdm(
                total=inner_total,
                desc=pair.name[:30],
                leave=False,
                unit="cond",
            )
            for budget in budgets:
                for method in methods:
                    for seed in seeds:
                        key = (pair.name, float(budget), method, int(seed),
                               args.head_mode, args.ridge_schedule)
                        if key in done_keys:
                            pbar_inner.update(1)
                            continue
                        try:
                            row = run_one_condition(ctx, budget, method, seed,
                                                    head_mode=args.head_mode,
                                                    ridge_schedule=args.ridge_schedule,
                                                    lambda_multiplier=args.lambda_multiplier)
                        except Exception as e:
                            print(f"\n[WARN] condition failed: {key} -- {e}")
                            pbar_inner.update(1)
                            continue
                        writer.append(row)
                        done_keys.add(key)
                        n_new += 1
                        pbar_inner.update(1)
            pbar_inner.close()
    finally:
        writer.close()

    elapsed = time.time() - t_start
    print(f"Done. Wrote {n_new} new rows in {elapsed:.1f}s "
          f"(avg {elapsed / max(n_new, 1) * 1000:.1f} ms/condition).")


if __name__ == "__main__":
    main()
