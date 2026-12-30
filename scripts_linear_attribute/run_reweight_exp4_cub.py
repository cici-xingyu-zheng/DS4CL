#!/usr/bin/env python3
"""
Soft-reweighting counterpart of Experiment 4 (CUB-200, cross-supergroup +
cross-attribute): the FULL task-2 set (budget 1.0) with per-sample weights
w ∝ score^beta (mean 1), solved by the weighted anchored ridge
    W(lam) = argmin_W sum_i w_i ||W phi_i - y_i||^2 + lam ||W - W1||_F^2
at lam = lam_ratio * lam_ref, lam_ref = 1e-2 tr(X2^T X2)/D (pair level; at
budget 1.0 this equals the sweep's _adaptive_reg, so lam_ratio = 1 is the
Fig6 operating point).

Everything upstream of the solve (feature projection, supergroup data, PCA,
W1 with multiplier 1e-2, K-dim attribute targets, scores, rho_a / rho_b,
partner sampling) is imported from run_sweep_exp4_cub.py unchanged, so with
the same PYTHONHASHSEED the (A, B, partner) conditions are identical to the
hard-selection sweep and the two CSVs bin onto the same (rho_a, rho_b) grid.

Methods: "uniform" (w = 1), "score_c_norm" (novelty), "score_a_norm"
(residual). Scores are the sweep's own compute_all_scores outputs.

Output CSV mirrors the exp4 schema (budget = 1.0, seed = 0 constant) plus
beta, lam_ratio, lam, neff_frac. Resumable, keyed on
(supergroup_A, supergroup_B, attr_group_pair, partner_idx, method, beta, lam_ratio).

The enumeration helpers (add_common_args, load_features, iter_pair_contexts)
are shared with run_matched_eps2_cub.py.

Usage:
    PYTHONHASHSEED=0 python scripts_linear_attribute/run_reweight_exp4_cub.py \\
        --cub-dir data/CUB_200_2011/CUB_200_2011 --model dino_vits16 \\
        --output results/attribute/cub200_reweight_fixed_lambda.csv
"""

import argparse
import csv
import os
import sys
import time
import zlib
from typing import Dict, Iterator, List, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import torch
from tqdm import tqdm

from src.backbone import add_model_args, resolve_cache_args
from src.data_cub import (
    load_class_attributes, parse_attribute_groups, get_k_dim_attribute_targets,
)
from src.evaluation import evaluate_continual
from src.reweight import (
    lambda_ref, weighted_spectrum, solve_anchored, raw_power_weights,
    uniform_weights, effective_sample_size,
)
from src.scores import compute_all_scores
from src.subspace import estimate_rho_a, estimate_rho_a_corrected, estimate_rho_b
from src.training import train_from_zero
from src.utils import set_seed

from run_sweep_exp4_cub import (
    DEFAULT_OUTPUT_DIM, DEFAULT_PCA_RANK, DEFAULT_N_PARTNERS, DEFAULT_PARTNER_SEED,
    DEFAULT_N_RANDOM_GROUPS, DEFAULT_RANDOM_SIZE, RHO_A_THRESHOLD, PAIR_CTX_SEED,
    CSVAppender, compute_global_pca_proj, compute_supergroup_pca,
    prepare_supergroup_data, prepare_cross_pair_context,
    enumerate_all_partners, sample_partners, resolve_task_a_groups,
    build_superclass_list,
)

DEFAULT_METHODS = ["uniform", "score_c_norm", "score_a_norm"]
DEFAULT_BETAS = [1.0]
DEFAULT_LAM_RATIOS = [1.0]
RULE_SCORE = {"score_c_norm": "score_c_norm", "score_a_norm": "score_a_norm",
              "novelty": "score_c_norm", "residual": "score_a_norm"}

CSV_COLUMNS: List[str] = [
    "supergroup_A", "supergroup_B",
    "attr_group_A", "attr_group_B", "attr_group_pair",
    "output_dim", "binarize",
    "rho_a", "rho_a_raw", "rho_b", "eta_s", "regime",
    "partner_idx",
    "budget", "method", "seed",
    "beta", "lam_ratio", "lam", "lam_ref", "neff_frac",
    "eps1_W0", "eps1_W1", "eps1_W2",
    "eps2_W0", "eps2_W1", "eps2_W2",
    "retention", "task2_perf", "transfer", "joint_J",
    "delta_W_norm", "N2",
]


# ---------------------------------------------------------------------
# Shared enumeration (also used by run_matched_eps2_cub.py)
# ---------------------------------------------------------------------

def add_common_args(p: argparse.ArgumentParser) -> None:
    """Feature / task / partner flags, same names and defaults as run_sweep_exp4_cub.py."""
    add_model_args(p, dataset="cub")
    p.add_argument("--cub-dir", default="data/CUB_200_2011/CUB_200_2011")
    p.add_argument("--output-dim", type=int, default=DEFAULT_OUTPUT_DIM)
    p.add_argument("--pca-rank", type=int, default=DEFAULT_PCA_RANK)
    p.add_argument("--pca-proj-dim", type=lambda s: None if s.lower() == "none" else int(s),
                   default=100)
    p.add_argument("--binarize", action="store_true")
    p.add_argument("--rho-a-threshold", type=float, default=RHO_A_THRESHOLD)
    p.add_argument("--supergroup-names", nargs="+", default=None)
    p.add_argument("--limit-superclasses", type=int, default=None)
    p.add_argument("--all-groups", action="store_true")
    p.add_argument("--same-attr-group", action="store_true",
                   help="Task B regresses onto the SAME attribute group as Task A, so both "
                        "tasks share the identical output dimensions and only the species "
                        "differ. Default is the cross-attribute exp4 design.")
    p.add_argument("--col-shuffle-grades", nargs="+", type=int, default=None,
                   help="column-shuffle task 2's targets: each context draws d from these "
                        "grades (equal shares; 0 = unshuffled) and routes d of the K outputs "
                        "through one random cycle, so output j reports the class's value of "
                        "another output's attribute. rho_b, eta_s, regime and the scores are "
                        "recomputed; attr_group_B gets a '|col<d>' suffix. Use with "
                        "--same-attr-group for the AwA2-style design.")
    p.add_argument("--score-rank", type=int, default=None,
                   help="rank of the task-1 PCA subspace the novelty score projects out "
                        "(default: --pca-rank). rho_a / rho_b keep --pca-rank; the residual "
                        "score does not use the subspace.")
    p.add_argument("--min-group-size", type=int, default=None)
    p.add_argument("--limit-attr-groups", type=int, default=None)
    p.add_argument("--exhaustive", action="store_true")
    p.add_argument("--n-partners", type=int, default=DEFAULT_N_PARTNERS)
    p.add_argument("--partner-seed", type=int, default=DEFAULT_PARTNER_SEED)
    p.add_argument("--random", action="store_true")
    p.add_argument("--random-size", type=int, default=DEFAULT_RANDOM_SIZE)
    p.add_argument("--n-random-groups", type=int, default=DEFAULT_N_RANDOM_GROUPS)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--verbose", action="store_true")


def warn_hashseed(args) -> None:
    if os.environ.get("PYTHONHASHSEED") is None and not args.exhaustive:
        print("[WARN] PYTHONHASHSEED is not set: partner sampling in run_sweep_exp4_cub."
              "sample_partners uses Python's randomized str hash, so the partner set "
              "will not match another run. Set PYTHONHASHSEED=0 to match the Fig6 sweep.")


def plan(args) -> Tuple[List[str], object, List[Tuple[str, List[int]]], int]:
    """(superclasses, random_groups_or_None, qualifying attr groups, partners per (A, gA))."""
    superclasses, random_groups = build_superclass_list(args)
    attr_groups = parse_attribute_groups(args.cub_dir)
    qualifying = resolve_task_a_groups(args, attr_groups)
    n_partners_per = ((len(superclasses) - 1) * (len(qualifying) - 1)
                      if args.exhaustive else args.n_partners)
    return superclasses, random_groups, qualifying, n_partners_per


def load_features(args):
    """Feature cache + the sweep's global PCA projection. Returns (train_X, train_y, test_X, test_y)."""
    cache_path = resolve_cache_args(args, dataset="cub")
    print(f"Loading feature cache from {cache_path} ...")
    cache = torch.load(cache_path, weights_only=False)
    train_feats, train_labels = cache["train_features"].float(), cache["train_labels"]
    test_feats, test_labels = cache["test_features"].float(), cache["test_labels"]
    if args.pca_proj_dim is not None and args.pca_proj_dim < train_feats.shape[1]:
        if args.pca_proj_dim < args.pca_rank:
            args.pca_rank = args.pca_proj_dim
        proj = compute_global_pca_proj(train_feats, args.pca_proj_dim)
        train_feats, test_feats = train_feats @ proj, test_feats @ proj
    return train_feats, train_labels, test_feats, test_labels


def iter_pair_contexts(args, feats, superclasses, random_groups, qualifying,
                       attributes) -> Iterator[Tuple[object, int]]:
    """Yield (CrossPairContext, partner_idx) exactly as run_sweep_exp4_cub.main does."""
    train_feats, train_labels, test_feats, test_labels = feats
    sg_cache: Dict = {}
    pca_cache: Dict = {}
    w1_cache: Dict = {}
    rho_a_cache: Dict = {}

    def sg(name):
        if name not in sg_cache:
            sg_cache[name] = prepare_supergroup_data(
                name, train_feats, train_labels, test_feats, test_labels,
                species_list=random_groups[name] if random_groups else None)
        return sg_cache[name]

    for sc_A in tqdm(superclasses, desc="superclasses", unit="sc"):
        sg_A = sg(sc_A)
        if sc_A not in pca_cache:
            pca_cache[sc_A] = compute_supergroup_pca(sg_A, args.pca_rank)
        V1, V1_np = pca_cache[sc_A]
        for gA, gA_idx in qualifying:
            if (sc_A, gA) not in w1_cache:
                set_seed(PAIR_CTX_SEED)
                Y1_tr, _ = get_k_dim_attribute_targets(sg_A.labels_train, attributes, gA_idx,
                                                       k=args.output_dim, seed=PAIR_CTX_SEED)
                Y1_te, _ = get_k_dim_attribute_targets(sg_A.labels_test, attributes, gA_idx,
                                                       k=args.output_dim, seed=PAIR_CTX_SEED)
                W1 = train_from_zero(sg_A.X_train, Y1_tr)     # multiplier 1e-2, as in the sweep
                w1_cache[(sc_A, gA)] = (W1, Y1_tr, Y1_te)
            W1, Y1_tr, Y1_te = w1_cache[(sc_A, gA)]
            same = getattr(args, "same_attr_group", False)
            partners = (enumerate_all_partners(sc_A, gA, superclasses, qualifying, same)
                        if args.exhaustive else
                        sample_partners(sc_A, gA, superclasses, qualifying,
                                        args.n_partners, args.partner_seed, same))
            for p_idx, sc_B, gB, gB_idx in partners:
                sg_B = sg(sc_B)
                if (sc_A, sc_B) not in rho_a_cache:
                    set_seed(PAIR_CTX_SEED)
                    rho_a_raw, cc, _, _ = estimate_rho_a(sg_A.X_train, sg_B.X_train, k=args.pca_rank)
                    rho_a_cache[(sc_A, sc_B)] = (estimate_rho_a_corrected(cc, args.rho_a_threshold), rho_a_raw, cc)
                rho_a, rho_a_raw, cc = rho_a_cache[(sc_A, sc_B)]
                try:
                    ctx = prepare_cross_pair_context(
                        sg_A, sg_B, V1, V1_np, W1, Y1_tr, Y1_te, gA, gB, gB_idx,
                        rho_a, rho_a_raw, attributes,
                        output_dim=args.output_dim, binarize=args.binarize)
                except Exception as e:
                    print(f"\n[WARN] context failed for {sc_A}/{gA} -> {sc_B}/{gB}: {e}")
                    continue
                ctx.canonical_corrs = cc          # the spectrum behind rho_a (one per group pair)
                grades = getattr(args, "col_shuffle_grades", None)
                if grades:
                    col_shuffle(ctx, grades, f"{sc_A}|{gA}|{sc_B}|{gB}|{p_idx}")
                sr = getattr(args, "score_rank", None)
                if sr is not None and sr != args.pca_rank:
                    if (sc_A, sr) not in pca_cache:
                        pca_cache[(sc_A, sr)] = compute_supergroup_pca(sg_A, sr)
                    ctx.all_scores = compute_all_scores(ctx.X2_train, ctx.Y2_train, ctx.W1,
                                                        pca_cache[(sc_A, sr)][0])
                yield ctx, p_idx


def col_shuffle(ctx, grades, key) -> None:
    """Column-shuffle task 2's targets in place (see --col-shuffle-grades). The draw is
    seeded from the context identity with crc32, not hash(), so it is reproducible."""
    rng = np.random.RandomState(zlib.crc32(key.encode()) % (2 ** 31))
    K = ctx.Y2_train.shape[1]
    d = int(rng.choice(grades))
    if d:
        order = rng.permutation(K)[:d]
        src = list(range(K))
        for i in range(d):
            src[order[i]] = order[(i + 1) % d]
        ctx.Y2_train, ctx.Y2_test = ctx.Y2_train[:, src], ctx.Y2_test[:, src]
        set_seed(PAIR_CTX_SEED)
        W2 = train_from_zero(ctx.X2_train, ctx.Y2_train)
        ctx.rho_b = estimate_rho_b(ctx.W1, W2, ctx.V1_np)
        ctx.eta_s = 1.0 - 2.0 * ctx.rho_a * ctx.rho_b + ctx.rho_a ** 2
        ctx.regime = "catastrophic" if ctx.rho_b < ctx.rho_a / 2.0 else "benign"
        ctx.all_scores = compute_all_scores(ctx.X2_train, ctx.Y2_train, ctx.W1, ctx.V1)
    ctx.attr_group_B = f"{ctx.attr_group_B}|col{d}"


def ctx_identity(ctx, partner_idx) -> Dict:
    return {
        "supergroup_A": ctx.supergroup_A, "supergroup_B": ctx.supergroup_B,
        "attr_group_A": ctx.attr_group_A, "attr_group_B": ctx.attr_group_B,
        "attr_group_pair": ctx.attr_group_pair,
        "output_dim": ctx.output_dim, "binarize": ctx.binarize,
        "rho_a": ctx.rho_a, "rho_a_raw": ctx.rho_a_raw, "rho_b": ctx.rho_b,
        "eta_s": ctx.eta_s, "regime": ctx.regime, "partner_idx": partner_idx,
    }


def weights_for(ctx, method: str, beta: float) -> torch.Tensor:
    if method == "uniform":
        return uniform_weights(ctx.X2_train.shape[0])
    return raw_power_weights(ctx.all_scores[RULE_SCORE[method]], beta)


# ---------------------------------------------------------------------
# Fixed-lambda run (this script)
# ---------------------------------------------------------------------

RESUME_KEY = ("supergroup_A", "supergroup_B", "attr_group_pair", "partner_idx",
              "method", "beta", "lam_ratio")


def load_completed_keys(path: str) -> Set[Tuple]:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    done = set()
    with open(path, newline="") as fh:
        for row in csv.DictReader(fh):
            done.add((row["supergroup_A"], row["supergroup_B"], row["attr_group_pair"],
                      int(row["partner_idx"]), row["method"],
                      float(row["beta"]), float(row["lam_ratio"])))
    return done


def key_of(ctx, partner_idx, method, beta, lam_ratio):
    return (ctx.supergroup_A, ctx.supergroup_B, ctx.attr_group_pair,
            int(partner_idx), method, float(beta), float(lam_ratio))


def run_pair(ctx, partner_idx, methods, betas, lam_ratios, done, writer) -> int:
    X2, Y2, W1 = ctx.X2_train, ctx.Y2_train, ctx.W1
    N2 = X2.shape[0]
    lam_ref = lambda_ref(X2)
    X1t, Y1t = ctx.X1_test.double(), ctx.Y1_test.double()
    X2t, Y2t = ctx.X2_test.double(), ctx.Y2_test.double()
    W1d = W1.double()
    ident = ctx_identity(ctx, partner_idx)
    n_new = 0
    for method in methods:
        for beta in (betas if method != "uniform" else [0.0]):
            todo = [r for r in lam_ratios if key_of(ctx, partner_idx, method, beta, r) not in done]
            if not todo:
                continue
            w = weights_for(ctx, method, beta)
            neff = effective_sample_size(w) / N2
            spec = weighted_spectrum(X2, Y2, W1, w)
            for r in todo:
                lam = r * lam_ref
                W2 = solve_anchored(spec, lam)
                m = evaluate_continual(W1=W1d, W2=W2, X1_test=X1t, Y1_test=Y1t,
                                       X2_test=X2t, Y2_test=Y2t)
                row = dict(ident)
                row.update({
                    "budget": 1.0, "method": method, "seed": 0,
                    "beta": beta, "lam_ratio": r, "lam": lam, "lam_ref": lam_ref,
                    "neff_frac": neff,
                    "eps1_W0": m.task1_loss_baseline, "eps1_W1": m.task1_loss_before,
                    "eps1_W2": m.task1_loss_after,
                    "eps2_W0": m.task2_loss_baseline, "eps2_W1": m.task2_loss_before,
                    "eps2_W2": m.task2_loss_after,
                    "retention": m.retention, "task2_perf": m.task2_perf,
                    "transfer": m.transfer, "joint_J": m.joint_J,
                    "delta_W_norm": float(torch.linalg.norm(W2 - W1d)), "N2": N2,
                })
                writer.append(row)
                done.add(key_of(ctx, partner_idx, method, beta, r))
                n_new += 1
    return n_new


def parse_args():
    p = argparse.ArgumentParser(description="CUB-200 Exp4 soft reweighting (budget 1.0)")
    add_common_args(p)
    p.add_argument("--output", default="results/attribute/cub200_reweight_fixed_lambda.csv")
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                   choices=["uniform", "score_c_norm", "score_a_norm"])
    p.add_argument("--betas", nargs="+", type=float, default=DEFAULT_BETAS)
    p.add_argument("--lam-ratios", nargs="+", type=float, default=DEFAULT_LAM_RATIOS)
    return p.parse_args()


def main():
    args = parse_args()
    warn_hashseed(args)
    superclasses, random_groups, qualifying, n_partners_per = plan(args)
    n_cond_per_pair = sum(1 if m == "uniform" else len(args.betas) for m in args.methods) * len(args.lam_ratios)
    total = len(superclasses) * len(qualifying) * n_partners_per * n_cond_per_pair
    done = load_completed_keys(args.output)
    print("=" * 60)
    print("CUB-200 Exp4 soft reweighting (budget 1.0, weighted anchored solve)")
    print("=" * 60)
    print(f"  superclasses (A): {len(superclasses)}   Task A groups: {len(qualifying)}   "
          f"partners: {n_partners_per}{' (exhaustive)' if args.exhaustive else ''}")
    print(f"  methods: {args.methods}   betas: {args.betas}   lam_ratios: {args.lam_ratios}")
    print(f"  conditions (max): {total}   already done: {len(done)}   output: {args.output}")
    if args.dry_run:
        return

    attributes = load_class_attributes(args.cub_dir)
    if args.binarize:
        attributes = (attributes > 0).astype(np.float32)
    feats = load_features(args)

    writer = CSVAppender(args.output, CSV_COLUMNS)
    t0, n_new = time.time(), 0
    try:
        for ctx, p_idx in iter_pair_contexts(args, feats, superclasses, random_groups,
                                             qualifying, attributes):
            n_new += run_pair(ctx, p_idx, args.methods, args.betas, args.lam_ratios, done, writer)
    finally:
        writer.close()
    print(f"Done. Wrote {n_new} new rows in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
