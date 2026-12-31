#!/usr/bin/env python3
"""
Experiment 4 sweep for CUB-200-2011: random cross-supergroup + cross-attribute.

Design
------
Task A and Task B use different inputs.  For each Task A condition
(superclass_A, attr_group_A), N random Task B partners are sampled:
each partner is a (superclass_B, attr_group_B) with superclass_B !=
superclass_A and attr_group_B != attr_group_A.  Both rho_a (feature
overlap between supergroups) and rho_b (readout alignment) vary freely.

This random-partner design covers the full 2D (rho_a, rho_b) parameter
space without the combinatorial cost of enumerating all supergroup pairs.

Partner sampling is deterministic given --partner-seed, superclass_A,
and attr_group_A, so the sweep is fully resumable.

Caching strategy (four levels):
  1. Per supergroup: features + labels (SupergroupData)
  2. Per superclass_A: PCA -> V1
  3. Per (superclass_A, group_A): W1, Y1_train, Y1_test
  4. Per (superclass_A, superclass_B): rho_a, rho_a_raw

Sweep scale (defaults):
  19 superclasses x ~10 attr groups x 5 partners x 7 budgets x 4 methods x 5 seeds
  ~ 133,000 conditions

Methods: random, score_a_norm, score_c_norm, score_d_norm

Usage
-----
    # Dry run
    python scripts_linear_attribute/run_sweep_exp4_cub.py --dry-run

    # Smoke test
    python scripts_linear_attribute/run_sweep_exp4_cub.py \\
        --limit-superclasses 2 --limit-attr-groups 2 \\
        --n-partners 2 --n-seeds 1 --budgets 0.1 0.5 \\
        --output results/exp4_smoke.csv

    # Full sweep (sampled partners)
    python scripts_linear_attribute/run_sweep_exp4_cub.py --output results/exp4_cub_cross_sweep.csv

    # Exhaustive sweep (all valid Task B partners)
    python scripts_linear_attribute/run_sweep_exp4_cub.py --exhaustive \\
        --output results/exp4_cub_exhaustive_sweep.csv
"""

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import torch
from sklearn.decomposition import PCA as _PCA
from tqdm import tqdm

from src.backbone import add_model_args, resolve_cache_args
from src.utils import set_seed, ensure_dir, log
from src.data_cub import (
    ALL_SUPERGROUPS,
    SUPERGROUP_TO_SPECIES,
    SPECIES_TO_IDX,
    load_class_attributes,
    parse_attribute_groups,
    get_k_dim_attribute_targets,
    generate_random_species_groups,
)
from src.subspace import estimate_rho_a, estimate_rho_a_corrected, estimate_rho_b
from src.scores import compute_all_scores
from src.selection import run_selection, apply_selection
from src.training import train_from_zero, train_sequential
from src.evaluation import evaluate_continual
from src.panel_common import PAPER_PCA_RANK


# =====================================================================
# Configuration constants
# =====================================================================

DEFAULT_METHODS = ["random", "score_a_norm", "score_c_norm", "score_d_norm"]
DEFAULT_BUDGETS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
DEFAULT_N_SEEDS = 5
DEFAULT_PCA_RANK = PAPER_PCA_RANK      # the paper's rank, 50 (pass --pca-rank for the rank-20 or rank-10 runs)
DEFAULT_OUTPUT_DIM = 8
DEFAULT_N_PARTNERS = 5
DEFAULT_PARTNER_SEED = 42
DEFAULT_N_RANDOM_GROUPS = 50
DEFAULT_RANDOM_SIZE = 10
RHO_A_THRESHOLD = 0.3
PAIR_CTX_SEED = 0

CSV_COLUMNS: List[str] = [
    "supergroup_A", "supergroup_B",
    "attr_group_A", "attr_group_B", "attr_group_pair",
    "output_dim", "binarize",
    "rho_a", "rho_a_raw", "rho_b", "eta_s", "regime",
    "partner_idx",
    "budget", "method", "seed",
    "eps1_W0", "eps1_W1", "eps1_W2",
    "eps2_W0", "eps2_W1", "eps2_W2",
    "retention", "task2_perf", "transfer", "joint_J",
    "acc1_W1", "acc1_W2", "acc2_W2",
    "delta_W_norm",
    "n_species_B", "n_species_selected",
    "sel_max_frac", "sel_min_frac", "sel_entropy", "sel_norm_entropy",
    "sel_frac_desc",
]

RESUME_KEY: Tuple[str, ...] = (
    "supergroup_A", "supergroup_B", "attr_group_pair", "partner_idx",
    "binarize", "budget", "method", "seed",
)


# =====================================================================
# Supergroup data (cached per supergroup)
# =====================================================================

@dataclass
class SupergroupData:
    """Pre-extracted features for one supergroup."""
    name: str
    X_train: torch.Tensor       # [n, D]
    X_test: torch.Tensor        # [m, D]
    labels_train: torch.Tensor  # [n] global class indices
    labels_test: torch.Tensor   # [m] global class indices


def _superclass_mask(labels: torch.Tensor, class_indices: List[int]) -> torch.Tensor:
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for idx in class_indices:
        mask |= (labels == idx)
    return mask


def prepare_supergroup_data(
    name: str,
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    species_list: Optional[List[str]] = None,
) -> SupergroupData:
    """Extract features and labels for one supergroup (or random group)."""
    if species_list is not None:
        class_indices = [SPECIES_TO_IDX[s] for s in species_list]
    else:
        class_indices = [SPECIES_TO_IDX[s] for s in SUPERGROUP_TO_SPECIES[name]]

    train_mask = _superclass_mask(train_labels, class_indices)
    test_mask = _superclass_mask(test_labels, class_indices)

    return SupergroupData(
        name=name,
        X_train=train_feats[train_mask],
        X_test=test_feats[test_mask],
        labels_train=train_labels[train_mask],
        labels_test=test_labels[test_mask],
    )


def compute_supergroup_pca(
    sg: SupergroupData,
    pca_rank: int = DEFAULT_PCA_RANK,
) -> Tuple[torch.Tensor, np.ndarray]:
    """Fit PCA on supergroup train features. Returns (V1, V1_np)."""
    set_seed(PAIR_CTX_SEED)
    rank = min(pca_rank, sg.X_train.shape[0] - 1, sg.X_train.shape[1])
    X_np = sg.X_train.numpy()
    X_np = X_np - X_np.mean(axis=0, keepdims=True)
    pca = _PCA(n_components=rank, random_state=PAIR_CTX_SEED)
    pca.fit(X_np)
    V1_np = pca.components_.T.astype(np.float32)  # [D, rank]
    V1 = torch.from_numpy(V1_np)
    return V1, V1_np


# =====================================================================
# Cross-pair context
# =====================================================================

@dataclass
class CrossPairContext:
    """Context for one (supergroup_A, supergroup_B, attr_group_A, attr_group_B) condition."""
    supergroup_A: str
    supergroup_B: str
    attr_group_A: str
    attr_group_B: str
    attr_group_pair: str
    output_dim: int
    binarize: bool

    X1_train: torch.Tensor      # [n1, D]
    X2_train: torch.Tensor      # [n2, D] selection pool
    X1_test: torch.Tensor       # [m1, D]
    X2_test: torch.Tensor       # [m2, D]
    Y1_train: torch.Tensor      # [n1, K]
    Y2_train: torch.Tensor      # [n2, K]
    Y1_test: torch.Tensor       # [m1, K]
    Y2_test: torch.Tensor       # [m2, K]
    labels_B_train: torch.Tensor  # [n2] global species indices for Task B train
    N2: int

    W1: torch.Tensor            # [K, D]
    V1: torch.Tensor            # [D, k]
    V1_np: np.ndarray

    rho_a: float
    rho_a_raw: float
    rho_b: float
    eta_s: float
    regime: str

    all_scores: Dict[str, torch.Tensor] = field(default_factory=dict)


def prepare_cross_pair_context(
    sg_A: SupergroupData,
    sg_B: SupergroupData,
    V1: torch.Tensor,
    V1_np: np.ndarray,
    W1: torch.Tensor,
    Y1_train: torch.Tensor,
    Y1_test: torch.Tensor,
    group_A_name: str,
    group_B_name: str,
    attr_indices_B: List[int],
    rho_a: float,
    rho_a_raw: float,
    attributes: np.ndarray,
    output_dim: int = DEFAULT_OUTPUT_DIM,
    binarize: bool = False,
) -> CrossPairContext:
    """Build context for one cross-supergroup, cross-attribute pair."""
    set_seed(PAIR_CTX_SEED)

    attr_group_pair = f"{group_A_name}__vs__{group_B_name}"

    Y2_train, _ = get_k_dim_attribute_targets(
        sg_B.labels_train, attributes, attr_indices_B,
        k=output_dim, seed=PAIR_CTX_SEED,
    )
    Y2_test, _ = get_k_dim_attribute_targets(
        sg_B.labels_test, attributes, attr_indices_B,
        k=output_dim, seed=PAIR_CTX_SEED,
    )

    W2_independent = train_from_zero(sg_B.X_train, Y2_train)
    rho_b = estimate_rho_b(W1, W2_independent, V1_np)
    eta_s = 1.0 - 2.0 * rho_a * rho_b + rho_a ** 2
    regime = "catastrophic" if rho_b < rho_a / 2.0 else "benign"

    all_scores = compute_all_scores(sg_B.X_train, Y2_train, W1, V1)

    return CrossPairContext(
        supergroup_A=sg_A.name,
        supergroup_B=sg_B.name,
        attr_group_A=group_A_name,
        attr_group_B=group_B_name,
        attr_group_pair=attr_group_pair,
        output_dim=output_dim,
        binarize=binarize,
        X1_train=sg_A.X_train,
        X2_train=sg_B.X_train,
        X1_test=sg_A.X_test,
        X2_test=sg_B.X_test,
        Y1_train=Y1_train,
        Y2_train=Y2_train,
        Y1_test=Y1_test,
        Y2_test=Y2_test,
        labels_B_train=sg_B.labels_train,
        N2=sg_B.X_train.shape[0],
        W1=W1,
        V1=V1,
        V1_np=V1_np,
        rho_a=rho_a,
        rho_a_raw=rho_a_raw,
        rho_b=rho_b,
        eta_s=eta_s,
        regime=regime,
        all_scores=all_scores,
    )


# =====================================================================
# Per-condition inner loop
# =====================================================================

def run_one_condition(
    ctx: CrossPairContext,
    budget: float,
    method: str,
    seed: int,
    partner_idx: int,
) -> Dict:
    """Run one (budget, method, seed) condition."""
    set_seed(seed)

    k = max(1, int(budget * ctx.N2))
    indices, _ = run_selection(ctx.all_scores, method, k, seed=seed)
    X2_sel, Y2_sel = apply_selection(ctx.X2_train, ctx.Y2_train, indices)

    W2 = train_sequential(ctx.W1, X2_sel, Y2_sel)

    delta_W_norm = torch.linalg.norm(W2 - ctx.W1).item()

    metrics = evaluate_continual(
        W1=ctx.W1, W2=W2,
        X1_test=ctx.X1_test, Y1_test=ctx.Y1_test,
        X2_test=ctx.X2_test, Y2_test=ctx.Y2_test,
    )

    # Selection distribution over Task B species
    sel_labels = ctx.labels_B_train[indices]
    unique_species, counts = torch.unique(sel_labels, return_counts=True)
    all_species = torch.unique(ctx.labels_B_train)
    n_species_B = len(all_species)
    n_species_selected = len(unique_species)
    full_counts = torch.zeros(n_species_B)
    sel_set = {s.item(): c.item() for s, c in zip(unique_species, counts)}
    for i, s in enumerate(all_species):
        full_counts[i] = sel_set.get(s.item(), 0)
    fracs = counts.float() / counts.sum().float()
    full_fracs = full_counts.float() / counts.sum().float()
    max_frac = fracs.max().item()
    min_frac = full_fracs.min().item()
    sel_entropy = -(fracs * fracs.log()).sum().item()
    uniform_entropy = float(np.log(n_species_B))
    norm_entropy = sel_entropy / uniform_entropy if uniform_entropy > 0 else 0.0
    frac_desc = sorted(full_fracs.tolist(), reverse=True)

    return {
        "supergroup_A":    ctx.supergroup_A,
        "supergroup_B":    ctx.supergroup_B,
        "attr_group_A":    ctx.attr_group_A,
        "attr_group_B":    ctx.attr_group_B,
        "attr_group_pair": ctx.attr_group_pair,
        "output_dim":      ctx.output_dim,
        "binarize":        ctx.binarize,
        "rho_a":           ctx.rho_a,
        "rho_a_raw":       ctx.rho_a_raw,
        "rho_b":           ctx.rho_b,
        "eta_s":           ctx.eta_s,
        "regime":          ctx.regime,
        "partner_idx":     partner_idx,
        "budget":          budget,
        "method":          method,
        "seed":            seed,
        "eps1_W0":         metrics.task1_loss_baseline,
        "eps1_W1":         metrics.task1_loss_before,
        "eps1_W2":         metrics.task1_loss_after,
        "eps2_W0":         metrics.task2_loss_baseline,
        "eps2_W1":         metrics.task2_loss_before,
        "eps2_W2":         metrics.task2_loss_after,
        "retention":       metrics.retention,
        "task2_perf":      metrics.task2_perf,
        "transfer":        metrics.transfer,
        "joint_J":         metrics.joint_J,
        "acc1_W1":         metrics.task1_acc_before,
        "acc1_W2":         metrics.task1_acc_after,
        "acc2_W2":         metrics.task2_acc_after,
        "delta_W_norm":    delta_W_norm,
        "n_species_B":         n_species_B,
        "n_species_selected":  n_species_selected,
        "sel_max_frac":        max_frac,
        "sel_min_frac":        min_frac,
        "sel_entropy":         sel_entropy,
        "sel_norm_entropy":    norm_entropy,
        "sel_frac_desc":       json.dumps(frac_desc),
    }


# =====================================================================
# CSV append + checkpointing
# =====================================================================

class CSVAppender:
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

    def append(self, row: Dict) -> None:
        self._writer.writerow(row)
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def load_completed_keys(path: str) -> Set[Tuple]:
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return set()
    done: Set[Tuple] = set()
    with open(path, "r", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                key = (
                    row["supergroup_A"],
                    row["supergroup_B"],
                    row["attr_group_pair"],
                    int(row["partner_idx"]),
                    row.get("binarize", "False"),
                    float(row["budget"]),
                    row["method"],
                    int(row["seed"]),
                )
            except (KeyError, ValueError):
                continue
            done.add(key)
    return done


# =====================================================================
# Partner sampling
# =====================================================================

def enumerate_all_partners(
    superclass_A: str,
    attr_group_A: str,
    all_superclasses: List[str],
    qualifying_groups: List[Tuple[str, List[int]]],
    same_attr_group: bool = False,
) -> List[Tuple[int, str, str, List[int]]]:
    """Return ALL valid (superclass_B, attr_group_B) partners for a Task A condition.

    same_attr_group=True inverts the usual constraint: Task B uses the SAME attribute
    group as Task A, so both tasks regress onto the identical output dimensions and only
    the species differ. Default False keeps the cross-attribute exp4 design.

    Returns list of (partner_idx, superclass_B, attr_group_B_name, attr_indices_B),
    sorted deterministically by (superclass_B, attr_group_B) for reproducibility.
    """
    valid_superclasses = [s for s in all_superclasses if s != superclass_A]
    valid_groups = [(name, idx) for name, idx in qualifying_groups
                    if (name == attr_group_A) == same_attr_group]

    if not valid_superclasses or not valid_groups:
        return []

    result = []
    for i, (sc, gname, gidx) in enumerate(
        (sc, gname, gidx)
        for sc in sorted(valid_superclasses)
        for gname, gidx in sorted(valid_groups, key=lambda x: x[0])
    ):
        result.append((i, sc, gname, gidx))
    return result


def sample_partners(
    superclass_A: str,
    attr_group_A: str,
    all_superclasses: List[str],
    qualifying_groups: List[Tuple[str, List[int]]],
    n_partners: int,
    partner_seed: int,
    same_attr_group: bool = False,
) -> List[Tuple[int, str, str, List[int]]]:
    """Sample N random (superclass_B, attr_group_B) partners for a Task A condition.

    same_attr_group=True forces attr_group_B == attr_group_A, so both tasks share the
    identical output dimensions and only the species set differs.

    Returns list of (partner_idx, superclass_B, attr_group_B_name, attr_indices_B).
    Deterministic given the inputs for resumability.
    """
    valid_superclasses = [s for s in all_superclasses if s != superclass_A]
    valid_groups = [(name, idx) for name, idx in qualifying_groups
                    if (name == attr_group_A) == same_attr_group]

    if not valid_superclasses or not valid_groups:
        return []

    candidates = [
        (sc, gname, gidx)
        for sc in valid_superclasses
        for gname, gidx in valid_groups
    ]

    seed = hash((partner_seed, superclass_A, attr_group_A)) % (2**31)
    rng = np.random.RandomState(seed)

    n = min(n_partners, len(candidates))
    if n < n_partners:
        print(f"  [WARN] Only {len(candidates)} valid partners for "
              f"{superclass_A}/{attr_group_A}, requested {n_partners}")

    chosen_idx = rng.choice(len(candidates), size=n, replace=False)
    result = []
    for i, ci in enumerate(chosen_idx):
        sc_B, gB_name, gB_idx = candidates[ci]
        result.append((i, sc_B, gB_name, gB_idx))
    return result


# =====================================================================
# Condition helpers
# =====================================================================

def resolve_task_a_groups(
    args,
    attr_groups: Dict[str, List[int]],
) -> List[Tuple[str, List[int]]]:
    """Return list of (group_name, attr_indices) qualifying for Task A."""
    group_names = sorted(attr_groups.keys())
    min_size = args.min_group_size
    if min_size is not None:
        group_names = [g for g in group_names if len(attr_groups[g]) >= min_size]
        print(f"  --min-group-size {min_size}: {len(group_names)} groups qualify")
    else:
        group_names = [g for g in group_names if len(attr_groups[g]) >= args.output_dim]
        print(f"  Groups with >= {args.output_dim} attributes (output-dim): {len(group_names)}")

    if not args.all_groups and args.limit_attr_groups is not None:
        group_names = group_names[:args.limit_attr_groups]

    result = [(g, attr_groups[g]) for g in group_names]
    print(f"  Task A attribute groups: {len(result)}")
    return result


def build_superclass_list(args) -> Tuple[List[str], Optional[Dict[str, List[str]]]]:
    """Return (group_names, random_groups_dict_or_None)."""
    if args.random:
        groups = generate_random_species_groups(
            n_groups=args.n_random_groups,
            species_per_group=args.random_size,
            seed=0,
        )
        names = sorted(groups.keys())
        if args.limit_superclasses is not None:
            names = names[:args.limit_superclasses]
        return names, groups

    superclasses = list(ALL_SUPERGROUPS)
    if getattr(args, "supergroup_names", None):
        valid = set(ALL_SUPERGROUPS)
        superclasses = [s for s in args.supergroup_names if s in valid]
    if args.limit_superclasses is not None:
        superclasses = superclasses[:args.limit_superclasses]
    return superclasses, None


def partner_fully_done(
    sg_A: str,
    sg_B: str,
    attr_group_pair: str,
    partner_idx: int,
    binarize: bool,
    budgets: List[float],
    methods: List[str],
    seeds: List[int],
    done: Set[Tuple],
) -> bool:
    binarize_str = str(binarize)
    return all(
        (sg_A, sg_B, attr_group_pair, partner_idx, binarize_str, float(b), m, int(s)) in done
        for b in budgets for m in methods for s in seeds
    )


def compute_global_pca_proj(X: torch.Tensor, k: int) -> torch.Tensor:
    X_np = X.numpy()
    X_np = X_np - X_np.mean(axis=0, keepdims=True)
    pca = _PCA(n_components=k, random_state=PAIR_CTX_SEED)
    pca.fit(X_np)
    log(f"Global PCA: D={X.shape[1]} -> k={k}, expl. var = {pca.explained_variance_ratio_.sum():.1%}", "ok")
    return torch.from_numpy(pca.components_.T).float()


# =====================================================================
# Main
# =====================================================================

def parse_args():
    p = argparse.ArgumentParser(
        description="CUB-200 Experiment 4: random cross-supergroup + cross-attribute sweep",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Task A picks one superclass + one attribute group. Task B randomly
samples a different superclass + different attribute group. Both rho_a
(feature overlap) and rho_b (readout alignment) vary freely.

Each Task A condition gets N random partners (--n-partners).  Partner
sampling is deterministic given --partner-seed.

Examples:
  # Dry run
  python scripts_linear_attribute/run_sweep_exp4_cub.py --dry-run

  # Smoke test
  python scripts_linear_attribute/run_sweep_exp4_cub.py \\
      --limit-superclasses 2 --limit-attr-groups 2 \\
      --n-partners 2 --n-seeds 1 --budgets 0.1 0.5 \\
      --output results/exp4_smoke.csv

  # Full sweep
  python scripts_linear_attribute/run_sweep_exp4_cub.py --output results/exp4_cub_cross_sweep.csv
""",
    )

    g_io = p.add_argument_group("paths and output")
    add_model_args(g_io, dataset="cub")
    g_io.add_argument("--cub-dir", default="data/CUB_200_2011/CUB_200_2011",
                      help="Path to CUB_200_2011 directory (for attributes)")
    g_io.add_argument("--output", default="results/exp4_cub_cross_sweep.csv",
                      help="CSV output path (resumable)")

    g_grid = p.add_argument_group("sweep grid")
    g_grid.add_argument("--budgets", nargs="+", type=float, default=DEFAULT_BUDGETS,
                        help=f"Budget fractions (default: {DEFAULT_BUDGETS})")
    g_grid.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                        help=f"Selection methods (default: {DEFAULT_METHODS})")
    g_grid.add_argument("--n-seeds", type=int, default=DEFAULT_N_SEEDS,
                        help=f"Number of random seeds (default: {DEFAULT_N_SEEDS})")

    g_model = p.add_argument_group("model and feature config")
    g_model.add_argument("--output-dim", type=int, default=DEFAULT_OUTPUT_DIM,
                         help=f"Output dimension K (default: {DEFAULT_OUTPUT_DIM})")
    g_model.add_argument("--pca-rank", type=int, default=DEFAULT_PCA_RANK,
                         help=f"PCA rank for subspace analysis (default: {DEFAULT_PCA_RANK})")
    g_model.add_argument("--pca-proj-dim", type=lambda s: None if s.lower() == "none" else int(s),
                         default=100,
                         help="Project features to this dim before training "
                              "(default: 100). Pass 'None' to disable.")
    g_model.add_argument("--binarize", action="store_true",
                         help="Binarize attribute targets: 0 -> 0, >0 -> 1")
    g_model.add_argument("--rho-a-threshold", type=float, default=RHO_A_THRESHOLD,
                         help=f"Threshold for corrected rho_a (default: {RHO_A_THRESHOLD})")

    g_task_a = p.add_argument_group(
        "Task A selection",
        "Which superclasses to use as Task A.",
    )
    g_task_a.add_argument("--supergroup-names", nargs="+", default=None, metavar="NAME",
                          help="Run only the named supergroups as Task A (default: all 19)")
    g_task_a.add_argument("--limit-superclasses", type=int, default=None,
                          help="Run only the first N superclasses (for smoke tests)")

    g_attr = p.add_argument_group(
        "Task A attribute groups",
        "Which attribute groups to use as Task A targets.",
    )
    g_attr.add_argument("--all-groups", action="store_true",
                        help="Use all qualifying attribute groups (no limit)")
    g_attr.add_argument("--min-group-size", type=int, default=None,
                        help="Only keep groups with >= N attributes")
    g_attr.add_argument("--limit-attr-groups", type=int, default=None,
                        help="Cap the number of Task A attribute groups")

    g_partner = p.add_argument_group(
        "Task B partner config",
        "How many Task B partners per Task A condition.  Default: randomly "
        "sample --n-partners.  With --exhaustive: enumerate ALL valid "
        "(superclass_B, attr_group_B) combinations (ignores --n-partners "
        "and --partner-seed).",
    )
    g_partner.add_argument("--exhaustive", action="store_true",
                           help="Enumerate all valid Task B partners instead of sampling")
    g_partner.add_argument("--n-partners", type=int, default=DEFAULT_N_PARTNERS,
                           help=f"Random Task B partners per Task A condition "
                                f"(default: {DEFAULT_N_PARTNERS}; ignored with --exhaustive)")
    g_partner.add_argument("--partner-seed", type=int, default=DEFAULT_PARTNER_SEED,
                           help=f"Base seed for partner sampling "
                                f"(default: {DEFAULT_PARTNER_SEED}; ignored with --exhaustive)")

    g_rand = p.add_argument_group(
        "random species mode",
        "Replace supergroups with randomly sampled species groups.",
    )
    g_rand.add_argument("--random", action="store_true",
                        help="Use random species groups instead of supergroups")
    g_rand.add_argument("--random-size", type=int, default=DEFAULT_RANDOM_SIZE,
                        help=f"Species per random group (default: {DEFAULT_RANDOM_SIZE})")
    g_rand.add_argument("--n-random-groups", type=int, default=DEFAULT_N_RANDOM_GROUPS,
                        help=f"Number of random groups (default: {DEFAULT_N_RANDOM_GROUPS})")

    g_debug = p.add_argument_group("debug")
    g_debug.add_argument("--dry-run", action="store_true",
                         help="Print condition counts and exit")
    g_debug.add_argument("--verbose", action="store_true",
                         help="Print per-pair details")

    return p.parse_args()


def main():
    args = parse_args()

    superclasses, random_groups = build_superclass_list(args)
    budgets = list(args.budgets)
    methods = list(args.methods)
    seeds = list(range(args.n_seeds))
    output_dim = args.output_dim
    binarize = args.binarize
    exhaustive = args.exhaustive
    n_partners = args.n_partners

    if not args.dry_run:
        print(f"Loading class attributes from {args.cub_dir} ...")
        attributes = load_class_attributes(args.cub_dir)
        if binarize:
            attributes = (attributes > 0).astype(np.float32)
            print(f"  Binarized attributes: {(attributes > 0).mean():.1%} non-zero entries")
        attr_groups = parse_attribute_groups(args.cub_dir)
        qualifying_groups = resolve_task_a_groups(args, attr_groups)
        n_task_a_groups = len(qualifying_groups)
    else:
        attr_groups = parse_attribute_groups(args.cub_dir)
        group_names = sorted(attr_groups.keys())
        min_size = args.min_group_size
        if min_size is not None:
            group_names = [g for g in group_names if len(attr_groups[g]) >= min_size]
        else:
            group_names = [g for g in group_names if len(attr_groups[g]) >= args.output_dim]
        if not args.all_groups and args.limit_attr_groups is not None:
            group_names = group_names[:args.limit_attr_groups]
        n_task_a_groups = len(group_names)

    if exhaustive:
        n_sc = len(superclasses)
        n_partners_per = (n_sc - 1) * (n_task_a_groups - 1)
        partner_label = f"{n_partners_per} (exhaustive)"
    else:
        n_partners_per = n_partners
        partner_label = f"{n_partners} (sampled)"

    total = len(superclasses) * n_task_a_groups * n_partners_per * len(budgets) * len(methods) * len(seeds)

    print("=" * 60)
    group_mode = "random" if args.random else "supergroup"
    partner_mode = "exhaustive" if exhaustive else "sampled"
    print(f"CUB-200 Experiment 4 (cross-supergroup + cross-attribute, "
          f"mode: {group_mode}, partners: {partner_mode})")
    print("=" * 60)
    print(f"  superclasses (A):  {len(superclasses):>6}")
    if args.random:
        print(f"  species/group:     {args.random_size:>6}")
    print(f"  Task A groups:     {n_task_a_groups:>6}")
    print(f"  partners (B):      {partner_label:>6}")
    if not exhaustive:
        print(f"  partner_seed:      {args.partner_seed:>6}")
    print(f"  output_dim (K):    {output_dim:>6}")
    print(f"  budgets:           {len(budgets):>6}  {budgets}")
    print(f"  methods:           {len(methods):>6}  {methods}")
    print(f"  seeds:             {len(seeds):>6}  {seeds}")
    print(f"  pca_rank:          {args.pca_rank:>6}")
    print(f"  rho_a_threshold:   {args.rho_a_threshold:>6.2f}")
    print(f"  binarize:          {binarize!s:>6}")
    print(f"  conditions (max):  {total:>6}")
    print(f"  output:            {args.output}")

    done_keys = load_completed_keys(args.output)
    print(f"  already completed: {len(done_keys)}")
    print(f"  remaining (max):   {total - len(done_keys)}")
    print("=" * 60)

    if args.dry_run:
        return

    cache_path = resolve_cache_args(args, dataset="cub")
    print(f"Loading feature cache from {cache_path} ...")
    cache = torch.load(cache_path, weights_only=False)
    train_feats = cache["train_features"].float()
    train_labels = cache["train_labels"]
    test_feats = cache["test_features"].float()
    test_labels = cache["test_labels"]
    feat_dim = train_feats.shape[1]
    print(f"  train: {tuple(train_feats.shape)}, test: {tuple(test_feats.shape)}")

    if args._model_info is not None:
        expected_dim = args._model_info["feature_dim"]
        if feat_dim != expected_dim:
            print(f"[WARN] Cache feature dim ({feat_dim}) != expected "
                  f"({expected_dim}) for --model {args.model}")

    if args.pca_proj_dim is not None:
        if args.pca_proj_dim >= feat_dim:
            print(f"[INFO] --pca-proj-dim ({args.pca_proj_dim}) >= feature dim "
                  f"({feat_dim}); disabling PCA projection.")
            args.pca_proj_dim = None
        elif args.pca_proj_dim < args.pca_rank:
            print(f"[WARN] --pca-proj-dim ({args.pca_proj_dim}) < --pca-rank "
                  f"({args.pca_rank}); capping pca-rank to {args.pca_proj_dim}")
            args.pca_rank = args.pca_proj_dim
        print(f"Applying global PCA projection: D={train_feats.shape[1]} -> k={args.pca_proj_dim} ...")
        proj = compute_global_pca_proj(train_feats, args.pca_proj_dim)
        train_feats = train_feats @ proj
        test_feats = test_feats @ proj
        print(f"  Projected: {tuple(train_feats.shape)}, {tuple(test_feats.shape)}")

    writer = CSVAppender(args.output, CSV_COLUMNS)
    t_start = time.time()
    n_new = 0

    sg_cache: Dict[str, SupergroupData] = {}
    pca_cache: Dict[str, Tuple[torch.Tensor, np.ndarray]] = {}
    w1_cache: Dict[Tuple[str, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    rho_a_cache: Dict[Tuple[str, str], Tuple[float, float]] = {}

    try:
        pbar_sc = tqdm(superclasses, desc="superclasses", unit="sc")
        for sc_A_name in pbar_sc:
            pbar_sc.set_postfix_str(sc_A_name)

            # Prepare supergroup A data
            if sc_A_name not in sg_cache:
                species_A = random_groups[sc_A_name] if random_groups else None
                sg_cache[sc_A_name] = prepare_supergroup_data(
                    sc_A_name, train_feats, train_labels,
                    test_feats, test_labels, species_list=species_A,
                )
            sg_A = sg_cache[sc_A_name]

            # PCA for supergroup A
            if sc_A_name not in pca_cache:
                pca_cache[sc_A_name] = compute_supergroup_pca(sg_A, args.pca_rank)
            V1, V1_np = pca_cache[sc_A_name]

            if args.verbose:
                log(f"{sc_A_name}: n_train={sg_A.X_train.shape[0]}, "
                    f"n_test={sg_A.X_test.shape[0]}", "ok")

            for gA_name, gA_idx in qualifying_groups:
                # Train W1 once per (superclass_A, attr_group_A)
                w1_key = (sc_A_name, gA_name)
                if w1_key not in w1_cache:
                    set_seed(PAIR_CTX_SEED)
                    Y1_train, _ = get_k_dim_attribute_targets(
                        sg_A.labels_train, attributes, gA_idx,
                        k=output_dim, seed=PAIR_CTX_SEED,
                    )
                    Y1_test, _ = get_k_dim_attribute_targets(
                        sg_A.labels_test, attributes, gA_idx,
                        k=output_dim, seed=PAIR_CTX_SEED,
                    )
                    W1 = train_from_zero(sg_A.X_train, Y1_train)
                    w1_cache[w1_key] = (W1, Y1_train, Y1_test)
                W1, Y1_train, Y1_test = w1_cache[w1_key]

                # Get Task B partners
                if exhaustive:
                    partners = enumerate_all_partners(
                        sc_A_name, gA_name,
                        superclasses, qualifying_groups,
                    )
                else:
                    partners = sample_partners(
                        sc_A_name, gA_name,
                        superclasses, qualifying_groups,
                        n_partners, args.partner_seed,
                    )

                for p_idx, sc_B_name, gB_name, gB_idx in partners:
                    ag_pair_name = f"{gA_name}__vs__{gB_name}"

                    if partner_fully_done(
                        sc_A_name, sc_B_name, ag_pair_name, p_idx,
                        binarize, budgets, methods, seeds, done_keys,
                    ):
                        continue

                    # Prepare supergroup B
                    if sc_B_name not in sg_cache:
                        species_B = random_groups[sc_B_name] if random_groups else None
                        sg_cache[sc_B_name] = prepare_supergroup_data(
                            sc_B_name, train_feats, train_labels,
                            test_feats, test_labels, species_list=species_B,
                        )
                    sg_B = sg_cache[sc_B_name]

                    # Compute rho_a
                    if (sc_A_name, sc_B_name) not in rho_a_cache:
                        set_seed(PAIR_CTX_SEED)
                        rho_a_raw, canonical_corrs, _, _ = estimate_rho_a(
                            sg_A.X_train, sg_B.X_train, k=args.pca_rank,
                        )
                        rho_a = estimate_rho_a_corrected(
                            canonical_corrs, args.rho_a_threshold,
                        )
                        rho_a_cache[(sc_A_name, sc_B_name)] = (rho_a, rho_a_raw)
                    rho_a, rho_a_raw = rho_a_cache[(sc_A_name, sc_B_name)]

                    try:
                        ctx = prepare_cross_pair_context(
                            sg_A, sg_B, V1, V1_np,
                            W1, Y1_train, Y1_test,
                            gA_name, gB_name, gB_idx,
                            rho_a, rho_a_raw,
                            attributes,
                            output_dim=output_dim,
                            binarize=binarize,
                        )
                    except Exception as e:
                        print(f"\n[WARN] context failed for "
                              f"{sc_A_name}/{gA_name} -> {sc_B_name}/{gB_name}: {e}")
                        continue

                    if args.verbose:
                        log(f"  {sc_A_name}/{gA_name} -> {sc_B_name}/{gB_name} "
                            f"(partner {p_idx}): rho_a={rho_a:.3f}, "
                            f"rho_b={ctx.rho_b:.3f}, regime={ctx.regime}", "ok")

                    inner_total = len(budgets) * len(methods) * len(seeds)
                    pbar_inner = tqdm(
                        total=inner_total,
                        desc=f"{sc_A_name[:8]}/{gA_name[:8]}->{sc_B_name[:8]}/{gB_name[:8]}",
                        leave=False,
                        unit="cond",
                    )
                    for budget in budgets:
                        for method in methods:
                            for seed in seeds:
                                key = (
                                    sc_A_name, sc_B_name, ag_pair_name,
                                    p_idx, str(binarize),
                                    float(budget), method, int(seed),
                                )
                                if key in done_keys:
                                    pbar_inner.update(1)
                                    continue
                                try:
                                    row = run_one_condition(
                                        ctx, budget, method, seed, p_idx,
                                    )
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
