"""
Pair-level setup shared by the CIFAR-100 sweeps.

Everything that is invariant across rules, weights, budgets and lambda is
computed once per task pair: task data, the task-1 head W1, the default
task-2 lambda, rho_a / rho_b, and the per-sample scores.
"""

from dataclasses import dataclass, field
from typing import Dict

import torch

from .utils import set_seed
from .data import TaskPair, get_task_data, get_full_head_targets
from .subspace import estimate_rho_a, estimate_rho_b, estimate_rho_a_corrected
from .scores import compute_all_scores
from .training import train_from_zero, _adaptive_reg


DEFAULT_PCA_RANK = 20
RHO_A_THRESHOLD = 0.3
PAIR_CTX_SEED = 0  # fixed seed for pair-level work (PCA, the `random` score)


@dataclass
class PairContext:
    pair_name: str

    # Task 1 training data (for the W1 ridge)
    X1_train_fh: torch.Tensor
    Y1_train_fh: torch.Tensor

    # Task 2 training pool (selection / reweighting happens over this)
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
    rho_a: float
    rho_b: float
    regime: str

    # Default task-2 lambda, computed on the full Task 2 training features
    ridge_lambda: float

    # Scores for all Task 2 training samples (name -> [N2] tensor)
    all_scores: Dict[str, torch.Tensor] = field(default_factory=dict)


def prepare_pair_context(
    pair: TaskPair,
    train_feats: torch.Tensor,
    train_labels: torch.Tensor,
    test_feats: torch.Tensor,
    test_labels: torch.Tensor,
    pca_rank: int = DEFAULT_PCA_RANK,
    lambda_multiplier: float = 1e-2,
    w1_multiplier: float = 1e-3,
) -> PairContext:
    """Build the PairContext for one task pair.

    lambda_multiplier: default task-2 lambda = lambda_multiplier * tr(X2^T X2) / D,
        computed once on the full task-2 training features.
    w1_multiplier: task-1 head ridge = w1_multiplier * tr(X1^T X1) / D.

    rho_a is the mean of the canonical correlations above RHO_A_THRESHOLD between
    the top-`pca_rank` principal subspaces of the two tasks' training features.
    rho_b is sqrt(2) x the cosine between W1 and an independently trained task-2
    head, both projected onto the task-1 principal subspace (see src/subspace.py).
    The same task-1 subspace defines the novelty score.
    """
    set_seed(PAIR_CTX_SEED)
    C = pair.n_output_neurons

    # Task data for subspace analysis (raw features, ignoring labels)
    X1_train, _, _ = get_task_data(train_feats, train_labels, pair.task1)
    X2_train, _, _ = get_task_data(train_feats, train_labels, pair.task2)

    # Full-head targets for training / evaluation
    X1_train_fh, Y1_train_fh = get_full_head_targets(train_feats, train_labels, pair.task1, C)
    X2_train_fh, Y2_train_fh = get_full_head_targets(train_feats, train_labels, pair.task2, C)
    X1_test_fh, Y1_test_fh = get_full_head_targets(test_feats, test_labels, pair.task1, C)
    X2_test_fh, Y2_test_fh = get_full_head_targets(test_feats, test_labels, pair.task2, C)

    # Local labels for accuracy computation
    _, y1_local_test, _ = get_task_data(test_feats, test_labels, pair.task1)
    _, y2_local_test, _ = get_task_data(test_feats, test_labels, pair.task2)

    ridge_lambda = _adaptive_reg(X2_train_fh, multiplier=lambda_multiplier)

    # Task 1 head: ridge toward 0
    W1 = train_from_zero(X1_train_fh, Y1_train_fh,
                         ridge_lambda=_adaptive_reg(X1_train_fh, multiplier=w1_multiplier))

    # Subspace analysis
    _, canonical_corrs, V1_np, _ = estimate_rho_a(X1_train, X2_train, pca_rank)
    rho_a = estimate_rho_a_corrected(canonical_corrs, threshold=RHO_A_THRESHOLD)
    V1 = torch.from_numpy(V1_np).float()

    # rho_b: an independent task-2 head trained from scratch at the default lambda
    W2_independent = train_from_zero(X2_train_fh, Y2_train_fh, ridge_lambda=ridge_lambda)
    rho_b = estimate_rho_b(W1, W2_independent, V1_np)

    regime = "catastrophic" if rho_b < rho_a / 2 else "benign"

    all_scores = compute_all_scores(X2_train_fh, Y2_train_fh, W1, V1)

    return PairContext(
        pair_name=pair.name,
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
        task1_offset=min(pair.task1.local_labels.values()),
        task2_offset=min(pair.task2.local_labels.values()),
        n_classes_1=pair.task1.n_classes,
        n_classes_2=pair.task2.n_classes,
        W1=W1,
        rho_a=rho_a,
        rho_b=rho_b,
        regime=regime,
        ridge_lambda=ridge_lambda,
        all_scores=all_scores,
    )


def load_feature_cache(path: str):
    """Load the backbone feature cache written by `python -m src.backbone`."""
    cache = torch.load(path, weights_only=False)
    return (cache["train_features"].float(), cache["train_labels"],
            cache["test_features"].float(), cache["test_labels"])
