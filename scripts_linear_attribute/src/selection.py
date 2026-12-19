"""
Selection module: budget-constrained sample selection strategies.

Implements:
  - Single-score selection (top-k by any score)
  - Two-phase strategy (Score D for beta*k samples, then Score A for (1-beta)*k)
  - Random selection (baseline)
"""

from typing import Dict, Tuple

import torch
import numpy as np


def select_topk(
    scores: torch.Tensor,      # [N] scores
    k: int,                     # budget (number of samples to select)
) -> torch.Tensor:
    """Select the top-k samples by score.
    
    Returns:
        indices: [k] indices of selected samples (sorted by score, descending)
    """
    assert k <= len(scores), f"Budget k={k} exceeds available samples N={len(scores)}"
    _, indices = torch.topk(scores, k)
    return indices


def select_random(
    n_total: int,
    k: int,
    seed: int = None,
) -> torch.Tensor:
    """Select k samples uniformly at random.
    
    Returns:
        indices: [k] indices of selected samples
    """
    if seed is not None:
        rng = torch.Generator().manual_seed(seed)
        perm = torch.randperm(n_total, generator=rng)
    else:
        perm = torch.randperm(n_total)
    return perm[:k]


def select_two_phase(
    scores_d: torch.Tensor,    # [N] Score D values
    scores_a: torch.Tensor,    # [N] Score A values
    k: int,                     # total budget
    beta: float,                # fraction of budget for Phase 1 (Score D)
) -> Tuple[torch.Tensor, int]:
    """Two-phase selection: Score D first, then Score A on remainder.

    Phase 1: Select top beta*k samples by Score D
    Phase 2: From REMAINING samples, select top (1-beta)*k by Score A
    
    Args:
        scores_d: Score D values for all samples
        scores_a: Score A values for all samples
        k: Total budget
        beta: Fraction for Phase 1 (0 = pure Score A, 1 = pure Score D)

    Returns:
        indices: [k] indices of selected samples
        k_phase1: Number selected in Phase 1
    """
    n = len(scores_d)
    k_phase1 = int(beta * k)
    k_phase2 = k - k_phase1
    
    if k_phase1 > 0:
        # Phase 1: top by Score D
        _, phase1_idx = torch.topk(scores_d, min(k_phase1, n))
        phase1_idx = phase1_idx[:k_phase1]
    else:
        phase1_idx = torch.tensor([], dtype=torch.long)
    
    if k_phase2 > 0:
        # Phase 2: top by Score A, excluding Phase 1 selections
        mask = torch.ones(n, dtype=torch.bool)
        if len(phase1_idx) > 0:
            mask[phase1_idx] = False
        
        remaining_scores_a = scores_a.clone()
        remaining_scores_a[~mask] = -float('inf')  # exclude Phase 1 samples
        
        _, phase2_idx = torch.topk(remaining_scores_a, min(k_phase2, mask.sum().item()))
        phase2_idx = phase2_idx[:k_phase2]
    else:
        phase2_idx = torch.tensor([], dtype=torch.long)
    
    # Combine
    indices = torch.cat([phase1_idx, phase2_idx])
    return indices, k_phase1


def apply_selection(
    X: torch.Tensor,           # [N, D] features
    Y: torch.Tensor,           # [N, C] targets
    indices: torch.Tensor,     # [k] selected indices
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply selection to get the subset of data.
    
    Returns:
        X_sel: [k, D] selected features
        Y_sel: [k, C] selected targets
    """
    return X[indices], Y[indices]


def run_selection(
    all_scores: Dict[str, torch.Tensor],
    method: str,
    k: int,
    beta: float = 0.6,
    seed: int = 0,
) -> Tuple[torch.Tensor, dict]:
    """Run a selection method and return selected indices + metadata.

    Args:
        all_scores: Dict of score name -> [N] tensor
        method: One of "random", "score_a", "score_c", "score_d",
            "score_a_norm", "score_c_norm", "score_d_norm",
            "score_a_inverse", "two_phase"
        k: Budget
        beta: Phase 1 fraction (only for two_phase)
        seed: Random seed (only for random)

    Returns:
        indices: [k] selected sample indices
        meta: dict with selection metadata
    """
    n = len(all_scores["random"])
    meta = {"method": method, "k": k, "n_total": n, "budget_fraction": k / n}

    if method == "random":
        indices = select_random(n, k, seed=seed)
        meta["seed"] = seed

    elif method in ("score_a", "score_b", "score_c", "score_d",
                    "score_a_norm", "score_c_norm", "score_d_norm"):
        indices = select_topk(all_scores[method], k)

    elif method == "score_a_inverse":
        # Select samples with LOWEST residual (easy-to-hard curriculum)
        scores = all_scores["score_a_norm"]
        # Negate scores so topk gives lowest values
        indices = select_topk(-scores, k)

    elif method == "two_phase":
        indices, k_phase1 = select_two_phase(
            all_scores["score_d"], all_scores["score_a"], k, beta
        )
        meta["beta"] = beta
        meta["k_phase1"] = k_phase1
        meta["k_phase2"] = k - k_phase1

    else:
        raise ValueError(f"Unknown selection method: {method}")

    return indices, meta
