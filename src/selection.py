"""
Selection module: budget-constrained sample selection.

  - top-k by a score rule ("residual" or "novelty")
  - "random" baseline

The two-phase strategy was removed on 2026-09-19 along with the raw
(unnormalized) scores it consumed; see src/scores.py.
"""

from typing import Dict, Tuple

import numpy as np
import torch

from .scores import SCORE_NAMES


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
    seed: int = 0,
) -> Tuple[torch.Tensor, dict]:
    """Run a selection method and return selected indices + metadata.
    
    Args:
        all_scores: Dict of score name -> [N] tensor
        method: One of "random", "residual", "novelty"
        k: Budget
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
        
    elif method in SCORE_NAMES:
        indices = select_topk(all_scores[method], k)

    else:
        raise ValueError(f"Unknown selection method: {method}")
    
    return indices, meta
