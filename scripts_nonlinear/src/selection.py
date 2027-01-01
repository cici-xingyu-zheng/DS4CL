"""
Selection module: budget-constrained sample selection strategies.

Implements:
  - Single-score selection (top-k by any score, overall or within each class)
  - Two-phase strategy (Score D for beta*k samples, then Score A for (1-beta)*k)
  - Random selection (baseline; overall or stratified by class)
"""

from typing import Dict, Tuple

import torch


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


def select_topk_per_class(
    scores: torch.Tensor,      # [N] scores
    labels: torch.Tensor,      # [N] class labels
    budget: float,             # fraction of each class to keep, in (0, 1]
) -> torch.Tensor:
    """Select the top `budget` fraction by score within each class.

    Unlike select_topk, every class keeps the same fraction of its samples, so
    the selected set has the class proportions of the full set.

    Returns:
        indices: selected sample indices, grouped by class
    """
    idx = []
    for c in torch.unique(labels):
        members = torch.nonzero(labels == c).squeeze(1)
        k = max(1, int(budget * len(members)))
        idx.append(members[torch.topk(scores[members], k).indices])
    return torch.cat(idx)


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


def select_random_per_class(
    labels: torch.Tensor,      # [N] class labels
    budget: float,             # fraction of each class to keep, in (0, 1]
    seed: int = None,
) -> torch.Tensor:
    """Select the same `budget` fraction of every class uniformly at random.

    The stratified counterpart of select_random: class counts match
    select_topk_per_class exactly instead of only on average.

    Returns:
        indices: selected sample indices, grouped by class
    """
    rng = torch.Generator().manual_seed(seed) if seed is not None else None
    idx = []
    for c in torch.unique(labels):
        members = torch.nonzero(labels == c).squeeze(1)
        k = max(1, int(budget * len(members)))
        idx.append(members[torch.randperm(len(members), generator=rng)[:k]])
    return torch.cat(idx)


def class_control_subsets(
    scores: torch.Tensor,
    labels: torch.Tensor,
    budget: float,
    seed: int,
) -> Dict[str, torch.Tensor]:
    """Five equal-size subsets for the paired two-task CIL experiment.

    Inputs are CPU vectors from a balanced task. The matched control preserves
    the global novelty subset's label at every position, so a common shuffle
    gives identical minibatch labels while randomizing images within classes.
    """
    if scores.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("scores and labels must be on CPU")
    if scores.ndim != 1 or labels.shape != scores.shape or not len(scores):
        raise ValueError("scores and labels must be nonempty vectors of equal length")
    if not torch.isfinite(scores).all() or not torch.isfinite(labels).all():
        raise ValueError("scores and labels must be finite")
    classes, counts = torch.unique(labels, return_counts=True)
    if not (counts == counts[0]).all():
        raise ValueError("class controls require equal input class sizes")
    if not 0 < budget <= 1:
        raise ValueError("budget must be in (0, 1]")
    k = max(1, int(budget * len(labels)))
    if k != len(classes) * max(1, int(budget * int(counts[0]))):
        raise ValueError("budget gives different global and class-balanced subset sizes")

    novelty = select_topk(scores, k)
    target = labels[novelty]
    matched = torch.empty_like(novelty)
    rng = torch.Generator().manual_seed(seed)
    for c in classes:
        members = torch.nonzero(labels == c).flatten()
        slots = torch.nonzero(target == c).flatten()
        perm = torch.randperm(len(members), generator=rng)
        matched[slots] = members[perm[:len(slots)]]

    return {
        "random": select_random(len(labels), k, seed),
        "novelty": novelty,
        "random_bal": select_random_per_class(labels, budget, seed),
        "novelty_bal": select_topk_per_class(scores, labels, budget),
        "random_matched": matched,
    }


def select_mixed_novelty_per_class(
    scores: torch.Tensor,      # [N] novelty scores (CPU)
    labels: torch.Tensor,      # [N] class labels (CPU)
    budget: float,             # fraction of each class to keep, in (0, 1]
    high_frac: float,          # fraction of per-class budget drawn from high-novelty pool, in [0, 1]
    seed: int,
) -> torch.Tensor:
    """Class-balanced mixed high/low-novelty selection from mutually exclusive pools.

    Within each class (size N_c, per-class budget k_c = max(1, int(budget * N_c))):
      - `high_pool`: top k_c samples by score (exact `novelty_bal` pool, ranks 1..k_c)
      - `low_pool`:  remaining N_c - k_c samples (excluded bottom ranks k_c+1..N_c)

    Draws `k_high = round(high_frac * k_c)` samples uniformly without replacement from
    `high_pool` and `k_low = k_c - k_high` uniformly without replacement from `low_pool`.
    Raises ValueError if either quota exceeds its pool size.

    Special cases at budget = 0.7 (N_c = 500, k_c = 350, low_pool = 150):
      - high_frac = 1.0 (100/0): exact `novelty_bal` subset (k_high=350, k_low=0)
      - high_frac = 0.9 (90/10): k_high=315, k_low=35  (23.3% of low_pool)
      - high_frac = 0.8 (80/20): k_high=280, k_low=70  (46.7% of low_pool)
      - high_frac = 0.7 (70/30): k_high=245, k_low=105 (70.0% of low_pool; stratified random)

    Because every class contributes exactly k_c samples in class-grouped slots, all
    mixed-quota subsets share identical per-position labels with `random_bal` and
    `novelty_bal`, giving identical minibatch class compositions under a shared shuffle.
    """
    if scores.device.type != "cpu" or labels.device.type != "cpu":
        raise ValueError("scores and labels must be on CPU")
    if scores.ndim != 1 or labels.shape != scores.shape or not len(scores):
        raise ValueError("scores and labels must be nonempty vectors of equal length")
    if not torch.isfinite(scores).all() or not torch.isfinite(labels).all():
        raise ValueError("scores and labels must be finite")
    classes, counts = torch.unique(labels, return_counts=True)
    if not (counts == counts[0]).all():
        raise ValueError("mixed novelty selection requires equal input class sizes")
    if not 0 < budget <= 1:
        raise ValueError("budget must be in (0, 1]")
    if not 0 <= high_frac <= 1:
        raise ValueError("high_frac must be in [0, 1]")

    n_c = int(counts[0])
    k_c = max(1, int(budget * n_c))
    k_high = int(round(high_frac * k_c))
    k_low = k_c - k_high
    n_high_pool = k_c
    n_low_pool = n_c - k_c

    if k_high < 0 or k_high > n_high_pool or k_low < 0 or k_low > n_low_pool:
        raise ValueError(
            f"Infeasible mixed quota: need k_high={k_high} from high_pool={n_high_pool} "
            f"and k_low={k_low} from low_pool={n_low_pool} per class "
            f"(N_c={n_c}, budget={budget}, high_frac={high_frac})"
        )

    rng = torch.Generator().manual_seed(seed)
    idx = []
    for c in classes:
        members = torch.nonzero(labels == c).flatten()
        order = torch.argsort(scores[members], descending=True, stable=True)
        sorted_members = members[order]
        high_pool = sorted_members[:k_c]
        low_pool = sorted_members[k_c:]

        if k_high == n_high_pool and k_low == 0:
            idx.append(high_pool)
        else:
            parts = []
            if k_high > 0:
                perm_h = torch.randperm(len(high_pool), generator=rng)[:k_high]
                parts.append(high_pool[perm_h])
            if k_low > 0:
                perm_l = torch.randperm(len(low_pool), generator=rng)[:k_low]
                parts.append(low_pool[perm_l])
            idx.append(torch.cat(parts))
    return torch.cat(idx)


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
        method: One of "random", "score_a", "score_b", "score_c", "score_d",
            "score_a_norm", "score_c_norm", "score_d_norm", "two_phase"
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
