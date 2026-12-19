"""
Selection module: the uniform-random subset used as the uniform-at-B reference
for hard selection. (Score-based top-k selection is in
scripts_linear_cifar/run_selection_sweep.py: top-k by percentile rank of the score.)
"""

import torch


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
