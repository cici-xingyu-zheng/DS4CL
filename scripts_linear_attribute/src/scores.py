"""
Scoring module: compute Score A, B, C, D (and norm-normalized variants) for Task 2 samples.

Theory mapping (from the paper):
  Score A = s^T R s                        -> ||W1 phi(x) - y||^2           (residual magnitude)
  Score B = -s^T R s                       -> -||W1 phi(x) - y||^2          (negative residual -- easy examples)
  Score C = s^T Sigma_perp s               -> ||P_perp phi(x)||^2           (pure feature novelty)
  Score D = rank(Score A) * rank(Score C)   -> rank-normalized residual * novelty product

Norm-normalized variants (divide by appropriate power of ||phi(x)||^2):
  Score A (norm) = Score A / ||phi(x)||^2  -> Rayleigh quotient of residual
  Score C (norm) = Score C / ||phi(x)||^2  -> fraction of energy in novel subspace
  Score D (norm) = rank(Score A norm) * rank(Score C norm)  -> rank-normalized product of norm variants
"""

from typing import Dict

import torch
import numpy as np
from scipy.stats import rankdata

from .subspace import project_parallel, project_perp


def compute_residuals(
    X: torch.Tensor,          # [N, D] Task 2 features
    Y: torch.Tensor,          # [N, C] Task 2 one-hot targets (full head size)
    W1: torch.Tensor,         # [C, D] Task 1 trained head
) -> torch.Tensor:
    """Compute per-sample squared prediction error: ||W1 phi(x) - y||^2.

    This is the deep-network analogue of s^T R s.
    """
    pred = X @ W1.T           # [N, C]
    residuals_sq = torch.sum((pred - Y) ** 2, dim=1)  # [N]
    return residuals_sq


def compute_overlap_norms(
    X: torch.Tensor,          # [N, D] Task 2 features
    V1: torch.Tensor,         # [D, k] Task 1 PCA directions
) -> torch.Tensor:
    """Compute per-sample overlap norm: ||P_parallel phi(x)||^2.

    This is the deep-network analogue of s^T Sigma_parallel s.
    """
    X_par = project_parallel(X, V1)          # [N, D]
    overlap_sq = torch.sum(X_par ** 2, dim=1)  # [N]
    return overlap_sq


def compute_novelty_norms(
    X: torch.Tensor,          # [N, D] Task 2 features
    V1: torch.Tensor,         # [D, k] Task 1 PCA directions
) -> torch.Tensor:
    """Compute per-sample novelty norm: ||P_perp phi(x)||^2.

    This is the deep-network analogue of s^T Sigma_perp s.
    """
    X_perp = project_perp(X, V1)             # [N, D]
    novelty_sq = torch.sum(X_perp ** 2, dim=1)  # [N]
    return novelty_sq


def compute_all_scores(
    X2: torch.Tensor,         # [N, D] Task 2 features
    Y2: torch.Tensor,         # [N, C] Task 2 targets (full head size)
    W1: torch.Tensor,         # [C, D] Task 1 trained head
    V1: torch.Tensor,         # [D, k] Task 1 PCA directions
) -> Dict[str, torch.Tensor]:
    """Compute all scoring functions for Task 2 samples.

    Returns dict mapping score name -> [N] score tensor.

    Norm-normalized variants (score_a_norm, score_c_norm, score_d_norm) remove
    the feature-norm confound to isolate directional selection, following the
    theoretical assumption of isotropic latent variables.
    """
    # Base components
    residuals = compute_residuals(X2, Y2, W1)    # [N]
    overlap = compute_overlap_norms(X2, V1)       # [N]
    novelty = compute_novelty_norms(X2, V1)       # [N]

    # Feature norm squared, reused for all normalized variants
    phi_norm_sq = torch.sum(X2 ** 2, dim=1)      # [N]

    # Norm-normalized components (used for score_d_norm)
    a_norm = residuals / phi_norm_sq
    c_norm = novelty / phi_norm_sq

    # Rank-based normalization for Score D: convert each component to
    # percentile ranks in (0, 1] before multiplying, so neither A nor C
    # dominates due to scale differences.
    N = len(X2)
    rank_a = torch.from_numpy(rankdata(residuals.numpy(), method='average') / N).float()
    rank_c = torch.from_numpy(rankdata(novelty.numpy(), method='average') / N).float()
    rank_a_norm = torch.from_numpy(rankdata(a_norm.numpy(), method='average') / N).float()
    rank_c_norm = torch.from_numpy(rankdata(c_norm.numpy(), method='average') / N).float()

    scores = {
        "score_a": residuals,                      # residual magnitude
        "score_b": -residuals,                     # negative residual (easy examples)
        "score_c": novelty,                         # pure feature novelty (regime-invariant)
        "score_d": rank_a * rank_c,                # rank(residual) * rank(novelty)
        "score_a_norm": a_norm,                    # Rayleigh quotient of residual
        "score_c_norm": c_norm,                    # fraction of energy in novel subspace
        "score_d_norm": rank_a_norm * rank_c_norm, # rank(norm-residual) * rank(norm-novelty)
        "random":  torch.rand(len(X2)),            # uniform random baseline
    }

    return scores


def score_statistics(scores: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    """Compute summary statistics for each score (for logging/diagnostics)."""
    stats = {}
    for name, s in scores.items():
        s_np = s.numpy()
        stats[name] = {
            "mean": float(np.mean(s_np)),
            "std": float(np.std(s_np)),
            "min": float(np.min(s_np)),
            "max": float(np.max(s_np)),
            "median": float(np.median(s_np)),
        }
    return stats
