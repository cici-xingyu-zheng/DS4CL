"""
Scoring module: per-sample scores for Task 2 selection and reweighting.

Two scores, both norm-normalized (divided by ||phi(x)||^2):

  residual = ||W1 phi(x) - y||^2 / ||phi(x)||^2
             Rayleigh quotient of the Task 1 head's error on this sample.
             Theory: s^T R s, with R the Task 1 residual covariance.
  novelty  = ||P_perp phi(x)||^2 / ||phi(x)||^2
             fraction of the sample's energy outside the Task 1 subspace.
             Theory: s^T Sigma_perp s.

plus `random`, the uniform baseline.

The normalization is not an option here, it is the definition. The raw
quantities grow with ||phi(x)||, so large-norm samples rank high regardless of
direction; dividing by ||phi(x)||^2 isolates direction, which is what the
theory's isotropic-latent assumption describes.
"""

from typing import Dict

import torch
import numpy as np

from .subspace import project_perp

# The two score rules, in canonical order. `random` is a baseline, not a rule.
SCORE_NAMES = ("residual", "novelty")


def compute_residuals(
    X: torch.Tensor,          # [N, D] Task 2 features
    Y: torch.Tensor,          # [N, C] Task 2 targets (full head size)
    W1: torch.Tensor,         # [C, D] Task 1 trained head
) -> torch.Tensor:
    """Per-sample squared prediction error ||W1 phi(x) - y||^2, before normalization."""
    pred = X @ W1.T           # [N, C]
    return torch.sum((pred - Y) ** 2, dim=1)  # [N]


def compute_novelty_norms(
    X: torch.Tensor,          # [N, D] Task 2 features
    V1: torch.Tensor,         # [D, k] Task 1 PCA directions
) -> torch.Tensor:
    """Per-sample novelty norm ||P_perp phi(x)||^2, before normalization."""
    X_perp = project_perp(X, V1)             # [N, D]
    return torch.sum(X_perp ** 2, dim=1)     # [N]


def compute_all_scores(
    X2: torch.Tensor,         # [N, D] Task 2 features
    Y2: torch.Tensor,         # [N, C] Task 2 targets (full head size)
    W1: torch.Tensor,         # [C, D] Task 1 trained head
    V1: torch.Tensor,         # [D, k] Task 1 PCA directions
) -> Dict[str, torch.Tensor]:
    """Return {"residual", "novelty", "random"} -> [N] score tensors.

    The two rule names are exactly the strings used as the `rule` column in
    results/reweight/*.csv, as the keys of plot_utils.COLORS, and as selection
    method ids in src/selection.py, so a name never has to be translated
    between the scoring, selection and plotting layers.
    """
    phi_norm_sq = torch.sum(X2 ** 2, dim=1)              # [N]
    residual = compute_residuals(X2, Y2, W1) / phi_norm_sq
    novelty = compute_novelty_norms(X2, V1) / phi_norm_sq
    return {
        "residual": residual,
        "novelty": novelty,
        "random": torch.rand(len(X2)),                   # uniform baseline
    }


def score_statistics(scores: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, float]]:
    """Summary statistics per score (logging / diagnostics)."""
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
