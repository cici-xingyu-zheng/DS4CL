"""
Subspace analysis: PCA, rho_a / rho_b estimation, projector construction.

Implements the empirical analogues of the theoretical quantities:
  - rho_a: feature correlation. Mean of the canonical correlations above a
           threshold (0.3) between the top-k principal subspaces of the two
           tasks' features (estimate_rho_a + estimate_rho_a_corrected).
  - rho_b: readout correlation. sqrt(2) x the cosine between the two
           independently trained heads, projected onto the task-1 principal
           subspace (estimate_rho_b).
  - P_perp: projection onto the complement of the task-1 principal subspace
           (used by the novelty score).
"""

from typing import Tuple

import numpy as np
import torch
from sklearn.decomposition import PCA


def compute_pca(X: torch.Tensor, k: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute PCA on feature matrix.
    
    Args:
        X: [N, D] feature matrix
        k: Number of principal components
    
    Returns:
        components: [D, k] principal directions (columns)
        explained_variance: [k] eigenvalues
        mean: [D] data mean
    """
    X_np = X.numpy() if isinstance(X, torch.Tensor) else X
    
    pca = PCA(n_components=k)
    pca.fit(X_np)
    
    components = pca.components_.T    # [D, k] -- columns are principal directions
    explained_var = pca.explained_variance_
    mean = pca.mean_
    
    return components, explained_var, mean


def estimate_rho_a(
    X1: torch.Tensor,
    X2: torch.Tensor,
    k: int = 50,
) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate feature correlation rho_a via principal subspace overlap.

    Computes canonical correlations between the top-k PCA subspaces
    of the two task representations.

    Args:
        X1: [N1, D] Task 1 features
        X2: [N2, D] Task 2 features
        k:  PCA rank

    Returns:
        rho_a: Average of all k canonical correlations (the pipeline uses
               estimate_rho_a_corrected on canonical_corrs instead)
        canonical_corrs: [k] per-direction correlations
        V1: [D, k] Task 1 principal directions
        V2: [D, k] Task 2 principal directions
    """
    V1, eig1, _ = compute_pca(X1, k)   # [D, k]
    V2, eig2, _ = compute_pca(X2, k)   # [D, k]
    
    # Canonical correlations = singular values of V1^T V2
    M = V1.T @ V2                        # [k, k]
    singular_values = np.linalg.svd(M, compute_uv=False)  # [k]
    
    # Clip to [0, 1] (numerical precision)
    canonical_corrs = np.clip(singular_values, 0.0, 1.0)
    
    # rho_a = average canonical correlation
    rho_a = float(np.mean(canonical_corrs))
    
    return rho_a, canonical_corrs, V1, V2


def estimate_rho_b(
    W1: torch.Tensor,
    W2: torch.Tensor,
    V_shared: np.ndarray,
) -> float:
    """Estimate readout correlation rho_b on the shared representation subspace.
    
    Projects both classification heads onto the shared subspace and
    takes sqrt(2) times their cosine similarity (the raw cosine is low by
    a factor 1/sqrt(2)).
    
    Args:
        W1: [C, D] Task 1 classification head (trained independently)
        W2: [C, D] Task 2 classification head (trained independently)
        V_shared: [D, k] shared subspace directions
    
    Returns:
        rho_b: Readout correlation (sqrt(2) * cosine)
    """

    W1_np = W1.numpy() if isinstance(W1, torch.Tensor) else W1
    W2_np = W2.numpy() if isinstance(W2, torch.Tensor) else W2
    
    # Project heads onto shared subspace
    # W_projected = W @ V @ V^T, but we only need W @ V for the inner product
    W1_proj = W1_np @ V_shared  # [C1, k]
    W2_proj = W2_np @ V_shared  # [C2, k]
    
    # Flatten and compute cosine similarity
    w1_flat = W1_proj.flatten()
    w2_flat = W2_proj.flatten()
    
    norm1 = np.linalg.norm(w1_flat)
    norm2 = np.linalg.norm(w2_flat)
    
    if norm1 < 1e-10 or norm2 < 1e-10:
        return 0.0
    
    # The raw head cosine underestimates rho_b by a factor 1/sqrt(2); rescale.
    rho_b = float(np.sqrt(2.0) * np.dot(w1_flat, w2_flat) / (norm1 * norm2))
    return rho_b


def estimate_rho_a_corrected(
    canonical_corrs: np.ndarray,
    threshold: float = 0.3,
) -> float:
    """Mean of canonical correlations that exceed `threshold`.

    Corrects `estimate_rho_a` (which averages all k directions and is
    diluted by near-zero tail singular values). Only directions that are
    truly shared between the two subspaces contribute.

    Returns 0.0 if no correlations exceed the threshold -- this maps
    cleanly to the "no shared subspace" limit in
        eta_s = 1 - 2*rho_a*rho_b + rho_a^2.
    """
    above = canonical_corrs[canonical_corrs > threshold]
    if above.size == 0:
        return 0.0
    return float(above.mean())


def project_parallel(X: torch.Tensor, V1: torch.Tensor) -> torch.Tensor:
    """Project X onto Task 1's principal subspace: X @ V1 @ V1^T.
    
    Args:
        X: [N, D] feature matrix
        V1: [D, k] principal directions
    
    Returns:
        X_par: [N, D] projected features
    """
    # X_par = X @ V1 @ V1^T  (but computed efficiently)
    coeffs = X @ V1           # [N, k]
    X_par = coeffs @ V1.T     # [N, D]
    return X_par


def project_perp(X: torch.Tensor, V1: torch.Tensor) -> torch.Tensor:
    """Project X onto complement of Task 1's subspace: X - X @ V1 @ V1^T.
    
    Args:
        X: [N, D] feature matrix
        V1: [D, k] principal directions
    
    Returns:
        X_perp: [N, D] projected features
    """
    return X - project_parallel(X, V1)
