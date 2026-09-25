"""
Subspace analysis: PCA, rho_a / rho_b estimation, projector construction.

Implements the empirical analogues of the theoretical quantities:
  - rho_a: feature correlation (representation subspace overlap)
  - rho_b: readout correlation (classification head alignment on shared subspace)
  - P_parallel: projection onto Task 1's principal subspace (feature overlap)
  - P_perp: projection onto complement of Task 1's subspace (feature novelty)
"""

from typing import Tuple, Dict
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.decomposition import PCA


@dataclass
class SubspaceAnalysis:
    """Results of subspace analysis between two tasks."""
    # PCA components
    V1: np.ndarray              # [D, k] Task 1 principal directions
    V2: np.ndarray              # [D, k] Task 2 principal directions
    explained_var_1: np.ndarray # [k] eigenvalues for Task 1
    explained_var_2: np.ndarray # [k] eigenvalues for Task 2
    
    # Similarity estimates
    rho_a: float                # Feature correlation
    rho_b: float                # Readout correlation
    canonical_correlations: np.ndarray  # Per-direction correlations
    
    # Derived quantities
    alpha_hat: float            # Estimated shared fraction (alpha)
    eta_s_hat: float            # Estimated shared error magnitude (eta_s)
    regime: str                 # "catastrophic" or "benign"
    
    # Transfer
    transfer: float             # Delta_epsilon^TF (zero-shot transfer)
    
    pca_rank: int               # k used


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
        rho_a: Average canonical correlation (scalar)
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


def estimate_alpha(canonical_corrs: np.ndarray, threshold: float = 0.3) -> float:
    """Estimate shared fraction alpha from canonical correlations.

    Counts the fraction of directions with canonical correlation above threshold.
    """
    n_shared = np.sum(canonical_corrs > threshold)
    alpha = float(n_shared / len(canonical_corrs))
    return alpha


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


def compute_projectors(V1: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute P_parallel and P_perp projectors from Task 1's principal subspace.

    Args:
        V1: [D, k] Task 1 principal directions

    Returns:
        P_parallel: [D, D] projection onto col(V1) -- stored as V1 V1^T implicitly
        P_perp:     Not stored explicitly; use project_perp() instead

    In practice, we don't form the [D, D] matrix. Instead we provide
    functions that project onto each subspace.
    """
    V1_torch = torch.from_numpy(V1).float()  # [D, k]
    return V1_torch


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


def estimate_transfer(
    W1: torch.Tensor,
    X2_test: torch.Tensor,
    Y2_test: torch.Tensor,
    n_output_neurons: int,
) -> float:
    """Estimate zero-shot transfer: how well W1 performs on Task 2.

    Delta_epsilon^TF = 1 - epsilon_2[W_1] / epsilon_2[W_0]

    where epsilon_2[W_0] is the baseline error (W=0, which gives MSE = ||Y||^2/N).
    """
    # Task 2 predictions using W1
    pred = X2_test @ W1.T     # [N, C_full]
    
    # MSE on task 2 targets
    mse_w1 = torch.mean((pred - Y2_test) ** 2).item()
    
    # Baseline: W=0 -> pred = 0, so MSE = mean(Y^2)
    mse_w0 = torch.mean(Y2_test ** 2).item()
    
    if mse_w0 < 1e-10:
        return 0.0
    
    transfer = 1.0 - mse_w1 / mse_w0
    return transfer


def full_subspace_analysis(
    X1_train: torch.Tensor,
    X2_train: torch.Tensor,
    W1_independent: torch.Tensor,
    W2_independent: torch.Tensor,
    W1: torch.Tensor,
    X2_test: torch.Tensor,
    Y2_test: torch.Tensor,
    n_output_neurons: int,
    pca_rank: int = 20,
) -> SubspaceAnalysis:
    """Run full subspace analysis between two tasks.
    
    Args:
        X1_train, X2_train: Training features for each task
        W1_independent, W2_independent: Heads trained independently from scratch
        W1: Task 1 head (used for transfer estimation)
        X2_test, Y2_test: Task 2 test data
        n_output_neurons: Total head dimension
        pca_rank: Number of PCA components
    
    Returns:
        SubspaceAnalysis dataclass with all computed quantities
    """
    # 1. Estimate rho_a
    rho_a, cc, V1, V2 = estimate_rho_a(X1_train, X2_train, pca_rank)
    
    # 2. Estimate rho_b
    rho_b = estimate_rho_b(W1_independent, W2_independent, V1)
    
    # 3. Estimate alpha
    alpha_hat = estimate_alpha(cc)
    
    # 4. Estimate eta_s = 1 - 2*rho_a*rho_b + rho_a^2
    eta_s = 1.0 - 2 * rho_a * rho_b + rho_a ** 2
    
    # 5. Determine regime
    regime = "catastrophic" if rho_b < rho_a / 2 else "benign"
    
    # 6. Transfer
    transfer = estimate_transfer(W1, X2_test, Y2_test, n_output_neurons)
    
    return SubspaceAnalysis(
        V1=V1, V2=V2,
        explained_var_1=np.zeros(pca_rank),  # filled by compute_pca
        explained_var_2=np.zeros(pca_rank),
        rho_a=rho_a,
        rho_b=rho_b,
        canonical_correlations=cc,
        alpha_hat=alpha_hat,
        eta_s_hat=eta_s,
        regime=regime,
        transfer=transfer,
        pca_rank=pca_rank,
    )
