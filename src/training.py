"""
Training module: linear head training.

Primary method: pseudo-inverse (exact, instant).
  W* = Y^T X (X^T X)^{-1} = Y^T X^+

This is equivalent to gradient descent at convergence for MSE loss,
dramatically faster, and matches the theory exactly.

Optional: gradient descent (for studying finite-time effects / Mechanism 1).
"""

from typing import Optional, Tuple

import torch
import numpy as np

from .utils import log


def _adaptive_reg(X: torch.Tensor, multiplier: float = 1e-2) -> float:
    """Compute adaptive Tikhonov regularization: lambda_ = multiplier * tr(X^T X) / D.

    Scales with the data's energy, preventing catastrophic amplification
    when X is near rank-deficient (N ~ D or N < D).

    Args:
        multiplier: coefficient for the ridge. 1e-2 for multi-head (disjoint),
            1e-3 for single-head (shared neurons).
    """
    D = X.shape[1]
    trace_XtX = torch.sum(X * X).item()  # tr(X^T X) = sum of squared entries
    return multiplier * trace_XtX / D


def _check_W(W: torch.Tensor, X: torch.Tensor, context: str):
    """Warn if W has NaNs or extreme values (condition number issue)."""
    if torch.any(torch.isnan(W)) or torch.max(torch.abs(W)).item() > 1e6:
        # Compute condition number for diagnostic
        try:
            s = torch.linalg.svdvals(X)
            cond = (s[0] / s[-1]).item() if s[-1] > 0 else float('inf')
        except Exception:
            cond = float('inf')
        max_abs = torch.max(torch.abs(W)).item()
        has_nan = torch.any(torch.isnan(W)).item()
        log(f"WARNING [{context}]: W has NaN={has_nan}, max|W|={max_abs:.1e}, "
            f"cond(X)={cond:.1e}, X shape={list(X.shape)}", "warn")


def train_pseudo_inverse(
    X: torch.Tensor,           # [N, D] features
    Y: torch.Tensor,           # [N, C] one-hot targets
    reg: Optional[float] = None,  # Tikhonov regularization (None = adaptive)
    ridge_lambda: Optional[float] = None,  # Fixed ridge override (takes precedence)
) -> torch.Tensor:
    """Train linear head via pseudo-inverse: W = Y^T X (X^T X + lambda_*I)^{-1}.

    Returns:
        W: [C, D] weight matrix
    """
    N, D = X.shape

    # Ridge priority: explicit ridge_lambda > explicit reg > adaptive
    if ridge_lambda is not None:
        reg = ridge_lambda
    elif reg is None:
        reg = _adaptive_reg(X)

    # Always use explicit regularization (X^T X + lambda_*I) for stability
    XtX = X.T @ X + reg * torch.eye(D)   # [D, D]
    XtY = X.T @ Y                         # [D, C]
    W = torch.linalg.solve(XtX, XtY).T    # [C, D]

    _check_W(W, X, "train_pseudo_inverse")
    return W


def train_from_zero(
    X: torch.Tensor,           # [N, D] features
    Y: torch.Tensor,           # [N, C] targets
    ridge_lambda: Optional[float] = None,
) -> torch.Tensor:
    """Train linear head from W=0 initialization. Same as pseudo-inverse."""
    return train_pseudo_inverse(X, Y, ridge_lambda=ridge_lambda)


def train_sequential(
    W1: torch.Tensor,          # [C, D] head after Task 1
    X2_sel: torch.Tensor,      # [k, D] selected Task 2 features
    Y2_sel: torch.Tensor,      # [k, C] selected Task 2 targets
    ridge_lambda: Optional[float] = None,  # Fixed ridge override
) -> torch.Tensor:
    """Train on Task 2 starting from W1 (sequential continual learning).

    This implements the key equation from the paper:
      W2 = W1 (I - U2 U2^T) + B2 A2^+

    In the pseudo-inverse form, at convergence:
      W2 = Y2^T X2 (X2^T X2)^{-1}  on col(X2)
      W2 = W1                        on ker(X2^T)  [orthogonal complement]

    Equivalently: the update is W2 = W1 + (Y2 - X2 W1^T)^T X2 (X2^T X2)^{-1}
    which adds the pseudo-inverse correction for Task 2 residuals.
    """
    k, D = X2_sel.shape

    # Fixed ridge if provided, otherwise adaptive on the selected subset
    reg = ridge_lambda if ridge_lambda is not None else _adaptive_reg(X2_sel)

    # Residual: what W1 gets wrong on selected Task 2 data
    residual = Y2_sel - X2_sel @ W1.T    # [k, C]

    # Correction via regularized pseudo-inverse
    # delta_W = residual^T @ X2_sel @ (X2_sel^T X2_sel + lambda_*I)^{-1}
    XtX = X2_sel.T @ X2_sel + reg * torch.eye(D)
    XtR = X2_sel.T @ residual
    delta_W = torch.linalg.solve(XtX, XtR).T

    _check_W(delta_W, X2_sel, "train_sequential")

    W2 = W1 + delta_W
    return W2


def train_gradient_descent(
    W_init: torch.Tensor,      # [C, D] initial weights
    X: torch.Tensor,           # [N, D] features
    Y: torch.Tensor,           # [N, C] targets
    lr: float = 0.01,
    epochs: int = 100,
    record_trajectory: bool = False,
) -> Tuple[torch.Tensor, Optional[list]]:
    """Train via gradient descent on MSE loss (for Mechanism 1 / finite-time analysis).

    dW/dt = -2/C * (WX^T - Y^T) X (X^T X) / N

    Discrete version: W <- W - lr * (W @ X^T - Y^T) @ X / N

    Returns:
        W: [C, D] final weights
        trajectory: list of (t, W_t) if record_trajectory else None
    """
    W = W_init.clone()
    N = X.shape[0]
    C = Y.shape[1]

    trajectory = [] if record_trajectory else None

    for epoch in range(epochs):
        # Population gradient (full batch)
        pred = X @ W.T           # [N, C]
        error = pred - Y         # [N, C]
        grad = (2.0 / C) * error.T @ X / N   # [C, D]

        W = W - lr * grad

        if record_trajectory and (epoch % 10 == 0 or epoch == epochs - 1):
            trajectory.append((epoch, W.clone()))

    return W, trajectory
