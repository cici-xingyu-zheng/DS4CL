"""
Training module: ridge solve for a linear head trained from zero.

    W = Y^T X (X^T X + lambda I)^{-1}

used for the task-1 head W1 and for the independent task-2 head behind rho_b.
The anchored task-2 solve (ridge toward W1) is in src/reweight.py.
"""

from typing import Optional

import torch

from .utils import log


def _adaptive_reg(X: torch.Tensor, multiplier: float = 1e-2) -> float:
    """Compute adaptive Tikhonov regularization: lambda_ = multiplier * tr(X^T X) / D.

    Scales with the data's energy, preventing catastrophic amplification
    when X is near rank-deficient (N ~ D or N < D).

    Args:
        multiplier: coefficient for the ridge. The sweeps use 1e-3 for the
            task-1 head and 1e-2 for the default task-2 lambda.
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
    """Train a linear head by ridge regression: W = Y^T X (X^T X + lambda_*I)^{-1}.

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
    """Train a linear head from W = 0 (ridge toward zero)."""
    return train_pseudo_inverse(X, Y, ridge_lambda=ridge_lambda)
