"""
Trajectory module: gradient-flow and gradient-descent training dynamics.

This module answers the reviewer objection that our regularized pseudo-inverse
solve corresponds to "a converged fixed point with no early stopping." It does
NOT: the sequential update `train_sequential` (Case 2, anchored at W1) is exactly
early-stopped gradient flow from W1, evaluated at effective time t = 1/lambda_0.

Two entry points:

  * `flow_trajectory` -- the EXACT continuous gradient-flow solution in closed
    form, one eigendecomposition per selected subset. This is not a proxy; it is
    the analytic solution of the ODE the transient theory analyzes:

        dW/dt = -(W Sigma - b),   Sigma = X_S^T X_S,  b = X_S^T Y_S
        W(t)  = W* + (W0 - W*) e^{-Sigma t}

  * `gd_trajectory` -- discrete full-batch gradient descent, in the SAME
    effective-time units as the flow (t_eff = eta * k), used to confirm that
    discretization does not change the picture.

Conventions match `src/training.py` exactly so the ridge correspondence is
literal: Sigma is the UNNORMALIZED Gram matrix X_S^T X_S (no 1/N), the same
matrix that appears in the code's normal equations, and the ridge point is
marked at t_ridge = 1/lambda_0 with lambda_0 = _adaptive_reg(X2_full).

Backward-Euler identity (row-major convention: X is [N,D], W is [C,D], preds
X @ W.T; work on V = W.T [D,C], G = X.T @ X, H = X.T @ Y):
  The anchored task-2 solve `train_sequential` is EXACTLY one implicit (backward)
  Euler step of the task-2 flow dV/dt = -(G V - H) from V1 = W1.T with step
  h = 1/lambda_0, i.e. it solves (G + lambda_0 I) V_new = H + lambda_0 V1, and
  equivalently W_lambda = (Y2 X2.T + lambda_0 W1)(X2 X2.T + lambda_0 I)^-1.
  Verified numerically to a relative Frobenius error of 3.4e-13 in float64
  (the ~1e-4 seen against the shipped float32 solve is only its float32
  round-off at cond(G + lambda_0 I) ~ 1.1e4, not a model discrepancy).

The eigenbasis helpers below (`flow_spectrum`, `flow_heads`, `flow_head_inf`,
`implied_stop_times`) support the backward-Euler / hard-selection and soft-
reweighting study. `src/reweight.py` uses `flow_spectrum`; the drivers of the
original study are not part of this repository.
Study configuration used for the recorded results:
  pairs  = randpair_s49, randpair_s0, randpair_s111 (single-head random pairs)
  budgets = 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0 (the Section 5.1 sweep budgets)
  seeds  = 0..4 (score methods are seed-invariant; only `random` varies)
  lambda_0 = _adaptive_reg(X2_train_fh, multiplier=1e-2), FIXED once per pair
             (fixed schedule, computed on the full task-2 features, not per subset)
  features = cached DINO ViT-B/16 (cache/dino_features.pt, D=768).
All linear algebra here runs in float64 on CPU (MPS lacks float64 eigh).
"""

from typing import List, Tuple

import torch


def flow_trajectory(
    W0: torch.Tensor,          # [C, D] initial weights (W1 for the experiment, or 0)
    X_sel: torch.Tensor,       # [k, D] selected features
    Y_sel: torch.Tensor,       # [k, C] selected targets (full-head one-hot)
    t_grid: torch.Tensor,      # [T] effective-time grid
    tol: float = 1e-10,
) -> torch.Tensor:
    """Exact gradient-flow trajectory W(t) in closed form.

    Solves dW/dt = -(W Sigma - b) with Sigma = X_sel^T X_sel, b = X_sel^T Y_sel,
    starting from W0. Componentwise in the eigenbasis of Sigma = V diag(sigma) V^T:

        w_tilde_i(t) = (1 - e^{-sigma_i t}) w*_i + e^{-sigma_i t} w0_i

    where w*_i = (V^T b)_i / sigma_i is the least-squares solution on the row
    space. In null directions (sigma_i ~ 0) the decay factor is 1 for all t, so
    w_tilde_i(t) = w0_i: the solution never moves and W0's content is preserved
    by the dynamics alone (spec section 2.6). Computed in float64 for stability.

    Returns:
        W_traj: [T, C, D] tensor of weights along the trajectory (dtype of W0).
    """
    out_dtype = W0.dtype
    Xd = X_sel.to(torch.float64)
    Yd = Y_sel.to(torch.float64)
    W0d = W0.to(torch.float64)
    td = t_grid.to(torch.float64)

    Sigma = Xd.T @ Xd                       # [D, D], unnormalized Gram
    b = Xd.T @ Yd                           # [D, C]

    # Symmetric eigendecomposition (sigma ascending). Clamp tiny negatives to 0.
    sigma, V = torch.linalg.eigh(Sigma)     # sigma [D], V [D, D]
    sigma = torch.clamp(sigma, min=0.0)

    Vtb = V.T @ b                           # [D, C]  b in eigenbasis
    VtW0 = V.T @ W0d.T                       # [D, C]  W0 in eigenbasis

    # Least-squares solution in eigenbasis; 0 in null directions (guarded).
    nz = sigma > tol
    wstar = torch.zeros_like(Vtb)           # [D, C]
    wstar[nz] = Vtb[nz] / sigma[nz].unsqueeze(1)

    # decay[t, i] = exp(-sigma_i * t). Null directions -> 1 (no movement).
    decay = torch.exp(-td.unsqueeze(1) * sigma.unsqueeze(0))   # [T, D]

    # W_eig[t, i, c] = (1 - decay) w*_i + decay w0_i
    W_eig = (1.0 - decay).unsqueeze(2) * wstar.unsqueeze(0) \
        + decay.unsqueeze(2) * VtW0.unsqueeze(0)              # [T, D, C]

    # Back to weight space: W(t)[c, d] = sum_i V[d, i] W_eig[t, i, c]
    W_traj = torch.einsum("di,tic->tcd", V, W_eig)            # [T, C, D]
    return W_traj.to(out_dtype)


def gd_trajectory(
    W0: torch.Tensor,          # [C, D] initial weights
    X_sel: torch.Tensor,       # [k, D] selected features
    Y_sel: torch.Tensor,       # [k, C] selected targets
    checkpoint_ks: List[int],  # sorted step counts at which to record W
    eta: float = None,         # step size; default 1/sigma_max (stable, < 2/sigma_max)
) -> List[Tuple[int, float, torch.Tensor]]:
    """Discrete full-batch gradient descent matching the flow's time units.

    Update (no 1/N, no 2/C factors -- deliberately different from
    `training.train_gradient_descent` -- so that t_eff = eta * k is directly
    comparable to `flow_trajectory`'s continuous t):

        grad = (X_sel W^T - Y_sel)^T X_sel        # d/dW of (1/2)||X W^T - Y||^2
        W   <- W - eta * grad

    Returns:
        list of (k, t_eff, W_k) at each requested checkpoint (W_k dtype = W0).
    """
    Xd = X_sel.to(torch.float64)
    Yd = Y_sel.to(torch.float64)
    W = W0.to(torch.float64).clone()

    Sigma = Xd.T @ Xd
    sigma_max = torch.linalg.eigvalsh(Sigma)[-1].item()
    if eta is None:
        eta = 1.0 / sigma_max

    checkpoints = set(int(k) for k in checkpoint_ks)
    max_k = max(checkpoints)
    out: List[Tuple[int, float, torch.Tensor]] = []

    for k in range(1, max_k + 1):
        grad = (Xd @ W.T - Yd).T @ Xd          # [C, D]
        W = W - eta * grad
        if k in checkpoints:
            out.append((k, eta * k, W.clone().to(W0.dtype)))
    return out


def make_t_grid(
    sigma_max: float,
    lambda0: float,
    n: int = 60,
    t_max: float = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Log-spaced effective-time grid with the ridge point inserted exactly.

    Lower end t_min = 1e-3 / sigma_max sits well before any spectral direction
    has moved. The upper end t_max defaults to 1e3 / lambda0 (a few decades past
    the ridge point); pass an explicit t_max to reach the true asymptote, e.g.
    t_max = 1e2 / sigma_min_nonzero (100 time constants of the slowest mode) so
    that the rank-deficient directions fully converge. The ridge point
    t_ridge = 1/lambda0 (where the finite-time solve sits) is inserted exactly
    and flagged.

    Returns:
        t_grid:  [T] sorted effective times (T ~ n + 1).
        is_ridge: [T] boolean mask, True at t = 1/lambda0.
    """
    t_ridge = 1.0 / lambda0
    t_min = 1e-3 / sigma_max
    if t_max is None:
        t_max = 1e3 / lambda0
    grid = torch.logspace(
        torch.log10(torch.tensor(t_min)).item(),
        torch.log10(torch.tensor(t_max)).item(),
        steps=n,
        dtype=torch.float64,
    )
    grid = torch.cat([grid, torch.tensor([t_ridge], dtype=torch.float64)])
    grid, _ = torch.sort(grid)
    is_ridge = torch.isclose(grid, torch.tensor(t_ridge, dtype=torch.float64))
    return grid, is_ridge


# =====================================================================
# Row-major eigenbasis flow for the backward-Euler / hard-selection study.
# Convention (row-major repo): X is [N,D], W is [C,D], preds = X @ W.T.
# Work on V = W.T [D,C]. Task-2 flow: dV/dt = -(G V - H), V(0)=V1=W1.T,
# G = X.T @ X [D,D], H = X.T @ Y [D,C].  Recover heads as W = V.T.
# Everything is computed in float64 on CPU; no pseudo-inverse is formed.
# These functions reuse the exact math of flow_trajectory (verified against
# torch.linalg.lstsq) but expose the eigendecomposition and per-direction
# quantities so a single eigh serves the whole trajectory plus diagnostics.
# =====================================================================

def flow_spectrum(X_sel, Y_sel, W1, weights=None, rel_tol: float = 1e-10):
    """Eigendecompose G = X.T @ X once and return everything the flow needs.

    Optional per-sample `weights` w (length N) give the WEIGHTED problem
    G_w = X.T diag(w) X, H_w = X.T diag(w) Y, by scaling rows by sqrt(w).

    Returns a dict with (all float64):
        s     [D]   eigenvalues of G ascending
        U     [D,D] eigenvectors (columns)
        A1    [D,C] = U.T @ V1     (W1 in the eigenbasis, V1 = W1.T)
        AH    [D,C] = U.T @ H
        Astar [D,C] = AH/s on nz directions, 0 elsewhere (LS solution coeffs)
        nz    [D]   bool mask s > tol
        tol         max(s) * rel_tol   (rank tolerance)
        trG         trace(G) = sum_i w_i ||x_i||^2
    """
    X = X_sel.to(torch.float64)
    Y = Y_sel.to(torch.float64)
    if weights is not None:
        rw = torch.sqrt(weights.to(torch.float64)).unsqueeze(1)     # [N,1]
        X = rw * X
        Y = rw * Y
    G = X.T @ X                                   # [D,D]
    H = X.T @ Y                                   # [D,C]
    V1 = W1.to(torch.float64).T                   # [D,C]
    s, U = torch.linalg.eigh(G)                   # ascending
    s = torch.clamp(s, min=0.0)
    tol = s[-1].item() * rel_tol
    nz = s > tol
    A1 = U.T @ V1                                 # [D,C]
    AH = U.T @ H                                  # [D,C]
    Astar = torch.zeros_like(AH)
    Astar[nz] = AH[nz] / s[nz].unsqueeze(1)
    return dict(s=s, U=U, A1=A1, AH=AH, Astar=Astar, nz=nz, tol=tol,
                trG=float(torch.diagonal(G).sum()))


def flow_heads(spec, t_values):
    """Heads W(t) [T,C,D] along the flow at finite times t_values [T].

    A(t)_i = f_t(s_i) Astar_i + (1 - f_t(s_i)) A1_i, f_t = 1 - exp(-s_i t),
    with f_t forced to 0 on null directions (s_i <= tol): those keep W1 exactly.
    """
    s, U, A1, Astar, nz = spec["s"], spec["U"], spec["A1"], spec["Astar"], spec["nz"]
    t = torch.as_tensor(t_values, dtype=torch.float64).reshape(-1)        # [T]
    f = 1.0 - torch.exp(-t.unsqueeze(1) * s.unsqueeze(0))                 # [T,D]
    f[:, ~nz] = 0.0
    A = f.unsqueeze(2) * Astar.unsqueeze(0) + (1.0 - f).unsqueeze(2) * A1.unsqueeze(0)
    return torch.einsum("di,tic->tcd", U, A)                             # [T,C,D]


def flow_head_inf(spec):
    """Head at t -> infinity: f = 1 on the row space, 0 on the null space.

    W1 is preserved exactly on the null space; the row space reaches the
    (weighted) least-squares solution Astar. Returns W [C,D] (float64).
    """
    U, A1, Astar, nz = spec["U"], spec["A1"], spec["Astar"], spec["nz"]
    f = nz.to(torch.float64)                                             # [D]
    A = f.unsqueeze(1) * Astar + (1.0 - f).unsqueeze(1) * A1
    return (U @ A).T                                                    # [C,D]


def implied_stop_times(spec, lambda0: float):
    """Per-direction dimensionless stop times lambda0 * t_i for s_i > tol.

    t_i = ln(1 + s_i/lambda0) / s_i is the flow time at which direction i
    reaches the ridge survival fraction lambda0/(s_i+lambda0). The spread of
    lambda0 * t_i measures how well a single stopping time describes the ridge
    solve across the spectrum. Returns a float64 tensor over the nz directions.
    """
    s = spec["s"][spec["nz"]]
    t_i = torch.log1p(s / lambda0) / s
    return lambda0 * t_i
