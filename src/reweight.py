"""
Soft score reweighting with the anchored (proximal) ridge solve, plus the
matched-eps2 gap machinery used to compare reweighting rules against the
uniform baseline.

Why reweighting: the theory analyses SOFT reweighting of the task-2 sample
under gradient flow; hard selection at budget B is its sharpened limit. The
fair theory-vs-experiment comparison therefore keeps every task-2 sample and
reweights it by score.

Weights (raw_power_weights)
---------------------------
    omega_i = s_i^beta / mean,  s = clamp(sigma, 1e-12 mean|sigma|)
beta = 1 is the theory case; beta in {2, 4} are sharpened stand-ins; the
uniform baseline is w == 1 (beta = 0).

Solve (anchored at W1, ROW-MAJOR: X [N, D], W [C, D], predictions X @ W.T)
-------------------------------------------------------------------------
    min_W  sum_i w_i ||W phi(x_i) - y_i||^2 + lambda ||W - W1||_F^2
    =>  (X.T diag(w) X + lambda I) V = X.T diag(w) Y + lambda V1,   V = W.T
With G = X.T diag(w) X, H = X.T diag(w) Y and h = 1/lambda this is
(I + h G) V = V1 + h H, i.e. exactly one backward-Euler step of size h of the
task-2 gradient flow dV/dt = -(G V - H) started at V1.
lambda -> inf recovers W1 (no forgetting, no task-2 learning); lambda -> 0 is
the weighted least-squares fit on the row space of X with W1 kept on the
null space (the fixed point of that flow). The sweep runs in float64 on CPU:
one eigh per weighted Gram, then every lambda is a diagonal rescale
(flow_spectrum + anchored_heads_from_spectrum).

Matched-eps2 gap
----------------
For a score run S and the uniform run U on the same pair:
  1. trim each sweep to its monotone branch: scan from high lambda, keep the
     points that set a new running minimum of eps2;
  2. restrict to the overlap of the surviving eps2 ranges;
  3. interpolate U's eps1 at S's eps2 values;
  4. G = eps1_U - eps1_S,  G_rel = G / eps1_U   (> 0: S forgets less);
  5. normalise x per pair as u = (eps2 - eps2_min) / (eps2_max - eps2_min)
     from U's branch endpoints and interpolate onto a shared 41-point grid.
Uniform against itself returns G == 0 exactly.
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.stats import rankdata


BETAS = [1.0, 2.0, 4.0]
# lambda / lambda_ref, high -> low: 8 points per decade from 1e6 down to 1e-3, i.e.
# lambda = 1e4 .. 1e-5 x tr(X2^T X2)/D for lambda_ref = 1e-2 tr(X2^T X2)/D.
LAM_RATIOS = np.logspace(6.0, -3.0, 73)
U_GRID = np.linspace(0.0, 1.0, 41)
REL_TOL = 1e-9        # overlap tolerance in matched_gap (see there)


# =====================================================================
# Weights
# =====================================================================

def percentile_ranks(scores: torch.Tensor) -> np.ndarray:
    """u_i = rank_i / N with average ranks for ties; values in (0, 1]."""
    s = np.asarray(scores.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    return rankdata(s, method="average") / len(s)


def raw_power_weights(scores: torch.Tensor, beta: float) -> torch.Tensor:
    """Raw-score power weights, float64:

        floor = 1e-12 * mean(|sigma|)
        s     = clamp(sigma, min=floor)
        omega = exp(beta * log s - max_i(beta * log s_i))     (overflow-safe s^beta)
        omega = omega * N / sum(omega)                         (sum N, i.e. mean 1)

    This keeps the score's own scale, so the covariance tilt X.T diag(omega) X
    is the one the theory predicts.
    """
    sig = np.asarray(scores.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    floor = 1e-12 * np.mean(np.abs(sig))
    s_ = np.maximum(sig, floor)
    logw = float(beta) * np.log(s_)
    w = np.exp(logw - logw.max())
    w = w * len(w) / w.sum()
    return torch.from_numpy(w).to(torch.float64)


def uniform_weights(n: int) -> torch.Tensor:
    return torch.ones(n, dtype=torch.float64)


# =====================================================================
# Weighted anchored solve
# =====================================================================

def flow_spectrum(X_sel, Y_sel, W1, weights=None, rel_tol: float = 1e-10):
    """Eigendecompose G = X.T @ X once and return everything the solve needs.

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


def anchored_heads_from_spectrum(spec: Dict, lams: np.ndarray) -> torch.Tensor:
    """Heads W_lambda [L, C, D] for every lambda in `lams` from one spectrum.

    In the eigenbasis of G_w the anchored solve is diagonal:
        A_lambda_i = (AH_i + lambda A1_i) / (s_i + lambda).
    lambda = inf  -> A1 (W1);  lambda = 0 -> Astar on the row space, A1 on
    the null space (s_i <= tol), i.e. the gradient-flow fixed point.
    """
    s, U, A1, AH, Astar, nz = (spec["s"], spec["U"], spec["A1"], spec["AH"],
                               spec["Astar"], spec["nz"])
    out = []
    for lam in lams:
        if np.isinf(lam):
            A = A1.clone()
        elif lam == 0.0:
            A = torch.where(nz.unsqueeze(1), Astar, A1)
        else:
            A = (AH + lam * A1) / (s + lam).unsqueeze(1)
        out.append((U @ A).T)
    return torch.stack(out, dim=0)                                       # [L, C, D]


def mse(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor) -> float:
    """(1/(N C)) ||X W.T - Y||_F^2, computed in float64."""
    pred = X.to(torch.float64) @ W.to(torch.float64).T
    return float(torch.mean((pred - Y.to(torch.float64)) ** 2))


def accuracy(W: torch.Tensor, X: torch.Tensor, y_local: torch.Tensor,
             offset: int, n_classes: int) -> float:
    logits = X.to(torch.float64) @ W.to(torch.float64).T
    preds = torch.argmax(logits[:, offset:offset + n_classes], dim=1)
    return float((preds == (y_local - offset)).to(torch.float64).mean())


def anchored_sweep(
    W1: torch.Tensor,
    X: torch.Tensor,
    Y: torch.Tensor,
    weights: torch.Tensor,
    lam_ref: float,
    lam_ratios: np.ndarray = LAM_RATIOS,
    eval_sets: Optional[Dict[str, Tuple]] = None,
) -> Dict[str, np.ndarray]:
    """Anchored weighted ridge sweep over lambda = lam_ratio * lam_ref.

    The sweep is bracketed by the two endpoints lam_ratio = inf (W1) and
    lam_ratio = 0 (weighted least squares), so a downstream trade-off curve
    spans the whole path.

    eval_sets: name -> (X_test, Y_test) or (X_test, Y_test, y_local, offset, C)
    Returns dict of arrays keyed 'lam_ratio', 'lam', 'eps_<name>' and, when
    labels are given, 'acc_<name>'; all ordered high lambda -> low lambda.
    """
    spec = flow_spectrum(X, Y, W1, weights=weights)
    ratios = np.concatenate([[np.inf], np.asarray(lam_ratios, dtype=np.float64), [0.0]])
    lams = ratios * lam_ref
    heads = anchored_heads_from_spectrum(spec, lams)
    out = {"lam_ratio": ratios, "lam": lams}
    for name, es in (eval_sets or {}).items():
        Xt, Yt = es[0], es[1]
        out[f"eps_{name}"] = np.array([mse(Wl, Xt, Yt) for Wl in heads])
        if len(es) == 5:
            y_local, offset, C = es[2], es[3], es[4]
            out[f"acc_{name}"] = np.array([accuracy(Wl, Xt, y_local, offset, C) for Wl in heads])
    return out


# =====================================================================
# Matched-eps2 gap machinery
# =====================================================================

def monotone_branch(lam: np.ndarray, eps1: np.ndarray, eps2: np.ndarray
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scan from high lambda to low; keep points setting a new running min of eps2.

    Returns (lam, eps1, eps2) restricted to the branch, ordered by decreasing
    lambda (hence strictly decreasing eps2).
    """
    order = np.argsort(-np.asarray(lam, dtype=np.float64), kind="stable")
    lam_s, e1_s, e2_s = (np.asarray(a, dtype=np.float64)[order] for a in (lam, eps1, eps2))
    keep = []
    best = np.inf
    for i, e2 in enumerate(e2_s):
        if e2 < best:
            keep.append(i)
            best = e2
    keep = np.asarray(keep, dtype=int)
    return lam_s[keep], e1_s[keep], e2_s[keep]


def matched_gap(
    ref: Tuple[np.ndarray, np.ndarray, np.ndarray],
    run: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, np.ndarray]:
    """Compare `run` against `ref` at matched eps2 (both already monotone branches).

    ref / run are (lam, eps1, eps2) in decreasing-lambda order.
    Returns dict with, at the run's eps2 values inside the overlap:
        eps2, eps1_run, eps1_ref (interpolated), G, G_rel, u
    and the ref endpoints eps2_min / eps2_max used for u.
    """
    _, e1_ref, e2_ref = ref
    _, e1_run, e2_run = run
    # Relative tolerance: the lambda = inf point is the same W1 for every rule,
    # but float64 round-off (~1e-17) can put the run's copy a hair above the
    # reference's; without the tolerance that point (u = 1) would be dropped.
    lo = max(e2_ref.min(), e2_run.min()) * (1.0 - REL_TOL)
    hi = min(e2_ref.max(), e2_run.max()) * (1.0 + REL_TOL)
    m = (e2_run >= lo) & (e2_run <= hi)
    e2 = e2_run[m]
    e1r = e1_run[m]
    # np.interp needs increasing x; the branches are decreasing in eps2.
    xp = e2_ref[::-1]
    fp = e1_ref[::-1]
    e1u = np.interp(e2, xp, fp)
    G = e1u - e1r
    G_rel = G / e1u
    e2_min, e2_max = e2_ref.min(), e2_ref.max()
    u = (e2 - e2_min) / (e2_max - e2_min) if e2_max > e2_min else np.full_like(e2, np.nan)
    u = np.clip(u, 0.0, 1.0)
    return dict(eps2=e2, eps1_run=e1r, eps1_ref=e1u, G=G, G_rel=G_rel, u=u,
                eps2_min=e2_min, eps2_max=e2_max)


def gap_on_grid(gap: Dict[str, np.ndarray], key: str = "G_rel",
                u_grid: np.ndarray = U_GRID) -> np.ndarray:
    """Interpolate gap[key] (indexed by gap['u']) onto u_grid; NaN outside the overlap."""
    u = gap["u"]
    y = gap[key]
    if len(u) < 2 or np.any(np.isnan(u)):
        return np.full(len(u_grid), np.nan)
    order = np.argsort(u)
    u_s, y_s = u[order], y[order]
    out = np.interp(u_grid, u_s, y_s)
    # REL_TOL guards the u = 1 grid point: the shared W1 endpoint can land a
    # hair below u = 1 through round-off (see matched_gap).
    out[(u_grid < u_s[0] - REL_TOL) | (u_grid > u_s[-1] + REL_TOL)] = np.nan
    return out


def sweep_branch(df_run) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monotone branch from a DataFrame slice with columns lam, eps1, eps2."""
    return monotone_branch(df_run["lam"].to_numpy(), df_run["eps1"].to_numpy(),
                           df_run["eps2"].to_numpy())
