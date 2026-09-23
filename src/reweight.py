"""
Soft score reweighting with the anchored (proximal) ridge solve, plus the
matched-eps2 gap machinery used to compare reweighting rules against the
uniform baseline.

Why reweighting: the theory analyses SOFT reweighting of the task-2 sample
under gradient flow; hard selection at budget B is its sharpened limit. The
fair theory-vs-experiment comparison therefore keeps every task-2 sample and
reweights it by score.

Weights (see raw_power_weights / rank_weights)
-------
    raw  (default, paper convention): omega_i = s_i^beta / mean, s = clamp(sigma, 1e-12 mean|sigma|)
    rank (earlier runs):              w_i = u_i^beta / mean,   u = percentile rank in (0, 1]
beta = 1 is the theory case; beta in {2, 4} are sharpened stand-ins; the
uniform baseline is w == 1 (beta = 0).

Solve (anchored at W1, ROW-MAJOR: X [N, D], W [C, D], predictions X @ W.T)
-------------------------------------------------------------------------
    min_W  sum_i w_i ||W phi(x_i) - y_i||^2 + lambda ||W - W1||_F^2
    =>  (X.T diag(w) X + lambda I) V = X.T diag(w) Y + lambda V1,   V = W.T
lambda -> inf recovers W1 (no forgetting, no task-2 learning); lambda -> 0 is
the weighted least-squares fit on the row space of X with W1 kept on the
null space. `src.training.train_sequential` is this solve with w == 1 in
float32; here the sweep runs in float64 on CPU (one eigh per weighted Gram,
then every lambda is a diagonal rescale).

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
Uniform against itself returns G == 0 exactly (checked in the plot script).
"""

from typing import Dict, Optional, Tuple

import numpy as np
import torch
from scipy.stats import rankdata

from .trajectory import flow_spectrum


BETAS = [1.0, 2.0, 4.0]
# lambda / lambda_ref, high -> low. Dense grid: 8 points per decade from 1e6 down to
# 1e-3. The original 25-point grid [1e3, 1e-3] left u in (~0.16, 1) of the trade-off
# curve with no sample (lambda/lambda_ref = 1e3 already sits at u ~ 0.1-0.16), so the
# matched-eps2 gap there was pure linear interpolation to the W1 endpoint.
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


def rank_weights(scores: torch.Tensor, beta: float) -> torch.Tensor:
    """Percentile-rank weights w_i = u_i^beta / mean (float64). beta = 0 gives w == 1."""
    u = percentile_ranks(scores)
    w = u ** float(beta)
    w = w / w.mean()
    return torch.from_numpy(w).to(torch.float64)


def raw_power_weights(scores: torch.Tensor, beta: float) -> torch.Tensor:
    """Raw-score power weights (paper-experiment convention), float64:

        floor = 1e-12 * mean(|sigma|)
        s     = clamp(sigma, min=floor)
        omega = exp(beta * log s - max_i(beta * log s_i))     (overflow-safe s^beta)
        omega = omega * N / sum(omega)                         (sum N, i.e. mean 1)

    Unlike the rank transform this keeps the score's own scale, so the
    covariance tilt X.T diag(omega) X is the one the theory predicts.
    """
    sig = np.asarray(scores.detach().cpu().numpy(), dtype=np.float64).reshape(-1)
    floor = 1e-12 * np.mean(np.abs(sig))
    s_ = np.maximum(sig, floor)
    logw = float(beta) * np.log(s_)
    w = np.exp(logw - logw.max())
    w = w * len(w) / w.sum()
    return torch.from_numpy(w).to(torch.float64)


WEIGHT_MODES = {"raw": raw_power_weights, "rank": rank_weights}
DEFAULT_WEIGHT_MODE = "raw"


def score_to_weights(scores: torch.Tensor, beta: float, mode: str = DEFAULT_WEIGHT_MODE) -> torch.Tensor:
    """Dispatch: mode 'raw' (default, paper convention) or 'rank' (percentile ranks)."""
    return WEIGHT_MODES[mode](scores, beta)


def uniform_weights(n: int) -> torch.Tensor:
    return torch.ones(n, dtype=torch.float64)


# =====================================================================
# Weighted anchored solve
# =====================================================================

def train_weighted_anchored(
    W1: torch.Tensor,        # [C, D]
    X: torch.Tensor,         # [N, D]
    Y: torch.Tensor,         # [N, C]
    weights: torch.Tensor,   # [N]  (mean 1)
    lam: float,
) -> torch.Tensor:
    """Direct float64 solve of (X.T diag(w) X + lam I) V = X.T diag(w) Y + lam V1.

    Used for unit checks; the sweep uses `anchored_sweep` (one eigh, all lambdas).
    Returns W [C, D] in float64.
    """
    Xd = X.to(torch.float64)
    Yd = Y.to(torch.float64)
    w = weights.to(torch.float64).unsqueeze(1)
    V1 = W1.to(torch.float64).T
    D = Xd.shape[1]
    G = Xd.T @ (w * Xd)
    H = Xd.T @ (w * Yd)
    V = torch.linalg.solve(G + lam * torch.eye(D, dtype=torch.float64), H + lam * V1)
    return V.T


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
