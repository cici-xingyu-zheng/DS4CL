"""
Weighted anchored ridge solve + score-to-weight maps.

Objective (no 1/N in the data term):

    W(lam) = argmin_W  sum_i w_i ||W phi_i - y_i||^2  +  lam ||W - W1||_F^2
           = [ (Phi^T diag(w) Phi + lam I)^{-1} (Phi^T diag(w) Y + lam W1^T) ]^T

    lam -> inf : W1 exactly (no task-2 learning, no forgetting)
    lam -> 0   : weighted least squares on row(Phi); W1 kept on the null
                 space of the weighted Gram

With w == 1 and lam = _adaptive_reg(Phi) this is exactly
``src/training.train_sequential`` (which is left untouched).

Conventions: Phi is [N, D], Y is [N, C], W is [C, D], predictions Phi @ W.T.
All linear algebra here runs in float64 on CPU (eigh on MPS lacks float64);
float32 inputs are upcast. Weights are [N], mean 1 (sum N); the solve does
NOT renormalize them.
"""

from typing import Dict, Optional, Union

import numpy as np
import torch

# Pair-level lambda grid (ratios of lam_ref), 8 points per decade, high -> low.
# The exact brackets inf and 0 are added by the sweep, not part of the grid.
LAM_RATIOS = np.logspace(6, -3, 73)


def _f64(x: Union[torch.Tensor, np.ndarray]) -> torch.Tensor:
    if isinstance(x, np.ndarray):
        x = torch.from_numpy(x)
    return x.detach().to(device="cpu", dtype=torch.float64)


# ---------------------------------------------------------------------
# lambda scale
# ---------------------------------------------------------------------

def lambda_ref(Phi_full: torch.Tensor, multiplier: float = 1e-2) -> float:
    """Pair-level reference lambda: multiplier * tr(Phi^T Phi) / D.

    Computed ONCE per task pair on the FULL task-2 training features and
    reused for every weighting / budget of that pair. With multiplier=1e-2
    this equals ``training._adaptive_reg`` evaluated on the full set, so
    ``lam_ratio = 1`` at budget 1.0 is the main-experiment operating point.
    """
    Phi = _f64(Phi_full)
    return float(multiplier * (Phi ** 2).sum() / Phi.shape[1])


# ---------------------------------------------------------------------
# Spectrum + solves
# ---------------------------------------------------------------------

def weighted_spectrum(
    Phi: torch.Tensor,                  # [N, D] task-2 features
    Y: torch.Tensor,                    # [N, C] task-2 targets (full head)
    W1: torch.Tensor,                   # [C, D] anchor (task-1 head)
    w: Optional[torch.Tensor] = None,   # [N] per-sample weights, mean 1; None = uniform
    rel_tol: float = 1e-10,
) -> Dict[str, torch.Tensor]:
    """One symmetric eigendecomposition of the weighted Gram G_w = Phi^T diag(w) Phi.

    Everything downstream (``solve_anchored`` at any lambda) is then an
    O(D*C) diagonal rescale in the eigenbasis. Weights enter as a WLS
    diagonal (rows scaled by sqrt(w)), not by sample duplication.

    Returns dict with:
        s     [D]     eigenvalues of G_w, clamped at 0, ascending
        U     [D, D]  eigenvectors (columns)
        A1    [D, C]  U^T W1^T           (anchor in the eigenbasis)
        AH    [D, C]  U^T Phi^T diag(w) Y
        Astar [D, C]  AH / s on s > tol, 0 elsewhere (weighted LS on row space)
        nz    [D]     bool mask s > tol,  tol = s.max() * rel_tol
        trG   scalar  tr(G_w)
    """
    Phi, Y, V1 = _f64(Phi), _f64(Y), _f64(W1).T          # V1 [D, C]
    if w is not None:
        r = torch.sqrt(_f64(w)).unsqueeze(1)             # [N, 1]
        Phi, Y = r * Phi, r * Y
    G = Phi.T @ Phi                                       # [D, D]
    H = Phi.T @ Y                                         # [D, C]
    s, U = torch.linalg.eigh(G)
    s = torch.clamp(s, min=0.0)
    tol = float(s.max()) * rel_tol
    nz = s > tol
    A1 = U.T @ V1
    AH = U.T @ H
    Astar = torch.zeros_like(AH)
    Astar[nz] = AH[nz] / s[nz].unsqueeze(1)
    return dict(s=s, U=U, A1=A1, AH=AH, Astar=Astar, nz=nz,
                trG=torch.trace(G))


def solve_anchored(spec: Dict[str, torch.Tensor], lam: float) -> torch.Tensor:
    """W(lam) [C, D] (float64) from a spectrum; lam may be inf or 0.

    inf -> W1 exactly; 0 -> weighted LS on row(Phi) with W1 on the null
    space; finite lam > 0 -> (AH_i + lam A1_i) / (s_i + lam) per direction.
    """
    if np.isinf(lam):
        A = spec["A1"]
    elif lam == 0:
        A = torch.where(spec["nz"].unsqueeze(1), spec["Astar"], spec["A1"])
    else:
        A = (spec["AH"] + lam * spec["A1"]) / (spec["s"] + lam).unsqueeze(1)
    return (spec["U"] @ A).T


def solve_anchored_direct(
    Phi: torch.Tensor,
    Y: torch.Tensor,
    W1: torch.Tensor,
    w: Optional[torch.Tensor],
    lam: float,
) -> torch.Tensor:
    """Reference direct solve of the same objective (float64); for unit checks.

    (X^T X + lam I) V = X^T Yw + lam W1^T with X, Yw the sqrt(w)-scaled rows.
    Requires finite lam > 0.
    """
    assert np.isfinite(lam) and lam > 0, "direct solve needs finite lam > 0"
    Phi, Y, V1 = _f64(Phi), _f64(Y), _f64(W1).T
    if w is not None:
        r = torch.sqrt(_f64(w)).unsqueeze(1)
        Phi, Y = r * Phi, r * Y
    D = Phi.shape[1]
    I = torch.eye(D, dtype=torch.float64)
    V = torch.linalg.solve(Phi.T @ Phi + lam * I, Phi.T @ Y + lam * V1)
    return V.T


# ---------------------------------------------------------------------
# Score -> weight maps
# ---------------------------------------------------------------------

def raw_power_weights(sigma: Union[torch.Tensor, np.ndarray], beta: float) -> torch.Tensor:
    """w ∝ sigma^beta, overflow-safe, normalized to mean 1 (sum N). float64.

    Paper convention: raw score power weights preserve the covariance tilt
    Phi^T diag(w) Phi that the theory reasons about (rank weights do not).
    beta = 0 gives the uniform baseline w == 1.
    """
    s = _f64(sigma).flatten()
    floor = 1e-12 * s.abs().mean()
    s = torch.clamp(s, min=float(floor))
    logw = beta * torch.log(s)
    w = torch.exp(logw - logw.max())
    return w * len(w) / w.sum()


def uniform_weights(N: int) -> torch.Tensor:
    return torch.ones(N, dtype=torch.float64)


def effective_sample_size(w: torch.Tensor) -> float:
    """Neff = (sum w)^2 / sum w^2; divide by N for the fraction in (0, 1]."""
    w = _f64(w)
    return float(w.sum() ** 2 / (w ** 2).sum())


# ---------------------------------------------------------------------
# Matched-eps2 gap machinery (dataset-agnostic).
# ---------------------------------------------------------------------

U_GRID = np.linspace(0.0, 1.0, 41)
REL_TOL = 1e-9          # overlap tolerance in matched_gap (shared W1 endpoint round-off)
U_WINDOW = (0.1, 0.6)   # scalar-summary window (CIFAR choice; u_lo is re-derived per dataset)
SLOPE_FACTOR = 3.0


def lambda_grid(lam_ref: float, ratios: np.ndarray = LAM_RATIOS) -> np.ndarray:
    """[inf] + ratios * lam_ref + [0], high lambda -> low lambda."""
    return np.concatenate([[np.inf], np.asarray(ratios, dtype=np.float64) * lam_ref, [0.0]])


def monotone_branch(lam, eps1, eps2):
    """Scan from high lambda to low; keep points setting a new running min of eps2.

    Returns (lam, eps1, eps2) restricted to the branch, ordered by decreasing
    lambda (hence strictly decreasing eps2).
    """
    order = np.argsort(-np.asarray(lam, dtype=np.float64), kind="stable")
    lam_s, e1_s, e2_s = (np.asarray(a, dtype=np.float64)[order] for a in (lam, eps1, eps2))
    keep, best = [], np.inf
    for i, e2 in enumerate(e2_s):
        if e2 < best:
            keep.append(i)
            best = e2
    keep = np.asarray(keep, dtype=int)
    return lam_s[keep], e1_s[keep], e2_s[keep]


def matched_gap(ref, run) -> Dict[str, np.ndarray]:
    """Compare `run` against `ref` at matched eps2 (both monotone branches).

    ref / run are (lam, eps1, eps2) in decreasing-lambda order. Returns, at the
    run's eps2 values inside the overlap: eps2, eps1_run, eps1_ref
    (interpolated), G = eps1_ref - eps1_run, G_rel = G / eps1_ref, and u =
    (eps2 - eps2_min_ref) / (eps2_max_ref - eps2_min_ref).
    """
    _, e1_ref, e2_ref = ref
    _, e1_run, e2_run = run
    lo = max(e2_ref.min(), e2_run.min()) * (1.0 - REL_TOL)
    hi = min(e2_ref.max(), e2_run.max()) * (1.0 + REL_TOL)
    m = (e2_run >= lo) & (e2_run <= hi)
    e2, e1r = e2_run[m], e1_run[m]
    e1u = np.interp(e2, e2_ref[::-1], e1_ref[::-1])       # np.interp needs increasing x
    G = e1u - e1r
    e2_min, e2_max = e2_ref.min(), e2_ref.max()
    u = (e2 - e2_min) / (e2_max - e2_min) if e2_max > e2_min else np.full_like(e2, np.nan)
    return dict(eps2=e2, eps1_run=e1r, eps1_ref=e1u, G=G, G_rel=G / e1u,
                u=np.clip(u, 0.0, 1.0), eps2_min=e2_min, eps2_max=e2_max)


def gap_on_grid(gap: Dict[str, np.ndarray], key: str = "G_rel",
                u_grid: np.ndarray = U_GRID) -> np.ndarray:
    """Interpolate gap[key] (indexed by gap['u']) onto u_grid; NaN outside the overlap."""
    u, y = gap["u"], gap[key]
    if len(u) < 2 or np.any(np.isnan(u)):
        return np.full(len(u_grid), np.nan)
    order = np.argsort(u)
    u_s, y_s = u[order], y[order]
    out = np.interp(u_grid, u_s, y_s)
    out[(u_grid < u_s[0] - REL_TOL) | (u_grid > u_s[-1] + REL_TOL)] = np.nan
    return out


def eps_curves(spec, lams, X1t, Y1t, X2t, Y2t):
    """(eps1, eps2) test MSE along a lambda grid, from one spectrum.

    One `weighted_spectrum` plus this loop is the whole cost of a sweep: each
    `solve_anchored` is an O(D*C) diagonal rescale in the eigenbasis, so 75 lambdas
    cost one eigendecomposition, not 75.
    """
    e1, e2 = np.empty(len(lams)), np.empty(len(lams))
    for i, lam in enumerate(lams):
        W = solve_anchored(spec, lam)
        e1[i] = float(((X1t @ W.T - Y1t) ** 2).mean())
        e2[i] = float(((X2t @ W.T - Y2t) ** 2).mean())
    return e1, e2


def matched_gap_pairs(pairs, eps1_W0, u_grid: np.ndarray = U_GRID):
    """Matched-eps2 retention gap averaged over several (ref, run) branch pairs.

    Used wherever the baseline is itself a sampled thing (the random keep-sets in the
    hard-selection runs): each pair gives a gap on the u grid and the gaps go through
    ONE nanmean, so a point missing from some pairs still contributes from the others.
    Averaging per-reference first and then averaging those means is NOT the same thing
    when the overlap differs between pairs, and shifts the result by up to 0.03 in
    practice -- hence the explicit pair list rather than (refs, run).

    Returns (gap_on_u_grid, mean_overlap_points, mean_u_min, mean_u_max, grel_on_u_grid).
    The first is G / eps1_W0; the last is G_rel = G / eps1_ref(u), each pair's gap divided
    by its own reference branch before the same single nanmean.
    """
    gaps, grels, ov, us = [], [], [], []
    for ref, run in pairs:
        g = matched_gap(ref, run)
        gaps.append(gap_on_grid(g, "G", u_grid) / eps1_W0)
        grels.append(gap_on_grid(g, "G_rel", u_grid))
        ov.append(len(g["u"]))
        if len(g["u"]):
            us.append((float(g["u"].min()), float(g["u"].max())))
    with np.errstate(all="ignore"):
        m = np.nanmean(np.vstack(gaps), axis=0)
        m_rel = np.nanmean(np.vstack(grels), axis=0)
    return (m,
            int(np.mean(ov)) if ov else 0,
            float(np.mean([u[0] for u in us])) if us else np.nan,
            float(np.mean([u[1] for u in us])) if us else np.nan,
            m_rel)


def branch_slope_on_grid(branch, u_grid: np.ndarray = U_GRID) -> np.ndarray:
    """|d eps1 / d eps2| along a monotone branch, on u_grid (branch's own u)."""
    _, e1, e2 = branch
    o = np.argsort(e2)
    e1, e2 = e1[o], e2[o]
    if len(e2) < 2 or e2.max() <= e2.min():
        return np.full(len(u_grid), np.nan)
    u_pts = (e2 - e2.min()) / (e2.max() - e2.min())
    slope = np.abs(np.gradient(e1, e2))
    out = np.interp(u_grid, u_pts, slope)
    out[(u_grid < u_pts[0]) | (u_grid > u_pts[-1])] = np.nan
    return out


def window_max(grid: np.ndarray, lo: float, hi: float,
               u_grid: np.ndarray = U_GRID) -> np.ndarray:
    """Per-row MAX of grid[:, u in [lo, hi]]; NaN if no point survives.

    The per-pair counterpart of `window_scalar`. Note it is a biased summary: the maximum
    of a noisy curve sits above the curve's true peak, and more so where coverage is thin.
    Use it to show where the advantage is largest, not to estimate its size.
    """
    m = (u_grid >= lo - 1e-12) & (u_grid <= hi + 1e-12)
    with np.errstate(all="ignore"):
        return np.nanmax(grid[:, m], axis=1)


def pick_u_lo(counts, slope_med, n_pairs, factor: float = SLOPE_FACTOR,
              u_grid: np.ndarray = U_GRID, window=U_WINDOW):
    """First grid u from which, through window[1], every count array equals
    n_pairs and slope_med <= factor * median(slope_med over the window).
    Falls back to window[0] if the conditions never hold."""
    win = (u_grid >= window[0]) & (u_grid <= window[1])
    med_win = float(np.nanmedian(slope_med[win]))
    full = np.all(np.stack([np.asarray(c) == n_pairs for c in counts]), axis=0)
    ok = full & (slope_med <= factor * med_win)
    end = int(np.searchsorted(u_grid, window[1], side="right"))
    for i in range(len(u_grid)):
        if u_grid[i] > window[1]:
            break
        if np.all(ok[i:end]):
            return float(u_grid[i]), med_win
    return float(window[0]), med_win


def window_scalar(grid: np.ndarray, lo: float, hi: float,
                  u_grid: np.ndarray = U_GRID) -> np.ndarray:
    """Per-row mean of grid[:, u in [lo, hi]]; NaN if no point survives."""
    m = (u_grid >= lo - 1e-12) & (u_grid <= hi + 1e-12)
    with np.errstate(all="ignore"):
        return np.nanmean(grid[:, m], axis=1)
