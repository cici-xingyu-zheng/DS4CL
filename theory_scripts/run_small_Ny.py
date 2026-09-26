#!/usr/bin/env python3
"""
Residual-score retention gap at small output dimension N_y.

Appendix A.4 replaces the residual score matrix R = E^T E by its block mean
diag(eta_s I_d, I_{Ns-d}). That needs N_y >> N_s (R has rank <= N_y), which
the 5-output experiments do not satisfy. This experiment keeps the realized
rank-N_y matrix R and asks whether the sign prediction
sign G = sign(rho_b - rho_a / 2) survives when N_y <~ N_s.

Two ingredients are exact for any realized R and need no concentration:

    Lemma 1         C = I + 2R/tr(R)                (reweighted covariance)
    Eq. (21)        Delta W = E (C A2^T A2 + lam I)^-1 C A2^T

Only the feature-Gram concentration A2^T A2 ~ gamma^-1 I,
A2^T A1 ~ gamma^-1 diag(rho_i) (Eqs. 12-13) is kept, the same leading order as
the rest of Appendix A. With gamma^-1 absorbed into lam:

    E  = B2 - B1 D_rho,   D_rho = diag(rho_a on shared, 0 on specific)
    L2 = || E - E (C + lam I)^-1 C ||_F^2 / Ny          task-2
    L1 = || E (C + lam I)^-1 C D_rho ||_F^2 / Ny        task-1

Uniform is C = I. G = L1_unif - L1_res at matched L2, with uniform read at
shared gain p_s = 2/3 (where the gain factor of Eq. 25 peaks) and the residual
lam found by root finding. Everything is Ns x Ns, so it is cheap.

Also recorded: the first-order formula of the appendix,

    G ~ -(2 rho_a^2 p^2 (1-p) / Ny) sum_k s_k^2 (f_k - fbar)(c_k - cbar),

with s_k, v_k the singular values / right singular vectors of E,
f_k = ||P_shared v_k||^2, c_k = 1 + 2 s_k^2 / sum_j s_j^2, and energy-weighted
means. `signagree_fo` is the fraction of draws where it has the sign of the
exact G.

Settings: Ns = 20, alpha = 1/2.
    sweep  Ny in {1,2,3,5,10,20,50,100,400} at conflict (0.9, 0.1) and
           agreement (0.9, 0.7), 400 draws each
    plane  9 x 11 grid over (rho_a, rho_b) in [0.1,0.9] x [0,1] for
           Ny in {1,2,5,20,200}, 100 draws per cell
At Ny = 1 the gap is identically zero (R is rank one, e is an eigenvector of
C), so sign accuracy is undefined (NaN) there.

A single generator (seed 0) is consumed in the order sweep -> plane, so the
statement order in run() is load-bearing.

Output: results/small_Ny.json. Plot with theory_scripts/plot_small_Ny.py.

Usage:
    python theory_scripts/run_small_Ny.py       # ~20 s
"""

import argparse
import json
import os

import numpy as np
from scipy.optimize import brentq

# ---------------------------------------------------------------------
# 1. MODEL
# ---------------------------------------------------------------------

NS, ALPHA = 20, 0.5
D = int(ALPHA * NS)
PS_MATCH = 2 / 3
SEED = 0

NY_SWEEP = [1, 2, 3, 5, 10, 20, 50, 100, 400]
PAIRS = {"conflict": (0.9, 0.1), "agreement": (0.9, 0.7)}
NY_PLANE = [1, 2, 5, 20, 200]
RA_GRID = np.round(np.linspace(0.1, 0.9, 9), 2)
RB_GRID = np.round(np.linspace(0.0, 1.0, 11), 2)
N_DRAW_SWEEP, N_DRAW_PLANE = 400, 100

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_JSON = os.path.join(_REPO, "results", "small_Ny.json")


def draw_E(rng, Ny, ra, rb):
    """Leading-order task-2 error matrix E = B2 - B1 D_rho for one readout draw."""
    B1 = rng.normal(0, 1 / np.sqrt(NS), (Ny, NS))
    Bt = rng.normal(0, 1 / np.sqrt(NS), (Ny, NS))
    B2 = rb * B1 + np.sqrt(1 - rb ** 2) * Bt
    Drho = np.zeros(NS)
    Drho[:D] = ra
    return B2 - B1 * Drho[None, :], Drho


def losses(E, C, lam, Drho):
    Ny = E.shape[0]
    M = np.linalg.solve(C + lam * np.eye(NS), C)       # (C + lam)^-1 C, C symmetric
    EM = E @ M
    L2 = np.sum((E - EM) ** 2) / Ny
    L1 = np.sum((EM * Drho[None, :]) ** 2) / Ny
    return L1, L2


def C_reweight(E):
    R = E.T @ E
    return np.eye(NS) + 2 * R / np.trace(R)             # Lemma 1, exact


def gap(E, C, Drho, ps=PS_MATCH):
    """G = L1_unif - L1_score at matched task-2 loss (uniform at gain ps)."""
    lam_u = (1 - ps) / ps
    L1u, L2u = losses(E, np.eye(NS), lam_u, Drho)
    ll = brentq(lambda l: losses(E, C, np.exp(l), Drho)[1] - L2u, -14, 14)
    L1s, _ = losses(E, C, np.exp(ll), Drho)
    return L1u - L1s


def block_theory(ra, rb, ps=PS_MATCH):
    """Eq. (25) with (m_s, m_p) = (eta_s, 1): R replaced by its block mean.

    Not the exact large-N_y limit of gap(): at Ns = 20 the simulated gap
    plateaus about 8-10% smaller in magnitude, same sign (conflict -3.27e-3 vs
    -3.56e-3, agreement +2.23e-3 vs +2.47e-3, checked separately up to
    N_y = 20000; the shipped sweep stops at N_y = 400).
    """
    eta = 1 - 2 * ra * rb + ra ** 2
    mbar = ALPHA * eta + (1 - ALPHA)
    return (4 * ALPHA * (1 - ALPHA) * ra ** 2 * eta / (ALPHA * eta + 1 - ALPHA)
            * (1 - ps) * ps ** 2 * (1 - eta) / (NS * mbar))


def first_order_formula(E, Drho, ps=PS_MATCH):
    """G ~ -(2 rho_a^2 p^2 (1-p)/N_y) sum_k s_k^2 (f_k - fbar)(c_k - cbar)."""
    ra = Drho[0]
    Ny = E.shape[0]
    _, s, Vt = np.linalg.svd(E, full_matrices=False)
    s2 = s ** 2
    w = s2 / s2.sum()
    fk = np.sum(Vt[:, :D] ** 2, axis=1)                 # shared-block energy of v_k
    ck = 1 + 2 * s2 / s2.sum()                          # inflation of v_k
    return -2 * ra ** 2 * ps ** 2 * (1 - ps) / Ny * np.sum(s2 * (fk - w @ fk) * (ck - w @ ck))

# ---------------------------------------------------------------------
# 2. SIMULATION
# ---------------------------------------------------------------------

def run():
    rng = np.random.default_rng(SEED)
    res = dict(Ns=NS, alpha=ALPHA, ps=PS_MATCH, Ny_sweep=NY_SWEEP, pairs=PAIRS,
               Ny_plane=NY_PLANE, ra_grid=RA_GRID.tolist(), rb_grid=RB_GRID.tolist(),
               n_draw_sweep=N_DRAW_SWEEP, n_draw_plane=N_DRAW_PLANE,
               sweep={}, plane={})
    for name, (ra, rb) in PAIRS.items():
        sgn = np.sign(rb - ra / 2)
        rows = []
        for Ny in NY_SWEEP:
            g_rw, g_fo = [], []
            for _ in range(N_DRAW_SWEEP):
                E, Drho = draw_E(rng, Ny, ra, rb)
                g_rw.append(gap(E, C_reweight(E), Drho))
                g_fo.append(first_order_formula(E, Drho))
            g_rw, g_fo = np.array(g_rw), np.array(g_fo)
            nz = np.abs(g_rw) > 1e-12                   # G == 0 (Ny = 1): sign undefined
            rows.append(dict(
                Ny=Ny, block=block_theory(ra, rb),
                mean_rw=g_rw.mean(), sem_rw=g_rw.std(ddof=1) / np.sqrt(len(g_rw)),
                signacc_rw=float(np.mean(np.sign(g_rw[nz]) == sgn)) if nz.any() else float("nan"),
                mean_fo=g_fo.mean(),
                signagree_fo=(float(np.mean(np.sign(g_fo[nz]) == np.sign(g_rw[nz])))
                              if nz.any() else float("nan"))))
            r = rows[-1]
            print(f"{name:9s} Ny={Ny:4d} | G={r['mean_rw']:+.2e} +- {r['sem_rw']:.1e} "
                  f"sign-acc={r['signacc_rw']:.2f} | 1st-order={r['mean_fo']:+.2e} "
                  f"(sign agree {r['signagree_fo']:.2f}) | block={r['block']:+.2e}", flush=True)
        res["sweep"][name] = rows
    for Ny in NY_PLANE:
        G = np.zeros((len(RB_GRID), len(RA_GRID)))
        S = np.full_like(G, np.nan)
        for i, rb in enumerate(RB_GRID):
            for j, ra in enumerate(RA_GRID):
                gs = []
                for _ in range(N_DRAW_PLANE):
                    E, Drho = draw_E(rng, Ny, ra, rb)
                    gs.append(gap(E, C_reweight(E), Drho))
                gs = np.array(gs)
                G[i, j] = gs.mean()
                sgn = np.sign(rb - ra / 2)
                nz = np.abs(gs) > 1e-12
                if sgn != 0 and nz.any():
                    S[i, j] = np.mean(np.sign(gs[nz]) == sgn)
        res["plane"][str(Ny)] = dict(G=G.tolist(), signacc=S.tolist())
        sa = np.nanmean(S) if np.isfinite(S).any() else np.nan     # Ny = 1: all NaN
        print(f"plane Ny={Ny}: mean sign accuracy (off boundary) = {sa:.2f}", flush=True)
    return res

# ---------------------------------------------------------------------
# 3. MAIN
# ---------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default=OUT_JSON)
    a = ap.parse_args()
    res = run()
    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    with open(a.output, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
