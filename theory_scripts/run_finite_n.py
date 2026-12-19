#!/usr/bin/env python3
"""
Finite-sample validation: how the matched-loss retention gap behaves when the
task-2 covariance is estimated from n samples instead of known exactly.

Everything the paper's theory says about reweighting is a statement about the
population covariance. This experiment asks at what n that statement starts to
hold, and what the pure cost of a finite pool is on its own.

Model (same teacher-student setup as fig2_model.py / fig3_selection_gaussian.py, at a
much larger latent dimension):

    s ~ N(0, I_Ns),  x = A_mu s,  y* = B_mu s,  all map entries N(0, 1/Ns)
    A2[:, :alpha*Ns] = rho_a A1[:, :alpha*Ns] + sqrt(1 - rho_a^2) A2_free[...]
    B2               = rho_b B1               + sqrt(1 - rho_b^2) B2_free
    W1 = B1 pinv(A1) ,   E = B2 - W1 A2

Score matrices, as quadratic forms in the latent (w_i = s_i^T M s_i):

    novelty   Sigma_perp = A2^T (I - P1) A2 = G22 - G12^T G11^-1 G12
    residual  R          = E^T E

Sigma_perp is computed in the Ns x Ns Gram form above; the Nx x Nx projector is
never formed.

Only the POOL is random. Given a training covariance C the losses are exact
population quantities, so there is no test-set sampling anywhere:

    X  = (C G22 + lam I)^-1 C
    L2 = || E (X G22 - I) ||_F^2 / Ny        task-2
    L1 = || E X G12^T     ||_F^2 / Ny        task-1

Schemes compared, all against uniform ON THE SAME POOL except the last:

    rw_novelty     C = sum_i w_i s_i s_i^T / sum_i w_i ,  w = novelty score
    rw_residual    same with the residual score
    top25_novelty  same with w = indicator of the top 25% by novelty
    unif_vs_inf    finite-n uniform against the INFINITE-sample uniform (C = I),
                   which isolates the common-mode cost of a finite pool

The infinite-sample asymptotes use the exact reweighted covariance of Lemma 1,
C = I + 2M/tr(M).

Output: results/finite_n_gap.csv, one row per (n, pool, scheme), so the figure
can be restyled without rerunning. Plot with theory_scripts/plot_finite_n.py.

Usage:
    python theory_scripts/run_finite_n.py                 # ~30 s
    python theory_scripts/run_finite_n.py --n-pools 4     # quick check
"""

import argparse
import csv
import os
import time

import numpy as np

# ---------------------------------------------------------------------
# 1. MODEL
# ---------------------------------------------------------------------

NS = 200                       # latent dimension
GAMMA = 0.05                   # NS / NX
NX = int(NS / GAMMA)           # 4000 feature dimensions
NY = 1600                      # target dimension
ALPHA = 0.5                    # shared fraction
D = int(ALPHA * NS)            # 100 shared latent coordinates
RHO_A, RHO_B = 0.8, 0.2        # eta_s = 1.32, the residual-harmful regime
MAP_SEED = 0
POOL_SEED0 = 1000              # pool seed is POOL_SEED0 + draw index

N_OVER_NS = [2, 5, 10, 20, 50, 100]
LAM_REF = np.geomspace(0.3, 800.0, 201)     # dense, for reference curves
LAM_RUN = np.geomspace(2.0, 50.0, 15)       # coarser, for the compared schemes
SCHEMES = ("rw_novelty", "rw_residual", "top25_novelty", "unif_vs_inf")
TOP_FRAC = 0.25

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_CSV = os.path.join(_REPO, "results", "finite_n_gap.csv")
COLUMNS = ["n_over_ns", "n", "pool", "scheme", "gap", "L2_star", "eta_s"]


def eta_s(ra=RHO_A, rb=RHO_B):
    return 1.0 - 2.0 * ra * rb + ra ** 2


def l2_star():
    """The p_s = 2/3 operating point, where the gap is read off."""
    return (ALPHA * eta_s() + 1.0 - ALPHA) / 9.0


def build_maps(seed=MAP_SEED):
    """Coupled teacher maps and everything derived from them (Ns x Ns Grams)."""
    rng = np.random.default_rng(seed)
    sd = 1.0 / np.sqrt(NS)
    A1 = rng.normal(0.0, sd, (NX, NS))
    A2 = rng.normal(0.0, sd, (NX, NS))
    A2[:, :D] = RHO_A * A1[:, :D] + np.sqrt(1 - RHO_A ** 2) * A2[:, :D]
    B1 = rng.normal(0.0, sd, (NY, NS))
    B2 = RHO_B * B1 + np.sqrt(1 - RHO_B ** 2) * rng.normal(0.0, sd, (NY, NS))

    G11 = A1.T @ A1
    G12 = A1.T @ A2
    G22 = A2.T @ A2
    W1A2 = B1 @ np.linalg.solve(G11, G12)          # = W1 A2, W1 = B1 pinv(A1)
    E = B2 - W1A2
    Sig_perp = G22 - G12.T @ np.linalg.solve(G11, G12)
    R = E.T @ E
    return dict(E=E, G22=G22, G12=G12, Sig_perp=Sig_perp, R=R)


# ---------------------------------------------------------------------
# 2. LOSSES (exact given a training covariance; only the pool is random)
# ---------------------------------------------------------------------

def loss_curve(mdl, C, lams):
    """(L2, L1) over lams for training covariance C. Population quantities."""
    E, G22, G12 = mdl["E"], mdl["G22"], mdl["G12"]
    CG = C @ G22
    I = np.eye(NS)
    L2 = np.empty(len(lams))
    L1 = np.empty(len(lams))
    for i, lam in enumerate(lams):
        X = np.linalg.solve(CG + lam * I, C)
        L2[i] = np.sum((E @ (X @ G22 - I)) ** 2) / NY
        L1[i] = np.sum((E @ (X @ G12.T)) ** 2) / NY
    return L2, L1


def gap_at(ref, run, target):
    """G = L1_ref - L1_run at matched L2, read at L2 = target.

    The reference's L1 is interpolated at the run's L2 values, then G itself is
    interpolated at the target. np.interp needs increasing x, and both curves
    run from high L2 (large lam) to low, so both are sorted first.
    """
    L2r, L1r = ref
    L2s, L1s = run
    o = np.argsort(L2r)
    L1_ref_at = np.interp(L2s, L2r[o], L1r[o])
    G = L1_ref_at - L1s
    o2 = np.argsort(L2s)
    return float(np.interp(target, L2s[o2], G[o2]))


# ---------------------------------------------------------------------
# 3. COVARIANCES
# ---------------------------------------------------------------------

def scores(S, M):
    """w_i = s_i^T M s_i, without forming an n x n object."""
    return np.einsum("ij,ij->i", S @ M, S)


def weighted_cov(S, w):
    """sum_i w_i s_i s_i^T / sum_i w_i."""
    return (S * w[:, None]).T @ S / w.sum()


def exact_reweighted_cov(M):
    """Lemma 1: the infinite-sample score-proportional covariance."""
    return np.eye(NS) + 2.0 * M / np.trace(M)


# ---------------------------------------------------------------------
# 4. EXPERIMENT
# ---------------------------------------------------------------------

def infinite_asymptotes(mdl, target):
    """Gap of each reweighting scheme at n = infinity, against C = I."""
    ref = loss_curve(mdl, np.eye(NS), LAM_REF)
    out = {}
    for name, M in (("rw_novelty", mdl["Sig_perp"]), ("rw_residual", mdl["R"])):
        run = loss_curve(mdl, exact_reweighted_cov(M), LAM_RUN)
        out[name] = gap_at(ref, run, target)
    return out


def one_pool(mdl, n, seed, target, ref_inf):
    """All four scheme gaps for one pool of n latents."""
    S = np.random.default_rng(seed).normal(size=(n, NS))
    w_nov = scores(S, mdl["Sig_perp"])
    w_res = scores(S, mdl["R"])

    C_unif = S.T @ S / n
    ref_pool = loss_curve(mdl, C_unif, LAM_REF)          # uniform, SAME pool

    out = {}
    out["rw_novelty"] = gap_at(ref_pool, loss_curve(mdl, weighted_cov(S, w_nov), LAM_RUN), target)
    out["rw_residual"] = gap_at(ref_pool, loss_curve(mdl, weighted_cov(S, w_res), LAM_RUN), target)
    keep = (w_nov >= np.quantile(w_nov, 1.0 - TOP_FRAC)).astype(float)
    out["top25_novelty"] = gap_at(ref_pool, loss_curve(mdl, weighted_cov(S, keep), LAM_RUN), target)
    # the pure cost of a finite pool: finite-n uniform against infinite uniform
    out["unif_vs_inf"] = gap_at(ref_inf, loss_curve(mdl, C_unif, LAM_RUN), target)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-pools", type=int, default=12, help="independent pools per n")
    ap.add_argument("--output", default=OUT_CSV)
    a = ap.parse_args()

    target = l2_star()
    print(f"  Ns={NS} Nx={NX} Ny={NY} alpha={ALPHA} rho_a={RHO_A} rho_b={RHO_B}")
    print(f"  eta_s = {eta_s():.4f}   L2* = {target:.6f}   pools per n = {a.n_pools}")
    mdl = build_maps()
    ref_inf = loss_curve(mdl, np.eye(NS), LAM_REF)
    asym = infinite_asymptotes(mdl, target)
    print(f"  infinite-sample: G_nov = {asym['rw_novelty']:+.4e}   "
          f"G_res = {asym['rw_residual']:+.4e}")

    os.makedirs(os.path.dirname(os.path.abspath(a.output)) or ".", exist_ok=True)
    t0 = time.time()
    with open(a.output, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=COLUMNS)
        wr.writeheader()
        for name, g in asym.items():                      # n = inf rows
            wr.writerow(dict(n_over_ns=np.inf, n=-1, pool=-1, scheme=name,
                             gap=g, L2_star=target, eta_s=eta_s()))
        for k in N_OVER_NS:
            n = NS * k
            vals = {s: [] for s in SCHEMES}
            for p in range(a.n_pools):
                res = one_pool(mdl, n, POOL_SEED0 + p, target, ref_inf)
                for s in SCHEMES:
                    vals[s].append(res[s])
                    wr.writerow(dict(n_over_ns=k, n=n, pool=p, scheme=s,
                                     gap=res[s], L2_star=target, eta_s=eta_s()))
            fh.flush()
            msg = "  ".join(f"{s.replace('_', ' ')} {np.mean(vals[s]):+.3e}" for s in SCHEMES)
            print(f"  n/Ns={k:4d} (n={n:6d})  {msg}   [{time.time() - t0:.0f}s]")
    print(f"done in {time.time() - t0:.0f}s -> {a.output}")


if __name__ == "__main__":
    main()
