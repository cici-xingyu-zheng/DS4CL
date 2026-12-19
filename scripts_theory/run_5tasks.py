#!/usr/bin/env python3
"""
Five-task score-proportional reweighting in the linear teacher-student model.

Extends fig2_model.py from two tasks to five. Model constants (NS, NX, NY, D,
rho_a, rho_b agree/conflict) are IMPORTED from fig2_model.py, not repeated.
Everything is a population quantity: exact Gaussian reweighted covariance
C = I + 2M/tr(M), exact losses ||W A_i - B_i||_F^2 / NY. No sampling except
the random task maps themselves.

Per task t (latent s ~ N(0, I_NS)):   x = A_t s,  y* = B_t s

    features   A_t[:, :D] = a A0[:, :D] + sqrt(1-a^2) Z_t[:, :D],  A_t[:, D:] = Z_t[:, D:]
    readouts   agreement  B_t = b_ag B0 + sqrt(1-b_ag^2) V_t
               conflict   B_t = b_cf B0 + sqrt(1-b_cf^2) V_t
               switching  B_t = b_ag B^(g(t)) + sqrt(1-b_ag^2) V_t,
                          B^(A) = B0,  B^(B) = q B0 + sqrt(1-q^2) ZB,  q = rho_cf/rho_ag
    a = sqrt(rho_a), b = sqrt(rho_b): pairwise correlations are exactly the
    Fig. 2 values. All three conditions share A0, Z_t, B0, V_t within a seed
    (common random numbers); switching and agreement share tasks 1-3 exactly.

Learning (same anchored objective as the paper, lambda in PAPER units):

    W_1 = B_1 pinv(A_1)
    E_t = B_t - W_{t-1} A_t
    dW_t = E_t (C_t A_t^T A_t + (lambda/gamma) I)^-1 C_t A_t^T
    uniform   C = I
    residual  M = E_t^T E_t                         (method's own W_{t-1})
    novelty   M = A_t^T (I - P_<t) A_t              (P_<t: span of ALL earlier A)

W_t is carried in Gram form, W_t = sum_j Phi_j A_j^T (Phi_j: NY x NS), so
W_t A_i = sum_j Phi_j (A_j^T A_i) and nothing NY x NX is ever formed. P_<t is
an incrementally grown orthonormal basis (two-pass Gram-Schmidt + SVD rank
cut at rank_rtol * ||A_t||_2); the NX x NX projector is never formed.

Outputs (results/5tasks/):
    sequences.npz          L[cond, seed, method, lam, t, i] = L_i(W_t), full 5x5
                           (i > t entries give pre-training losses), score traces,
                           ranks, generating + realized similarity matrices, flags
    losses_lam0.5.csv      long table at the declared lambda (every seed)
    calibration.npz        two-task curves on Fig. 2 maps (exact C), matched gaps
    meta.json              constants, seeds, chosen lambda and why
    validation.txt         implementation checks (never used to filter seeds)

Usage (repo root):
    python scripts_theory/run_5tasks.py
    python scripts_theory/plot_5tasks_manuscript_lambda.py
"""

import csv
import json
import os
import sys
import time
import warnings

import numpy as np
from scipy.optimize import brentq

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
import fig2_model as F2  # noqa: E402  (constants + theory; main() is guarded)

NS, GAMMA, NY, NX, D = F2.NS, F2.GAMMA, F2.NY, F2.NX, F2.D
RA, RB_AG, RB_CF = F2.RA, F2.RB_AGREE, F2.RB_CONF

CONDS = ("agree", "conflict", "switch")
METHODS = ("unif", "nov", "res")
OUT = os.path.join(_REPO, "results", "5tasks")

with open(os.path.join(_HERE, "run_5tasks_config.json")) as fh:
    CFG = json.load(fh)
T = CFG["n_tasks"]
SWITCH = CFG["switch_at_task"]          # 1-indexed first task of group B
assert CFG["loadings"] == "constant"
RANK_RTOL = CFG["rank_rtol"]
ZERO_RTOL = CFG["zero_score_rtol"]


def lam_grid():
    lo, hi, n = CFG["lam_grid_log10"]
    g = np.logspace(lo, hi, int(n))
    lo, hi, n = CFG["lam_grid_dense_log10"]
    g = np.concatenate([g, np.logspace(lo, hi, int(n))])
    extra = [CFG["lam_main"]] + list(CFG["lam_sensitivity"])
    return np.unique(np.concatenate([g, extra]))


# =====================================================================
# 1. MODEL -- task generation, novelty basis, sequential solve
# =====================================================================
def make_sequence(rng, nx=NX, ns=NS, ny=NY, d=D, n_tasks=T):
    """Features (shared by all conditions) and readouts for the 3 conditions.
    Draw order is fixed: A0, Z_1..T, B0, V_1..T, ZB."""
    sd = 1.0 / np.sqrt(ns)
    a = np.sqrt(RA)
    A0 = rng.normal(0, sd, (nx, ns))
    Z = [rng.normal(0, sd, (nx, ns)) for _ in range(n_tasks)]
    B0 = rng.normal(0, sd, (ny, ns))
    V = [rng.normal(0, sd, (ny, ns)) for _ in range(n_tasks)]
    ZB = rng.normal(0, sd, (ny, ns))
    As = []
    for t in range(n_tasks):
        A = Z[t].copy()
        A[:, :d] = a * A0[:, :d] + np.sqrt(1 - a * a) * Z[t][:, :d]
        As.append(A)
    b_ag, b_cf = np.sqrt(RB_AG), np.sqrt(RB_CF)
    q = RB_CF / RB_AG
    BB = q * B0 + np.sqrt(1 - q * q) * ZB
    Bs = {
        "agree": [b_ag * B0 + np.sqrt(1 - b_ag ** 2) * V[t] for t in range(n_tasks)],
        "conflict": [b_cf * B0 + np.sqrt(1 - b_cf ** 2) * V[t] for t in range(n_tasks)],
        "switch": [b_ag * (B0 if t + 1 < SWITCH else BB)
                   + np.sqrt(1 - b_ag ** 2) * V[t] for t in range(n_tasks)],
    }
    return As, Bs


def generating_similarity():
    """Population correlations of the construction (off-diagonal)."""
    fa = np.full((T, T), RA)
    np.fill_diagonal(fa, 1.0)
    out = {"feature_shared": fa}
    for c, rb in (("agree", RB_AG), ("conflict", RB_CF)):
        m = np.full((T, T), rb)
        np.fill_diagonal(m, 1.0)
        out["readout_" + c] = m
    g = np.array([0 if t + 1 < SWITCH else 1 for t in range(T)])
    m = np.where(g[:, None] == g[None, :], RB_AG, RB_CF)
    np.fill_diagonal(m, 1.0)
    out["readout_switch"] = m.astype(float)
    return out


def _corr(X, Y):
    return float(np.sum(X * Y) / np.sqrt(np.sum(X * X) * np.sum(Y * Y)))


def realized_similarity(As, Bs, d=D):
    n = len(As)
    fa = np.array([[_corr(As[t][:, :d], As[u][:, :d]) for u in range(n)] for t in range(n)])
    rb = {c: np.array([[_corr(Bs[c][t], Bs[c][u]) for u in range(n)] for t in range(n)])
          for c in Bs}
    return fa, rb


def novelty_mats(As, rtol=RANK_RTOL):
    """M_nov,t = A_t^T (I - P_<t) A_t via an incremental orthonormal basis.
    Returns list of M (None for t = 1), accumulated rank after each task, and
    the max deviation of Q^T Q from I."""
    nx = As[0].shape[0]
    Q = np.zeros((nx, 0))
    Ms, ranks = [None], []
    for t, A in enumerate(As):
        R = A
        if Q.shape[1]:
            R = A - Q @ (Q.T @ A)
            R = R - Q @ (Q.T @ R)          # second Gram-Schmidt pass
        if t > 0:
            M = R.T @ R
            Ms.append(0.5 * (M + M.T))
        U, s, _ = np.linalg.svd(R, full_matrices=False)
        keep = s > rtol * np.linalg.norm(A, 2)
        Q = np.hstack([Q, U[:, keep]])
        ranks.append(Q.shape[1])
    orth = float(np.abs(Q.T @ Q - np.eye(Q.shape[1])).max())
    return Ms, ranks, orth


def run_sequence(Gfull, Bs, Mnov, method, lams, ns=NS, gamma=GAMMA):
    """Sequential anchored solves for one method over a lambda vector.

    Gfull : (T ns, T ns) block Gram, Gfull[blk j, blk i] = A_j^T A_i
    Bs    : list of T readouts (ny, ns)
    Mnov  : list from novelty_mats (only used for method == 'nov')
    lams  : (nl,) lambdas in PAPER units

    Returns L (nl, T, T) with L[:, t, i] = L_i(W_{t+1}) (0-indexed t), and
    traces dict: trM (nl, T), shared_frac (nl, T) = fraction of tr(M) on the
    shared block, cmin (nl, T) = min eigenvalue of C, zero flags (nl, T).
    """
    n_t = len(Bs)
    ny = Bs[0].shape[0]
    nl = len(lams)
    blk = [slice(j * ns, (j + 1) * ns) for j in range(n_t)]
    Phi = np.zeros((nl, ny, n_t * ns))
    Phi[:, :, blk[0]] = np.linalg.solve(Gfull[blk[0], blk[0]], Bs[0].T).T
    L = np.full((nl, n_t, n_t), np.nan)
    trM = np.full((nl, n_t), np.nan)
    sfrac = np.full((nl, n_t), np.nan)
    cmin = np.full((nl, n_t), np.nan)
    zero = np.zeros((nl, n_t), dtype=bool)
    lamc = (np.asarray(lams) / gamma)[:, None, None]
    I = np.eye(ns)

    def losses(t):
        for i in range(n_t):
            r = Phi @ Gfull[:, blk[i]] - Bs[i]
            L[:, t, i] = np.sum(r * r, axis=(1, 2)) / ny

    losses(0)
    for t in range(1, n_t):
        Gtt = Gfull[blk[t], blk[t]]
        E = Bs[t] - Phi @ Gfull[:, blk[t]]                  # (nl, ny, ns)
        if method == "unif":
            C = np.broadcast_to(I, (nl, ns, ns)).copy()
        else:
            if method == "res":
                M = np.einsum("lya,lyb->lab", E, E)
            elif method == "nov":
                M = np.broadcast_to(Mnov[t], (nl, ns, ns)).copy()
            else:
                raise ValueError(method)
            M = 0.5 * (M + np.transpose(M, (0, 2, 1)))
            tr = np.trace(M, axis1=1, axis2=2)
            trM[:, t] = tr
            sfrac[:, t] = np.trace(M[:, :D, :D], axis1=1, axis2=2) / np.where(tr > 0, tr, 1)
            ref = np.sum(Bs[t] ** 2) if method == "res" else np.trace(Gtt)
            zero[:, t] = tr <= ZERO_RTOL * ref
            safe = np.where(zero[:, t], 1.0, tr)[:, None, None]
            C = I + 2.0 * M / safe
            # residual identically zero -> no update needed (E = 0 anyway);
            # novelty identically zero -> undefined; flagged, C left = I.
            C[zero[:, t]] = I
        cmin[:, t] = np.linalg.eigvalsh(C)[:, 0]
        K = np.linalg.solve(C @ Gtt + lamc * I, C)          # (nl, ns, ns)
        Phi[:, :, blk[t]] += E @ K
        losses(t)
    return L, dict(trM=trM, shared_frac=sfrac, cmin=cmin, zero=zero)


def gram(As):
    Acat = np.hstack(As)
    G = Acat.T @ Acat
    return 0.5 * (G + G.T)


# =====================================================================
# 2. SIMULATION -- calibration (two tasks) and the five-task sweep
# =====================================================================
def calibration():
    """Two-task curves on fig2_model.make_maps (seeds 1..32), exact C, using
    the same run_sequence as the five-task sweep. Matched-L2 gap vs the
    uniform-reference lambda, plus Fig. 2's closed-form theory."""
    lo, hi, n = CFG["calib_lam_dense_log10"]
    lams = np.logspace(lo, hi, int(n))
    s0, s1 = CFG["calib_seeds"]
    seeds = np.arange(s0, s1 + 1)
    regimes = {"agree": RB_AG, "conflict": RB_CF}
    out = {"lams": lams, "seeds": seeds}
    for reg, rb in regimes.items():
        curves = np.zeros((len(seeds), 3, len(lams), 2))     # (.., method, lam, [L2, L1])
        for k, s in enumerate(seeds):
            A1, A2, B1, B2 = F2.make_maps(RA, rb, np.random.default_rng(int(s)))
            As, Bs = [A1, A2], [B1, B2]
            Mn, _, _ = novelty_mats(As)
            G = gram(As)
            for m, meth in enumerate(METHODS):
                L, _ = run_sequence(G, Bs, Mn, meth, lams)
                curves[k, m, :, 0] = L[:, 1, 1]
                curves[k, m, :, 1] = L[:, 1, 0]
        gaps = np.zeros((len(seeds), 2, len(lams)))           # (seed, [nov,res], lam_unif)
        for k in range(len(seeds)):
            L2u, L1u = curves[k, 0, :, 0], curves[k, 0, :, 1]
            for j, m in enumerate((1, 2)):
                L2s, L1s = curves[k, m, :, 0], curves[k, m, :, 1]
                o = np.argsort(L2s)
                g = L1u - np.interp(L2u, L2s[o], L1s[o], left=np.nan, right=np.nan)
                gaps[k, j] = g
        # theory: uniform u = 1 - p_s = lam / (1 + lam)
        u = lams / (1 + lams)
        th = np.array([[F2.theory_gap_matched(sc, RA, rb, x) for x in u]
                       for sc in ("nov", "res")])
        thL = {m: F2.theory_losses(m, RA, rb, lam=lams / GAMMA) for m in METHODS}
        # F2.theory_losses("unif") inflates both blocks by 1 + 2/NS (it treats
        # uniform like an isotropic score), which only reparametrizes lambda
        # along the same (L2, L1) curve. For a fixed-lambda comparison use the
        # exact uniform C = I: p = 1 / (1 + lam).
        p = 1.0 / (1.0 + lams)
        eta = F2.eta_s(RA, rb)
        thL["unif"] = (F2.ALPHA * eta * (1 - p) ** 2 + (1 - F2.ALPHA) * (1 - p) ** 2,
                       F2.ALPHA * RA ** 2 * eta * p ** 2)
        out[reg] = dict(curves=curves, gaps=gaps, theory_gap=th,
                        theory_L2=np.array([thL[m][0] for m in METHODS]),
                        theory_L1=np.array([thL[m][1] for m in METHODS]))
    # peak location per (regime, score): argmax |mean gap| and |theory gap|
    peaks = {}
    for reg in regimes:
        for j, sc in enumerate(("nov", "res")):
            with warnings.catch_warnings():       # all-NaN columns at grid edges
                warnings.simplefilter("ignore", RuntimeWarning)
                gm = np.nanmean(out[reg]["gaps"][:, j], axis=0)
            ks = int(np.nanargmax(np.abs(gm)))
            kt = int(np.argmax(np.abs(out[reg]["theory_gap"][j])))
            peaks[f"{reg}/{sc}"] = dict(lam_sim=float(lams[ks]), gap_sim=float(gm[ks]),
                                        lam_theory=float(lams[kt]),
                                        gap_theory=float(out[reg]["theory_gap"][j][kt]))
    out["peaks"] = peaks
    return out


def calibrate_task2(G, Bs, Mn, meth, target, ns=NS):
    """Method-specific lambda whose task-2 loss L_2(W_2) equals `target`
    (uniform's L_2(W_2) at lam_main on the SAME sequence). L_2(W_2) depends
    only on tasks 1-2, so the root is found on the two-task truncation; it is
    increasing in lambda (checked by the bracket). Root in log(lambda) by
    Brent's method to a relative loss tolerance of ~1e-12."""
    G2, B2, M2 = G[:2 * ns, :2 * ns], Bs[:2], Mn[:2]

    def f(loglam):
        L, _ = run_sequence(G2, B2, M2, meth, np.array([np.exp(loglam)]), ns=ns)
        return L[0, 1, 1] - target

    lo, hi = np.log(1e-4), np.log(1e4)
    if not (f(lo) < 0 < f(hi)):
        raise RuntimeError("task-2 calibration bracket failed")
    r = brentq(f, lo, hi, xtol=1e-13, rtol=1e-13)
    return float(np.exp(r)), abs(f(r)) / target


def sweep():
    lams = lam_grid()
    lam_main = CFG["lam_main"]
    s0, s1 = CFG["eval_seeds"]
    seeds = np.arange(s0, s1 + 1)
    nS, nl = len(seeds), len(lams)
    L = np.zeros((len(CONDS), nS, len(METHODS), nl, T, T))
    trM = np.full((len(CONDS), nS, len(METHODS), nl, T), np.nan)
    sfrac = np.full_like(trM, np.nan)
    cmin = np.full_like(trM, np.nan)
    zero = np.zeros(trM.shape, dtype=bool)
    ranks = np.zeros((nS, T), dtype=int)
    orth = np.zeros(nS)
    fa_real = np.zeros((nS, T, T))
    rb_real = np.zeros((len(CONDS), nS, T, T))
    # task-2-calibrated, fixed-thereafter runs: method index as METHODS,
    # uniform stays at lam_main
    lam_cal = np.zeros((len(CONDS), nS, len(METHODS)))
    cal_err = np.zeros_like(lam_cal)
    L_cal = np.zeros((len(CONDS), nS, len(METHODS), T, T))
    trM_cal = np.full((len(CONDS), nS, len(METHODS), T), np.nan)
    sfrac_cal = np.full_like(trM_cal, np.nan)
    for k, s in enumerate(seeds):
        As, Bs = make_sequence(np.random.default_rng(int(s)))
        Mn, ranks[k], orth[k] = novelty_mats(As)
        G = gram(As)
        fa, rb = realized_similarity(As, Bs)
        fa_real[k] = fa
        for c, cond in enumerate(CONDS):
            rb_real[c, k] = rb[cond]
            for m, meth in enumerate(METHODS):
                Lk, tr = run_sequence(G, Bs[cond], Mn, meth, lams)
                L[c, k, m] = Lk
                trM[c, k, m], sfrac[c, k, m] = tr["trM"], tr["shared_frac"]
                cmin[c, k, m], zero[c, k, m] = tr["cmin"], tr["zero"]
            Lu, _ = run_sequence(G, Bs[cond], Mn, "unif", np.array([lam_main]))
            target = Lu[0, 1, 1]
            for m, meth in enumerate(METHODS):
                if meth == "unif":
                    lam_cal[c, k, m], cal_err[c, k, m] = lam_main, 0.0
                else:
                    lam_cal[c, k, m], cal_err[c, k, m] = calibrate_task2(
                        G, Bs[cond], Mn, meth, target)
                # direct evaluation of the full five-task run at that lambda
                Lk, tr = run_sequence(G, Bs[cond], Mn, meth, np.array([lam_cal[c, k, m]]))
                L_cal[c, k, m] = Lk[0]
                trM_cal[c, k, m], sfrac_cal[c, k, m] = tr["trM"][0], tr["shared_frac"][0]
    gen = generating_similarity()
    return dict(lams=lams, seeds=seeds, conds=np.array(CONDS), methods=np.array(METHODS),
                L=L, trM=trM, shared_frac=sfrac, cmin=cmin, zero=zero, ranks=ranks,
                orth=orth, fa_real=fa_real, rb_real=rb_real,
                lam_cal=lam_cal, cal_err=cal_err, L_cal=L_cal, trM_cal=trM_cal,
                shared_frac_cal=sfrac_cal,
                **{"gen_" + k: v for k, v in gen.items()})


# =====================================================================
# 3. VALIDATION -- implementation checks only; never filters seeds
# =====================================================================
def validate(res, lines):
    def log(s):
        print(s)
        lines.append(s)

    # (a) small explicit case: dense W, dense projector, normal equations
    rng = np.random.default_rng(7)
    ns, nx, ny, tt, gam, lam = 3, 20, 4, 3, 3 / 20, 0.7
    As = [rng.normal(0, 1 / np.sqrt(ns), (nx, ns)) for _ in range(tt)]
    Bs = [rng.normal(0, 1 / np.sqrt(ns), (ny, ns)) for _ in range(tt)]
    Mn, rk, orth = novelty_mats(As)
    G = gram(As)
    worst_ne, worst_L, worst_P = 0.0, 0.0, 0.0
    for meth in METHODS:
        Lg, _ = run_sequence(G, Bs, Mn, meth, np.array([lam]), ns=ns, gamma=gam)
        W = Bs[0] @ np.linalg.pinv(As[0])
        for t in range(1, tt):
            E = Bs[t] - W @ As[t]
            if meth == "unif":
                C = np.eye(ns)
            else:
                if meth == "res":
                    M = E.T @ E
                else:
                    Ap = np.hstack(As[:t])
                    P = Ap @ np.linalg.pinv(Ap)            # dense, small case only
                    M = As[t].T @ (np.eye(nx) - P) @ As[t]
                    worst_P = max(worst_P, np.abs(M - Mn[t]).max())
                C = np.eye(ns) + 2 * M / np.trace(M)
            dW = E @ np.linalg.inv(As[t].T @ As[t] + lam / gam * np.linalg.inv(C)) @ As[t].T
            grad = (dW @ As[t] - E) @ C @ As[t].T + lam / gam * dW
            worst_ne = max(worst_ne, np.abs(grad).max() / np.abs(E).max())
            W = W + dW
            for i in range(tt):
                Li = np.sum((W @ As[i] - Bs[i]) ** 2) / ny
                worst_L = max(worst_L, abs(Li - Lg[0, t, i]) / max(Li, 1e-12))
    log(f"[small case] normal-equation residual (rel, max) = {worst_ne:.2e}")
    log(f"[small case] Gram-form vs dense-W losses (rel, max) = {worst_L:.2e}")
    log(f"[small case] incremental-basis vs dense-projector M_nov (max abs) = {worst_P:.2e}")

    # (b) on the real sweep
    L = res["L"]
    log(f"[sweep] max L_1(W_1) over everything = {np.nanmax(L[..., 0, 0]):.2e}  (exact task-1 fit)")
    w1 = L[:, :, :, :, 0, :]
    log(f"[sweep] W_1 identical across methods: max |diff| = "
        f"{np.abs(w1 - w1[:, :, :1]).max():.2e}")
    log(f"[sweep] basis orthogonality max |Q^TQ - I| = {res['orth'].max():.2e}")
    log(f"[sweep] accumulated rank after each task: unique rows = "
        f"{np.unique(res['ranks'], axis=0).tolist()}  (NX = {NX})")
    log(f"[sweep] min eigenvalue of C over all solves = {np.nanmin(res['cmin']):.4f}  (>0 required)")
    log(f"[sweep] zero-score flags = {int(res['zero'].sum())}")
    lams = res["lams"]
    cur = np.stack([L[..., t, t] for t in range(1, T)], -1)
    pre = np.stack([L[..., t - 1, t] for t in range(1, T)], -1)
    log(f"[sweep] largest lambda {lams[-1]:.0e}: max |L_t(W_t)/L_t(W_t-1) - 1| = "
        f"{np.abs(cur[..., -1, :] / pre[..., -1, :] - 1).max():.2e}  (little change)")
    log(f"[sweep] smallest lambda {lams[0]:.0e}: max L_t(W_t)/L_t(W_t-1) = "
        f"{(cur[..., 0, :] / pre[..., 0, :]).max():.2e}  (approaches task fit)")
    rb = res["rb_real"].mean(1)
    for c, cond in enumerate(CONDS):
        off = ~np.eye(T, dtype=bool)
        gen = res["gen_readout_" + cond]
        log(f"[sweep] readout corr {cond}: max |realized mean - generating| = "
            f"{np.abs(rb[c] - gen)[off].max():.3f}")
    g = np.arange(T) + 1 >= SWITCH
    cross = rb[2][np.ix_(~g, g)]
    within = np.concatenate([rb[2][np.ix_(~g, ~g)][~np.eye((~g).sum(), dtype=bool)],
                             rb[2][np.ix_(g, g)][~np.eye(g.sum(), dtype=bool)]])
    log(f"[sweep] switching: mean cross-group readout corr = {cross.mean():.3f} "
        f"(target {RB_CF}), mean within-group = {within.mean():.3f} (target {RB_AG})")
    fa = res["fa_real"].mean(0)[~np.eye(T, dtype=bool)]
    log(f"[sweep] shared-feature corr: realized mean {fa.mean():.3f} (target {RA})")
    # task-2 calibration
    Lc = res["L_cal"]
    rel = np.abs(Lc[:, :, 1:, 1, 1] / Lc[:, :, :1, 1, 1] - 1).max()
    log(f"[task-2 calibration] max |L_2^method / L_2^unif - 1| after direct re-run = {rel:.2e}")
    log(f"[task-2 calibration] max root-finder relative residual = {res['cal_err'].max():.2e}")
    il = int(np.argmin(np.abs(res["lams"] - CFG["lam_main"])))
    log(f"[task-2 calibration] uniform run identical to sweep at lam_main: max |diff| = "
        f"{np.abs(Lc[:, :, 0] - L[:, :, 0, il]).max():.2e}")
    for c, cond in enumerate(CONDS):
        for m in (1, 2):
            lc = res["lam_cal"][c, :, m]
            log(f"[task-2 calibration] {cond}/{METHODS[m]}: lambda mean {lc.mean():.4f}, "
                f"range [{lc.min():.4f}, {lc.max():.4f}]")


# =====================================================================
# 4. MAIN
# =====================================================================
def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    print("calibration (two tasks, Fig. 2 maps, exact C) ...")
    cal = calibration()
    lines = []
    for k, v in cal["peaks"].items():
        s = (f"[calibration] {k:14s} peak |gap|: theory lam={v['lam_theory']:.3f} "
             f"(G={v['gap_theory']:+.5f}), exact-sim mean lam={v['lam_sim']:.3f} "
             f"(G={v['gap_sim']:+.5f})")
        print(s)
        lines.append(s)
    # T=2 reproduction: exact-C mean curves vs Fig. 2 closed form
    for reg in ("agree", "conflict"):
        c = cal[reg]
        for m, meth in enumerate(METHODS):
            r2 = np.sqrt(np.mean((c["curves"][:, m, :, 0].mean(0) - c["theory_L2"][m]) ** 2))
            r1 = np.sqrt(np.mean((c["curves"][:, m, :, 1].mean(0) - c["theory_L1"][m]) ** 2))
            s = f"[calibration] {reg}/{meth}: RMS(sim - theory) L2 = {r2:.4f}, L1 = {r1:.4f}"
            print(s)
            lines.append(s)
    np.savez_compressed(os.path.join(OUT, "calibration.npz"),
                        lams=cal["lams"], seeds=cal["seeds"],
                        **{f"{reg}_{k}": v for reg in ("agree", "conflict")
                           for k, v in cal[reg].items()})
    print(f"  ({time.time() - t0:.1f}s)")

    print("five-task sweep ...")
    t1 = time.time()
    res = sweep()
    print(f"  ({time.time() - t1:.1f}s)")
    validate(res, lines)
    # L stored as float32 (losses are O(0.1-1), gaps O(1e-2); float32 keeps
    # ~1e-8 absolute), validation above ran on the float64 values.
    np.savez_compressed(os.path.join(OUT, "sequences.npz"),
                        **{k: (v.astype(np.float32) if k == "L" else v)
                           for k, v in res.items()})

    lams = res["lams"]
    il = int(np.argmin(np.abs(lams - CFG["lam_main"])))
    path = os.path.join(OUT, f"losses_lam{CFG['lam_main']:g}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "seed", "method", "lam", "after_task_t", "eval_task_i",
                    "loss", "score_trace_t", "shared_frac_t"])
        for c, cond in enumerate(CONDS):
            for k, s in enumerate(res["seeds"]):
                for m, meth in enumerate(METHODS):
                    for t in range(T):
                        for i in range(T):
                            w.writerow([cond, int(s), meth, f"{lams[il]:g}", t + 1, i + 1,
                                        f"{res['L'][c, k, m, il, t, i]:.10g}",
                                        f"{res['trM'][c, k, m, il, t]:.10g}",
                                        f"{res['shared_frac'][c, k, m, il, t]:.10g}"])
    print(f"  wrote {path}")
    meta = dict(
        command="python scripts_theory/run_5tasks.py && python scripts_theory/plot_5tasks_manuscript_lambda.py",
        model_from="scripts_theory/fig2_model.py",
        NS=NS, NX=NX, NY=NY, D=D, GAMMA=GAMMA, rho_a=RA,
        rho_b_agree=RB_AG, rho_b_conflict=RB_CF, q_switch=RB_CF / RB_AG,
        config=CFG, lam_units="paper (uniform p_s = 1/(1+lam)); fig2 lam = lam/GAMMA",
        lam_main=float(lams[il]),
        lam_main_rule=("uniform-reference lambda at the Fig. 2 two-task |gap| peak; "
                       "closed-form peaks for nov/res x agree/conflict all lie in "
                       "[0.48, 0.52] (p_s ~ 2/3), so one common lam = 1/2 is used "
                       "for every condition, method and stage"),
        calibration_peaks=cal["peaks"],
        novelty_extension="M_nov,t = A_t^T (I - P_<t) A_t, P_<t onto span of ALL earlier A",
        runtime_s=time.time() - t0,
    )
    with open(os.path.join(OUT, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    with open(os.path.join(OUT, "validation.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"done in {time.time() - t0:.1f}s -> {OUT}")


if __name__ == "__main__":
    main()
