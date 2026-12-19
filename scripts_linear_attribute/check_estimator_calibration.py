#!/usr/bin/env python3
"""
Calibrate the sweep's (rho_a, rho_b) estimators on the theory's own generative model.

Model (the paper's structured task model): latent s ~ N(0, I_Ns), features x = A s
(D-dim), targets y = B s (C-dim). The latent space splits into d = alpha * Ns
shared and Ns - d task-specific directions. Task 1: A1 = [A_s | A_p1], B1 =
[B_s | B_p1]. Task 2 on the shared block: A2_s = rho_a A_s + sqrt(1 - rho_a^2) A_perp,
B2_s = rho_b B_s + sqrt(1 - rho_b^2) B_perp; private block: fresh A_p2, B_p2.
All A frames orthonormal and mutually orthogonal; B entries iid Gaussian.
Then W1 = B1 A1^T (ridge from task 1) gives, exactly,
    eps2[W1] / eps2[0] = alpha * eta_s + (1 - alpha),  eta_s = 1 - 2 rho_a rho_b + rho_a^2,
the band [eta_s, 1]. Optional isotropic feature noise (sigma_x per dimension).

We run the sweep's estimators unchanged (estimate_rho_a at rank k, corrected
at threshold 0.3; alpha_hat = fraction of canonical corrs > 0.3; estimate_rho_b
of ridge heads inside V1; train_from_zero) and compare to the truth.

Presets set D / N / C / Ns / k-sweep to the real panels' shapes (explicit flags still win):
    cub    D = 100 (global PCA projection), N = 300 per task, C = 8
    awa2   D = 100, N = 1200 (the panel caps task images at 1,500; observed 886-1,500), C = 8
    cifar  D = 768, N = 2500, C = 5
With no preset the defaults are a D = 100, N = 300 grid. --k-sweep adds the fixed-k estimators at every listed rank, which is what
exposes the rank bias as k crosses the latent dimension Ns.

Outputs: the per-run CSV (--output), and <output>_bands.csv, the boundary-margin error
(rho_b_hat - rho_a_hat/2 minus the true margin) per estimator and sigma_x. The Fig. 5 bands
are sd (1 sigma) and the 95th percentile of |error| (95%) of the fixed estimators at
sigma_x = 0.3. Plots: plot_estimator_calibration.py.

Usage:
    python scripts_linear_attribute/check_estimator_calibration.py --output results/estimator_calibration.csv
    python scripts_linear_attribute/check_estimator_calibration.py --preset cub --seeds 5 \
        --output results/estimator_calibration_cub.csv
"""
import argparse, itertools, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts
import numpy as np, pandas as pd, torch
from src.subspace import (estimate_rho_a, estimate_rho_a_corrected, estimate_alpha, estimate_rho_b,
                          estimate_pair_fixed)
from src.training import train_from_zero
from src.utils import set_seed


def orthonormal_frames(D, sizes, rng):
    """Mutually orthogonal orthonormal frames with the given column counts (sum <= D)."""
    Q, _ = np.linalg.qr(rng.randn(D, sum(sizes)))
    out, i = [], 0
    for s in sizes:
        out.append(Q[:, i:i + s]); i += s
    return out


def make_pair(D, Ns, alpha, rho_a, rho_b, C, N, N_test, sigma_x, rng):
    d = int(round(alpha * Ns)); p = Ns - d
    assert 2 * Ns <= D, f"need 2*Ns <= D for mutually orthogonal frames (Ns={Ns}, D={D})"
    A_s, A_perp, A_p1, A_p2 = orthonormal_frames(D, [d, d, p, p], rng)
    A1 = np.concatenate([A_s, A_p1], 1)
    A2 = np.concatenate([rho_a * A_s + np.sqrt(1 - rho_a ** 2) * A_perp, A_p2], 1)
    def blk(n):                      # iid Gaussian, rescaled to Frobenius norm sqrt(n) (unit energy per latent dim)
        M = rng.randn(C, n)
        return M * np.sqrt(n) / np.linalg.norm(M) if n > 0 else M
    B_s, B_perp, B_p1, B_p2 = blk(d), blk(d), blk(p), blk(p)
    if d > 0:                        # B_perp Frobenius-orthogonal to B_s (kills the finite-draw cross term)
        B_perp = B_perp - B_s * (B_s * B_perp).sum() / (B_s * B_s).sum()
        B_perp *= np.sqrt(d) / np.linalg.norm(B_perp)
    B1 = np.concatenate([B_s, B_p1], 1)
    B2 = np.concatenate([rho_b * B_s + np.sqrt(1 - rho_b ** 2) * B_perp, B_p2], 1)

    def sample(A, B, n):
        S = rng.randn(n, Ns)
        X = S @ A.T + sigma_x * rng.randn(n, D)
        return torch.tensor(X, dtype=torch.float32), torch.tensor(S @ B.T, dtype=torch.float32)
    return (*sample(A1, B1, N), *sample(A2, B2, N), *sample(A1, B1, N_test), *sample(A2, B2, N_test))


PRESETS = {
    "cub": dict(D=100, N=300, C=8, Ns=[10, 20, 30, 40, 50], k_sweep=[10, 20, 30, 40, 50, 75]),
    "awa2": dict(D=100, N=1200, C=8, Ns=[10, 20, 30, 40, 50], k_sweep=[10, 20, 30, 40, 50, 75]),
    "cifar": dict(D=768, N=2500, C=5, Ns=[30, 100, 300], k_sweep=[30, 50, 100, 300]),
}
DEFAULTS = dict(D=100, N=300, C=8, Ns=[20, 40], k_sweep=[])
ESTIMATORS = {"sweep": ("rho_a_hat", "rho_b_hat"), "fixed": ("rho_a_hat_korac", "rho_b_hat_shared")}


def margin_bands(df):
    """Boundary-margin error per estimator and sigma_x: bias, sd, 95th pct of |err|, signed 2.5/97.5 pct."""
    out = []
    true_m = df.rho_b - df.rho_a / 2
    for est, (ca, cb) in ESTIMATORS.items():
        err = (df[cb] - df[ca] / 2) - true_m
        for sx in sorted(df.sigma_x.unique()):
            e = err[df.sigma_x == sx].dropna()
            out.append(dict(estimator=est, sigma_x=sx, n=len(e), bias=e.mean(), sd=e.std(),
                            q95_abs=e.abs().quantile(0.95), q025=e.quantile(0.025), q975=e.quantile(0.975),
                            sign_acc=float(((df[cb] - df[ca] / 2 >= 0) == (true_m >= 0))[e.index].mean())))
    return pd.DataFrame(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--preset", choices=list(PRESETS), default=None)
    p.add_argument("--output", default="results/attribute/estimator_calibration.csv")
    p.add_argument("--D", type=int, default=None); p.add_argument("--C", type=int, default=None)
    p.add_argument("--N", type=int, default=None); p.add_argument("--N-test", type=int, default=1000)
    p.add_argument("--k", type=int, default=50, help="the sweep's fixed PCA rank")
    p.add_argument("--Ns", nargs="+", type=int, default=None)
    p.add_argument("--k-sweep", nargs="+", type=int, default=None,
                   help="extra fixed ranks at which to record rho_a_hat / rho_b_hat (columns *_k<k>)")
    p.add_argument("--alphas", nargs="+", type=float, default=[0.5, 1.0])
    p.add_argument("--rho-a", nargs="+", type=float, default=[0.5, 0.7, 0.9])
    p.add_argument("--rho-b", nargs="+", type=float, default=[0.0, 0.2, 0.4, 0.6, 0.8])
    p.add_argument("--sigma-x", nargs="+", type=float, default=[0.0, 0.3])
    p.add_argument("--seeds", type=int, default=3)
    a = p.parse_args()
    for key, val in (PRESETS[a.preset] if a.preset else DEFAULTS).items():
        if getattr(a, key) is None:
            setattr(a, key, val)
    rows = []
    for Ns, alpha, ra, rb, sx, seed in itertools.product(a.Ns, a.alphas, a.rho_a, a.rho_b, a.sigma_x, range(a.seeds)):
        rng = np.random.RandomState(seed)
        X1, Y1, X2, Y2, X1t, Y1t, X2t, Y2t = make_pair(a.D, Ns, alpha, ra, rb, a.C, a.N, a.N_test, sx, rng)
        set_seed(0)
        k = min(a.k, a.N - 1, a.D)
        ra_raw, cc, V1_np, _ = estimate_rho_a(X1, X2, k=k)
        ra_hat = estimate_rho_a_corrected(cc, 0.3)
        al_hat = estimate_alpha(cc, 0.3)
        W1 = train_from_zero(X1, Y1); W2 = train_from_zero(X2, Y2)
        rb_hat = estimate_rho_b(W1, W2, V1_np)
        fx = estimate_pair_fixed(X1, X2, W1, W2, threshold=0.3)     # the two fixes (src.subspace)
        ra_hat_orac, rb_hat_shared, k_fixed = fx["rho_a_fixed"], fx["rho_b_fixed"], fx["k"]
        e2_0 = float((Y2t ** 2).mean()); e2_W1 = float(((X2t @ W1.T - Y2t) ** 2).mean())
        eta = 1 - 2 * ra * rb + ra ** 2; eta_hat = 1 - 2 * ra_hat * rb_hat + ra_hat ** 2
        ksw = {}
        for kk in a.k_sweep:                        # the sweep estimators at other fixed ranks
            kk_ = min(kk, a.N - 1, a.D)
            _, cc_k, V1_k, _ = estimate_rho_a(X1, X2, k=kk_)
            ksw[f"rho_a_hat_k{kk}"] = estimate_rho_a_corrected(cc_k, 0.3)
            ksw[f"rho_b_hat_k{kk}"] = estimate_rho_b(W1, W2, V1_k)
        rows.append(dict(setting=a.preset or "default", D=a.D, N=a.N, C=a.C, Ns=Ns, alpha=alpha, rho_a=ra, rho_b=rb, sigma_x=sx, seed=seed, k=k,
                         rho_a_hat=ra_hat, rho_a_raw=ra_raw, alpha_hat=al_hat, rho_b_hat=rb_hat,
                         rho_a_hat_korac=ra_hat_orac, rho_b_hat_shared=rb_hat_shared, k_fixed=k_fixed,
                         eta_s=eta, eta_s_hat=eta_hat, ratio=e2_W1 / e2_0, ratio_pred=alpha * eta + (1 - alpha),
                         cc_top5=float(np.mean(np.sort(cc)[::-1][:5])), n_cc_above=int((cc > 0.3).sum()), **ksw))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.output) or ".", exist_ok=True); df.to_csv(a.output, index=False)
    pd.set_option("display.width", 200)
    print(f"D={a.D} C={a.C} N={a.N} k={a.k}; {len(df)} runs\n")
    print("1. Is the model right? measured eps2[W1]/eps2[0] vs alpha*eta_s+(1-alpha) (noise-free):")
    g = df[df.sigma_x == 0]
    print(f"   max |ratio - pred| = {(g.ratio - g.ratio_pred).abs().max():.4f}; in band [eta_s,1] (eta_s<=1 cases): "
          f"{((g.ratio >= g.eta_s - 1e-3) & (g.ratio <= 1 + 1e-3))[g.eta_s <= 1].mean() * 100:.0f}%")
    print("\n2. Estimator calibration, mean over seeds / rho_b (rho_a_hat does not depend on rho_b):")
    t = df.groupby(["sigma_x", "Ns", "alpha", "rho_a"]).agg(rho_a_hat=("rho_a_hat", "mean"), rho_a_raw=("rho_a_raw", "mean"),
                                                            alpha_hat=("alpha_hat", "mean"), n_cc_above=("n_cc_above", "mean")).round(3)
    print(t.to_string())
    print("\n3. rho_b estimators vs truth (slope through origin, by alpha; sweep estimator vs shared-directions variant):")
    for (sx, al), g in df.groupby(["sigma_x", "alpha"]):
        b1 = (g.rho_b * g.rho_b_hat).sum() / (g.rho_b ** 2).sum()
        gg = g.dropna(subset=["rho_b_hat_shared"])
        b2 = (gg.rho_b * gg.rho_b_hat_shared).sum() / (gg.rho_b ** 2).sum()
        print(f"   sigma_x={sx} alpha={al}: rho_b_hat ~ {b1:.2f} rho_b   |  rho_b_hat_shared ~ {b2:.2f} rho_b")
    print("\n3a. chosen rank k_fixed vs true latent dim Ns (mean, min, max over runs):")
    print(df.groupby(["sigma_x", "Ns", "alpha"]).k_fixed.agg(["mean", "min", "max"]).round(1).to_string())
    for sx in a.sigma_x:
        g = df[df.sigma_x == sx]
        fa = np.polyfit(g.rho_a, g.rho_a_hat_korac, 1); gg = g.dropna(subset=["rho_b_hat_shared"]); fb = np.polyfit(gg.rho_b, gg.rho_b_hat_shared, 1)
        print(f"   FIXED sigma_x={sx}: rho_a_fixed ~ {fa[0]:.2f} rho_a + {fa[1]:.2f};  rho_b_fixed ~ {fb[0]:.2f} rho_b + {fb[1]:.2f};  "
              f"max|rho_a_fixed - rho_a| {np.abs(g.rho_a_hat_korac - g.rho_a).max():.3f}; max|rho_b_fixed - rho_b| {np.abs(gg.rho_b_hat_shared - gg.rho_b).max():.3f}")
    print("\n3b. rho_a estimators (mean over rho_b, seeds): sweep (k=50, thr .3) vs FIXED (noise-floor k, thr .3):")
    t = df.groupby(["sigma_x", "Ns", "alpha", "rho_a"]).agg(k50=("rho_a_hat", "mean"), k_orac=("rho_a_hat_korac", "mean")).round(3)
    print(t.unstack("rho_a").to_string())
    df["true_benign"] = df.rho_b >= df.rho_a / 2
    df["hat_benign"] = df.rho_b_hat >= df.rho_a_hat / 2
    df["hat_benign_fixed"] = df.rho_b_hat_shared >= df.rho_a_hat_korac / 2
    print("\n3c. regime classification accuracy (sign of rho_b - rho_a/2), sweep estimators vs (oracle-rank rho_a, shared-dir rho_b):")
    print(df.groupby(["sigma_x", "alpha"]).apply(lambda g: pd.Series(dict(
        acc_sweep=(g.true_benign == g.hat_benign).mean(), acc_fixed=(g.true_benign == g.hat_benign_fixed).mean(),
        true_benign_frac=g.true_benign.mean()))).round(2).to_string())
    print("\n4. summary: fraction judged on-manifold with ESTIMATED eta_s, by sigma_x / alpha (truth: all on-manifold by construction):")
    df["on_hat"] = df.ratio >= df.eta_s_hat; df["band_hat_nonempty"] = df.eta_s_hat <= 1
    print(df.groupby(["sigma_x", "Ns", "alpha"])[["on_hat", "band_hat_nonempty"]].mean().round(2).to_string())
    for sx in a.sigma_x:
        g = df[df.sigma_x == sx]
        sa = np.polyfit(g.rho_a, g.rho_a_hat, 1); sb = np.polyfit(g.rho_b, g.rho_b_hat, 1)
        print(f"   sigma_x={sx}: rho_a_hat ~ {sa[0]:.2f} rho_a + {sa[1]:.2f};  rho_b_hat ~ {sb[0]:.2f} rho_b + {sb[1]:.2f};  "
              f"median ratio/eta_s_hat = {(g.ratio / g.eta_s_hat).median():.2f}")
    bands = margin_bands(df)
    bpath = os.path.splitext(a.output)[0] + "_bands.csv"
    bands.to_csv(bpath, index=False)
    print("\n5. boundary-margin error (rho_b_hat - rho_a_hat/2 - true margin); Fig. 5 bands = fixed, sigma_x 0.3, "
          "sd (1 sigma) and q95_abs (95%):")
    print(bands.round(3).to_string(index=False))
    if a.k_sweep:
        print("\n6. fixed-k rho_a_hat vs rank (mean over alpha, rho_b, seeds), noise-free:")
        t = df[df.sigma_x == df.sigma_x.min()].groupby(["Ns", "rho_a"])[[f"rho_a_hat_k{k}" for k in a.k_sweep]].mean()
        print(t.round(3).to_string())
    print(f"\nwrote {a.output} and {bpath}")


if __name__ == "__main__":
    main()
