"""
Shared loading / gap-aggregation helpers for the CIFAR-100 plotting scripts.

All matched-eps2 arithmetic lives in src/reweight.py; this module only
slices results/reweight/lambda_sweep.csv into (lam, eps1, eps2) branches and
puts the per-pair gap curves on the shared u grid.
"""

import os
import re
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.reweight import U_GRID, sweep_branch, matched_gap, gap_on_grid

SWEEP_CSV = "results/reweight/lambda_sweep.csv"
RULES = ["novelty", "residual"]
U_WINDOW = (0.1, 0.6)     # scalar summary window (avoids the noisy left edge and pinned right end)


def lam_ascii(lam_ratio):
    """lam_ratio (multiple of the default lambda 1e-2 tr(X2^T X2)/D) as plain text."""
    return "%g tr(X2^T X2)/D" % (1e-2 * lam_ratio)


def lam_tex(lam_ratio):
    """lam_ratio as a mathtext label, e.g. 0.1 -> lambda = 10^-3 tr(X2^T X2)/D."""
    m = 1e-2 * lam_ratio
    k = int(round(np.log10(m)))
    coef = ("" if k == 0 else r"10^{%d}\," % k) if np.isclose(m, 10.0 ** k) else r"%g\," % m
    return r"$\lambda = " + coef + r"\mathrm{tr}(X_2^\top X_2)/D$"


def load_sweep(path=SWEEP_CSV) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["lam_ratio"] = df["lam_ratio"].astype(float)
    return df


def run_slice(df, pair, mode, rule, beta=0.0, budget=1.0, seed=0):
    m = ((df.pair_name == pair) & (df["mode"] == mode) & (df.rule == rule)
         & (np.isclose(df.beta, beta)) & (np.isclose(df.budget, budget)) & (df.seed == seed))
    return df[m]


def pair_gap(df, pair, mode, rule, beta=0.0, budget=1.0, seed=0):
    """Matched-eps2 gap of (rule, beta, budget) vs uniform on the same pair / mode / seed."""
    ref = sweep_branch(run_slice(df, pair, mode, "uniform", 0.0, budget, seed))
    run = sweep_branch(run_slice(df, pair, mode, rule, beta, budget, 0))
    return matched_gap(ref, run)


def gap_grid(df, pairs, mode, rule, beta=0.0, budget=1.0, key="G_rel"):
    """[n_pairs, 41] gap curves on U_GRID. Budget mode averages over uniform seeds."""
    seeds = sorted(df[(df["mode"] == mode) & (df.rule == "uniform")
                      & np.isclose(df.budget, budget)].seed.unique())
    rows = []
    for pr in pairs:
        per_seed = [gap_on_grid(pair_gap(df, pr, mode, rule, beta, budget, s), key) for s in seeds]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN columns
            rows.append(np.nanmean(np.stack(per_seed), axis=0))
    return np.stack(rows)


def window_scalar(grid, lo=U_WINDOW[0], hi=U_WINDOW[1]):
    """Per-pair mean of the grid curve over u in [lo, hi]; NaN if no point survives."""
    m = (U_GRID >= lo - 1e-12) & (U_GRID <= hi + 1e-12)
    sub = grid[:, m]
    with np.errstate(all="ignore"):
        return np.nanmean(sub, axis=1)


def t975(n):
    """Two-sided 97.5 % Student-t quantile with n - 1 dof (n >= 2)."""
    from scipy.stats import t as _t
    return float(_t.ppf(0.975, max(int(n) - 1, 1)))


def mean_band(grid, band="sem"):
    """Column-wise mean and half-width across pairs: band = 'sem' or 'ci95' (t-based).

    Resampling unit = task pair. Returns (mean, half_width, n) with NaN where n < 2.
    """
    mu, sem, n = mean_sem(grid)
    if band == "sem":
        return mu, sem, n
    if band == "ci95":
        tq = np.array([t975(k) if k >= 2 else np.nan for k in n])
        return mu, sem * tq, n
    raise ValueError(band)


def scalar_band(x, band="sem"):
    """Mean and half-width of a per-pair scalar array (NaN-aware)."""
    x = np.asarray(x, dtype=float)
    k = int(np.sum(~np.isnan(x)))
    sem = float(np.nanstd(x, ddof=1) / np.sqrt(k)) if k > 1 else np.nan
    if band == "sem":
        return float(np.nanmean(x)), sem, k
    if band == "ci95":
        return float(np.nanmean(x)), sem * t975(k), k
    raise ValueError(band)


BAND_LABEL = {"sem": "SEM", "ci95": "95% CI (t-based)"}


def mean_sem(grid):
    """Column-wise mean and SEM across pairs (resampling unit = task pair), NaN-aware."""
    n = np.sum(~np.isnan(grid), axis=0)
    with np.errstate(all="ignore"):
        mu = np.nanmean(grid, axis=0)
        sd = np.nanstd(grid, axis=0, ddof=1)
    sem = sd / np.sqrt(np.maximum(n, 1))
    mu[n < 2] = np.nan
    sem[n < 2] = np.nan
    return mu, sem, n


def out_dirs(stem):
    """Destination directories for a figure / caption with this stem.

    figs_paper/ is reserved for the FINAL paper panels, which are the numbered
    fig<N>* stems (fig1*/fig2*/fig3* come from scripts_theory/, fig4* from
    make_fig4.py here). Every other output is a working copy and goes to
    figs_all/ only, so running a plot script does not repopulate figs_paper/
    with supplementary material. Set DS4CL_FIG_BOTH=1 to write both.
    """
    if re.match(r"fig\d", stem) or os.environ.get("DS4CL_FIG_BOTH") == "1":
        return ("figs_paper", "figs_all")
    return ("figs_all",)


def savefig_kw(ext):
    """No creation timestamp in PDFs, so reruns are byte-identical."""
    return {"metadata": {"CreationDate": None}} if ext == "pdf" else {}


def save_both(fig, stem, dirs=None):
    """Save as .pdf and .png; see out_dirs() for which directories receive it
    (or pass `dirs` to choose them)."""
    for d in (out_dirs(stem) if dirs is None else dirs):
        os.makedirs(d, exist_ok=True)
        for ext in ("pdf", "png"):
            path = os.path.join(d, f"{stem}.{ext}")
            fig.savefig(path, dpi=200, bbox_inches="tight", **savefig_kw(ext))
            print(f"  wrote {path}")
    plt.close(fig)


# -----------------------------------------------------------------------
# Left-edge diagnostics (shared by diagnose_gap_edge.py and plot_selection_gap.py)
# -----------------------------------------------------------------------

SLOPE_FACTOR = 3.0


def branch_slope_on_grid(branch):
    """|d eps1 / d eps2| along a monotone branch (lam, eps1, eps2), on U_GRID.

    u is the branch's own normalisation (eps2 - min)/(max - min); central
    differences (one-sided at the ends); NaN outside the branch's u range.
    """
    _, e1, e2 = branch
    o = np.argsort(e2)
    e1, e2 = e1[o], e2[o]
    u_pts = (e2 - e2.min()) / (e2.max() - e2.min())
    slope = np.abs(np.gradient(e1, e2))
    out = np.interp(U_GRID, u_pts, slope)
    out[(U_GRID < u_pts[0]) | (U_GRID > u_pts[-1])] = np.nan
    return out


def pick_u_lo(counts, slope_med, n_pairs, factor=SLOPE_FACTOR):
    """First grid u from which, through U_WINDOW[1], every count array equals
    n_pairs and slope_med <= factor * median(slope_med over the window).
    Falls back to U_WINDOW[0] if the conditions never hold."""
    win = (U_GRID >= U_WINDOW[0]) & (U_GRID <= U_WINDOW[1])
    med_win = float(np.nanmedian(slope_med[win]))
    full = np.all(np.stack([np.asarray(c) == n_pairs for c in counts]), axis=0)
    ok = full & (slope_med <= factor * med_win)
    end = int(np.searchsorted(U_GRID, U_WINDOW[1], side="right"))
    for i in range(len(U_GRID)):
        if U_GRID[i] > U_WINDOW[1]:
            break
        if np.all(ok[i:end]):
            return float(U_GRID[i]), med_win
    return float(U_WINDOW[0]), med_win
