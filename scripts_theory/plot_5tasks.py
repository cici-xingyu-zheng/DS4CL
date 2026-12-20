#!/usr/bin/env python3
"""
Helpers for the five-task Gaussian figure (plot_5tasks_manuscript_lambda.py):
output paths, colours, save(), and the stagewise matched-current-task-loss gaps
computed from results/5tasks/sequences.npz (run_5tasks.py first). No numerics
beyond averaging and the matched-loss interpolation along the lambda sweep.

Not run directly.
"""

import os
import warnings

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "font.size": 9, "axes.labelsize": 9.5, "axes.titlesize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.linewidth": 0.8, "lines.linewidth": 1.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
})
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(_REPO, "results", "5tasks")
# figs_paper/ holds the paper panels, figs_all/ the working copies.
OUTDIRS = [os.path.join(_REPO, "figs_paper"), os.path.join(_REPO, "figs_all")]

COL = {"unif": "#7F7F7F", "nov": "#0072B2", "res": "#D55E00"}


def save(fig, name):
    for outdir in OUTDIRS:
        os.makedirs(outdir, exist_ok=True)
        for ext in ("png", "pdf"):
            p = os.path.join(outdir, f"{name}.{ext}")
            fig.savefig(p, dpi=200, bbox_inches="tight")
            print(f"  wrote {p}")
    plt.close(fig)


def mean_sem(x, axis=0):
    x = np.asarray(x, float)
    n = np.sum(np.isfinite(x), axis=axis)
    with warnings.catch_warnings():           # all-NaN columns outside overlap
        warnings.simplefilter("ignore", RuntimeWarning)
        return (np.nanmean(x, axis=axis),
                np.nanstd(x, axis=axis) / np.sqrt(np.maximum(n, 1)))


T95 = 1.984          # t quantile, 0.975, df = 99 (100 paired sequences)


# ---------------------------------------------------------------------
# metrics from the L tensor: L[seed, lam, t, i] = L_i(W_{t+1}) for one cond/method
# ---------------------------------------------------------------------


def matched_gap(Lu, Ls, stage, which):
    """Per seed: uniform minus method, at the method's lambda giving the same
    current-task loss L_stage(W_stage) as uniform at each grid lambda.
    Lu, Ls: (seed, lam, T, T). which: 'task1', 'avgraw' or 'avgforget'. Only the overlap of
    the two current-loss ranges is used; requires L_stage(W_stage) monotone in
    lambda (checked; non-monotone seeds return NaN and are counted)."""
    nS = Lu.shape[0]
    g = np.full((nS, Lu.shape[1]), np.nan)
    bad = 0
    for k in range(nS):
        xu, xs = Lu[k, :, stage, stage], Ls[k, :, stage, stage]
        if which == "task1":
            yu, ys = Lu[k, :, stage, 0], Ls[k, :, stage, 0]
        elif which == "avgforget":
            yu = np.mean([Lu[k, :, stage, i] - Lu[k, :, i, i] for i in range(stage)], 0)
            ys = np.mean([Ls[k, :, stage, i] - Ls[k, :, i, i] for i in range(stage)], 0)
        else:
            yu = np.mean([Lu[k, :, stage, i] for i in range(stage)], 0)
            ys = np.mean([Ls[k, :, stage, i] for i in range(stage)], 0)
        if np.any(np.diff(xs) < 0) or np.any(np.diff(xu) < 0):
            bad += 1
            continue
        g[k] = yu - np.interp(xu, xs, ys, left=np.nan, right=np.nan)
    return g, bad


GAP_ROWS = (
    ("task1", "task-1 loss gap\n" r"$L_1^{unif}-L_1^{meth}$"),
    ("avgraw", "avg past RAW loss gap\n" r"$\bar L_{<t}^{unif}-\bar L_{<t}^{meth}$"),
    ("avgforget", "avg past FORGETTING gap\n" r"$\bar F_{<t}^{unif}-\bar F_{<t}^{meth}$"),
)

def stagewise_gaps(z, il):
    """{(cond, meth, which): (seed, T-1)} stagewise matched-current-loss gaps."""
    L, conds, meths = z["L"], list(z["conds"]), list(z["methods"])
    T = L.shape[-1]
    out, report = {}, []
    for c, cond in enumerate(conds):
        for meth in ("nov", "res"):
            m = meths.index(meth)
            for which, _ in GAP_ROWS:
                G = []
                for stage in range(1, T):
                    g, bad = matched_gap(L[c, :, 0], L[c, :, m], stage, which)
                    G.append(g[:, il])
                    if bad:
                        report.append(f"{cond}/{meth}/stage{stage + 1}/{which}: "
                                      f"{bad} non-monotone seeds")
                out[(cond, meth, which)] = np.stack(G, -1)
    return out, report
