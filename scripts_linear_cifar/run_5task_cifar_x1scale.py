#!/usr/bin/env python3
"""
Sensitivity check: five-task linear CIFAR-100 with the uniform-reference
regularization scaled by TASK-1 features instead of task-2 features.

    lambda_unif = c * tr(X1^T X1)/D,  c in {10, 50}

tr(X1^T X1)/D is computed once per sequence on the FULL task-1 training set and
the resulting absolute lambda is held fixed for tasks 2-5. Everything else is
the main experiment (scripts_linear_cifar/run_5task_cifar.py) unchanged: task-1 fit,
sequences, scores, the 57 scored-method candidate trajectories (absolute lambda
= 10^(k/8) * 1e-2 tr(X2^T X2)/D, REUSED from results/five_task_cifar/losses.npz),
stagewise matching on each method's monotone branch, no extrapolation, and the
direct re-solve at lambda*. Only uniform is run anew, directly at each new
reference lambda.

Fig. 4b's u at stage 2 (settings_u.csv) is taken on the uniform monotone branch
of results/reweight/lambda_sweep.csv.

Outputs (the X2-based results are only read, never written):
    results/five_task_cifar_x1scale/matched.csv, unif_ref.npz, settings_u.csv,
        summary.csv
    fig13_five_task_cifar.{pdf,png} in figs_paper/ and figs_all/  (Fig. 13)

Usage (repo root):  python scripts_linear_cifar/run_5task_cifar_x1scale.py      (~1-2 min)
"""

import os
import sys
import time

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_REPO)

import numpy as np
import pandas as pd
from scipy import stats
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import run_5task_cifar as R
from src.reweight import sweep_branch
from src.plot_utils import COLORS
from reweight_common import load_sweep, run_slice, save_both

C_LIST = (10.0, 50.0)                              # lambda_unif = c tr(X1^T X1)/D
X2_REFS = {10.0: 3.0, 50.0: round(np.log10(5000), 6)}   # matching X2-scaled settings (ref_log10)
SRC = os.path.join("results", "five_task_cifar")
OUT = os.path.join("results", "five_task_cifar_x1scale")
WIN = (0.15, 0.6)
T = R.T
YS = 1e3
METH = (("nov", "novelty", "Novelty"), ("res", "residual", "Residual"))
ROWS = (("gap_task1", "Task-1\nretention gap\n" r"($\times 10^{-3}$)"),
        ("gap_avgpast", "Average past-task\nloss gap\n" r"($\times 10^{-3}$)"))
MS, LW, ELW = 4.5, 1.6, 2.2
STYLE = {"font.size": 10, "axes.labelsize": 10.5, "axes.titlesize": 10.5,
         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 10.5,
         "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
         "xtick.major.size": 3.0, "ytick.major.size": 3.0,
         "axes.spines.top": False, "axes.spines.right": False,
         "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
         "mathtext.fontset": "dejavusans"}


def ci(x):
    """Mean, 95% t-interval half-width and n of a sample."""
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return x.mean(), h, n


# ---------------------------------------------------------------------
# computation
# ---------------------------------------------------------------------
def compute():
    os.makedirs(OUT, exist_ok=True)
    Z = np.load(os.path.join(SRC, "losses.npz"))
    L, ratios, lam_ref2 = Z["L"], Z["ratios"], Z["lam_ref"]
    seq_names = [str(s) for s in Z["seqs"]]
    feats = torch.load(os.path.join("cache", "dino_features.pt"), weights_only=False)
    for k in ("train_features", "test_features"):
        feats[k] = feats[k].float()
    seqs = R.build_sequences()
    assert [s["name"] for s in seqs] == seq_names
    rows, LU, scale = [], np.zeros((len(seqs), len(C_LIST), T, T)), []
    t0 = time.time()
    for si, seq in enumerate(seqs):
        prep = R.prepare(seq, feats)
        assert abs(prep["lam_ref"] - lam_ref2[si]) / lam_ref2[si] < 1e-12
        trD1 = float(torch.sum(prep["td"][0]["Xtr32"].double() ** 2) / prep["td"][0]["Xtr32"].shape[1])
        trD2 = prep["lam_ref"] / R.CFG["lambda_ref_multiplier"]
        scale.append((trD1, trD2))
        lams = ratios * prep["lam_ref"]                       # candidate grid (absolute), reused
        lam_u = np.array([c * trD1 for c in C_LIST])
        LU[si], _ = R.trajectory(prep, "unif", lam_u)         # uniform run directly
        pending = []
        for k, c in enumerate(C_LIST):
            lam_aug = np.append(lams, lam_u[k])
            Lu_aug = np.concatenate([L[si, 0], LU[si, k][None]], 0)
            for mi, meth in ((1, "nov"), (2, "res")):
                for mu in range(1, T):
                    Lu = LU[si, k]
                    r = dict(seq=seq["name"], seq_index=si, c=c, lam_unif=lam_u[k], trD1=trD1, trD2=trD2,
                             lam_ratio_x1_over_x2=trD1 / trD2, method=meth, stage=mu + 1,
                             target_cur=Lu[mu, mu], unif_task1=Lu[mu, 0],
                             unif_avgpast=float(np.mean(Lu[mu, :mu])),
                             unif_on_branch=R.on_branch(lam_aug, Lu_aug, mu, len(lams)))
                    m = R.match_point(lams, L[si, mi], mu, r["target_cur"])
                    if isinstance(m, str):
                        r["status"] = m
                    else:
                        r.update(status="matched", lam_star=m["lam_star"], interp_w=m["w"],
                                 skipped_nodes=m["skipped"], cur_interp=m["cur_interp"],
                                 gap_task1=r["unif_task1"] - m["task1_interp"],
                                 gap_avgpast=r["unif_avgpast"] - m["avgpast_interp"])
                        pending.append((len(rows), meth, mu, m["lam_star"]))
                    rows.append(r)
        for meth in ("nov", "res"):                          # direct re-solve at lambda*
            Pp = [p for p in pending if p[1] == meth]
            if not Pp:
                continue
            Ld, _ = R.trajectory(prep, meth, np.array([p[3] for p in Pp]))
            for j, (ri, _, mu, _) in enumerate(Pp):
                r = rows[ri]
                r["match_rel_err"] = (Ld[j, mu, mu] - r["target_cur"]) / r["target_cur"]
                r["gap_task1_direct"] = r["unif_task1"] - Ld[j, mu, 0]
                r["gap_avgpast_direct"] = r["unif_avgpast"] - float(np.mean(Ld[j, mu, :mu]))
        print(f"  seq {si + 1}/{len(seqs)}  {time.time() - t0:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "matched.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "unif_ref.npz"), L_unif=LU, c=np.array(C_LIST),
                        trD=np.array(scale), seqs=np.array(seq_names))
    return d, LU, seq_names


def fig4b_u(LU, seq_names):
    df = load_sweep()
    out = []
    for si, p in enumerate(seq_names):
        _, _, e2_b = sweep_branch(run_slice(df, p, "reweight", "uniform", 0.0, 1.0, 0))
        mn, mx = e2_b.min(), e2_b.max()
        for k, c in enumerate(C_LIST):
            u = (LU[si, k, 1, 1] - mn) / (mx - mn)
            out.append(dict(pair=p, c=c, eps2=LU[si, k, 1, 1], eps2_min=mn, eps2_max=mx, u=u,
                            pct_reduction=100 * (1 - u), in_window=bool(WIN[0] <= u <= WIN[1])))
    U = pd.DataFrame(out)
    U.to_csv(os.path.join(OUT, "settings_u.csv"), index=False)
    return U


# ---------------------------------------------------------------------
# summaries
# ---------------------------------------------------------------------
def summarize(d, key, keys):
    out = []
    for kv in keys:
        for meth in ("nov", "res"):
            for st in range(2, T + 1):
                a = d[(d[key] == kv) & (d.method == meth) & (d.stage == st)]
                g = a[a.status == "matched"]
                e = np.abs(g.match_rel_err)
                for col in ("gap_task1", "gap_avgpast"):
                    mean, h, n = ci(g[col])
                    out.append(dict(setting=kv, method=meth, stage=st, metric=col, n=n,
                                    n_unmatched=int((a.status != "matched").sum()),
                                    mean=mean, ci95_half=h, lo=mean - h, hi=mean + h,
                                    n_positive=int((g[col] > 0).sum()),
                                    mean_direct=ci(g[col + "_direct"])[0],
                                    err_med=float(np.median(e)), err_max=float(e.max()),
                                    gapdev_max=float(np.max(np.abs(g[col] - g[col + "_direct"])))))
    return pd.DataFrame(out)


def load_x2():
    d = pd.read_csv(os.path.join(SRC, "matched.csv"))
    d["ref_log10"] = d.ref_log10.round(6)
    d = d[d.ref_log10.isin(list(X2_REFS.values()))].copy()
    d["c"] = d.ref_log10.map({v: k for k, v in X2_REFS.items()})
    return d


# ---------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------
def figure(S1, S2):
    st = np.arange(2, T + 1)
    dx = 0.09
    with plt.style.context("default"), plt.rc_context(STYLE):
        fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.7), sharex=True, sharey="row")
        for ci_, c in enumerate(C_LIST):
            for r, (col, lab) in enumerate(ROWS):
                ax = axs[r, ci_]
                ax.axhline(0, color="0.75", lw=0.7, zorder=1)
                for meth, key, mlab in METH:
                    for S, off, filled, ls, tag in ((S1, -dx, True, ":", r"$X_1$-scaled"),
                                                    (S2, +dx, False, "none", r"$X_2$-scaled (main)")):
                        g = S[(S.setting == c) & (S.method == meth) & (S.metric == col)].sort_values("stage")
                        m, h = YS * g["mean"].to_numpy(), YS * g["ci95_half"].to_numpy()
                        ax.plot(st + off, m, linestyle=ls, color=COLORS[key], lw=LW, marker="o", ms=MS,
                                mfc=COLORS[key] if filled else "white", mec=COLORS[key], mew=1.2,
                                label=f"{mlab}, {tag}", zorder=3 if filled else 2)
                        ax.errorbar(st + off, m, yerr=h, fmt="none", ecolor=COLORS[key],
                                    elinewidth=ELW if filled else 1.2, alpha=1 if filled else 0.6,
                                    capsize=0, zorder=3 if filled else 2)
                ax.set_xticks(st)
                ax.tick_params(labelleft=True)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
                ax.set_ylabel(lab)
            axs[0, ci_].set_title(("Weaker" if ci_ == 0 else "Stronger") +
                                  r" constraint, $c = %g$" % c, pad=4)
            axs[1, ci_].set_xlabel(r"After task $\mu$")
        fig.tight_layout(rect=(0, 0, 1, 0.84), h_pad=0.8, w_pad=1.0)
        fig.text(0.5, 1.0, r"Sensitivity: $\lambda_{\mathrm{unif}} = c\,\mathrm{tr}(X_1^\top X_1)/D$ vs "
                 r"$c\,\mathrm{tr}(X_2^\top X_2)/D$", ha="center", va="top", fontsize=12.5)
        h, l = axs[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.95),
                   fontsize=9, handlelength=2.2, columnspacing=1.4)
        save_both(fig, "fig13_five_task_cifar")


def main():
    d1, LU, names = compute()
    fig4b_u(LU, names)
    d2 = load_x2()
    S1 = summarize(d1, "c", C_LIST)
    S2 = summarize(d2, "c", C_LIST)
    pd.concat([S1.assign(scale="X1"), S2.assign(scale="X2")]).to_csv(os.path.join(OUT, "summary.csv"), index=False)
    figure(S1, S2)


if __name__ == "__main__":
    main()
