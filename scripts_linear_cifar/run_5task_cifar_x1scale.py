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

Fig. 4b's u at stage 2 uses the same endpoints as plot_5task_cifar_settings.py
(uniform monotone branch of results/reweight/lambda_sweep.csv).

Outputs (the X2-based results are only read, never written):
    results/five_task_cifar_x1scale/matched.csv, unif_ref.npz, settings_u.csv,
        summary.csv, comparison.txt
    figs_all/5tasks_cifar_matched_x1scale.{pdf,png} + _caption.tex

Usage (repo root):  python scripts_linear_cifar/run_5task_cifar_x1scale.py      (~1-2 min)
"""

import csv
import json
import os
import sys
import time

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(_REPO)

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

import run_5task_cifar as R
import plot_5task_cifar as P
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
                    mean, h, n = P.ci(g[col])
                    out.append(dict(setting=kv, method=meth, stage=st, metric=col, n=n,
                                    n_unmatched=int((a.status != "matched").sum()),
                                    mean=mean, ci95_half=h, lo=mean - h, hi=mean + h,
                                    n_positive=int((g[col] > 0).sum()),
                                    mean_direct=P.ci(g[col + "_direct"])[0],
                                    err_med=float(np.median(e)), err_max=float(e.max()),
                                    gapdev_max=float(np.max(np.abs(g[col] - g[col + "_direct"])))))
    return pd.DataFrame(out)


def load_x2():
    d = pd.read_csv(os.path.join(SRC, "matched.csv"))
    d["ref_log10"] = d.ref_log10.round(6)
    d = d[d.ref_log10.isin(list(X2_REFS.values()))].copy()
    d["c"] = d.ref_log10.map({v: k for k, v in X2_REFS.items()})
    U = pd.read_csv(os.path.join(SRC, "settings_u.csv"))
    U["ref_log10"] = U.ratio_log10.round(6)
    U = U[U.ref_log10.isin(list(X2_REFS.values()))].copy()
    U["c"] = U.ref_log10.map({v: k for k, v in X2_REFS.items()})
    return d, U


def write_summary(d1, U1, S1, d2, U2, S2):
    L = ["Sensitivity check: uniform-reference lambda scaled by tr(X1^T X1)/D instead of tr(X2^T X2)/D",
         "(python scripts_linear_cifar/run_5task_cifar_x1scale.py). Candidates, matching, task-1 fit unchanged.", ""]
    sc = d1.drop_duplicates("seq")
    r = sc.lam_ratio_x1_over_x2
    L.append("1. lambda ratio X1-scaled / X2-scaled = tr(X1^T X1) / tr(X2^T X2), same for c = 10 and 50:")
    L.append("   median %.3f, range [%.3f, %.3f]; X1 larger in %d / 50 sequences; |log10 ratio| <= %.3f"
             % (r.median(), r.min(), r.max(), int((r > 1).sum()), np.abs(np.log10(r)).max()))
    L.append("")
    L.append("2. Stage-2 Fig. 4b u and 100(1-u) (% of available task-2 loss reduction), reliable range [0.15, 0.6]:")
    for c in C_LIST:
        for lab, U in (("X2", U2), ("X1", U1)):
            g = U[U.c == c]
            L.append("   c=%-3g %s: u %.3f [%.3f, %.3f]   100(1-u) %.1f%% [%.1f, %.1f]   outside: %d (below %d, above %d)"
                     % (c, lab, g.u.median(), g.u.min(), g.u.max(), g.pct_reduction.median(),
                        g.pct_reduction.min(), g.pct_reduction.max(), int((~g.in_window).sum()),
                        int((g.u < WIN[0]).sum()), int((g.u > WIN[1]).sum())))
        out = U1[(U1.c == c) & ~U1.in_window]
        if len(out):
            L.append("        X1 outside: " + ", ".join("%s u=%.3f" % (q.pair, q.u) for q in out.itertuples()))
    L.append("")
    L.append("3. Gaps x 1e-3, mean +- 95% paired t CI (n): X2-scaled | X1-scaled")
    for c in C_LIST:
        for col in ("gap_task1", "gap_avgpast"):
            for meth in ("nov", "res"):
                for st in range(2, T + 1):
                    a = S2[(S2.setting == c) & (S2.method == meth) & (S2.metric == col) & (S2.stage == st)].iloc[0]
                    b = S1[(S1.setting == c) & (S1.method == meth) & (S1.metric == col) & (S1.stage == st)].iloc[0]
                    L.append("   c=%-3g %-11s %-3s mu=%d  %+.2f +- %.2f (%d) | %+.2f +- %.2f (%d)" % (
                        c, col, meth, st, YS * a["mean"], YS * a.ci95_half, a.n, YS * b["mean"], YS * b.ci95_half, b.n))
    L.append("")
    L.append("4. Matching coverage and accuracy (direct re-solve |L_mu(lambda*) - target| / target):")
    for lab, d in (("X2", d2), ("X1", d1)):
        for c in C_LIST:
            g = d[d.c == c]
            m = g[g.status == "matched"]
            e = np.abs(m.match_rel_err)
            dv = np.abs(np.r_[m.gap_task1 - m.gap_task1_direct, m.gap_avgpast - m.gap_avgpast_direct])
            L.append("   %s c=%-3g matched %d/%d; rel err median %.1e, max %.1e; max gap change %.2fe-3; "
                     "uniform off own branch %d" % (lab, c, len(m), len(g), np.median(e), e.max(), YS * dv.max(),
                                                    int((~g.unif_on_branch.astype(bool)).sum())))
            for st in range(2, T + 1):
                es = np.abs(m[m.stage == st].match_rel_err)
                L.append("        stage %d: median %.1e, max %.1e" % (st, np.median(es), es.max()))
        um = d[d.status != "matched"]
        L.append("   %s unmatched: %s" % (lab, ", ".join("c=%g %s stage %d %s (%s)" % (
            q.c, q.method, q.stage, q.seq, q.status) for q in um.itertuples()) or "none"))
    L.append("")
    flips, zero = [], []
    for c in C_LIST:
        for q in S1[S1.setting == c].itertuples():
            a = S2[(S2.setting == c) & (S2.method == q.method) & (S2.metric == q.metric) & (S2.stage == q.stage)].iloc[0]
            if np.sign(a["mean"]) != np.sign(q.mean):
                flips.append("c=%g %s %s mu=%d" % (c, q.method, q.metric, q.stage))
            if q.lo <= 0 <= q.hi:
                zero.append("c=%g %s %s mu=%d" % (c, q.method, q.metric, q.stage))
    L.append("5. Sign changes (X1 vs X2): " + (", ".join(flips) or "none"))
    L.append("   X1-scaled CIs including zero: " + (", ".join(zero) or "none"))
    L.append("   largest |mean change| x 1e-3: %.2f" % max(
        YS * abs(q.mean - S2[(S2.setting == q.setting) & (S2.method == q.method) & (S2.metric == q.metric)
                             & (S2.stage == q.stage)].iloc[0]["mean"]) for q in S1.itertuples()))
    txt = "\n".join(L) + "\n"
    open(os.path.join(OUT, "comparison.txt"), "w").write(txt)
    print(txt)
    return flips, zero


# ---------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------
def figure(S1, S2):
    st = np.arange(2, T + 1)
    dx = 0.09
    with plt.style.context("default"), plt.rc_context(P.STYLE):
        fig, axs = plt.subplots(2, 2, figsize=(6.4, 4.7), sharex=True, sharey="row")
        for ci_, c in enumerate(C_LIST):
            for r, (col, lab) in enumerate(P.ROWS):
                ax = axs[r, ci_]
                ax.axhline(0, color="0.75", lw=0.7, zorder=1)
                for meth, key, mlab in P.METH:
                    for S, off, filled, ls, tag in ((S1, -dx, True, ":", r"$X_1$-scaled"),
                                                    (S2, +dx, False, "none", r"$X_2$-scaled (main)")):
                        g = S[(S.setting == c) & (S.method == meth) & (S.metric == col)].sort_values("stage")
                        m, h = YS * g["mean"].to_numpy(), YS * g["ci95_half"].to_numpy()
                        ax.plot(st + off, m, linestyle=ls, color=COLORS[key], lw=P.LW, marker="o", ms=P.MS,
                                mfc=COLORS[key] if filled else "white", mec=COLORS[key], mew=1.2,
                                label=f"{mlab}, {tag}", zorder=3 if filled else 2)
                        ax.errorbar(st + off, m, yerr=h, fmt="none", ecolor=COLORS[key],
                                    elinewidth=P.ELW if filled else 1.2, alpha=1 if filled else 0.6,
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
        save_both(fig, "5tasks_cifar_matched_x1scale")


def caption(d1, U1, S1, U2, flips, zero):
    r = d1.drop_duplicates("seq").lam_ratio_x1_over_x2
    m = d1[d1.status == "matched"]
    e = np.abs(m.match_rel_err)
    un = d1[d1.status != "matched"]
    parts = []
    for c in C_LIST:
        g1, g2 = U1[U1.c == c], U2[U2.c == c]
        parts.append(r"$c = %g$: $u = %.3f$ [%.3f, %.3f] ($X_1$) vs $%.3f$ [%.3f, %.3f] ($X_2$), i.e.\ %.1f\%% vs "
                     r"%.1f\%% of the available task-2 loss reduction; %d vs %d of 50 pairs outside $[0.15, 0.6]$"
                     % (c, g1.u.median(), g1.u.min(), g1.u.max(), g2.u.median(), g2.u.min(), g2.u.max(),
                        g1.pct_reduction.median(), g2.pct_reduction.median(),
                        int((~g1.in_window).sum()), int((~g2.in_window).sum())))
    txt = (
        r"Sensitivity of the five-task linear CIFAR-100 result to the regularization scale. Filled markers, "
        r"dotted lines: uniform reference $\lambda_{\mathrm{unif}} = c\,\mathrm{tr}(X_1^\top X_1)/D$, computed "
        r"once from each sequence's full task-1 training set and held fixed for tasks 2--5; open markers: the "
        r"main experiment, $c\,\mathrm{tr}(X_2^\top X_2)/D$. Everything else is unchanged (task-1 fit, scores, "
        r"the 57 scored-method candidate trajectories, stagewise matching of the current-task test loss on "
        r"each method's monotone branch without extrapolation). The two scales differ by "
        r"$\mathrm{tr}(X_1^\top X_1)/\mathrm{tr}(X_2^\top X_2)$ = %.2f (median; range %.2f--%.2f) across "
        r"the 50 sequences. Stage-2 position on Fig. 4b: " % (r.median(), r.min(), r.max()) +
        "; ".join(parts) + r". " +
        (r"All %d comparisons were matched; " % len(d1) if len(un) == 0 else
         r"%d of %d comparisons could not be matched and are excluded (listed in the summary); " % (len(un), len(d1))) +
        r"the direct re-solve at the interpolated $\lambda$ reproduces the target to a median relative error "
        r"of $%s$ (max $%s$). " % (P.sci(np.median(e)), P.sci(e.max())) +
        (r"No mean changes sign relative to the $X_2$-scaled result, " if not flips else
         r"Means changing sign: %s; " % ", ".join(flips)) +
        (r"and every 95\% interval excludes zero. " if not zero else
         r"95\%% intervals including zero: %s. " % ", ".join(zero)) +
        r"Gaps are uniform minus method in test MSE ($\times 10^{-3}$); error bars are 95\% paired "
        r"$t$-intervals over sequences; markers are offset horizontally for legibility."
    )
    p = os.path.join("figs_all", "5tasks_cifar_matched_x1scale_caption.tex")
    open(p, "w").write(txt + "\n")
    print("  wrote", p)


def main():
    d1, LU, names = compute()
    U1 = fig4b_u(LU, names)
    d2, U2 = load_x2()
    S1 = summarize(d1, "c", C_LIST)
    S2 = summarize(d2, "c", C_LIST)
    pd.concat([S1.assign(scale="X1"), S2.assign(scale="X2")]).to_csv(os.path.join(OUT, "summary.csv"), index=False)
    flips, zero = write_summary(d1, U1, S1, d2, U2, S2)
    figure(S1, S2)
    caption(d1, U1, S1, U2, flips, zero)


if __name__ == "__main__":
    main()
