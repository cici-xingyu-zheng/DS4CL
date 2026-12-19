#!/usr/bin/env python3
"""
Figure + summary for the five-task linear CIFAR-100 matched-loss experiment
(scripts_linear_cifar/run_5task_cifar.py -> results/five_task_cifar/matched.csv).

Layout follows the five-task Gaussian figure (scripts_theory/
plot_5tasks_manuscript_lambda.py): rows = task-1 retention gap and average
past-task loss gap, x = after task mu = 2..5, novelty and residual, zero line.
Main figure: 2 x 2, columns = weaker / stronger uniform-reference constraint
(lambda_unif = 10 and 50 tr(X2^T X2)/D, configs plot_reference_ratios_log10).
Points: mean over sequences of the per-sequence paired gap (uniform minus
method, interpolated matched values = the Fig. 8 protocol). Error bars: 95%
paired t-interval of that mean (t_{0.975, n-1}, sd ddof = 1); n = matched
sequences at that point (unmatched sequences are excluded, never extrapolated).

Pairs whose stage-2 uniform reference lies outside Fig. 4b's reliable range
u in [0.15, 0.6] (results/five_task_cifar/settings_u.csv) are KEPT in the plotted
means and flagged; summary.csv also gives the in-range-only means. Unmatched
comparisons (target outside the candidate branch) are excluded and listed.

Writes figs_all/5tasks_cifar_matched{,_all}.{pdf,png} + _caption.tex,
results/five_task_cifar/summary.csv, match_diagnostics.csv and
main_figure_summary.txt.

Usage (repo root):  python scripts_linear_cifar/plot_5task_cifar.py
"""

import json
import os
import sys

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from scipy import stats

from src.plot_utils import COLORS
from reweight_common import save_both

RES = os.path.join(_REPO, "results", "five_task_cifar")
CFG = json.load(open(os.path.join(_REPO, "configs", "five_task_cifar.json")))
METH = (("nov", "novelty", "Novelty"), ("res", "residual", "Residual"))
ROWS = (("gap_task1", "Task-1\nretention gap\n" r"($\times 10^{-3}$)"),
        ("gap_avgpast", "Average past-task\nloss gap\n" r"($\times 10^{-3}$)"))
YSCALE = 1e3
MS, LW, ELW = 4.5, 1.6, 2.2
STYLE = {"font.size": 10, "axes.labelsize": 10.5, "axes.titlesize": 10.5,
         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 10.5,
         "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
         "xtick.major.size": 3.0, "ytick.major.size": 3.0,
         "axes.spines.top": False, "axes.spines.right": False,
         "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
         "mathtext.fontset": "dejavusans"}
SETTINGS_U = os.path.join(RES, "settings_u.csv")     # from scripts_linear_cifar/plot_5task_cifar_settings.py


RND = 6                                              # ref_log10 keys rounded for lookups
WIN = (0.15, 0.6)


def load_u():
    U = pd.read_csv(SETTINGS_U)
    U["ref_log10"] = U.ratio_log10.round(RND)
    return U


def u_stats(rl, col="u"):
    """median, min, max over the 50 pairs at this setting (u or pct_reduction)."""
    U = load_u()
    g = U[U.ref_log10 == round(rl, RND)][col]
    return g.median(), g.min(), g.max()


def c_val(rl):
    return 10.0 ** rl * CFG["lambda_ref_multiplier"]


def c_str(rl):
    c = c_val(rl)
    return "%d" % round(c) if abs(c - round(c)) < 1e-6 else "%.1f" % c


def lam_tex(rl):
    """absolute lambda as a multiple of tr(X_2^T X_2)/D (= ratio * 1e-2)."""
    return r"$\lambda_{\mathrm{unif}} = " + c_str(rl) + r"\,\mathrm{tr}(X_2^\top X_2)/D$"


def ci(x):
    x = np.asarray(x, float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, 0
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return x.mean(), h, n


def summarize(d):
    out = []
    for rl in REFS_ALL:
        for meth, _, _ in METH:
            for st in range(2, CFG["n_tasks"] + 1):
                a_ = d[(d.ref_log10 == rl) & (d.method == meth) & (d.stage == st)]
                g = a_[a_.status == "matched"]
                gi = g[g.in_window]
                for col in ("gap_task1", "gap_avgpast"):
                    a, h, n = ci(g[col])
                    ai, hi_, ni = ci(gi[col])
                    ad, hd, _ = ci(g[col + "_direct"])
                    ar, hr, _ = ci(g[col + "_rel"])
                    out.append(dict(ref_log10=rl, c_tr_over_D=c_val(rl), method=meth, stage=st,
                                    metric=col, n=n, n_unmatched=int((a_.status != "matched").sum()),
                                    n_outside_u_range=int((~g.in_window).sum()),
                                    mean=a, ci95_half=h, lo=a - h, hi=a + h,
                                    n_positive=int((g[col] > 0).sum()),
                                    n_in_range=ni, mean_in_range=ai, ci95_half_in_range=hi_,
                                    mean_direct=ad, ci95_half_direct=hd,
                                    mean_rel=ar, ci95_half_rel=hr,
                                    match_err_med=float(np.median(np.abs(g.match_rel_err))),
                                    match_err_max=float(np.max(np.abs(g.match_rel_err)))))
    return pd.DataFrame(out)


def diagnostics(d):
    out = []
    for rl in REFS_ALL:
        for meth, _, _ in METH:
            for st in range(2, CFG["n_tasks"] + 1):
                a_ = d[(d.ref_log10 == rl) & (d.method == meth) & (d.stage == st)]
                g = a_[a_.status == "matched"]
                e = np.abs(g.match_rel_err)
                dv = np.abs(np.r_[g.gap_task1 - g.gap_task1_direct, g.gap_avgpast - g.gap_avgpast_direct])
                out.append(dict(ref_log10=rl, c_tr_over_D=c_val(rl), method=meth, stage=st,
                                n_matched=len(g), n_unmatched=len(a_) - len(g),
                                unmatched_seqs=";".join(a_[a_.status != "matched"].seq + ":" +
                                                        a_[a_.status != "matched"].status),
                                rel_err_median=float(np.median(e)), rel_err_p95=float(np.percentile(e, 95)),
                                rel_err_max=float(e.max()), gap_dev_max=float(dv.max()),
                                skipped_nodes=int((g.skipped_nodes > 0).sum()),
                                unif_off_branch=int((~a_.unif_on_branch.astype(bool)).sum())))
    return pd.DataFrame(out)


def col_title(rl, k, nref):
    if nref == 2:
        return "Weaker constraint" if k == 0 else "Stronger constraint"
    m, lo, hi = u_stats(rl)
    return lam_tex(rl) + "\n" + r"$u = %.2f$ [%.2f, %.2f]" % (m, lo, hi)


def figure(S, refs, stem):
    st = np.arange(2, CFG["n_tasks"] + 1)
    w = 2.75 if len(refs) == 2 else 2.35
    with plt.style.context("default"), plt.rc_context(STYLE):   # white, no grid (Fig. 8 style)
        fig, axs = plt.subplots(2, len(refs), figsize=(w * len(refs) + 0.9, 4.7),
                                sharex=True, sharey="row", squeeze=False)
        for c, rl in enumerate(refs):
            for r, (col, _) in enumerate(ROWS):
                ax = axs[r, c]
                ax.axhline(0, color="0.75", lw=0.7, zorder=1)
                for meth, key, lab in METH:
                    g = S[(S.ref_log10 == rl) & (S.method == meth) & (S.metric == col)].sort_values("stage")
                    m, h = YSCALE * g["mean"].to_numpy(), YSCALE * g["ci95_half"].to_numpy()
                    ax.plot(st, m, ":", color=COLORS[key], lw=LW, marker="o", ms=MS,
                            mfc=COLORS[key], mec=COLORS[key], label=lab, zorder=2)
                    ax.errorbar(st, m, yerr=h, fmt="none", ecolor=COLORS[key], elinewidth=ELW,
                                capsize=0, zorder=3)
                ax.set_xticks(st)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            axs[0, c].set_title(col_title(rl, c, len(refs)), pad=4)
            axs[1, c].set_xlabel(r"After task $\mu$")
            if len(refs) == 2:                       # tick labels on every column
                for r in range(2):
                    axs[r, c].tick_params(labelleft=True)
        for r, (_, lab) in enumerate(ROWS):
            for c in (range(len(refs)) if len(refs) == 2 else [0]):
                axs[r, c].set_ylabel(lab)
        h, l = axs[0, 0].get_legend_handles_labels()
        two = len(refs) == 2
        fig.tight_layout(rect=(0, 0, 1, 0.89 if two else 0.93), h_pad=0.8, w_pad=1.0)
        if two:   # placed after tight_layout so it does not reserve extra space
            fig.text(0.5, 1.0, "Five-task CIFAR-100 (conflict regime): retention at matched loss",
                     ha="center", va="top", fontsize=13.5)
        fig.legend(h, l, loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.955 if two else 1.02),
                   handlelength=2.2, columnspacing=1.6)
        save_both(fig, stem)


def sci(x):
    e = int(np.floor(np.log10(x)))
    return r"%.1f \times 10^{%d}" % (x / 10.0 ** e, e)


def stage_diag_tex(d, refs):
    parts = []
    for st in range(2, CFG["n_tasks"] + 1):
        g = d[d.ref_log10.isin(refs) & (d.stage == st) & (d.status == "matched")]
        e = np.abs(g.match_rel_err)
        parts.append(r"$\mu = %d$: median $%s$, max $%s$" % (st, sci(float(np.median(e))), sci(float(e.max()))))
    return "; ".join(parts)


def in_range_unchanged(S, refs):
    """True if, for every plotted point, the all-pairs and in-range-only 95% CIs
    both exclude zero with the same sign."""
    g = S[S.ref_log10.isin(refs)]
    a = np.sign(g.lo) == np.sign(g.hi)
    b = (np.sign(g.mean_in_range - g.ci95_half_in_range) == np.sign(g.mean_in_range + g.ci95_half_in_range))
    c = np.sign(g["mean"]) == np.sign(g.mean_in_range)
    return bool((a & b & c).all())


def caption(S, D, d, refs, stem):
    nseq = d.seq.nunique()
    sub = d[d.ref_log10.isin(refs)]
    unm = sub[sub.status != "matched"]
    m = sub[sub.status == "matched"]
    dev = np.max(np.abs(np.r_[m.gap_task1 - m.gap_task1_direct, m.gap_avgpast - m.gap_avgpast_direct]))
    U = load_u()
    def cell(rl, meth, col, stg):
        g = S[(S.ref_log10 == rl) & (S.method == meth) & (S.metric == col) & (S.stage == stg)].iloc[0]
        return r"$%+.2f \pm %.2f$" % (YSCALE * g["mean"], YSCALE * g["ci95_half"])
    ns = S[S.ref_log10.isin(refs)].n
    nlab = r"$n = %d$" % ns.max()
    if ns.min() != ns.max():
        nlab += r" ($%d$ at %d points)" % (ns.min(), int((ns < ns.max()).sum()))
    two = len(refs) == 2
    def setting_txt(rl):
        um, ul, uh = u_stats(rl)
        pm, pl, ph = u_stats(rl, "pct_reduction")
        g = U[U.ref_log10 == rl]
        nin = int(g.in_window.sum())
        nb, na = int((g.u < WIN[0]).sum()), int((g.u > WIN[1]).sum())
        t = (lam_tex(rl) + r" ($%.0f\times$ the fixed $\lambda$ of Fig. 4c) gives $u = %.3f$ [%.3f, %.3f], "
             r"i.e.\ %.1f\%% [%.1f, %.1f] of the available task-2 loss reduction, with %d of 50 pairs in "
             r"$[0.15, 0.6]$" % (10.0 ** rl, um, ul, uh, pm, pl, ph, nin))
        if nb or na:
            t += r" (%s)" % ", ".join(x for x in (
                (r"%d below $u = 0.15$, min $u = %.3f$" % (nb, g.u.min())) if nb else "",
                (r"%d above $0.6$" % na) if na else "") if x)
        return t
    gl = [setting_txt(rl) for rl in refs]
    txt = (
        r"Five-task linear CIFAR-100: retention at matched current-task loss (stagewise matching), "
        r"the empirical counterpart of the five-task Gaussian figure in the conflict setting "
        r"(tasks 1--2 of 49 of the 50 sequences are estimated to be in the conflict regime, "
        r"$\hat\rho_b < \hat\rho_a/2$; later task pairs were not estimated). "
        r"Each of " + str(nseq) + r" sequences has five tasks of five disjoint CIFAR-100 fine classes "
        r"sharing one five-output linear head on frozen supervised ViT-B/16 features (ImageNet-21k pretrained, ImageNet-1k fine-tuned; the features of Fig. 4); tasks 1--2 are the "
        r"task pairs of the two-task experiment and tasks 3--5 are drawn from the remaining classes. "
        r"After a ridge fit on task 1, each task $\mu = 2,\dots,5$ is learned by the anchored weighted "
        r"ridge solve $\min_W \sum_i w_i \|W\phi(x_i) - y_i\|^2 + \lambda \|W - W_{\mu-1}\|_F^2$, with "
        r"$W_{\mu-1}$ the same method's preceding head and one constant $\lambda$ per trajectory across "
        r"tasks 2--5. Weights are uniform ($w_i = 1$) or proportional to the novelty score "
        r"$\|P_\perp \phi(x)\|^2/\|\phi(x)\|^2$ ($P_\perp$: complement of the top-20 PCA subspaces of all "
        r"earlier tasks) or the residual score $\|W_{\mu-1}\phi(x) - y\|^2/\|\phi(x)\|^2$, normalised to "
        r"mean 1. " +
        (r"Columns: weaker and stronger uniform-reference constraint, " if two else r"Columns: ") +
        ", ".join(lam_tex(rl) for rl in refs) +
        r", with $X_2$ the full task-2 training features of each sequence and no division by the sample "
        r"count (the normalisation of Fig. 4). To make these strengths interpretable we locate the uniform "
        r"reference on the original two-task trade-off using Fig. 4b's normalised task-2 test loss "
        r"$u = (\epsilon_2 - \epsilon_2^{\min})/(\epsilon_2^{\max} - \epsilon_2^{\min})$ ($u = 0$: best "
        r"uniform task-2 fit; $u = 1$: no learning on task 2), so that $100(1-u)$ is the percentage of the "
        r"available task-2 loss reduction achieved; $u$ and this percentage describe stage 2 only (median "
        r"[min, max] over the 50 task pairs). " + "; ".join(gl) + r". "
        r"Matched comparisons of pairs outside Fig. 4b's reliable range are valid (matching uses only the "
        r"five-task trajectories) and are kept in the means; " +
        (r"restricting to in-range pairs leaves the sign of every mean, and the exclusion of zero by every "
         r"interval, unchanged (numerical summary). " if in_range_unchanged(S, refs) else
         r"restricting to in-range pairs changes some intervals (numerical summary). ") +
        (r"$50\,\mathrm{tr}(X_2^\top X_2)/D$ lies between two candidate-grid values, so uniform is run "
         r"directly at that $\lambda$; the candidates for the scored methods are unchanged. "
         if any(not np.isclose((rl * 8) % 1, 0, atol=1e-6) and not np.isclose((rl * 8) % 1, 1, atol=1e-6)
                for rl in refs) else "") +
        r"Matching protocol: at each stage $\mu$, separately for each sequence, uniform's current-task "
        r"test loss $L_\mu(W_\mu)$ at the reference $\lambda$ is the target; each scored method's "
        r"constant-$\lambda$ trajectory is selected by linear interpolation between the two candidate "
        r"trajectories (57 values of $\lambda$, 8 per decade) that bracket the target on the monotone "
        r"branch of its current-task loss, and every loss term of that point uses the same weight. "
        r"Different stages may select different trajectories. Re-solving directly at the interpolated "
        r"$\lambda$ reproduces the target current-task loss to relative errors of " +
        stage_diag_tex(d, refs) +
        r", and changes individual gaps by at most $%.1f \times 10^{-3}$. " % (YSCALE * dev) +
        (r"Every comparison could be matched (no target outside the candidate loss range). " if len(unm) == 0 else
         r"%d sequence-stage comparisons could not be matched and are excluded (no extrapolation). " % len(unm)) +
        r"Top: task-1 retention gap $L_1^{\mathrm{unif}}(W_\mu) - L_1^{\mathrm{meth}}(W_\mu)$. Bottom: "
        r"average past-task loss gap with $\bar L_{<\mu} = \frac{1}{\mu-1}\sum_{i<\mu} L_i(W_\mu)$ (raw "
        r"losses). $L_i$ is the test mean-squared error over task $i$'s test images and the five outputs. "
        r"Gaps are uniform minus method, so positive values mean better retention. Points are means over "
        r"sequences of the paired gaps; error bars are 95\%% paired $t$-intervals of the mean, "
        r"$\bar g \pm t_{0.975,\,n-1}\, s_g/\sqrt{n}$, with %s sequences. " % nlab +
        r"At $\mu = 5$ the gaps ($\times 10^{-3}$, task 1 / average) are " +
        "; ".join(r"%s: novelty %s / %s, residual %s / %s" % (
            (r"$\lambda_{\mathrm{unif}} = %s$" % c_str(rl)), cell(rl, "nov", "gap_task1", 5),
            cell(rl, "nov", "gap_avgpast", 5), cell(rl, "res", "gap_task1", 5),
            cell(rl, "res", "gap_avgpast", 5)) for rl in refs) +
        r". Vertical axes are shared within each row and show gaps multiplied by $10^3$."
    )
    p = os.path.join(_REPO, "figs_all", stem + "_caption.tex")
    open(p, "w").write(txt + "\n")
    print(f"  wrote {p}")


def text_summary(S, D, d, refs):
    U = load_u()
    L = ["Five-task CIFAR-100 main figure: numerical summary",
         "(python scripts_linear_cifar/run_5task_cifar.py; plot_5task_cifar_settings.py; plot_5task_cifar.py)", "",
         "Settings: lambda_unif = c tr(X2^T X2)/D, X2 = full task-2 train features, no 1/N (Fig. 4 normalisation).",
         "u = Fig. 4b normalised task-2 test loss of the uniform reference at STAGE 2; 100(1-u) = % of the",
         "available task-2 loss reduction (task-1 head -> best uniform fit). Reliable range [0.15, 0.6].", ""]
    for rl in refs:
        g = U[U.ref_log10 == rl]
        L.append("c = %s (ratio %.0f x Fig. 4c lambda):" % (c_str(rl), 10.0 ** rl))
        L.append("  u        median %.3f  [min %.3f, max %.3f]" % (g.u.median(), g.u.min(), g.u.max()))
        L.append("  100(1-u) median %.1f%%  [min %.1f%%, max %.1f%%]" % (
            g.pct_reduction.median(), g.pct_reduction.min(), g.pct_reduction.max()))
        L.append("  pairs in [0.15, 0.6]: %d / 50; below: %d; above: %d" % (
            g.in_window.sum(), (g.u < WIN[0]).sum(), (g.u > WIN[1]).sum()))
        out = g[~g.in_window]
        if len(out):
            L.append("  outside (kept, flagged): " + ", ".join("%s u=%.3f" % (r.pair, r.u) for r in out.itertuples()))
        L.append("")
    L.append("Matching diagnostics (|L_mu(lambda*) - target| / target after direct re-solve):")
    L.append("  %-6s %-4s %-5s %-9s %-10s %-10s %-10s %-10s %s" % (
        "c", "meth", "stage", "matched", "median", "p95", "max", "gapdev", "unmatched"))
    for r in D[D.ref_log10.isin(refs)].itertuples():
        L.append("  %-6s %-4s %-5d %2d/50     %.2e   %.2e   %.2e   %.2e   %s" % (
            c_str(r.ref_log10), r.method, r.stage, r.n_matched, r.rel_err_median, r.rel_err_p95,
            r.rel_err_max, r.gap_dev_max, r.unmatched_seqs or "-"))
    unm = d[d.status != "matched"]
    L.append("  unmatched anywhere (all settings): " + (", ".join(
        "c=%s %s stage %d %s (%s)" % (c_str(r.ref_log10), r.method, r.stage, r.seq, r.status)
        for r in unm.itertuples()) or "none"))
    L.append("")
    L.append("Gaps x 1e-3: mean +- 95% CI, all matched pairs | in-range pairs only; n_pos = sequences with gap > 0")
    for rl in refs:
        for col in ("gap_task1", "gap_avgpast"):
            for meth, _, lab in METH:
                for r in S[(S.ref_log10 == rl) & (S.metric == col) & (S.method == meth)].itertuples():
                    L.append("  c=%-3s %-11s %-8s mu=%d  %+.2f +- %.2f (n=%d, n_pos=%d) | %+.2f +- %.2f (n=%d)" % (
                        c_str(rl), col, lab, r.stage, YSCALE * r.mean, YSCALE * r.ci95_half, r.n, r.n_positive,
                        YSCALE * r.mean_in_range, YSCALE * r.ci95_half_in_range, r.n_in_range))
    # within-sequence ordering
    L.append("")
    m = d[d.status == "matched"]
    for rl in refs:
        x = m[m.ref_log10 == rl].pivot_table(index=["seq", "stage"], columns="method", values="gap_task1")
        y = m[m.ref_log10 == rl].pivot_table(index=["seq", "stage"], columns="method", values="gap_avgpast")
        L.append("c=%s: novelty gap > residual gap within sequence: task-1 %d/%d, avg-past %d/%d" % (
            c_str(rl), int((x.nov > x.res).sum()), int(x.dropna().shape[0]),
            int((y.nov > y.res).sum()), int(y.dropna().shape[0])))
    p = os.path.join(RES, "main_figure_summary.txt")
    open(p, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"  wrote {p}")


REFS_ALL = [round(x, RND) for x in CFG["reference_ratios_log10"]]


def main():
    d = pd.read_csv(os.path.join(RES, "matched.csv"))
    d["ref_log10"] = d.ref_log10.round(RND)
    U = load_u()[["pair", "ref_log10", "u", "in_window"]].rename(columns={"pair": "seq"})
    d = d.merge(U, on=["seq", "ref_log10"], how="left")
    assert d.u.notna().all()
    S = summarize(d)
    S.to_csv(os.path.join(RES, "summary.csv"), index=False)
    D = diagnostics(d)
    D.to_csv(os.path.join(RES, "match_diagnostics.csv"), index=False)
    print(f"  wrote summary.csv, match_diagnostics.csv")
    main_refs = [round(x, RND) for x in CFG["plot_reference_ratios_log10"]]
    figure(S, main_refs, "5tasks_cifar_matched")
    caption(S, D, d, main_refs, "5tasks_cifar_matched")
    text_summary(S, D, d, main_refs)
    figure(S, REFS_ALL, "5tasks_cifar_matched_all")
    caption(S, D, d, REFS_ALL, "5tasks_cifar_matched_all")


if __name__ == "__main__":
    main()
