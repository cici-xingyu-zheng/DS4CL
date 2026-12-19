#!/usr/bin/env python3
"""
Stagewise matched-current-task-loss retention gaps (2 x 3) at the two
sensitivity constraints, labelled in the ORIGINAL MANUSCRIPT lambda convention.

Reads results/5tasks/{sequences.npz, meta.json} (run_5tasks.py) and reuses the
validated matching and interval code in plot_5tasks.py unchanged:
  - plot_5tasks.stagewise_gaps -> matched_gap: per sequence, the method's
    current-task loss L_t(W_t) along its constant-lambda sweep is linearly
    interpolated to uniform's value at the reference lambda; the SAME
    interpolation nodes and weights are applied to every loss term of that point
    (they depend only on the current-task losses).
Plotted per point: the mean of the 100 per-sequence paired gaps and, as an
asymmetric error bar at its actual endpoints, their empirical 2.5th-97.5th
percentile interval (np.nanpercentile, linear interpolation). This is the
spread across sequences, NOT a confidence interval for the mean.
No new simulations or solves.

Lambda convention. Internally the runs store the RESCALED value lam_s (uniform
p_s = 1/(1 + lam_s)); the solve uses lam_s / GAMMA. In the manuscript the
proximal penalty is lambda ||W - W_prev||_F^2 / N_y, so lambda = lam_s / GAMMA
(GAMMA = N_s / N_x = 0.002): lam_s = 0.1 -> 50, lam_s = 1.5 -> 750. Only the
labels are converted.

Writes figs_all/5tasks_matched_2row_lam{50,750}.{pdf,png} and
figs_all/5tasks_matched_2row_lam{...}_caption.tex. Existing figures untouched.

Usage (repo root):  python theory_scripts/plot_5tasks_manuscript_lambda.py [outdir]
"""

import json
import os
import sys
from fractions import Fraction

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import plot_5tasks as P                                  # noqa: E402

ROWS = (("task1", "Task-1\nretention gap"), ("avgraw", "Average past-task\nloss gap"))
LAB = {"nov": "Novelty", "res": "Residual"}
CTITLE = {"agree": "Agreement", "conflict": "Conflict", "switch": "Switching"}
YSCALE = 1e2          # plotted values are gaps x 10^2 on a linear axis
MS = 4.5              # marker diameter (points)
LW = 1.6              # curve line width (points)
ELW = 2.2             # error-bar line width (points)
FIGSIZE = (7.0, 4.0)  # inches: full text width of a two-column-free manuscript page
STYLE = {"font.size": 10, "axes.labelsize": 10.5, "axes.titlesize": 11,
         "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 10.5,
         "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
         "xtick.major.size": 3.0, "ytick.major.size": 3.0}
CI_TXT = os.path.join(P.RES, "manuscript_lambda_intervals.txt")
_CI_LINES = []
MS_LAMBDAS = (50, 750)  # manuscript lambdas to plot; each must be on the stored grid


def ms_lambda(lam_s, gamma):
    """manuscript lambda (float) and its LaTeX label."""
    lam = lam_s / gamma
    fr = Fraction(lam).limit_denominator(12)
    if abs(float(fr) - lam) > 1e-9 * lam:
        raise ValueError(lam)
    if fr.denominator == 1:
        return lam, "%d" % fr.numerator, "%d" % fr.numerator
    tex = r"%d/%d \approx %.2f" % (fr.numerator, fr.denominator, lam)
    return lam, tex, "%.2f" % lam


def pint(x):
    """mean and empirical 2.5 / 97.5 percentiles over realizations (axis 0)."""
    m, _ = P.mean_sem(x)
    lo, hi = np.nanpercentile(x, [2.5, 97.5], axis=0)
    return m, lo, hi


def draw(z, gaps, conds, st, sw):
    fig, axs = plt.subplots(2, 3, figsize=FIGSIZE, sharex=True, sharey="row")
    stats = []          # (cond, meth, which, mu, n, mean, p2.5, p97.5, n_pos) in plotted units
    for c, cond in enumerate(conds):
        for r, (which, _) in enumerate(ROWS):
            ax = axs[r, c]
            ax.axhline(0, color="0.75", lw=0.7, zorder=1)
            if cond == "switch":
                ax.axvline(sw - 0.5, color="0.35", ls="--", lw=1.0, zorder=1)
            for meth in ("nov", "res"):
                g = gaps[(cond, meth, which)]               # (100 realizations, T-1) paired gaps
                n = np.sum(np.isfinite(g), axis=0)
                m, lo, hi = pint(g)
                chk = pint(YSCALE * g)                      # scaling check: identical either way
                assert all(np.allclose(YSCALE * a, b) for a, b in zip((m, lo, hi), chk))
                m, lo, hi = YSCALE * m, YSCALE * lo, YSCALE * hi   # SAME factor for all three
                npos = np.sum(g > 0, axis=0)
                col = P.COL[meth]
                # filled markers; the percentile bars extend well beyond them
                ax.plot(st, m, ":", color=col, lw=LW, marker="o", ms=MS, mew=0.6,
                        mfc=col, mec=col, label=LAB[meth], zorder=2)
                ax.errorbar(st, m, yerr=np.vstack([m - lo, hi - m]), fmt="none", ecolor=col, elinewidth=ELW,
                            capsize=0, zorder=3)          # plain vertical line, no caps
                for k, mu in enumerate(st):
                    stats.append((cond, meth, which, int(mu), int(n[k]), m[k],
                                  lo[k], hi[k], int(npos[k])))
            ax.set_xticks(st)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10]))
            ax.grid(False)
        axs[0, c].set_title(CTITLE[cond], pad=3)
    for r, (_, lab) in enumerate(ROWS):
        axs[r, 0].set_ylabel(lab)
        axs[r, 0].text(0.0, 1.02, r"$\times 10^{-2}$", transform=axs[r, 0].transAxes,
                       fontsize=9, ha="left", va="bottom")
    axs[1, 1].set_xlabel(r"After task $\mu$")             # one shared x label, centred
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.2, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.94), h_pad=0.8, w_pad=0.8)
    return fig, axs, stats


def figure(z, j, gamma, lam_s, outdir):
    conds = list(z["conds"])
    T = z["L"].shape[-1]
    sw = int(z["switch_at"])
    st = np.arange(2, T + 1)
    gaps, report = P.stagewise_gaps(z, j)
    if report:
        raise RuntimeError(report)
    lam, tex, tag = ms_lambda(lam_s, gamma)
    stem = "5tasks_matched_2row_lam" + tag

    with plt.rc_context(STYLE):
        fig, axs, stats = draw(z, gaps, conds, st, sw)
    summary = report_pint(stats, stem, tex)
    P.save(fig, stem)
    write_caption(os.path.join(outdir, stem + "_caption.tex"), gaps, lam_s, tex, gamma, sw,
                  summary)
    return stem


def report_pint(rows, stem, tex):
    """print / record means and 2.5-97.5 percentile endpoints (plotted units, x1e2)."""
    out = ["== %s  (lambda = %s), units x1e-2; interval = empirical 2.5-97.5 pct ==" % (stem, tex),
           "%-8s %-4s %-7s mu  n   %9s %9s %9s %8s %8s %s" % (
               "cond", "meth", "metric", "mean", "p2.5", "p97.5", "m-p2.5", "p97.5-m", "n>0")]
    for (cond, meth, which, mu, n, m, lo, hi, npos) in rows:
        out.append("%-8s %-4s %-7s %d %4d %+9.4f %+9.4f %+9.4f %8.4f %8.4f %4d" % (
            cond, meth, which, mu, n, m, lo, hi, m - lo, hi - m, npos))
    n_all = sorted(set(r_[4] for r_ in rows))
    excl = sum(1 for r_ in rows if r_[6] > 0 or r_[7] < 0)
    out.append("n per point: %s; intervals excluding zero: %d / %d" % (n_all, excl, len(rows)))
    _CI_LINES.extend(out + [""])
    print("\n".join(out))
    return dict(n=n_all, excl=excl, n_pts=len(rows))


def fmt(x):
    m, lo, hi = pint(x)
    return r"$%+.2f$ [$%+.2f$, $%+.2f$]" % (YSCALE * m, YSCALE * lo, YSCALE * hi)


def write_caption(path, gaps, lam_s, tex, gamma, sw, summ):
    k4, k5 = sw - 2, sw - 1                               # column index of t = sw, sw + 1
    g = lambda meth, w, k: fmt(gaps[("switch", meth, w)][:, k])
    lam_s_tex = r"1/6" if abs(lam_s - 1 / 6) < 1e-12 else "%g" % lam_s
    txt = (
        r"Retention of earlier tasks at matched current-task loss (stagewise matching), with "
        r"uniform reweighting at the reference constraint $\lambda = " + tex + r"$. "
        r"Here $\lambda$ multiplies the proximal penalty $\lambda\,\|W - W_{\mu-1}\|_F^2 / N_y$ of the "
        r"per-task objective; in the internal parametrization of the simulation this is "
        r"$\gamma\lambda = " + lam_s_tex + r"$ with $\gamma = N_s/N_x = " + ("%g" % gamma) + r"$, "
        r"so that the uniform shared-block gain is $p_s = 1/(1+\gamma\lambda)$. "
        r"Columns: agreement ($\rho_b = 0.7$ for every task pair), conflict ($\rho_b = 0.1$), and "
        r"switching ($\rho_b = 0.7$ within tasks 1--3 and within tasks 4--5, $0.1$ between the two "
        r"groups); $\rho_a = 0.9$ for every pair. In the switching panels the dashed vertical line "
        r"at $\mu = 3.5$ marks the switch between task groups, before task 4. "
        r"Top row: task-1 retention gap $L_1^{\mathrm{unif}}(W_\mu) - L_1^{\mathrm{meth}}(W_\mu)$, "
        r"with $L_i(W) = \|W A_i - B_i\|_F^2 / N_y$. "
        r"Bottom row: average past-task loss gap "
        r"$\bar L_{<\mu}^{\mathrm{unif}} - \bar L_{<\mu}^{\mathrm{meth}}$, where "
        r"$\bar L_{<\mu} = \frac{1}{\mu-1}\sum_{i<\mu} L_i(W_\mu)$ is the raw average loss on earlier "
        r"tasks, without subtracting each task's loss immediately after it was learned. "
        r"Both gaps are uniform minus method, so positive values mean the method (novelty or "
        r"residual reweighting) retains earlier tasks better. At $\mu = 2$ the two rows coincide "
        r"because the only past task is task 1 and $L_1(W_1) = 0$. "
        r"Matching protocol: uniform uses the reference $\lambda$ at every stage, and each method runs "
        r"one constant $\lambda$ throughout a trajectory. At each stage $\mu$, separately for each "
        r"realization, the method's constant-$\lambda$ trajectory is selected by linear interpolation "
        r"along a dense $\lambda$ sweep so that its current-task loss $L_\mu(W_\mu)$ equals uniform's; "
        r"every loss term of that point uses the same interpolation nodes and weights. Different "
        r"stages may therefore select different constant-$\lambda$ trajectories, so the points of "
        r"one curve need not come from a single run. "
        r"Filled markers show the mean over the 100 realizations (dotted lines are guides to the eye); error "
        r"bars, in the colour of each curve, span the empirical 2.5th--97.5th percentiles of the "
        r"100 per-realization paired gaps (uniform minus method within the same realization, not "
        r"separate intervals for each method), drawn at their actual endpoints and therefore not "
        r"necessarily symmetric about the mean. They describe the spread of the gap across "
        r"realizations, not the uncertainty of the mean. "
        + (r"The interval excludes zero at %d of the %d plotted points. " % (summ["excl"], summ["n_pts"])) +
        r"Vertical axes are shared within each row and show gaps multiplied by $10^2$. "
        r"In the switching condition at $\mu = 4$ the gaps ($\times 10^{2}$; mean [2.5th, 97.5th percentile]) are "
        r"novelty " + g("nov", "task1", k4) + r" (task 1) and " + g("nov", "avgraw", k4) +
        r" (raw), residual " + g("res", "task1", k4) + r" and " + g("res", "avgraw", k4) +
        r"; at $\mu = 5$, novelty " + g("nov", "task1", k5) + r" and " + g("nov", "avgraw", k5) +
        r", residual " + g("res", "task1", k5) + r" and " + g("res", "avgraw", k5) + r"."
    )
    with open(path, "w") as fh:
        fh.write(txt + "\n")
    print(f"  wrote {path}")


def main():
    if len(sys.argv) > 1:
        P.OUTDIR = sys.argv[1]
    z = dict(np.load(os.path.join(P.RES, "sequences.npz")))
    with open(os.path.join(P.RES, "meta.json")) as fh:
        meta = json.load(fh)
    z["switch_at"] = meta["config"]["switch_at_task"]
    gamma = float(meta["GAMMA"])
    for lam_ms in MS_LAMBDAS:
        lam_s = lam_ms * gamma                              # stored (rescaled) value
        j = int(np.argmin(np.abs(z["lams"] - lam_s)))
        if abs(z["lams"][j] - lam_s) > 1e-12 * lam_s:
            raise ValueError("lambda %g not on the stored grid" % lam_s)
        figure(z, j, gamma, float(z["lams"][j]), P.OUTDIR)
    with open(CI_TXT, "w") as fh:
        fh.write("\n".join(_CI_LINES))
    print(f"  wrote {CI_TXT}")


if __name__ == "__main__":
    main()
