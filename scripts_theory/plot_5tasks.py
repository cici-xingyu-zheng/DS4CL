#!/usr/bin/env python3
"""
Figures for the five-task reweighting simulation (run_5tasks.py first).

Reads results/5tasks/{sequences,calibration}.npz and writes figs_all/5tasks_*
(working copies only; not paper panels). No numerics beyond averaging and the
matched-loss interpolation of the supporting lambda sweep.

    5tasks_calibration      two-task matched gap vs uniform-reference lambda
    5tasks_similarity       generating feature / readout similarity matrices
    5tasks_main             fixed lambda: task-1 forgetting, avg past forgetting,
                            current-task loss (post solid, pre dotted)
    5tasks_main_diff        same, paired difference method - uniform (+ raw avg past)
    5tasks_matched          supporting sweep: retention gap at matched current-task loss
    5tasks_tradeoff         final stage: task-1 / avg past loss vs task-5 loss over lambda
    5tasks_switch_pertask   switching condition: L_i(W_t) for each past task i
    5tasks_scores           score traces: shared-block fraction of tr(M), tr(M)
    *_lam0.167 / *_lam1.5   sensitivity copies of main_diff and matched

Usage (repo root):  python scripts_theory/plot_5tasks.py [outdir]
"""

import json
import os
import sys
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
OUTDIR = os.path.join(_REPO, "figs_all")

COL = {"unif": "#7F7F7F", "nov": "#0072B2", "res": "#D55E00"}
LAB = {"unif": "uniform", "nov": "novelty (all earlier tasks)", "res": "residual"}
CTITLE = {"agree": "Consistent agreement", "conflict": "Consistent conflict",
          "switch": "Switching (tasks 1-3 | 4-5)"}


def save(fig, name):
    os.makedirs(OUTDIR, exist_ok=True)
    for ext in ("png", "pdf"):
        p = os.path.join(OUTDIR, f"{name}.{ext}")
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


def band(ax, x, y, col, ls="-", label=None, marker="o", lw=1.6, ci=False):
    """mean with a +/- s.e.m. band, or a 95% paired t-interval if ci=True
    (y is then a per-sequence paired difference)."""
    m, e = mean_sem(y)
    if ci:
        e = T95 * e
    ax.plot(x, m, ls, color=col, label=label, marker=marker, ms=3.2, lw=lw)
    ax.fill_between(x, m - e, m + e, color=col, alpha=0.22, lw=0)


def mark_switch(ax, cond, sw):
    if cond == "switch":
        ax.axvline(sw - 0.5, color="k", ls="--", lw=0.8, alpha=0.6)


# ---------------------------------------------------------------------
# metrics from the L tensor: L[seed, lam, t, i] = L_i(W_{t+1}) for one cond/method
# ---------------------------------------------------------------------
def task1_forgetting(L):            # (seed, ..., T) t = 1..T
    return L[..., :, 0] - L[..., :1, 0]


def avg_past(L, kind):
    """kind = 'forget' (baseline L_i(W_i)) or 'raw'. Returns (..., T-1) for t = 2..T."""
    T = L.shape[-1]
    out = []
    for t in range(1, T):
        v = [L[..., t, i] - (L[..., i, i] if kind == "forget" else 0) for i in range(t)]
        out.append(np.mean(v, axis=0))
    return np.stack(out, -1)


def current(L):
    T = L.shape[-1]
    return np.stack([L[..., t, t] for t in range(T)], -1)


def pre(L):
    T = L.shape[-1]
    return np.stack([L[..., t - 1, t] for t in range(1, T)], -1)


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


# ---------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------
def fig_calibration(cal, lam_main):
    lams = cal["lams"]
    fig, ax = plt.subplots(figsize=(4.2, 3.2))
    sty = {"agree": "-", "conflict": "--"}
    for reg in ("agree", "conflict"):
        gaps, th = cal[f"{reg}_gaps"], cal[f"{reg}_theory_gap"]
        for j, sc in enumerate(("nov", "res")):
            ax.plot(lams, 1e2 * th[j], sty[reg], color=COL[sc], lw=1.4,
                    label=f"{'novelty' if sc == 'nov' else 'residual'}, {reg}")
            m, e = mean_sem(gaps[:, j])
            sl = slice(8, None, 16)
            ax.errorbar(lams[sl], 1e2 * m[sl], yerr=1e2 * e[sl], fmt="o", ms=3,
                        mfc="white", mec=COL[sc], ecolor=COL[sc], lw=0, elinewidth=0.8)
    ax.axhline(0, color="k", lw=0.6)
    ax.axvline(lam_main, color="0.3", ls=":", lw=1.0)
    ax.text(0.02, 0.97, rf"dotted: $\lambda={lam_main:g}$ ($p_s=2/3$)",
            transform=ax.transAxes, va="top", fontsize=7.5, color="0.3")
    ax.set_xscale("log")
    ax.set_xlim(1e-2, 1e2)
    ax.set_xlabel(r"uniform-reference constraint $\lambda$  (uniform $p_s=1/(1+\lambda)$)")
    ax.set_ylabel(r"two-task retention gap $G\times10^2$")
    ax.set_title("Two-task calibration (Fig. 2 setup, exact $C$)", fontsize=9.5)
    h = ax.get_legend_handles_labels()
    h[0].append(plt.Line2D([], [], color="k", marker="o", mfc="white", lw=0, ms=3))
    h[1].append("exact finite-dim. (32 seeds)")
    ax.legend(*h, frameon=False, fontsize=7, loc="upper right")
    save(fig, "5tasks_calibration")


def fig_similarity(z):
    mats = [("features (shared block)\nall conditions", z["gen_feature_shared"])]
    mats += [(f"readouts\n{CTITLE[c].lower()}", z["gen_readout_" + c]) for c in z["conds"]]
    fig, axs = plt.subplots(1, 4, figsize=(10.4, 2.8))
    T = mats[0][1].shape[0]
    for ax, (ttl, m) in zip(axs, mats):
        im = ax.imshow(m, vmin=0, vmax=1, cmap="Greys")
        for i in range(T):
            for j in range(T):
                ax.text(j, i, f"{m[i, j]:.1f}", ha="center", va="center", fontsize=7,
                        color="w" if m[i, j] > 0.55 else "k")
        ax.set_xticks(range(T), [str(t + 1) for t in range(T)])
        ax.set_yticks(range(T), [str(t + 1) for t in range(T)])
        ax.set_xlabel("task")
        ax.set_title(ttl, fontsize=8.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[0].set_ylabel("task")
    cb = fig.colorbar(im, ax=axs, fraction=0.015, pad=0.01)
    cb.set_label("generating correlation", fontsize=8)
    save(fig, "5tasks_similarity")


def fig_main(z, il, suffix=""):
    L, conds, meths = z["L"], list(z["conds"]), list(z["methods"])
    T = L.shape[-1]
    sw = int(z["switch_at"])
    st = np.arange(1, T + 1)
    fig, axs = plt.subplots(3, 3, figsize=(10.0, 7.6), sharex=True)
    for c, cond in enumerate(conds):
        for m, meth in enumerate(meths):
            Lm = L[c, :, m, il]
            band(axs[0, c], st[1:], task1_forgetting(Lm)[:, 1:], COL[meth], label=LAB[meth])
            band(axs[1, c], st[1:], avg_past(Lm, "forget"), COL[meth])
            band(axs[2, c], st[1:], current(Lm)[:, 1:], COL[meth])
            band(axs[2, c], st[1:], pre(Lm), COL[meth], ls=":", marker="", lw=1.1)
        axs[0, c].set_title(CTITLE[cond])
        for r in range(3):
            mark_switch(axs[r, c], cond, sw)
            axs[r, c].set_xticks(st[1:])
        axs[2, c].set_xlabel("after task $t$")
        axs[2, c].set_yscale("log")
    axs[0, 0].set_ylabel(r"task-1 forgetting $F_1(t)$")
    axs[1, 0].set_ylabel(r"avg past forgetting $\bar F_{<t}(t)$")
    axs[2, 0].set_ylabel(r"current-task loss $L_t$ (log)")
    hnd = [plt.Line2D([], [], color=COL[m], label=LAB[m]) for m in meths]
    hnd += [plt.Line2D([], [], color="k", label=r"after training $L_t(W_t)$"),
            plt.Line2D([], [], color="k", ls=":", label=r"before training $L_t(W_{t-1})$")]
    fig.legend(handles=hnd, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.01))
    fig.suptitle(rf"Five tasks, fixed common constraint $\lambda={z['lams'][il]:.3g}$ "
                 rf"(mean $\pm$ sem, {L.shape[1]} paired sequences)", y=0.995)
    fig.tight_layout(rect=(0, 0.04, 1, 0.98))
    save(fig, "5tasks_main" + suffix)


def fig_main_diff(z, il, suffix=""):
    L, conds, meths = z["L"], list(z["conds"]), list(z["methods"])
    T = L.shape[-1]
    sw = int(z["switch_at"])
    st = np.arange(2, T + 1)
    rows = [("task-1 loss = forgetting\n" r"$\Delta L_1(W_t)$", lambda X: task1_forgetting(X)[:, 1:]),
            ("avg past RAW loss\n" r"$\Delta \bar L_{<t}(t)$", lambda X: avg_past(X, "raw")),
            ("avg past FORGETTING\n" r"$\Delta \bar F_{<t}(t)$", lambda X: avg_past(X, "forget")),
            ("current-task loss\n" r"$\Delta L_t(W_t)$", lambda X: current(X)[:, 1:])]
    fig, axs = plt.subplots(len(rows), 3, figsize=(10.0, 9.0), sharex=True)
    for c, cond in enumerate(conds):
        base = L[c, :, 0, il]
        for r, (_, f) in enumerate(rows):
            for meth in ("nov", "res"):
                m = meths.index(meth)
                band(axs[r, c], st, 1e2 * (f(L[c, :, m, il]) - f(base)), COL[meth],
                     label=LAB[meth], ci=True)
            axs[r, c].axhline(0, color="k", lw=0.6)
            mark_switch(axs[r, c], cond, sw)
            axs[r, c].set_xticks(st)
        axs[0, c].set_title(CTITLE[cond])
        axs[-1, c].set_xlabel("after task $t$")
    for r, (lab, _) in enumerate(rows):
        axs[r, 0].set_ylabel(lab + r"  $\times10^2$")
    axs[0, 0].legend(frameon=False, fontsize=7.5)
    fig.suptitle(rf"Shared $\lambda={z['lams'][il]:.3g}$ for all methods: paired difference, "
                 r"method $-$ uniform (negative = lower than uniform; 95% paired CI)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "5tasks_main_diff" + suffix)
    if not suffix:
        write_caption("5tasks_main_diff", caption_shared(z, il))


GAP_ROWS = (
    ("task1", "task-1 loss gap\n" r"$L_1^{unif}-L_1^{meth}$"),
    ("avgraw", "avg past RAW loss gap\n" r"$\bar L_{<t}^{unif}-\bar L_{<t}^{meth}$"),
    ("avgforget", "avg past FORGETTING gap\n" r"$\bar F_{<t}^{unif}-\bar F_{<t}^{meth}$"),
)
GAP_NOTE = (r"$\bar L_{<t}=\frac{1}{t-1}\sum_{i<t}L_i(W_t)$;  "
            r"$\bar F_{<t}=\frac{1}{t-1}\sum_{i<t}[L_i(W_t)-L_i(W_i)]$;  "
            r"$L_1(W_1)=0$ so task-1 loss = task-1 forgetting.  "
            "Gaps are uniform minus method: positive = method lower.  "
            "Bands: 95% paired CI, 100 sequences.")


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


def task2cal_gaps(z):
    """{(cond, meth, which): (seed, T-1)} from the directly evaluated
    task-2-calibrated runs; which also includes 'current' (unif - method)."""
    Lc, conds, meths = z["L_cal"], list(z["conds"]), list(z["methods"])
    f = {"task1": lambda X: task1_forgetting(X)[:, 1:],
         "avgraw": lambda X: avg_past(X, "raw"),
         "avgforget": lambda X: avg_past(X, "forget"),
         "current": lambda X: current(X)[:, 1:]}
    out = {}
    for c, cond in enumerate(conds):
        for meth in ("nov", "res"):
            m = meths.index(meth)
            for which, fn in f.items():
                out[(cond, meth, which)] = fn(Lc[c, :, 0]) - fn(Lc[c, :, m])
    return out


def fig_matched(z, il, suffix=""):
    conds = list(z["conds"])
    T = z["L"].shape[-1]
    sw = int(z["switch_at"])
    st = np.arange(2, T + 1)
    gaps, report = stagewise_gaps(z, il)
    fig, axs = plt.subplots(len(GAP_ROWS), 3, figsize=(10.0, 7.6), sharex=True)
    for c, cond in enumerate(conds):
        for meth in ("nov", "res"):
            for r, (which, _) in enumerate(GAP_ROWS):
                band(axs[r, c], st, 1e2 * gaps[(cond, meth, which)], COL[meth],
                     label=LAB[meth], ci=True)
        for r in range(len(GAP_ROWS)):
            axs[r, c].axhline(0, color="k", lw=0.6)
            mark_switch(axs[r, c], cond, sw)
            axs[r, c].set_xticks(st)
        axs[0, c].set_title(CTITLE[cond])
        axs[-1, c].set_xlabel("after task $t$")
    for r, (_, lab) in enumerate(GAP_ROWS):
        axs[r, 0].set_ylabel(lab + r"  $\times10^2$")
    axs[0, 0].legend(frameon=False, fontsize=7.5)
    fig.suptitle(r"Retention at matched current-task loss (stagewise), uniform "
                 rf"$\lambda={z['lams'][il]:.3g}$", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, "5tasks_matched" + suffix)
    if not suffix:
        write_caption("5tasks_matched", caption_matched(z, il))
    return report


def fig_task2cal(z, il):
    """Matched task-2 loss; method-specific lambda held fixed for tasks 2-5."""
    conds = list(z["conds"])
    T = z["L"].shape[-1]
    sw = int(z["switch_at"])
    st = np.arange(2, T + 1)
    g2 = task2cal_gaps(z)
    gs, _ = stagewise_gaps(z, il)
    rows = list(GAP_ROWS) + [("current", "current-task loss gap\n"
                              r"$L_t^{unif}(W_t)-L_t^{meth}(W_t)$")]
    fig, axs = plt.subplots(len(rows), 3, figsize=(10.0, 9.6), sharex=True)
    for c, cond in enumerate(conds):
        for meth in ("nov", "res"):
            for r, (which, _) in enumerate(rows):
                band(axs[r, c], st, 1e2 * g2[(cond, meth, which)], COL[meth],
                     label=LAB[meth], ci=True)
                if which != "current":
                    m, _ = mean_sem(gs[(cond, meth, which)])
                    axs[r, c].plot(st, 1e2 * m, ":", color=COL[meth], lw=1.1, marker="x",
                                   ms=3.5)
        for r in range(len(rows)):
            axs[r, c].axhline(0, color="k", lw=0.6)
            mark_switch(axs[r, c], cond, sw)
            axs[r, c].set_xticks(st)
        axs[0, c].set_title(CTITLE[cond])
        axs[-1, c].set_xlabel("after task $t$")
    for r, (_, lab) in enumerate(rows):
        axs[r, 0].set_ylabel(lab + r"  $\times10^2$")
    hnd = [plt.Line2D([], [], color=COL["nov"], marker="o", ms=3.2, label=LAB["nov"]),
           plt.Line2D([], [], color=COL["res"], marker="o", ms=3.2, label=LAB["res"]),
           plt.Line2D([], [], color="0.3", ls=":", marker="x", ms=3.5,
                      label="stagewise matched (5tasks_matched), mean")]
    axs[0, 0].legend(handles=hnd, frameon=False, fontsize=7)
    fig.suptitle("Matched task-2 loss; method-specific $\\lambda$ held fixed for tasks 2-5",
                 y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save(fig, "5tasks_matched_task2")
    write_caption("5tasks_matched_task2", caption_task2(z, il))


def write_caption(name, text):
    p = os.path.join(OUTDIR, f"{name}_caption.txt")
    with open(p, "w") as fh:
        fh.write(" ".join(text.split()) + "\n")       # one reflowed paragraph
    print(f"  wrote {p}")


DEFS = ("Metrics: L_i(W_t) = ||W_t A_i - B_i||_F^2 / N_y. Task-1 loss L_1(W_t) equals task-1 "
        "forgetting because the task-1 fit is exact (L_1(W_1) = 0). Average past RAW loss "
        "Lbar_<t = mean_{i<t} L_i(W_t). Average past FORGETTING Fbar_<t = mean_{i<t} "
        "[L_i(W_t) - L_i(W_i)], relative to each task's own post-training loss; the two "
        "differ whenever methods fit tasks 2..t-1 differently and coincide at t = 2.")


def _m(x):
    return 1e2 * np.nanmean(x)


def caption_matched(z, il):
    gs, _ = stagewise_gaps(z, il)
    lam = z["lams"][il]
    sw = lambda meth, w, j: _m(gs[("switch", meth, w)][:, j])
    return f"""
Figure (main matched-performance result). Retention of earlier tasks when each reweighting
policy is compared with uniform reweighting at the same current-task loss, in a five-task
linear teacher-student model (Fig. 2 parameters; population reweighting C = I + 2M/tr M).
Columns: consistent agreement (rho_b = 0.7 for every task pair), consistent conflict
(rho_b = 0.1), and switching (0.7 within tasks 1-3 and within tasks 4-5, 0.1 between the
groups; dashed line = switch); rho_a = 0.9 for every pair. Rows: task-1 loss gap, average
past RAW loss gap and average past FORGETTING gap, each uniform minus method (positive =
the method retains better), x1e-2. Uniform uses lambda = {lam:g} (uniform gain p_s = 2/3,
the peak of the two-task Fig. 2 gap) at every stage. Every method runs one constant lambda
throughout a trajectory. At each plotted stage t, the method's constant-lambda trajectory is
selected (by interpolation along a dense lambda sweep, separately for each sequence) so that
its current-task loss L_t(W_t) equals uniform's. Different stages can select different
trajectories, so the points of one curve do not come from a single run; all terms of a
point come from the same selected trajectory. Novelty uses the span of ALL earlier tasks'
input subspaces as its reference (our multi-task extension; equal to the paper's score at
t = 2). At t = 2 the three rows coincide and reproduce the two-task Fig. 2 gaps. Mean and
95% paired t-interval over 100 sequences (intervals are narrower than the lines). After the
switch, residual's gap is negative at task 4 ({sw('res', 'task1', 2):+.2f} task-1,
{sw('res', 'avgraw', 2):+.2f} raw, {sw('res', 'avgforget', 2):+.2f} forgetting) and positive
again at task 5; novelty's is {sw('nov', 'task1', 2):+.2f} / {sw('nov', 'avgraw', 2):+.2f} /
{sw('nov', 'avgforget', 2):+.2f} at task 4. {DEFS}
"""


def caption_task2(z, il):
    g2 = task2cal_gaps(z)
    lc = z["lam_cal"]
    meths = list(z["methods"])
    lam = z["lams"][il]
    gs, _ = stagewise_gaps(z, il)
    v = lambda meth, w, j: _m(g2[("switch", meth, w)][:, j])
    s = lambda meth, w, j: _m(gs[("switch", meth, w)][:, j])
    return f"""
Figure (supporting). Matched task-2 loss; method-specific lambda held fixed for tasks 2-5.
Same model, conditions and metrics as the main matched figure. Here each method's lambda is
calibrated once per sequence, by root-finding, so that its task-2 loss L_2(W_2) equals
uniform's at lambda = {lam:g}. That single lambda (novelty
{lc[:, :, meths.index('nov')].min():.3f}-{lc[:, :, meths.index('nov')].max():.3f}, residual
{lc[:, :, meths.index('res')].min():.3f}-{lc[:, :, meths.index('res')].max():.3f} across
sequences and conditions) is then used for tasks 2-5, and each trajectory is solved directly
(no interpolation). Unlike the main figure, every curve is one trajectory per method, but
only task-2 performance is matched. The bottom row reports the resulting current-task loss
gap L_t^unif(W_t) - L_t^method(W_t) (positive = the method learned task t better). Dotted
lines with crosses repeat the stagewise matched means of the main figure. Rows 1-3: uniform
minus method, positive = better retention, x1e-2; mean and 95% paired t-interval over 100
sequences. All retention signs agree with the main figure. In the switching condition,
novelty's retention advantage at task 4 is larger than under stagewise matching
({v('nov', 'task1', 2):+.2f} vs {s('nov', 'task1', 2):+.2f} task-1, {v('nov', 'avgraw', 2):+.2f}
vs {s('nov', 'avgraw', 2):+.2f} raw, {v('nov', 'avgforget', 2):+.2f} vs
{s('nov', 'avgforget', 2):+.2f} forgetting), but with its task-2 lambda it also learns task 4
less well than uniform (current-task gap {v('nov', 'current', 2):+.2f}, and
{v('nov', 'current', 3):+.2f} at task 5). The extra retention under this calibration is
therefore accompanied by a current-task learning cost, and is consistent with part of it
coming from a smaller task-4 update; the stagewise figure gives the size at equal task-4
performance. {DEFS}
"""


def caption_shared(z, il):
    lam = z["lams"][il]
    return f"""
Figure (shared constraint). Paired differences, method minus uniform (negative = lower loss
than uniform), x1e-2, when every method uses the same lambda = {lam:g} at every stage. Rows:
task-1 loss (= task-1 forgetting), average past RAW loss, average past FORGETTING, and
current-task loss. Reweighting inflates the covariance (tr C = N_s + 2), so at a common lambda
the reweighted updates are effectively less constrained. Both scores learn each new task
better and forget more than uniform, by both task-1 loss and average forgetting. Novelty's
raw average past loss is nonetheless lower from t = 3 on, because it fit each task better in
the first place. This view does not equalize new-task performance; see the matched figures.
Mean and 95% paired t-interval over 100 sequences. {DEFS}
"""


def write_summary(z, il, path):
    """Task-2-calibrated vs stagewise matched gaps (x1e-2, mean [95% CI])."""
    g2 = task2cal_gaps(z)
    gs, _ = stagewise_gaps(z, il)
    conds = list(z["conds"])
    T = z["L"].shape[-1]
    fmt = lambda x: "%+.2f [%+.2f,%+.2f]" % (
        1e2 * np.nanmean(x), 1e2 * (np.nanmean(x) - T95 * mean_sem(x)[1]),
        1e2 * (np.nanmean(x) + T95 * mean_sem(x)[1]))
    lines = ["Gaps x1e-2, uniform minus method (positive = method lower loss), "
             "mean [95% paired t-CI] over 100 sequences.",
             "T2 = matched task-2 loss, method lambda fixed for tasks 2-5 (direct solve);",
             "SW = stagewise matched current-task loss (interpolated sweep);",
             "frac>0 = share of sequences with a positive T2 gap.", ""]
    lam_cal = z["lam_cal"]
    meths = list(z["methods"])
    for c, cond in enumerate(conds):
        for meth in ("nov", "res"):
            m = meths.index(meth)
            lines.append(f"== {cond} / {meth}   calibrated lambda: mean "
                         f"{lam_cal[c, :, m].mean():.4f} "
                         f"[{lam_cal[c, :, m].min():.4f}, {lam_cal[c, :, m].max():.4f}]")
            for which in ("task1", "avgraw", "avgforget", "current"):
                for j in range(T - 1):
                    x2 = g2[(cond, meth, which)][:, j]
                    row = f"  {which:9s} t={j + 2}  T2 {fmt(x2)}  frac>0 {np.mean(x2 > 0):.2f}"
                    if which != "current":
                        xs = gs[(cond, meth, which)][:, j]
                        d = x2 - xs
                        row += f"   SW {fmt(xs)}   T2-SW {fmt(d)}"
                    lines.append(row)
            lines.append("")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  wrote {path}")


def fig_tradeoff(z, il):
    L, conds, meths = z["L"], list(z["conds"]), list(z["methods"])
    T = L.shape[-1]
    lams = z["lams"]
    keep = (lams >= 1e-2) & (lams <= 1e2)
    fig, axs = plt.subplots(2, 3, figsize=(10.0, 6.0))
    for c, cond in enumerate(conds):
        for m, meth in enumerate(meths):
            Lm = L[c, :, m].mean(0)                       # (lam, T, T)
            x = Lm[:, T - 1, T - 1]
            y1 = Lm[:, T - 1, 0]
            ya = np.mean([Lm[:, T - 1, i] for i in range(T - 1)], 0)
            for r, y in enumerate((y1, ya)):
                axs[r, c].plot(x[keep], y[keep], color=COL[meth], label=LAB[meth])
                axs[r, c].plot(x[il], y[il], "o", color=COL[meth], ms=5, mec="k", mew=0.6)
        axs[0, c].set_title(CTITLE[cond])
        axs[1, c].set_xlabel(rf"task-{T} loss  $L_{T}(W_{T})$")
    axs[0, 0].set_ylabel(rf"task-1 loss  $L_1(W_{T})$")
    axs[1, 0].set_ylabel(rf"avg past loss  $\bar L_{{<{T}}}(W_{T})$")
    axs[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.suptitle(rf"Final stage trade-off over $\lambda\in[10^{{-2}},10^2]$ "
                 rf"(seed mean; dots: $\lambda={lams[il]:.3g}$)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "5tasks_tradeoff")


def fig_switch_pertask(z, il):
    L, conds, meths = z["L"], list(z["conds"]), list(z["methods"])
    T = L.shape[-1]
    sw = int(z["switch_at"])
    c = conds.index("switch")
    fig, axs = plt.subplots(1, T - 1, figsize=(10.0, 2.8), sharey=True)
    for i in range(T - 1):
        st = np.arange(i + 1, T + 1)
        for m, meth in enumerate(meths):
            y = L[c, :, m, il][:, i:, i]
            band(axs[i], st, y, COL[meth], label=LAB[meth])
        mark_switch(axs[i], "switch", sw)
        axs[i].set_xticks(np.arange(1, T + 1))
        axs[i].set_xlim(0.7, T + 0.3)
        axs[i].set_title(f"task {i + 1} ({'group A' if i + 1 < sw else 'group B'})", fontsize=9)
        axs[i].set_xlabel("after task $t$")
    axs[0].set_ylabel(r"$L_i(W_t)$")
    axs[0].legend(frameon=False, fontsize=7)
    fig.suptitle(rf"Switching condition: loss of each learned task, fixed $\lambda={z['lams'][il]:.3g}$",
                 y=1.02)
    fig.tight_layout()
    save(fig, "5tasks_switch_pertask")


def fig_scores(z, il):
    conds, meths = list(z["conds"]), list(z["methods"])
    T = z["L"].shape[-1]
    sw = int(z["switch_at"])
    st = np.arange(2, T + 1)
    fig, axs = plt.subplots(2, 3, figsize=(10.0, 5.2), sharex=True)
    for c, cond in enumerate(conds):
        for meth in ("nov", "res"):
            m = meths.index(meth)
            band(axs[0, c], st, z["shared_frac"][c, :, m, il, 1:], COL[meth], label=LAB[meth])
            band(axs[1, c], st, z["trM"][c, :, m, il, 1:], COL[meth])
        axs[0, c].axhline(0.5, color="0.5", lw=0.7, ls=":")
        for r in range(2):
            mark_switch(axs[r, c], cond, sw)
            axs[r, c].set_xticks(st)
        axs[0, c].set_title(CTITLE[cond])
        axs[1, c].set_xlabel("task $t$")
        axs[1, c].set_yscale("log")
    axs[0, 0].set_ylabel("shared-block share of tr$(M_t)$\n(0.5 = no block preference)")
    axs[1, 0].set_ylabel(r"mean score  tr$(M_t)$")
    axs[0, 0].legend(frameon=False, fontsize=7.5)
    fig.suptitle(rf"Score traces at task start, $\lambda={z['lams'][il]:.3g}$ "
                 r"(novelty is $\lambda$- and condition-independent)", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "5tasks_scores")


def main():
    global OUTDIR
    if len(sys.argv) > 1:
        OUTDIR = sys.argv[1]
    z = dict(np.load(os.path.join(RES, "sequences.npz")))
    cal = dict(np.load(os.path.join(RES, "calibration.npz")))
    with open(os.path.join(RES, "meta.json")) as fh:
        meta = json.load(fh)
    z["switch_at"] = meta["config"]["switch_at_task"]
    lams = z["lams"]
    lam_main = meta["config"]["lam_main"]
    il = int(np.argmin(np.abs(lams - lam_main)))
    fig_calibration(cal, lam_main)
    fig_similarity(z)
    fig_main(z, il)
    fig_main_diff(z, il)
    rep = fig_matched(z, il)
    fig_task2cal(z, il)
    write_summary(z, il, os.path.join(RES, "task2_calibrated_summary.txt"))
    fig_tradeoff(z, il)
    fig_switch_pertask(z, il)
    fig_scores(z, il)
    for lam in meta["config"]["lam_sensitivity"]:
        j = int(np.argmin(np.abs(lams - lam)))
        suf = f"_lam{lam:.3g}"
        fig_main(z, j, suf)
        fig_main_diff(z, j, suf)
        rep += fig_matched(z, j, suf)
    print("monotonicity issues in matched sweep:", rep if rep else "none")


if __name__ == "__main__":
    main()
