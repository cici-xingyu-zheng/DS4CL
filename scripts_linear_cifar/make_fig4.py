#!/usr/bin/env python3
"""
Paper Fig. 4 panels (written to figs_paper/ and figs_all/):

  fig4a  single-pair trade-off panel: eps1 vs eps2 along the anchored lambda
             sweep, soft reweighting beta = 1, zoom inset; grey circle = shared
             start (lambda -> inf, W1), filled circle = each rule's end
             (lambda -> 0); title gives rho_a and rho_b (from
             results/reweight/lambda_sweep.csv). Pair = the one whose rho_a is
             closest to the median over the 50 pairs unless --pair is given.
  fig4b  one axes: matched-eps2 gap G_rel(u) for reweight beta = 1 (dashed)
             and selection B = 70% (solid), colour = rule, mean + 95% CI band
             (t-based, resampling unit = task pair), no per-pair lines; shared
             u_lo = 0.150 shading; y-limits fit the B = 70% curves.
  fig4c  fixed-lambda (default lambda) grouped bars of the eps1
             advantage over uniform, groups reweight (beta = 1), B = 70/50/30 %,
             bars novelty / residual, 95% CI error bars in #404040, no outlines.
  fig4c_eps2  companion of fig4c: the task-2 test-error penalty vs uniform at
             the same lambda.

  --alts     fig4a_alt1..12: the fig4a panel for the pairs picked by
             plot_reweight_tradeoff.py (six rho_a quantiles, six largest novelty
             advantages at the default lambda).
  --lambdas  fig4c_lambda{100,10,1,0p1,0p01}: fig4c at 100x .. 0.01x the
             default lambda.

All three panels share fonts and a 3.6-inch height. Each gets a caption
sidecar <stem>_caption.txt in figs_paper/ and figs_all/.

Needs results/reweight/gap_edge_u_lo.txt and selection_gap_u_lo.txt, written
by diagnose_gap_edge.py and plot_selection_gap.py.

Usage:
    python scripts_linear_cifar/make_fig4.py [--pair randpair_sN] [--alts | --lambdas] [--flat]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.reweight import U_GRID
from src.plot_utils import COLORS, RULE_LABEL, setup_rcparams
from reweight_common import (out_dirs, lam_ascii, lam_tex, load_sweep, run_slice, gap_grid, mean_band, scalar_band, window_scalar,
                             RULES, U_WINDOW, save_both)
import plot_reweight_tradeoff as tr
import plot_selection_gap as sg

BAND = "ci95"
H = 3.6                      # shared panel height (inches)
RW_CSV = "results/reweight/lambda_sweep.csv"
SEL_CSV = "results/reweight/selection_sweep.csv"
RW_U_LO = "results/reweight/gap_edge_u_lo.txt"
SEL_U_LO = "results/reweight/selection_gap_u_lo.txt"
EC = "#404040"
GROUPS = [("reweight", 1.0), ("budget", 0.7), ("budget", 0.5), ("budget", 0.3)]


def glabel(mode, val):
    return "reweighting" if mode == "reweight" else f"B = {int(round(val * 100))}%"


def write_caption(stem, lines):
    txt = "\n".join(lines) + "\n"
    for d in out_dirs(stem):
        path = os.path.join(d, f"{stem}_caption.txt")
        open(path, "w").write(txt)
        print(f"  wrote {path}")


CONV = ("Conventions: 50 random-class CIFAR-100 pairs, ViT-B/16 CLS features (timm vit_base_patch16_224); single shared 5-neuron head; "
        "W1 ridge 1e-3 tr(X1^T X1)/D; anchored task-2 ridge (X^T diag(w) X + lambda I) V = X^T diag(w) Y + lambda V1 "
        "swept over lambda = 1e4 .. 1e-5 x tr(X2^T X2)/D (8/decade) plus exact lambda = inf / 0 brackets; "
        "fixed-lambda results use the default lambda = 1e-2 tr(X2^T X2)/D on the full task-2 train set; reweight = raw-score power weights "
        "w ~ score^beta (sum N); selection = top-k by percentile rank vs uniform-at-B (one random subset per pair, "
        "seed = pair index). Colors: novelty #0072B2, residual #D55E00, uniform #7F7F7F.")


# =====================================================================
# 4a
# =====================================================================

def draw_simple(ax, df, pair, marker_size=2.2, lw=1.5):
    """Curves only: shared start (lambda -> inf = W1) as one grey circle, each
    rule's end (lambda -> 0 = weighted least squares) as a filled circle in the
    rule's colour. Both endpoints are circles, distinguished by colour and size."""
    for rule in tr.RULE_ORDER:
        _, e1, e2 = tr.curve(df, pair, rule)
        c = COLORS[rule]
        ax.plot(e2, e1, "-", color=c, lw=lw, marker="o", ms=marker_size, mew=0, zorder=3)
        ax.plot(e2[-1], e1[-1], marker="o", ms=6.5, color=c, mec="none", ls="none", zorder=5)
    _, e1, e2 = tr.curve(df, pair, "uniform")
    ax.plot(e2[0], e1[0], marker="o", ms=8, color=COLORS["uniform"], mec="none", ls="none", zorder=6)


def fig4a(pair, stem="fig4a", why=None):
    df = tr.load_dense()
    per = df.groupby("pair_name").rho_a.first()
    if pair is None:
        pair = (per - per.median()).abs().idxmin()
        why = "the pair whose rho_a is closest to the median over the 50 pairs"
    elif why is None:
        rank = int((per.sort_values().index == pair).argmax()) + 1
        why = (f"chosen explicitly (--pair); rho_a rank {rank} of {len(per)} ascending, i.e. the "
               f"{'highest' if rank == len(per) else 'lowest' if rank == 1 else 'rank-' + str(rank)}-rho_a pair")
    rw = load_sweep(RW_CSV)
    rho_b = float(rw[rw.pair_name == pair].rho_b.iloc[0])
    adv = {r: tr.adv_at_lambda0(df, pair, r) for r in RULES}

    fig, ax = plt.subplots(figsize=(H + 0.3, H))
    draw_simple(ax, df, pair)
    ax.set_box_aspect(1)
    ax.set_xlabel(r"$\epsilon_2$ (task-2 test MSE)")
    ax.set_ylabel(r"$\epsilon_1$ (task-1 test MSE)")
    ax.set_title("CIFAR-100 random task pair\n"
                 + r"($\hat\rho_a$ = " + f"{per[pair]:.2f}"
                 + r", $\hat\rho_b$ = " + f"{rho_b:.2f}" + ")",
                 fontsize=12)
    zw = tr.zoom_window(df, pair)
    if zw is not None:
        (x0, x1), (y0, y1) = zw
        ins = ax.inset_axes([0.47, 0.45, 0.5, 0.5])
        draw_simple(ins, df, pair, marker_size=1.8, lw=1.2)
        ins.set_xlim(x0, x1); ins.set_ylim(y0, y1)
        ins.tick_params(labelsize=6)
        ins.set_facecolor("white")
        ins.grid(True, alpha=0.4, color="0.8")
        for sp in ins.spines.values():
            sp.set_visible(True); sp.set_color("0.4"); sp.set_linewidth(0.8)
        ax.indicate_inset_zoom(ins, edgecolor="black", alpha=0.5)
    handles = [Line2D([], [], color=COLORS[r], lw=2, label=RULE_LABEL[r]) for r in tr.RULE_ORDER]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.42), frameon=False, fontsize=8)
    fig.tight_layout()
    save_both(fig, stem)
    write_caption(stem, [
        f"{stem}.{{pdf,png}} -- trade-off between task-1 test loss eps1 and task-2 test loss eps2 along the anchored "
        f"lambda sweep, soft reweighting beta = 1, pair {pair} (rho_a = {per[pair]:.3f}, rho_b = {rho_b:.3f}; {why}). "
        "All three curves start at the same point, the grey circle (lambda -> inf: the task-1 head W1, identical for "
        "every rule), and end at their own filled circle (lambda -> 0: the weighted least-squares fit, which differs "
        "between rules because the problem is overdetermined, N = 2500 > D = 768). Inset (white): zoom on the largest "
        "matched-eps2 gap inside u in [0.1, 0.6]. "
        f"Relative eps1 advantage over uniform at the default lambda (fixed in the main experiments): novelty {adv['novelty']:+.4f}, "
        f"residual {adv['residual']:+.4f} (not marked on the panel).",
        CONV,
    ])
    print(f"{stem}: pair {pair}, rho_a {per[pair]:.3f}, rho_b {rho_b:.3f}, novelty adv at default lambda {adv['novelty']:+.4f}, "
          f"residual {adv['residual']:+.4f}")


def fig4a_alts():
    """The six rho_a-quantile pairs and the six pairs with the largest novelty
    advantage at the default lambda (the picks of plot_reweight_tradeoff.py), in
    that order, without duplicates, rendered in the fig4a style as fig4a_alt<i>."""
    df = tr.load_dense()
    per = df.groupby("pair_name").rho_a.first()
    adv_nov = pd.Series({p: tr.adv_at_lambda0(df, p, "novelty") for p in per.index})
    picks = []
    used = set()
    for q in np.linspace(0, 1, 6):                       # same rule as plot_reweight_tradeoff.py
        target = np.quantile(per.values, q)
        order = (per - target).abs().sort_values().index
        p = next(x for x in order if x not in used)
        used.add(p)
        picks.append((p, f"the pair closest to the rho_a quantile {q:.1f}"))
    for p in adv_nov.sort_values(ascending=False).index[:6]:
        if p not in used:
            used.add(p)
            picks.append((p, "among the six largest novelty advantages at the default lambda"))
        else:
            picks[[x[0] for x in picks].index(p)] = (p, picks[[x[0] for x in picks].index(p)][1]
                                                     + "; also among the six largest novelty advantages at the default lambda")
    print(f"alt panels: {len(picks)} distinct pairs")
    for i, (p, why) in enumerate(picks, start=1):
        fig4a(p, stem=f"fig4a_alt{i}", why=why)


# =====================================================================
# 4b
# =====================================================================

def fig4b():
    rw = load_sweep(RW_CSV)
    sel = load_sweep(SEL_CSV)
    pairs = sorted(rw.pair_name.unique(), key=sg.pair_index)
    n = len(pairs)
    u_lo_rw = float(open(RW_U_LO).read().strip())
    u_lo_sel = {float(a): float(b) for a, b in (l.split() for l in open(SEL_U_LO))}[0.7]
    assert np.isclose(u_lo_rw, u_lo_sel), (u_lo_rw, u_lo_sel)
    u_lo = u_lo_rw
    grids = {("reweight", r): gap_grid(rw, pairs, "reweight", r, 1.0, 1.0, key="G_rel") for r in RULES}
    grids.update({("select", r): sg.sel_grid(sel, pairs, 0.7, r) for r in RULES})
    LS = {"select": "-", "reweight": (0, (4, 2))}
    LAB = {"select": "selection (B = 70%)", "reweight": "reweighting"}

    fig, ax = plt.subplots(figsize=(H + 0.4, H))
    ax.set_box_aspect(1)
    stats = {}
    lo_all, hi_all = np.inf, -np.inf
    for (mode, r), g in grids.items():
        mu, hw, cnt = mean_band(g, BAND)
        c = COLORS[r]
        left = U_GRID <= u_lo + 1e-12
        right = U_GRID >= u_lo - 1e-12
        ax.plot(U_GRID[left], mu[left], color=c, ls=LS[mode], lw=2.0, alpha=0.35, zorder=4)
        ax.plot(U_GRID[right], mu[right], color=c, ls=LS[mode], lw=2.2, zorder=4)
        ax.fill_between(U_GRID, mu - hw, mu + hw, color=c, alpha=0.20 if mode == "select" else 0.14, lw=0, zorder=3)
        stats[(mode, r)] = (mu, hw, cnt)
        if mode == "select":
            m = right & ~np.isnan(mu)
            lo_all = min(lo_all, np.min((mu - hw)[m]))
            hi_all = max(hi_all, np.max((mu + hw)[m]))
    pad = 0.08 * (hi_all - lo_all)
    # extra room at the top: the two-column legend sits at upper right and at
    # fontsize 10 it would otherwise cover the novelty peak
    ax.set_ylim(lo_all - pad, hi_all + pad + 0.42 * (hi_all - lo_all))
    ax.axhline(0, color="black", ls="-", lw=0.9, zorder=2)
    ax.axvspan(0, u_lo, color="black", alpha=0.10, zorder=0)
    ax.axvline(u_lo, color="black", lw=0.7, ls="-.", alpha=0.7, zorder=2)
    ax.set_xlim(0, 1)
    ax.set_xlabel(r"normalized task-2 error $\epsilon_2$")
    ax.set_ylabel(r"$G_\mathrm{rel}$ (score $-$ uniform)")
    ax.set_title("Retention gap at matched task-2 error", fontsize=12.5)
    handles = [Patch(facecolor=COLORS[r], label=RULE_LABEL[r]) for r in RULES]
    handles += [Line2D([], [], color="0.25", ls=LS[m], lw=2.0, label=LAB[m]) for m in ("select", "reweight")]
    # single column: at fontsize 10 a two-column legend spans the full width
    # and clips the y tick labels on the left
    ax.legend(handles=handles, loc="upper right", fontsize=10, frameon=False, ncol=1)
    fig.tight_layout()
    save_both(fig, "fig4b")

    # window means (95% CI) on the shared window [max(0.15, u_lo), 0.6]
    lo = max(0.15, u_lo)
    lines = [f"fig4b.{{pdf,png}} -- matched-eps2 gap G_rel(u) vs the uniform reference for soft reweighting "
             "(beta = 1, dashed; labelled 'reweighting') and hard selection at B = 70% (solid); colour = rule. "
             "Axis definitions (plain labels on the panel): x = u = (eps2 - eps2_min)/(eps2_max - eps2_min), the task-2 "
             "test error normalised per pair from the uniform reference's monotone-branch endpoints (0 = the reference's "
             "best task-2 fit, 1 = W1); y = G_rel = (eps1_unif - eps1_score)/eps1_unif, the relative task-1 test-error "
             "gap at matched eps2 (positive = the score rule forgets less). Curves = mean over the 50 pairs; "
             "bands = 95% confidence interval of the mean (t-based, mean +- t_{0.975, n-1} SD/sqrt(n), resampling unit = "
             "task pair). Solid black: uniform (zero). "
             f"Shaded region u < u_lo = {u_lo:.3f} (dash-dot line): fewer than all pairs contribute and/or the "
             "eps1-vs-eps2 matching is ill-conditioned; mean drawn faded there (unreliable). y-limits fit the B = 70% "
             "curves. u is normalised per pair from the reference's monotone-branch endpoints; "
             "reference = uniform weights (reweight) or uniform-at-B (selection).",
             CONV, "",
             f"Window means, per-pair mean of G_rel over u in [{lo:.2f}, {U_WINDOW[1]}]; mean +- 95% CI half-width over pairs:"]
    print(f"4b: window [{lo:.2f}, {U_WINDOW[1]}], u_lo = {u_lo:.3f}, 95% CI (t, n = {n})")
    for (mode, r), g in grids.items():
        m, hw, k = scalar_band(window_scalar(g, lo, U_WINDOW[1]), BAND)
        mu, hwu, cnt = stats[(mode, r)]
        pts = " | ".join(f"u={u}: {mu[int(np.argmin(np.abs(U_GRID - u)))]:+.4f} +- "
                         f"{hwu[int(np.argmin(np.abs(U_GRID - u)))]:.4f}" for u in (0.3, 0.6))
        s = f"  {LAB[mode].replace('$', '').replace(chr(92) + 'beta', 'beta'):20s} {r:9s} {m:+.4f} +- {hw:.4f} (n = {k})   {pts}"
        lines.append(s); print(s)
    write_caption("fig4b", lines)


# =====================================================================
# 4c
# =====================================================================

PALETTES = {"novelty": "crest", "residual": "flare"}   # seaborn palettes for the 4c bars (one shade per group)


def group_colors(rule, n_groups, flat=False):
    """Bar colours for one rule across the groups: seaborn palette shades, or the flat rule colour."""
    if flat:
        return [COLORS[rule]] * n_groups
    import seaborn as sns
    return sns.color_palette(PALETTES[rule], n_groups).as_hex()


def _lam_tag(lr):
    return ("%g" % lr).replace(".", "p")


def fig4c(lam_ratio=1.0, stem="fig4c", flat=False, metric="eps1"):
    """Grouped bars at one fixed lambda.

    metric="eps1" (default): the retention gap, (eps1_unif - eps1_score)/eps1_unif,
        positive = the rule forgets less than uniform.
    metric="eps2": the companion task-2 penalty, (eps2_score - eps2_unif)/eps2_unif,
        positive = the rule fits task 2 WORSE than uniform. Reading the two together is the
        point: an eps1 advantage paired with a large eps2 penalty is partly just
        underfitting task 2, which is exactly what the matched-eps2 comparison in
        fig4b removes.
    """
    assert metric in ("eps1", "eps2"), metric
    rw = load_sweep(RW_CSV)
    sel = load_sweep(SEL_CSV)
    pairs = sorted(rw.pair_name.unique(), key=sg.pair_index)
    n = len(pairs)

    def eps_at(df, p, mode, rule, beta, budget, seed):
        r = run_slice(df, p, mode, rule, beta, budget, seed)
        r = r[np.isclose(r.lam_ratio, lam_ratio)]
        return float(r.eps1.iloc[0]), float(r.eps2.iloc[0])

    adv, pen = {}, {}
    for mode, val in GROUPS:
        for rule in RULES:
            a, b = [], []
            for p in pairs:
                if mode == "reweight":
                    eu = eps_at(rw, p, "reweight", "uniform", 0.0, 1.0, 0)
                    es = eps_at(rw, p, "reweight", rule, val, 1.0, 0)
                else:
                    eu = eps_at(sel, p, "budget", "uniform", 0.0, val, sg.pair_index(p))
                    es = eps_at(sel, p, "budget", rule, 0.0, val, 0)
                a.append((eu[0] - es[0]) / eu[0])
                b.append((es[1] - eu[1]) / eu[1])
            adv[(mode, val, rule)] = np.array(a)
            pen[(mode, val, rule)] = np.array(b)

    fig, ax = plt.subplots(figsize=(H + 1.2, H))
    width = 0.36
    xs = np.arange(len(GROUPS))
    # at the default lambda say just "lambda"; the other variants state its value
    lam_txt = r"$\lambda$" if lam_ratio == 1.0 else lam_tex(lam_ratio)
    lam_where = (f"FIXED lambda = {lam_ascii(lam_ratio)} ("
                 + ("the default lambda of the main experiments" if lam_ratio == 1.0
                    else f"{lam_ratio:g} x the default lambda of the main experiments") + ")")
    groups_txt = ("for soft reweighting (beta = 1; labelled 'reweighting'; uniform reference = unweighted full set) "
                  "and hard selection at B = 70/50/30 % (reference = uniform-at-B, one random subset per pair, "
                  "seed = pair index). Bars = mean over the 50 pairs; error bars (#404040) = 95% confidence interval "
                  "of the mean (t-based, resampling unit = task pair). ")
    if metric == "eps1":
        head = (f"{stem}.{{pdf,png}} -- relative task-1 test-error advantage over uniform, "
                f"(eps1_unif - eps1_score)/eps1_unif, at {lam_where}, " + groups_txt
                + "Positive = the score rule forgets less than uniform at the same lambda. The task-2 penalty at the "
                "same lambda, (eps2_score - eps2_unif)/eps2_unif, is listed below (not drawn; see fig4c_eps2): a large "
                "positive penalty means the eps1 advantage is partly underfitting of task 2.")
    else:
        head = (f"{stem}.{{pdf,png}} -- relative task-2 test-error penalty vs uniform, "
                f"(eps2_score - eps2_unif)/eps2_unif, at {lam_where}, " + groups_txt
                + "Positive = the score rule fits task 2 worse than uniform at the same lambda. Companion of fig4c; "
                "the eps1 advantage drawn there is listed below as well.")
    lines = [head,
             CONV, "", "Bar heights (eps1 advantage) and eps2 penalty, mean +- 95% CI half-width (n = 50):"]
    print(f"{stem}: lambda = {lam_ascii(lam_ratio)}, 95% CI (t, n = {n})")
    print(f"  {'group':18s} {'rule':9s} {'eps1 advantage':>20s} {'eps2 penalty':>20s}")
    cols = {r: group_colors(r, len(GROUPS), flat) for r in RULES}
    for j, rule in enumerate(RULES):
        for i, (mode, val) in enumerate(GROUPS):
            m, hw, k = scalar_band(adv[(mode, val, rule)], BAND)
            mp, hwp, _ = scalar_band(pen[(mode, val, rule)], BAND)
            bar_m, bar_hw = (m, hw) if metric == "eps1" else (mp, hwp)
            ax.bar(xs[i] + (j - 0.5) * width, bar_m, width, yerr=bar_hw, capsize=3, color=cols[rule][i],
                   edgecolor="none", error_kw=dict(lw=1.0, ecolor=EC, capthick=1.0), zorder=3)
            g = glabel(mode, val).replace("$", "").replace(chr(92) + "beta", "beta")
            s_ = f"  {g:18s} {rule:9s} {m:+9.4f} +- {hw:.4f}   {mp:+9.4f} +- {hwp:.4f}"
            lines.append(s_); print(s_)
    ax.axhline(0, color="black", ls="-", lw=0.9, zorder=2)
    ax.set_xticks(xs)
    ax.set_xticklabels([glabel(m, v) for m, v in GROUPS], fontsize=11)
    if metric == "eps1":
        ax.set_ylabel(r"$(\epsilon_1^\mathrm{uniform} - \epsilon_1^\mathrm{score})\,/\,\epsilon_1^\mathrm{uniform}$")
        ax.set_title("Retention gap at fixed " + lam_txt, fontsize=12.5)
    else:
        ax.set_ylabel(r"$(\epsilon_2^\mathrm{score} - \epsilon_2^\mathrm{uniform})\,/\,\epsilon_2^\mathrm{uniform}$")
        ax.set_title(r"Task-2 penalty $\epsilon_2$ at fixed " + lam_txt, fontsize=12.5)
    ax.legend(handles=[Patch(facecolor=cols[r][len(GROUPS) // 2], label=RULE_LABEL[r]) for r in RULES],
              loc="upper left", frameon=False, fontsize=10)
    if flat:
        lines.append("Colors: novelty #0072B2, residual #D55E00 (flat).")
    else:
        lines.append("Colors: one shade per group from the seaborn palettes "
                     + ", ".join(f"{r}: {PALETTES[r]} " + str(cols[r]) for r in RULES)
                     + " (groups left to right); legend patches use the middle shade.")
    fig.tight_layout()
    save_both(fig, stem)
    write_caption(stem, lines)


def fig4c_lambdas(ratios=(100.0, 10.0, 1.0, 0.1, 0.01), flat=False):
    for lr in ratios:
        fig4c(lr, stem=f"fig4c_lambda{_lam_tag(lr)}", flat=flat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default=None, help="pair id for panel a (default: median rho_a)")
    ap.add_argument("--alts", action="store_true",
                    help="only render the fig4a_alt<i> panels (rho_a-quantile and largest-advantage pairs)")
    ap.add_argument("--lambdas", action="store_true",
                    help="only render fig4c_lambda<x> for lambda in {1, 0.1, 0.01, 1e-3, 1e-4} x tr(X2^T X2)/D "
                         "(100x .. 0.01x the default)")
    ap.add_argument("--flat", action="store_true", help="4c: flat rule colours instead of flare/crest shades")
    args = ap.parse_args()
    setup_rcparams()
    if args.alts:
        fig4a_alts()
        return
    if args.lambdas:
        fig4c_lambdas(flat=args.flat)
        return
    fig4a(args.pair)
    fig4b()
    fig4c(flat=args.flat)
    fig4c(flat=args.flat, stem="fig4c_eps2", metric="eps2")


if __name__ == "__main__":
    main()
