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

  --alts     fig4a_alt1..12: the fig4a panel for twelve more pairs (six rho_a
             quantiles, six largest novelty advantages at the default lambda).

All panels share fonts and a 3.6-inch height.

Needs results/reweight/gap_edge_u_lo.txt and selection_gap_u_lo.txt, written
by diagnose_gap_edge.py and plot_selection_gap.py.

Usage:
    python scripts_linear_cifar/make_fig4.py [--pair randpair_sN] [--alts] [--flat]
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
from reweight_common import lam_ascii, lam_tex, load_sweep, run_slice, gap_grid, mean_band, scalar_band, window_scalar, RULES, U_WINDOW, save_both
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
    print(f"{stem}: pair {pair}, rho_a {per[pair]:.3f}, rho_b {rho_b:.3f}, novelty adv at default lambda {adv['novelty']:+.4f}, "
          f"residual {adv['residual']:+.4f}")


def fig4a_alts():
    """The six rho_a-quantile pairs and the six pairs with the largest novelty
    advantage at the default lambda, in
    that order, without duplicates, rendered in the fig4a style as fig4a_alt<i>."""
    df = tr.load_dense()
    per = df.groupby("pair_name").rho_a.first()
    adv_nov = pd.Series({p: tr.adv_at_lambda0(df, p, "novelty") for p in per.index})
    picks = []
    used = set()
    for q in np.linspace(0, 1, 6):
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
    print(f"4b: window [{lo:.2f}, {U_WINDOW[1]}], u_lo = {u_lo:.3f}, 95% CI (t, n = {n})")
    for (mode, r), g in grids.items():
        m, hw, k = scalar_band(window_scalar(g, lo, U_WINDOW[1]), BAND)
        mu, hwu, cnt = stats[(mode, r)]
        pts = " | ".join(f"u={u}: {mu[int(np.argmin(np.abs(U_GRID - u)))]:+.4f} +- "
                         f"{hwu[int(np.argmin(np.abs(U_GRID - u)))]:.4f}" for u in (0.3, 0.6))
        s = f"  {LAB[mode].replace('$', '').replace(chr(92) + 'beta', 'beta'):20s} {r:9s} {m:+.4f} +- {hw:.4f} (n = {k})   {pts}"
        print(s)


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
            print(s_)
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
    fig.tight_layout()
    save_both(fig, stem)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", default=None, help="pair id for panel a (default: median rho_a)")
    ap.add_argument("--alts", action="store_true",
                    help="only render the fig4a_alt<i> panels (rho_a-quantile and largest-advantage pairs)")
    ap.add_argument("--flat", action="store_true", help="4c: flat rule colours instead of flare/crest shades")
    args = ap.parse_args()
    setup_rcparams()
    if args.alts:
        fig4a_alts()
        return
    fig4a(args.pair)
    fig4b()
    fig4c(flat=args.flat)
    fig4c(flat=args.flat, stem="fig4c_eps2", metric="eps2")


if __name__ == "__main__":
    main()
