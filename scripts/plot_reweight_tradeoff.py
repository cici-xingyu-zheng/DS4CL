#!/usr/bin/env python3
"""
Trade-off plot: eps1 (task-1 test loss) vs eps2 (task-2 test loss) along the
anchored lambda sweep, soft reweighting at beta = 1.

Uses a DENSE lambda grid (lambda from 1e4 down to 1e-5 x tr(X2^T X2)/D, 8 points
per decade) so the curve is covered evenly all the way to W1; the grid is computed
for all 50 random pairs once and cached in results/reweight/tradeoff_dense.csv.
Conventions match run_reweight_sweep.py defaults: single shared 5-neuron head,
W1 ridge 1e-3 tr(X1^T X1)/D, raw-score power weights.

Two figures, square panels, 2 x 3 pairs each:
  reweight_tradeoff_rho   six pairs spanning the rho_a range (quantiles 0..1)
  reweight_tradeoff_gap   the six pairs with the largest novelty-vs-uniform
                          eps1 advantage at the default lambda

Markers: black star = lambda -> inf (W1, shared by all rules); open circle =
lambda -> 0 (weighted LS); filled diamond = the default lambda
1e-2 tr(X2^T X2)/D (the fixed lambda of the main sweep). The inset zooms on the largest matched-eps2 gap inside
u in [0.1, 0.6].

Usage:
    python scripts/plot_reweight_tradeoff.py [--recompute]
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

from src.plot_utils import COLORS, RULE_LABEL, setup_rcparams
from src.reweight import (score_to_weights, uniform_weights, anchored_sweep,
                          monotone_branch, matched_gap)
from reweight_common import RULES, U_WINDOW, save_both

BETA = 1.0
DENSE_CSV = "results/reweight/tradeoff_dense.csv"
DENSE_RATIOS = np.logspace(6.0, -3.0, 73)      # 8 points per decade
N_PAIRS = 50
RULE_ORDER = ["uniform"] + RULES


# =====================================================================
# Dense sweep (cached)
# =====================================================================

def compute_dense(path=DENSE_CSV):
    import torch
    from src.utils import load_config
    from src.data import generate_random_pairs
    from run_sweep_exp1 import prepare_pair_context, _as_single_head

    cfg = load_config("configs/default.yaml")
    cache = torch.load(cfg["paths"]["feature_cache"], weights_only=False)
    trf, trl = cache["train_features"].float(), cache["train_labels"]
    tef, tel = cache["test_features"].float(), cache["test_labels"]
    rows = []
    for pr in generate_random_pairs(n_pairs=N_PAIRS, classes_per_task=5, seed=0):
        # paper-experiment conventions (same as run_reweight_sweep.py defaults):
        # single shared 5-neuron head, W1 ridge 1e-3 tr/D, raw-score power weights
        ctx = prepare_pair_context(_as_single_head(pr), "random", trf, trl, tef, tel,
                                   ridge_schedule="fixed", lambda_multiplier=1e-2,
                                   w1_multiplier=1e-3)
        X, Y = ctx.X2_train_fh, ctx.Y2_train_fh
        es = {"t1": (ctx.X1_test_fh, ctx.Y1_test_fh), "t2": (ctx.X2_test_fh, ctx.Y2_test_fh)}
        for rule in RULE_ORDER:
            w = uniform_weights(X.shape[0]) if rule == "uniform" else \
                score_to_weights(ctx.all_scores[rule], BETA, mode="raw")
            res = anchored_sweep(ctx.W1, X, Y, w, ctx.ridge_lambda, DENSE_RATIOS, eval_sets=es)
            for i in range(len(res["lam_ratio"])):
                rows.append(dict(pair_name=ctx.pair_name, rho_a=ctx.rho_a, rule=rule,
                                 lam_ratio=res["lam_ratio"][i], lam=res["lam"][i],
                                 eps1=res["eps_t1"][i], eps2=res["eps_t2"][i]))
        print(f"  {ctx.pair_name} done")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  wrote {path}")


def load_dense(recompute=False):
    if recompute or not os.path.exists(DENSE_CSV):
        compute_dense()
    return pd.read_csv(DENSE_CSV)


# =====================================================================
# Helpers
# =====================================================================

def curve(df, pair, rule):
    r = df[(df.pair_name == pair) & (df.rule == rule)].sort_values("lam_ratio", ascending=False)
    return r.lam_ratio.to_numpy(), r.eps1.to_numpy(), r.eps2.to_numpy()


def gap(df, pair, rule):
    ref = monotone_branch(*curve(df, pair, "uniform"))
    run = monotone_branch(*curve(df, pair, rule))
    return matched_gap(ref, run)


def adv_at_lambda0(df, pair, rule):
    """(eps1_unif - eps1_rule) / eps1_unif at lam_ratio = 1."""
    lu, e1u, _ = curve(df, pair, "uniform")
    lr, e1r, _ = curve(df, pair, rule)
    eu = e1u[np.isclose(lu, 1.0)][0]
    er = e1r[np.isclose(lr, 1.0)][0]
    return (eu - er) / eu


def zoom_window(df, pair):
    """(eps2 window, eps1 window) centred on the largest |G| inside u in [0.1, 0.6]."""
    best = None
    for rule in RULES:
        g = gap(df, pair, rule)
        if len(g["G"]) == 0:
            continue
        cand = np.where((g["u"] >= U_WINDOW[0]) & (g["u"] <= U_WINDOW[1]))[0]
        if len(cand) == 0:
            cand = np.arange(len(g["G"]))
        i = int(cand[np.argmax(np.abs(g["G"][cand]))])
        if best is None or abs(g["G"][i]) > best[0]:
            best = (abs(g["G"][i]), g["eps2"][i], g["eps1_ref"][i], g["eps2_min"], g["eps2_max"])
    if best is None:
        return None
    _, e2c, e1c, e2min, e2max = best
    _, e1u, _ = curve(df, pair, "uniform")
    hx, hy = 0.12 * (e2max - e2min), 0.18 * (e1u.max() - e1u.min())
    return (max(e2min, e2c - hx), min(e2max, e2c + hx)), (e1c - hy, e1c + hy)


def draw_curves(ax, df, pair, marker_size=2.2, lw=1.5):
    for rule in RULE_ORDER:
        lr, e1, e2 = curve(df, pair, rule)
        c = COLORS[rule]
        ax.plot(e2, e1, "-", color=c, lw=lw, marker="o", ms=marker_size, mew=0, zorder=3)
        ax.plot(e2[-1], e1[-1], marker="o", ms=7, mfc="white", mec=c, mew=1.6, ls="none", zorder=5)
        m = np.isclose(lr, 1.0)
        ax.plot(e2[m], e1[m], marker="D", ms=5.5, color=c, mec="black", mew=0.6, ls="none", zorder=6)
    _, e1, e2 = curve(df, pair, "uniform")
    ax.plot(e2[0], e1[0], marker="*", ms=11, color="black", ls="none", zorder=7)


def make_figure(df, picks, stem, suptitle):
    """picks: list of (pair, subtitle) with len 6 -> 2 x 3 square panels."""
    nrow, ncol = 2, 3
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.75 * nrow))
    for ax, (pair, sub) in zip(axes.ravel(), picks):
        draw_curves(ax, df, pair)
        ax.set_box_aspect(1)
        ax.set_title(sub, fontsize=8.5)
        zw = zoom_window(df, pair)
        if zw is not None:
            (x0, x1), (y0, y1) = zw
            ins = ax.inset_axes([0.47, 0.45, 0.5, 0.5])
            draw_curves(ins, df, pair, marker_size=1.8, lw=1.2)
            ins.set_xlim(x0, x1)
            ins.set_ylim(y0, y1)
            ins.tick_params(labelsize=6)
            ins.set_facecolor("white")
            ins.grid(True, alpha=0.4, color="0.8")
            for sp in ins.spines.values():
                sp.set_visible(True)
                sp.set_color("0.4")
                sp.set_linewidth(0.8)
            ax.indicate_inset_zoom(ins, edgecolor="black", alpha=0.5)
    for ax in axes[-1]:
        ax.set_xlabel(r"$\epsilon_2$ (task-2 test MSE)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\epsilon_1$ (task-1 test MSE)")

    handles = [Line2D([], [], color=COLORS[r], lw=2, label=RULE_LABEL[r]) for r in RULE_ORDER]
    handles += [
        Line2D([], [], marker="*", color="black", ls="none", ms=10, label=r"$\lambda\to\infty$ ($W_1$)"),
        Line2D([], [], marker="D", color="0.5", mec="black", ls="none", ms=6, label=r"default $\lambda$"),
        Line2D([], [], marker="o", mfc="white", mec="black", mew=1.4, ls="none", ms=7,
               label=r"$\lambda\to 0$ (weighted LS)"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=6, frameon=False)
    fig.suptitle(suptitle, fontsize=10.5, y=1.0)
    fig.tight_layout()
    save_both(fig, stem)


# =====================================================================
# Main
# =====================================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true", help="recompute the dense sweep cache")
    args = ap.parse_args()
    setup_rcparams()
    df = load_dense(args.recompute)

    per = df.groupby("pair_name").rho_a.first()
    pairs = list(per.index)
    adv_nov = pd.Series({p: adv_at_lambda0(df, p, "novelty") for p in pairs})
    adv_res = pd.Series({p: adv_at_lambda0(df, p, "residual") for p in pairs})
    tab = pd.DataFrame({"rho_a": per, "nov_adv": adv_nov, "res_adv": adv_res})
    tab = tab.sort_values("rho_a")
    print("per-pair rho_a and eps1 advantage over uniform at the default lambda (reweight beta=1):")
    print(tab.to_string(float_format=lambda v: f"{v:+.3f}"))

    def subtitle(p):
        return (f"{p}   " + r"$\hat\rho_a$" + f" = {per[p]:.3f}" + "\n"
                + r"novelty adv. at default $\lambda$: " + f"{adv_nov[p]:+.1%}")

    # Figure 1: six pairs spanning rho_a (quantiles 0, .2, .4, .6, .8, 1)
    picks, used = [], set()
    for q in np.linspace(0, 1, 6):
        target = np.quantile(per.values, q)
        order = (per - target).abs().sort_values().index
        p = next(x for x in order if x not in used)
        used.add(p)
        picks.append((p, subtitle(p)))
    make_figure(df, picks, "reweight_tradeoff_rho",
                r"Soft reweighting, $\beta=1$: six pairs spanning $\hat\rho_a$ "
                r"($\lambda$ over 9 decades, 8 pts/decade)")

    # Figure 2: six pairs with the largest novelty advantage at the default lambda
    top = adv_nov.sort_values(ascending=False).index[:6]
    make_figure(df, [(p, subtitle(p)) for p in top], "reweight_tradeoff_gap",
                r"Soft reweighting, $\beta=1$: six pairs with the largest novelty gap at default $\lambda$")


if __name__ == "__main__":
    main()
