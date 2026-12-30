#!/usr/bin/env python3
"""
Helpers for the trade-off panels of make_fig4.py: eps1 (task-1 test loss) vs
eps2 (task-2 test loss) along the anchored lambda sweep, soft reweighting at
beta = 1, read from results/reweight/lambda_sweep.csv (lambda from 1e4 down to
1e-5 x tr(X2^T X2)/D, 8 points per decade, plus the lambda = inf / 0 endpoints).

Provides load_dense, curve, adv_at_lambda0 and zoom_window. Not run directly.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd

from src.reweight import monotone_branch, matched_gap
from reweight_common import RULES, U_WINDOW, SWEEP_CSV

BETA = 1.0
RULE_ORDER = ["uniform"] + RULES


# =====================================================================
# Data
# =====================================================================

def load_dense(path=SWEEP_CSV):
    """The beta = 1 reweighting curves (plus uniform) from lambda_sweep.csv."""
    df = pd.read_csv(path)
    m = (df["mode"] == "reweight") & ((df.rule == "uniform") | np.isclose(df.beta, BETA))
    cols = ["pair_name", "rho_a", "rule", "lam_ratio", "lam", "eps1", "eps2"]
    return df.loc[m, cols].reset_index(drop=True)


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


# =====================================================================
# Main
# =====================================================================
