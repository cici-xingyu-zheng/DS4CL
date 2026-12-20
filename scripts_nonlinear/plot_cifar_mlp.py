#!/usr/bin/env python3
"""
Paper-style accuracy-vs-epoch figure for the CIFAR-100 selection experiments
(fig:cifar-mlp for the frozen-feature MLP sweep; same layout for the
end-to-end sweep).

One panel per task-2 budget. Each panel shows test accuracy against global
epoch for task 1 (solid) and task 2 (dashed) under novelty, residual, and
random selection: a line with a small dot every few epochs, and a band for
mean +/- SEM over task pairs.

Reads the ``*_epoch_test_acc.csv`` written by run_nonlinear_random_sweep.py
or run_e2e_sweep.py.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

TASK1_MARKER = "__task1__"
# Drawn in this order in the legend; earlier entries are drawn on top, so the
# shared task-1 segment (identical for all rules) shows the novelty colour.
ORDER = ("novelty", "residual", "random")
COLORS = {"novelty": "#0072B2", "residual": "#D55E00", "random": "#808080"}
LABELS = {"novelty": "Novelty", "residual": "Residual", "random": "Random"}
VARIANTS = {
    "raw": {"novelty": "score_c", "residual": "score_a", "random": "random"},
    "norm": {"novelty": "score_c_norm", "residual": "score_a_norm", "random": "random"},
}
# The paper figure is set in Arial; use the first of these that is installed.
FONTS = ["Arial", "Helvetica", "Liberation Sans", "Nimbus Sans", "DejaVu Sans"]


# Small dots, and at least one gap between them, so that the dashes of the
# task-2 curves stay visible between the markers.
MARKER_SIZE = 2.5


def marker_every(n_epochs: int) -> int:
    """Spacing of the dots: at most about 15 per curve and never on consecutive
    epochs (every 4th epoch for 60 epochs, every 2nd for 20)."""
    return 1 if n_epochs <= 10 else max(2, n_epochs // 15)


def pick_font() -> str:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    return next((f for f in FONTS if f in installed), "DejaVu Sans")


def mean_sem(df: pd.DataFrame, col: str):
    """Mean and SEM across rows (task pairs x seeds) at each global epoch."""
    g = df.groupby("global_epoch_idx")[col]
    return g.mean(), g.sem().fillna(0.0), int(g.count().max())


def curve(df, budget, method, col):
    t1 = df[(df["phase"] == "task1") & (df["method"] == TASK1_MARKER)]
    t2 = df[(df["phase"] == "task2") & (df["method"] == method)
            & np.isclose(df["budget"].astype(float), budget)]
    if t2.empty:
        return None
    m1, s1, _ = mean_sem(t1, col)
    m2, s2, n = mean_sem(t2, col)
    m = pd.concat([m1, m2]).sort_index()
    s = pd.concat([s1, s2]).sort_index()
    return m.index.to_numpy(), m.to_numpy(), s.to_numpy(), n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Path to *_epoch_test_acc.csv")
    p.add_argument("--budgets", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    p.add_argument("--variant", choices=list(VARIANTS), default="norm",
                   help="raw: score_a/score_c; norm: feature-norm-normalized scores")
    p.add_argument("--output", default=None)
    args = p.parse_args()

    df = pd.read_csv(args.input)
    e1 = int(df["epochs_task1"].iloc[0])
    n_epochs = int(df["global_epoch_idx"].max())
    methods = VARIANTS[args.variant]
    markevery = marker_every(n_epochs)
    tick_step = 10 if n_epochs >= 40 else 5 if n_epochs >= 15 else 1

    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams["font.family"] = pick_font()
    fig, axes = plt.subplots(1, len(args.budgets), figsize=(5.3 * len(args.budgets), 4.2),
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    n_pairs = 0
    for k, (ax, budget) in enumerate(zip(axes, args.budgets)):
        handles = []
        for z, key in enumerate(ORDER):
            for col, ls, task in (("test_acc_task1", "-", "Task 1"),
                                  ("test_acc_task2", "--", "Task 2")):
                out = curve(df, budget, methods[key], col)
                if out is None:
                    continue
                x, m, s, n = out
                n_pairs = max(n_pairs, n)
                zorder = 3 + (len(ORDER) - z)
                ax.fill_between(x, m - s, m + s, color=COLORS[key], alpha=0.22, lw=0,
                                zorder=zorder - 0.5)
                ax.plot(x, m, ls, color=COLORS[key], lw=1.8, marker="o",
                        markersize=MARKER_SIZE,
                        markevery=markevery, zorder=zorder)
                # Legend entries show the line style only, as in the paper figure.
                handles.append(Line2D([], [], color=COLORS[key], ls=ls, lw=1.8,
                                      label=f"{task} ({LABELS[key]})"))
        ax.axvline(e1 + 0.5, color="0.5", ls="--", lw=1.2, zorder=2)
        ax.set_title(f"Budget={budget:.0%}", fontsize=17, pad=14)
        ax.text(-0.09, 1.09, f"({'abcdef'[k]})", transform=ax.transAxes,
                fontsize=17, fontweight="bold")
        ax.set_xlabel("Global epoch", fontsize=12)
        ax.set_ylabel("Test accuracy", fontsize=12)
        ax.set_xlim(0.5, n_epochs + 0.5)
        ax.xaxis.set_major_locator(MultipleLocator(tick_step))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
        ax.tick_params(labelsize=11)
        ax.legend(handles=handles, loc="lower right", fontsize=10.5, frameon=True,
                  facecolor="white", framealpha=0.9)

    out = Path(args.output) if args.output else Path(args.input).with_name(
        f"cifar_mlp_{args.variant}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"wrote {out} (n={n_pairs} task pairs per curve, variant={args.variant})")


if __name__ == "__main__":
    main()
