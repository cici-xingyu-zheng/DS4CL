#!/usr/bin/env python3
"""
Helper module for plot_e2e_multitask_figure.py (not run directly): accuracy
against training epoch over a whole task sequence, in the style of
plot_cifar_mlp.py. Reads the ``{stem}_epoch.csv`` written by
run_e2e_multitask.py (several files are concatenated).

Solid lines: test accuracy on task 1, for each selection rule.
Dashed lines: test accuracy on the task currently being trained (from task 2
on), drawn as one segment per task.
Vertical dashed lines and the alternating background mark the task switches;
the task trained in each interval is named at the top.

Lines are means over task sequences with a dot every few epochs; bands are
mean +/- SEM over sequences. Task 1 is trained once and shared by all rules.
"""


import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator

from plot_cifar_mlp import COLORS, LABELS, MARKER_SIZE, ORDER, marker_every

TASK1_MARKER = "__task1__"
VARIANTS = {
    "raw": {"novelty": "score_c", "residual": "score_a", "random": "random"},
    "norm": {"novelty": "score_c_norm", "residual": "score_a_norm", "random": "random"},
    "raw_bal": {"novelty": "score_c_bal", "residual": "score_a_bal", "random": "random_bal"},
    "norm_bal": {"novelty": "score_c_norm_bal", "residual": "score_a_norm_bal",
                 "random": "random_bal"},
}


def resolve(variant: str, present) -> dict:
    """Method names of a variant. The per-class variants use the stratified
    random baseline ``random_bal`` and fall back to plain ``random`` when the
    data has no such chain."""
    methods = dict(VARIANTS[variant])
    if methods["random"] not in present and "random" in present:
        print(f"note: no '{methods['random']}' rows; using plain 'random' as the baseline")
        methods["random"] = "random"
    return methods


def mean_sem(df: pd.DataFrame, col: str):
    g = df.groupby("global_epoch_idx")[col]
    return g.mean(), g.sem().fillna(0.0)


def load_epochs(paths, variant: str):
    """Read {stem}_epoch.csv file(s) and return (df, methods, keys)."""
    df = pd.concat([pd.read_csv(f) for f in paths], ignore_index=True)
    df = df.drop_duplicates(["seq_name", "method", "stage", "epoch"])
    methods = resolve(variant, set(df["method"]))
    keys = [k for k in ORDER if (df["method"] == methods[k]).any()]
    if not keys:
        raise SystemExit(f"No rows for variant '{variant}'.")
    return df, methods, keys


def draw_epochs(ax, df, methods, keys):
    """Task-1 accuracy (solid) and accuracy on the task being trained (dashed)
    against global epoch, with the task switches marked."""
    stages = sorted(df["stage"].unique())
    start = df.groupby("stage")["global_epoch_idx"].min()
    end = df.groupby("stage")["global_epoch_idx"].max()
    n_epochs = int(end.max())
    markevery = marker_every(n_epochs)
    task1 = df[df["method"] == TASK1_MARKER]

    for s in stages:   # task intervals
        if s % 2 == 0:
            ax.axvspan(start[s] - 0.5, end[s] + 0.5, color="0.5", alpha=0.10, lw=0, zorder=1)
        if s > stages[0]:
            ax.axvline(start[s] - 0.5, color="0.4", ls="--", lw=1.2, zorder=2)
        ax.text((start[s] + end[s]) / 2, 1.035, f"Task {s}", ha="center", va="bottom",
                fontsize=12, transform=ax.get_xaxis_transform())

    handles = []
    for z, key in enumerate(keys):
        color, zorder = COLORS[key], 3 + (len(keys) - z)
        chain = df[df["method"] == methods[key]]
        # Task-1 accuracy: shared task-1 phase, then this rule's chain.
        m, sem = mean_sem(pd.concat([task1, chain]), "test_acc_task1")
        ax.fill_between(m.index, m - sem, m + sem, color=color, alpha=0.22, lw=0,
                        zorder=zorder - 0.5)
        ax.plot(m.index, m, "-", color=color, lw=1.8, marker="o", markersize=MARKER_SIZE,
                markevery=markevery, zorder=zorder)
        handles.append(Line2D([], [], color=color, ls="-", lw=1.8,
                              label=f"Task 1 ({LABELS[key]})"))
        # Accuracy on the task being trained: one segment per task.
        for s in stages[1:]:
            m, sem = mean_sem(chain[chain["stage"] == s], "test_acc_current")
            ax.fill_between(m.index, m - sem, m + sem, color=color, alpha=0.22, lw=0,
                            zorder=zorder - 0.5)
            ax.plot(m.index, m, "--", color=color, lw=1.8, marker="o",
                    markersize=MARKER_SIZE, markevery=markevery, zorder=zorder)
        handles.append(Line2D([], [], color=color, ls="--", lw=1.8,
                              label=f"Current task ({LABELS[key]})"))

    ax.set_xlim(0.5, n_epochs + 0.5)
    ax.set_xlabel("Global epoch", fontsize=12)
    ax.set_ylabel("Test accuracy", fontsize=12)
    ax.xaxis.set_major_locator(MultipleLocator(10 if n_epochs >= 40 else 5))
    ax.yaxis.set_major_locator(MultipleLocator(0.1))
    ax.tick_params(labelsize=11)
    ax.legend(handles=handles, loc="lower left", fontsize=10.5, frameon=True,
              facecolor="white", framealpha=0.9, ncol=len(keys))
