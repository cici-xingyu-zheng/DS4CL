#!/usr/bin/env python3
"""
Helper module for plot_e2e_multitask_figure.py (not run directly): retention
over a task sequence in the end-to-end multi-task sweep, from one or more main
CSVs of run_e2e_multitask.py. The panels it can draw, each against the index of
the task that has just been learned:

  (a) task-1 test accuracy relative to random selection
  (b) average test accuracy on all earlier tasks, relative to random selection
  (c) test accuracy on the task just learned, for each selection rule

In (a) and (b) the gap is method minus random on the same sequence, so
positive values mean better retention (for the per-class variants, random is
the stratified baseline ``random_bal`` when it is available). Points are
means over sequences and error bars are 95% confidence intervals (1.96 SEM).
In (c) the points of the three rules are offset horizontally for visibility;
all belong to the integer task index. Selection rules are compared at a fixed
budget and number of epochs, not at matched current-task accuracy; panel (c)
shows how close the current-task accuracies are.
"""


import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
from matplotlib.ticker import MultipleLocator

# Same colours as plot_cifar_mlp.py
COLORS = {"novelty": "#0072B2", "residual": "#D55E00", "random": "#808080"}
LABELS = {"novelty": "Novelty", "residual": "Residual", "random": "Random"}
X_TICK_LABEL_SIZE = 13   # integer task indices
Y_TICK_LABEL_SIZE = 11   # decimals; same size as in plot_e2e_multitask_epochs.py

VARIANTS = {
    "raw": {"novelty": "score_c", "residual": "score_a", "random": "random"},
    "norm": {"novelty": "score_c_norm", "residual": "score_a_norm", "random": "random"},
    # top fraction within each class instead of over the whole task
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


def per_stage(df: pd.DataFrame, value: str = "acc") -> pd.DataFrame:
    """One row per (sequence, method, stage): the column ``value`` (accuracy
    by default) on task 1, averaged over the earlier tasks, and on the
    current task."""
    rows = []
    for (seq, method, stage), g in df.groupby(["seq_name", "method", "stage"]):
        acc = g.set_index("eval_task")[value]
        rows.append({"seq_name": seq, "method": method, "stage": stage,
                     "task1": acc[1], "current": acc[stage],
                     "past": acc[acc.index < stage].mean() if stage > 1 else np.nan})
    return pd.DataFrame(rows)


def mean_ci(s: pd.Series):
    return s.mean(), 1.96 * s.sem()


# metric -> (name in the panel titles, y label, sign of the gap). The sign is
# chosen so that a positive gap always means better retention than random.
METRICS = {"acc": ("accuracy", "Accuracy gap (method $-$ random)", 1.0),
           "loss": ("test loss", "Test loss gap (random $-$ method)", -1.0)}
GAP_PANELS = {"task1": "Task-1 {} vs. random",
              "past": "Average past-task {} vs. random"}


def load_stages(paths, variant: str, value: str = "acc"):
    """Read main CSV(s) and return (wide, methods, keys, n_seq): per-stage
    values of the column ``value`` (accuracy by default; ``test_mse`` for the
    ``{stem}_loss.csv`` of analyze_e2e_multitask_loss.py) as
    {quantity: [sequence x stage] by method}, the method names of the variant,
    the scored rules present, and the number of sequences."""
    df = pd.concat([pd.read_csv(f) for f in paths], ignore_index=True)
    df = df.drop_duplicates(["seq_name", "method", "stage", "eval_task"])
    st = per_stage(df, value)
    methods = resolve(variant, set(st["method"]))
    keys = [k for k in ("novelty", "residual") if (st["method"] == methods[k]).any()]
    if not keys or not (st["method"] == methods["random"]).any():
        raise SystemExit(f"Need a random baseline and the '{variant}' scores in the CSV.")
    wide = {c: st.pivot_table(index=["seq_name", "stage"], columns="method", values=c)
            for c in ("task1", "past", "current")}
    return wide, methods, keys, st["seq_name"].nunique()


def draw_gap_panel(ax, wide, methods, keys, col: str, metric: str = "acc"):
    """Gap to random selection (``col``: "task1" or "past") against the number
    of tasks learned. ``metric`` names what ``wide`` holds: the gap is method
    minus random for "acc" and random minus method for "loss", so a positive
    gap is better retention in both cases."""
    name, ylabel, sign = METRICS[metric]
    stages = sorted(s for s in wide[col].index.get_level_values("stage").unique() if s > 1)
    for k in keys:
        gap = sign * (wide[col][methods[k]] - wide[col][methods["random"]])
        stats = [mean_ci(gap.xs(s, level="stage")) for s in stages]
        ax.errorbar(stages, [m for m, _ in stats],
                    yerr=[c for _, c in stats], color=COLORS[k], marker="o", ms=5,
                    lw=1.8, capsize=3, label=LABELS[k])
    ax.axhline(0, color="black", lw=1.0)
    ax.set_xlabel("Tasks learned")
    ax.set_ylabel(ylabel)
    ax.set_title(GAP_PANELS[col].format(name))
    ax.xaxis.set_major_locator(MultipleLocator(1))
    ax.legend(fontsize=10, frameon=True, facecolor="white")
