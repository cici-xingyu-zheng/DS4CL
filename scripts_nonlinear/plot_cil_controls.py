#!/usr/bin/env python3
"""Plot the two-task CIL controls and pair methods at equal task-2 test MSE.

cil_controls.png connects epoch means. Bands show one SEM over sequences.
matched_loss.csv instead matches within each sequence and projection. For
each target, use the first downward crossing, linearly interpolating task-1
MSE between adjacent epochs. Skip targets outside either curve's range from
its initial loss to its minimum. Positive gain means less task-1 loss with
novelty. interaction.csv gives the GPM gain minus the unprojected gain
only where both can be computed for the same sequence and target.
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STYLES = {
    "random": ("Random", "#777777", "-"),
    "novelty": ("Novelty", "#0072B2", "-"),
    "random_bal": ("Balanced random", "#777777", "--"),
    "novelty_bal": ("Balanced novelty", "#0072B2", "--"),
    "random_matched": ("Count-matched random", "#D55E00", "-"),
}
PAIRS = [("random", "novelty"), ("random_bal", "novelty_bal"),
         ("random_matched", "novelty")]


def first_crossing(curve, target):
    """Task-1 MSE at the first attainment of target, in epoch order."""
    x = curve["mse_current"].to_numpy()
    y = curve["mse_task1"].to_numpy()
    hits = np.flatnonzero(x <= target)
    if not len(hits) or x[0] < target:
        return None
    i = hits[0]
    if x[i] == target:
        return y[i]
    weight = (target - x[i - 1]) / (x[i] - x[i - 1])
    return y[i - 1] + weight * (y[i] - y[i - 1])


def matched_loss(df, levels):
    rows = []
    for (seq, proj), group in df.sort_values("epoch").groupby(["seq_name", "projection"]):
        curves = {name: curve for name, curve in group.groupby("selection")}
        for control, method in PAIRS:
            for target in levels:
                a = first_crossing(curves[control], target)
                b = first_crossing(curves[method], target)
                if a is not None and b is not None:
                    rows.append((seq, proj, control, method, target, a, b, a - b))
    return pd.DataFrame(rows, columns=["seq_name", "projection", "control", "method",
                                      "mse_current", "control_mse_task1", "method_mse_task1", "gain"])


def paired_interactions(matched):
    """Compare gains only on common sequences and task-2 loss targets."""
    keys = ["seq_name", "control", "method", "mse_current"]
    wide = matched.pivot(index=keys, columns="projection", values="gain")
    pairs = wide.reindex(columns=["off", "gpm"]).dropna().reset_index()
    pairs["interaction"] = pairs["gpm"] - pairs["off"]
    return pairs


def plot(df, path):
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    for (acc, loss, side), proj in zip(axes, ("off", "gpm")):
        label = "No projection" if proj == "off" else "GPM"
        acc.set(title=f"{label} · New task", xlabel="Task 2 epoch", ylabel="CIL test accuracy",
                ylim=(-0.025, 1.025))
        loss.set(title=f"{label} · Retention", xlabel="Task 2 test MSE", ylabel="Task 1 test MSE")
        for name, (legend, color, ls) in STYLES.items():
            data = df[(df.projection == proj) & (df.selection == name)]
            by_epoch = data.groupby("epoch")
            kw = dict(label=legend, color=color, linestyle=ls, marker=".", markersize=4)
            loss.plot(by_epoch.mse_current.mean(), by_epoch.mse_task1.mean(), **kw)
            for ax, col in [(acc, "test_cil_current"), (side, "grad_kept")]:
                if col == "grad_kept" and proj == "off":
                    continue
                mean, sem = by_epoch[col].mean(), by_epoch[col].sem()
                ax.plot(mean.index, mean, **kw)
                ax.fill_between(mean.index, mean - sem, mean + sem, color=color, alpha=0.12)
    axes[0, 2].axis("off")
    n = df.seq_name.nunique()
    axes[0, 2].legend(*axes[0, 0].get_legend_handles_labels(), loc="center",
                      title=f"{n} sequences · mean ± SEM" if n > 1 else "One sequence")
    axes[1, 2].set(title="GPM · Gradient retained", xlabel="Task 2 epoch",
                   ylabel="Fraction of squared gradient norm")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--outdir", required=True, type=Path)
    p.add_argument("--levels", nargs="+", type=float, default=[.001, .002, .005, .01, .02, .03],
                   help="Task-2 test MSE targets for paired interpolation")
    args = p.parse_args()
    df = pd.read_csv(args.input)
    keys = ["seq_name", "projection", "selection", "epoch"]
    if (df.empty or df[keys].isna().any().any() or df.duplicated(keys).any()
            or set(df.selection) != set(STYLES)
            or set(df.projection) != {"off", "gpm"}
            or set(df.epoch) != set(range(df.epoch.nunique()))
            or len(df) != df[keys].nunique().prod()
            or not np.isfinite(df[["mse_task1", "mse_current"]]).all().all()):
        p.error("Expected a complete grid of sequences, projections, selections and epochs with finite MSE")
    args.outdir.mkdir(parents=True, exist_ok=True)
    plot(df, args.outdir / "cil_controls.png")
    matched = matched_loss(df, sorted(set(args.levels)))
    matched.to_csv(args.outdir / "matched_loss.csv", index=False)
    pairs = paired_interactions(matched)
    pairs.to_csv(args.outdir / "interaction.csv", index=False)
    print(f"Saved figure, {len(matched)} matches and {len(pairs)} interactions to {args.outdir}")


if __name__ == "__main__":
    main()
