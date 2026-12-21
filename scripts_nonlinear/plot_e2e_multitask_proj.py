#!/usr/bin/env python3
"""
Report for the gradient-projection pilot (run_e2e_multitask_proj.py) next to
the novelty / random / residual chains of run_e2e_multitask.py, restricted to
the sequences the pilot has. Writes to figs_testing/ by default:

  proj_test_epochs.png   test accuracy against global epoch for all chains, in
                         the style of Fig. 16c but as two panels: task 1 (top)
                         and the task being trained (bottom). Lines are means
                         over sequences, bands are mean +/- SEM.
  proj_test_rank.png     gpm: stored rank / input dimension of every linear
                         layer after each task, one panel per eps
  proj_test_tables.md    per stage: task-1 accuracy, mean accuracy on earlier
                         tasks, accuracy on the task just learned (and the
                         test MSE on earlier tasks), mean +/- SEM; the gpm
                         ranks per layer type; consistency checks
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder has its own src/

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from plot_cifar_mlp import pick_font, MARKER_SIZE, marker_every

TASK1_MARKER = "__task1__"
# label, colour, method name in the CSVs
CHAINS = [
    ("Novelty", "#0072B2", "score_c_norm"),
    ("Random", "#808080", "random"),
    ("Residual", "#D55E00", "score_a_norm"),
    ("Readout projection", "#009E73", "proj_head"),
    ("GPM 0.90", "#D9A9E0", "gpm_0.90"),
    ("GPM 0.95", "#A45BC0", "gpm_0.95"),
    ("GPM 0.99", "#4B1D73", "gpm_0.99"),
]
KEYS = ["seq_name", "method", "stage", "eval_task"]


def mean_sem(x):
    x = np.asarray(x, dtype=float)
    return x.mean(), (x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0)


def per_stage(df, value):
    """One row per (sequence, method, stage): ``value`` on task 1, averaged
    over the earlier tasks, and on the task just learned."""
    past = df[df["eval_task"] < df["stage"]]
    out = pd.DataFrame({
        "task1": past[past["eval_task"] == 1].set_index(KEYS[:3])[value],
        "past": past.groupby(KEYS[:3])[value].mean(),
        "current": df[df["eval_task"] == df["stage"]].set_index(KEYS[:3])[value],
    })
    return out.reset_index()


def draw_epochs(axes, ep, chains, stages):
    start = ep.groupby("stage")["global_epoch_idx"].min()
    end = ep.groupby("stage")["global_epoch_idx"].max()
    n_epochs = int(end.max())
    every = marker_every(n_epochs)
    task1 = ep[ep["method"] == TASK1_MARKER]
    for ax in axes:
        for s in stages:
            if s % 2 == 0:
                ax.axvspan(start[s] - 0.5, end[s] + 0.5, color="0.5", alpha=0.10, lw=0, zorder=1)
            if s > stages[0]:
                ax.axvline(start[s] - 0.5, color="0.4", ls="--", lw=1.2, zorder=2)
    for s in stages:
        axes[0].text((start[s] + end[s]) / 2, 1.03, f"Task {s}", ha="center", va="bottom",
                     fontsize=13, transform=axes[0].get_xaxis_transform())

    def line(ax, d, col, color, ls, z, label=None):
        g = d.groupby("global_epoch_idx")[col]
        m, sem = g.mean(), g.sem().fillna(0.0)
        ax.fill_between(m.index, m - sem, m + sem, color=color, alpha=0.18, lw=0, zorder=z - 0.5)
        ax.plot(m.index, m, ls, color=color, lw=1.8, marker="o", markersize=MARKER_SIZE,
                markevery=every, zorder=z, label=label)

    for z, (label, color, method) in enumerate(chains):
        chain = ep[ep["method"] == method]
        zo = 3 + len(chains) - z
        line(axes[0], pd.concat([task1, chain]), "test_acc_task1", color, "-", zo, label)
        for s in stages[1:]:
            line(axes[1], chain[chain["stage"] == s], "test_acc_current", color, "--", zo)
    axes[0].set_ylabel("Task-1 test accuracy")
    axes[1].set_ylabel("Test accuracy,\ntask being trained")
    axes[1].set_xlabel("Global epoch")
    for ax in axes:
        ax.set_xlim(0.5, n_epochs + 0.5)
        ax.xaxis.set_major_locator(MultipleLocator(10 if n_epochs >= 40 else 5))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
    axes[0].legend(loc="lower left", fontsize=10.5, frameon=True, facecolor="white",
                   framealpha=0.9, ncol=4)


def layer_kind(name):
    if name == "head":
        return "readout"
    return {"qkv": "attention qkv", "proj": "attention out", "fc1": "MLP fc1",
            "fc2": "MLP fc2"}[name.rsplit(".", 1)[1]]


def readout_basis_section(art_file, rank=50):
    """How much of the task-1 features lies outside the readout basis of
    proj_head, and how much of that is the mean feature vector. Uses the
    task-1 features saved by run_e2e_multitask.py --diagnostics (float16) and
    refits the centred PCA, so the numbers are those of the pilot up to the
    randomised PCA solver and the storage precision."""
    import torch
    from src.subspace import compute_pca
    from src.utils import set_seed
    art = torch.load(art_file, weights_only=False)
    ref = art["reference"][TASK1_MARKER][1]
    set_seed(0)
    train = ref["train"].double()
    M = torch.from_numpy(compute_pca(ref["train"].float(), rank)[0]).double()
    mu = train.mean(0)
    mu_out = mu - M @ (M.T @ mu)
    u = mu_out / mu_out.norm()
    md = ["## Readout basis and the mean feature vector", "",
          f"{art['seq_name']}, task-1 model. The basis M is the top {rank} directions of the "
          "centred PCA of the task-1 training features, while the projection acts on the "
          "uncentred features. The mean feature vector holds "
          f"{float(mu.pow(2).sum() / train.pow(2).sum(1).mean()):.3f} of the mean squared "
          f"feature norm, and {float(mu_out.pow(2).sum() / mu.pow(2).sum()):.3f} of its "
          "squared norm is outside span(M).", "",
          "| task-1 features | squared norm outside span(M) | of that, along the mean "
          "vector's outside part | outside if that one direction were added to M | "
          "centred features: outside span(M) |", "|---|---|---|---|---|"]
    for name in ("train", "test"):
        x = ref[name].double()
        r = x - x @ M @ M.T
        c = x - mu
        rc = c - c @ M @ M.T
        tot, out, along = x.pow(2).sum(), r.pow(2).sum(), (r @ u).pow(2).sum()
        md.append(f"| {name} ({len(x)}) | {float(out / tot):.3f} | {float(along / out):.3f} | "
                  f"{float((out - along) / tot):.3f} | "
                  f"{float(rc.pow(2).sum() / c.pow(2).sum()):.3f} |")
    md += ["", "Shares are of summed squared norms over the images (the check file reports "
           "the mean of the per-image share, which is slightly lower).", ""]
    return md


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--proj", default="results/nonlinear/proj_test/proj.csv")
    p.add_argument("--baseline", default="results/nonlinear/e2e_multitask/e2e_multitask.csv")
    p.add_argument("--out-dir", default="figs_testing")
    args = p.parse_args()
    proj, base = Path(args.proj), Path(args.baseline)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sib = lambda f, suffix: f.with_name(f.stem + suffix)

    acc_p = pd.read_csv(proj)
    seqs = sorted(acc_p["seq_name"].unique(), key=lambda s: int(s.rsplit("_s", 1)[1]))
    acc_b = pd.read_csv(base).merge(pd.read_csv(sib(base, "_loss.csv"))[KEYS + ["test_mse"]],
                                    on=KEYS, how="left")
    acc = pd.concat([acc_b[acc_b["seq_name"].isin(seqs)], acc_p], ignore_index=True)
    ep_p, ep_b = pd.read_csv(sib(proj, "_epoch.csv")), pd.read_csv(sib(base, "_epoch.csv"))
    ep_b = ep_b[ep_b["seq_name"].isin(seqs)]
    chains = [c for c in CHAINS if (acc["method"] == c[2]).any()]
    stages = sorted(acc["stage"].unique())
    md = [f"# Gradient-projection pilot: {len(seqs)} sequences "
          f"({seqs[0]} .. {seqs[-1]})", ""]

    # ---- consistency: is the task-1 model the one the other chains started from? ----
    k = ["seq_name", "epoch"]
    t1 = ep_p[ep_p["method"] == TASK1_MARKER].merge(
        ep_b[ep_b["method"] == TASK1_MARKER], on=k, suffixes=("", "_base"))
    cols = ["train_loss", "test_acc_task1", "test_acc_current"]
    same = all((t1[c] == t1[c + "_base"]).all() for c in cols)
    md += ["## Task-1 model", "",
           f"Task-1 training rows (loss and both accuracies, {len(t1)} sequence-epochs) "
           + ("are identical to the tracked CSV: every chain starts from the same task-1 model."
              if same else "DIFFER from the tracked CSV; largest differences: "
              + ", ".join(f"{c} {(t1[c] - t1[c + '_base']).abs().max():.2e}" for c in cols)),
           ""]

    # ---- figure: accuracy against epoch ----
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams["font.family"] = pick_font()
    plt.rcParams.update({"axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 8.6), sharex=True, constrained_layout=True)
    draw_epochs(axes, pd.concat([ep_b, ep_p[ep_p["method"] != TASK1_MARKER]]), chains, stages)
    f = out_dir / "proj_test_epochs.png"
    fig.savefig(f, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {f}")

    # ---- tables ----
    wide_acc, wide_mse = per_stage(acc, "acc"), per_stage(acc, "test_mse")
    fmt = lambda x, d=3: "{:.{d}f} ± {:.{d}f}".format(*mean_sem(x), d=d)
    md += ["## Accuracy after each task", "",
           f"Mean ± SEM over the {len(seqs)} sequences. Earlier tasks: mean over all tasks "
           "learned before the current one. The last column is the test MSE (softmax vs "
           "one-hot) averaged over the earlier tasks.", ""]
    for s in stages[1:]:
        md += [f"**After task {s}**", "",
               "| chain | task-1 acc | earlier-task acc | current-task acc | earlier-task MSE |",
               "|---|---|---|---|---|"]
        for label, _, method in chains:
            a = wide_acc[(wide_acc["method"] == method) & (wide_acc["stage"] == s)]
            m = wide_mse[(wide_mse["method"] == method) & (wide_mse["stage"] == s)]
            assert len(a) == len(seqs), (method, s, len(a))
            md.append(f"| {label} | {fmt(a['task1'])} | {fmt(a['past'])} | "
                      f"{fmt(a['current'])} | {fmt(m['past'], 4)} |")
        md.append("")

    # paired differences to random after the last task
    T = stages[-1]
    last = wide_acc[wide_acc["stage"] == T].set_index(["seq_name", "method"])
    md += [f"**Paired difference to the random chain after task {T}** "
           "(same sequences; mean ± SEM, number of sequences where the chain is better)", "",
           "| chain | task-1 acc | earlier-task acc | current-task acc |", "|---|---|---|---|"]
    for label, _, method in chains:
        if method == "random":
            continue
        cells = []
        for c in ("task1", "past", "current"):
            d = (last.xs(method, level="method")[c] - last.xs("random", level="method")[c])
            cells.append(f"{fmt(d)} ({int((d > 0).sum())}/{len(d)})")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("")

    # share of the gradient that survives the projection
    if "grad_kept" in acc_p:
        g = (acc_p[acc_p["stage"] > 1].drop_duplicates(KEYS[:3])
             .groupby(["method", "stage"])["grad_kept"].mean().unstack("stage"))
        md += ["## Share of the squared gradient norm left after projection", "",
               "Projected weights only, pooled over the steps of a stage, mean over sequences.",
               "", "| chain | " + " | ".join(f"task {s}" for s in g.columns) + " |",
               "|---|" + "---|" * len(g.columns)]
        md += [f"| {m} | " + " | ".join(f"{v:.3f}" for v in row) + " |"
               for m, row in zip(g.index, g.values)]
        md.append("")

    # ---- gpm ranks ----
    rank_f = sib(proj, "_rank.csv")
    if rank_f.exists():
        rk = pd.read_csv(rank_f)
        rk["kind"] = rk["layer"].map(layer_kind)
        rk["fill"] = rk["rank"] / rk["in_dim"]
        gp = rk[rk["method"].str.startswith("gpm")]
        md += ["## Stored rank against input dimension", "",
               "Mean over sequences and over the 12 blocks: stored rank / input dimension "
               "after each task (the largest single layer in brackets).", ""]
        for method in sorted(rk["method"].unique()):
            d = rk[rk["method"] == method]
            md += [f"**{method}**", "",
                   "| layer type | input dim | " + " | ".join(
                       f"after task {s}" for s in sorted(d["stage"].unique())) + " |",
                   "|---|---|" + "---|" * d["stage"].nunique()]
            for kind, dk in d.groupby("kind", sort=False):
                cells = []
                for s, ds in dk.groupby("stage"):
                    per_layer = ds.groupby("layer")["rank"].mean()
                    cells.append(f"{per_layer.mean():.0f} ({per_layer.max():.0f}) "
                                 f"= {ds['fill'].mean():.2f}")
                md.append(f"| {kind} | {int(dk['in_dim'].iloc[0])} | " + " | ".join(cells) + " |")
            md.append("")
        if len(gp):
            methods = sorted(gp["method"].unique())
            layers = list(dict.fromkeys(gp["layer"]))
            fig, axes = plt.subplots(1, len(methods), figsize=(5.2 * len(methods), 4.3),
                                     sharey=True, constrained_layout=True)
            cmap = plt.get_cmap("viridis_r")
            for ax, method in zip(np.atleast_1d(axes), methods):
                d = gp[gp["method"] == method]
                st = sorted(d["stage"].unique())
                for i, s in enumerate(st):
                    m = d[d["stage"] == s].groupby("layer")["fill"].mean().reindex(layers)
                    ax.plot(range(len(layers)), m.values, "-", lw=1.4, marker="o", markersize=3,
                            color=cmap(0.15 + 0.8 * i / max(1, len(st) - 1)),
                            label=f"after task {s}")
                ax.set_title(f"eps = {method.split('_')[1]}", fontsize=13)
                ax.set_xticks(range(1, len(layers), 4))
                ax.set_xticklabels([str(i) for i in range(len(layers) // 4)])
                ax.set_xlabel("Block (qkv, attention out, fc1, fc2); last point: readout")
                ax.set_ylim(0, 1.02)
            np.atleast_1d(axes)[0].set_ylabel("Stored rank / input dimension")
            np.atleast_1d(axes)[0].legend(fontsize=10, frameon=True, facecolor="white")
            f = out_dir / "proj_test_rank.png"
            fig.savefig(f, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {f}")

    art = sib(base, "_artifacts") / f"{seqs[0]}.pt"
    if art.exists():
        md += readout_basis_section(art)

    f = out_dir / "proj_test_tables.md"
    f.write_text("\n".join(md) + "\n")
    print(f"wrote {f}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
