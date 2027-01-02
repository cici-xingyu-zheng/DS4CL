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
    ("Freeze only", "#E6AB02", "freeze_only"),
    ("Novelty + GPM 0.95", "#003A5D", "novelty_gpm_0.95"),
    ("Residual + GPM 0.95", "#7A2E00", "residual_gpm_0.95"),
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


def draw_epochs(axes, ep, chains, stages, cols=("test_acc_task1", "test_acc_current"),
                what="test accuracy"):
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
        line(axes[0], pd.concat([task1, chain]), cols[0], color, "-", zo, label)
        for s in stages[1:]:
            line(axes[1], chain[chain["stage"] == s], cols[1], color, "--", zo)
    axes[0].set_ylabel(f"Task-1 {what}")
    axes[1].set_ylabel(f"{what.capitalize()},\ntask being trained")
    axes[1].set_xlabel("Global epoch")
    for ax in axes:
        ax.set_xlim(0.5, n_epochs + 0.5)
        ax.xaxis.set_major_locator(MultipleLocator(10 if n_epochs >= 40 else 5))
        ax.yaxis.set_major_locator(MultipleLocator(0.1))
    if len(chains) > 5:
        axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.11), fontsize=10.0,
                       frameon=True, facecolor="white", framealpha=0.95, ncol=4)
    else:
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
    p.add_argument("--prefix", default="proj_test", help="prefix of the output file names")
    p.add_argument("--title", default="Gradient-projection pilot")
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
    md = [f"# {args.title}: {len(seqs)} sequences "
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
    f = out_dir / f"{args.prefix}_epochs.png"
    fig.savefig(f, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {f}")

    # ---- tables ----
    wide_acc, wide_mse = per_stage(acc, "acc"), per_stage(acc, "test_mse")
    wide = wide_acc.merge(wide_mse, on=KEYS[:3], suffixes=("", "_mse"))
    if "grad_kept" in acc_p:
        wide = wide.merge(acc_p.drop_duplicates(KEYS[:3])[KEYS[:3] + ["grad_kept"]],
                          on=KEYS[:3], how="left")
    label_of = {m: l for l, _, m in chains}
    fmt = lambda x, d=3: "{:.{d}f} ± {:.{d}f}".format(*mean_sem(x), d=d)
    T = stages[-1]

    def paired(a, b, col, stage):
        """Per-sequence difference chain a minus chain b of a column at a stage."""
        w = wide[wide["stage"] == stage].set_index(["seq_name", "method"])[col]
        return (w.xs(a, level="method") - w.xs(b, level="method")).dropna()

    def signs(d):
        return f"{int((d > 0).sum())}/{int((d < 0).sum())}/{int((d == 0).sum())}"

    md += ["## Accuracy and test loss after each task", "",
           f"Mean ± SEM over the {len(seqs)} sequences. Earlier tasks: mean over all tasks "
           "learned before the current one. Loss: test MSE between the softmax output and the "
           "one-hot target.", ""]
    for s in stages[1:]:
        md += [f"**After task {s}**", "",
               "| chain | task-1 acc | earlier-task acc | current-task acc | task-1 loss | "
               "earlier-task loss | current-task loss |", "|---|---|---|---|---|---|---|"]
        for label, _, method in chains:
            a = wide[(wide["method"] == method) & (wide["stage"] == s)]
            assert len(a) == len(seqs), (method, s, len(a))
            md.append(f"| {label} | {fmt(a['task1'])} | {fmt(a['past'])} | {fmt(a['current'])} | "
                      f"{fmt(a['task1_mse'], 4)} | {fmt(a['past_mse'], 4)} | "
                      f"{fmt(a['current_mse'], 4)} |")
        md.append("")

    # paired differences to random after the last task
    md += [f"**Paired difference to the random chain after task {T}** "
           "(same sequences; mean ± SEM; sequences better / worse / equal)", "",
           "| chain | task-1 acc | earlier-task acc | current-task acc |", "|---|---|---|---|"]
    for label, _, method in chains:
        if method == "random":
            continue
        cells = []
        for c in ("task1", "past", "current"):
            d = paired(method, "random", c, T)
            cells.append(f"{fmt(d)} ({signs(d)})")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("")

    # ---- gpm against the freeze-only control ----
    present = set(acc["method"])
    if "freeze_only" in present:
        md += ["## How much of the GPM advantage over random is left against freeze_only", "",
               "Paired over sequences, mean ± SEM. 'Share left' is the mean of (GPM − "
               "freeze_only) divided by the mean of (GPM − random): the part of GPM's gain "
               "over the random chain that the projection adds on top of freezing the "
               "unprotected parameters. Loss differences are reductions (positive = lower "
               "loss than the reference).", ""]
        for col, name, sign in (("task1", "task-1 accuracy", 1), ("past", "earlier-task accuracy", 1),
                                ("current", "current-task accuracy", 1),
                                ("task1_mse", "task-1 loss", -1),
                                ("past_mse", "earlier-task loss", -1)):
            md += [f"**{name}**", "",
                   "| after task | chain | freeze_only − random | GPM − random | "
                   "GPM − freeze_only (better/worse/equal) | share left |",
                   "|---|---|---|---|---|---|"]
            d_ = 4 if col.endswith("mse") else 3
            for s in stages[1:]:
                fr = sign * paired("freeze_only", "random", col, s)
                for g in [m for m in ("gpm_0.90", "gpm_0.95") if m in present]:
                    gr, gf = sign * paired(g, "random", col, s), sign * paired(g, "freeze_only", col, s)
                    share = (f"{gf.mean() / gr.mean():.2f}" if col != "current"
                             and abs(gr.mean()) > 1e-9 else "–")
                    md.append(f"| {s} | {label_of[g]} | {fmt(fr, d_)} | {fmt(gr, d_)} | "
                              f"{fmt(gf, d_)} ({signs(gf)}) | {share} |")
            md.append("")

    # ---- selection + gpm against gpm on the random subset ----
    ref = "gpm_0.95"
    sel = [m for m in ("novelty_gpm_0.95", "residual_gpm_0.95") if m in present]
    if sel and ref in present:
        md += [f"## Selection + GPM against GPM on the random subset (eps 0.95)", "",
               f"Chain minus {label_of[ref]}, paired over the {len(seqs)} sequences: mean ± SEM "
               "and the number of sequences in which the difference is positive / negative / "
               "zero. Gradient kept: share of the squared gradient norm of the projected "
               "weights left after projection, pooled over the steps of the stage.", ""]
        for m in sel:
            md += [f"**{label_of[m]}**", "",
                   "| after task | task-1 acc | earlier-task acc | current-task acc | "
                   "gradient kept | gradient kept (chain / reference) |",
                   "|---|---|---|---|---|---|"]
            for s in stages[1:]:
                cells = []
                for c in ("task1", "past", "current", "grad_kept"):
                    d = paired(m, ref, c, s)
                    cells.append(f"{fmt(d)} ({signs(d)})")
                w = wide[wide["stage"] == s].set_index("method")["grad_kept"]
                cells.append(f"{w[m].mean():.3f} / {w[ref].mean():.3f}")
                md.append(f"| {s} | " + " | ".join(cells) + " |")
            md.append("")
        # class balance of the selected subsets
        sub = acc_p[(acc_p["stage"] > 1)].drop_duplicates(KEYS[:3])
        g = sub.groupby(["method", "stage"])["min_class_selected"].agg(["mean", "min"])
        n_sel = int(sub["n_selected"].iloc[0])
        md += ["**Smallest class in the training subset** "
               f"(of {n_sel} selected images, {n_sel // 5} per class if balanced; mean over "
               "sequences, lowest in brackets)", "",
               "| chain | " + " | ".join(f"task {s}" for s in stages[1:]) + " |",
               "|---|" + "---|" * (len(stages) - 1)]
        for m in [ref] + sel:
            md.append(f"| {label_of[m]} | " + " | ".join(
                f"{g.loc[(m, s), 'mean']:.0f} ({g.loc[(m, s), 'min']:.0f})"
                for s in stages[1:]) + " |")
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
               for m, row in zip(g.index, g.values) if not np.isnan(row).all()]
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
            f = out_dir / f"{args.prefix}_rank.png"
            fig.savefig(f, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"wrote {f}")

    art = sib(base, "_artifacts") / f"{seqs[0]}.pt"
    if art.exists() and (acc_p["method"] == "proj_head").any():
        md += readout_basis_section(art)

    f = out_dir / f"{args.prefix}_tables.md"
    f.write_text("\n".join(md) + "\n")
    print(f"wrote {f}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
