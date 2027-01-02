#!/usr/bin/env python3
"""
Report for the class-incremental pilot (run_e2e_multitask.py and
run_e2e_multitask_proj.py with --head class), with the shared-head results of
the same sequences alongside. Writes to figs_testing/ by default:

  cil_test_epochs_cil.png  class-incremental test accuracy against global
  cil_test_epochs_til.png  epoch, and the same for task-incremental accuracy,
                           in the style of Fig. 16c as two panels: task 1 (top)
                           and the task being trained (bottom). Means over
                           sequences, bands mean +/- SEM.
  cil_test_tables.md       per stage: task-1, mean earlier-task and
                           current-task accuracy of both kinds; five-task
                           averages; the fraction of earlier-task test images
                           predicted as a class of the newest task; paired
                           comparisons; the shared-head numbers; average
                           accuracy after each stage, final accuracy per
                           task and average forgetting.
  cil_test_avg_cil.png     average accuracy over the tasks learned so far
  cil_test_avg_til.png     against the number of tasks learned, one line per
                           chain (dashed: shared head, same sequences)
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

from plot_cifar_mlp import pick_font
from plot_e2e_multitask_proj import TASK1_MARKER, KEYS, mean_sem, per_stage, draw_epochs

# label, colour, method name in the CSVs
CHAINS = [
    ("Random", "#808080", "random"),
    ("Novelty", "#0072B2", "score_c_norm"),
    ("Bal. random", "#B0B0B0", "random_bal"),
    ("Bal. novelty", "#56B4E9", "score_c_norm_bal"),
    ("Residual", "#D55E00", "score_a_norm"),
    ("GPM 0.95", "#A45BC0", "gpm_0.95"),
    ("Novelty + GPM 0.95", "#003A5D", "novelty_gpm_0.95"),
    ("Bal. random + GPM 0.95", "#CC79A7", "random_bal_gpm_0.95"),
    ("Bal. novelty + GPM 0.95", "#009E73", "novelty_bal_gpm_0.95"),
]
PAIRS = [
    ("score_c_norm", "random"),
    ("score_c_norm_bal", "random_bal"),
    ("score_a_norm", "random"),
    ("gpm_0.95", "random"),
    ("novelty_gpm_0.95", "gpm_0.95"),
    ("novelty_bal_gpm_0.95", "random_bal_gpm_0.95"),
    ("novelty_bal_gpm_0.95", "gpm_0.95"),
    ("novelty_bal_gpm_0.95", "novelty_gpm_0.95"),
]
KINDS = [("acc_cil", "class-incremental"), ("acc_til", "task-incremental")]


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--cil", default="results/nonlinear/cil_test/cil.csv")
    p.add_argument("--cil-proj", default="results/nonlinear/cil_test/cil_proj.csv")
    p.add_argument("--shared", default="results/nonlinear/e2e_multitask/e2e_multitask.csv")
    p.add_argument("--shared-proj", default="results/nonlinear/proj_full/proj.csv")
    p.add_argument("--no-shared", action="store_true",
                   help="Skip shared-head reference comparison even if files exist")
    p.add_argument("--out-dir", default="figs_testing")
    p.add_argument("--prefix", default="cil_test")
    p.add_argument("--title", default="Class-incremental pilot")
    args = p.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sib = lambda f, suffix: Path(f).with_name(Path(f).stem + suffix)

    acc_a, acc_b = pd.read_csv(args.cil), pd.read_csv(args.cil_proj)
    ep_a, ep_b = pd.read_csv(sib(args.cil, "_epoch.csv")), pd.read_csv(sib(args.cil_proj, "_epoch.csv"))
    acc = pd.concat([acc_a, acc_b], ignore_index=True)
    seqs = sorted(acc_a["seq_name"].unique(), key=lambda s: int(s.rsplit("_s", 1)[1]))
    assert set(acc_b["seq_name"]) == set(seqs)
    chains = [c for c in CHAINS if (acc["method"] == c[2]).any()]
    label_of = {m: l for l, _, m in chains}
    stages = sorted(acc["stage"].unique())
    T, C = stages[-1], 5
    n = len(seqs)
    fmt = lambda x, d=3: "{:.{d}f} ± {:.{d}f}".format(*mean_sem(x), d=d)
    signs = lambda d: f"{int((d > 0).sum())}/{int((d < 0).sum())}/{int((d == 0).sum())}"
    md = [f"# {args.title}: {n} sequences ({seqs[0]} .. {seqs[-1]})", ""]

    # ---- the two scripts must start their chains from the same task-1 model ----
    cols = ["train_loss", "test_cil_task1", "test_til_task1", "test_cil_current",
            "test_til_current"]
    t1 = ep_a[ep_a["method"] == TASK1_MARKER].merge(
        ep_b[ep_b["method"] == TASK1_MARKER], on=["seq_name", "epoch"], suffixes=("", "_b"))
    same = all((t1[c] == t1[c + "_b"]).all() for c in cols)
    md += ["## Task-1 model", "",
           f"Task-1 training rows of the two scripts ({len(t1)} sequence-epochs: loss and four "
           f"accuracies) " + (f"are identical: all {len(chains)} chains start from the same task-1 model."
                             if same else "DIFFER: "
                             + ", ".join(f"{c} {(t1[c] - t1[c + '_b']).abs().max():.2e}" for c in cols)),
           ""]
    s1 = acc[(acc["stage"] == 1) & (acc["method"] == chains[0][2])]
    md += [f"After task 1: class-incremental accuracy {fmt(s1['acc_cil'])}, "
           f"task-incremental {fmt(s1['acc_til'])} (the same by construction with one task).", ""]

    # ---- figures ----
    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams["font.family"] = pick_font()
    plt.rcParams.update({"axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12})
    ep = pd.concat([ep_a, ep_b[ep_b["method"] != TASK1_MARKER]], ignore_index=True)
    for key, name in (("cil", "class-incremental"), ("til", "task-incremental")):
        fig, axes = plt.subplots(2, 1, figsize=(11.5, 8.6), sharex=True, constrained_layout=True)
        draw_epochs(axes, ep, chains, stages, cols=(f"test_{key}_task1", f"test_{key}_current"),
                    what=f"{name} test accuracy")
        for ax in axes:
            ax.set_ylim(-0.03, 1.03)
        f = out_dir / f"{args.prefix}_epochs_{key}.png"
        fig.savefig(f, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {f}")

    # ---- per-stage tables ----
    wide = {k: per_stage(acc, k) for k in ("acc_cil", "acc_til", "test_mse", "frac_newest")}

    def cell(k, method, stage, col):
        a = wide[k][(wide[k]["method"] == method) & (wide[k]["stage"] == stage)]
        assert len(a) == n, (k, method, stage, len(a))
        return a[col]

    md += ["## Accuracy after each task", "",
           f"Mean ± SEM over the {n} sequences. Class-incremental (CIL): argmax over the outputs "
           "of all tasks seen so far. Task-incremental (TIL): argmax over the task's own five "
           "outputs. Earlier tasks: mean over all tasks learned before the current one.", ""]
    for s in stages[1:]:
        md += [f"**After task {s}**", "",
               "| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | "
               "TIL current |", "|---|---|---|---|---|---|---|"]
        for label, _, m in chains:
            md.append(f"| {label} | " + " | ".join(
                fmt(cell(k, m, s, c)) for k, _ in KINDS for c in ("task1", "past", "current"))
                + " |")
        md.append("")

    # five-task average after the last task
    last = acc[acc["stage"] == T]
    avg = last.groupby(["seq_name", "method"])[["acc_cil", "acc_til"]].mean()
    md += [f"**Average over the five tasks after task {T}**", "",
           "| chain | CIL | TIL |", "|---|---|---|"]
    for label, _, m in chains:
        a = avg.xs(m, level="method")
        md.append(f"| {label} | {fmt(a['acc_cil'])} | {fmt(a['acc_til'])} |")
    md.append("")

    # test loss
    md += ["## Test loss after each task", "",
           "MSE between the softmax over all 25 outputs and the one-hot target, mean over "
           "samples and outputs (so 1/5 of the shared-head scale for the same per-sample "
           "squared error).", ""]
    for s in stages[1:]:
        md += [f"**After task {s}**", "", "| chain | task 1 | earlier | current |",
               "|---|---|---|---|"]
        for label, _, m in chains:
            md.append(f"| {label} | " + " | ".join(
                fmt(cell("test_mse", m, s, c), 4) for c in ("task1", "past", "current")) + " |")
        md.append("")

    # ---- collapse onto the newest task ----
    md += ["## Earlier-task test images predicted as a class of the task just learned", "",
           "Fraction of the test images of earlier tasks whose class-incremental prediction "
           "(argmax over all seen outputs) is one of the five classes of the task just "
           "learned; 1 means every earlier-task image is assigned to the newest task. Mean ± "
           "SEM over sequences; 'earlier' is the mean over all earlier tasks.", ""]
    for col, name in (("task1", "Task-1 images"), ("past", "All earlier tasks")):
        md += [f"**{name}**", "",
               "| chain | " + " | ".join(f"after task {s}" for s in stages[1:]) + " |",
               "|---|" + "---|" * (len(stages) - 1)]
        for label, _, m in chains:
            md.append(f"| {label} | " + " | ".join(
                fmt(cell("frac_newest", m, s, col)) for s in stages[1:]) + " |")
        md.append("")
    # where the earlier-task errors go after the last task
    e = last[last["eval_task"] < T].copy()
    e["err"] = 1.0 - e["acc_cil"]
    g = e.groupby(["seq_name", "method"])[["err", "frac_newest", "acc_til"]].mean()
    md += [f"**Earlier tasks after task {T}: error and where it goes**", "",
           "| chain | CIL error | predicted as newest task | error not to the newest task | "
           "TIL error | sequences with newest-task fraction > 0.9 |", "|---|---|---|---|---|---|"]
    for label, _, m in chains:
        a = g.xs(m, level="method")
        md.append(f"| {label} | {fmt(a['err'])} | {fmt(a['frac_newest'])} | "
                  f"{fmt(a['err'] - a['frac_newest'])} | {fmt(1 - a['acc_til'])} | "
                  f"{int((a['frac_newest'] > 0.9).sum())}/{n} |")
    md.append("")

    # range over sequences and build-up within a stage
    t1 = last[last["eval_task"] == 1].set_index(["seq_name", "method"])["frac_newest"]
    fe = ep[ep["stage"] > 1].groupby(["method", "epoch"])["frac_newest_task1"].mean()
    md += [f"**Task-1 images assigned to the newest task: range over sequences after task {T}, "
           "and build-up over the epochs of a stage (mean over tasks 2 to 5 and sequences)**", "",
           "| chain | lowest sequence | highest sequence | after epoch 1 | after epoch 5 | "
           "after epoch 15 |", "|---|---|---|---|---|---|"]
    for label, _, m in chains:
        a = t1.xs(m, level="method")
        md.append(f"| {label} | {a.min():.3f} | {a.max():.3f} | "
                  + " | ".join(f"{fe[(m, e_)]:.3f}" for e_ in (1, 5, 15)) + " |")
    md.append("")
    # rebound of task-1 accuracy when the next task starts
    md += ["**Task-1 CIL accuracy at the end of a stage and after the first epoch of the next** "
           "(mean over sequences)", "",
           "| chain | " + " | ".join(f"end of task {s} → epoch 1 of task {s + 1}"
                                    for s in stages[1:-1]) + " |",
           "|---|" + "---|" * (len(stages) - 2)]
    for label, _, m in chains:
        d = ep[ep["method"] == m]
        cells = []
        for s in stages[1:-1]:
            a_ = d[(d["stage"] == s) & (d["epoch"] == d["epoch"].max())]["test_cil_task1"].mean()
            b_ = d[(d["stage"] == s + 1) & (d["epoch"] == 1)]["test_cil_task1"].mean()
            cells.append(f"{a_:.3f} → {b_:.3f}")
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md.append("")

    # ---- how well each task is learned, and how much of it is kept ----
    cur = acc[(acc["stage"] > 1) & (acc["eval_task"] == acc["stage"])]
    mid = [s for s in stages[1:-1]]
    learned = acc[(acc["eval_task"] == acc["stage"]) & acc["stage"].isin(mid)]
    kept = last[last["eval_task"].isin(mid)]
    lastep = ep[(ep["stage"] > 1) & (ep["epoch"] == ep["epoch"].max())]
    md += ["## Learning of the current task", "",
           f"Over the {len(cur) // len(chains)} task runs of each chain (tasks 2 to {T}, {n} "
           "sequences): number with current-task accuracy below 0.90 / below 0.80; training "
           "loss after the last epoch; accuracy of tasks 2 to "
           f"{T - 1} when just learned and after task {T}; correlation of current-task TIL "
           "accuracy with the size of the smallest class in the training subset.", "",
           "| chain | TIL < 0.90 / < 0.80 | CIL < 0.90 / < 0.80 | final training loss | "
           "CIL learned → end | TIL learned → end | r(smallest class, TIL) |",
           "|---|---|---|---|---|---|---|"]
    for label, _, m in chains:
        c, l, k = cur[cur["method"] == m], learned[learned["method"] == m], kept[kept["method"] == m]
        r = np.corrcoef(c["min_class_selected"], c["acc_til"])[0, 1]
        md.append(f"| {label} | {int((c['acc_til'] < .9).sum())} / {int((c['acc_til'] < .8).sum())} | "
                  f"{int((c['acc_cil'] < .9).sum())} / {int((c['acc_cil'] < .8).sum())} | "
                  f"{lastep[lastep['method'] == m]['train_loss'].mean():.4f} | "
                  f"{l['acc_cil'].mean():.3f} → {k['acc_cil'].mean():.3f} | "
                  f"{l['acc_til'].mean():.3f} → {k['acc_til'].mean():.3f} | {r:.2f} |")
    md.append("")
    md += ["Current-task accuracy after each task (mean ± SEM):", "",
           "| chain | kind | " + " | ".join(f"task {s}" for s in stages[1:]) + " |",
           "|---|---|" + "---|" * (len(stages) - 1)]
    for label, _, m in chains:
        for k, kname in (("acc_cil", "CIL"), ("acc_til", "TIL")):
            md.append(f"| {label} | {kname} | " + " | ".join(
                fmt(cell(k, m, s, "current")) for s in stages[1:]) + " |")
    md.append("")

    # ---- paired comparisons ----
    md += ["## Paired comparisons", "",
           f"First chain minus second, paired over the {n} sequences: mean ± SEM and the number "
           "of sequences in which the difference is positive / negative / zero.", ""]
    for a, b in PAIRS:
        if a not in label_of or b not in label_of:
            continue
        md += [f"**{label_of[a]} − {label_of[b]}**", "",
               "| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | "
               "TIL earlier | TIL current |", "|---|---|---|---|---|---|---|"]
        for s in stages[1:]:
            cells = []
            for k, _ in KINDS:
                w = wide[k][wide[k]["stage"] == s].set_index(["seq_name", "method"])
                for c in ("task1", "past", "current"):
                    d = w[c].xs(a, level="method") - w[c].xs(b, level="method")
                    cells.append(f"{fmt(d)} ({signs(d)})")
            md.append(f"| {s} | " + " | ".join(cells) + " |")
        d = avg.xs(a, level="method") - avg.xs(b, level="method")
        md += ["", f"Five-task average after task {T}: CIL {fmt(d['acc_cil'])} "
               f"({signs(d['acc_cil'])}), TIL {fmt(d['acc_til'])} ({signs(d['acc_til'])}).", ""]

    # ---- training subsets and projection ----
    sub = acc[acc["stage"] > 1].drop_duplicates(KEYS[:3])
    g = sub.groupby(["method", "stage"])["min_class_selected"].agg(["mean", "min"])
    n_sel = int(sub["n_selected"].iloc[0])
    md += ["## Training subsets", "",
           f"Smallest class among the {n_sel} selected images ({n_sel // C} if balanced): mean "
           "over sequences, lowest in brackets.", "",
           "| chain | " + " | ".join(f"task {s}" for s in stages[1:]) + " |",
           "|---|" + "---|" * (len(stages) - 1)]
    for label, _, m in chains:
        md.append(f"| {label} | " + " | ".join(
            f"{g.loc[(m, s), 'mean']:.0f} ({g.loc[(m, s), 'min']:.0f})" for s in stages[1:]) + " |")
    md.append("")
    gk = (acc_b[acc_b["stage"] > 1].drop_duplicates(KEYS[:3])
          .groupby(["method", "stage"])["grad_kept"].mean().unstack("stage"))
    md += ["Share of the squared gradient norm of the projected weights left after projection "
           "(pooled over the steps of a stage, mean over sequences):", "",
           "| chain | " + " | ".join(f"task {s}" for s in gk.columns) + " |",
           "|---|" + "---|" * len(gk.columns)]
    md += [f"| {label_of.get(m, m)} | " + " | ".join(f"{v:.3f}" for v in row) + " |"
           for m, row in zip(gk.index, gk.values)]
    md.append("")
    rank_f = sib(args.cil_proj, "_rank.csv")
    if rank_f.exists():
        rk = pd.read_csv(rank_f)
        rk["fill"] = rk["rank"] / rk["in_dim"]
        rk["kind"] = np.where(rk["layer"] == "head", "readout", "backbone linear layers")
        r = rk.groupby(["method", "kind", "stage"])["fill"].mean().unstack("stage")
        md += ["Stored rank / input dimension (mean over layers and sequences):", "",
               "| chain | layers | " + " | ".join(f"after task {s}" for s in r.columns) + " |",
               "|---|---|" + "---|" * len(r.columns)]
        md += [f"| {label_of.get(m, m)} | {k} | " + " | ".join(f"{v:.2f}" for v in row) + " |"
               for (m, k), row in zip(r.index, r.values)]
        md.append("")

    # ---- shared head, same sequences (optional when reference CSVs are unavailable) ----
    has_shared = (not args.no_shared and Path(args.shared).exists()
                  and Path(args.shared_proj).exists())
    if has_shared:
        sh = pd.concat([pd.read_csv(args.shared), pd.read_csv(args.shared_proj)], ignore_index=True)
        sh = sh[sh["seq_name"].isin(seqs) & sh["method"].isin(label_of)]
        ws = per_stage(sh, "acc")
        md += ["## Shared head, same sequences", "",
               f"The same {n} sequences with the shared five-output head (tracked CSVs for random, "
               "novelty and residual; results/nonlinear/proj_full for the GPM chains). With a "
               "shared head there is one accuracy: argmax over the five outputs. The class-mode "
               "columns are repeated for comparison.", ""]
        for s in stages[1:]:
            md += [f"**After task {s}**", "",
                   "| chain | shared task 1 | shared earlier | shared current | CIL task 1 | "
                   "CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |",
                   "|---|---|---|---|---|---|---|---|---|---|"]
            for label, _, m in chains:
                a = ws[(ws["method"] == m) & (ws["stage"] == s)]
                assert len(a) == n, (m, s, len(a))
                md.append(f"| {label} | " + " | ".join(
                    [fmt(a[c]) for c in ("task1", "past", "current")]
                    + [fmt(cell(k, m, s, c)) for k, _ in KINDS for c in ("task1", "past", "current")])
                    + " |")
            md.append("")
        cs = sh[(sh["stage"] > 1) & (sh["eval_task"] == sh["stage"])]
        md += ["Shared head, current-task accuracy after each task: "
               + "; ".join(f"{label} " + ", ".join(
                   f"{cs[(cs['method'] == m) & (cs['stage'] == s)]['acc'].mean():.3f}"
                   for s in stages[1:]) for label, _, m in chains) + ".", ""]
        avg_s = sh[sh["stage"] == T].groupby(["seq_name", "method"])["acc"].mean()
        md += [f"**Average over the five tasks after task {T}**", "",
               "| chain | shared head | CIL | TIL | TIL − shared (better/worse/equal) |",
               "|---|---|---|---|---|"]
        for label, _, m in chains:
            a, b = avg.xs(m, level="method"), avg_s.xs(m, level="method")
            d = a["acc_til"] - b
            md.append(f"| {label} | {fmt(b)} | {fmt(a['acc_cil'])} | {fmt(a['acc_til'])} | "
                      f"{fmt(d)} ({signs(d)}) |")
        md.append("")
    else:
        sh = None

    # ---- average accuracy, final accuracy per task, forgetting ----
    kinds = [("acc_cil", "CIL", acc), ("acc_til", "TIL", acc)]
    if has_shared:
        kinds.append(("acc", "shared head", sh))
    by_seq = lambda d, k: d.groupby(["seq_name", "method"])[k].mean()

    def avg_after(d, k, s):          # mean over the s tasks learned so far, per sequence
        return by_seq(d[d["stage"] == s], k)

    def forgetting(d, k):            # tasks 1..T-1: accuracy when learned minus after task T
        own = d[(d["eval_task"] == d["stage"]) & (d["stage"] < T)].set_index(
            ["seq_name", "method", "eval_task"])[k]
        end = d[(d["stage"] == T) & (d["eval_task"] < T)].set_index(
            ["seq_name", "method", "eval_task"])[k]
        return (own - end).groupby(["seq_name", "method"]).mean()

    md += ["## Average accuracy, final accuracy per task and forgetting", "",
           f"Mean ± SEM over the {n} sequences. "
           + ("Shared head: the same sequences with the five-output head, where there is one "
              "accuracy. " if has_shared else "")
           + "In class mode the class-incremental accuracy of a task counts the outputs of "
             "all tasks seen at the time of the evaluation.", "",
           "**Average accuracy after each stage** (after task t: mean over the t tasks "
           "learned so far)", "",
           "| chain | accuracy | " + " | ".join(f"after task {s}" for s in stages) + " |",
           "|---|---|" + "---|" * len(stages)]
    for label, _, m in chains:
        for k, kname, d in kinds:
            md.append(f"| {label} | {kname} | " + " | ".join(
                fmt(avg_after(d, k, s).xs(m, level="method")) for s in stages) + " |")
    md.append("")
    md += [f"**Final accuracy per task** (after task {T})", "",
           "| chain | accuracy | " + " | ".join(f"task {j}" for j in stages) + " |",
           "|---|---|" + "---|" * len(stages)]
    for label, _, m in chains:
        for k, kname, d in kinds:
            e_ = d[(d["stage"] == T) & (d["method"] == m)]
            md.append(f"| {label} | {kname} | " + " | ".join(
                fmt(e_[e_["eval_task"] == j][k]) for j in stages) + " |")
    md.append("")
    k_headers = " | ".join(kname for _, kname, _ in kinds)
    k_sep = "---|" * len(kinds)
    md += [f"**Average forgetting after task {T}** (for each of tasks 1 to {T - 1}: accuracy "
           f"right after it was learned minus accuracy after task {T}; mean over those tasks)",
           "", f"| chain | {k_headers} |", f"|---|{k_sep}"]
    for label, _, m in chains:
        md.append(f"| {label} | " + " | ".join(
            fmt(forgetting(d, k).xs(m, level="method")) for k, _, d in kinds) + " |")
    md.append("")
    md += [f"**Paired differences on the five-task average after task {T}** (first chain "
           "minus second; mean ± SEM; sequences positive / negative / zero)", "",
           f"| comparison | {k_headers} |", f"|---|{k_sep}"]
    for a, b in PAIRS:
        if a not in label_of or b not in label_of:
            continue
        cells = []
        for k, _, d in kinds:
            w = avg_after(d, k, T)
            df_ = w.xs(a, level="method") - w.xs(b, level="method")
            assert len(df_) == n and df_.notna().all()
            cells.append(f"{fmt(df_)} ({signs(df_)})")
        md.append(f"| {label_of[a]} − {label_of[b]} | " + " | ".join(cells) + " |")
    md.append("")
    md += ["**Paired differences on the average forgetting** (same layout; negative = less "
           "forgetting)", "", f"| comparison | {k_headers} |", f"|---|{k_sep}"]
    for a, b in PAIRS:
        if a not in label_of or b not in label_of:
            continue
        cells = []
        for k, _, d in kinds:
            w = forgetting(d, k)
            df_ = w.xs(a, level="method") - w.xs(b, level="method")
            cells.append(f"{fmt(df_)} ({signs(df_)})")
        md.append(f"| {label_of[a]} − {label_of[b]} | " + " | ".join(cells) + " |")
    md.append("")

    # figures: average accuracy against the number of tasks learned
    for k, key, name in (("acc_cil", "cil", "class-incremental"),
                         ("acc_til", "til", "task-incremental")):
        fig, ax = plt.subplots(figsize=(7.4, 5.2), constrained_layout=True)
        min_lo = 0.55
        for z, (label, color, m) in enumerate(chains):
            series = [(acc, k, "-", 2.0, label)]
            if has_shared:
                series = [(sh, "acc", ":", 1.3, None)] + series
            for d, kk, ls, lw, lab in series:
                ms = [mean_sem(avg_after(d, kk, s).xs(m, level="method")) for s in stages]
                mu, se = np.array([v[0] for v in ms]), np.array([v[1] for v in ms])
                min_lo = min(min_lo, float(np.min(mu - se)) - 0.04)
                if ls == "-":
                    ax.fill_between(stages, mu - se, mu + se, color=color, alpha=0.18, lw=0)
                ax.plot(stages, mu, ls, color=color, lw=lw, marker="o",
                        markersize=5 if ls == "-" else 3, label=lab, zorder=3 + len(chains) - z)
        if has_shared:
            ax.plot([], [], ":", color="0.3", lw=1.3, marker="o", markersize=3,
                    label="shared head (same chain)")
        ax.set_xticks(stages)
        ax.set_xlabel("Number of tasks learned")
        ax.set_ylabel(f"Average {name} test accuracy\nover the tasks learned so far")
        ax.set_ylim(max(0.0, min(0.55, min_lo)), 1.01)
        ax.legend(loc="lower left", fontsize=9.0 if len(chains) > 5 else 10.5,
                  ncol=2 if len(chains) > 5 else 1,
                  frameon=True, facecolor="white", framealpha=0.92)
        f = out_dir / f"{args.prefix}_avg_{key}.png"
        fig.savefig(f, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {f}")

    f = out_dir / f"{args.prefix}_tables.md"
    f.write_text("\n".join(md) + "\n")
    print(f"wrote {f}")
    print("\n".join(md))


if __name__ == "__main__":
    main()
