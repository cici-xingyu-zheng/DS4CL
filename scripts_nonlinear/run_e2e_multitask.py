#!/usr/bin/env python3
"""
End-to-end continual learning over a sequence of more than two tasks.

Extends run_e2e_sweep.py (same model, optimizer, scores and hard top-k
selection) from task pairs to sequences of ``--n-tasks`` five-class CIFAR-100
tasks with disjoint classes and one shared head. Class-to-output assignment is
arbitrary, so every pair of tasks is in the conflict regime.

Task 1 is trained once. Each selection rule then follows its own chain
  task 2 -> task 3 -> ... -> task T,
and before each task scores the incoming training samples with the chain's
current model (scores are fixed while that task is trained):
  residual  ||softmax(f(x)) - y||^2 / ||phi(x)||^2
  novelty   ||P_perp phi(x)||^2 / ||phi(x)||^2, where P_perp projects out the
            subspaces of ALL earlier tasks. After a task is learned, the top-k
            PCA directions of its training features (under the model at that
            time) are stored; P_perp removes the span of the stored directions.
            No past images are kept. For task 2 this is the score of
            run_e2e_sweep.py.
(``score_a`` / ``score_c`` are the same without the division.)

By default the top ``--budget`` fraction is taken over the whole task, which
can leave some classes with few samples. A method name ending in ``_bal``
(e.g. ``score_c_norm_bal``) takes the top fraction within each class instead,
so every class keeps the same number of samples. The scores are the same; only
the pool over which they are ranked differs. ``random_bal`` is the matching
baseline: a random subset with exactly that number per class (plain ``random``
has it only on average).

``--head class`` runs the same experiment class-incrementally: the readout
has one output per class of the whole sequence (n_tasks x classes_per_task,
allocated from the start), task t uses outputs C(t-1) .. Ct-1, and the targets
are one-hot over all outputs, so the outputs of the other tasks have target
zero. The loss is still the squared error of the softmax output (over all
outputs). The residual score is that squared error per sample; the novelty
score is unchanged. Two accuracies are recorded for every task learned so far:
  class-incremental (acc_cil)  argmax over the outputs of all tasks seen so far
  task-incremental (acc_til)   argmax over the task's own outputs
together with frac_newest, the fraction of an earlier task's test images whose
class-incremental prediction is a class of the task just learned, and test_mse
(softmax over all outputs against the one-hot target, mean over samples and
outputs). The per-epoch file has test_cil_* / test_til_* for task 1 and the
task being trained, and frac_newest_task1. During task 1 the "current" columns
describe task 2 before it is trained, with its outputs counted as seen.
``--head shared`` (default) is the original experiment, unchanged.

Sequence i starts with the two tasks of task pair i of run_e2e_sweep.py, so
stage 2 repeats that experiment; the remaining tasks are drawn from the other
classes.

Outputs (resumable per sequence):
  {output}             test accuracy on every task learned so far, one row per
                       (sequence, method, stage, eval_task). n_selected and
                       min_class_selected give the size of that stage's
                       training set and of its smallest class.
  {stem}_epoch.csv     per-epoch training loss, test accuracy on task 1
                       (test_acc_task1) and on the task being trained
                       (test_acc_current). During task 1 (stage 1),
                       test_acc_current holds the accuracy on task 2 before it
                       is trained, as in the two-task figure.

With ``--diagnostics`` (does not change training or selection):
  {stem}_drift.csv     one row per (sequence, method, stage, earlier task i):
                       how the network has changed since task i was learned.
                         cum_w_* / step_w_*  relative weight change per
                                   parameter group since the task-1 model /
                                   since the previous stage
                         cos_test, cka_test  features of task-i test images
                                   now vs. when task i had just been learned
                         subspace_stored     overlap of the stored task-i
                                   directions with the top-k directions of
                                   task-i training features under the current
                                   model (how stale the novelty subspace is)
                         acc_own, acc_oldhead  task-i test accuracy with the
                                   current readout and with the readout
                                   saved when task i had just been learned
  {stem}_artifacts/{seq}.pt
                       features of every learned task (train and test) when
                       it was learned and at every later stage, the readouts,
                       scores and selected indices, for further analysis
                       (e.g. refitting a linear probe) without retraining.
                       See save_sequence_artifacts() for the layout.
These diagnostics pass earlier tasks' images through the current model. That
is evaluation only; training and scoring still use no past images.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder has its own src/

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.utils import set_seed, append_rows_to_csv, log
from src.data import generate_random_pairs, ALL_FINE_CLASSES, SEQUENCES_FILE
from src.subspace import compute_pca, estimate_rho_a
from src.scores import compute_novelty_norms
from src.selection import (select_random, select_random_per_class, select_topk,
                           select_topk_per_class)
from run_e2e_sweep import (Net, pick_device, f64, batched, accuracy, train, task_subset, tensor_change,
                           group_change, linear_cka)

TASK1_MARKER = "__task1__"
SCORES = ["score_a", "score_c", "score_a_norm", "score_c_norm"]
METHODS = ["random"] + SCORES + ["random_bal"] + [s + "_bal" for s in SCORES]


def make_sequences(n_seqs: int, n_tasks: int, classes_per_task: int, pair_seed: int):
    """Class indices of each task. Tasks 1-2 of sequence i are task pair i of
    run_e2e_sweep.py; later tasks are drawn from the remaining classes.

    The 30 five-task sequences of the paper are stored in tasks/task_sequences.json
    and read from there; any other request is generated."""
    if (n_tasks == 5 and classes_per_task == 5 and pair_seed == 0 and os.path.exists(SEQUENCES_FILE)):
        with open(SEQUENCES_FILE) as fh:
            stored = json.load(fh)
        if n_seqs <= len(stored):
            return stored[:n_seqs]
    seqs = []
    for i, pair in enumerate(generate_random_pairs(n_seqs, classes_per_task, pair_seed)):
        tasks = [sorted(pair.task1.cifar_indices), sorted(pair.task2.cifar_indices)]
        used = set(tasks[0]) | set(tasks[1])
        rest = np.array(sorted(set(range(len(ALL_FINE_CLASSES))) - used))
        rng = np.random.RandomState(10_000 + 1000 * pair_seed + i)
        extra = rng.choice(rest, size=(n_tasks - 2) * classes_per_task, replace=False)
        tasks += [sorted(extra[j * classes_per_task:(j + 1) * classes_per_task].tolist())
                  for j in range(n_tasks - 2)]
        seqs.append({"name": f"randseq_s{i}", "tasks": tasks[:n_tasks]})
    return seqs


def class_targets(sets, C, n_out):
    """Training sets (X, y, Y) with Y one-hot over all ``n_out`` outputs, task
    t (from 0) using outputs C t .. C t + C - 1. y stays the local label."""
    return [(X, y, F.one_hot(y + C * t, n_out).float()) for t, (X, y, _) in enumerate(sets)]


@torch.no_grad()
def class_metrics(net, X, y, task, n_seen, C) -> dict:
    """Class-mode test metrics of task ``task`` (from 0; local labels y) when
    the outputs of the first ``n_seen`` tasks count as seen."""
    net.eval()
    logits = batched(net, X)
    pred = logits[:, :C * n_seen].argmax(1)
    own = logits[:, C * task:C * (task + 1)].argmax(1)
    newest = n_seen - 1
    target = F.one_hot(y + C * task, logits.shape[1]).float()
    return {"acc_cil": float((pred == y + C * task).float().mean()),
            "acc_til": float((own == y).float().mean()),
            "frac_newest": (float((pred // C == newest).float().mean())
                            if newest != task else float("nan")),
            "test_mse": float(F.mse_loss(torch.softmax(logits, dim=1), target))}


def class_epoch_eval(test_sets, stage, C):
    """epoch_eval for train() in class mode while task ``stage`` (from 1) is
    trained: both accuracies on task 1 and on the current task. During task 1
    the current task is task 2, with its outputs counted as seen."""
    cur = max(stage, 2)

    def fn(net):
        a = class_metrics(net, *test_sets[0], 0, stage, C)
        b = class_metrics(net, *test_sets[cur - 1], cur - 1, cur, C)
        return {"test_cil_task1": a["acc_cil"], "test_til_task1": a["acc_til"],
                "test_cil_current": b["acc_cil"], "test_til_current": b["acc_til"],
                "frac_newest_task1": a["frac_newest"],
                "mse_task1": a["test_mse"], "mse_current": b["test_mse"]}
    return fn


def past_basis(bases):
    """Orthonormal basis [D, r] of the span of the stored task subspaces."""
    if len(bases) == 1:
        return bases[0]
    U, S, _ = torch.linalg.svd(torch.cat(bases, dim=1), full_matrices=False)
    return U[:, S > 1e-6 * S[0]]


def top_directions(feats: torch.Tensor, k: int) -> torch.Tensor:
    """Top-k principal directions [D, k] by exact SVD.

    Used only for diagnostics. Unlike compute_pca it draws nothing from the
    global random state, so switching the diagnostics on leaves the stored
    subspaces, and hence the selections and all results, unchanged."""
    x = f64(feats) - f64(feats).mean(0)
    _, _, vh = torch.linalg.svd(x, full_matrices=False)
    return vh[:k].T.float()


def subspace_overlap(v_a: torch.Tensor, v_b: torch.Tensor) -> float:
    """Mean canonical correlation between two subspaces given by orthonormal
    bases [D, k] (1 = identical, as in estimate_rho_a)."""
    s = torch.linalg.svdvals(f64(v_a).T @ f64(v_b))
    return float(s.clamp(0.0, 1.0).mean())


def half(snap: dict) -> dict:
    """Features in half precision for storage."""
    return {k: v.half() for k, v in snap.items()}


def save_sequence_artifacts(path: Path, art: dict):
    """Write one sequence's artifacts. Layout of the saved dict:

      seq_name, tasks (class indices per task), args
      labels[i]                {"train": y, "test": y}, local labels of task i
      reference[m][i]          task i when it had just been learned by chain m:
                               {"train", "test": features float16,
                                "head_w", "head_b": the readout at that time}
                               Task 1 is shared and stored under "__task1__".
      current[m][stage][i]     {"train", "test"}: features of the earlier task
                               i under chain m's model after ``stage``
      heads[m][stage]          (weight, bias) of chain m's readout after stage
      scores[m][stage]         scores of the task-``stage`` training samples
                               (None for random selection)
      selected[m][stage]       indices into the task-``stage`` training split

    Tasks and stages are numbered from 1; m is a method name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(art, tmp)
    tmp.replace(path)


def header(path):
    """Column names of an existing CSV, or None if it does not exist yet."""
    return list(pd.read_csv(path, nrows=0).columns) if Path(path).exists() else None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", required=True)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--model-name", default="vit_base_patch16_224")
    p.add_argument("--n-seqs", type=int, default=30)
    p.add_argument("--n-tasks", type=int, default=5)
    p.add_argument("--classes-per-task", type=int, default=5)
    p.add_argument("--pair-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=float, default=0.7)
    p.add_argument("--methods", nargs="+", choices=METHODS,
                   default=["random", "score_c_norm", "score_a_norm"])
    p.add_argument("--pca-rank", type=int, default=50,
                   help="directions stored per learned task")
    p.add_argument("--lr", type=float, default=1e-3, help="backbone learning rate")
    p.add_argument("--head-lr", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-task1", type=int, default=5)
    p.add_argument("--epochs-later", type=int, default=15, help="epochs per task after task 1")
    p.add_argument("--head", choices=["shared", "class"], default="shared",
                   help="shared: one set of outputs reused by every task; class: one "
                        "output per class of the sequence (class-incremental)")
    p.add_argument("--diagnostics", action="store_true",
                   help="also record weight / feature change and readout accuracies "
                        "({stem}_drift.csv) and save features and readouts per sequence "
                        "({stem}_artifacts/, about 0.2 GB per sequence for ViT-B)")
    return p.parse_args()


def main():
    args = parse_args()
    cil = args.head == "class"
    if cil and args.diagnostics:
        raise SystemExit("--diagnostics is not implemented for --head class")
    import timm
    from torchvision import datasets

    device = pick_device()
    log(f"device: {device}")
    out = Path(args.output)
    epoch_csv = str(out.with_name(out.stem + "_epoch.csv"))
    drift_csv = str(out.with_name(out.stem + "_drift.csv"))
    art_dir = out.with_name(out.stem + "_artifacts")
    done = set(pd.read_csv(out)["seq_name"]) if out.exists() else set()

    tr = datasets.CIFAR100(root=args.data_dir, train=True, download=True)
    te = datasets.CIFAR100(root=args.data_dir, train=False, download=True)
    tr_x, tr_y = torch.from_numpy(tr.data), torch.tensor(tr.targets)
    te_x, te_y = torch.from_numpy(te.data), torch.tensor(te.targets)

    backbone = timm.create_model(args.model_name, pretrained=True, num_classes=0).to(device)
    feat_dim = backbone.num_features
    pretrained = {k: v.clone() for k, v in backbone.state_dict().items()}

    seqs = make_sequences(args.n_seqs, args.n_tasks, args.classes_per_task, args.pair_seed)
    C, T = args.classes_per_task, args.n_tasks
    meta = {"seed": args.seed, "budget": args.budget, "lr": args.lr, "head_lr": args.head_lr,
            "batch_size": args.batch_size, "epochs_task1": args.epochs_task1,
            "epochs_later": args.epochs_later, "pca_rank": args.pca_rank}
    n_out = C * T if cil else C
    acc_key = "acc_cil" if cil else "acc"
    if cil:
        meta["head"] = "class"
    log(f"sequences={len(seqs)} tasks={T} head={args.head} budget={args.budget} methods={args.methods} "
        f"lr={args.lr} head_lr={args.head_lr} bs={args.batch_size} "
        f"epochs={args.epochs_task1}+{args.epochs_later}/task")

    for seq in seqs:
        if seq["name"] in done:
            log(f"{seq['name']}: already done, skipping")
            continue
        t0 = time.time()
        set_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)

        tasks = [SimpleNamespace(cifar_indices=c) for c in seq["tasks"]]
        train_sets = [task_subset(tr_x, tr_y, t, device)[:3] for t in tasks]   # X, y, Y
        test_sets = [task_subset(te_x, te_y, t, device)[:2] for t in tasks]    # X, y

        backbone.load_state_dict(pretrained)
        net = Net(backbone, feat_dim, n_out).to(device)
        if cil:
            train_sets = class_targets(train_sets, C, n_out)

        def features(X):
            net.eval()
            return batched(net.features, X)

        def head_params():
            return (net.head.weight.detach().cpu().clone(),
                    net.head.bias.detach().cpu().clone())

        def head_accuracy(feats, head, y):
            w, b = head
            return float(((feats @ w.T + b).argmax(1) == y).float().mean())

        def stage_rows(method, stage, n_sel, min_class):
            """Accuracy on every task learned so far. n_selected and
            min_class_selected describe the training set of this stage."""
            if cil:
                return [{"seq_name": seq["name"], "method": method, "stage": stage,
                         "eval_task": j + 1, **class_metrics(net, *test_sets[j], j, stage, C),
                         "n_selected": n_sel, "min_class_selected": min_class, **meta}
                        for j in range(stage)]
            return [{"seq_name": seq["name"], "method": method, "stage": stage,
                     "eval_task": j + 1, "acc": accuracy(net, *test_sets[j]),
                     "n_selected": n_sel, "min_class_selected": min_class, **meta}
                    for j in range(stage)]

        def epoch_rows(method, stage, hist, first_epoch):
            if cil:
                return [{"seq_name": seq["name"], "method": method, "stage": stage,
                         "epoch": e + 1, "global_epoch_idx": first_epoch + e, **h, **meta}
                        for e, h in enumerate(hist)]
            return [{"seq_name": seq["name"], "method": method, "stage": stage,
                     "epoch": e + 1, "global_epoch_idx": first_epoch + e,
                     "train_loss": h["train_loss"], "test_acc_task1": h["test_acc_task1"],
                     "test_acc_current": h["test_acc_task2"], **meta}
                    for e, h in enumerate(hist)]

        # ---- Task 1 (shared by all methods) ----
        X1, _, Y1 = train_sets[0]
        hist1 = train(net, X1, Y1, args.epochs_task1, args, gen,
                      {"task1": test_sets[0], "task2": test_sets[1]},
                      epoch_eval=class_epoch_eval(test_sets, 1, C) if cil else None)
        state1 = {k: v.clone() for k, v in net.state_dict().items()}
        F1 = features(X1).cpu()
        rho_a, _, V1, _ = estimate_rho_a(F1, features(train_sets[1][0]).cpu(), args.pca_rank)
        V1 = torch.from_numpy(V1).float()
        acc_rows, ep_rows, drift_rows = [], [], []
        if args.diagnostics:
            w1, b1 = head_params()
            ref1 = {"train": F1, "test": features(test_sets[0][0]).cpu(), "head": (w1, b1)}
            art = {
                "seq_name": seq["name"], "tasks": seq["tasks"], "args": vars(args),
                "labels": {i + 1: {"train": train_sets[i][1].cpu(), "test": test_sets[i][1].cpu()}
                           for i in range(T)},
                "reference": {TASK1_MARKER: {1: {**half({"train": ref1["train"],
                                                          "test": ref1["test"]}),
                                                 "head_w": w1, "head_b": b1}}},
                "current": {}, "heads": {}, "scores": {}, "selected": {},
            }
        for m in args.methods:   # stage 1 is identical for every method
            acc_rows += stage_rows(m, 1, len(X1), len(X1) // C)
        ep_rows += epoch_rows(TASK1_MARKER, 1, hist1, 1)

        # ---- One chain per method ----
        summary = []
        for method in args.methods:
            net.load_state_dict(state1)
            bases = [V1]
            if args.diagnostics:
                refs, state_prev = {1: ref1}, state1
                for key in ("reference", "current", "heads", "scores", "selected"):
                    art[key].setdefault(method, {})
            for stage in range(2, T + 1):
                X, y, Y = train_sets[stage - 1]
                n, k = len(X), max(1, int(args.budget * len(X)))
                balanced = method.endswith("_bal")
                base = method[:-len("_bal")] if balanced else method
                step_seed = args.seed + stage - 2
                score = None
                if base == "random":
                    idx = (select_random_per_class(y.cpu(), args.budget, seed=step_seed)
                           if balanced else select_random(n, k, seed=step_seed))
                else:
                    Fx = features(X)
                    with torch.no_grad():
                        probs = torch.softmax(net.head(Fx).cpu(), dim=1)
                    Fx = Fx.cpu()
                    phi_sq = torch.sum(Fx ** 2, dim=1).clamp_min(1e-12)
                    if base.startswith("score_a"):
                        score = torch.sum((probs - Y.cpu()) ** 2, dim=1)
                    else:
                        score = compute_novelty_norms(Fx, past_basis(bases))
                    if base.endswith("_norm"):
                        score = score / phi_sq
                    idx = (select_topk_per_class(score, y.cpu(), args.budget) if balanced
                           else select_topk(score, k))
                idx = idx.to(device)
                counts = torch.bincount(y[idx], minlength=C)
                hist = train(net, X[idx], Y[idx], args.epochs_later, args,
                             torch.Generator().manual_seed(step_seed),
                             {"task1": test_sets[0], "task2": test_sets[stage - 1]},
                             epoch_eval=class_epoch_eval(test_sets, stage, C) if cil else None)
                acc_rows += stage_rows(method, stage, len(idx), int(counts.min()))
                ep_rows += epoch_rows(method, stage, hist,
                                      args.epochs_task1 + (stage - 2) * args.epochs_later + 1)
                # Store this task's subspace under the model that has just learned it.
                F_new = features(X).cpu()
                Vs, _, _ = compute_pca(F_new, args.pca_rank)
                bases.append(torch.from_numpy(Vs).float())

                if args.diagnostics:
                    cur_state = net.state_dict()
                    cur_head = head_params()
                    w_change = {
                        **{f"cum_{g}": v for g, v in
                           group_change(tensor_change(state1, cur_state)).items()},
                        **{f"step_{g}": v for g, v in
                           group_change(tensor_change(state_prev, cur_state)).items()},
                    }
                    art["current"][method][stage] = {}
                    for i in range(1, stage):   # every earlier task
                        snap = {"train": features(train_sets[i - 1][0]).cpu(),
                                "test": features(test_sets[i - 1][0]).cpu()}
                        ref, y_test = refs[i], test_sets[i - 1][1].cpu()
                        drift_rows.append({
                            "seq_name": seq["name"], "method": method, "stage": stage,
                            "eval_task": i,
                            "cos_test": float(F.cosine_similarity(ref["test"],
                                                                  snap["test"]).mean()),
                            "cka_test": linear_cka(ref["test"], snap["test"]),
                            "subspace_stored": subspace_overlap(
                                bases[i - 1], top_directions(snap["train"], args.pca_rank)),
                            "acc_own": head_accuracy(snap["test"], cur_head, y_test),
                            "acc_oldhead": head_accuracy(snap["test"], ref["head"], y_test),
                            **w_change, **meta})
                        art["current"][method][stage][i] = half(snap)
                    refs[stage] = {"train": F_new,
                                   "test": features(test_sets[stage - 1][0]).cpu(),
                                   "head": cur_head}
                    art["reference"][method][stage] = {
                        **half({"train": refs[stage]["train"], "test": refs[stage]["test"]}),
                        "head_w": cur_head[0], "head_b": cur_head[1]}
                    art["heads"][method][stage] = cur_head
                    art["scores"][method][stage] = score
                    art["selected"][method][stage] = idx.cpu()
                    state_prev = {k: v.clone() for k, v in cur_state.items()}
            final = [r[acc_key] for r in acc_rows if r["method"] == method and r["stage"] == T]
            summary.append(f"{method}: t1={final[0]:.3f} past={np.mean(final[:-1]):.3f} "
                           f"cur={final[-1]:.3f}")

        for r in acc_rows + ep_rows + drift_rows:
            r["rho_a_12"] = rho_a
        if args.diagnostics:
            save_sequence_artifacts(art_dir / f"{seq['name']}.pt", art)
            append_rows_to_csv(drift_csv, drift_rows, fieldnames=header(drift_csv))
        # Keep the columns of a file that is being resumed.
        append_rows_to_csv(epoch_csv, ep_rows, fieldnames=header(epoch_csv))
        append_rows_to_csv(str(out), acc_rows, fieldnames=header(out))
        log(f"{seq['name']} after task {T} | " + " | ".join(summary)
            + f" | {time.time() - t0:.0f}s")

    log(f"Finished. {out} | {epoch_csv}", "ok")


if __name__ == "__main__":
    main()
