#!/usr/bin/env python3
"""
Gradient-projection chains for the five-task end-to-end experiment
(exploratory; compare with the random / novelty / residual chains of
run_e2e_multitask.py).

Same sequences, model, optimiser, task-1 training and seeds as
run_e2e_multitask.py. Every chain starts from the task-1 model and trains
tasks 2..T on the random ``--budget`` subset that the ``random`` chain of that
script uses (same indices, same batch order). What differs is that part of the
gradient is removed before every optimiser step:

  proj_head   only the readout's weight gradient is projected,
                  G <- G - G M M^T,
              where M is the orthonormal basis of the earlier tasks' features
              that the novelty score uses (compute_pca of rank --pca-rank per
              learned task, merged by past_basis). The backbone and the
              readout bias train freely.

  gpm_<eps>   Gradient Projection Memory (Saha et al., 2021). The same
              projection is applied to the weight of every nn.Linear in the
              backbone and to the readout weight, each with its own basis of
              that layer's inputs. After a task is learned, --gpm-images of the
              images it was trained on are passed through the model, the inputs
              of every linear layer are collected (all tokens, subsampled to at
              most --gpm-max-vectors per layer), the part already covered by
              the stored basis is removed, and directions of the remainder are
              added until stored and new directions together hold a fraction
              eps of the activation energy.
              Parameters the projection cannot protect are frozen after
              task 1: all biases (including the readout's), the normalisation
              layers, the class token, the position embedding and the patch
              embedding.

  freeze_only the parameters a gpm chain freezes are frozen after task 1, and
              nothing is projected: the control for how much of gpm's effect
              is due to the freezing alone.

  novelty_gpm_<eps>, residual_gpm_<eps>
              gpm as above, but each task is trained on the top ``--budget``
              fraction by the normalised novelty or residual score instead of
              a random subset. The scores are those of run_e2e_multitask.py
              (score_c_norm, score_a_norm), computed from the chain's own
              model before the task is trained; the novelty subspaces are the
              rank --pca-rank PCA of all training features of each learned
              task. Each gpm basis is built from the selected subset.

``--head class`` is the class-incremental setting of run_e2e_multitask.py
(one output per class of the sequence, targets one-hot over all outputs); the
main and per-epoch files then have that script's class-mode columns, plus
grad_kept. The projection and the frozen parameters are the same; the frozen
readout bias then includes the outputs of tasks not yet seen.

Chains are named on the command line (``--chains``). ``--reuse`` names the
main CSV of an earlier run of this script: a chain of a sequence that is in it
is copied from there instead of being trained, provided the task-1 training
rows of the two runs are identical.

Outputs (resumable per sequence):
  {output}            one row per (sequence, method, stage, eval_task): test
                      accuracy and test MSE (softmax output vs one-hot, mean
                      over samples and outputs) on every task learned so far.
                      grad_kept is the fraction of the squared gradient norm
                      of the projected weights that survived the projection,
                      averaged over the steps of that stage.
  {stem}_epoch.csv    per-epoch training loss, test accuracy on task 1 and on
                      the task being trained (columns of run_e2e_multitask.py)
  {stem}_rank.csv     per layer, after each task: stored rank and the layer's
                      input dimension. ``covered_before`` is the fraction of
                      the new task's activation energy that the stored basis
                      already held, ``covered_after`` the same after the update.

``--checks`` runs the correctness checks instead of the sweep and writes
{stem}_checks.txt:
  1. a random linear layer trained through train() with the projection: the
     outputs on vectors inside the stored subspace do not change;
  2. proj_head on the first sequence with the backbone frozen (test only):
     how much the task-1 test logits and predictions change while task 2 is
     trained.
"""

import argparse
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder has its own src/

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import set_seed, append_rows_to_csv, log
from src.subspace import compute_pca, estimate_rho_a
from src.scores import compute_novelty_norms
from src.selection import (select_random, select_random_per_class,
                           select_topk, select_topk_per_class)
from run_e2e_sweep import Net, pick_device, amp, batched, accuracy, train, task_subset
from run_e2e_multitask import (make_sequences, past_basis, header, class_targets,
                               class_metrics, class_epoch_eval)

TASK1_MARKER = "__task1__"


# ---------------------------------------------------------------- projection

class Projector:
    """grad_hook for train(): G <- G - G P for every registered weight, where
    P = M M^T projects onto the stored subspace of that weight's inputs."""

    def __init__(self):
        self.items = []       # (weight parameter, P [d, d])
        self.raw = self.kept = 0.0
        self.total_raw = self.total_kept = 0.0

    def add(self, weight, M):
        M = M.to(device=weight.device, dtype=weight.dtype)
        self.items.append((weight, M @ M.T))

    def __call__(self, net):
        for w, P in self.items:
            g = w.grad
            if g is None:
                continue
            r = g.pow(2).sum()
            self.raw = self.raw + r
            self.total_raw = self.total_raw + r
            g.sub_(g @ P)
            k = g.pow(2).sum()
            self.kept = self.kept + k
            self.total_kept = self.total_kept + k

    def kept_fraction(self) -> float:
        """Share of the squared gradient norm left after projection, pooled
        since construction or the last call to pop_kept_fraction()."""
        return float(self.kept / self.raw) if (self.items and self.raw > 0) else float("nan")

    def total_kept_fraction(self) -> float:
        """Share of the squared gradient norm left after projection, pooled
        across all steps since construction (unaffected by pop_kept_fraction())."""
        return (float(self.total_kept / self.total_raw)
                if (self.items and self.total_raw > 0) else float("nan"))

    def pop_kept_fraction(self) -> float:
        """Return the last epoch's fraction, reusing the same projection matrices."""
        fraction = self.kept_fraction()
        self.raw = self.kept = 0.0
        return fraction


def linear_layers(net) -> dict:
    """Every nn.Linear of the network by name (backbone layers and the readout)."""
    return {n: m for n, m in net.named_modules() if isinstance(m, nn.Linear)}


@torch.no_grad()
def collect_grams(net, X, n_images, max_vectors, gen, batch=100) -> dict:
    """Second-moment matrix R R^T [d, d] (float64) of the inputs of every
    linear layer on ``n_images`` images of X, from at most ``max_vectors``
    input vectors per layer (tokens drawn at random in each batch). Returns
    (grams, number of vectors used), both keyed by layer name."""
    layers = linear_layers(net)
    pick = torch.randperm(len(X), generator=gen)[:n_images].to(X.device)
    n_batches = -(-len(pick) // batch)
    quota = max_vectors // n_batches
    grams = {n: 0.0 for n in layers}
    counts = {n: 0 for n in layers}

    def hook(name):
        def fn(_module, inputs, _output):
            x = inputs[0].detach()
            x = x.reshape(-1, x.shape[-1])
            if len(x) > quota:
                x = x[torch.randperm(len(x), generator=gen)[:quota].to(x.device)]
            x = x.double()
            grams[name] = grams[name] + x.T @ x
            counts[name] += len(x)
        return fn

    handles = [m.register_forward_hook(hook(n)) for n, m in layers.items()]
    net.eval()
    try:
        for i in range(0, len(pick), batch):
            with amp(X):
                net(X[pick[i:i + batch]])
    finally:
        for h in handles:
            h.remove()
    return grams, counts


def gpm_extend(C, M, eps):
    """One Gradient Projection Memory update of a layer's basis.

    C [d, d] is R R^T of the new task's activations R (columns), M [d, r] the
    stored orthonormal basis or None. Returns (new basis, share of the
    activation energy the old basis held, share the new basis holds).
    Directions of the remainder (I - M M^T) R are added, largest singular
    value first, until stored and new directions hold a share ``eps``."""
    d = C.shape[0]
    total = torch.trace(C)
    if M is None:
        C_hat, r0 = C, 0
    else:
        Q = torch.eye(d, dtype=C.dtype, device=C.device) - M @ M.T
        C_hat, r0 = Q @ C @ Q, M.shape[1]
    before = float(1.0 - torch.trace(C_hat) / total)
    if before >= eps or r0 == d:
        return M, before, before
    evals, evecs = torch.linalg.eigh(C_hat)            # ascending
    evals, evecs = evals.flip(0).clamp_min(0.0), evecs.flip(1)
    held = before + torch.cumsum(evals, 0) / total     # share held with 1, 2, ... new directions
    r = int((held < eps).sum()) + 1
    r = min(r, d - r0)
    new = evecs[:, :r]
    M = new if M is None else torch.linalg.qr(torch.cat([M, new], dim=1))[0]
    return M, before, float(held[r - 1])


def gpm_trainable(net) -> set:
    """Names of the parameters a gpm chain trains: the weights of the linear layers."""
    return {f"{n}.weight" for n in linear_layers(net)}


def set_trainable(net, names=None):
    """Train only the named parameters (all of them if names is None)."""
    for n, p in net.named_parameters():
        p.requires_grad_(names is None or n in names)


@torch.no_grad()
def test_metrics(net, X, y, n_out):
    """Test accuracy and test MSE (softmax vs one-hot) of the whole network."""
    net.eval()
    logits = batched(net, X)
    mse = F.mse_loss(torch.softmax(logits, dim=1), F.one_hot(y, n_out).float())
    return float((logits.argmax(1) == y).float().mean()), float(mse)


# -------------------------------------------------------------------- checks

def check_toy(lines):
    """A random linear layer trained through train(): with the projection the
    outputs on vectors inside the stored subspace must not change."""
    class Plain(Net):          # Net casts its input to float32; keep the dtype here
        def forward(self, x):
            return self.head(x)

    d, C, r = 64, 5, 20
    targs = SimpleNamespace(head_lr=0.05, lr=0.05, momentum=0.9, batch_size=32)
    for dtype in (torch.float64, torch.float32):
        res = {}
        for mode in ("none", "weight only (bias trains)", "weight, bias frozen"):
            torch.manual_seed(0)
            g = torch.Generator().manual_seed(0)
            basis = torch.linalg.qr(torch.randn(d, r, generator=g, dtype=torch.float64))[0]
            X_old = (torch.randn(300, r, generator=g, dtype=torch.float64) @ basis.T).to(dtype)
            X_new = torch.randn(640, d, generator=g, dtype=torch.float64).to(dtype)
            Y_new = F.one_hot(torch.randint(0, C, (640,), generator=g), C).float()   # train() computes the loss in float32
            net = Plain(None, d, C).to(dtype)
            # Basis from the activations themselves, by the routine the sweep uses.
            M, _, held = gpm_extend(X_old.double().T @ X_old.double(), None, 1.0 - 1e-12)
            hook = None
            if mode != "none":
                hook = Projector()
                hook.add(net.head.weight, M)
                net.head.bias.requires_grad_(mode != "weight, bias frozen")
            w0 = net.head.weight.detach().clone()
            with torch.no_grad():
                out0 = net(X_old).clone()
            y_new = Y_new.argmax(1)
            hist = train(net, X_new, Y_new, 15, targs, torch.Generator().manual_seed(0),
                         {"task1": (X_new, y_new), "task2": (X_new, y_new)}, grad_hook=hook)
            with torch.no_grad():
                res[mode] = (float((net(X_old) - out0).abs().max()),
                             float((net.head.weight - w0).norm()),
                             hist[0]["train_loss"], hist[-1]["train_loss"], M.shape[1])
        lines.append(f"toy linear layer {d} -> {C}, stored subspace of rank "
                     f"{res['none'][4]} (found by gpm_extend from 300 vectors of rank {r}), "
                     f"15 epochs of SGD on 640 random vectors, {str(dtype).split('.')[1]}:")
        for mode, (dout, dw, l0, l1, _) in res.items():
            lines.append(f"  projection {mode:26s} max |change of output on stored vectors| = "
                         f"{dout:.3e}   ||dW|| = {dw:.3f}   train loss {l0:.4f} -> {l1:.4f}")


# ---------------------------------------------------------------------- main

def parse_chain(name: str) -> SimpleNamespace:
    """Chain description from its name: how the training subset is selected,
    the gpm threshold (None: no gpm), whether the unprotected parameters are
    frozen, whether only the readout is projected, and whether selection is
    stratified per class (``*_bal_gpm_<eps>``)."""
    if name == "proj_head":
        return SimpleNamespace(name=name, select="random", balanced=False, eps=None, freeze=False, head=True)
    if name == "freeze_only":
        return SimpleNamespace(name=name, select="random", balanced=False, eps=None, freeze=True, head=False)
    select, _, rest = name.rpartition("gpm_")
    select = select.rstrip("_") or "random"
    balanced = select.endswith("_bal")
    if balanced:
        select = select[:-len("_bal")]
    if select not in ("random", "novelty", "residual") or not rest:
        raise SystemExit(f"unknown chain '{name}'")
    return SimpleNamespace(name=name, select=select, balanced=balanced,
                           eps=float(rest), freeze=True, head=False)


def load_reuse(path):
    """Rows of an earlier run, per file, or None."""
    if path is None:
        return None
    f = Path(path)
    read = lambda g: pd.read_csv(g, float_precision="round_trip")   # exact values, as written
    return {"acc": read(f), "epoch": read(f.with_name(f.stem + "_epoch.csv")),
            "rank": read(f.with_name(f.stem + "_rank.csv"))}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", required=True)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--model-name", default="vit_base_patch16_224")
    p.add_argument("--n-seqs", type=int, default=10)
    p.add_argument("--n-tasks", type=int, default=5)
    p.add_argument("--classes-per-task", type=int, default=5)
    p.add_argument("--pair-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget", type=float, default=0.7)
    p.add_argument("--chains", nargs="+",
                   default=["proj_head", "gpm_0.90", "gpm_0.95", "gpm_0.99"],
                   help="proj_head, gpm_<eps>, freeze_only, novelty_gpm_<eps>, "
                        "residual_gpm_<eps>, random_bal_gpm_<eps>, novelty_bal_gpm_<eps>, "
                        "residual_bal_gpm_<eps>")
    p.add_argument("--reuse", default=None,
                   help="main CSV of an earlier run: chains found there are copied, not rerun")
    p.add_argument("--gpm-images", type=int, default=300)
    p.add_argument("--gpm-max-vectors", type=int, default=20000)
    p.add_argument("--pca-rank", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3, help="backbone learning rate")
    p.add_argument("--head-lr", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-task1", type=int, default=5)
    p.add_argument("--epochs-later", type=int, default=15)
    p.add_argument("--head", choices=["shared", "class"], default="shared",
                   help="shared: outputs reused by every task; class: class-incremental")
    p.add_argument("--checks", action="store_true",
                   help="run the correctness checks instead of the sweep")
    return p.parse_args()


def main():
    args = parse_args()
    cil = args.head == "class"
    if cil and args.checks:
        raise SystemExit("--checks is written for --head shared")
    import timm
    from torchvision import datasets

    device = pick_device()
    log(f"device: {device}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    epoch_csv = str(out.with_name(out.stem + "_epoch.csv"))
    rank_csv = str(out.with_name(out.stem + "_rank.csv"))
    check_txt = out.with_name(out.stem + "_checks.txt")
    done = set(pd.read_csv(out)["seq_name"]) if out.exists() and not args.checks else set()

    check_lines = []
    if args.checks:
        check_toy(check_lines)
        print("\n".join(check_lines), flush=True)

    tr = datasets.CIFAR100(root=args.data_dir, train=True, download=True)
    te = datasets.CIFAR100(root=args.data_dir, train=False, download=True)
    tr_x, tr_y = torch.from_numpy(tr.data), torch.tensor(tr.targets)
    te_x, te_y = torch.from_numpy(te.data), torch.tensor(te.targets)

    backbone = timm.create_model(args.model_name, pretrained=True, num_classes=0).to(device)
    feat_dim = backbone.num_features
    pretrained = {k: v.clone() for k, v in backbone.state_dict().items()}

    seqs = make_sequences(1 if args.checks else args.n_seqs, args.n_tasks,
                          args.classes_per_task, args.pair_seed)
    C, T = args.classes_per_task, args.n_tasks
    chains = [parse_chain(c) for c in args.chains]
    reuse = load_reuse(args.reuse)
    meta = {"seed": args.seed, "budget": args.budget, "lr": args.lr, "head_lr": args.head_lr,
            "batch_size": args.batch_size, "epochs_task1": args.epochs_task1,
            "epochs_later": args.epochs_later, "pca_rank": args.pca_rank,
            "gpm_images": args.gpm_images, "gpm_max_vectors": args.gpm_max_vectors}
    n_out = C * T if cil else C
    acc_key = "acc_cil" if cil else "acc"
    if cil:
        meta["head"] = "class"
    log(f"sequences={len(seqs)} tasks={T} head={args.head} budget={args.budget} chains={[c.name for c in chains]} "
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
        set_trainable(net)

        def features(X):
            net.eval()
            return batched(net.features, X)

        def stage_rows(method, stage, n_sel, min_class, grad_kept):
            rows = []
            for j in range(stage):
                if cil:
                    res = class_metrics(net, *test_sets[j], j, stage, C)
                else:
                    acc, mse = test_metrics(net, *test_sets[j], C)
                    res = {"acc": acc, "test_mse": mse}
                rows.append({"seq_name": seq["name"], "method": method, "stage": stage,
                             "eval_task": j + 1, **res,
                             "n_selected": n_sel, "min_class_selected": min_class,
                             "grad_kept": grad_kept, **meta})
            return rows

        def epoch_rows(method, stage, hist, first_epoch):
            if cil:
                return [{"seq_name": seq["name"], "method": method, "stage": stage,
                         "epoch": e + 1, "global_epoch_idx": first_epoch + e,
                         "grad_kept": float("nan"), **h, **meta}
                        for e, h in enumerate(hist)]
            return [{"seq_name": seq["name"], "method": method, "stage": stage,
                     "epoch": e + 1, "global_epoch_idx": first_epoch + e,
                     "train_loss": h["train_loss"], "test_acc_task1": h["test_acc_task1"],
                     "test_acc_current": h["test_acc_task2"], **meta}
                    for e, h in enumerate(hist)]

        # ---- Task 1: the same calls, in the same order, as run_e2e_multitask.py ----
        X1, _, Y1 = train_sets[0]
        hist1 = train(net, X1, Y1, args.epochs_task1, args, gen,
                      {"task1": test_sets[0], "task2": test_sets[1]},
                      epoch_eval=class_epoch_eval(test_sets, 1, C) if cil else None)
        state1 = {k: v.clone() for k, v in net.state_dict().items()}
        F1 = features(X1).cpu()
        rho_a, _, V1, _ = estimate_rho_a(F1, features(train_sets[1][0]).cpu(), args.pca_rank)
        V1 = torch.from_numpy(V1).float()
        acc_rows, ep_rows, rank_rows = [], [], []
        ep_rows += epoch_rows(TASK1_MARKER, 1, hist1, 1)

        def random_subset(stage, balanced=False):
            """The training subset and seed of the ``random`` (or ``random_bal``) chain at this stage."""
            X, y, Y = train_sets[stage - 1]
            step_seed = args.seed + stage - 2
            idx = (select_random_per_class(y.cpu(), args.budget, seed=step_seed)
                   if balanced else select_random(len(X), max(1, int(args.budget * len(X))), seed=step_seed))
            idx = idx.to(device)
            return X[idx], y[idx], Y[idx], step_seed

        if args.checks:
            check_frozen_backbone(net, state1, V1, random_subset(2), test_sets, args,
                                  check_lines)
            check_txt.write_text("\n".join(check_lines) + "\n")
            log(f"wrote {check_txt}", "ok")
            return

        # Task-1 activations are the same for every gpm chain: collect once.
        # Chains that can be copied from the earlier run (same task-1 training rows).
        copied = set()
        if reuse is not None:
            old1 = reuse["epoch"][(reuse["epoch"]["seq_name"] == seq["name"])
                                  & (reuse["epoch"]["method"] == TASK1_MARKER)]
            cols = (["train_loss", "test_cil_task1", "test_til_task1", "test_cil_current",
                     "test_til_current"] if cil
                    else ["train_loss", "test_acc_task1", "test_acc_current"])
            same = len(old1) == len(ep_rows) and np.array_equal(
                old1[cols].to_numpy(), pd.DataFrame(ep_rows)[cols].to_numpy())
            have = set(reuse["acc"][reuse["acc"]["seq_name"] == seq["name"]]["method"])
            if same:
                copied = {c.name for c in chains} & have
            elif have:
                log(f"{seq['name']}: task-1 rows differ from the earlier run, nothing copied",
                    "warn")

        if any(c.eps is not None and c.name not in copied for c in chains):
            grams1, counts1 = collect_grams(
                net, X1, args.gpm_images, args.gpm_max_vectors,
                torch.Generator().manual_seed(args.seed + 1000))

        summary = []
        for chain in chains:
            method, eps = chain.name, chain.eps
            if method in copied:
                for key, rows in (("acc", acc_rows), ("epoch", ep_rows), ("rank", rank_rows)):
                    d = reuse[key]
                    rows += d[(d["seq_name"] == seq["name"])
                              & (d["method"] == method)].to_dict("records")
                final = [r for r in acc_rows if r["method"] == method and r["stage"] == T]
                summary.append(f"{method} (copied): t1={final[0][acc_key]:.3f} "
                               f"past={np.mean([r[acc_key] for r in final[:-1]]):.3f} "
                               f"cur={final[-1][acc_key]:.3f}")
                continue
            net.load_state_dict(state1)
            # stage 1 is identical for every chain
            acc_rows += stage_rows(method, 1, len(X1), len(X1) // C, float("nan"))
            layers = linear_layers(net)
            set_trainable(net, gpm_trainable(net) if chain.freeze else None)
            keep_bases = chain.head or chain.select == "novelty"
            bases = [V1]

            def head_rank_row(stage):
                rank_rows.append({
                    "seq_name": seq["name"], "method": method, "stage": stage,
                    "layer": "head", "in_dim": feat_dim, "rank": past_basis(bases).shape[1],
                    "n_vectors": float("nan"), "covered_before": float("nan"),
                    "covered_after": float("nan"), "eps": float("nan")})

            if eps is not None:
                gpm = {n: None for n in layers}

                def gpm_update(grams, counts, stage):
                    for n in layers:
                        gpm[n], before, after = gpm_extend(grams[n], gpm[n], eps)
                        rank_rows.append({
                            "seq_name": seq["name"], "method": method, "stage": stage,
                            "layer": n, "in_dim": layers[n].in_features,
                            "rank": 0 if gpm[n] is None else gpm[n].shape[1],
                            "n_vectors": counts[n], "covered_before": before,
                            "covered_after": after, "eps": eps})

                gpm_update(grams1, counts1, 1)

            for stage in range(2, T + 1):
                if chain.select == "random":
                    Xs, ys, Ys, step_seed = random_subset(stage, balanced=chain.balanced)
                else:
                    # Scores of run_e2e_multitask.py, from this chain's current model.
                    X, y, Y = train_sets[stage - 1]
                    step_seed = args.seed + stage - 2
                    Fx = features(X)
                    with torch.no_grad():
                        probs = torch.softmax(net.head(Fx).cpu(), dim=1)
                    Fx = Fx.cpu()
                    if chain.select == "residual":
                        score = torch.sum((probs - Y.cpu()) ** 2, dim=1)
                    else:
                        score = compute_novelty_norms(Fx, past_basis(bases))
                    score = score / torch.sum(Fx ** 2, dim=1).clamp_min(1e-12)
                    idx = (select_topk_per_class(score, y.cpu(), args.budget)
                           if chain.balanced
                           else select_topk(score, max(1, int(args.budget * len(X))))).to(device)
                    Xs, ys, Ys = X[idx], y[idx], Y[idx]
                hook = Projector()
                if chain.head:
                    hook.add(net.head.weight, past_basis(bases))
                    head_rank_row(stage - 1)
                elif eps is not None:
                    for n, mod in layers.items():
                        if gpm[n] is not None:
                            hook.add(mod.weight, gpm[n])
                counts = torch.bincount(ys, minlength=C)
                if cil:
                    base_eval = class_epoch_eval(test_sets, stage, C)

                    def ep_eval(model, _base=base_eval, _hook=hook):
                        snap = _base(model)
                        snap["grad_kept"] = _hook.pop_kept_fraction() if _hook.items else float("nan")
                        return snap
                else:
                    ep_eval = None
                hist = train(net, Xs, Ys, args.epochs_later, args,
                             torch.Generator().manual_seed(step_seed),
                             {"task1": test_sets[0], "task2": test_sets[stage - 1]},
                             grad_hook=hook if hook.items else None,
                             epoch_eval=ep_eval)
                acc_rows += stage_rows(method, stage, len(Xs), int(counts.min()),
                                       hook.total_kept_fraction())
                ep_rows += epoch_rows(method, stage, hist,
                                      args.epochs_task1 + (stage - 2) * args.epochs_later + 1)
                del hook
                # Extend the stored subspaces with the task just learned.
                if keep_bases:
                    # as the novelty chain: all training images of the task, current model
                    Vs, _, _ = compute_pca(features(train_sets[stage - 1][0]).cpu(), args.pca_rank)
                    bases.append(torch.from_numpy(Vs).float())
                    if chain.head and stage == T:
                        head_rank_row(stage)
                if eps is not None:
                    gpm_update(*collect_grams(
                        net, Xs, args.gpm_images, args.gpm_max_vectors,
                        torch.Generator().manual_seed(args.seed + 1000 + stage)), stage)
            set_trainable(net)
            final = [r for r in acc_rows if r["method"] == method and r["stage"] == T]
            summary.append(f"{method}: t1={final[0][acc_key]:.3f} "
                           f"past={np.mean([r[acc_key] for r in final[:-1]]):.3f} "
                           f"cur={final[-1][acc_key]:.3f}")

        for r in acc_rows + ep_rows:
            r["rho_a_12"] = rho_a
        append_rows_to_csv(rank_csv, rank_rows, fieldnames=header(rank_csv))
        append_rows_to_csv(epoch_csv, ep_rows, fieldnames=header(epoch_csv))
        append_rows_to_csv(str(out), acc_rows, fieldnames=header(out))
        log(f"{seq['name']} after task {T} | " + " | ".join(summary)
            + f" | {time.time() - t0:.0f}s")

    log(f"Finished. {out} | {epoch_csv} | {rank_csv}", "ok")


def check_frozen_backbone(net, state1, V1, subset, test_sets, args, lines):
    """proj_head with the backbone frozen (test only): change of the task-1
    test logits and predictions while task 2 is trained on its random subset."""
    Xs, _, Ys, step_seed = subset
    X1t, y1t = test_sets[0]
    M = V1.to(net.head.weight.device)
    n_before = len(lines)
    lines.append("")
    lines.append(f"proj_head, backbone frozen, first sequence: task 2 trained for "
                 f"{args.epochs_later} epochs on its random subset ({len(Xs)} images); "
                 f"stored basis M of rank {M.shape[1]} in {M.shape[0]} dimensions "
                 f"(centred PCA of the task-1 training features).")
    for label, train_bias, project in (
            ("weight projected, bias trains (proj_head as specified)", True, True),
            ("weight projected, bias frozen", False, True),
            ("no projection (control)", True, False)):
        net.load_state_dict(state1)
        set_trainable(net, {"head.weight"} | ({"head.bias"} if train_bias else set()))
        net.eval()
        phi0 = batched(net.features, X1t)
        w0, b0 = net.head.weight.detach().clone(), net.head.bias.detach().clone()
        hook = None
        if project:
            hook = Projector()
            hook.add(net.head.weight, M)
        hist = train(net, Xs, Ys, args.epochs_later, args,
                     torch.Generator().manual_seed(step_seed),
                     {"task1": test_sets[0], "task2": test_sets[1]}, grad_hook=hook)
        net.eval()
        phi1 = batched(net.features, X1t)
        with torch.no_grad():
            w1, b1 = net.head.weight.detach(), net.head.bias.detach()
            dW, db = (w1 - w0).double(), (b1 - b0).double()
            phi = phi0.double()
            Md = M.double()
            logits0 = phi @ w0.double().T + b0.double()
            logits1 = phi @ w1.double().T + b1.double()
            inside = phi @ Md @ Md.T                 # part of each test feature inside span(M)
            changed = int((logits0.argmax(1) != logits1.argmax(1)).sum())
            lines += [
                f"  {label}:",
                f"    task-1 test predictions changed: {changed} / {len(y1t)}   "
                f"accuracy {float((logits0.argmax(1) == y1t).float().mean()):.3f} -> "
                f"{float((logits1.argmax(1) == y1t).float().mean()):.3f}   "
                f"task-2 test accuracy {hist[-1]['test_acc_task2']:.3f}",
                f"    max |change of logit| = {float((logits1 - logits0).abs().max()):.3e}   "
                f"(typical |logit| = {float(logits0.abs().mean()):.2f})",
                f"    parts of that change: weights on the part of the features inside "
                f"span(M) {float((inside @ dW.T).abs().max()):.3e} | weights on the part "
                f"outside {float(((phi - inside) @ dW.T).abs().max()):.3e} | "
                f"bias {float(db.abs().max()):.3e}",
                f"    ||dW M|| / ||dW|| = {float((dW @ Md).norm() / dW.norm().clamp_min(1e-30)):.3e}"
                f"   ||dW|| = {float(dW.norm()):.3f}   "
                f"backbone features changed by at most {float((phi1 - phi0).abs().max()):.1e}",
            ]
            if project and train_bias:
                e_out = ((phi - inside).pow(2).sum(1) / phi.pow(2).sum(1)).mean()
                mu = phi.mean(0)
                lines.append(
                    f"    share of the task-1 test features' squared norm outside span(M): "
                    f"{float(e_out):.3f} (mean feature vector alone: "
                    f"{float((mu - Md @ (Md.T @ mu)).pow(2).sum() / mu.pow(2).sum()):.3f} of its "
                    f"squared norm is outside)")
    set_trainable(net)
    print("\n".join(lines[n_before:]), flush=True)


if __name__ == "__main__":
    main()
