#!/usr/bin/env python3
"""
End-to-end continual-learning sweep on random CIFAR-100 fine-class task pairs.

Same tasks and selection as run_nonlinear_random_sweep.py (two sequential
five-class tasks, one shared head, hard top-k selection of task-2 samples by
novelty, residual, or at random), but the ViT backbone is trained in both
tasks instead of being frozen. The model and optimizer differ from that
script: the head is a single linear layer (not a two-layer MLP) and training
uses SGD with momentum and separate backbone / head learning rates, so the two
sweeps differ in more than the frozen backbone. For a comparison in which
only the backbone changes, run this script with and without --freeze-backbone.

Scores are computed once, after task-1 training, from the task-1 model:
  novelty  (score_c) = ||P_perp phi(x)||^2, P_perp from the top-k PCA subspace
                       of the task-1 model's features on task-1 training data
  residual (score_a) = ||softmax(f(x)) - y||^2
and held fixed during task-2 training. The ``*_norm`` variants divide each
score by the squared feature norm ||phi(x)||^2 (the definition in the paper's
main text).

``--freeze-backbone`` runs the same code on fixed pretrained features (the
frozen-feature control).

Outputs (pair-level resumable; a pair is written only when it has finished):
  {output}                       final metrics per (pair, budget, method)
  {stem}_epoch_test_acc.csv      per-epoch loss and test accuracy of both tasks
                                 (readable by plot_cifar_mlp.py)
  {stem}_drift.csv               how much the network changed in each stage
                                 (pretrained -> task 1, task 1 -> task 2):
                                 relative weight change per parameter group
                                 and change of the features
  {stem}_artifacts/{pair}.pt     (--save-artifacts) everything needed to redo
                                 or extend the analysis without retraining:
                                 features and logits of all four data splits
                                 at every stage, scores, selected indices,
                                 labels, sample indices, per-tensor weight
                                 change. See save_artifacts() for the layout.
  {stem}_artifacts/{pair}_task1.pt
                                 (--save-task1-ckpt) model weights after task 1;
                                 any task-2 condition can be regenerated from it
  {stem}_artifacts/{pair}_b{budget}_{method}.pt
                                 (--save-task2-ckpt) model weights after task 2,
                                 one file per condition
"""

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder has its own src/

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import set_seed, append_rows_to_csv, log
from src.data import load_task_pairs
from src.subspace import estimate_rho_a
from src.scores import compute_novelty_norms
from src.selection import select_random, select_topk

TASK1_MARKER = "__task1__"
METHODS = ["random", "score_a", "score_c", "score_a_norm", "score_c_norm"]
MEAN = (0.485, 0.456, 0.406)   # same preprocessing as src/data.load_cifar100
STD = (0.229, 0.224, 0.225)


def prep(x_uint8: torch.Tensor, device) -> torch.Tensor:
    """[B, 32, 32, 3] uint8 -> [B, 3, 224, 224] normalized float."""
    x = x_uint8.to(device).permute(0, 3, 1, 2).float() / 255.0
    x = F.interpolate(x, size=224, mode="bilinear", align_corners=False)
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


class Net(nn.Module):
    """Backbone + linear head. With backbone=None the inputs are features."""

    def __init__(self, backbone, feat_dim: int, n_out: int):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(feat_dim, n_out)

    def features(self, x):
        if self.backbone is None:
            return x
        return self.backbone(prep(x, self.head.weight.device))

    def forward(self, x):
        return self.head(self.features(x).float())


def amp(x):
    """bfloat16 autocast on CUDA (the setting every reported result was run
    with); full precision on other devices, which exist for smoke tests."""
    on_cuda = x.device.type == "cuda"
    return torch.autocast("cuda" if on_cuda else "cpu", dtype=torch.bfloat16, enabled=on_cuda)


def f64(t):
    """float64 copy; via the CPU on MPS, which has no float64 (unchanged on CUDA and CPU)."""
    return t.cpu().double() if t.device.type == "mps" else t.double()


def pick_device():
    """CUDA when available; otherwise Apple MPS or CPU, far slower and not the
    hardware the paper results come from."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@torch.no_grad()
def batched(fn, X, bs=256):
    out = []
    for i in range(0, len(X), bs):
        with amp(X):
            out.append(fn(X[i:i + bs]).float())
    return torch.cat(out)


@torch.no_grad()
def accuracy(net, X, y) -> float:
    net.eval()
    pred = batched(net, X).argmax(1)
    return float((pred == y).float().mean())


def train(net, X, Y, epochs, args, gen, eval_sets, grad_hook=None, epoch_eval=None):
    """SGD on MSE(softmax, one-hot). Returns per-epoch history rows.

    ``grad_hook``, if given, is called as grad_hook(net) after every backward
    pass and before the optimiser step, so it can modify the gradients in
    place (run_e2e_multitask_proj.py projects them). Parameters with
    requires_grad=False get no gradient and are left unchanged by the step.

    ``epoch_eval``, if given, is called as epoch_eval(net) after every epoch
    and its dict replaces the two default test accuracies in the history row
    (the class-incremental runs record their own accuracies this way)."""
    groups = [{"params": net.head.parameters(), "lr": args.head_lr}]
    if net.backbone is not None:
        groups.append({"params": net.backbone.parameters(), "lr": args.lr})
    opt = torch.optim.SGD(groups, momentum=args.momentum)
    n = len(X)
    hist = []
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(n, generator=gen).to(X.device)
        tot = 0.0
        for i in range(0, n, args.batch_size):
            idx = perm[i:i + args.batch_size]
            with amp(X):
                logits = net(X[idx])
            loss = F.mse_loss(torch.softmax(logits.float(), dim=1), Y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if grad_hook is not None:
                grad_hook(net)
            opt.step()
            tot += loss.item() * len(idx)
        if epoch_eval is not None:
            hist.append({"train_loss": tot / n, **epoch_eval(net)})
            continue
        hist.append({
            "train_loss": tot / n,
            "test_acc_task1": accuracy(net, *eval_sets["task1"]),
            "test_acc_task2": accuracy(net, *eval_sets["task2"]),
        })
    return hist


def tensor_change(before: dict, after: dict) -> dict:
    """Per parameter tensor: (||after - before||, ||before||), both L2 norms."""
    return {
        k: (float(f64(after[k] - a).norm()), float(f64(a).norm()))
        for k, a in before.items() if a.is_floating_point()
    }


def group_change(tc: dict) -> dict:
    """Relative L2 change ||after - before|| / ||before|| per parameter group.

    Groups: whole backbone, embedding (patch/pos/cls), each transformer block,
    final norm, and the head. ``tc`` is the output of tensor_change().
    """
    num, den = {}, {}
    for k, (d, n) in tc.items():
        if k.startswith("head."):
            groups = ["head"]
        else:
            name = k[len("backbone."):]
            if name.startswith("blocks."):
                g = "block%02d" % int(name.split(".")[1])
            elif name.startswith("norm."):
                g = "final_norm"
            else:
                g = "embed"
            groups = ["backbone", g]
        for g in groups:
            num[g] = num.get(g, 0.0) + d ** 2
            den[g] = den.get(g, 0.0) + n ** 2
    return {f"w_{g}": (num[g] / den[g]) ** 0.5 if den[g] > 0 else float("nan")
            for g in sorted(num)}


def linear_cka(A: torch.Tensor, B: torch.Tensor) -> float:
    A = f64(A) - f64(A).mean(0)
    B = f64(B) - f64(B).mean(0)
    return float((A.T @ B).norm() ** 2 / ((A.T @ A).norm() * (B.T @ B).norm()))


def feature_change(before: dict, after: dict, k: int) -> dict:
    """Change of the features between two models on the same inputs.

    cos_*:  mean per-sample cosine similarity of phi(x) before vs after
    cka_*:  linear CKA of the two feature matrices
    subspace_t1: mean canonical correlation between the top-k PCA subspaces of
                 the task-1 training features (the subspace novelty is built on)
    """
    out = {}
    for name in ("t1_test", "t2_test"):
        out[f"cos_{name}"] = float(F.cosine_similarity(before[name], after[name]).mean())
        out[f"cka_{name}"] = linear_cka(before[name], after[name])
    out["subspace_t1"] = estimate_rho_a(before["t1_train"], after["t1_train"], k)[0]
    return out


def compact(snap: dict) -> dict:
    """Snapshot for storage: features in half precision, logits as they are."""
    return {"features": {n: f.half() for n, f in snap["features"].items()},
            "logits": snap["logits"]}


def save_artifacts(path: Path, art: dict):
    """Write one pair's artifacts. Layout of the saved dict:

      pair_name, task1_classes, task2_classes, rho_a, args
      sample_index[split]   global CIFAR-100 indices of the split's samples
      labels[split]         local labels 0..C-1
      scores[name]          task-2 training scores from the task-1 model
      selected[cond]        indices into the task-2 training split
      stages[stage]         {"features": {split: [N, D] float16},
                             "logits":   {split: [N, C] float32}}
      tensor_change[stage]  {param name: (||delta||, ||before||)}

    splits: t1_train, t1_test, t2_train, t2_test
    stages: "pretrained", "task1", and one "b{budget}/{method}" per condition
            (tensor_change of "task1" is relative to pretrained, that of a
            task-2 condition relative to the task-1 model)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(art, tmp)
    tmp.replace(path)


def task_subset(imgs, labels, task, device):
    """Images, local labels (0..C-1, shared head), one-hot targets, and the
    global dataset indices of a task's samples."""
    classes = sorted(task.cifar_indices)
    mask = torch.isin(labels, torch.tensor(classes))
    x = imgs[mask].to(device)
    y = torch.searchsorted(torch.tensor(classes), labels[mask]).to(device)
    return x, y, F.one_hot(y, len(classes)).float(), mask.nonzero().squeeze(1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", required=True)
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--model-name", default="vit_base_patch16_224")
    p.add_argument("--freeze-backbone", action="store_true")
    p.add_argument("--n-pairs", type=int, default=30)
    p.add_argument("--classes-per-task", type=int, default=5)
    p.add_argument("--pair-seed", type=int, default=0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budgets", nargs="+", type=float, default=[0.3, 0.5, 0.7])
    p.add_argument("--methods", nargs="+", default=["random", "score_c_norm", "score_a_norm"],
                   choices=METHODS,
                   help="default: random and the norm-normalised scores (the paper's Eq. 10); "
                        "score_a / score_c are the unnormalised versions")
    p.add_argument("--pca-rank", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3, help="backbone learning rate")
    p.add_argument("--head-lr", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs-task1", type=int, default=5)
    p.add_argument("--epochs-task2", type=int, default=15)
    p.add_argument("--save-artifacts", action="store_true",
                   help="save features, logits, scores, selections per pair "
                        "(ViT-B: about 10 MB per stage, 160 MB per pair "
                        "for 3 budgets x 5 methods)")
    p.add_argument("--save-task1-ckpt", action="store_true",
                   help="save the model weights after task 1 "
                        "(ViT-B: about 340 MB per pair)")
    p.add_argument("--save-task2-ckpt", action="store_true",
                   help="save the model weights after task 2 for every condition "
                        "(ViT-B: about 340 MB each, 5 GB per pair for "
                        "3 budgets x 5 methods)")
    return p.parse_args()


def main():
    args = parse_args()
    import timm
    from torchvision import datasets

    device = pick_device()
    log(f"device: {device}")
    out = Path(args.output)
    epoch_csv = str(out.with_name(out.stem + "_epoch_test_acc.csv"))
    drift_csv = str(out.with_name(out.stem + "_drift.csv"))
    art_dir = out.with_name(out.stem + "_artifacts")
    done = set(pd.read_csv(out)["pair_name"]) if out.exists() else set()

    tr = datasets.CIFAR100(root=args.data_dir, train=True, download=True)
    te = datasets.CIFAR100(root=args.data_dir, train=False, download=True)
    tr_x, tr_y = torch.from_numpy(tr.data), torch.tensor(tr.targets)
    te_x, te_y = torch.from_numpy(te.data), torch.tensor(te.targets)

    backbone = timm.create_model(args.model_name, pretrained=True, num_classes=0).to(device)
    feat_dim = backbone.num_features
    pretrained = {k: v.clone() for k, v in backbone.state_dict().items()}
    mode = "frozen" if args.freeze_backbone else "e2e"
    if args.freeze_backbone:
        backbone.eval()
        embed = lambda x: batched(lambda b: backbone(prep(b, device)), x)

    pairs = load_task_pairs(args.n_pairs, args.classes_per_task, args.pair_seed)
    C = args.classes_per_task
    meta = {"mode": mode, "seed": args.seed, "lr": args.lr, "head_lr": args.head_lr,
            "batch_size": args.batch_size, "epochs_task1": args.epochs_task1,
            "epochs_task2": args.epochs_task2}
    log(f"mode={mode} pairs={len(pairs)} budgets={args.budgets} methods={args.methods} "
        f"lr={args.lr} head_lr={args.head_lr} bs={args.batch_size} "
        f"epochs={args.epochs_task1}+{args.epochs_task2}")

    for pair in pairs:
        if pair.name in done:
            log(f"{pair.name}: already done, skipping")
            continue
        t0 = time.time()
        set_seed(args.seed)
        gen = torch.Generator().manual_seed(args.seed)

        X1, y1, Y1, i1 = task_subset(tr_x, tr_y, pair.task1, device)
        X2, y2, Y2, i2 = task_subset(tr_x, tr_y, pair.task2, device)
        X1t, y1t, _, i1t = task_subset(te_x, te_y, pair.task1, device)
        X2t, y2t, _, i2t = task_subset(te_x, te_y, pair.task2, device)

        if args.freeze_backbone:
            X1, X2, X1t, X2t = (embed(x) for x in (X1, X2, X1t, X2t))
            net = Net(None, feat_dim, C).to(device)
        else:
            backbone.load_state_dict(pretrained)
            net = Net(backbone, feat_dim, C).to(device)
        eval_sets = {"task1": (X1t, y1t), "task2": (X2t, y2t)}

        splits = {"t1_train": X1, "t1_test": X1t, "t2_train": X2, "t2_test": X2t}

        def snapshot():
            """Features and logits of the current model on all four splits."""
            net.eval()
            feats = {n: batched(net.features, x) for n, x in splits.items()}
            with torch.no_grad():
                logits = {n: net.head(f).cpu() for n, f in feats.items()}
            return {"features": {n: f.cpu() for n, f in feats.items()}, "logits": logits}

        state0 = {k: v.clone() for k, v in net.state_dict().items()}
        snap0 = snapshot()

        # ---- Task 1 ----
        hist1 = train(net, X1, Y1, args.epochs_task1, args, gen, eval_sets)
        acc1_before = hist1[-1]["test_acc_task1"]
        state1 = {k: v.clone() for k, v in net.state_dict().items()}

        # ---- Scores from the task-1 model (fixed afterwards) ----
        snap1 = snapshot()
        F1 = snap1["features"]["t1_train"]
        F2 = snap1["features"]["t2_train"]
        rho_a, _, V1, _ = estimate_rho_a(F1, F2, args.pca_rank)
        probs = torch.softmax(snap1["logits"]["t2_train"], dim=1)
        scores = {
            "score_a": torch.sum((probs - Y2.cpu()) ** 2, dim=1),
            "score_c": compute_novelty_norms(F2, torch.from_numpy(V1).float()),
        }
        phi_norm_sq = torch.sum(F2 ** 2, dim=1).clamp_min(1e-12)
        scores["score_a_norm"] = scores["score_a"] / phi_norm_sq
        scores["score_c_norm"] = scores["score_c"] / phi_norm_sq

        base = {"pair_name": pair.name, "rho_a": rho_a, **meta}
        epoch_rows = [
            {**base, "phase": "task1", "method": TASK1_MARKER, "budget": -1.0,
             "global_epoch_idx": i + 1, **h}
            for i, h in enumerate(hist1)
        ]
        final_rows = []
        tc1 = tensor_change(state0, state1)
        drift_rows = [{**base, "stage": "task1", "method": TASK1_MARKER, "budget": -1.0,
                       **group_change(tc1),
                       **feature_change(snap0["features"], snap1["features"], args.pca_rank)}]
        art = {
            "pair_name": pair.name, "rho_a": rho_a, "args": vars(args),
            "task1_classes": pair.task1.fine_classes,
            "task2_classes": pair.task2.fine_classes,
            "sample_index": {"t1_train": i1, "t1_test": i1t, "t2_train": i2, "t2_test": i2t},
            "labels": {"t1_train": y1.cpu(), "t1_test": y1t.cpu(),
                       "t2_train": y2.cpu(), "t2_test": y2t.cpu()},
            "scores": scores, "selected": {},
            "stages": {"pretrained": compact(snap0), "task1": compact(snap1)},
            "tensor_change": {"task1": tc1},
        }
        if args.save_task1_ckpt:
            art_dir.mkdir(parents=True, exist_ok=True)
            torch.save({k: v.cpu() for k, v in state1.items()},
                       art_dir / f"{pair.name}_task1.pt")

        # ---- Task 2 ----
        n2 = len(X2)
        for budget in args.budgets:
            k = max(1, int(budget * n2))
            for method in args.methods:
                if method == "random":
                    idx = select_random(n2, k, seed=args.seed)
                else:
                    idx = select_topk(scores[method], k)
                idx = idx.to(device)
                net.load_state_dict(state1)
                gen2 = torch.Generator().manual_seed(args.seed)
                hist2 = train(net, X2[idx], Y2[idx], args.epochs_task2, args, gen2, eval_sets)
                epoch_rows += [
                    {**base, "phase": "task2", "method": method, "budget": budget,
                     "global_epoch_idx": args.epochs_task1 + i + 1, **h}
                    for i, h in enumerate(hist2)
                ]
                snap2 = snapshot()
                tc2 = tensor_change(state1, net.state_dict())
                cond = f"b{budget:g}/{method}"
                art["selected"][cond] = idx.cpu()
                art["stages"][cond] = compact(snap2)
                art["tensor_change"][cond] = tc2
                if args.save_task2_ckpt:
                    art_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({k: v.cpu() for k, v in net.state_dict().items()},
                               art_dir / f"{pair.name}_b{budget:g}_{method}.pt")
                drift_rows.append({
                    **base, "stage": "task2", "method": method, "budget": budget,
                    **group_change(tc2),
                    **feature_change(snap1["features"], snap2["features"], args.pca_rank)})
                final_rows.append({
                    **base, "budget": budget, "k": k, "method": method,
                    "acc1_W1": acc1_before,
                    "acc1_W2": hist2[-1]["test_acc_task1"],
                    "acc2_W2": hist2[-1]["test_acc_task2"],
                })

        if args.save_artifacts:
            save_artifacts(art_dir / f"{pair.name}.pt", art)
        append_rows_to_csv(drift_csv, drift_rows)
        append_rows_to_csv(epoch_csv, epoch_rows)
        append_rows_to_csv(str(out), final_rows)
        summ = " | ".join(
            f"{r['method']}@{r['budget']:g}: t1={r['acc1_W2']:.3f} t2={r['acc2_W2']:.3f}"
            for r in final_rows
        )
        log(f"{pair.name} rho_a={rho_a:.2f} acc1_W1={acc1_before:.3f} | {summ} "
            f"| {time.time() - t0:.0f}s")

    log(f"Finished. {out} | {epoch_csv}", "ok")


if __name__ == "__main__":
    main()
