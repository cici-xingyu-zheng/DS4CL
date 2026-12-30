#!/usr/bin/env python3
"""Paired task-2 experiment on class composition, novelty and gradient projection.

Use the first two tasks of the five-task CIFAR-100 sequences, keeping the
25-output head and loss. Each sequence has one task-1 checkpoint, one GPM
projector and five subsets. The projection switch changes only the gradient
hook. Write a complete sequence at a time, including task-2 epoch zero.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from run_e2e_multitask import class_metrics, class_targets, make_sequences
from run_e2e_multitask_proj import (Projector, collect_grams, gpm_extend, gpm_trainable,
                                    linear_layers, set_trainable)
from run_e2e_sweep import Net, batched, pick_device, task_subset, train
from src.scores import compute_novelty_norms
from src.selection import class_control_subsets
from src.subspace import estimate_rho_a
from src.utils import log, set_seed

C = 5
N_TASKS = 5


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", required=True, type=Path, help="Epoch CSV, resumable by sequence")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--n-seqs", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model-name", default="vit_base_patch16_224")
    p.add_argument("--budget", type=float, default=0.7)
    p.add_argument("--gpm-eps", type=float, default=0.95)
    p.add_argument("--gpm-images", type=int, default=300)
    p.add_argument("--gpm-max-vectors", type=int, default=20000)
    p.add_argument("--pca-rank", type=int, default=50)
    p.add_argument("--epochs-task1", type=int, default=5)
    p.add_argument("--epochs-later", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--head-lr", type=float, default=1e-2)
    p.add_argument("--momentum", type=float, default=0.9)
    args = p.parse_args()
    if not 1 <= args.n_seqs <= 30:
        p.error("choose 1 to 30 of the stored task sequences")
    if not (0 < args.gpm_eps <= 1 and 0 < args.budget <= 1):
        p.error("GPM threshold and budget must be in (0, 1]")
    if min(args.epochs_task1, args.epochs_later, args.batch_size, args.pca_rank,
           args.gpm_images, args.gpm_max_vectors) < 1:
        p.error("epochs, batch size, PCA rank and GPM sample counts must be positive")
    return args


def task2_metrics(net, test_sets):
    # Use the ten seen classes for both CIL accuracies even at epoch zero.
    old, new = [class_metrics(net, *data, t, 2, C) for t, data in enumerate(test_sets)]
    return dict(test_cil_task1=old["acc_cil"], test_cil_current=new["acc_cil"],
                test_til_task1=old["acc_til"], test_til_current=new["acc_til"],
                mse_task1=old["test_mse"], mse_current=new["test_mse"],
                frac_newest_task1=old["frac_newest"])


def task1_projector(net, images, args):
    grams, _ = collect_grams(net, images, args.gpm_images, args.gpm_max_vectors,
                             torch.Generator().manual_seed(args.seed + 1000))
    hook = Projector()
    for name, layer in linear_layers(net).items():
        basis, _, _ = gpm_extend(grams.pop(name), None, args.gpm_eps)
        hook.add(layer.weight, basis)
    return hook


def run_pair(net, train_sets, test_sets, args):
    (x1, _, y1), (x2, labels, y2) = class_targets(train_sets, C, C * N_TASKS)
    set_trainable(net)
    train(net, x1, y1, args.epochs_task1, args, torch.Generator().manual_seed(args.seed),
          {"task1": test_sets[0], "task2": test_sets[1]})
    state1 = {k: v.clone() for k, v in net.state_dict().items()}
    initial = task2_metrics(net, test_sets)
    f1, f2 = (batched(net.features, x).cpu() for x in (x1, x2))
    rho, _, v1, _ = estimate_rho_a(f1, f2, args.pca_rank)
    novelty = compute_novelty_norms(f2, torch.from_numpy(v1).float())
    novelty /= f2.square().sum(1).clamp_min(1e-12)
    subsets = class_control_subsets(novelty, labels.cpu(), args.budget, args.seed)
    set_trainable(net, gpm_trainable(net))
    projector = task1_projector(net, x1, args)

    def epoch_metrics(model):
        kept = hook.pop_kept_fraction() if hook is not None else float("nan")
        return {**task2_metrics(model, test_sets), "grad_kept": kept}

    rows = []
    for name, idx in subsets.items():
        idx = idx.to(x2.device)
        counts = torch.bincount(labels[idx], minlength=C).tolist()
        for projection, hook in [("off", None), ("gpm", projector)]:
            net.load_state_dict(state1)
            set_seed(args.seed)
            history = train(net, x2[idx], y2[idx], args.epochs_later, args,
                            torch.Generator().manual_seed(args.seed), eval_sets=None,
                            grad_hook=hook, epoch_eval=epoch_metrics)
            history.insert(0, {**initial, "train_loss": float("nan"), "grad_kept": float("nan")})
            for epoch, metrics in enumerate(history):
                rows.append(dict(selection=name, projection=projection, epoch=epoch,
                                 rho_a_12=rho, class_counts=json.dumps(counts),
                                 n_selected=len(idx), **metrics))
            log(f"{name} {projection} counts={counts} task2={history[-1]['test_cil_current']:.3f}")
    return rows


def main():
    import timm
    from torchvision.datasets import CIFAR100

    args = parse_args()
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in ("output", "data_dir", "n_seqs")}
    results = pd.read_csv(out) if out.exists() else pd.DataFrame()
    if out.exists() and (results.empty or any(k not in results or not results[k].eq(v).all()
                                             for k, v in config.items())):
        raise ValueError("Output configuration differs. Use a new --output path.")
    done = set(results.get("seq_name", []))
    seqs = make_sequences(args.n_seqs, N_TASKS, C, pair_seed=0)
    todo = [seq for seq in seqs if seq["name"] not in done]
    if not todo:
        log("All requested sequences already complete.")
        return

    device = pick_device()
    if device.type == "mps":  # GPM uses float64 Gram matrices.
        device = torch.device("cpu")
    log(f"device={device}, remaining sequences={len(todo)}")

    def load(training):
        data = CIFAR100(root=args.data_dir, train=training, download=True)
        return torch.from_numpy(data.data), torch.tensor(data.targets)

    tr, te = load(True), load(False)
    backbone = timm.create_model(args.model_name, pretrained=True, num_classes=0).to(device)
    pretrained = {k: v.clone() for k, v in backbone.state_dict().items()}
    for seq in todo:
        log(f"Starting {seq['name']}")
        set_seed(args.seed)
        tasks = [SimpleNamespace(cifar_indices=c) for c in seq["tasks"][:2]]
        train_sets = [task_subset(*tr, task, device)[:3] for task in tasks]
        test_sets = [task_subset(*te, task, device)[:2] for task in tasks]
        backbone.load_state_dict(pretrained)
        net = Net(backbone, backbone.num_features, C * N_TASKS).to(device)
        rows = run_pair(net, train_sets, test_sets, args)
        block = pd.DataFrame(rows).assign(seq_name=seq["name"], **config)
        results = pd.concat([results, block], ignore_index=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        results.to_csv(tmp, index=False)
        tmp.replace(out)
        log(f"Saved {seq['name']} to {out}")


if __name__ == "__main__":
    main()
