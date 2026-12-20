#!/usr/bin/env python3
"""
Nonlinear continual-learning sweep on random fine-class task pairs.

Compared with the linear pseudo-inverse pipeline, this script replaces the
Task-1/Task-2 predictor with a 1-layer or 2-layer dense softmax head trained
by vanilla SGD with MSE loss. Backbone feature extraction and data selection
logic stay unchanged.

Per-epoch training curves (last-batch MSE loss; per-task train/test accuracy)
are appended to three CSV files next to the main ``--output`` CSV:
``*_epoch_loss.csv``, ``*_epoch_train_acc.csv``, ``*_epoch_test_acc.csv``.
Train acc uses full Task1 train and, during Task2 training, the selected Task2
train subset only; test acc uses full test sets for each task. Task2 train acc
is omitted (empty) during Task1 epochs. ``global_epoch_idx`` runs
1..(epochs_task1+epochs_task2).
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder has its own src/

import torch
from tqdm import tqdm

from src.utils import set_seed, append_rows_to_csv, get_device, log
from src.data import load_task_pairs, get_task_data, get_full_head_targets
from src.subspace import estimate_rho_a
from src.scores import compute_all_scores_with_model
from src.selection import run_selection, apply_selection
from src.training import train_task1_dense, train_task2_sequential_dense
from src.evaluation import evaluate_continual_models


# The paper's scores (Eq. 10) are the norm-normalised ones. The unnormalised
# score_a / score_c remain available through --methods.
DEFAULT_METHODS = ["random", "score_a_norm", "score_c_norm"]
DEFAULT_BUDGETS = [0.3, 0.5, 0.7]
PCA_SEED = 0   # seed set before the PCA of each pair

CSV_COLUMNS: List[str] = [
    "pair_name", "task1", "task2", "rho_a",
    "budget", "k", "seed",
    "score_function", "method",
    "eps1_W0", "eps1_W1", "eps1_W2",
    "eps2_W0", "eps2_W1", "eps2_W2",
    "retention", "task2_perf", "transfer", "joint_J",
    "acc1_W1", "acc1_W2", "acc2_W2",
    "model_type", "hidden_dim", "output_dim",
    "epochs_task1", "epochs_task2", "lr", "batch_size",
]

# Per-epoch curves (global_epoch_idx runs 1..epochs_task1+epochs_task2).
TASK1_EPOCH_MARKER = "__task1__"

EPOCH_LOSS_FIELDS: List[str] = [
    "pair_name", "task1", "task2", "rho_a",
    "budget", "k", "seed", "score_function", "method",
    "global_epoch_idx", "phase",
    "model_type", "hidden_dim", "output_dim",
    "epochs_task1", "epochs_task2", "lr", "batch_size",
    "loss_mse_last_batch",
]
EPOCH_TRAIN_ACC_FIELDS: List[str] = [
    "pair_name", "task1", "task2", "rho_a",
    "budget", "k", "seed", "score_function", "method",
    "global_epoch_idx", "phase",
    "model_type", "hidden_dim", "output_dim",
    "epochs_task1", "epochs_task2", "lr", "batch_size",
    "train_acc_task1",
    "train_acc_task2",
]
EPOCH_TEST_ACC_FIELDS: List[str] = [
    "pair_name", "task1", "task2", "rho_a",
    "budget", "k", "seed", "score_function", "method",
    "global_epoch_idx", "phase",
    "model_type", "hidden_dim", "output_dim",
    "epochs_task1", "epochs_task2", "lr", "batch_size",
    "test_acc_task1",
    "test_acc_task2",
]


def _epoch_metric_csv_paths(main_output: str) -> tuple[str, str, str]:
    p = Path(main_output)
    stem = p.stem
    parent = p.parent
    return (
        str(parent / f"{stem}_epoch_loss.csv"),
        str(parent / f"{stem}_epoch_train_acc.csv"),
        str(parent / f"{stem}_epoch_test_acc.csv"),
    )


def _append_epoch_history(
    loss_csv: str,
    train_acc_csv: str,
    test_acc_csv: str,
    meta: Dict,
    history: Dict,
    *,
    global_epoch_start: int,
    phase: str,
    budget: float,
    k: int,
    method: str,
    score_function: str,
) -> None:
    losses = history["epoch_mse_last_batch"]
    n = len(losses)
    tr1 = history["train_acc_task1"]
    tr2 = history["train_acc_task2"]
    te1 = history["test_acc_task1"]
    te2 = history["test_acc_task2"]
    if not (len(tr1) == n == len(tr2) == len(te1) == len(te2)):
        raise ValueError("Inconsistent per-epoch per-task history lengths.")

    rows_loss: List[Dict] = []
    rows_train: List[Dict] = []
    rows_test: List[Dict] = []
    for i in range(n):
        row_common = {
            **meta,
            "budget": budget,
            "k": k,
            "score_function": score_function,
            "method": method,
            "global_epoch_idx": global_epoch_start + i,
            "phase": phase,
        }
        rows_loss.append({**row_common, "loss_mse_last_batch": losses[i]})
        rows_train.append(
            {
                **row_common,
                "train_acc_task1": tr1[i],
                "train_acc_task2": tr2[i],
            }
        )
        rows_test.append(
            {
                **row_common,
                "test_acc_task1": te1[i],
                "test_acc_task2": te2[i],
            }
        )

    append_rows_to_csv(loss_csv, rows_loss, fieldnames=EPOCH_LOSS_FIELDS)
    append_rows_to_csv(train_acc_csv, rows_train, fieldnames=EPOCH_TRAIN_ACC_FIELDS)
    append_rows_to_csv(test_acc_csv, rows_test, fieldnames=EPOCH_TEST_ACC_FIELDS)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run nonlinear CL sweep on random pairs")
    p.add_argument("--feature-cache", default="cache/dino_features.pt",
                   help="Feature cache written by `python -m src.backbone` at the repo root.")
    p.add_argument("--output", default="results/nonlinear/mlp/mlp_sweep.csv")

    p.add_argument("--n-pairs", type=int, default=30)
    p.add_argument("--classes-per-task", type=int, default=5)
    p.add_argument("--pair-seed", type=int, default=0)

    p.add_argument("--n-seeds", type=int, default=1)
    p.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    p.add_argument("--budgets", nargs="+", type=float, default=DEFAULT_BUDGETS)
    p.add_argument("--pca-rank", type=int, default=50)

    p.add_argument("--hidden-dim", type=int, default=256,
                   help="<=0 means 1-layer dense head; >0 means 2-layer MLP head")
    p.add_argument("--output-dim", type=int, default=5,
                   help="Head output dimension. For classes_per_task=5: use 5 (shared head, the paper setting) "
                        "or 10 (disjoint head).")
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--epochs-task1", type=int, default=30)
    p.add_argument("--epochs-task2", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)

    p.add_argument("--verbose", action="store_true")
    return p.parse_args()


def _configure_pair_head_mapping(pair, output_dim: int) -> tuple[int, int, int]:
    """Configure task label->neuron mapping for shared/disjoint heads.

    Returns:
        C: total output dim
        task1_offset: neuron offset for task1 accuracy slice
        task2_offset: neuron offset for task2 accuracy slice
    """
    n1 = pair.task1.n_classes
    n2 = pair.task2.n_classes
    if n1 != n2:
        raise ValueError(f"Expected equal classes per task, got {n1} and {n2}")

    valid_dims = {n1, n1 + n2}
    if output_dim not in valid_dims:
        raise ValueError(
            f"Invalid output_dim={output_dim}. Must be one of {sorted(valid_dims)} "
            f"for classes_per_task={n1}."
        )

    t1_sorted = sorted(pair.task1.cifar_indices)
    t2_sorted = sorted(pair.task2.cifar_indices)
    pair.task1.local_labels = {idx: i for i, idx in enumerate(t1_sorted)}

    if output_dim == n1:
        # Shared head: both tasks map to 0..n1-1.
        pair.task2.local_labels = {idx: i for i, idx in enumerate(t2_sorted)}
        return output_dim, 0, 0

    # Disjoint head: task2 uses offset n1..n1+n2-1.
    pair.task2.local_labels = {idx: i + n1 for i, idx in enumerate(t2_sorted)}
    return output_dim, 0, n1


def main() -> None:
    args = parse_args()
    cache_path = args.feature_cache
    device = get_device()

    log(f"Loading feature cache from: {cache_path}")
    cache = torch.load(cache_path, weights_only=False)
    train_feats = cache["train_features"].float()
    train_labels = cache["train_labels"]
    test_feats = cache["test_features"].float()
    test_labels = cache["test_labels"]

    D = train_feats.shape[1]
    pairs = load_task_pairs(args.n_pairs, args.classes_per_task, args.pair_seed)

    model_type = "two_layer_dense_softmax" if args.hidden_dim and args.hidden_dim > 0 else "one_layer_dense_softmax"
    effective_output_dim = args.output_dim if args.output_dim is not None else 2 * args.classes_per_task

    log(f"Pairs={len(pairs)} | Budgets={args.budgets} | Methods={args.methods} | Seeds={args.n_seeds}")
    log(f"Model={model_type} | hidden_dim={args.hidden_dim} | output_dim={effective_output_dim} | lr={args.lr}")

    epoch_loss_csv, epoch_train_csv, epoch_test_csv = _epoch_metric_csv_paths(args.output)
    log(
        f"Per-epoch metrics -> loss: {epoch_loss_csv} | train acc: {epoch_train_csv} | "
        f"test acc: {epoch_test_csv}"
    )

    for pair in tqdm(pairs, desc="pairs", unit="pair"):
        C, t1_offset, t2_offset = _configure_pair_head_mapping(pair, effective_output_dim)
        t1_label = pair.task1.name
        t2_label = pair.task2.name

        # Data for rho_a (feature-space overlap)
        X1_train, _, _ = get_task_data(train_feats, train_labels, pair.task1)
        X2_train, _, _ = get_task_data(train_feats, train_labels, pair.task2)
        # sklearn's PCA uses a randomised solver at this size: seed it, so the
        # novelty subspace of every pair (the first included) is reproducible.
        set_seed(PCA_SEED)
        rho_a, _, V1_np, _ = estimate_rho_a(X1_train, X2_train, args.pca_rank)
        V1 = torch.from_numpy(V1_np).float()

        # Full-head targets used by training/evaluation
        X1_train_fh, Y1_train_fh = get_full_head_targets(train_feats, train_labels, pair.task1, C)
        X2_train_fh, Y2_train_fh = get_full_head_targets(train_feats, train_labels, pair.task2, C)
        X1_test_fh, Y1_test_fh = get_full_head_targets(test_feats, test_labels, pair.task1, C)
        X2_test_fh, Y2_test_fh = get_full_head_targets(test_feats, test_labels, pair.task2, C)
        _, y1_local_train, _ = get_task_data(train_feats, train_labels, pair.task1)
        _, y2_local_train, _ = get_task_data(train_feats, train_labels, pair.task2)
        _, y1_local_test, _ = get_task_data(test_feats, test_labels, pair.task1)
        _, y2_local_test, _ = get_task_data(test_feats, test_labels, pair.task2)
        N2 = X2_train_fh.shape[0]

        for seed in range(args.n_seeds):
            set_seed(seed)

            epoch_meta = {
                "pair_name": pair.name,
                "task1": t1_label,
                "task2": t2_label,
                "rho_a": rho_a,
                "seed": seed,
                "model_type": model_type,
                "hidden_dim": args.hidden_dim,
                "output_dim": C,
                "epochs_task1": args.epochs_task1,
                "epochs_task2": args.epochs_task2,
                "lr": args.lr,
                "batch_size": args.batch_size,
            }

            # Task 1: train acc on full Task1 train only; Task2 train acc N/A until selection.
            eval_task1_epochs = {
                "train": {
                    "task1": (X1_train_fh, y1_local_train, t1_offset, pair.task1.n_classes),
                },
                "test": {
                    "task1": (X1_test_fh, y1_local_test, t1_offset, pair.task1.n_classes),
                    "task2": (X2_test_fh, y2_local_test, t2_offset, pair.task2.n_classes),
                },
            }
            model_w1, hist_task1 = train_task1_dense(
                X1=X1_train_fh,
                Y1=Y1_train_fh,
                input_dim=D,
                output_dim=C,
                hidden_dim=args.hidden_dim,
                lr=args.lr,
                epochs=args.epochs_task1,
                batch_size=args.batch_size,
                seed=seed,
                device=device,
                per_epoch_eval=eval_task1_epochs,
                return_history=True,
            )
            _append_epoch_history(
                epoch_loss_csv,
                epoch_train_csv,
                epoch_test_csv,
                epoch_meta,
                hist_task1,
                global_epoch_start=1,
                phase="task1",
                budget=-1.0,
                k=-1,
                method=TASK1_EPOCH_MARKER,
                score_function=TASK1_EPOCH_MARKER,
            )

            # Score all Task-2 samples once per (pair, seed)
            all_scores = compute_all_scores_with_model(X2_train_fh, Y2_train_fh, model_w1, V1)

            for budget in args.budgets:
                k = max(1, int(budget * N2))
                for method in args.methods:
                    indices, _ = run_selection(all_scores, method, k, seed=seed)
                    X2_sel, Y2_sel = apply_selection(X2_train_fh, Y2_train_fh, indices)
                    idx_cpu = indices.detach().cpu().long()
                    y2_sel = y2_local_train[idx_cpu]

                    eval_task2_epochs = {
                        "train": {
                            "task1": (X1_train_fh, y1_local_train, t1_offset, pair.task1.n_classes),
                            "task2": (X2_sel, y2_sel, t2_offset, pair.task2.n_classes),
                        },
                        "test": {
                            "task1": (X1_test_fh, y1_local_test, t1_offset, pair.task1.n_classes),
                            "task2": (X2_test_fh, y2_local_test, t2_offset, pair.task2.n_classes),
                        },
                    }
                    model_w2, hist_task2 = train_task2_sequential_dense(
                        model_w1=model_w1,
                        X2_sel=X2_sel,
                        Y2_sel=Y2_sel,
                        input_dim=D,
                        output_dim=C,
                        hidden_dim=args.hidden_dim,
                        lr=args.lr,
                        epochs=args.epochs_task2,
                        batch_size=args.batch_size,
                        seed=seed,
                        device=device,
                        per_epoch_eval=eval_task2_epochs,
                        return_history=True,
                    )
                    _append_epoch_history(
                        epoch_loss_csv,
                        epoch_train_csv,
                        epoch_test_csv,
                        epoch_meta,
                        hist_task2,
                        global_epoch_start=args.epochs_task1 + 1,
                        phase="task2",
                        budget=budget,
                        k=k,
                        method=method,
                        score_function=method,
                    )

                    metrics = evaluate_continual_models(
                        model_w1=model_w1,
                        model_w2=model_w2,
                        X1_test=X1_test_fh,
                        Y1_test=Y1_test_fh,
                        y1_local=y1_local_test,
                        X2_test=X2_test_fh,
                        Y2_test=Y2_test_fh,
                        y2_local=y2_local_test,
                        task1_offset=t1_offset,
                        task2_offset=t2_offset,
                        n_classes_1=pair.task1.n_classes,
                        n_classes_2=pair.task2.n_classes,
                    )

                    row = {
                        "pair_name": pair.name,
                        "task1": t1_label,
                        "task2": t2_label,
                        "rho_a": rho_a,
                        "budget": budget,
                        "k": k,
                        "seed": seed,
                        "score_function": method,
                        "method": method,
                        "eps1_W0": metrics.task1_loss_baseline,
                        "eps1_W1": metrics.task1_loss_before,
                        "eps1_W2": metrics.task1_loss_after,
                        "eps2_W0": metrics.task2_loss_baseline,
                        "eps2_W1": metrics.task2_loss_before,
                        "eps2_W2": metrics.task2_loss_after,
                        "retention": metrics.retention,
                        "task2_perf": metrics.task2_perf,
                        "transfer": metrics.transfer,
                        "joint_J": metrics.joint_J,
                        "acc1_W1": metrics.task1_acc_before,
                        "acc1_W2": metrics.task1_acc_after,
                        "acc2_W2": metrics.task2_acc_after,
                        "model_type": model_type,
                        "hidden_dim": args.hidden_dim,
                        "output_dim": C,
                        "epochs_task1": args.epochs_task1,
                        "epochs_task2": args.epochs_task2,
                        "lr": args.lr,
                        "batch_size": args.batch_size,
                    }
                    append_rows_to_csv(args.output, [row], fieldnames=CSV_COLUMNS)

                    if args.verbose:
                        log(
                            f"{pair.name} | s={seed} | b={budget:.2f} | {method} "
                            f"-> RT={metrics.retention:.3f}, T2={metrics.task2_perf:.3f}, J={metrics.joint_J:.3f}"
                        )

    log(
        f"Finished. Main CSV: {args.output} | epoch curves: "
        f"{epoch_loss_csv}, {epoch_train_csv}, {epoch_test_csv}",
        "ok",
    )


if __name__ == "__main__":
    main()
