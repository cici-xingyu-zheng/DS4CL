"""
Evaluation module: compute performance metrics matching the theory.

Metrics (from the paper):
  epsilon_mu[W] = (1/Ny) ||W A_mu - B_mu||^2_F  -> MSE on task mu
  Delta_epsilon^TF  = epsilon_2[W_0] - epsilon_2[W_1]  -> transfer (zero-shot improvement)
  Delta_epsilon^RT  = 1 - epsilon_1[W_2]                -> retention (how well Task 1 is preserved)
  Delta_epsilon^T2  = 1 - epsilon_2[W_2]                -> task-2 performance
  J(k)   = Delta_epsilon^RT + Delta_epsilon^T2           -> joint performance
"""

from typing import Sequence, Tuple
from dataclasses import dataclass

import torch


@dataclass
class ContinualMetrics:
    """All evaluation metrics for a single experiment."""
    # Raw MSE losses
    task1_loss_after:  float    # epsilon_1[W_2] -- Task 1 loss after Task 2 training
    task2_loss_after:  float    # epsilon_2[W_2] -- Task 2 loss after Task 2 training
    task1_loss_before: float    # epsilon_1[W_1] -- Task 1 loss after Task 1 training (baseline)
    task2_loss_before: float    # epsilon_2[W_1] -- Task 2 loss before Task 2 training (transfer)

    # Normalized performance measures
    retention: float            # Delta_epsilon^RT = 1 - epsilon_1[W_2] / epsilon_1[W_0]
    task2_perf: float           # Delta_epsilon^T2 = 1 - epsilon_2[W_2] / epsilon_2[W_0]
    transfer: float             # Delta_epsilon^TF = 1 - epsilon_2[W_1] / epsilon_2[W_0]
    joint_J: float              # J = Delta_epsilon^RT + Delta_epsilon^T2
    
    # Classification accuracy (supplementary, not in theory)
    task1_acc_after: float
    task2_acc_after: float
    task1_acc_before: float

    # W=0 baseline losses (used as normalization denominators above)
    task1_loss_baseline: float  # epsilon_1[W_0] = mean(Y1_test^2)
    task2_loss_baseline: float  # epsilon_2[W_0] = mean(Y2_test^2)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def mse_loss(W: torch.Tensor, X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute normalized MSE: (1/C) ||WX^T - Y^T||^2_F / N.

    This matches the theory's epsilon_mu[W] = (1/Ny) ||W A_mu - B_mu||^2_F
    where the average is over samples (latent draws s).
    """
    pred = X @ W.T         # [N, C]
    mse = torch.mean((pred - Y) ** 2).item()
    return mse


def classification_accuracy(
    W: torch.Tensor,
    X: torch.Tensor,
    y_local: torch.Tensor,
    task_neuron_offset: int = 0,
    n_task_classes: int = 10,
) -> float:
    """Compute classification accuracy for a specific task.
    
    Args:
        W: [C_total, D] full head
        X: [N, D] features
        y_local: [N] local labels (0..C_task-1) adjusted for head offset
        task_neuron_offset: Starting neuron index for this task
        n_task_classes: Number of classes for this task
    """
    logits = X @ W.T      # [N, C_total]
    # Only look at the neurons for this task
    task_logits = logits[:, task_neuron_offset:task_neuron_offset + n_task_classes]
    preds = torch.argmax(task_logits, dim=1)
    # y_local should already be relative to task_neuron_offset
    y_relative = y_local - task_neuron_offset
    acc = (preds == y_relative).float().mean().item()
    return acc


def evaluate_continual(
    W1: torch.Tensor,          # [C, D] head after Task 1 training
    W2: torch.Tensor,          # [C, D] head after Task 2 training (sequential)
    X1_test: torch.Tensor,     # [N1, D] Task 1 test features
    Y1_test: torch.Tensor,     # [N1, C] Task 1 test targets (one-hot, full head)
    y1_local: torch.Tensor,    # [N1] Task 1 local labels
    X2_test: torch.Tensor,     # [N2, D] Task 2 test features
    Y2_test: torch.Tensor,     # [N2, C] Task 2 test targets (one-hot, full head)
    y2_local: torch.Tensor,    # [N2] Task 2 local labels
    task1_offset: int = 0,
    task2_offset: int = 0,
    n_classes_1: int = 10,
    n_classes_2: int = 10,
) -> ContinualMetrics:
    """Evaluate all continual learning metrics.
    
    Uses W=0 as the baseline for normalization (matching the theory).
    """
    C, D = W1.shape
    
    # Baseline losses (W=0): epsilon_mu[W_0] = mean(Y^2)
    baseline_loss_1 = torch.mean(Y1_test ** 2).item()
    baseline_loss_2 = torch.mean(Y2_test ** 2).item()
    
    # Before Task 2 training
    task1_loss_before = mse_loss(W1, X1_test, Y1_test)
    task2_loss_before = mse_loss(W1, X2_test, Y2_test)
    
    # After Task 2 training
    task1_loss_after = mse_loss(W2, X1_test, Y1_test)
    task2_loss_after = mse_loss(W2, X2_test, Y2_test)
    
    # Normalized performance (matching paper's definitions)
    # Guard against division by zero
    eps = 1e-10
    retention = 1.0 - task1_loss_after / max(baseline_loss_1, eps)
    task2_perf = 1.0 - task2_loss_after / max(baseline_loss_2, eps)
    transfer = 1.0 - task2_loss_before / max(baseline_loss_2, eps)
    joint_J = retention + task2_perf
    
    # Classification accuracy (supplementary)
    task1_acc_before = classification_accuracy(W1, X1_test, y1_local, task1_offset, n_classes_1)
    task1_acc_after = classification_accuracy(W2, X1_test, y1_local, task1_offset, n_classes_1)
    task2_acc_after = classification_accuracy(W2, X2_test, y2_local, task2_offset, n_classes_2)
    
    return ContinualMetrics(
        task1_loss_after=task1_loss_after,
        task2_loss_after=task2_loss_after,
        task1_loss_before=task1_loss_before,
        task2_loss_before=task2_loss_before,
        retention=retention,
        task2_perf=task2_perf,
        transfer=transfer,
        joint_J=joint_J,
        task1_acc_after=task1_acc_after,
        task2_acc_after=task2_acc_after,
        task1_acc_before=task1_acc_before,
        task1_loss_baseline=baseline_loss_1,
        task2_loss_baseline=baseline_loss_2,
    )


@torch.no_grad()
def mse_loss_model(model, X: torch.Tensor, Y: torch.Tensor) -> float:
    """Compute normalized MSE using a model that outputs logits/probabilities."""
    pred = model(X)
    if pred.ndim != 2:
        raise ValueError(f"Model output must be [N, C], got shape {tuple(pred.shape)}")
    row_sums = torch.sum(pred, dim=1, keepdim=True)
    looks_like_probs = (
        torch.all(pred >= 0).item()
        and torch.all(pred <= 1).item()
        and torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-3, rtol=1e-3)
    )
    probs = pred if looks_like_probs else torch.softmax(pred, dim=1)
    mse = torch.mean((probs - Y) ** 2).item()
    return mse


@torch.no_grad()
def classification_accuracy_model(
    model,
    X: torch.Tensor,
    y_local: torch.Tensor,
    task_neuron_offset: int = 0,
    n_task_classes: int = 10,
) -> float:
    """Classification accuracy from model predictions on task-specific neuron slice."""
    out = model(X)
    if out.ndim != 2:
        raise ValueError(f"Model output must be [N, C], got shape {tuple(out.shape)}")
    task_out = out[:, task_neuron_offset:task_neuron_offset + n_task_classes]
    preds = torch.argmax(task_out, dim=1)
    y_relative = y_local - task_neuron_offset
    acc = (preds == y_relative).float().mean().item()
    return acc


@torch.no_grad()
def pooled_classification_accuracy_model(
    model,
    task_specs: Sequence[Tuple[torch.Tensor, torch.Tensor, int, int]],
    device: torch.device,
) -> float:
    """Micro-average accuracy: sum(correct) / sum(N) over all task splits.

    Each spec is (X, y_local, task_neuron_offset, n_task_classes). All rows
    across specs are evaluated with the same model; each row uses the
    corresponding output slice for argmax vs label.
    """
    total_correct = 0
    total_n = 0
    for X, y_local, task_neuron_offset, n_task_classes in task_specs:
        X = X.to(device)
        y_local = y_local.to(device)
        out = model(X)
        if out.ndim != 2:
            raise ValueError(f"Model output must be [N, C], got shape {tuple(out.shape)}")
        lo = task_neuron_offset
        hi = lo + n_task_classes
        task_out = out[:, lo:hi]
        preds = torch.argmax(task_out, dim=1)
        y_relative = y_local - task_neuron_offset
        total_correct += int((preds == y_relative).sum().item())
        total_n += int(X.shape[0])
    if total_n == 0:
        return 0.0
    return total_correct / total_n


@torch.no_grad()
def evaluate_continual_models(
    model_w1,
    model_w2,
    X1_test: torch.Tensor,
    Y1_test: torch.Tensor,
    y1_local: torch.Tensor,
    X2_test: torch.Tensor,
    Y2_test: torch.Tensor,
    y2_local: torch.Tensor,
    task1_offset: int = 0,
    task2_offset: int = 0,
    n_classes_1: int = 10,
    n_classes_2: int = 10,
) -> ContinualMetrics:
    """Evaluate continual metrics for neural-network predictors."""
    baseline_loss_1 = torch.mean(Y1_test ** 2).item()
    baseline_loss_2 = torch.mean(Y2_test ** 2).item()

    task1_loss_before = mse_loss_model(model_w1, X1_test, Y1_test)
    task2_loss_before = mse_loss_model(model_w1, X2_test, Y2_test)
    task1_loss_after = mse_loss_model(model_w2, X1_test, Y1_test)
    task2_loss_after = mse_loss_model(model_w2, X2_test, Y2_test)

    eps = 1e-10
    retention = 1.0 - task1_loss_after / max(baseline_loss_1, eps)
    task2_perf = 1.0 - task2_loss_after / max(baseline_loss_2, eps)
    transfer = 1.0 - task2_loss_before / max(baseline_loss_2, eps)
    joint_J = retention + task2_perf

    task1_acc_before = classification_accuracy_model(
        model_w1, X1_test, y1_local, task1_offset, n_classes_1
    )
    task1_acc_after = classification_accuracy_model(
        model_w2, X1_test, y1_local, task1_offset, n_classes_1
    )
    task2_acc_after = classification_accuracy_model(
        model_w2, X2_test, y2_local, task2_offset, n_classes_2
    )

    return ContinualMetrics(
        task1_loss_after=task1_loss_after,
        task2_loss_after=task2_loss_after,
        task1_loss_before=task1_loss_before,
        task2_loss_before=task2_loss_before,
        retention=retention,
        task2_perf=task2_perf,
        transfer=transfer,
        joint_J=joint_J,
        task1_acc_after=task1_acc_after,
        task2_acc_after=task2_acc_after,
        task1_acc_before=task1_acc_before,
        task1_loss_baseline=baseline_loss_1,
        task2_loss_baseline=baseline_loss_2,
    )
