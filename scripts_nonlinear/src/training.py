"""
Training module.

Linear head, pseudo-inverse (exact, instant; used by the linear experiments):
  W* = Y^T X (X^T X)^{-1} = Y^T X^+
This is equivalent to gradient descent at convergence for MSE loss,
dramatically faster, and matches the theory exactly.
train_gradient_descent is a full-batch alternative for finite-time effects.

Dense softmax head, mini-batch SGD on MSE (used by the nonlinear experiment):
  train_dense_softmax_sgd, train_task1_dense, train_task2_sequential_dense.

The end-to-end experiment has its own training loop in
scripts_nonlinear/run_e2e_sweep.py.
"""

from typing import Optional, Tuple, Dict, Any, List
import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .utils import log, get_device
from .nn import build_dense_softmax_head
from .evaluation import classification_accuracy_model, pooled_classification_accuracy_model


def _eval_accuracy_single_task(
    model: nn.Module,
    spec: Tuple[torch.Tensor, torch.Tensor, int, int],
    device: torch.device,
) -> float:
    X, y_local, offset, n_cls = spec
    return float(
        classification_accuracy_model(
            model,
            X.to(device),
            y_local.to(device),
            offset,
            n_cls,
        )
    )


def _eval_task_split_block(
    model: nn.Module,
    block: Any,
    device: torch.device,
) -> Tuple[float, float]:
    """Evaluate train or test block: dict task1/task2 -> (acc_t1, acc_t2), nan if missing."""
    acc1 = float("nan")
    acc2 = float("nan")
    if not isinstance(block, dict):
        return acc1, acc2
    spec1 = block.get("task1")
    if spec1 is not None:
        acc1 = _eval_accuracy_single_task(model, spec1, device)
    spec2 = block.get("task2")
    if spec2 is not None:
        acc2 = _eval_accuracy_single_task(model, spec2, device)
    return acc1, acc2


def _eval_accuracy_spec(
    model: nn.Module,
    spec: Any,
    device: torch.device,
) -> float:
    """One task: (X, y_local, offset, n_cls). Two tasks: pair of those -> pooled acc."""
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        s0, s1 = spec[0], spec[1]
        if not (isinstance(s0, (list, tuple)) and len(s0) == 4 and isinstance(s0[0], torch.Tensor)):
            raise ValueError("Dual-task eval spec must be two (X, y_local, offset, n_cls) tuples.")
        if not (isinstance(s1, (list, tuple)) and len(s1) == 4 and isinstance(s1[0], torch.Tensor)):
            raise ValueError("Dual-task eval spec must be two (X, y_local, offset, n_cls) tuples.")
        return float(
            pooled_classification_accuracy_model(model, (s0, s1), device)
        )
    if isinstance(spec, (list, tuple)) and len(spec) == 4 and isinstance(spec[0], torch.Tensor):
        return _eval_accuracy_single_task(model, spec, device)
    raise ValueError(
        "per_epoch_eval['train'|'test'] must be (X, y_local, offset, n_cls) "
        "or a pair of those for pooled accuracy (total correct / total images)."
    )


def _adaptive_reg(X: torch.Tensor) -> float:
    """Compute adaptive Tikhonov regularization: lambda_ = 1e-2 * tr(X^T X) / D.

    Scales with the data's energy, preventing catastrophic amplification
    when X is near rank-deficient (N ~ D or N < D).

    The 1e-2 coefficient (vs the original 1e-3) was chosen to tame the
    interpolation threshold at N ~ D, where cond(X^T X) spikes by ~4 orders
    of magnitude.
    """
    D = X.shape[1]
    trace_XtX = torch.sum(X * X).item()  # tr(X^T X) = sum of squared entries
    return 1e-2 * trace_XtX / D


def _check_W(W: torch.Tensor, X: torch.Tensor, context: str):
    """Warn if W has NaNs or extreme values (condition number issue)."""
    if torch.any(torch.isnan(W)) or torch.max(torch.abs(W)).item() > 1e6:
        # Compute condition number for diagnostic
        try:
            s = torch.linalg.svdvals(X)
            cond = (s[0] / s[-1]).item() if s[-1] > 0 else float('inf')
        except Exception:
            cond = float('inf')
        max_abs = torch.max(torch.abs(W)).item()
        has_nan = torch.any(torch.isnan(W)).item()
        log(f"WARNING [{context}]: W has NaN={has_nan}, max|W|={max_abs:.1e}, "
            f"cond(X)={cond:.1e}, X shape={list(X.shape)}", "warn")


def train_pseudo_inverse(
    X: torch.Tensor,           # [N, D] features
    Y: torch.Tensor,           # [N, C] one-hot targets
    reg: Optional[float] = None,  # Tikhonov regularization (None = adaptive)
) -> torch.Tensor:
    """Train linear head via pseudo-inverse: W = Y^T X (X^T X + lambda_*I)^{-1}.

    Returns:
        W: [C, D] weight matrix
    """
    N, D = X.shape

    # Adaptive regularization: lambda_ = 1e-2 * tr(X^T X) / D
    if reg is None:
        reg = _adaptive_reg(X)

    # Always use explicit regularization (X^T X + lambda_*I) for stability
    XtX = X.T @ X + reg * torch.eye(D)   # [D, D]
    XtY = X.T @ Y                         # [D, C]
    W = torch.linalg.solve(XtX, XtY).T    # [C, D]

    _check_W(W, X, "train_pseudo_inverse")
    return W


def train_from_zero(
    X: torch.Tensor,           # [N, D] features
    Y: torch.Tensor,           # [N, C] targets
) -> torch.Tensor:
    """Train linear head from W=0 initialization. Same as pseudo-inverse."""
    return train_pseudo_inverse(X, Y)


def train_sequential(
    W1: torch.Tensor,          # [C, D] head after Task 1
    X2_sel: torch.Tensor,      # [k, D] selected Task 2 features
    Y2_sel: torch.Tensor,      # [k, C] selected Task 2 targets
) -> torch.Tensor:
    """Train on Task 2 starting from W1 (sequential continual learning).

    This implements the key equation from the paper:
      W2 = W1 (I - U2 U2^T) + B2 A2^+

    In the pseudo-inverse form, at convergence:
      W2 = Y2^T X2 (X2^T X2)^{-1}  on col(X2)
      W2 = W1                        on ker(X2^T)  [orthogonal complement]

    Equivalently: the update is W2 = W1 + (Y2 - X2 W1^T)^T X2 (X2^T X2)^{-1}
    which adds the pseudo-inverse correction for Task 2 residuals.
    """
    k, D = X2_sel.shape

    # Adaptive regularization
    reg = _adaptive_reg(X2_sel)

    # Residual: what W1 gets wrong on selected Task 2 data
    residual = Y2_sel - X2_sel @ W1.T    # [k, C]

    # Correction via regularized pseudo-inverse
    # delta_W = residual^T @ X2_sel @ (X2_sel^T X2_sel + lambda_*I)^{-1}
    XtX = X2_sel.T @ X2_sel + reg * torch.eye(D)
    XtR = X2_sel.T @ residual
    delta_W = torch.linalg.solve(XtX, XtR).T

    _check_W(delta_W, X2_sel, "train_sequential")

    W2 = W1 + delta_W
    return W2


def train_gradient_descent(
    W_init: torch.Tensor,      # [C, D] initial weights
    X: torch.Tensor,           # [N, D] features
    Y: torch.Tensor,           # [N, C] targets
    lr: float = 0.01,
    epochs: int = 100,
    record_trajectory: bool = False,
) -> Tuple[torch.Tensor, Optional[list]]:
    """Train via gradient descent on MSE loss (for Mechanism 1 / finite-time analysis).

    dW/dt = -2/C * (WX^T - Y^T) X (X^T X) / N

    Discrete version: W <- W - lr * (W @ X^T - Y^T) @ X / N

    Returns:
        W: [C, D] final weights
        trajectory: list of (t, W_t) if record_trajectory else None
    """
    W = W_init.clone()
    N = X.shape[0]
    C = Y.shape[1]

    trajectory = [] if record_trajectory else None

    for epoch in range(epochs):
        # Population gradient (full batch)
        pred = X @ W.T           # [N, C]
        error = pred - Y         # [N, C]
        grad = (2.0 / C) * error.T @ X / N   # [C, D]

        W = W - lr * grad

        if record_trajectory and (epoch % 10 == 0 or epoch == epochs - 1):
            trajectory.append((epoch, W.clone()))

    return W, trajectory


def train_dense_softmax_sgd(
    X: torch.Tensor,
    Y: torch.Tensor,
    input_dim: int,
    output_dim: int,
    hidden_dim: Optional[int] = None,
    lr: float = 0.05,
    epochs: int = 100,
    batch_size: int = 256,
    init_model: Optional[nn.Module] = None,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
    return_history: bool = False,
    per_epoch_eval: Optional[Dict[str, Any]] = None,
) -> Tuple[nn.Module, Optional[Dict[str, Any]]]:
    """Train a dense softmax classifier with vanilla SGD + MSE.

    Args:
        X: [N, D] frozen backbone features.
        Y: [N, C] one-hot targets.
        input_dim: Feature dimension D.
        output_dim: Number of output neurons C.
        hidden_dim: Hidden size for 2-layer model. None/<=0 gives 1-layer.
        lr: SGD learning rate.
        epochs: Number of epochs.
        batch_size: Mini-batch size.
        init_model: If provided, initialize from this model (for sequential CL).
        seed: Optional random seed for deterministic data order/init.
        device: Training device. Defaults to auto-detected device.
        return_history: If True, return loss history dict.
        per_epoch_eval: If provided, must include keys "train" and "test".
            (1) Per-task dict format: each of train/test is a dict with optional keys
            ``task1`` and ``task2``, mapping to (X, y_local, offset, n_task_classes).
            Recorded as train_acc_task1/2 and test_acc_task1/2 in history.
            (2) Legacy tuple format: each value is one 4-tuple or a pair of 4-tuples for
            pooled train/test accuracy. Recorded as train_accuracy / test_accuracy.
            Loss always uses the last mini-batch MSE of the training epoch.

    Returns:
        model: Trained model on CPU in eval mode.
        history: Optional dict with epoch losses.
    """
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    if device is None:
        device = get_device()

    if init_model is not None:
        model = copy.deepcopy(init_model)
    else:
        model = build_dense_softmax_head(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_dim=hidden_dim,
        )

    model = model.to(device)
    model.train()

    ds = TensorDataset(X.float(), Y.float())
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)

    loss_trace: List[float] = []
    train_acc_trace: List[float] = []
    test_acc_trace: List[float] = []
    train_acc_t1: List[float] = []
    train_acc_t2: List[float] = []
    test_acc_t1: List[float] = []
    test_acc_t2: List[float] = []

    if per_epoch_eval is not None and ("train" not in per_epoch_eval or "test" not in per_epoch_eval):
        raise ValueError('per_epoch_eval must contain both "train" and "test" entries.')

    per_task_eval = (
        per_epoch_eval is not None
        and isinstance(per_epoch_eval.get("train"), dict)
        and isinstance(per_epoch_eval.get("test"), dict)
    )

    record_history = bool(return_history) or (per_epoch_eval is not None)

    for _ in range(epochs):
        last_batch_loss: Optional[float] = None
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            pred = model(xb)  # softmax probabilities
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            last_batch_loss = float(loss.item())

        if last_batch_loss is None:
            raise RuntimeError("Empty DataLoader during training.")

        if record_history:
            loss_trace.append(last_batch_loss)

        if per_epoch_eval is not None:
            model.eval()
            with torch.no_grad():
                if per_task_eval:
                    tr1, tr2 = _eval_task_split_block(model, per_epoch_eval["train"], device)
                    te1, te2 = _eval_task_split_block(model, per_epoch_eval["test"], device)
                    if record_history:
                        train_acc_t1.append(float(tr1))
                        train_acc_t2.append(float(tr2))
                        test_acc_t1.append(float(te1))
                        test_acc_t2.append(float(te2))
                else:
                    tr_acc = _eval_accuracy_spec(model, per_epoch_eval["train"], device)
                    te_acc = _eval_accuracy_spec(model, per_epoch_eval["test"], device)
                    if record_history:
                        train_acc_trace.append(float(tr_acc))
                        test_acc_trace.append(float(te_acc))
            model.train()

    model = model.to("cpu")
    model.eval()

    history: Optional[Dict[str, Any]] = None
    if record_history:
        history = {"epoch_mse_last_batch": loss_trace}
        if per_epoch_eval is not None:
            if per_task_eval:
                history["train_acc_task1"] = train_acc_t1
                history["train_acc_task2"] = train_acc_t2
                history["test_acc_task1"] = test_acc_t1
                history["test_acc_task2"] = test_acc_t2
            else:
                history["train_accuracy"] = train_acc_trace
                history["test_accuracy"] = test_acc_trace
    return model, history


def train_task1_dense(
    X1: torch.Tensor,
    Y1: torch.Tensor,
    input_dim: int,
    output_dim: int,
    hidden_dim: Optional[int] = None,
    lr: float = 0.05,
    epochs: int = 100,
    batch_size: int = 256,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
    per_epoch_eval: Optional[Dict[str, Any]] = None,
    return_history: bool = False,
):
    """Train Task-1 model from scratch with dense softmax head.

    Returns ``model`` only by default; if ``return_history`` is True or
    ``per_epoch_eval`` is set, returns ``(model, history)``.
    """
    model, hist = train_dense_softmax_sgd(
        X=X1,
        Y=Y1,
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
        init_model=None,
        seed=seed,
        device=device,
        return_history=return_history,
        per_epoch_eval=per_epoch_eval,
    )
    if return_history or per_epoch_eval is not None:
        return model, hist
    return model


def train_task2_sequential_dense(
    model_w1: nn.Module,
    X2_sel: torch.Tensor,
    Y2_sel: torch.Tensor,
    input_dim: int,
    output_dim: int,
    hidden_dim: Optional[int] = None,
    lr: float = 0.05,
    epochs: int = 80,
    batch_size: int = 256,
    seed: Optional[int] = None,
    device: Optional[torch.device] = None,
    per_epoch_eval: Optional[Dict[str, Any]] = None,
    return_history: bool = False,
):
    """Continue training from Task-1 model on selected Task-2 samples.

    Returns ``model`` only by default; if ``return_history`` is True or
    ``per_epoch_eval`` is set, returns ``(model, history)``.
    """
    model_w2, hist = train_dense_softmax_sgd(
        X=X2_sel,
        Y=Y2_sel,
        input_dim=input_dim,
        output_dim=output_dim,
        hidden_dim=hidden_dim,
        lr=lr,
        epochs=epochs,
        batch_size=batch_size,
        init_model=model_w1,
        seed=seed,
        device=device,
        return_history=return_history,
        per_epoch_eval=per_epoch_eval,
    )
    if return_history or per_epoch_eval is not None:
        return model_w2, hist
    return model_w2
