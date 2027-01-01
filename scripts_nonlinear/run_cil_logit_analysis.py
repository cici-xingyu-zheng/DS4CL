#!/usr/bin/env python3
"""Step 1 logit-recording runner for inter-task competition analysis in two-task CIL.

Matches `run_cil_controls.py` exactly on task-1 training, class-balanced subset
selection, frozen parameter set, task-1 GPM projector and SGD shuffle order, so
all accuracy and MSE trajectories reproduce `run_cil_controls.py` identically.

By default runs the four core balanced conditions:
    (random_bal, novelty_bal) x (off, gpm 0.95)
for 50 task-2 epochs on the first two tasks of each stored CIFAR-100 sequence
(25-output CIL head).

Outputs (resumable atomically per sequence):
  {output}              per-epoch metrics (all columns of run_cil_controls.py plus
                        readout norms/drift, W2 energy in V1, margin means and
                        inter-task margin AUROC).
  {stem}_probe.csv      final-epoch representation vs readout diagnostics (old-head
                        on new-features, new-head on old-features, feature cosine/CKA
                        and backbone relative weight change).
  {stem}_logits/{seq}.pt
                        per-sequence test labels, epoch-0 normalized test novelty
                        scores, and full per-epoch test logits [E+1, N, 25] for both
                        tasks under every condition, for post-hoc bias sweeps (Step 2).
"""

import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from run_cil_controls import C, N_TASKS, task1_projector
from run_e2e_multitask import class_targets, make_sequences
from run_e2e_multitask_proj import gpm_trainable, set_trainable
from run_e2e_sweep import Net, batched, linear_cka, pick_device, task_subset, train
from src.scores import compute_novelty_norms
from src.selection import class_control_subsets, select_mixed_novelty_per_class
from src.subspace import estimate_rho_a
from src.utils import log, set_seed

MIXED_QUOTA_HIGH_FRACS = {
    "mix_100_0": 1.0,
    "mix_90_10": 0.9,
    "mix_80_20": 0.8,
    "mix_70_30": 0.7,
}
ALL_SELECTIONS = (
    "random", "novelty", "random_bal", "novelty_bal", "random_matched",
    *MIXED_QUOTA_HIGH_FRACS.keys(),
)
DEFAULT_SELECTIONS = ("random_bal", "novelty_bal")
ALL_PROJECTIONS = ("off", "gpm")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--output", required=True, type=Path, help="Epoch CSV, resumable by sequence")
    p.add_argument("--data-dir", default="./data")
    p.add_argument("--n-seqs", type=int, default=10)
    p.add_argument("--selections", nargs="+", default=list(DEFAULT_SELECTIONS),
                   choices=list(ALL_SELECTIONS),
                   help="Subset selection rules to run (default: random_bal novelty_bal)")
    p.add_argument("--projections", nargs="+", default=list(ALL_PROJECTIONS),
                   choices=list(ALL_PROJECTIONS),
                   help="Projection modes to run (default: off gpm)")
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
    p.add_argument("--logit-dtype", choices=("float32", "float16"), default="float32",
                   help="Precision for saved test logits")
    args = p.parse_args()
    if not 1 <= args.n_seqs <= 30:
        p.error("choose 1 to 30 of the stored task sequences")
    if not (0 < args.gpm_eps <= 1 and 0 < args.budget <= 1):
        p.error("GPM threshold and budget must be in (0, 1]")
    if min(args.epochs_task1, args.epochs_later, args.batch_size, args.pca_rank,
           args.gpm_images, args.gpm_max_vectors) < 1:
        p.error("epochs, batch size, PCA rank and GPM sample counts must be positive")
    # Preserve order while deduplicating.
    args.selections = list(dict.fromkeys(args.selections))
    args.projections = list(dict.fromkeys(args.projections))
    return args


def compute_margin(logits: torch.Tensor, c: int = C) -> torch.Tensor:
    """Inter-task margin m(x) = max_{j in C2} z_j(x) - max_{j in C1} z_j(x)."""
    z1 = logits[:, :c].max(dim=1).values
    z2 = logits[:, c:2 * c].max(dim=1).values
    return z2 - z1


def margin_auroc(m_task1: torch.Tensor, m_task2: torch.Tensor) -> float:
    """Exact AUROC of m(x) separating task 2 (positive) from task 1 (negative)."""
    s1 = m_task1.detach().cpu().double().numpy()
    s2 = m_task2.detach().cpu().double().numpy()
    if len(s1) == 0 or len(s2) == 0:
        return float("nan")
    # Rank-based exact Mann-Whitney U (handles ties accurately via average ranks).
    from scipy.stats import rankdata
    all_scores = np.concatenate([s1, s2])
    ranks = rankdata(all_scores, method="average")
    n1, n2 = len(s1), len(s2)
    u2 = ranks[n1:].sum() - n2 * (n2 + 1) / 2.0
    return float(u2 / (n1 * n2))


def metrics_from_logits(logits: torch.Tensor, y: torch.Tensor, task: int, n_seen: int = 2,
                        c: int = C) -> dict:
    """Exact equivalent of run_e2e_multitask.class_metrics given precomputed logits."""
    pred = logits[:, :c * n_seen].argmax(dim=1)
    own = logits[:, c * task:c * (task + 1)].argmax(dim=1)
    newest = n_seen - 1
    target = F.one_hot(y + c * task, logits.shape[1]).float()
    return {
        "acc_cil": float((pred == y + c * task).float().mean()),
        "acc_til": float((own == y).float().mean()),
        "frac_newest": (float((pred // c == newest).float().mean())
                        if newest != task else float("nan")),
        "test_mse": float(F.mse_loss(torch.softmax(logits, dim=1), target)),
    }


def readout_metrics(head_weight: torch.Tensor, w1_init: torch.Tensor, v1: torch.Tensor,
                    c: int = C) -> dict:
    """Norms, task-1 readout drift, and fraction of W2 energy inside task-1 subspace V1."""
    w = head_weight.detach().float().cpu()
    w1 = w[:c]
    w2 = w[c:2 * c]
    w1_norm = float(w1.norm())
    w2_norm = float(w2.norm())
    w1_init_norm = float(w1_init.norm())
    w1_drift = float((w1 - w1_init).norm() / max(w1_init_norm, 1e-12))
    w2_sq = float(w2.square().sum())
    w2_proj_sq = float((w2 @ v1).square().sum()) if w2_sq > 1e-24 else 0.0
    w2_v1_energy = float(w2_proj_sq / w2_sq) if w2_sq > 1e-24 else float("nan")
    return {
        "w1_norm": w1_norm,
        "w2_norm": w2_norm,
        "w1_drift": w1_drift,
        "w2_v1_energy": w2_v1_energy,
    }


def eval_snapshot(model, test_sets, w1_init: torch.Tensor, v1: torch.Tensor):
    """Evaluate both test sets once, returning (metrics_dict, logits_t1_cpu, logits_t2_cpu)."""
    model.eval()
    (x1, y1), (x2, y2) = test_sets
    l1 = batched(model, x1)
    l2 = batched(model, x2)
    m1 = metrics_from_logits(l1, y1, task=0, n_seen=2, c=C)
    m2 = metrics_from_logits(l2, y2, task=1, n_seen=2, c=C)
    marg1 = compute_margin(l1, C)
    marg2 = compute_margin(l2, C)
    rm = readout_metrics(model.head.weight, w1_init, v1, C)
    metrics = {
        "test_cil_task1": m1["acc_cil"],
        "test_cil_current": m2["acc_cil"],
        "test_til_task1": m1["acc_til"],
        "test_til_current": m2["acc_til"],
        "mse_task1": m1["test_mse"],
        "mse_current": m2["test_mse"],
        "frac_newest_task1": m1["frac_newest"],
        "margin_task1_mean": float(marg1.mean()),
        "margin_task2_mean": float(marg2.mean()),
        "margin_auroc": margin_auroc(marg1, marg2),
        **rm,
    }
    return metrics, l1.detach().cpu(), l2.detach().cpu()


@torch.no_grad()
def compute_probe_row(model, test_sets, f1_init: torch.Tensor, f2_init: torch.Tensor,
                      head_w_init: torch.Tensor, head_b_init: torch.Tensor,
                      backbone_init: dict):
    """Final-epoch representation vs readout swap diagnostics."""
    model.eval()
    (x1, y1), (x2, y2) = test_sets
    y1_cpu, y2_cpu = y1.detach().cpu(), y2.detach().cpu()
    f1_new = batched(model.features, x1).float().cpu()
    f2_new = batched(model.features, x2).float().cpu()
    w_new = model.head.weight.detach().float().cpu()
    b_new = model.head.bias.detach().float().cpu()

    l1_final = f1_new @ w_new.T + b_new
    l2_final = f2_new @ w_new.T + b_new
    l1_oldhead_newfeat = f1_new @ head_w_init.T + head_b_init
    l1_newhead_oldfeat = f1_init @ w_new.T + b_new

    m1_final = metrics_from_logits(l1_final, y1_cpu, task=0, n_seen=2, c=C)
    m2_final = metrics_from_logits(l2_final, y2_cpu, task=1, n_seen=2, c=C)
    m1_old_new = metrics_from_logits(l1_oldhead_newfeat, y1_cpu, task=0, n_seen=2, c=C)
    m1_new_old = metrics_from_logits(l1_newhead_oldfeat, y1_cpu, task=0, n_seen=2, c=C)

    cos1 = float(F.cosine_similarity(f1_init, f1_new, dim=1).mean())
    cos2 = float(F.cosine_similarity(f2_init, f2_new, dim=1).mean())
    cka1 = float(linear_cka(f1_init, f1_new))
    cka2 = float(linear_cka(f2_init, f2_new))

    if model.backbone is not None and backbone_init:
        diff_sq, base_sq = 0.0, 0.0
        for name, p in model.backbone.named_parameters():
            p0 = backbone_init[name]
            p1 = p.detach().float().cpu()
            diff_sq += float((p1 - p0).square().sum())
            base_sq += float(p0.square().sum())
        bb_rel = float((diff_sq / max(base_sq, 1e-24)) ** 0.5)
    else:
        bb_rel = 0.0

    return {
        "cil_task1_final": m1_final["acc_cil"],
        "til_task1_final": m1_final["acc_til"],
        "cil_task2_final": m2_final["acc_cil"],
        "til_task2_final": m2_final["acc_til"],
        "cil_task1_oldhead_newfeat": m1_old_new["acc_cil"],
        "til_task1_oldhead_newfeat": m1_old_new["acc_til"],
        "cil_task1_newhead_oldfeat": m1_new_old["acc_cil"],
        "til_task1_newhead_oldfeat": m1_new_old["acc_til"],
        "feat_cos_task1": cos1,
        "feat_cos_task2": cos2,
        "feat_cka_task1": cka1,
        "feat_cka_task2": cka2,
        "backbone_rel_change": bb_rel,
    }


def run_pair(net, train_sets, test_sets, args):
    """Run one sequence and return (epoch_rows, probe_rows, logit_payload)."""
    (x1, _, y1), (x2, labels, y2) = class_targets(train_sets, C, C * N_TASKS)
    set_trainable(net)
    train(net, x1, y1, args.epochs_task1, args, torch.Generator().manual_seed(args.seed),
          {"task1": test_sets[0], "task2": test_sets[1]})
    state1 = {k: v.clone() for k, v in net.state_dict().items()}

    f1, f2 = (batched(net.features, x).cpu() for x in (x1, x2))
    rho, _, v1_np, _ = estimate_rho_a(f1, f2, args.pca_rank)
    v1 = torch.from_numpy(v1_np).float()
    novelty_train = compute_novelty_norms(f2, v1)
    novelty_train /= f2.square().sum(1).clamp_min(1e-12)
    labels_cpu = labels.cpu()
    subsets = class_control_subsets(novelty_train, labels_cpu, args.budget, args.seed)
    selections = getattr(args, "selections", list(DEFAULT_SELECTIONS))
    projections = getattr(args, "projections", list(ALL_PROJECTIONS))
    for name in selections:
        if name in MIXED_QUOTA_HIGH_FRACS:
            subsets[name] = select_mixed_novelty_per_class(
                novelty_train, labels_cpu, args.budget, MIXED_QUOTA_HIGH_FRACS[name], args.seed
            )

    # Epoch-0 test features, novelty scores, readout and initial snapshot.
    net.eval()
    f1_test_init = batched(net.features, test_sets[0][0]).float().cpu()
    f2_test_init = batched(net.features, test_sets[1][0]).float().cpu()
    nov_test_1 = compute_novelty_norms(f1_test_init, v1) / f1_test_init.square().sum(1).clamp_min(1e-12)
    nov_test_2 = compute_novelty_norms(f2_test_init, v1) / f2_test_init.square().sum(1).clamp_min(1e-12)
    head_w_init = net.head.weight.detach().float().cpu().clone()
    head_b_init = net.head.bias.detach().float().cpu().clone()
    w1_init = head_w_init[:C].clone()
    backbone_init = ({k: p.detach().float().cpu().clone()
                      for k, p in net.backbone.named_parameters()}
                     if net.backbone is not None else {})

    initial, init_l1, init_l2 = eval_snapshot(net, test_sets, w1_init, v1)

    set_trainable(net, gpm_trainable(net))
    projector = task1_projector(net, x1, args) if "gpm" in projections else None

    save_dtype = torch.float16 if getattr(args, "logit_dtype", "float32") == "float16" else torch.float32

    epoch_rows = []
    probe_rows = []
    logits_store = {}

    for name in selections:
        idx = subsets[name].to(x2.device)
        counts = torch.bincount(labels[idx], minlength=C).tolist()
        for projection in projections:
            hook = projector if projection == "gpm" else None
            net.load_state_dict(state1)
            set_seed(args.seed)
            l1_hist = [init_l1.to(save_dtype)]
            l2_hist = [init_l2.to(save_dtype)]

            def epoch_metrics(model, _hook=hook, _l1=l1_hist, _l2=l2_hist):
                kept = _hook.pop_kept_fraction() if _hook is not None else float("nan")
                snap, l1_ep, l2_ep = eval_snapshot(model, test_sets, w1_init, v1)
                _l1.append(l1_ep.to(save_dtype))
                _l2.append(l2_ep.to(save_dtype))
                snap["grad_kept"] = kept
                return snap

            history = train(net, x2[idx], y2[idx], args.epochs_later, args,
                            torch.Generator().manual_seed(args.seed), eval_sets=None,
                            grad_hook=hook, epoch_eval=epoch_metrics)
            history.insert(0, {**initial, "train_loss": float("nan"), "grad_kept": float("nan")})
            for epoch, metrics in enumerate(history):
                epoch_rows.append(dict(
                    selection=name, projection=projection, epoch=epoch,
                    rho_a_12=rho, class_counts=json.dumps(counts),
                    n_selected=len(idx), **metrics,
                ))

            probe = compute_probe_row(net, test_sets, f1_test_init, f2_test_init,
                                      head_w_init, head_b_init, backbone_init)
            probe_rows.append(dict(
                selection=name, projection=projection, rho_a_12=rho,
                class_counts=json.dumps(counts), n_selected=len(idx), **probe,
            ))

            logits_store[f"{name}__{projection}"] = {
                "task1": torch.stack(l1_hist, dim=0),
                "task2": torch.stack(l2_hist, dim=0),
            }
            log(f"{name} {projection} counts={counts} "
                f"cil1={history[-1]['test_cil_task1']:.3f} "
                f"cil2={history[-1]['test_cil_current']:.3f} "
                f"auroc={history[-1]['margin_auroc']:.3f}")

    payload = {
        "y_task1": test_sets[0][1].detach().cpu().long(),
        "y_task2": test_sets[1][1].detach().cpu().long(),
        "novelty_task1": nov_test_1.float(),
        "novelty_task2": nov_test_2.float(),
        "rho_a_12": float(rho),
        "selections": list(selections),
        "projections": list(projections),
        "logits": logits_store,
    }
    return epoch_rows, probe_rows, payload


def sidecar_paths(output: Path):
    stem = output.with_suffix("")
    probe_csv = Path(f"{stem}_probe.csv")
    logits_dir = Path(f"{stem}_logits")
    return probe_csv, logits_dir


def filter_complete_sequences(results: pd.DataFrame, probes: pd.DataFrame, logits_dir: Path,
                              expected_selections=DEFAULT_SELECTIONS, epochs_later: int = 50,
                              expected_projections=ALL_PROJECTIONS):
    """Retain every complete, uncorrupted sequence across ALL existing rows.

    Verifies that each sequence has:
      1. the complete (selection, projection, epoch) grid in `results` (no missing/duplicate rows),
      2. the complete (selection, projection) grid in `probes` (no missing/duplicate rows),
      3. a readable `{seq}.pt` containing all expected condition logits of length `epochs_later + 1`.

    Evaluated across all existing sequence names (not just the requested --n-seqs
    prefix), so rerunning with a smaller --n-seqs never drops later sequences.
    """
    done_ep = set(results["seq_name"]) if (not results.empty and "seq_name" in results) else set()
    done_pr = set(probes["seq_name"]) if (not probes.empty and "seq_name" in probes) else set()

    expected_conds = [(sel, proj) for sel in expected_selections for proj in expected_projections]
    expected_ep_keys = {(sel, proj, ep) for sel, proj in expected_conds for ep in range(epochs_later + 1)}
    expected_pr_keys = set(expected_conds)
    expected_pt_keys = {f"{sel}__{proj}" for sel, proj in expected_conds}

    valid = set()
    for name in (done_ep & done_pr):
        ep_sub = results[results["seq_name"] == name]
        if len(ep_sub) != len(expected_ep_keys):
            continue
        if set(zip(ep_sub["selection"], ep_sub["projection"], ep_sub["epoch"])) != expected_ep_keys:
            continue

        pr_sub = probes[probes["seq_name"] == name]
        if len(pr_sub) != len(expected_pr_keys):
            continue
        if set(zip(pr_sub["selection"], pr_sub["projection"])) != expected_pr_keys:
            continue

        pt_path = logits_dir / f"{name}.pt"
        if not pt_path.exists():
            continue
        try:
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)
            logits_map = payload.get("logits", {})
            if not expected_pt_keys.issubset(logits_map.keys()):
                continue
            if not all(
                logits_map[k]["task1"].shape[0] == epochs_later + 1
                and logits_map[k]["task2"].shape[0] == epochs_later + 1
                for k in expected_pt_keys
            ):
                continue
        except Exception:
            continue
        valid.add(name)

    if not results.empty and "seq_name" in results:
        results = results[results["seq_name"].isin(valid)].copy()
    if not probes.empty and "seq_name" in probes:
        probes = probes[probes["seq_name"].isin(valid)].copy()
    return results, probes, valid


def main():
    import timm
    from torchvision.datasets import CIFAR100

    args = parse_args()
    out = args.output
    probe_csv, logits_dir = sidecar_paths(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    logits_dir.mkdir(parents=True, exist_ok=True)

    config = {k: (json.dumps(v) if isinstance(v, list) else v)
              for k, v in vars(args).items() if k not in ("output", "data_dir", "n_seqs")}
    results = pd.read_csv(out) if out.exists() else pd.DataFrame()
    probes = pd.read_csv(probe_csv) if probe_csv.exists() else pd.DataFrame()
    # Backward compatibility when resuming legacy CSVs written before --projections existed.
    if (out.exists() and not results.empty and "projections" not in results.columns
            and args.projections == list(ALL_PROJECTIONS)):
        config.pop("projections", None)
    if out.exists() and (results.empty or any(k not in results or not results[k].eq(v).all()
                                              for k, v in config.items())):
        raise ValueError("Output configuration differs. Use a new --output path.")

    results, probes, valid_done = filter_complete_sequences(
        results, probes, logits_dir,
        expected_selections=args.selections,
        epochs_later=args.epochs_later,
        expected_projections=args.projections,
    )
    seqs = make_sequences(args.n_seqs, N_TASKS, C, pair_seed=0)
    todo = [seq for seq in seqs if seq["name"] not in valid_done]
    if not todo:
        log("All requested sequences already complete.")
        return

    device = pick_device()
    if device.type == "mps":  # GPM uses float64 Gram matrices.
        device = torch.device("cpu")
    log(f"device={device}, remaining sequences={len(todo)}, "
        f"selections={args.selections}, projections={args.projections}")

    def load(training):
        data = CIFAR100(root=args.data_dir, train=training, download=True)
        return torch.from_numpy(data.data), torch.tensor(data.targets)

    tr, te = load(True), load(False)
    backbone = timm.create_model(args.model_name, pretrained=True, num_classes=0).to(device)
    pretrained = {k: v.clone() for k, v in backbone.state_dict().items()}

    for seq in todo:
        seq_name = seq["name"]
        log(f"Starting {seq_name}")
        set_seed(args.seed)
        tasks = [SimpleNamespace(cifar_indices=c) for c in seq["tasks"][:2]]
        train_sets = [task_subset(*tr, task, device)[:3] for task in tasks]
        test_sets = [task_subset(*te, task, device)[:2] for task in tasks]
        backbone.load_state_dict(pretrained)
        net = Net(backbone, backbone.num_features, C * N_TASKS).to(device)
        ep_rows, pr_rows, payload = run_pair(net, train_sets, test_sets, args)

        # Save logits first, then probe CSV and epoch CSV atomically.
        pt_path = logits_dir / f"{seq_name}.pt"
        pt_tmp = logits_dir / f"{seq_name}.pt.tmp"
        torch.save(payload, pt_tmp)
        pt_tmp.replace(pt_path)

        pr_block = pd.DataFrame(pr_rows).assign(seq_name=seq_name, **config)
        probes = pd.concat([probes, pr_block], ignore_index=True)
        pr_tmp = probe_csv.with_suffix(".csv.tmp")
        probes.to_csv(pr_tmp, index=False)
        pr_tmp.replace(probe_csv)

        ep_block = pd.DataFrame(ep_rows).assign(seq_name=seq_name, **config)
        results = pd.concat([results, ep_block], ignore_index=True)
        ep_tmp = out.with_suffix(out.suffix + ".tmp")
        results.to_csv(ep_tmp, index=False)
        ep_tmp.replace(out)
        log(f"Saved {seq_name} to {out} and {pt_path}")


if __name__ == "__main__":
    main()
