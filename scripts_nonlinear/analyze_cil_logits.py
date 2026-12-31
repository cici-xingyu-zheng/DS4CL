#!/usr/bin/env python3
"""Step 1 + Step 2 post-hoc analysis and plotting for CIL logit-competition runs.

Reads the outputs of `run_cil_logit_analysis.py` (no retraining required):
  - `{input}`                epoch metrics CSV
  - `{stem}_probe.csv`       final-epoch representation vs readout swap CSV
  - `{stem}_logits/{seq}.pt` per-sequence labels, test novelty scores and logits

Step 2 uses test labels to sweep a scalar task-2 logit bias `b` and is therefore
explicitly an **Oracle post-hoc bias correction** diagnostic (measuring whether
novelty improves inter-task discrimination beyond a scalar shift, not a
validation-tuned algorithm).

Writes to `--outdir`:
  - `margin_summary.csv`       per-sequence inter-task margin m(x) statistics & AUROC
  - `novelty_quartiles.csv`    task-2 margin & CIL broken down by epoch-0 novelty quartile
  - `bias_sweep_summary.csv`   exact oracle optimal bias interval, closest-to-zero optimal
                               bias, max avg CIL and exact Pareto AUC
  - `matched_cil_curves.csv`   per-sequence oracle Pareto upper envelope CIL_1(CIL_2)
                               on a shared Task-2 CIL grid (invariant to per-sequence shifts)
  - `matched_cil_summary.csv`  paired oracle Task-1 CIL comparisons at canonical Task-2 CIL
                               targets (0.50 .. 0.95)
  - `bias_sweep_curves.csv`    raw bias-swept (CIL_2(b), CIL_1(b)) along a shared b grid
  - `cil_logit_analysis.png`   2x2 diagnostic figure (margins, per-sequence matched-CIL_2
                               oracle Pareto curves, novelty-quartile breakdown, head-swap)
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from run_cil_controls import C
from run_cil_logit_analysis import compute_margin, margin_auroc, sidecar_paths

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREY = "#666666"
C_TEAL = "#009E73"
DEFAULT_CIL2_TARGETS = (0.50, 0.70, 0.80, 0.85, 0.90, 0.95)


def sem(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0


def bias_sweep_curve(l1: torch.Tensor, y1: torch.Tensor,
                     l2: torch.Tensor, y2: torch.Tensor,
                     b_grid: np.ndarray, c: int = C):
    """Evaluate CIL_1(b) and CIL_2(b) on `b_grid` when adding scalar b to C2 logits.

    Matches PyTorch argmax tie-breaking (lowest index wins -> C1 wins when m(x) + b == 0).
    """
    m1 = compute_margin(l1, c).detach().cpu().double().numpy()
    m2 = compute_margin(l2, c).detach().cpu().double().numpy()
    til1_ok = (l1[:, :c].argmax(dim=1).cpu().numpy() == y1.cpu().numpy())
    til2_ok = (l2[:, c:2 * c].argmax(dim=1).cpu().numpy() == y2.cpu().numpy())

    b = np.asarray(b_grid, dtype=np.float64)[:, None]  # [B, 1]
    cil1 = (til1_ok[None, :] & (m1[None, :] + b <= 0.0)).mean(axis=1)
    cil2 = (til2_ok[None, :] & (m2[None, :] + b > 0.0)).mean(axis=1)
    return cil1, cil2


def _exact_bias_intervals(l1: torch.Tensor, y1: torch.Tensor,
                          l2: torch.Tensor, y2: torch.Tensor,
                          c: int = C):
    """Exact piecewise-constant intervals (lo, hi] and corresponding (cil1, cil2)."""
    m1 = compute_margin(l1, c).detach().cpu().double().numpy()
    m2 = compute_margin(l2, c).detach().cpu().double().numpy()
    til1_ok = (l1[:, :c].argmax(dim=1).cpu().numpy() == y1.cpu().numpy())
    til2_ok = (l2[:, c:2 * c].argmax(dim=1).cpu().numpy() == y2.cpu().numpy())

    crits = np.unique(np.concatenate([-m1, -m2]))
    if len(crits) == 0:
        lo = np.array([-np.inf])
        hi = np.array([np.inf])
        eval_b = np.array([0.0])
    else:
        lo = np.concatenate([[-np.inf], crits])
        hi = np.concatenate([crits, [np.inf]])
        mids = 0.5 * (crits[:-1] + crits[1:]) if len(crits) > 1 else np.array([], dtype=np.float64)
        eval_b = np.concatenate([[crits[0] - 1.0], mids, [crits[-1] + 1.0]])

    t1_ok = np.sort(-m1[til1_ok])
    t2_ok = np.sort(-m2[til2_ok])
    # Exact tie convention: C1 wins when b <= -m1 (t1_ok >= b), C2 wins when b > -m2 (t2_ok < b).
    cil1_all = (len(t1_ok) - np.searchsorted(t1_ok, eval_b, side="left")) / len(m1)
    cil2_all = np.searchsorted(t2_ok, eval_b, side="left") / len(m2)
    return m1, m2, til1_ok, til2_ok, lo, hi, cil1_all, cil2_all


def matched_cil_envelope(cil2_all: np.ndarray, cil1_all: np.ndarray,
                         c2_grid: np.ndarray) -> np.ndarray:
    """Exact upper envelope CIL_1(c) = max { CIL_1(b) : CIL_2(b) >= c } on `c2_grid`.

    Returns NaN where c > max(cil2_all) (unreachable by any scalar task-2 bias).
    Invariant to any per-sequence scalar shift of the task-2 logits.
    """
    out = np.full(len(c2_grid), np.nan, dtype=np.float64)
    if len(cil2_all) == 0:
        return out
    max_c2 = float(cil2_all[-1])
    reachable = c2_grid <= max_c2 + 1e-12
    if not np.any(reachable):
        return out
    idx = np.searchsorted(cil2_all, np.clip(c2_grid[reachable] - 1e-12, 0.0, max_c2), side="left")
    idx = np.clip(idx, 0, len(cil1_all) - 1)
    out[reachable] = cil1_all[idx]
    return out


def optimal_bias_metrics(l1: torch.Tensor, y1: torch.Tensor,
                         l2: torch.Tensor, y2: torch.Tensor,
                         c: int = C) -> dict:
    """Exact Oracle post-hoc bias metrics: optimal interval, closest-to-zero b*, max avg CIL, Pareto AUC."""
    m1, m2, til1_ok, til2_ok, lo, hi, cil1_all, cil2_all = _exact_bias_intervals(l1, y1, l2, y2, c)

    til1 = float(til1_ok.mean())
    til2 = float(til2_ok.mean())
    cil1_b0 = float((til1_ok & (m1 <= 0.0)).mean())
    cil2_b0 = float((til2_ok & (m2 > 0.0)).mean())
    avg_b0 = 0.5 * (cil1_b0 + cil2_b0)

    avg_all = 0.5 * (cil1_all + cil2_all)
    best_val = float(avg_all.max())
    opt_mask = np.isclose(avg_all, best_val, atol=1e-12, rtol=0.0)
    opt_indices = np.flatnonzero(opt_mask)

    # Merge contiguous optimal intervals (lo_k, hi_k] into maximal intervals.
    merged = []
    for idx in opt_indices:
        cur_lo, cur_hi = float(lo[idx]), float(hi[idx])
        if merged and np.isclose(merged[-1][1], cur_lo, atol=1e-12, rtol=0.0):
            merged[-1] = (merged[-1][0], cur_hi, merged[-1][2])
        else:
            merged.append((cur_lo, cur_hi, int(idx)))

    def closest_dist_to_zero(a: float, b: float) -> float:
        # Distance from 0 to half-open optimal interval (a, b].
        if a < 0.0 <= b:
            return 0.0
        if b < 0.0:
            return abs(b)
        return abs(a)

    def valid_point_closest_to_zero(a: float, b: float) -> float:
        # Strictly attaining bias inside (a, b] closest to 0 (safe in both float64 & float32).
        if a < 0.0 <= b:
            return 0.0
        if b < 0.0:
            # Closed right endpoint b attains the optimum (m1 + b <= 0).
            return float(b)
        # Open left endpoint a >= 0: step strictly inside (a, b].
        eps = 1e-5 * max(1.0, abs(a))
        if np.isfinite(b):
            return float(min(a + eps, 0.5 * (a + b)))
        return float(a + 1.0)

    # Pick the maximal optimal interval closest to 0 (if 0 is already optimal, picks the one containing 0).
    best_interval = min(
        merged,
        key=lambda iv: (closest_dist_to_zero(iv[0], iv[1]),
                        abs(0.5 * (iv[0] + iv[1])) if np.isfinite(iv[0]) and np.isfinite(iv[1]) else np.inf),
    )
    b_lo, b_hi, _ = best_interval
    b0_is_optimal = bool(np.isclose(avg_b0, best_val, atol=1e-12, rtol=0.0))
    b_closest = 0.0 if b0_is_optimal else valid_point_closest_to_zero(b_lo, b_hi)
    if np.isfinite(b_lo) and np.isfinite(b_hi):
        b_mid = 0.5 * (b_lo + b_hi)
    else:
        b_mid = b_closest

    # Recompute (cil1, cil2) directly at the chosen attaining bias `b_closest`
    # so the reported accuracies and bias are guaranteed 100% self-consistent.
    c1_arr, c2_arr = bias_sweep_curve(l1, y1, l2, y2, np.array([b_closest], dtype=np.float64), c=c)
    c1_best, c2_best = float(c1_arr[0]), float(c2_arr[0])
    assert np.isclose(0.5 * (c1_best + c2_best), best_val, atol=1e-12), (
        f"Chosen bias {b_closest} in ({b_lo}, {b_hi}] gave avg {(c1_best + c2_best)/2} != {best_val}"
    )

    pareto_auc = (float(np.trapezoid(cil1_all, cil2_all))
                  if hasattr(np, "trapezoid") else float(np.trapz(cil1_all, cil2_all)))

    return {
        "til1": til1,
        "til2": til2,
        "cil1_b0": cil1_b0,
        "cil2_b0": cil2_b0,
        "avg_cil_b0": avg_b0,
        "b0_is_optimal": b0_is_optimal,
        "oracle_best_b_lo": b_lo,
        "oracle_best_b_hi": b_hi,
        "oracle_best_b_mid": float(b_mid),
        "oracle_best_b_closest_zero": float(b_closest),
        "oracle_cil1_best": c1_best,
        "oracle_cil2_best": c2_best,
        "oracle_avg_cil_best": best_val,
        "oracle_pareto_auc": pareto_auc,
        "margin_auroc": margin_auroc(torch.from_numpy(m1), torch.from_numpy(m2)),
    }


def novelty_quartile_rows(seq_name: str, selection: str, projection: str,
                          l2: torch.Tensor, y2: torch.Tensor, nov2: torch.Tensor,
                          c: int = C):
    """Stratify task-2 test samples by epoch-0 novelty quartile (Q1=lowest .. Q4=highest)."""
    m2 = compute_margin(l2, c).detach().cpu().double().numpy()
    nov = nov2.detach().cpu().double().numpy()
    pred_cil = l2[:, :2 * c].argmax(dim=1).cpu().numpy()
    pred_til = l2[:, c:2 * c].argmax(dim=1).cpu().numpy()
    y = y2.cpu().numpy()
    cil_ok = (pred_cil == y + c)
    til_ok = (pred_til == y)

    order = np.argsort(nov, kind="mergesort")
    bins = np.array_split(order, 4)
    rows = []
    for q_idx, idxs in enumerate(bins, start=1):
        if len(idxs) == 0:
            continue
        rows.append({
            "seq_name": seq_name,
            "selection": selection,
            "projection": projection,
            "quartile": q_idx,
            "n_samples": int(len(idxs)),
            "novelty_mean": float(nov[idxs].mean()),
            "margin_mean": float(m2[idxs].mean()),
            "margin_median": float(np.median(m2[idxs])),
            "cil2_acc": float(cil_ok[idxs].mean()),
            "til2_acc": float(til_ok[idxs].mean()),
        })
    return rows


def paired_matched_cil_summary(matched_df: pd.DataFrame, targets=DEFAULT_CIL2_TARGETS) -> pd.DataFrame:
    """Paired oracle Task-1 CIL comparison (novelty_bal − random_bal) at matched Task-2 CIL targets."""
    rows = []
    for proj in sorted(matched_df["projection"].unique()):
        sub_p = matched_df[matched_df["projection"] == proj]
        if not (set(sub_p["selection"]) >= {"random_bal", "novelty_bal"}):
            continue
        for t in targets:
            sub_t = sub_p[np.isclose(sub_p["cil2_target"], t, atol=1e-9)]
            if sub_t.empty:
                continue
            wide = sub_t.pivot(index="seq_name", columns="selection", values="oracle_cil1")
            wide = wide.reindex(columns=["random_bal", "novelty_bal"]).dropna()
            if wide.empty:
                continue
            diff = (wide["novelty_bal"] - wide["random_bal"]).to_numpy()
            rows.append({
                "projection": proj,
                "control": "random_bal",
                "method": "novelty_bal",
                "cil2_target": float(t),
                "n_paired": int(len(wide)),
                "control_oracle_cil1_mean": float(wide["random_bal"].mean()),
                "control_oracle_cil1_sem": sem(wide["random_bal"]),
                "method_oracle_cil1_mean": float(wide["novelty_bal"].mean()),
                "method_oracle_cil1_sem": sem(wide["novelty_bal"]),
                "gain_mean": float(diff.mean()),
                "gain_sem": sem(diff),
                "n_pos": int((diff > 1e-12).sum()),
                "n_neg": int((diff < -1e-12).sum()),
                "n_eq": int(np.isclose(diff, 0.0, atol=1e-12).sum()),
            })
    return pd.DataFrame(rows)


def set_style():
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def plot_summary(margin_samples: dict, matched_df: pd.DataFrame, bias_sum: pd.DataFrame,
                 quart_df: pd.DataFrame, probe_df: pd.DataFrame,
                 epoch: int, out_path: Path):
    """2x2 diagnostic figure for Step 1 + Step 2 logit analysis."""
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), constrained_layout=True)

    # Panel A: Inter-task margin distributions (Task 1 vs Task 2, GPM vs Off)
    ax = axes[0, 0]
    styles_a = [
        ("random_bal", "off", "Bal. random (off)", C_GREY, "--"),
        ("novelty_bal", "off", "Bal. novelty (off)", C_BLUE, "--"),
        ("random_bal", "gpm", "Bal. random (GPM)", C_GREY, "-"),
        ("novelty_bal", "gpm", "Bal. novelty (GPM)", C_BLUE, "-"),
    ]
    all_m = np.concatenate([v for pair in margin_samples.values() for v in pair])
    lo, hi = np.percentile(all_m, [1, 99])
    pad = max(0.5, 0.1 * (hi - lo))
    bins = np.linspace(lo - pad, hi + pad, 55)
    centers = 0.5 * (bins[:-1] + bins[1:])
    for sel, proj, label, color, ls in styles_a:
        key = (sel, proj)
        if key not in margin_samples:
            continue
        m1, m2 = margin_samples[key]
        h1, _ = np.histogram(m1, bins=bins, density=True)
        h2, _ = np.histogram(m2, bins=bins, density=True)
        ax.plot(centers, h1, color=color, linestyle=ls, linewidth=1.4, alpha=0.55)
        ax.plot(centers, h2, color=color, linestyle=ls, linewidth=1.8, label=label)
    ax.axvline(0.0, color="#222222", linestyle=":", linewidth=1.0)
    ax.set_xlabel(r"Inter-task margin $m(x) = \max_{C_2} z - \max_{C_1} z$")
    ax.set_ylabel("Density (Task 1 faint, Task 2 bold)")
    ax.set_title(f"A. Inter-task margin distributions (epoch {epoch})", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper left", fontsize=7.6)

    # Panel B: Per-sequence matched-CIL_2 Oracle Pareto curves (mean ± SEM over sequences)
    ax = axes[0, 1]
    n_total = matched_df["seq_name"].nunique()
    for sel, proj, label, color, ls in styles_a:
        d = matched_df[(matched_df["selection"] == sel) & (matched_df["projection"] == proj)]
        if d.empty:
            continue
        # Only plot targets reached by all sequences so mean curve has no composition shift.
        grp = d.groupby("cil2_target")["oracle_cil1"]
        counts = grp.count()
        valid_t = counts[counts == n_total].index
        if len(valid_t) == 0:
            valid_t = counts[counts > 0].index
        means = grp.mean().loc[valid_t]
        sems = grp.apply(sem).loc[valid_t]
        ax.plot(valid_t, means, color=color, linestyle=ls, linewidth=1.8, label=label)
        ax.fill_between(valid_t, means - sems, means + sems, color=color, alpha=0.10)

        # Mark uncorrected b = 0 operating point (mean over sequences)
        s0 = bias_sum[(bias_sum["selection"] == sel) & (bias_sum["projection"] == proj)]
        ax.scatter(
            s0["cil2_b0"].mean(), s0["cil1_b0"].mean(),
            s=42, color=color, edgecolors="white", linewidth=0.8, zorder=5,
            marker="o" if proj == "gpm" else "s",
        )

    ann_lines = ["Oracle per-sequence bias; markers = b=0"]
    for proj, ptag in [("off", "No proj"), ("gpm", "GPM")]:
        sub = bias_sum[bias_sum["projection"] == proj]
        if set(sub["selection"]) >= {"random_bal", "novelty_bal"}:
            p_best = sub.pivot(index="seq_name", columns="selection", values="oracle_avg_cil_best")
            p_auc = sub.pivot(index="seq_name", columns="selection", values="margin_auroc")
            db = (p_best["novelty_bal"] - p_best["random_bal"]).mean()
            da = (p_auc["novelty_bal"] - p_auc["random_bal"]).mean()
            ann_lines.append(f"{ptag}: Δoracle max CIL = {db:+.3f}, ΔAUROC = {da:+.3f}")
    ax.text(
        0.03, 0.05, "\n".join(ann_lines),
        transform=ax.transAxes, va="bottom", ha="left", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )
    ax.set_xlabel("Matched Task-2 CIL accuracy (oracle bias)")
    ax.set_ylabel("Task-1 CIL accuracy (mean ± SEM)")
    ax.set_title(f"B. Oracle bias-corrected Pareto curves (epoch {epoch})", loc="left")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left",
              bbox_to_anchor=(0.0, 0.24), fontsize=7.6)

    # Panel C: Task-2 margin shift by epoch-0 novelty quartile (Balanced novelty − Balanced random)
    ax = axes[1, 0]
    qs = np.array([1, 2, 3, 4])
    for proj, label, color, offset in [("off", "No projection", C_BLUE, -0.14),
                                       ("gpm", "GPM 0.95", C_ORANGE, 0.14)]:
        sub = quart_df[quart_df["projection"] == proj]
        if not (set(sub["selection"]) >= {"random_bal", "novelty_bal"}):
            continue
        piv = sub.pivot(index=["seq_name", "quartile"], columns="selection", values="margin_mean").reset_index()
        piv["dm"] = piv["novelty_bal"] - piv["random_bal"]
        means = [piv[piv["quartile"] == q]["dm"].mean() for q in qs]
        sems = [sem(piv[piv["quartile"] == q]["dm"]) for q in qs]
        ax.bar(qs + offset, means, width=0.26, color=color, alpha=0.28, edgecolor=color,
               linewidth=1.2, label=label)
        ax.errorbar(qs + offset, means, yerr=sems, fmt="none", ecolor="#222222",
                    elinewidth=1.2, capsize=3, zorder=4)
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.set_xticks(qs)
    ax.set_xticklabels(["Q1\n(lowest nov.)", "Q2", "Q3", "Q4\n(highest nov.)"])
    ax.set_ylabel(r"$\Delta m(x)$ (Bal. nov − Bal. rand)")
    ax.set_title("C. Task-2 margin shift by epoch-0 novelty quartile", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="best")

    # Panel D: Readout vs Representation swap (Task-1 CIL at final epoch)
    ax = axes[1, 1]
    if not probe_df.empty:
        metrics = [
            ("cil_task1_oldhead_newfeat", "Old head +\nnew features"),
            ("cil_task1_newhead_oldfeat", "New head +\nold features"),
            ("cil_task1_final", "New head +\nnew features"),
        ]
        x = np.arange(len(metrics))
        width = 0.19
        offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
        for (sel, proj, label, color, ls), off in zip(styles_a, offsets):
            sub = probe_df[(probe_df["selection"] == sel) & (probe_df["projection"] == proj)]
            if sub.empty:
                continue
            ms = [sub[col].mean() for col, _ in metrics]
            ses = [sem(sub[col]) for col, _ in metrics]
            hatch = "//" if proj == "off" else None
            ax.bar(x + off, ms, width=width * 0.9, color=color, alpha=0.25 if proj == "off" else 0.65,
                   edgecolor=color, linewidth=1.1, hatch=hatch, label=label)
            ax.errorbar(x + off, ms, yerr=ses, fmt="none", ecolor="#222222",
                        elinewidth=1.0, capsize=2.5, zorder=4)
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in metrics])
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Task-1 CIL accuracy (final epoch)")
        ax.set_title("D. Readout vs representation drift (head-swap probe)", loc="left")
        ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="lower left", fontsize=7.4)
    else:
        ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def analyze(input_csv: Path, outdir: Path, epoch: int = 50,
            b_min: float = -12.0, b_max: float = 12.0, n_grid: int = 481,
            n_cil2_grid: int = 201):
    ep_df = pd.read_csv(input_csv)
    probe_csv, logits_dir = sidecar_paths(input_csv)
    probe_df = pd.read_csv(probe_csv) if probe_csv.exists() else pd.DataFrame()
    if epoch not in set(ep_df["epoch"]):
        raise ValueError(f"Requested --epoch {epoch} not found in {input_csv}")

    b_grid = np.linspace(b_min, b_max, n_grid)
    c2_grid = np.unique(np.round(
        np.concatenate([np.linspace(0.0, 1.0, n_cil2_grid),
                        np.asarray(DEFAULT_CIL2_TARGETS, dtype=np.float64)]),
        10,
    ))
    seqs = sorted(ep_df["seq_name"].unique(), key=lambda x: int(x.split("_s")[1]) if "_s" in x else 0)
    if not probe_df.empty and "seq_name" in probe_df:
        probe_df = probe_df[probe_df["seq_name"].isin(seqs)].copy()

    margin_rows = []
    quart_rows = []
    bias_sum_rows = []
    curve_rows = []
    matched_rows = []
    margin_samples = {}

    for seq_name in seqs:
        pt_path = logits_dir / f"{seq_name}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"Missing saved logits for {seq_name}: {pt_path}")
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        y1 = payload["y_task1"]
        y2 = payload["y_task2"]
        nov2 = payload["novelty_task2"]

        for key_str, pair_dict in payload["logits"].items():
            sel, proj = key_str.split("__", 1)
            l1 = pair_dict["task1"][epoch].float()
            l2 = pair_dict["task2"][epoch].float()

            m1, m2, _, _, _, _, cil1_all, cil2_all = _exact_bias_intervals(l1, y1, l2, y2, C)
            pooled_std = float(np.sqrt(0.5 * (np.var(m1, ddof=1) + np.var(m2, ddof=1))))
            d_prime = float((m2.mean() - m1.mean()) / pooled_std) if pooled_std > 1e-12 else float("nan")
            auroc = margin_auroc(torch.from_numpy(m1), torch.from_numpy(m2))

            margin_rows.append({
                "seq_name": seq_name,
                "selection": sel,
                "projection": proj,
                "epoch": epoch,
                "m_t1_mean": float(m1.mean()),
                "m_t1_median": float(np.median(m1)),
                "m_t1_std": float(m1.std(ddof=1)),
                "m_t2_mean": float(m2.mean()),
                "m_t2_median": float(np.median(m2)),
                "m_t2_std": float(m2.std(ddof=1)),
                "m_gap": float(m2.mean() - m1.mean()),
                "d_prime": d_prime,
                "margin_auroc": auroc,
            })

            pair_key = (sel, proj)
            if pair_key not in margin_samples:
                margin_samples[pair_key] = [[], []]
            margin_samples[pair_key][0].append(m1)
            margin_samples[pair_key][1].append(m2)

            quart_rows.extend(novelty_quartile_rows(seq_name, sel, proj, l2, y2, nov2, C))

            opt = optimal_bias_metrics(l1, y1, l2, y2, C)
            bias_sum_rows.append({
                "seq_name": seq_name,
                "selection": sel,
                "projection": proj,
                "epoch": epoch,
                **opt,
            })

            env_c1 = matched_cil_envelope(cil2_all, cil1_all, c2_grid)
            for c2_val, c1_val in zip(c2_grid, env_c1):
                matched_rows.append({
                    "seq_name": seq_name,
                    "selection": sel,
                    "projection": proj,
                    "cil2_target": float(c2_val),
                    "oracle_cil1": float(c1_val) if np.isfinite(c1_val) else np.nan,
                })

            cil1_b, cil2_b = bias_sweep_curve(l1, y1, l2, y2, b_grid, C)
            for b_val, c1_val, c2_val in zip(b_grid, cil1_b, cil2_b):
                curve_rows.append({
                    "seq_name": seq_name,
                    "selection": sel,
                    "projection": proj,
                    "bias": float(b_val),
                    "cil1": float(c1_val),
                    "cil2": float(c2_val),
                })

    pooled_margins = {k: (np.concatenate(v[0]), np.concatenate(v[1]))
                      for k, v in margin_samples.items()}

    margin_df = pd.DataFrame(margin_rows)
    quart_df = pd.DataFrame(quart_rows)
    bias_sum_df = pd.DataFrame(bias_sum_rows)
    matched_df = pd.DataFrame(matched_rows)
    matched_sum_df = paired_matched_cil_summary(matched_df)
    bias_curves_df = pd.DataFrame(curve_rows)

    outdir.mkdir(parents=True, exist_ok=True)
    margin_df.to_csv(outdir / "margin_summary.csv", index=False)
    quart_df.to_csv(outdir / "novelty_quartiles.csv", index=False)
    bias_sum_df.to_csv(outdir / "bias_sweep_summary.csv", index=False)
    matched_df.to_csv(outdir / "matched_cil_curves.csv", index=False)
    matched_sum_df.to_csv(outdir / "matched_cil_summary.csv", index=False)
    bias_curves_df.to_csv(outdir / "bias_sweep_curves.csv", index=False)

    plot_summary(pooled_margins, matched_df, bias_sum_df, quart_df,
                 probe_df, epoch, outdir / "cil_logit_analysis.png")
    return margin_df, quart_df, bias_sum_df, matched_df, matched_sum_df, bias_curves_df


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, type=Path, help="Path to epochs.csv from run_cil_logit_analysis.py")
    p.add_argument("--outdir", required=True, type=Path, help="Directory for analysis CSVs and figure")
    p.add_argument("--epoch", type=int, default=50, help="Task-2 epoch to analyze (default: 50)")
    p.add_argument("--b-min", type=float, default=-12.0, help="Minimum bias for raw sweep curve")
    p.add_argument("--b-max", type=float, default=12.0, help="Maximum bias for raw sweep curve")
    p.add_argument("--n-grid", type=int, default=481, help="Number of bias grid points")
    args = p.parse_args()

    margin_df, quart_df, bias_sum_df, _, matched_sum_df, _ = analyze(
        args.input, args.outdir, epoch=args.epoch,
        b_min=args.b_min, b_max=args.b_max, n_grid=args.n_grid,
    )
    print(f"Saved oracle logit analysis ({len(margin_df)} condition-seqs, {len(quart_df)} quartile rows, "
          f"{len(bias_sum_df)} bias summaries, {len(matched_sum_df)} matched-CIL rows) to {args.outdir}")


if __name__ == "__main__":
    main()
