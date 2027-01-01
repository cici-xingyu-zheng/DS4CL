#!/usr/bin/env python3
"""Step 3a + Step 3b: Subspace-dependent error decomposition and bias-invariant
quartile discrimination analysis on saved CIL logits (zero retraining).

Reads the outputs of `run_cil_logit_analysis.py`:
  - `{input}`                epoch metrics CSV
  - `{stem}_logits/{seq}.pt` per-sequence labels, epoch-0 test novelty scores and logits

Step 3a decomposes Task-2 error within each epoch-0 novelty quartile (Q1=lowest .. Q4=highest):
    total_err (1 - CIL_2) = within_err (1 - TIL_2) + cross_err (TIL_2 - CIL_2).

Step 3b separates global calibration (Hypothesis A) from subspace-specific discrimination
loss (Hypothesis B) using two scalar-shift-invariant diagnostics:
  1. Per-quartile margin AUROC_q = P(m(x_{2,q}) > m(x_1)) + 0.5 P(=), plus d'_q and gap_q.
  2. Fixed Task-1 false-alarm rate (FPR_1 = P(m(x_1) + b > 0) <= alpha) calibration across
     alpha in {0.005, 0.01, 0.02, 0.05, 0.10}, plus evaluation at each sequence's oracle b*.

Writes to `--outdir`:
  - `subspace_error_decomp.csv`   per-sequence Step 3a error decomposition & AUROC_q/d'_q/gap_q
  - `subspace_fpr_sweep.csv`      per-sequence Step 3b Q1..Q4 metrics across fixed Task-1 FPRs & oracle b*
  - `subspace_summary.md`         concise Markdown tables (mean ± SEM and paired counts)
  - `cil_subspace_errors.png`     2x2 diagnostic figure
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

from analyze_cil_logits import optimal_bias_metrics
from run_cil_controls import C
from run_cil_logit_analysis import compute_margin, margin_auroc, sidecar_paths

C_BLUE = "#0072B2"
C_ORANGE = "#D55E00"
C_GREY = "#666666"
C_TEAL = "#009E73"
DEFAULT_FPRS = (0.005, 0.01, 0.02, 0.05, 0.10)


def sem(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0


def fmt_signed(s: pd.Series, nd: int = 3, counts: bool = True) -> str:
    s = pd.Series(s).dropna()
    if len(s) == 0:
        return "–"
    m = s.mean()
    se = sem(s)
    out = f"{m:+.{nd}f} ± {se:.{nd}f}"
    if counts:
        pos = int((s > 1e-12).sum())
        neg = int((s < -1e-12).sum())
        eq = len(s) - pos - neg
        out += f" ({pos}/{neg}/{eq})"
    return out


def fmt_ms(s: pd.Series, nd: int = 3) -> str:
    s = pd.Series(s).dropna()
    if len(s) == 0:
        return "–"
    return f"{s.mean():.{nd}f} ± {sem(s):.{nd}f}"


def bias_for_target_fpr1(m1: np.ndarray, alpha: float) -> tuple[float, float]:
    """Largest scalar bias b such that Task-1 FPR P(m1 + b > 0) <= alpha.

    Uses exact PyTorch argmax tie-breaking (m1 + b <= 0 stays in Task 1).
    Returns (b_alpha, actual_fpr1).
    """
    m1 = np.asarray(m1, dtype=np.float64)
    n1 = len(m1)
    if n1 == 0:
        return float("nan"), float("nan")
    t1 = np.sort(-m1)  # Task-1 sample flips to Task 2 iff b > t1[i]
    k = int(np.floor(alpha * n1 + 1e-12))
    if k >= n1:
        b = float(t1[-1] + 1.0)
    else:
        b = float(t1[max(0, k)])
    actual_fpr1 = float(np.mean(m1 + b > 0.0))
    return b, actual_fpr1


def quartile_bins(nov2: np.ndarray):
    """Deterministic equal-size rank-based quartiles Q1 (lowest novelty) .. Q4 (highest)."""
    order = np.argsort(np.asarray(nov2, dtype=np.float64), kind="mergesort")
    return np.array_split(order, 4)


def quartile_metrics_at_bias(m2_q: np.ndarray, til2_ok_q: np.ndarray, b: float) -> dict:
    """Task-2 quartile CIL, TIL, cross-task error and task-ID recall at scalar bias b."""
    task_ok = (m2_q + b > 0.0)
    cil2 = float(np.mean(til2_ok_q & task_ok))
    til2 = float(np.mean(til2_ok_q))
    return {
        "cil2": cil2,
        "til2": til2,
        "total_err": 1.0 - cil2,
        "within_err": 1.0 - til2,
        "cross_err": til2 - cil2,
        "task_tpr": float(np.mean(task_ok)),
    }


def analyze_subspace_errors(input_csv: Path, outdir: Path, epoch: int = 50,
                            fprs=DEFAULT_FPRS):
    ep_df = pd.read_csv(input_csv)
    _, logits_dir = sidecar_paths(input_csv)
    if epoch not in set(ep_df["epoch"]):
        raise ValueError(f"Requested --epoch {epoch} not found in {input_csv}")

    seqs = sorted(ep_df["seq_name"].unique(), key=lambda x: int(x.split("_s")[1]) if "_s" in x else 0)
    decomp_rows = []
    fpr_rows = []

    for seq_name in seqs:
        pt_path = logits_dir / f"{seq_name}.pt"
        if not pt_path.exists():
            raise FileNotFoundError(f"Missing saved logits for {seq_name}: {pt_path}")
        payload = torch.load(pt_path, map_location="cpu", weights_only=False)
        y1 = payload["y_task1"]
        y2 = payload["y_task2"]
        nov2 = payload["novelty_task2"].detach().cpu().double().numpy()
        bins = quartile_bins(nov2)

        for key_str, pair_dict in payload["logits"].items():
            sel, proj = key_str.split("__", 1)
            l1 = pair_dict["task1"][epoch].float()
            l2 = pair_dict["task2"][epoch].float()

            m1 = compute_margin(l1, C).detach().cpu().double().numpy()
            m2 = compute_margin(l2, C).detach().cpu().double().numpy()
            til2_ok = (l2[:, C:2 * C].argmax(dim=1).cpu().numpy() == y2.cpu().numpy())

            opt = optimal_bias_metrics(l1, y1, l2, y2, C)
            b_oracle = float(opt["oracle_best_b_closest_zero"])
            fpr1_b0 = float(np.mean(m1 > 0.0))
            fpr1_oracle = float(np.mean(m1 + b_oracle > 0.0))

            # Precompute biases for all target FPRs on this sequence/condition.
            bias_specs = [
                ("b0", np.nan, 0.0, fpr1_b0),
                ("oracle_b", np.nan, b_oracle, fpr1_oracle),
            ]
            for alpha in fprs:
                b_a, act_fpr = bias_for_target_fpr1(m1, float(alpha))
                bias_specs.append((f"fpr_{alpha:g}", float(alpha), b_a, act_fpr))

            for q_idx, idxs in enumerate(bins, start=1):
                if len(idxs) == 0:
                    continue
                m2_q = m2[idxs]
                til2_q = til2_ok[idxs]
                q_b0 = quartile_metrics_at_bias(m2_q, til2_q, 0.0)
                pooled_std = float(np.sqrt(0.5 * (np.var(m1, ddof=1) + np.var(m2_q, ddof=1))))
                gap_q = float(m2_q.mean() - m1.mean())
                d_prime_q = float(gap_q / pooled_std) if pooled_std > 1e-12 else float("nan")
                auroc_q = margin_auroc(torch.from_numpy(m1), torch.from_numpy(m2_q))

                decomp_rows.append({
                    "seq_name": seq_name,
                    "selection": sel,
                    "projection": proj,
                    "epoch": epoch,
                    "quartile": q_idx,
                    "n_samples": int(len(idxs)),
                    "novelty_mean": float(nov2[idxs].mean()),
                    "m_t1_mean": float(m1.mean()),
                    "m_t2_q_mean": float(m2_q.mean()),
                    "gap_q": gap_q,
                    "d_prime_q": d_prime_q,
                    "auroc_q": auroc_q,
                    **q_b0,
                })

                for mode, target_fpr, b_val, act_fpr in bias_specs:
                    qm = quartile_metrics_at_bias(m2_q, til2_q, b_val)
                    fpr_rows.append({
                        "seq_name": seq_name,
                        "selection": sel,
                        "projection": proj,
                        "epoch": epoch,
                        "quartile": q_idx,
                        "calib_mode": mode,
                        "target_fpr1": target_fpr,
                        "actual_fpr1": act_fpr,
                        "bias": b_val,
                        **qm,
                    })

    decomp_df = pd.DataFrame(decomp_rows)
    fpr_df = pd.DataFrame(fpr_rows)

    outdir.mkdir(parents=True, exist_ok=True)
    decomp_df.to_csv(outdir / "subspace_error_decomp.csv", index=False)
    fpr_df.to_csv(outdir / "subspace_fpr_sweep.csv", index=False)
    write_markdown_summary(decomp_df, fpr_df, epoch, fprs, outdir / "subspace_summary.md")
    plot_subspace_errors(decomp_df, fpr_df, epoch, fprs, outdir / "cil_subspace_errors.png")
    return decomp_df, fpr_df


def write_markdown_summary(decomp_df: pd.DataFrame, fpr_df: pd.DataFrame,
                           epoch: int, fprs, out_path: Path):
    n_seqs = decomp_df["seq_name"].nunique()
    lines = []
    lines.append(f"# Step 3a & 3b: Subspace-dependent error decomposition (epoch {epoch}, {n_seqs} sequences)")
    lines.append("")
    lines.append(
        "Quartiles Q1 (lowest epoch-0 novelty, most inside Task-1 subspace V1) to Q4 (highest novelty). "
        "Paired differences report `Balanced novelty − Balanced random` as `mean ± SEM (pos/neg/eq)`."
    )
    lines.append("")

    # Table 1: Step 3a error decomposition at b = 0
    lines.append("## Step 3a: Exact error decomposition at b = 0 (`total = within + cross`)")
    lines.append("")
    lines.append("| projection | quartile | Δ total err (1−CIL) | Δ within err (1−TIL) | Δ cross err (TIL−CIL) | Δ AUROC_q | Δ gap_q | Δ d'_q |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for proj, plab in (("off", "No projection"), ("gpm", "GPM 0.95")):
        sub = decomp_df[decomp_df["projection"] == proj]
        if not (set(sub["selection"]) >= {"random_bal", "novelty_bal"}):
            continue
        for q in (1, 2, 3, 4):
            sq = sub[sub["quartile"] == q]
            piv = sq.pivot(index="seq_name", columns="selection")
            row_vals = [
                fmt_signed(piv[col]["novelty_bal"] - piv[col]["random_bal"], nd)
                for col, nd in [
                    ("total_err", 3), ("within_err", 3), ("cross_err", 3),
                    ("auroc_q", 4), ("gap_q", 3), ("d_prime_q", 3),
                ]
            ]
            lines.append(f"| {plab} | Q{q} | " + " | ".join(row_vals) + " |")
        # Also report Q1 - Q4 contrast
        p_all = sub.pivot(index=["seq_name", "quartile"], columns="selection")
        q14_vals = []
        for col, nd in [("total_err", 3), ("within_err", 3), ("cross_err", 3),
                        ("auroc_q", 4), ("gap_q", 3), ("d_prime_q", 3)]:
            diff = (p_all[col]["novelty_bal"] - p_all[col]["random_bal"]).unstack("quartile")
            q14_vals.append(fmt_signed(diff[1] - diff[4], nd))
        lines.append(f"| {plab} | **Q1 − Q4** | " + " | ".join(q14_vals) + " |")
    lines.append("")

    # Table 2: Step 3b fixed Task-1 FPR & oracle b* cross-task error and CIL_2 differences
    lines.append("## Step 3b: Paired quartile performance after removing global bias (`Balanced novelty − Balanced random`)")
    lines.append("")
    modes = [("b0", "Uncorrected (b = 0)")] + [
        (f"fpr_{a:g}", f"Fixed Task-1 FPR ≤ {100*a:g}%") for a in fprs
    ] + [("oracle_b", "Oracle optimal b*")]

    for proj, plab in (("gpm", "GPM 0.95"), ("off", "No projection")):
        sub_p = fpr_df[fpr_df["projection"] == proj]
        if not (set(sub_p["selection"]) >= {"random_bal", "novelty_bal"}):
            continue
        lines.append(f"### {plab}: Δ CIL_2 (and Δ cross-task error TIL_2 − CIL_2)")
        lines.append("")
        lines.append("| calibration | Q1 Δ CIL_2 | Q2 Δ CIL_2 | Q3 Δ CIL_2 | Q4 Δ CIL_2 | Q1 Δ cross err | Q1 Δ task TPR |")
        lines.append("|---|---|---|---|---|---|---|")
        for mkey, mlab in modes:
            sm = sub_p[sub_p["calib_mode"] == mkey]
            if sm.empty:
                continue
            piv = sm.pivot(index=["seq_name", "quartile"], columns="selection")
            dcil = (piv["cil2"]["novelty_bal"] - piv["cil2"]["random_bal"]).unstack("quartile")
            dcross = (piv["cross_err"]["novelty_bal"] - piv["cross_err"]["random_bal"]).unstack("quartile")
            dtpr = (piv["task_tpr"]["novelty_bal"] - piv["task_tpr"]["random_bal"]).unstack("quartile")
            lines.append(
                f"| {mlab} | {fmt_signed(dcil[1], 3)} | {fmt_signed(dcil[2], 3)} | "
                f"{fmt_signed(dcil[3], 3)} | {fmt_signed(dcil[4], 3)} | "
                f"{fmt_signed(dcross[1], 3)} | {fmt_signed(dtpr[1], 3)} |"
            )
        lines.append("")

        lines.append(f"### {plab}: Actual Task-1 FPR achieved under each calibration cap")
        lines.append("")
        lines.append(
            "Because `b_alpha = max { b : FPR_1(b) <= alpha }` on discrete `N_1 = 500` test images "
            "(step `0.2%`, ties stay in Task 1), actual FPR is a lower-or-equal bound on `alpha`."
        )
        lines.append("")
        lines.append("| calibration | Bal. random actual FPR_1 | Bal. novelty actual FPR_1 | Δ actual FPR_1 (nov − rand) |")
        lines.append("|---|---|---|---|")
        sub_q1_only = sub_p[sub_p["quartile"] == 1]
        for mkey, mlab in modes:
            sm = sub_q1_only[sub_q1_only["calib_mode"] == mkey]
            if sm.empty:
                continue
            piv_f = sm.pivot(index="seq_name", columns="selection", values="actual_fpr1")
            diff_f = piv_f["novelty_bal"] - piv_f["random_bal"]
            lines.append(
                f"| {mlab} | {fmt_ms(piv_f['random_bal'], 4)} | {fmt_ms(piv_f['novelty_bal'], 4)} | "
                f"{fmt_signed(diff_f, 4)} |"
            )
        lines.append("")

    # Table 3: Raw AUROC_q levels per condition
    lines.append("## Per-quartile margin AUROC_q levels")
    lines.append("")
    lines.append("| projection | selection | Q1 AUROC | Q2 AUROC | Q3 AUROC | Q4 AUROC |")
    lines.append("|---|---|---|---|---|---|")
    for proj, plab in (("off", "No projection"), ("gpm", "GPM 0.95")):
        for sel, slab in (("random_bal", "Balanced random"), ("novelty_bal", "Balanced novelty")):
            d = decomp_df[(decomp_df["projection"] == proj) & (decomp_df["selection"] == sel)]
            if d.empty:
                continue
            vals = [fmt_ms(d[d["quartile"] == q]["auroc_q"], 4) for q in (1, 2, 3, 4)]
            lines.append(f"| {plab} | {slab} | " + " | ".join(vals) + " |")
    lines.append("")

    out_path.write_text("\n".join(lines) + "\n")


def set_style():
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 9.7,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 7.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def plot_subspace_errors(decomp_df: pd.DataFrame, fpr_df: pd.DataFrame,
                         epoch: int, fprs, out_path: Path):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    qs = np.array([1, 2, 3, 4])
    q_labels = ["Q1\n(lowest nov.)", "Q2", "Q3", "Q4\n(highest nov.)"]

    # Panel A: Step 3a stacked error decomposition under GPM 0.95 (pp)
    ax = axes[0, 0]
    sub_g = decomp_df[decomp_df["projection"] == "gpm"]
    if set(sub_g["selection"]) >= {"random_bal", "novelty_bal"}:
        piv = sub_g.pivot(index=["seq_name", "quartile"], columns="selection")
        dw = 100.0 * (piv["within_err"]["novelty_bal"] - piv["within_err"]["random_bal"]).unstack("quartile")
        dc = 100.0 * (piv["cross_err"]["novelty_bal"] - piv["cross_err"]["random_bal"]).unstack("quartile")
        dt = 100.0 * (piv["total_err"]["novelty_bal"] - piv["total_err"]["random_bal"]).unstack("quartile")

        mw = np.array([dw[q].mean() for q in qs])
        mc = np.array([dc[q].mean() for q in qs])
        mt = np.array([dt[q].mean() for q in qs])
        st = np.array([sem(dt[q]) for q in qs])

        ax.bar(qs, mw, width=0.52, color=C_TEAL, alpha=0.75, edgecolor="#222222", linewidth=0.8,
               label="Within-task error Δ(1 − TIL)")
        # Stack cross_err starting from mw when same sign, else from 0.
        bottoms = np.where((mw >= 0) == (mc >= 0), mw, 0.0)
        ax.bar(qs, mc, bottom=bottoms, width=0.52, color=C_ORANGE, alpha=0.75, edgecolor="#222222",
               linewidth=0.8, label="Cross-task error Δ(TIL − CIL)")
        ax.errorbar(qs, mt, yerr=st, fmt="none", ecolor="#111111", elinewidth=1.3, capsize=3.5, zorder=5)
        for q, t_v, s_v in zip(qs, mt, st):
            y_txt = t_v + s_v + 0.35 if t_v >= 0 else t_v - s_v - 0.8
            ax.text(q, y_txt, f"{t_v:+.1f} pp", ha="center", va="bottom", fontsize=8.0, color="#222222")
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
        ax.set_ylim(min(-1.0, float(np.min(mt - st)) - 1.2), max(11.5, float(np.max(mt + st)) + 1.8))
    ax.set_xticks(qs)
    ax.set_xticklabels(q_labels)
    ax.set_ylabel("Error increase: Bal. nov − Bal. rand (pp)")
    ax.set_title(f"A. GPM Task-2 error decomposition by novelty quartile (ep {epoch})", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")

    # Panel B: Bias-invariant Δ AUROC_q (in percentage points, x100) for No proj vs GPM
    ax = axes[0, 1]
    rng = np.random.default_rng(0)
    width = 0.34
    for proj, label, color, off in [("off", "No projection", C_BLUE, -width / 2),
                                    ("gpm", "GPM 0.95", C_ORANGE, width / 2)]:
        sub = decomp_df[decomp_df["projection"] == proj]
        if not (set(sub["selection"]) >= {"random_bal", "novelty_bal"}):
            continue
        piv = sub.pivot(index=["seq_name", "quartile"], columns="selection", values="auroc_q")
        da = 100.0 * (piv["novelty_bal"] - piv["random_bal"]).unstack("quartile")
        means = [da[q].mean() for q in qs]
        sems = [sem(da[q]) for q in qs]
        ax.bar(qs + off, means, width=width * 0.9, color=color, alpha=0.25, edgecolor=color,
               linewidth=1.2, label=label, zorder=1)
        ax.errorbar(qs + off, means, yerr=sems, fmt="none", ecolor="#222222",
                    elinewidth=1.2, capsize=3, zorder=4)
        for q in qs:
            vals = da[q].to_numpy()
            jit = rng.uniform(-width * 0.22, width * 0.22, size=len(vals))
            ax.scatter(np.full(len(vals), q + off) + jit, vals, s=16, color=color,
                       alpha=0.45, edgecolors="none", zorder=2)
    ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.set_xticks(qs)
    ax.set_xticklabels(q_labels)
    ax.set_ylabel(r"$\Delta\,\mathrm{AUROC}_q$ (Bal. nov − Bal. rand, pp)")
    ax.set_title("B. Shift-invariant quartile discrimination change", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right")

    # Panel C: Fixed Task-1 FPR sweep under GPM 0.95 on Q1 vs Q4
    ax = axes[1, 0]
    fpr_pct = np.array([100.0 * a for a in fprs])
    sub_fg = fpr_df[(fpr_df["projection"] == "gpm") & (fpr_df["calib_mode"].str.startswith("fpr_"))]
    if not sub_fg.empty:
        for q, qtag, ls, lw in [(1, "Q1 (lowest nov.)", "-", 2.0), (4, "Q4 (highest nov.)", "--", 1.5)]:
            for sel, stag, color, mk in [("random_bal", "Bal. rand", C_GREY, "o"),
                                         ("novelty_bal", "Bal. nov", C_BLUE, "s")]:
                d = sub_fg[(sub_fg["quartile"] == q) & (sub_fg["selection"] == sel)]
                if d.empty:
                    continue
                by_f = d.groupby("target_fpr1")["cil2"]
                ys = np.array([by_f.get_group(a).mean() for a in fprs])
                es = np.array([sem(by_f.get_group(a)) for a in fprs])
                ax.plot(fpr_pct, ys, color=color, linestyle=ls, linewidth=lw, marker=mk,
                        markersize=4.5, label=f"{stag} · {qtag}")
                ax.fill_between(fpr_pct, ys - es, ys + es, color=color, alpha=0.10)
    ax.set_xscale("log")
    ax.set_xticks(fpr_pct)
    ax.set_xticklabels([f"{p:g}%" for p in fpr_pct])
    ax.set_xlabel("Fixed Task-1 false-alarm rate (Task 1 → Task 2)")
    ax.set_ylabel("Task-2 CIL accuracy (GPM 0.95)")
    ax.set_title("C. Q1 vs Q4 Task-2 accuracy across fixed Task-1 FPRs", loc="left")
    ax.set_ylim(0.68, 1.015)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", fontsize=7.6)

    # Panel D: Q1 cross-task error difference across calibration regimes (GPM 0.95)
    ax = axes[1, 1]
    cal_specs = [
        ("b0", "Uncorrected\n(b = 0)"),
        ("fpr_0.005", "FPR ≤ 0.5%"),
        ("fpr_0.01", "FPR ≤ 1%"),
        ("fpr_0.02", "FPR ≤ 2%"),
        ("fpr_0.05", "FPR ≤ 5%"),
        ("oracle_b", "Oracle b*"),
    ]
    sub_q1 = fpr_df[(fpr_df["projection"] == "gpm") & (fpr_df["quartile"] == 1)]
    if set(sub_q1["selection"]) >= {"random_bal", "novelty_bal"}:
        xs = np.arange(len(cal_specs))
        means, sems, labels_x = [], [], []
        for idx, (mkey, mlab) in enumerate(cal_specs):
            sm = sub_q1[sub_q1["calib_mode"] == mkey]
            if sm.empty:
                continue
            piv = sm.pivot(index="seq_name", columns="selection", values="cross_err")
            diff_pp = 100.0 * (piv["novelty_bal"] - piv["random_bal"]).to_numpy()
            means.append(float(np.mean(diff_pp)))
            sems.append(sem(diff_pp))
            labels_x.append(mlab)
            jit = rng.uniform(-0.14, 0.14, size=len(diff_pp))
            ax.scatter(np.full(len(diff_pp), len(means) - 1) + jit, diff_pp,
                       s=18, color=C_ORANGE, alpha=0.45, edgecolors="none", zorder=2)
        x_pos = np.arange(len(means))
        ax.bar(x_pos, means, width=0.56, color=C_ORANGE, alpha=0.25, edgecolor=C_ORANGE,
               linewidth=1.2, zorder=1)
        ax.errorbar(x_pos, means, yerr=sems, fmt="none", ecolor="#222222",
                    elinewidth=1.2, capsize=3, zorder=4)
        for xi, m_v, s_v in zip(x_pos, means, sems):
            ax.text(xi, max(m_v + s_v, 0.0) + 0.35, f"{m_v:+.1f}", ha="center", va="bottom",
                    fontsize=7.8, color="#222222")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels_x, fontsize=8.0)
        ax.axhline(0.0, color="#333333", linestyle="--", linewidth=0.9)
    ax.set_ylabel("Q1 Δ cross-task error: Bal. nov − Bal. rand (pp)")
    ax.set_title("D. Q1 cross-task error before & after bias calibration (GPM)", loc="left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, type=Path, help="Path to epochs.csv from run_cil_logit_analysis.py")
    p.add_argument("--outdir", required=True, type=Path, help="Output directory")
    p.add_argument("--epoch", type=int, default=50, help="Task-2 epoch to analyze (default: 50)")
    p.add_argument("--fprs", nargs="+", type=float, default=list(DEFAULT_FPRS),
                   help="Target Task-1 false-alarm rates for fixed-FPR calibration")
    args = p.parse_args()

    decomp_df, fpr_df = analyze_subspace_errors(args.input, args.outdir, epoch=args.epoch, fprs=tuple(args.fprs))
    print(f"Saved subspace error analysis ({len(decomp_df)} decomp rows, {len(fpr_df)} FPR rows) to {args.outdir}")


if __name__ == "__main__":
    main()
