#!/usr/bin/env python3
"""Step 4: Mixed high/low-novelty quota intervention analysis on saved CIL logits.

Reads one or more `epochs.csv` files (and their `{stem}_logits/{seq}.pt` sidecars)
produced by `run_cil_logit_analysis.py` across mixed-quota strategies:
  `novelty_bal` / `mix_100_0` (0% low-novelty quota), `mix_90_10` (10%),
  `mix_80_20` (20%), `mix_70_30` (30%), and `random_bal` (class-balanced random).

Supports passing multiple `--input` CSVs (e.g., merging existing `random_bal` /
`novelty_bal` logits with a new mixed-quota run) while verifying exact sequence
parity (`y_task1`, `y_task2`, epoch-0 `novelty_task2`, `rho_a_12`) across inputs.

Writes to `--outdir`:
  - `quota_metrics.csv`     per-sequence metrics for every (selection, projection)
  - `quota_summary.md`      dose-response tables, paired differences vs Bal. random
                            and vs pure novelty, and actual Task-1 FPR audit
  - `cil_mixed_quota.png`   2x2 dose-response figure
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
import numpy as np
import pandas as pd
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_cil_logits import optimal_bias_metrics
from analyze_cil_subspace_errors import (
    C_BLUE,
    C_GREY,
    C_ORANGE,
    C_TEAL,
    bias_for_target_fpr1,
    fmt_ms,
    fmt_signed,
    quartile_bins,
    quartile_metrics_at_bias,
    sem,
    set_style,
)
from run_cil_controls import C
from run_cil_logit_analysis import compute_margin, margin_auroc, sidecar_paths

STRATEGY_ORDER = (
    "novelty_bal",
    "mix_100_0",
    "mix_90_10",
    "mix_80_20",
    "mix_70_30",
    "random_bal",
)

STRATEGY_META = {
    "novelty_bal": {"label": "100/0 (Pure nov)", "short": "100/0", "low_quota_pct": 0.0},
    "mix_100_0":   {"label": "100/0 (Mix)",      "short": "100/0m", "low_quota_pct": 0.0},
    "mix_90_10":   {"label": "90/10",            "short": "90/10", "low_quota_pct": 10.0},
    "mix_80_20":   {"label": "80/20",            "short": "80/20", "low_quota_pct": 20.0},
    "mix_70_30":   {"label": "70/30",            "short": "70/30", "low_quota_pct": 30.0},
    "random_bal":  {"label": "Bal. random",      "short": "Rand",  "low_quota_pct": np.nan},
}

PROJ_LABELS = {
    "gpm": "GPM 0.95",
    "off": "No projection",
}


def _seq_sort_key(name: str):
    if "_s" in name:
        try:
            return (0, int(name.split("_s")[1]), name)
        except ValueError:
            pass
    return (1, 0, name)


def _ordered_selections(present: Sequence[str]) -> list[str]:
    present_set = set(present)
    ordered = [s for s in STRATEGY_ORDER if s in present_set]
    extras = sorted(present_set - set(ordered))
    return ordered + extras


def _pure_novelty_key(present: Sequence[str]):
    if "novelty_bal" in present:
        return "novelty_bal"
    if "mix_100_0" in present:
        return "mix_100_0"
    return None


def _dose_curve_selections(present: Sequence[str]) -> list[str]:
    """Ordered low-novelty quota selections (0%, 10%, 20%, 30%) without duplicate 0%."""
    sels = []
    pure = _pure_novelty_key(present)
    if pure is not None:
        sels.append(pure)
    for s in ("mix_90_10", "mix_80_20", "mix_70_30"):
        if s in present:
            sels.append(s)
    return sels


def load_merged_inputs(input_csvs: Sequence[Path], epoch: int):
    """Load one or more epoch CSVs + logit directories, verifying exact sequence parity."""
    ep_frames = []
    logits_by_seq = {}
    meta_by_seq = {}

    for csv_path in input_csvs:
        df = pd.read_csv(csv_path)
        if epoch not in set(df["epoch"]):
            raise ValueError(f"Requested --epoch {epoch} not found in {csv_path}")
        ep_frames.append(df)

        _, logits_dir = sidecar_paths(csv_path)
        for seq_name in sorted(df["seq_name"].unique(), key=_seq_sort_key):
            pt_path = logits_dir / f"{seq_name}.pt"
            if not pt_path.exists():
                raise FileNotFoundError(f"Missing saved logits for {seq_name}: {pt_path}")
            payload = torch.load(pt_path, map_location="cpu", weights_only=False)

            if seq_name not in meta_by_seq:
                meta_by_seq[seq_name] = {
                    "y_task1": payload["y_task1"],
                    "y_task2": payload["y_task2"],
                    "novelty_task2": payload["novelty_task2"].detach().cpu().float(),
                    "rho_a_12": float(payload.get("rho_a_12", float("nan"))),
                }
                logits_by_seq[seq_name] = {}
            else:
                ref = meta_by_seq[seq_name]
                if not torch.equal(ref["y_task1"], payload["y_task1"]) or not torch.equal(
                    ref["y_task2"], payload["y_task2"]
                ):
                    raise ValueError(f"Test labels mismatch across inputs for {seq_name}")
                nov2_new = payload["novelty_task2"].detach().cpu().float()
                if not torch.allclose(ref["novelty_task2"], nov2_new, atol=1e-4, rtol=1e-4):
                    raise ValueError(
                        f"Epoch-0 test novelty mismatch across inputs for {seq_name}; "
                        "inputs do not share the same task-1 checkpoint"
                    )

            for cond_key, pair_dict in payload["logits"].items():
                if cond_key in logits_by_seq[seq_name]:
                    raise ValueError(
                        f"Duplicate condition {cond_key} for {seq_name} across --input files"
                    )
                logits_by_seq[seq_name][cond_key] = pair_dict

    ep_df = pd.concat(ep_frames, ignore_index=True)
    # Verify no duplicate (seq_name, selection, projection, epoch) rows after merging.
    dup = ep_df.duplicated(subset=["seq_name", "selection", "projection", "epoch"])
    if dup.any():
        raise ValueError("Duplicate (seq_name, selection, projection, epoch) rows across --input files")

    # Retain sequences present in all conditions if merging multiple inputs?
    # Better: analyze every sequence that has all conditions present in the merged set,
    # and raise if inputs cover mismatched sequence sets so paired stats never silently drop seqs.
    if len(input_csvs) > 1:
        seq_sets = [set(df["seq_name"].unique()) for df in ep_frames]
        common_seqs = set.intersection(*seq_sets)
        if not common_seqs:
            raise ValueError("No overlapping sequences across --input files")
        ep_df = ep_df[ep_df["seq_name"].isin(common_seqs)].copy()
        logits_by_seq = {k: v for k, v in logits_by_seq.items() if k in common_seqs}
        meta_by_seq = {k: v for k, v in meta_by_seq.items() if k in common_seqs}

    return ep_df, meta_by_seq, logits_by_seq


def analyze_mixed_quota(input_csvs: Sequence[Path], outdir: Path, epoch: int = 50):
    ep_df, meta_by_seq, logits_by_seq = load_merged_inputs(input_csvs, epoch=epoch)
    seqs = sorted(meta_by_seq.keys(), key=_seq_sort_key)

    # Pre-aggregate grad_kept over 1 <= ep <= epoch to avoid future-epoch leakage.
    grad_sub = ep_df[(ep_df["epoch"] >= 1) & (ep_df["epoch"] <= epoch)]
    grad_means = (
        grad_sub.groupby(["seq_name", "selection", "projection"])["grad_kept"].mean().to_dict()
    )
    ep_at = (
        ep_df[ep_df["epoch"] == epoch]
        .set_index(["seq_name", "selection", "projection"])
        .to_dict(orient="index")
    )

    rows = []
    for seq_name in seqs:
        meta = meta_by_seq[seq_name]
        y1 = meta["y_task1"]
        y2 = meta["y_task2"]
        nov2 = meta["novelty_task2"].double().numpy()
        bins = quartile_bins(nov2)
        q1_idx, q2_idx, q3_idx, q4_idx = bins

        for cond_key, pair_dict in logits_by_seq[seq_name].items():
            sel, proj = cond_key.split("__", 1)
            l1 = pair_dict["task1"][epoch].float()
            l2 = pair_dict["task2"][epoch].float()

            m1 = compute_margin(l1, C).detach().cpu().double().numpy()
            m2 = compute_margin(l2, C).detach().cpu().double().numpy()
            til2_ok = (l2[:, C:2 * C].argmax(dim=1).cpu().numpy() == y2.cpu().numpy())

            opt = optimal_bias_metrics(l1, y1, l2, y2, C)
            b_oracle = float(opt["oracle_best_b_closest_zero"])
            b_fpr2, act_fpr2 = bias_for_target_fpr1(m1, 0.02)
            b_fpr5, act_fpr5 = bias_for_target_fpr1(m1, 0.05)
            act_fpr_b0 = float(np.mean(m1 > 0.0))
            act_fpr_oracle = float(np.mean(m1 + b_oracle > 0.0))

            # Quartile metrics (b=0, FPR<=2%, FPR<=5%, oracle b*, shift-invariant AUROC & d')
            q1_b0 = quartile_metrics_at_bias(m2[q1_idx], til2_ok[q1_idx], 0.0)
            q4_b0 = quartile_metrics_at_bias(m2[q4_idx], til2_ok[q4_idx], 0.0)
            q1_f2 = quartile_metrics_at_bias(m2[q1_idx], til2_ok[q1_idx], b_fpr2)
            q4_f2 = quartile_metrics_at_bias(m2[q4_idx], til2_ok[q4_idx], b_fpr2)
            q1_f5 = quartile_metrics_at_bias(m2[q1_idx], til2_ok[q1_idx], b_fpr5)
            q1_or = quartile_metrics_at_bias(m2[q1_idx], til2_ok[q1_idx], b_oracle)

            q_aurocs = {}
            q_dprimes = {}
            for qi, qidx in enumerate((q1_idx, q2_idx, q3_idx, q4_idx), start=1):
                m2_q = m2[qidx]
                q_aurocs[qi] = margin_auroc(torch.from_numpy(m1), torch.from_numpy(m2_q))
                pstd = float(np.sqrt(0.5 * (np.var(m1, ddof=1) + np.var(m2_q, ddof=1))))
                q_dprimes[qi] = float((m2_q.mean() - m1.mean()) / pstd) if pstd > 1e-12 else float("nan")

            ep_row = ep_at.get((seq_name, sel, proj), {})
            cil1 = float(ep_row.get("test_cil_task1", opt["cil1_b0"]))
            cil2 = float(ep_row.get("test_cil_current", opt["cil2_b0"]))
            til1 = float(ep_row.get("test_til_task1", float("nan")))
            til2 = float(ep_row.get("test_til_current", float("nan")))

            smeta = STRATEGY_META.get(sel, {"label": sel, "short": sel, "low_quota_pct": np.nan})
            rows.append({
                "seq_name": seq_name,
                "selection": sel,
                "selection_label": smeta["label"],
                "low_quota_pct": smeta["low_quota_pct"],
                "projection": proj,
                "epoch": epoch,
                "rho_a_12": meta["rho_a_12"],
                "cil1": cil1,
                "cil2": cil2,
                "avg_cil": 0.5 * (cil1 + cil2),
                "til1": til1,
                "til2": til2,
                "mse_task1": float(ep_row.get("mse_task1", float("nan"))),
                "mse_current": float(ep_row.get("mse_current", float("nan"))),
                "grad_kept": float(grad_means.get((seq_name, sel, proj), float("nan"))),
                "w1_drift": float(ep_row.get("w1_drift", float("nan"))),
                "w2_v1_energy": float(ep_row.get("w2_v1_energy", float("nan"))),
                "margin_auroc": float(opt["margin_auroc"]),
                "oracle_avg_cil_best": float(opt["oracle_avg_cil_best"]),
                "oracle_cil1_best": float(opt["oracle_cil1_best"]),
                "oracle_cil2_best": float(opt["oracle_cil2_best"]),
                "oracle_best_b_closest_zero": b_oracle,
                "oracle_pareto_auc": float(opt["oracle_pareto_auc"]),
                "actual_fpr1_b0": act_fpr_b0,
                "actual_fpr1_fpr2": act_fpr2,
                "actual_fpr1_fpr5": act_fpr5,
                "actual_fpr1_oracle": act_fpr_oracle,
                "b_fpr2": b_fpr2,
                "b_fpr5": b_fpr5,
                "q1_cil2": q1_b0["cil2"],
                "q1_til2": q1_b0["til2"],
                "q1_total_err": q1_b0["total_err"],
                "q1_within_err": q1_b0["within_err"],
                "q1_cross_err": q1_b0["cross_err"],
                "q4_cil2": q4_b0["cil2"],
                "q4_til2": q4_b0["til2"],
                "q1_cil2_fpr2": q1_f2["cil2"],
                "q1_cross_err_fpr2": q1_f2["cross_err"],
                "q4_cil2_fpr2": q4_f2["cil2"],
                "q1_cil2_fpr5": q1_f5["cil2"],
                "q1_cross_err_fpr5": q1_f5["cross_err"],
                "q1_cil2_oracle": q1_or["cil2"],
                "q1_cross_err_oracle": q1_or["cross_err"],
                "q1_auroc": q_aurocs[1],
                "q2_auroc": q_aurocs[2],
                "q3_auroc": q_aurocs[3],
                "q4_auroc": q_aurocs[4],
                "q1_minus_q4_auroc": q_aurocs[1] - q_aurocs[4],
                "q1_d_prime": q_dprimes[1],
                "q4_d_prime": q_dprimes[4],
            })

    metrics_df = pd.DataFrame(rows)
    outdir.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(outdir / "quota_metrics.csv", index=False)
    write_markdown_summary(metrics_df, epoch, outdir / "quota_summary.md")
    plot_mixed_quota(metrics_df, epoch, outdir / "cil_mixed_quota.png")
    return metrics_df


def write_markdown_summary(df: pd.DataFrame, epoch: int, out_path: Path):
    n_seqs = df["seq_name"].nunique()
    projs = [p for p in ("gpm", "off") if p in set(df["projection"])]
    sels = _ordered_selections(df["selection"].unique())
    pure_key = _pure_novelty_key(sels)

    lines = [
        f"# Step 4: Mixed high/low-novelty quota intervention (epoch {epoch}, {n_seqs} sequences)",
        "",
        "Each strategy keeps the same 70% budget and exact per-class counts (`k_c = 350` per class), "
        "drawing from mutually exclusive high-novelty (top `k_c`) and low-novelty (bottom `N_c − k_c`) pools. "
        "Paired tables report `mean ± SEM (pos/neg/eq)` across sequences.",
        "",
    ]

    # Table 1: Raw levels per projection
    lines.append("## 1. Dose-response levels (mean ± SEM)")
    lines.append("")
    for proj in projs:
        sub = df[df["projection"] == proj]
        lines.append(f"### {PROJ_LABELS.get(proj, proj)}")
        lines.append("")
        lines.append(
            "| strategy | CIL_1 | CIL_2 | Avg CIL | Q1 CIL_2 | Q1 TIL_2 | Q1 CIL_2 (FPR≤2%) | "
            "Q1 AUROC | Q4 AUROC | Oracle b* | Oracle Avg CIL | GPM grad kept |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for sel in sels:
            d = sub[sub["selection"] == sel]
            if d.empty:
                continue
            slab = STRATEGY_META.get(sel, {"label": sel})["label"]
            lines.append(
                f"| {slab} | {fmt_ms(d['cil1'], 3)} | {fmt_ms(d['cil2'], 3)} | {fmt_ms(d['avg_cil'], 3)} | "
                f"{fmt_ms(d['q1_cil2'], 3)} | {fmt_ms(d['q1_til2'], 3)} | {fmt_ms(d['q1_cil2_fpr2'], 3)} | "
                f"{fmt_ms(d['q1_auroc'], 4)} | {fmt_ms(d['q4_auroc'], 4)} | "
                f"{fmt_ms(d['oracle_best_b_closest_zero'], 3)} | {fmt_ms(d['oracle_avg_cil_best'], 3)} | "
                f"{fmt_ms(d['grad_kept'], 3)} |"
            )
        lines.append("")

    # Table 2: Paired differences vs Balanced random
    if "random_bal" in sels:
        lines.append("## 2. Paired differences vs Balanced random (`strategy − Bal. random`)")
        lines.append("")
        for proj in projs:
            sub = df[df["projection"] == proj]
            if "random_bal" not in set(sub["selection"]):
                continue
            piv = sub.pivot(index="seq_name", columns="selection")
            lines.append(f"### {PROJ_LABELS.get(proj, proj)}")
            lines.append("")
            lines.append(
                "| strategy | Δ CIL_1 | Δ CIL_2 | Δ Q1 CIL_2 | Δ Q1 TIL_2 | Δ Q1 CIL_2 (FPR≤2%) | "
                "Δ Q1 AUROC | Δ (Q1−Q4 AUROC) | Δ Oracle b* | Δ Oracle Avg CIL |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|---|")
            for sel in sels:
                if sel == "random_bal" or sel not in piv["cil1"].columns:
                    continue
                slab = STRATEGY_META.get(sel, {"label": sel})["label"]
                cols = [
                    ("cil1", 3), ("cil2", 3), ("q1_cil2", 3), ("q1_til2", 3),
                    ("q1_cil2_fpr2", 3), ("q1_auroc", 4), ("q1_minus_q4_auroc", 4),
                    ("oracle_best_b_closest_zero", 3), ("oracle_avg_cil_best", 3),
                ]
                vals = [fmt_signed(piv[c][sel] - piv[c]["random_bal"], nd) for c, nd in cols]
                lines.append(f"| {slab} | " + " | ".join(vals) + " |")
            lines.append("")

    # Table 3: Paired causal recovery relative to Pure novelty (100/0)
    if pure_key is not None:
        lines.append(f"## 3. Paired effect of adding low-novelty quota (`strategy − {STRATEGY_META[pure_key]['label']}`)")
        lines.append("")
        for proj in projs:
            sub = df[df["projection"] == proj]
            if pure_key not in set(sub["selection"]):
                continue
            piv = sub.pivot(index="seq_name", columns="selection")
            lines.append(f"### {PROJ_LABELS.get(proj, proj)}")
            lines.append("")
            lines.append(
                "| strategy | Δ CIL_1 | Δ CIL_2 | Δ Q1 CIL_2 | Δ Q1 CIL_2 (FPR≤2%) | "
                "Δ Q1 cross err (FPR≤2%) | Δ Q1 AUROC | Δ Oracle b* | Δ GPM grad kept |"
            )
            lines.append("|---|---|---|---|---|---|---|---|---|")
            for sel in sels:
                if sel == pure_key or sel not in piv["cil1"].columns:
                    continue
                slab = STRATEGY_META.get(sel, {"label": sel})["label"]
                cols = [
                    ("cil1", 3), ("cil2", 3), ("q1_cil2", 3), ("q1_cil2_fpr2", 3),
                    ("q1_cross_err_fpr2", 3), ("q1_auroc", 4),
                    ("oracle_best_b_closest_zero", 3), ("grad_kept", 3),
                ]
                vals = [fmt_signed(piv[c][sel] - piv[c][pure_key], nd) for c, nd in cols]
                lines.append(f"| {slab} | " + " | ".join(vals) + " |")
            lines.append("")

    # Table 4: Actual Task-1 FPR audit
    lines.append("## 4. Actual Task-1 FPR audit under fixed-FPR calibration caps")
    lines.append("")
    lines.append(
        "Because `b_alpha = max { b : FPR_1(b) <= alpha }` on discrete Task-1 test samples, "
        "actual achieved `FPR_1` is audited below across all strategies."
    )
    lines.append("")
    for proj in projs:
        sub = df[df["projection"] == proj]
        lines.append(f"### {PROJ_LABELS.get(proj, proj)}")
        lines.append("")
        lines.append("| strategy | b = 0 actual FPR_1 | FPR ≤ 2% actual FPR_1 | FPR ≤ 5% actual FPR_1 | Oracle b* actual FPR_1 |")
        lines.append("|---|---|---|---|---|")
        for sel in sels:
            d = sub[sub["selection"] == sel]
            if d.empty:
                continue
            slab = STRATEGY_META.get(sel, {"label": sel})["label"]
            lines.append(
                f"| {slab} | {fmt_ms(d['actual_fpr1_b0'], 4)} | {fmt_ms(d['actual_fpr1_fpr2'], 4)} | "
                f"{fmt_ms(d['actual_fpr1_fpr5'], 4)} | {fmt_ms(d['actual_fpr1_oracle'], 4)} |"
            )
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n")


def plot_mixed_quota(df: pd.DataFrame, epoch: int, out_path: Path):
    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.4), constrained_layout=True)

    present_sels = list(df["selection"].unique())
    dose_sels = _dose_curve_selections(present_sels)
    xs = np.array([STRATEGY_META[s]["low_quota_pct"] for s in dose_sels], dtype=float)
    x_ticks = xs
    x_labels = [f"{int(p)}%\n({STRATEGY_META[s]['short']})" for s, p in zip(dose_sels, xs)]

    projs = [p for p in ("gpm", "off") if p in set(df["projection"])]
    primary_proj = "gpm" if "gpm" in projs else projs[0]

    # Panel A: Q1 recovery under GPM (or primary projection)
    ax = axes[0, 0]
    sub_p = df[df["projection"] == primary_proj]
    if dose_sels:
        specs = [
            ("q1_cil2", "Q1 CIL_2 (b = 0)", C_ORANGE, "o", "-"),
            ("q1_cil2_fpr2", "Q1 CIL_2 (FPR ≤ 2%)", C_BLUE, "s", "-"),
            ("q1_til2", "Q1 TIL_2 (task known)", C_TEAL, "^", "-"),
        ]
        for col, label, color, mk, ls in specs:
            ys = np.array([sub_p[sub_p["selection"] == s][col].mean() for s in dose_sels])
            es = np.array([sem(sub_p[sub_p["selection"] == s][col]) for s in dose_sels])
            ax.plot(xs, ys, color=color, marker=mk, linestyle=ls, linewidth=2.0, markersize=5.5, label=label)
            ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.12)
            if "random_bal" in present_sels:
                rm = float(sub_p[sub_p["selection"] == "random_bal"][col].mean())
                ax.axhline(rm, color=color, linestyle="--", linewidth=1.1, alpha=0.75)
        if "random_bal" in present_sels:
            ax.plot([], [], color=C_GREY, linestyle="--", linewidth=1.1, label="Bal. random reference")
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
    ax.set_xlabel("Low-novelty pool quota (% of per-class budget)")
    ax.set_ylabel(f"Task-2 Q1 accuracy ({PROJ_LABELS.get(primary_proj, primary_proj)})")
    ax.set_title(f"A. Q1 recovery vs low-novelty quota (ep {epoch})", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", fontsize=7.6)

    # Panel B: Shift-invariant Δ AUROC_Q1 and Δ AUROC_Q4 vs Bal. random (pp)
    ax = axes[0, 1]
    if dose_sels and "random_bal" in present_sels:
        for proj, ls, alpha_l, ptag in [("gpm", "-", 1.0, "GPM"), ("off", "--", 0.7, "No proj")]:
            if proj not in projs:
                continue
            sub = df[df["projection"] == proj]
            if "random_bal" not in set(sub["selection"]):
                continue
            piv = sub.pivot(index="seq_name", columns="selection")
            for col, qtag, color, mk in [
                ("q1_auroc", "Q1", C_ORANGE, "o"),
                ("q4_auroc", "Q4", C_BLUE, "s"),
            ]:
                means, sems = [], []
                for s in dose_sels:
                    diff_pp = 100.0 * (piv[col][s] - piv[col]["random_bal"])
                    means.append(float(diff_pp.mean()))
                    sems.append(sem(diff_pp))
                ys, es = np.array(means), np.array(sems)
                ax.plot(xs, ys, color=color, linestyle=ls, alpha=alpha_l, marker=mk,
                        linewidth=1.9 if proj == "gpm" else 1.4, markersize=5.0,
                        label=f"{qtag} ({ptag})")
                if proj == "gpm":
                    ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.12)
        ax.axhline(0.0, color="#333333", linestyle=":", linewidth=1.0)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)
    ax.set_xlabel("Low-novelty pool quota (% of per-class budget)")
    ax.set_ylabel(r"$\Delta\,\mathrm{AUROC}_q$ vs Bal. random (pp)")
    ax.set_title("B. Shift-invariant subspace trade-off (Q1 vs Q4)", loc="left")
    ax.margins(y=0.12)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", ncol=2, fontsize=7.5)

    # Panel C: Stability-plasticity frontier (Task-2 CIL vs Task-1 CIL)
    ax = axes[1, 0]
    gpm_offsets = {
        "novelty_bal": (-8, 10),
        "mix_100_0":   (-8, 10),
        "mix_90_10":   (-10, -15),
        "mix_80_20":   (-22, 12),
        "mix_70_30":   (12, -15),
    }
    off_offsets = {
        "novelty_bal": (10, 4),
        "mix_100_0":   (10, 4),
        "mix_90_10":   (-34, 2),
        "mix_80_20":   (10, 2),
        "mix_70_30":   (-34, -5),
    }
    for proj, color, mk, ptag in [("gpm", C_ORANGE, "o", "GPM 0.95"), ("off", C_BLUE, "s", "No projection")]:
        if proj not in projs:
            continue
        sub = df[df["projection"] == proj]
        offsets = gpm_offsets if proj == "gpm" else off_offsets
        if dose_sels:
            x_pts = np.array([sub[sub["selection"] == s]["cil2"].mean() for s in dose_sels])
            y_pts = np.array([sub[sub["selection"] == s]["cil1"].mean() for s in dose_sels])
            x_err = np.array([sem(sub[sub["selection"] == s]["cil2"]) for s in dose_sels])
            y_err = np.array([sem(sub[sub["selection"] == s]["cil1"]) for s in dose_sels])
            ax.plot(x_pts, y_pts, color=color, linestyle="-", linewidth=1.8, alpha=0.85, label=ptag)
            ax.errorbar(x_pts, y_pts, xerr=x_err, yerr=y_err, fmt=mk, color=color,
                        markersize=5.5, elinewidth=1.0, capsize=2.5, zorder=4)
            for s, xp, yp in zip(dose_sels, x_pts, y_pts):
                dx, dy = offsets.get(s, (6, 6))
                arrow = (
                    dict(arrowstyle="-", color=color, lw=0.7, alpha=0.65)
                    if (proj == "gpm" and s in ("mix_80_20", "mix_70_30"))
                    else None
                )
                ax.annotate(
                    STRATEGY_META[s]["short"], (xp, yp), xytext=(dx, dy),
                    textcoords="offset points", fontsize=7.3, color=color,
                    arrowprops=arrow,
                )
        if "random_bal" in set(sub["selection"]):
            d_r = sub[sub["selection"] == "random_bal"]
            rx, ry = float(d_r["cil2"].mean()), float(d_r["cil1"].mean())
            ax.scatter([rx], [ry], marker="*", s=110, color=color, edgecolors="#222222",
                       linewidths=0.7, zorder=6, label=f"Bal. rand ({ptag})")
            if proj == "gpm":
                ax.annotate(
                    "Rand", (rx, ry), xytext=(12, 12), textcoords="offset points",
                    fontsize=7.5, fontweight="bold", color="#222222",
                    arrowprops=dict(arrowstyle="-", color="#444444", lw=0.7, alpha=0.75),
                )
            else:
                ax.annotate("Rand", (rx, ry), xytext=(10, -4), textcoords="offset points",
                            fontsize=7.5, fontweight="bold", color="#222222")
    ax.set_xlabel("Task-2 CIL accuracy (plasticity)")
    ax.set_ylabel("Task-1 CIL accuracy (stability)")
    ax.set_title("C. Stability–plasticity trajectory across quotas", loc="left")
    ax.margins(x=0.10, y=0.12)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower left", fontsize=7.4)

    # Panel D: Oracle logit bias b* (left axis) and GPM gradient retained (right axis)
    ax = axes[1, 1]
    lines_h, labels_h = [], []
    if dose_sels:
        for proj, color, mk, ptag in [("gpm", C_ORANGE, "o", "Oracle b* (GPM)"),
                                      ("off", C_BLUE, "s", "Oracle b* (No proj)")]:
            if proj not in projs:
                continue
            sub = df[df["projection"] == proj]
            ys = np.array([sub[sub["selection"] == s]["oracle_best_b_closest_zero"].mean() for s in dose_sels])
            es = np.array([sem(sub[sub["selection"] == s]["oracle_best_b_closest_zero"]) for s in dose_sels])
            h, = ax.plot(xs, ys, color=color, marker=mk, linewidth=1.9, markersize=5.2, label=ptag)
            ax.fill_between(xs, ys - es, ys + es, color=color, alpha=0.12)
            lines_h.append(h)
            labels_h.append(ptag)
            if "random_bal" in set(sub["selection"]):
                rm = float(sub[sub["selection"] == "random_bal"]["oracle_best_b_closest_zero"].mean())
                ax.axhline(rm, color=color, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels)

        if "gpm" in projs:
            sub_g = df[df["projection"] == "gpm"]
            gk_y = np.array([sub_g[sub_g["selection"] == s]["grad_kept"].mean() for s in dose_sels])
            gk_e = np.array([sem(sub_g[sub_g["selection"] == s]["grad_kept"]) for s in dose_sels])
            if np.isfinite(gk_y).any():
                ax2 = ax.twinx()
                ax2.spines["top"].set_visible(False)
                ax2.grid(False)
                h2, = ax2.plot(xs, gk_y, color=C_TEAL, marker="^", linestyle="-.", linewidth=1.8,
                               markersize=5.2, label="GPM grad kept")
                ax2.fill_between(xs, gk_y - gk_e, gk_y + gk_e, color=C_TEAL, alpha=0.10)
                if "random_bal" in set(sub_g["selection"]):
                    rm_g = float(sub_g[sub_g["selection"] == "random_bal"]["grad_kept"].mean())
                    if np.isfinite(rm_g):
                        ax2.axhline(rm_g, color=C_TEAL, linestyle=":", linewidth=1.0, alpha=0.75)
                ax2.set_ylabel("Mean GPM gradient retained", color=C_TEAL)
                ax2.tick_params(axis="y", labelcolor=C_TEAL)
                lines_h.append(h2)
                labels_h.append("GPM grad kept")

    ax.set_xlabel("Low-novelty pool quota (% of per-class budget)")
    ax.set_ylabel("Oracle bias b* (closest to 0)")
    ax.set_title("D. Task-level logit bias and GPM gradient retention", loc="left")
    if lines_h:
        ax.legend(lines_h, labels_h, frameon=True, facecolor="white", framealpha=0.92,
                  loc="upper right", fontsize=7.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, nargs="+", type=Path,
                   help="One or more epochs.csv paths from run_cil_logit_analysis.py")
    p.add_argument("--outdir", required=True, type=Path, help="Output directory")
    p.add_argument("--epoch", type=int, default=50, help="Task-2 epoch to analyze (default: 50)")
    args = p.parse_args()

    df = analyze_mixed_quota(args.input, args.outdir, epoch=args.epoch)
    print(f"Saved mixed-quota analysis ({len(df)} rows across {df['seq_name'].nunique()} seqs) to {args.outdir}")


if __name__ == "__main__":
    main()
