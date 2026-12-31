#!/usr/bin/env python3
"""Generate a four-panel scientific-findings figure for the two-task CIL controls.

Reads `epochs.csv` and `matched_loss.csv` produced by `run_cil_controls.py` and
`plot_cil_controls.py`, and writes a 2x2 summary figure covering:
  A. Paired matched-loss relative retention gain G_rel (no projection vs GPM
     0.95) across global, balanced and count-matched controls, restricted to
     sequences reaching the target under both projection settings.
  B. Class-imbalance effect on task-2 CIL accuracy under GPM 0.95.
  C. Inter-task competition under GPM 0.95: paired TIL vs CIL task-2 accuracy
     for balanced random vs balanced novelty.
  D. Gradient-utility quadrant under GPM 0.95: per-sequence change in gradient
     energy retained (epochs 1..E) vs change in task-2 CIL and TIL accuracy at
     epoch E (balanced novelty minus balanced random).
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt


C_BLUE = "#0072B2"      # Novelty / primary
C_ORANGE = "#D55E00"    # GPM / Count-matched random
C_GREY = "#666666"      # Random / reference
C_TEAL = "#009E73"      # TIL contrast


def sem(values) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.std(arr, ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0


def set_style():
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def panel_a_matched_grel(ax, ml: pd.DataFrame, target: float, ep0_mse1: float, n_seqs: int):
    """Panel A: paired matched-loss G_rel for off vs GPM across all three comparisons."""
    sub = ml[np.isclose(ml["mse_current"], target)].copy()
    sub["grel_pct"] = 100.0 * sub["gain"] / sub["control_mse_task1"]

    specs = [
        ("random", "novelty", "Novelty\nvs Random"),
        ("random_bal", "novelty_bal", "Bal. novelty\nvs Bal. random"),
        ("random_matched", "novelty", "Novelty vs\nCount-matched"),
    ]
    x = np.arange(len(specs))
    width = 0.34
    rng = np.random.default_rng(0)

    # Strictly pair sequences that reach the target under BOTH off and gpm.
    paired_vals = {"off": [], "gpm": []}
    for ctrl, meth, _ in specs:
        d = sub[(sub["control"] == ctrl) & (sub["method"] == meth)]
        wide = d.pivot(index="seq_name", columns="projection", values="grel_pct")
        wide = wide.reindex(columns=["off", "gpm"]).dropna()
        paired_vals["off"].append(wide["off"].to_numpy())
        paired_vals["gpm"].append(wide["gpm"].to_numpy())

    all_y = [v for proj in ("off", "gpm") for arr in paired_vals[proj] for v in arr]
    ymax = max(58.0, float(np.max(all_y)) + 12.0) if all_y else 20.0
    ymin = min(-8.0, float(np.min(all_y)) - 4.0) if all_y else -8.0

    for proj, label, color, offset in [
        ("off", "No projection", C_BLUE, -width / 2),
        ("gpm", "GPM 0.95", C_ORANGE, width / 2),
    ]:
        means, sems, ns, pos_counts = [], [], [], []
        for i, vals in enumerate(paired_vals[proj]):
            n = len(vals)
            ns.append(n)
            if n == 0:
                means.append(np.nan)
                sems.append(np.nan)
                pos_counts.append(0)
                continue
            means.append(float(np.mean(vals)))
            sems.append(sem(vals))
            pos_counts.append(int(np.sum(vals > 0)))
            jitter = rng.uniform(-width * 0.24, width * 0.24, size=n)
            ax.scatter(
                np.full(n, x[i] + offset) + jitter,
                vals,
                s=14,
                color=color,
                alpha=0.35,
                edgecolors="none",
                zorder=2,
            )

        plot_means = [0.0 if np.isnan(m) else m for m in means]
        ax.bar(
            x + offset,
            plot_means,
            width=width * 0.92,
            color=color,
            alpha=0.22,
            edgecolor=color,
            linewidth=1.2,
            label=label,
            zorder=1,
        )
        valid_idx = [i for i, n in enumerate(ns) if n > 0]
        if valid_idx:
            ax.errorbar(
                x[valid_idx] + offset,
                [means[i] for i in valid_idx],
                yerr=[sems[i] for i in valid_idx],
                fmt="none",
                ecolor="#222222",
                elinewidth=1.2,
                capsize=3,
                zorder=4,
            )

        for i, (m, se, n, npos) in enumerate(zip(means, sems, ns, pos_counts)):
            if n == 0:
                ax.text(
                    x[i] + offset, 1.5, "n = 0",
                    ha="center", va="bottom", fontsize=7.5, color="#666666",
                )
                continue
            txt = f"{m:+.1f}%\n({npos}/{n})"
            y_pos = max(m + se, 0.0) + 2.0
            if proj == "gpm":
                vals = paired_vals[proj][i]
                y_pos = max(y_pos, float(np.percentile(vals, 85)) + 1.8)
            ax.text(
                x[i] + offset,
                y_pos,
                txt,
                ha="center",
                va="bottom",
                fontsize=7.6,
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.75),
                zorder=5,
            )

    ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--", zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels([s[2] for s in specs])
    ax.set_ylabel(r"Relative retention gain $G_{\mathrm{rel}}$ (%)")
    ax.set_title(f"A. Paired matched-loss retention gain (Task-2 MSE = {target:g})", loc="left")
    ax.set_ylim(ymin, ymax)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right")
    ax.text(
        0.02, 0.96,
        f"Paired sequences reaching target (out of {n_seqs})\n"
        f"GPM Task-1 MSE sits near ep-0 floor ({ep0_mse1:.5f})",
        transform=ax.transAxes,
        va="top", ha="left", fontsize=7.5, color="#444444",
    )


def panel_b_imbalance(ax, ep: pd.DataFrame, epoch: int):
    """Panel B: smallest class size vs Task-2 CIL accuracy under GPM."""
    d = ep[(ep["projection"] == "gpm") & (ep["epoch"] == epoch)].copy()
    d["min_class"] = d["class_counts"].apply(lambda s: min(json.loads(s)))

    nov = d[d["selection"] == "novelty"].set_index("seq_name")
    mat = d[d["selection"] == "random_matched"].set_index("seq_name")
    rbal = d[d["selection"] == "random_bal"]["test_cil_current"]
    nbal = d[d["selection"] == "novelty_bal"]["test_cil_current"]

    for seq in nov.index:
        x_val = nov.loc[seq, "min_class"]
        ax.plot(
            [x_val, x_val],
            [nov.loc[seq, "test_cil_current"], mat.loc[seq, "test_cil_current"]],
            color="#bbbbbb",
            linewidth=0.8,
            zorder=1,
        )

    ax.scatter(
        mat["min_class"], mat["test_cil_current"],
        s=30, marker="s", color=C_ORANGE, alpha=0.8, edgecolors="white", linewidth=0.4,
        label="Count-matched random + GPM", zorder=3,
    )
    ax.scatter(
        nov["min_class"], nov["test_cil_current"],
        s=32, marker="o", color=C_BLUE, alpha=0.85, edgecolors="white", linewidth=0.4,
        label="Novelty + GPM", zorder=4,
    )

    ax.axvline(350, color="#999999", linestyle=":", linewidth=1.0, zorder=0)
    ax.errorbar(
        345, rbal.mean(), yerr=sem(rbal),
        fmt="D", markersize=6.5, color=C_GREY, ecolor=C_GREY, capsize=3,
        markeredgecolor="white", markeredgewidth=0.6,
        label=f"Balanced random + GPM ({rbal.mean():.3f})", zorder=5,
    )
    ax.errorbar(
        355, nbal.mean(), yerr=sem(nbal),
        fmt="D", markersize=6.5, color=C_BLUE, ecolor=C_BLUE, capsize=3,
        markerfacecolor="white", markeredgewidth=1.4,
        label=f"Balanced novelty + GPM ({nbal.mean():.3f})", zorder=5,
    )

    if len(nov) > 2 and nov["min_class"].nunique() > 1:
        r_nov, _ = pearsonr(nov["min_class"], nov["test_cil_current"])
        rho_nov, _ = spearmanr(nov["min_class"], nov["test_cil_current"])
        r_mat, _ = pearsonr(mat["min_class"], mat["test_cil_current"])
        rho_mat, _ = spearmanr(mat["min_class"], mat["test_cil_current"])
        ax.text(
            0.98, 0.34,
            f"Novelty: r = {r_nov:+.2f}, ρ = {rho_nov:+.2f}\n"
            f"Count-matched: r = {r_mat:+.2f}, ρ = {rho_mat:+.2f}",
            transform=ax.transAxes,
            ha="right", va="bottom", fontsize=7.8, color="#222222",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
        )

    ax.set_xlabel("Smallest class count in task-2 subset (out of 500)")
    ax.set_ylabel(f"Task-2 CIL test accuracy (epoch {epoch})")
    ax.set_title("B. Class imbalance contributes to impaired new-task learning", loc="left")
    ax.set_xlim(0, 380)
    ymin = min(0.71, float(min(nov["test_cil_current"].min(), mat["test_cil_current"].min())) - 0.03)
    ax.set_ylim(ymin, 1.015)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", fontsize=7.6)


def panel_c_til_vs_cil(ax, ep: pd.DataFrame, epoch: int):
    """Panel C: paired TIL vs CIL accuracy for Balanced random vs Balanced novelty under GPM."""
    d = ep[(ep["projection"] == "gpm") & (ep["epoch"] == epoch)]
    piv_til = d.pivot(index="seq_name", columns="selection", values="test_til_current")
    piv_cil = d.pivot(index="seq_name", columns="selection", values="test_cil_current")

    groups = [
        ("Within-task (TIL)", piv_til, 0.0, 0.72),
        ("All-class (CIL)", piv_cil, 1.45, 2.17),
    ]

    all_vals = []
    for title, piv, x0, x1 in groups:
        y0 = piv["random_bal"].to_numpy()
        y1 = piv["novelty_bal"].to_numpy()
        all_vals.extend(y0)
        all_vals.extend(y1)
        diff = y1 - y0
        n_down = int(np.sum(diff < -1e-12))
        n_tot = len(diff)

        for a, b in zip(y0, y1):
            c_line = C_ORANGE if (b < a - 1e-12) else C_BLUE
            ax.plot([x0, x1], [a, b], color=c_line, alpha=0.22, linewidth=0.9, zorder=1)
        ax.scatter(np.full(n_tot, x0), y0, s=16, color=C_GREY, alpha=0.45, edgecolors="none", zorder=2)
        ax.scatter(np.full(n_tot, x1), y1, s=16, color=C_BLUE, alpha=0.45, edgecolors="none", zorder=2)

        m0, se0 = np.mean(y0), sem(y0)
        m1, se1 = np.mean(y1), sem(y1)
        ax.plot([x0, x1], [m0, m1], color="#111111", linewidth=2.2, zorder=4)
        ax.errorbar(x0, m0, yerr=se0, fmt="o", markersize=6.5, color=C_GREY, ecolor="#111111",
                    markeredgecolor="white", markeredgewidth=0.6, capsize=3, zorder=5)
        ax.errorbar(x1, m1, yerr=se1, fmt="o", markersize=6.5, color=C_BLUE, ecolor="#111111",
                    markeredgecolor="white", markeredgewidth=0.6, capsize=3, zorder=5)

        mid = 0.5 * (x0 + x1)
        ax.text(
            mid, 1.008,
            f"{title}\n{m0:.3f} → {m1:.3f} (Δ = {np.mean(diff):+.3f}, {n_down}/{n_tot}↓)",
            ha="center", va="bottom", fontsize=7.9, color="#222222",
        )

    ax.set_xticks([0.0, 0.72, 1.45, 2.17])
    ax.set_xticklabels(["Bal.\nrandom", "Bal.\nnovelty", "Bal.\nrandom", "Bal.\nnovelty"])
    ax.set_xlim(-0.32, 2.49)
    ymin = min(0.77, float(np.min(all_vals)) - 0.025)
    ax.set_ylim(ymin, 1.055)
    ax.set_ylabel(f"Task-2 test accuracy (epoch {epoch})")
    ax.set_title("C. Balanced controls isolate inter-task CIL bias", loc="left")


def panel_d_gradient_quadrant(ax, ep: pd.DataFrame, epoch: int):
    """Panel D: Δ gradient retained (epochs 1..E) vs Δ Task-2 CIL and TIL accuracy at epoch E."""
    gpm = ep[ep["projection"] == "gpm"]
    gk = gpm[(gpm["epoch"] >= 1) & (gpm["epoch"] <= epoch)].groupby(["seq_name", "selection"])["grad_kept"].mean().unstack()
    eE = gpm[gpm["epoch"] == epoch].pivot(index="seq_name", columns="selection")

    dgk_pct = 100.0 * (gk["novelty_bal"] - gk["random_bal"])
    dcil_pct = 100.0 * (eE["test_cil_current"]["novelty_bal"] - eE["test_cil_current"]["random_bal"])
    dtil_pct = 100.0 * (eE["test_til_current"]["novelty_bal"] - eE["test_til_current"]["random_bal"])

    xmin = min(-0.15, float(dgk_pct.min()) - 0.15)
    xmax = max(2.15, float(dgk_pct.max()) + 0.15)
    ymin = min(-6.5, float(dcil_pct.min()) - 0.6)
    ymax = max(2.5, float(max(dtil_pct.max(), dcil_pct.max())) + 0.8)
    ax.axvspan(0.0, xmax, ymin=0.0, ymax=(0.0 - ymin) / (ymax - ymin), color=C_ORANGE, alpha=0.06, zorder=0)
    ax.axvline(0.0, color="#333333", linewidth=0.9, linestyle="--", zorder=1)
    ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--", zorder=1)

    for x_v, y_c, y_t in zip(dgk_pct, dcil_pct, dtil_pct):
        ax.plot([x_v, x_v], [y_c, y_t], color="#cccccc", linewidth=0.7, zorder=1)

    ax.scatter(
        dgk_pct, dtil_pct,
        s=28, marker="^", facecolors="white", edgecolors=C_TEAL, linewidth=1.1,
        label=f"Δ TIL (mean {dtil_pct.mean():+.2f} pp)", zorder=3,
    )
    ax.scatter(
        dgk_pct, dcil_pct,
        s=32, marker="o", color=C_BLUE, alpha=0.85, edgecolors="white", linewidth=0.4,
        label=f"Δ CIL (mean {dcil_pct.mean():+.2f} pp)", zorder=4,
    )

    n_q4 = int(((dgk_pct > 0) & (dcil_pct < 0)).sum())
    stats_lines = [
        "Bal. novelty − Bal. random (GPM)",
        f"More gradient, worse CIL: {n_q4}/{len(dgk_pct)} seqs",
    ]
    if len(dgk_pct) > 2 and dgk_pct.nunique() > 1:
        r_cil, _ = pearsonr(dgk_pct, dcil_pct)
        rho_cil, _ = spearmanr(dgk_pct, dcil_pct)
        stats_lines.append(f"ΔCIL vs Δgrad: r = {r_cil:+.2f}, ρ = {rho_cil:+.2f}")
    ax.text(
        0.97, 0.72,
        "\n".join(stats_lines),
        transform=ax.transAxes,
        ha="right", va="top", fontsize=7.8, color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel(f"Δ Gradient energy retained, epochs 1..{epoch} (pp)")
    ax.set_ylabel(f"Δ Task-2 accuracy, epoch {epoch} (pp)")
    ax.set_title("D. Higher gradient retention does not guarantee better learning", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.8)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--epochs", required=True, type=Path, help="Path to epochs.csv")
    p.add_argument("--matched", required=True, type=Path, help="Path to matched_loss.csv")
    p.add_argument("--output", required=True, type=Path, help="Output PNG/PDF path")
    p.add_argument("--target", type=float, default=0.02, help="Matched Task-2 MSE target for Panel A")
    p.add_argument("--epoch", type=int, default=50, help="Task-2 epoch for Panels B, C, D")
    args = p.parse_args()

    ep = pd.read_csv(args.epochs)
    ml = pd.read_csv(args.matched)
    if args.epoch not in set(ep["epoch"]) or args.epoch < 1:
        p.error(f"--epoch {args.epoch} must be a trained epoch present in {args.epochs}")
    n_seqs = ep["seq_name"].nunique()
    ep0_mse1 = float(ep[ep["epoch"] == 0].groupby("seq_name")["mse_task1"].first().mean())

    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)
    panel_a_matched_grel(axes[0, 0], ml, args.target, ep0_mse1, n_seqs)
    panel_b_imbalance(axes[0, 1], ep, args.epoch)
    panel_c_til_vs_cil(axes[1, 0], ep, args.epoch)
    panel_d_gradient_quadrant(axes[1, 1], ep, args.epoch)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)
    print(f"Saved findings figure to {args.output}")


if __name__ == "__main__":
    main()
