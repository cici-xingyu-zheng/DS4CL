#!/usr/bin/env python3
"""Generate a four-panel scientific-findings figure for the two-task CIL controls.

Reads `epochs.csv` and `matched_loss.csv` produced by `run_cil_controls.py` and
`plot_cil_controls.py`, and writes a 2x2 summary figure covering:
  A. Matched-loss relative retention gain G_rel (no projection vs GPM 0.95)
     across global, balanced and count-matched controls.
  B. Class-imbalance effect on epoch-50 task-2 CIL accuracy under GPM 0.95.
  C. Inter-task competition under GPM 0.95: paired TIL vs CIL task-2 accuracy
     for balanced random vs balanced novelty.
  D. Gradient-utility quadrant under GPM 0.95: per-sequence change in gradient
     energy retained vs change in task-2 CIL and TIL accuracy (balanced novelty
     minus balanced random).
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
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",
        "figure.dpi": 150,
        "savefig.dpi": 300,
    })


def panel_a_matched_grel(ax, ml: pd.DataFrame, target: float, n_seqs: int):
    """Panel A: matched-loss G_rel for off vs GPM across all three comparisons."""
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

    for j, (proj, label, color, offset) in enumerate([
        ("off", "No projection", C_BLUE, -width / 2),
        ("gpm", "GPM 0.95", C_ORANGE, width / 2),
    ]):
        means, sems, ns, pos_counts = [], [], [], []
        for i, (ctrl, meth, _) in enumerate(specs):
            vals = sub[(sub["projection"] == proj) & (sub["control"] == ctrl) & (sub["method"] == meth)]["grel_pct"].to_numpy()
            means.append(np.mean(vals) if len(vals) else np.nan)
            sems.append(sem(vals))
            ns.append(len(vals))
            pos_counts.append(int(np.sum(vals > 0)))
            jitter = rng.uniform(-width * 0.24, width * 0.24, size=len(vals))
            ax.scatter(
                np.full(len(vals), x[i] + offset) + jitter,
                vals,
                s=14,
                color=color,
                alpha=0.35,
                edgecolors="none",
                zorder=2,
            )

        bars = ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            color=color,
            alpha=0.22,
            edgecolor=color,
            linewidth=1.2,
            label=label,
            zorder=1,
        )
        ax.errorbar(
            x + offset,
            means,
            yerr=sems,
            fmt="none",
            ecolor="#222222",
            elinewidth=1.2,
            capsize=3,
            zorder=4,
        )
        for i, (bar, m, se, n, npos) in enumerate(zip(bars, means, sems, ns, pos_counts)):
            if proj == "off":
                txt = f"+{m:.1f}%\n({npos}/{n})"
                y_pos = m + se + 2.0
            else:
                txt = f"+{m:.1f}%\n({npos}/{n})"
                y_pos = max(m + se, 0.0) + 2.0
                # Keep label above highest gpm scatter point if close
                vals = sub[(sub["projection"] == proj) & (sub["control"] == specs[i][0]) & (sub["method"] == specs[i][1])]["grel_pct"].to_numpy()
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
    ax.set_title(f"A. Matched-loss retention gain (Task-2 MSE = {target:g})", loc="left")
    ax.set_ylim(-8, 62)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    ax.text(
        0.02, 0.96,
        f"n = {n_seqs} sequences (n reached shown)\nGPM Task-1 MSE sits near ep-0 floor (0.00107)",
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

    # Vertical connectors between matched-count pairs for each sequence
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

    # Balanced reference at x = 350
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
    ax.set_title("B. Class imbalance drives task-2 collapse under GPM", loc="left")
    ax.set_xlim(0, 380)
    ax.set_ylim(0.71, 1.015)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="lower right", fontsize=7.7)


def panel_c_til_vs_cil(ax, ep: pd.DataFrame, epoch: int):
    """Panel C: paired TIL vs CIL accuracy for Balanced random vs Balanced novelty under GPM."""
    d = ep[(ep["projection"] == "gpm") & (ep["epoch"] == epoch)]
    piv_til = d.pivot(index="seq_name", columns="selection", values="test_til_current")
    piv_cil = d.pivot(index="seq_name", columns="selection", values="test_cil_current")

    groups = [
        ("Within-task (TIL)", piv_til, 0.0, 0.72),
        ("All-class (CIL)", piv_cil, 1.45, 2.17),
    ]

    for title, piv, x0, x1 in groups:
        y0 = piv["random_bal"].to_numpy()
        y1 = piv["novelty_bal"].to_numpy()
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
    ax.set_ylim(0.77, 1.055)
    ax.set_ylabel(f"Task-2 test accuracy (epoch {epoch})")
    ax.set_title("C. Balanced controls isolate inter-task CIL bias", loc="left")


def panel_d_gradient_quadrant(ax, ep: pd.DataFrame, epoch: int):
    """Panel D: Δ gradient retained vs Δ Task-2 CIL and TIL accuracy (Bal. novelty − Bal. random)."""
    gpm = ep[ep["projection"] == "gpm"]
    gk = gpm[gpm["epoch"] >= 1].groupby(["seq_name", "selection"])["grad_kept"].mean().unstack()
    eE = gpm[gpm["epoch"] == epoch].pivot(index="seq_name", columns="selection")

    dgk_pct = 100.0 * (gk["novelty_bal"] - gk["random_bal"])
    dcil_pct = 100.0 * (eE["test_cil_current"]["novelty_bal"] - eE["test_cil_current"]["random_bal"])
    dtil_pct = 100.0 * (eE["test_til_current"]["novelty_bal"] - eE["test_til_current"]["random_bal"])

    # Lightly shade bottom-right quadrant (+gradient, -accuracy)
    xmin, xmax = -0.15, max(2.15, float(dgk_pct.max()) + 0.15)
    ymin = min(-6.5, float(dcil_pct.min()) - 0.6)
    ymax = max(2.5, float(dtil_pct.max()) + 0.8)
    ax.axvspan(0.0, xmax, ymin=0.0, ymax=(0.0 - ymin) / (ymax - ymin), color=C_ORANGE, alpha=0.06, zorder=0)
    ax.axvline(0.0, color="#333333", linewidth=0.9, linestyle="--", zorder=1)
    ax.axhline(0.0, color="#333333", linewidth=0.9, linestyle="--", zorder=1)

    # Connect each sequence's TIL and CIL deltas vertically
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
    r_cil, _ = pearsonr(dgk_pct, dcil_pct)
    rho_cil, _ = spearmanr(dgk_pct, dcil_pct)
    ax.text(
        0.97, 0.72,
        f"Bal. novelty − Bal. random (GPM)\n"
        f"More gradient, worse CIL: {n_q4}/{len(dgk_pct)} seqs\n"
        f"ΔCIL vs Δgrad: r = {r_cil:+.2f}, ρ = {rho_cil:+.2f}",
        transform=ax.transAxes,
        ha="right", va="top", fontsize=7.8, color="#222222",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_xlabel("Δ Gradient energy retained, epochs 1..50 (pp)")
    ax.set_ylabel(f"Δ Task-2 accuracy, epoch {epoch} (pp)")
    ax.set_title("D. More gradient retained does not aid CIL", loc="left")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, loc="upper right", fontsize=7.9)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--epochs", required=True, type=Path, help="Path to epochs.csv")
    p.add_argument("--matched", required=True, type=Path, help="Path to matched_loss.csv")
    p.add_argument("--output", required=True, type=Path, help="Output PNG/PDF path")
    p.add_argument("--target", type=float, default=0.01, help="Matched Task-2 MSE target for Panel A")
    p.add_argument("--epoch", type=int, default=50, help="Task-2 epoch for Panels B, C, D")
    args = p.parse_args()

    ep = pd.read_csv(args.epochs)
    ml = pd.read_csv(args.matched)
    n_seqs = ep["seq_name"].nunique()

    set_style()
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2), constrained_layout=True)
    panel_a_matched_grel(axes[0, 0], ml, args.target, n_seqs)
    panel_b_imbalance(axes[0, 1], ep, args.epoch)
    panel_c_til_vs_cil(axes[1, 0], ep, args.epoch)
    panel_d_gradient_quadrant(axes[1, 1], ep, args.epoch)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=300)
    plt.close(fig)
    print(f"Saved findings figure to {args.output}")


if __name__ == "__main__":
    main()
