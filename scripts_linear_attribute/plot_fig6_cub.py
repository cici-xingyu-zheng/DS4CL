#!/usr/bin/env python3
"""
Generate Figure 6 for the paper: CUB-200 experiment summary.

Layout: 2 × 2 panels.

  (a) DINO embedding similarity vs CUB attribute similarity scatter
      (cross-supergroup pairs only).

  (b-d) Score C (novelty) retention advantage over Random in the
        (rho_a, rho_b) parameter space, one panel per budget.
        Smooth heatmap (no text annotations) matching the theoretical
        prediction: advantage is largest in the catastrophic corner.

Usage:
    python scripts_linear_attribute/plot_fig6_cub.py
    python scripts_linear_attribute/plot_fig6_cub.py --sweep results/exp4_vits16_cub_cross_sweep.csv
    python scripts_linear_attribute/plot_fig6_cub.py --budgets 0.2 0.5 0.7
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from src.data_cub import (
    ALL_SUPERGROUPS,
    SUPERGROUP_TO_SPECIES,
    SPECIES_TO_IDX,
    load_class_attributes,
)
from src.plot_utils import setup_rcparams, savefig_pdf

# =====================================================================
# Config
# =====================================================================

DEFAULT_BUDGETS = [0.5]
N_GRID_BINS = 10
PANEL_SIZE = 3.0


# =====================================================================
# Panel (a): DINO vs attribute similarity scatter (cross-supergroup only)
# =====================================================================

def compute_species_mean_embeddings(features, labels):
    feats_np = features.numpy()
    labels_np = labels.numpy()
    species_ids = sorted(np.unique(labels_np).tolist())
    D = feats_np.shape[1]
    mean_vecs = np.zeros((len(species_ids), D), dtype=np.float32)
    for k, sid in enumerate(species_ids):
        mean_vecs[k] = feats_np[labels_np == sid].mean(axis=0)
    return mean_vecs, species_ids


def pairwise_cosine_sim(vecs):
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    normed = vecs / np.clip(norms, 1e-10, None)
    sim = (normed @ normed.T).astype(np.float32)
    np.fill_diagonal(sim, 1.0)
    return sim


def build_within_mask(species_ids):
    species_to_group = {}
    for group, species_list in SUPERGROUP_TO_SPECIES.items():
        for name in species_list:
            species_to_group[SPECIES_TO_IDX[name]] = group
    N = len(species_ids)
    groups_arr = np.array([species_to_group[sid] for sid in species_ids], dtype=object)
    ii, jj = np.triu_indices(N, k=1)
    return groups_arr[ii] == groups_arr[jj]


def draw_panel_a(ax, cache_path, cub_dir):
    cache = torch.load(cache_path, weights_only=False)
    train_feats = cache["train_features"].float()
    train_labels = cache["train_labels"]

    mean_vecs, species_ids = compute_species_mean_embeddings(train_feats, train_labels)
    embed_sim = pairwise_cosine_sim(mean_vecs)

    attr_matrix = load_class_attributes(cub_dir)
    attr_vecs = attr_matrix[species_ids]
    attr_sim = pairwise_cosine_sim(attr_vecs)

    N = len(species_ids)
    ii, jj = np.triu_indices(N, k=1)
    embed_flat = embed_sim[ii, jj]
    attr_flat = attr_sim[ii, jj]
    within_mask = build_within_mask(species_ids)
    cross = ~within_mask

    r_cross, _ = spearmanr(attr_flat[cross], embed_flat[cross])

    ax.scatter(
        attr_flat[cross], embed_flat[cross],
        s=3, alpha=0.12, color="#4C72B0", linewidths=0,
        rasterized=True,
    )

    m_c, b_c = np.polyfit(attr_flat[cross], embed_flat[cross], 1)
    xs = np.array([attr_flat[cross].min(), attr_flat[cross].max()])
    ax.plot(xs, m_c * xs + b_c, color="#C44E52", lw=1.8, zorder=5,
            label=f"OLS (slope={m_c:.2f})")

    lim_lo = min(attr_flat[cross].min(), embed_flat[cross].min())
    lim_hi = max(attr_flat[cross].max(), embed_flat[cross].max())
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi],
            color="gray", lw=1.0, ls="--", zorder=3, label="y = x")

    ax.text(
        0.03, 0.97, f"Spearman ρ = {r_cross:.3f}",
        transform=ax.transAxes, va="top", ha="left", fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="lightgray", alpha=0.9),
    )

    ax.set_xlabel("Attribute cosine similarity", fontsize=11)
    ax.set_ylabel("DINO embedding cosine similarity", fontsize=11)
    ax.set_title("Attribute–DINO alignment", fontsize=12)
    ax.legend(fontsize=8.5, loc="lower right")


# =====================================================================
# Panels (b-d): Score C retention advantage heatmaps in (rho_a, rho_b)
# =====================================================================

def draw_heatmap_panel(ax, pivot, budget, a_edges, b_edges, vmin, vmax,
                       show_ylabel=False, cmap="YlGnBu", diverging=False, band=None, min_count=0,
                       cell_fontsize=5.5, count_fontsize=5.5, axis_label_fontsize=12,
                       tick_fontsize=None, legend_fontsize=8, cell_fontweight="bold",
                       show_boundary=True, boundary_lw=1.0):
    """Binned mean of pivot["diff"] on the (rho_a, rho_b) grid.

    cmap / diverging are optional (defaults reproduce Fig6): with
    diverging=True the cell-text colour switches to white at both extremes
    instead of only at the high end.
    """
    sub = pivot[np.isclose(pivot["budget"], budget)].dropna(subset=["diff"]).copy()

    sub["a_bin"] = np.digitize(sub["rho_a"], a_edges).clip(1, N_GRID_BINS) - 1
    sub["b_bin"] = np.digitize(sub["rho_b"], b_edges).clip(1, N_GRID_BINS) - 1

    grid = np.full((N_GRID_BINS, N_GRID_BINS), np.nan)
    std_grid = np.full((N_GRID_BINS, N_GRID_BINS), np.nan)
    count_grid = np.zeros((N_GRID_BINS, N_GRID_BINS), dtype=int)
    for (ai, bi), grp in sub.groupby(["a_bin", "b_bin"]):
        count_grid[bi, ai] = len(grp)
        if len(grp) < min_count:                     # under-populated: leave the cell blank
            continue
        grid[bi, ai] = grp["diff"].mean()
        std_grid[bi, ai] = grp["diff"].std()

    im = ax.imshow(
        grid, origin="lower", aspect="auto",
        extent=[a_edges[0], a_edges[-1], b_edges[0], b_edges[-1]],
        cmap=cmap, vmin=vmin, vmax=vmax,
        interpolation="nearest",
    )

    ax.grid(False)

    a_centers = 0.5 * (a_edges[:-1] + a_edges[1:])
    b_centers = 0.5 * (b_edges[:-1] + b_edges[1:])
    for ai in range(N_GRID_BINS):
        for bi in range(N_GRID_BINS):
            if count_grid[bi, ai] == 0:
                continue
            if np.isnan(grid[bi, ai]):               # below the min-count floor: count only, greyed
                ax.text(a_centers[ai], b_centers[bi], f"({count_grid[bi, ai]})",
                        ha="center", va="center", fontsize=count_fontsize, color="0.45")
                continue
            val = grid[bi, ai]
            frac = (val - vmin) / (vmax - vmin) if vmax > vmin else 0.5
            if diverging:
                txt_color = "white" if abs(frac - 0.5) > 0.32 else "black"
            else:
                txt_color = "white" if frac > 0.65 else "black"
            ax.text(
                a_centers[ai], b_centers[bi],
                f"{val:+.3f}",
                ha="center", va="center", fontsize=cell_fontsize,
                color=txt_color, fontweight=cell_fontweight,
            )

    ax.tick_params(which="both", length=0)
    if tick_fontsize:
        ax.tick_params(axis="both", labelsize=tick_fontsize)

    x_line = np.linspace(a_edges[0], a_edges[-1], 50)
    if show_boundary:
        ax.plot(x_line, x_line / 2, color="black", ls="--", lw=boundary_lw, alpha=0.75,
                label=r"$\hat\rho_b = \hat\rho_a / 2$")
    if band:                      # list of (half_width, label): boundary uncertainty band(s)
        for hw, lab in sorted(band, reverse=True):
            ax.fill_between(x_line, x_line / 2 - hw, x_line / 2 + hw, color="black",
                            alpha=0.10, lw=0, label=lab)
    ax.legend(fontsize=legend_fontsize, loc="upper left")

    ax.set_xlabel(r"$\hat\rho_a$", fontsize=axis_label_fontsize)
    if show_ylabel:
        ax.set_ylabel(r"$\hat\rho_b$", fontsize=axis_label_fontsize)
    ax.set_title(f"Budget = {int(budget * 100)}%", fontsize=12)

    return im


# =====================================================================
# Main
# =====================================================================

def parse_args():
    p = argparse.ArgumentParser(description="Generate paper Figure 6 (CUB-200)")
    p.add_argument("--sweep", default="results/exp4_vits16_cub_cross_sweep.csv",
                   help="Exp 4 sweep CSV")
    p.add_argument("--cache", default="cache/dino_cub_features_dino_vits16.pt",
                   help="DINO feature cache for CUB-200")
    p.add_argument("--cub-dir", default="data/CUB_200_2011/CUB_200_2011",
                   help="CUB-200 dataset root")
    p.add_argument("--budgets", nargs="+", type=float, default=DEFAULT_BUDGETS,
                   help=f"Budgets for panels b-d (default: {DEFAULT_BUDGETS})")
    p.add_argument("--band", nargs="+", type=float, default=None,
                   help="boundary uncertainty half-widths, e.g. --band 0.06 0.18 (1-sigma / 95%%)")
    p.add_argument("--output", default="figs_all/cub_hardsel_curves.pdf",
                   help="Output PDF path")
    return p.parse_args()


def main():
    args = parse_args()
    setup_rcparams()

    print(f"Loading sweep CSV: {args.sweep}")
    df = pd.read_csv(args.sweep)
    print(f"  {len(df)} rows, methods={sorted(df['method'].unique())}")

    group_cols = [
        "supergroup_A", "supergroup_B", "attr_group_pair", "partner_idx",
        "rho_a", "rho_b", "method", "budget",
    ]
    agg = df.groupby(group_cols)["retention"].mean().reset_index()
    pivot = agg.pivot_table(
        index=["supergroup_A", "supergroup_B", "attr_group_pair",
               "partner_idx", "rho_a", "rho_b", "budget"],
        columns="method",
        values="retention",
    ).reset_index()

    if "score_c_norm" not in pivot.columns or "random" not in pivot.columns:
        raise ValueError("Need both score_c_norm and random in data")
    pivot["diff"] = pivot["score_c_norm"] - pivot["random"]

    available = sorted(pivot["budget"].unique())
    budget = min(available, key=lambda b: abs(b - args.budgets[0]))

    sub_diffs = pivot[np.isclose(pivot["budget"], budget)]["diff"].dropna()
    vmin = sub_diffs.quantile(0.02)
    vmax = sub_diffs.quantile(0.98)

    a_edges = np.linspace(pivot["rho_a"].min(), pivot["rho_a"].max(), N_GRID_BINS + 1)
    b_edges = np.linspace(pivot["rho_b"].min(), pivot["rho_b"].max(), N_GRID_BINS + 1)

    fig = plt.figure(figsize=(PANEL_SIZE + 1.2, PANEL_SIZE + 0.4))
    gs = GridSpec(1, 1, figure=fig,
                  left=0.12, right=0.82, bottom=0.12, top=0.90)

    ax = fig.add_subplot(gs[0, 0])
    band = None
    if args.band:
        labs = ["boundary $\\pm$%.2f (1$\\sigma$, calibration)" % args.band[0]]
        if len(args.band) > 1:
            labs.append("boundary $\\pm$%.2f (95%%, calibration)" % args.band[1])
        band = list(zip(args.band, labs))
    im = draw_heatmap_panel(
        ax, pivot, budget, a_edges, b_edges, vmin, vmax,
        show_ylabel=True, band=band,
    )
    print(f"  Budget = {budget:g}")

    bbox = ax.get_position()
    pad_v = bbox.height * 0.08
    cbar_ax = fig.add_axes([bbox.x1 + 0.02, bbox.y0 + pad_v,
                            0.02, bbox.height - 2 * pad_v])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Novelty retention gap", fontsize=11, rotation=270, labelpad=15)
    tick_lo = np.ceil(vmin * 10) / 10
    tick_hi = np.floor(vmax * 10) / 10
    cbar.set_ticks(np.arange(tick_lo, tick_hi + 0.05, 0.1))
    cbar.ax.tick_params(labelsize=11)

    savefig_pdf(fig, args.output)
    print(f"\nDone. Figure written to {args.output}")


if __name__ == "__main__":
    main()
