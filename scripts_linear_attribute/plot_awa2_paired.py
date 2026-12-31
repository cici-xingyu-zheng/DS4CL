#!/usr/bin/env python3
"""
Paired output-permutation panel on AwA2: within-case change of the relative retention
gap, fully permuted minus natural task-2 targets, against feature overlap.

Reads, for 8 and 85 outputs:
    results/attribute/awa2_reweight_k<K>.csv            the 5,000-case solve
    results/attribute/awa2_reweight_k<K>_spectra.csv    its canonical correlations
    results/attribute/awa2_paired_k<K>.csv              run_awa2_paired.py on that solve

Feature overlap is S = mean(cc^2), the squared overlap of the two rank-k task subspaces.
Its quartiles are cut on ALL cases of the solve, before the fully permuted ones are
picked, so the bins are those of the whole design. The same cases (class subsets and
sampled images) are used for both output counts.

What to read from it: the output permutation is a paired intervention, so the change
within a case is caused by it. Feature overlap is observed, not set: the quartiles
differ in how the two class subsets were drawn (see the mode table), and cases share
classes. The trend across quartiles is therefore descriptive, and no interval that
treats the cases as independent is drawn.

Writes the figure (PDF) and three small tables:
    awa2_paired_summary.csv   per output count and quartile, for quartiles of S and, as a
                              sensitivity check, of the threshold estimate rho_a_hat
    awa2_paired_modes.csv     the same split by class-sampling mode
    awa2_paired_slopes.csv    least-squares slope of the change on S (per 0.1), pooled,
                              with one intercept per sampling mode, and with the change
                              in rho_b_hat added (post-intervention, descriptive only)

Usage:
    python scripts_linear_attribute/plot_awa2_paired.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.plot_utils import setup_rcparams, savefig_pdf
from src.panel_common import PAPER_PCA_RANK, spectra_path
from plot_new_fig5 import RULE_COLOR

OUTPUTS = (8, 85)
RULES = [("nov", "score_c_norm", "Novelty", "o"), ("res", "score_a_norm", "Residual", "s")]


def load(results, K, rank):
    """One row per fully permuted case: S and threshold quartiles from the whole solve,
    gaps in both conditions and their difference."""
    solve = os.path.join(results, f"awa2_reweight_k{K}.csv")
    u = pd.read_csv(solve, usecols=["pair", "method", "t", "rho_a", "classes", "pca_rank", "score_rank"])
    if rank and not ((u.pca_rank == rank).all() and (u.score_rank == rank).all()):
        sys.exit(f"{solve}: solved at rank {sorted(map(int, u.pca_rank.unique()))} / {sorted(map(int, u.score_rank.unique()))}, "
                 f"expected {rank} (--pca-rank)")
    u = u[u.method == "uniform"].reset_index(drop=True)
    cc = pd.read_csv(spectra_path(solve))
    assert (cc.pair.to_numpy() == u.pair.to_numpy()).all(), "spectra and solve list different cases"
    spec = cc.drop(columns="pair").to_numpy()
    if rank and spec.shape[1] != rank:
        sys.exit(f"{spectra_path(solve)}: {spec.shape[1]} canonical correlations per case, expected {rank} (--pca-rank)")
    thr = np.array([c[c > 0.3].mean() if (c > 0.3).any() else 0.0 for c in spec])
    assert np.max(np.abs(thr - u.rho_a)) < 2e-6, "the spectra do not reproduce rho_a"
    u["S"] = np.mean(spec ** 2, axis=1)
    u["Q"] = pd.qcut(u.S, 4, labels=False) + 1                 # quartiles over ALL cases
    u["Qt"] = pd.qcut(u.rho_a, 4, labels=False) + 1
    d = pd.read_csv(os.path.join(results, f"awa2_paired_k{K}.csv"))
    assert (d.outputs == K).all()
    if rank and not ((d.pca_rank == rank).all() and (d.score_rank == rank).all()):
        sys.exit(f"awa2_paired_k{K}.csv: replayed at another rank than {rank} (--pca-rank)")
    assert set(d.pair) == set(u.pair[u.t == K]), "paired file and solve disagree on the fully permuted cases"
    d = d.merge(u[["pair", "S", "Q", "Qt", "classes"]], on="pair")
    for x in ("res", "nov", "rb"):
        d["delta_" + x] = d[x + "_full"] - d[x + "_natural"]
    d["res_down"] = d.delta_res < 0
    d["nov_up"] = d.delta_nov > 0
    d["res_pos_to_neg"] = (d.res_natural > 0) & (d.res_full < 0)
    d["res_neg_to_pos"] = (d.res_natural < 0) & (d.res_full > 0)
    return d, u


def summary(d, by, label):
    g = d.groupby(["outputs", by])
    t = g[["S", "res_natural", "res_full", "delta_res", "nov_natural", "nov_full", "delta_nov", "rb_natural",
           "rb_full", "delta_rb", "res_down", "nov_up", "res_pos_to_neg", "res_neg_to_pos"]].mean()
    t.insert(0, "n", g.size())
    t.insert(1, "n_class_draws", g.draw_id.nunique())
    t["median_delta_res"] = g.delta_res.median()
    t["median_delta_nov"] = g.delta_nov.median()
    t = t.reset_index().rename(columns={by: "quartile"})
    t.insert(1, "quartiles_of", label)
    return t


def slopes(d):
    """Slope of the change on S, per 0.1 of S, under three sets of controls."""
    rows = []
    for K, z in d.groupby("outputs"):
        m = pd.get_dummies(z["mode"], dtype=float).to_numpy()
        for label, X in (("none (pooled)", np.ones((len(z), 1))), ("sampling mode", m),
                         ("sampling mode + change in rho_b_hat", np.column_stack([m, z.delta_rb]))):
            for outcome in ("delta_res", "delta_nov"):
                b = np.linalg.lstsq(np.column_stack([X, z.S]), z[outcome].to_numpy(), rcond=None)[0][-1]
                rows.append(dict(outputs=K, controls=label, outcome=outcome, slope_per_0p1_S=0.1 * b))
    t = pd.DataFrame(rows)
    pooled = t[t.controls == "none (pooled)"].set_index(["outputs", "outcome"]).slope_per_0p1_S
    t["share_of_pooled"] = [s / pooled[(k, o)] for k, o, s in zip(t.outputs, t.outcome, t.slope_per_0p1_S)]
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/attribute")
    p.add_argument("--tables", default="results/attribute_tables")
    p.add_argument("--output", default="figs_paper/fig_awa2_paired_permutation.pdf")
    p.add_argument("--pca-rank", type=int, default=PAPER_PCA_RANK,
                   help="stop unless solves and replays were made at this PCA rank (0 skips the check)")
    a = p.parse_args()
    setup_rcparams()

    parts, designs = [], {}
    for K in OUTPUTS:
        d, u = load(a.results, K, a.pca_rank)
        parts.append(d)
        designs[K] = u
    assert np.allclose(designs[8].S, designs[85].S, atol=1e-6) and (designs[8].classes == designs[85].classes).all(), \
        "the two output panels are not the same cases"
    d = pd.concat(parts, ignore_index=True)
    assert (d[d.outputs == 8].pair.to_numpy() == d[d.outputs == 85].pair.to_numpy()).all()

    one = d[d.outputs == OUTPUTS[0]]
    print(f"{len(one)} fully permuted cases of {len(designs[8])}, from {one.draw_id.nunique()} class-subset draws; "
          f"the same cases for {OUTPUTS[0]} and {OUTPUTS[1]} outputs")
    print("cases per quartile of S (cut on all cases):", one.groupby("Q").size().tolist(),
          "| of the threshold estimate:", one.groupby("Qt").size().tolist())
    print(f"largest |full replay - source solve|: {d.max_check_error.max():.1e}")

    os.makedirs(a.tables, exist_ok=True)
    summ = pd.concat([summary(d, "Q", "S"), summary(d, "Qt", "threshold estimate")], ignore_index=True)
    summ.to_csv(os.path.join(a.tables, "awa2_paired_summary.csv"), index=False, float_format="%.6g")
    modes = d.groupby(["outputs", "mode", "Q"]).agg(n=("S", "size"), S=("S", "mean"), delta_res=("delta_res", "mean"),
                                                    delta_nov=("delta_nov", "mean"), delta_rb=("delta_rb", "mean")).reset_index()
    modes.to_csv(os.path.join(a.tables, "awa2_paired_modes.csv"), index=False, float_format="%.6g")
    sl = slopes(d)
    sl.to_csv(os.path.join(a.tables, "awa2_paired_slopes.csv"), index=False, float_format="%.6g")

    pd.set_option("display.width", 220)
    for lab in ("S", "threshold estimate"):
        print(f"\nmean within-case change, fully permuted minus natural, by quartile of {lab}:")
        print(summ[summ.quartiles_of == lab][["outputs", "quartile", "n", "delta_res", "delta_nov", "delta_rb",
                                               "res_down", "res_pos_to_neg"]].round(5).to_string(index=False))
    print("\nclass-sampling mode by quartile of S (cases):")
    print(one.pivot_table(index="mode", columns="Q", values="S", aggfunc="size", fill_value=0).to_string())
    print("\nslope of the change on S (per 0.1), and its share of the pooled slope:")
    print(sl.round(5).to_string(index=False))

    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    st = summ[summ.quartiles_of == "S"]
    for ax, K in zip(axs, OUTPUTS):
        z = st[st.outputs == K]
        for tag, key, lab, mk in RULES:
            ax.plot(z.quartile, z["delta_" + tag], marker=mk, ms=6, lw=1.8, color=RULE_COLOR[key], label=lab)
        ax.axhline(0, color="black", lw=0.9, zorder=2)
        ax.set_xticks(z.quartile)
        ax.set_xticklabels([f"Q{q}\nn = {n}" for q, n in zip(z.quartile, z.n)])
        ax.set_xlim(0.6, 4.4)
        ax.set_title(f"{K} outputs", fontsize=11)
        ax.set_xlabel(r"feature overlap $S$, lowest to highest quartile")
    axs[0].set_ylabel(r"change in $G_{\mathrm{rel}}$" + "\n(fully permuted $-$ natural targets)")
    axs[1].legend(loc="lower left")
    fig.tight_layout()
    savefig_pdf(fig, a.output)


if __name__ == "__main__":
    main()
