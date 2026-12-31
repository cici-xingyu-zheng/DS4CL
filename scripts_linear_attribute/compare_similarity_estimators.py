#!/usr/bin/env python3
"""
Sensitivity of the (rho_a_hat, rho_b_hat) plane to the feature-similarity estimator.

The paper's rho_a_hat is the mean of the canonical correlations above 0.3. This script
puts the same task pairs, with the same rho_b_hat and the same retention gaps, on four
alternative horizontal coordinates computed from the same spectra (definitions in
src/subspace.py::overlap_estimators, alpha = 0.5), and reports for every paper panel and
every estimator:

    n_pairs              pairs in the panel
    share_G_res_pos      share of pairs whose residual gap is positive
    n_above_line         pairs with rho_b_hat > rho_a_hat / 2
    balanced_accuracy    of "G_res > 0 iff rho_b_hat > rho_a_hat / 2"
    G_res_above/below    mean residual gap on the two sides of that line
    mean, sd             of the estimate
    clipped_at_0/_at_1   share of pairs the estimator clips (Sc and gauss), and
    above_1              share whose rho-scale value exceeds 1 (meancc and S)

The same estimators and the same alpha are used for every dataset. Panels, windows,
the sqrt(2) factor of rho_b_hat and the fixed 3,000-pair AwA2 subsample are those of
plot_new_fig5.py. CIFAR-100 is included when results/reweight/pair_spectra.csv exists
(scripts_linear_cifar/save_pair_spectra.py); it keeps its own rank, 20 in 768
dimensions, while the attribute panels are at --pca-rank in 100 dimensions.

Needs the solve CSVs and their *_spectra.csv in results/attribute/.
Writes results/attribute_tables/estimator_comparison.csv and .md.

Usage:
    python scripts_linear_attribute/compare_similarity_estimators.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd

from src.reweight import U_GRID, window_scalar
from src.subspace import overlap_estimators
from src.panel_common import PAPER_PCA_RANK, spectra_path
from plot_new_fig5 import subsample

ALPHA = 0.5
U_LO, U_HI = 0.4, 0.6
AMBIENT = 100                      # the joint PCA projection of the attribute runs
ESTIMATORS = [("thr", "threshold mean (paper)"), ("meancc_rho", "mean cc / alpha"), ("S_rho", "sqrt(S / alpha)"),
              ("Sc_rho", "sqrt(S_c / alpha)"), ("gauss", "Gaussian inversion")]
G = [f"Grel_u{k:02d}" for k in range(len(U_GRID))]
PANELS = [  # label, dataset key, CSV, reference method, AwA2 subsample
    ("CUB-200, 8 outputs (Fig. 5b)", "cub", "cub200_reweight_k8.csv", "uniform", None),
    ("CUB-200, 15 outputs (Fig. 18a)", "cub", "cub200_reweight_k15.csv", "uniform", None),
    ("AwA2, 8 outputs (Fig. 5c)", "awa2", "awa2_reweight_k8.csv", "uniform", 3000),
    ("AwA2, 85 outputs (Fig. 18b)", "awa2", "awa2_reweight_k85.csv", "uniform", None),
    ("AwA2, hard selection (Fig. 17)", "awa2", "awa2_hardsel_k8.csv", "random", 3000),
]
KEYS = {"cub": ["supergroup_A", "supergroup_B", "attr_group_pair", "partner_idx"], "awa2": ["pair"]}
SPEC_KEYS = {"cub": ["supergroup_A", "supergroup_B"], "awa2": ["pair"]}


def add_estimates(t, ambient):
    cols = [c for c in t.columns if c.startswith("cc")]
    spec = t[cols].to_numpy()
    est = pd.DataFrame([overlap_estimators(c, ambient, ALPHA) for c in spec], index=t.index)
    assert np.max(np.abs(est.thr - t.rho_a)) < 2e-6, "the spectra do not reproduce the rho_a column"
    return pd.concat([t.drop(columns=cols), est], axis=1)


def bal_acc(pred, pos):
    if pos.all() or (~pos).all():
        return np.nan
    return 0.5 * (pred[pos].mean() + (~pred)[~pos].mean())


def rows_for(label, t, gcol="G_res"):
    out = []
    v = t[gcol].to_numpy()
    pos = v > 0
    for e, name in ESTIMATORS:
        pred = (t.rb > t[e] / 2).to_numpy()
        z = {"Sc_rho": t.Sc_z, "gauss": t.gauss_z}.get(e)
        out.append(dict(
            panel=label, estimator=name, n_pairs=len(t), share_G_res_pos=pos.mean(), n_above_line=int(pred.sum()),
            balanced_accuracy=bal_acc(pred, pos),
            G_res_above=v[pred].mean() if pred.any() else np.nan, G_res_below=v[~pred].mean() if (~pred).any() else np.nan,
            mean=t[e].mean(), sd=t[e].std(),
            clipped_at_0=float(np.mean(z < 0)) if z is not None else np.nan,
            clipped_at_1=float(np.mean(z > 1)) if z is not None else np.nan,
            above_1=float(np.mean(t[e] > 1)) if e in ("meancc_rho", "S_rho") else np.nan))
    return out


def attribute_panel(results, key, fn, ref, sub_n, rank):
    path = os.path.join(results, fn)
    d = pd.read_csv(path)
    if rank and not ((d.pca_rank == rank).all() and (d.score_rank == rank).all()):
        sys.exit(f"{path}: solved at rank {sorted(map(int, d.pca_rank.unique()))} / {sorted(map(int, d.score_rank.unique()))}, "
                 f"expected {rank} (--pca-rank)")
    if sub_n:
        d, _ = subsample(d, key, sub_n, 0)
    d["g"] = window_scalar(d[G].to_numpy(), U_LO, U_HI)
    budgets = sorted(d.budget.unique()) if "budget" in d.columns else [None]
    spec = pd.read_csv(spectra_path(path))
    n_cc = sum(c.startswith("cc") for c in spec.columns)
    if rank and n_cc != rank:
        sys.exit(f"{spectra_path(path)}: {n_cc} canonical correlations per pair, expected {rank} (--pca-rank)")
    tables = {}
    for B in budgets:
        db = d if B is None else d[d.budget == B]
        t = db[db.method == ref][KEYS[key] + ["rho_a", "rho_b"]].merge(
            db[db.method == "score_a_norm"][KEYS[key] + ["g"]].rename(columns={"g": "G_res"}), on=KEYS[key])
        t = t.merge(spec, on=SPEC_KEYS[key], how="left")
        assert not t.cc01.isna().any(), "a pair has no spectrum"
        t["rb"] = t.rho_b * np.sqrt(1.0 / ALPHA)            # plot_new_fig5.py --rho-b-alpha 0.5
        tables[B] = add_estimates(t, AMBIENT)
    return tables


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/attribute")
    p.add_argument("--cifar", default="results/reweight/pair_spectra.csv")
    p.add_argument("--tables", default="results/attribute_tables")
    p.add_argument("--pca-rank", type=int, default=PAPER_PCA_RANK,
                   help="stop unless the solves were made at this PCA rank (0 skips the check)")
    a = p.parse_args()
    rows = []
    if os.path.exists(a.cifar):
        t = pd.read_csv(a.cifar)
        t["rb"] = t.rho_b                                    # stored with the sqrt(2) factor
        t = add_estimates(t, 768)
        rows += rows_for("CIFAR-100, reweighting (Fig. 4)", t, "G_res")
        rows += rows_for("CIFAR-100, hard selection B = 0.7 (Fig. 4)", t, "G_res_B0.7")
    for label, key, fn, ref, sub_n in PANELS:
        for B, t in attribute_panel(a.results, key, fn, ref, sub_n, a.pca_rank).items():
            rows += rows_for(label if B is None else label.replace("hard selection", f"hard selection B = {B:g}"), t)
    out = pd.DataFrame(rows)
    os.makedirs(a.tables, exist_ok=True)
    out.to_csv(os.path.join(a.tables, "estimator_comparison.csv"), index=False, float_format="%.6g")

    def cell(v, f):
        return "" if (isinstance(v, float) and np.isnan(v)) else (f % v)
    lines = ["| panel | estimator | pairs | share G_res > 0 | above line | balanced accuracy | G_res above / below | "
             "mean (sd) | clipped at 0 / 1 | above 1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out.itertuples(index=False):
        clip = "" if np.isnan(r.clipped_at_0) else f"{100 * r.clipped_at_0:.1f}% / {100 * r.clipped_at_1:.1f}%"
        lines.append(f"| {r.panel} | {r.estimator} | {r.n_pairs} | {r.share_G_res_pos:.3f} | {r.n_above_line} | "
                     f"{cell(r.balanced_accuracy, '%.3f')} | {cell(r.G_res_above, '%+.4f')} / {cell(r.G_res_below, '%+.4f')} | "
                     f"{r.mean:.3f} ({r.sd:.3f}) | {clip} | {cell(100 * r.above_1, '%.1f%%')} |")
    with open(os.path.join(a.tables, "estimator_comparison.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    pd.set_option("display.width", 250)
    print(out.round(4).to_string(index=False))
    print(f"wrote {os.path.join(a.tables, 'estimator_comparison.csv')} and .md")


if __name__ == "__main__":
    main()
