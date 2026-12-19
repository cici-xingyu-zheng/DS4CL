#!/usr/bin/env python3
"""
AwA2 attribute transferability screen.

For each of the 85 predicates, over `--n-splits` random disjoint 25/25 class splits:
  * fit a one-attribute ridge head on each half (batched: one solve per half gives all
    85 head directions) and record the cosine between the two head directions;
  * record the mean within-half target variance (per-image target variance inside a half);
and, once per attribute:
  * the correlation ratio eta^2 of the attribute against class-cluster identity (Ward
    clusters in attribute space) -- how much of it is a taxonomic, cluster-level property.

The head-direction cosine is the per-attribute analogue of rho_b: how much two
independently fitted readouts of the same attribute agree when trained on disjoint
class sets.

Outputs the ranked table (CSV + stdout); --figure PATH also writes a one-panel figure.

Usage:
    python scripts_linear_attribute/screen_awa2_attributes.py --awa-dir data/Animals_with_Attributes2 \
        --model dino_vits16 --output results/attribute/awa2_attr_screen.csv
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.backbone import add_model_args
from src.data_awa2 import (load_class_attributes, load_classes, load_predicates,
                           parse_attribute_groups, class_clusters)
from src.plot_utils import setup_rcparams, savefig_pdf
from src.training import _adaptive_reg
from run_sweep_exp4_cub import compute_global_pca_proj


def ridge_multi(X, Y):
    """W [D, M] = (X^T X + lam I)^-1 X^T Y with the pipeline's adaptive lambda."""
    D = X.shape[1]
    lam = _adaptive_reg(X)
    return torch.linalg.solve(X.T @ X + lam * torch.eye(D), X.T @ Y)


def main():
    p = argparse.ArgumentParser()
    add_model_args(p, dataset="awa2")
    p.add_argument("--awa-dir", default="data/Animals_with_Attributes2")
    p.add_argument("--output", default="results/attribute/awa2_attr_screen.csv")
    p.add_argument("--figure", default=None, help="also write a scatter figure of the screen to this path")
    p.add_argument("--n-splits", type=int, default=20)
    p.add_argument("--proj-dim", type=int, default=100)
    p.add_argument("--n-clusters", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    setup_rcparams()

    cache = torch.load(a.cache or f"cache/dino_awa2_features_{a.model or 'dino_vits16'}.pt",
                       weights_only=False)
    X_all, y_all = cache["train_features"].float(), cache["train_labels"]
    A = load_class_attributes(a.awa_dir)          # [50, 85] in [0, 1]
    names, preds = load_classes(a.awa_dir), load_predicates(a.awa_dir)
    groups = parse_attribute_groups()
    grp_of = {i: g for g, idx in groups.items() for i in idx}
    P = compute_global_pca_proj(X_all, a.proj_dim)
    X = X_all @ P
    T_img = torch.from_numpy(A[y_all.numpy()]).float()          # [N, 85] per-image targets
    print(f"AwA2 screen: {len(X)} train images, D = {X.shape[1]}, {len(preds)} predicates, "
          f"{a.n_splits} random 25/25 class splits", flush=True)

    cos = np.zeros((a.n_splits, 85)); var = np.zeros((a.n_splits, 85))
    rng = np.random.RandomState(a.seed)
    for s in range(a.n_splits):
        perm = rng.permutation(50)
        for half, cls in enumerate((perm[:25], perm[25:])):
            m = torch.isin(y_all, torch.tensor(cls))
            Xi, Yi = X[m], T_img[m]
            W = ridge_multi(Xi, Yi)                              # [D, 85]
            if half == 0:
                WA = W
            else:
                WB = W
            var[s] += Yi.var(0).numpy() / 2
        na, nb = WA.norm(dim=0).numpy(), WB.norm(dim=0).numpy()
        cos[s] = ((WA * WB).sum(0).numpy() / np.maximum(na * nb, 1e-30))

    clusters = class_clusters(A, a.n_clusters)
    eta2 = np.zeros(85)
    for j in range(85):
        v = A[:, j]; tot = v.var()
        between = sum((clusters == c).sum() * (v[clusters == c].mean() - v.mean()) ** 2
                      for c in range(clusters.max() + 1)) / len(v)
        eta2[j] = between / tot if tot > 1e-12 else np.nan

    df = pd.DataFrame(dict(idx=range(85), predicate=preds, group=[grp_of[i] for i in range(85)],
                           transferability=cos.mean(0), transfer_sd=cos.std(0),
                           within_half_var=var.mean(0), cluster_eta2=eta2,
                           class_var=A.var(0))).sort_values("transferability", ascending=False)
    df.to_csv(a.output, index=False)
    pd.set_option("display.width", 200)
    print("\n=== ranked by transferability (mean head-direction cosine over splits) ===")
    print(df[["predicate", "group", "transferability", "transfer_sd", "within_half_var", "cluster_eta2"]]
          .to_string(index=False, float_format=lambda v: f"{v:6.3f}"))
    print("\n=== group means ===")
    print(df.groupby("group").agg(n=("idx", "size"), transferability=("transferability", "mean"),
                                  within_half_var=("within_half_var", "mean"),
                                  cluster_eta2=("cluster_eta2", "mean"))
          .sort_values("transferability", ascending=False).round(3).to_string())
    print(f"\ncorr(transferability, within_half_var) = {df.transferability.corr(df.within_half_var):+.3f}; "
          f"corr(transferability, cluster_eta2) = {df.transferability.corr(df.cluster_eta2):+.3f}")

    if not a.figure:
        return
    # ---- one-panel figure (opt-in, --figure)
    fig, ax = plt.subplots(figsize=(9.5, 6.0))
    gs = sorted(df.group.unique())
    cmap = plt.get_cmap("tab10")
    for i, g in enumerate(gs):
        d = df[df.group == g]
        ax.scatter(d.transferability, d.cluster_eta2, s=40 + 4000 * d.within_half_var,
                   color=cmap(i % 10), alpha=0.75, edgecolor="white", linewidth=0.6, label=f"{g} (n={len(d)})")
    for _, r in pd.concat([df.head(6), df.tail(6)]).iterrows():
        ax.annotate(r.predicate, (r.transferability, r.cluster_eta2), fontsize=7.5,
                    textcoords="offset points", xytext=(5, 4))
    ax.axvline(df.transferability.median(), color="black", ls="--", lw=1, alpha=0.5,
               label=f"median transferability = {df.transferability.median():.2f}")
    ax.set_xlabel("transferability: mean head-direction cosine across disjoint 25/25 class splits", fontsize=11)
    ax.set_ylabel(r"cluster $\eta^2$ (share of the attribute explained by taxonomic cluster)", fontsize=10)
    ax.set_title("AwA2 attribute transferability screen (marker area $\\propto$ within-half target variance)", fontsize=11)
    ax.grid(alpha=0.3, ls="--"); ax.legend(fontsize=7.5, loc="lower left", frameon=True, framealpha=0.9)
    fig.tight_layout(); savefig_pdf(fig, a.figure)


if __name__ == "__main__":
    main()
