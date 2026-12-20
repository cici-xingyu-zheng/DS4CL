#!/usr/bin/env python3
"""
Distribution of the estimated (rho_a, rho_b) over the 50 random CIFAR-100
pairs of the paper sweep (results/reweight/lambda_sweep.csv).

Joint panel: 2-D histogram on a square panel, rho_a over [0, 1] and rho_b over
[-0.6, 1], split into --n-cells (default 8) cells per axis so the cells are
visually square; colour = pairs per cell. rho_b = 0 is marked. Marginal histograms of rho_a and rho_b (same bins) on the top and
right edges.

Output: fig10_rho_density.{pdf,png} in figs_paper/ and figs_all/  (Fig. 10)

Usage:
    python scripts_linear_cifar/plot_rho_density.py
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator

from src.plot_utils import setup_rcparams
from reweight_common import save_both

CSV = "results/reweight/lambda_sweep.csv"
COLOR = "#0072B2"
A_RANGE = (0.0, 1.0)
B_RANGE = (-0.6, 1.0)
FS = 16


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=CSV)
    ap.add_argument("--stem", default="fig10_rho_density")
    ap.add_argument("--n-cells", type=int, default=8,
                    help="cells per axis (8 keeps rho_b = 0 on a cell edge)")
    a = ap.parse_args()
    setup_rcparams()
    plt.rcParams.update({"font.size": FS, "axes.labelsize": FS + 2,
                         "xtick.labelsize": FS, "ytick.labelsize": FS})

    df = (pd.read_csv(a.csv, usecols=["pair_name", "rho_a", "rho_b"])
          .groupby("pair_name").first())
    ra, rb = df.rho_a.values, df.rho_b.values
    n_benign = int((rb >= ra / 2).sum())
    print(f"{len(df)} pairs")
    print(f"  rho_a: {ra.min():.3f} .. {ra.max():.3f}   mean {ra.mean():.3f}  sd {ra.std():.3f}")
    print(f"  rho_b: {rb.min():.3f} .. {rb.max():.3f}   mean {rb.mean():.3f}  sd {rb.std():.3f}")
    print(f"  benign (rho_b >= rho_a/2): {n_benign} of {len(df)}")

    # n x n cells on a square panel: each cell is visually square, though its
    # data size is (A span / n) x (B span / n)
    xe = np.linspace(*A_RANGE, a.n_cells + 1)
    ye = np.linspace(*B_RANGE, a.n_cells + 1)
    H, _, _ = np.histogram2d(ra, rb, bins=[xe, ye])
    H = np.ma.masked_equal(H.T, 0)

    # fixed layout in inches so the joint panel is exactly square
    side, marg, pad, cb, L, B = 5.0, 1.2, 0.1, 0.15, 0.8, 0.7
    fw, fh = L + side + pad + marg + 0.25 + cb + 0.8, B + side + pad + marg + 0.45
    fig = plt.figure(figsize=(fw, fh))
    rect = lambda x, y, w, h: [x / fw, y / fh, w / fw, h / fh]
    ax = fig.add_axes(rect(L, B, side, side))
    axx = fig.add_axes(rect(L, B + side + pad, side, marg), sharex=ax)
    axy = fig.add_axes(rect(L + side + pad, B, marg, side), sharey=ax)
    cax = fig.add_axes(rect(L + side + pad + marg + 0.25, B, cb, side))

    # Blues from 0.25 up, so a 1-pair cell still stands out from the grey background
    cmap = ListedColormap(plt.get_cmap("Blues")(np.linspace(0.25, 1.0, 256)))
    im = ax.pcolormesh(xe, ye, H, cmap=cmap, vmin=0, vmax=H.max(),
                       edgecolors="white", linewidth=0.8)
    ax.axhline(0, color="0.3", lw=1.2)
    ax.set_xlim(xe[0], xe[-1]); ax.set_ylim(ye[0], ye[-1])
    ax.set_xlabel(r"$\hat\rho_a$  (input similarity)")
    ax.set_ylabel(r"$\hat\rho_b$  (output similarity)")
    ax.grid(False)
    ax.tick_params(axis="x", pad=8)   # keep 0.0 clear of the -0.6 label at the corner
    fig.colorbar(im, cax=cax, label="pairs")

    axx.hist(ra, bins=xe, color=COLOR, alpha=0.8, edgecolor="white", linewidth=0.5)
    axy.hist(rb, bins=ye, color=COLOR, alpha=0.8, edgecolor="white", linewidth=0.5,
             orientation="horizontal")
    axy.axhline(0, color="0.3", lw=1.0)
    axx.set_ylabel("pairs"); axy.set_xlabel("pairs")
    axx.tick_params(labelbottom=False)
    axy.tick_params(labelleft=False)
    axx.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    axy.xaxis.set_major_locator(MaxNLocator(4, integer=True))
    # drop the 0 count ticks so they do not collide with the joint panel's labels
    axx.set_yticks([t for t in axx.get_yticks() if t > 0 and t <= axx.get_ylim()[1]])
    axy.set_xticks([t for t in axy.get_xticks() if t > 0 and t <= axy.get_xlim()[1]])

    axx.set_title(f"Estimated $(\\hat\\rho_a, \\hat\\rho_b)$, {len(df)} random CIFAR-100 pairs",
                  fontsize=FS + 1)
    save_both(fig, a.stem)


if __name__ == "__main__":
    main()
