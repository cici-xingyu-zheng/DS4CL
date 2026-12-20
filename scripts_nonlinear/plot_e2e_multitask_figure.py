#!/usr/bin/env python3
"""
Paper figure for the end-to-end multi-task sweep, drawn in one piece:

  (a) task-1 test accuracy relative to random selection      } top row,
  (b) average past-task accuracy relative to random selection } against the
                                                               number of tasks
                                                               learned
  (c) test accuracy against global epoch over the whole sequence, with the
      task switches marked (bottom row, full width)

Panels (a) and (b) are those of plot_e2e_multitask.py and panel (c) is the
figure of plot_e2e_multitask_epochs.py; see those scripts for what each shows.
Reads the main CSV(s) of run_e2e_multitask.py and the ``{stem}_epoch.csv``
next to each. With ``--metric loss``, panels (a) and (b) show the test loss
instead of the accuracy, read from the ``{stem}_loss.csv`` of
analyze_e2e_multitask_loss.py, as the gap random minus method, so that a
positive gap means better retention as it does for accuracy; panel (c) stays
in accuracy, since the test loss is not recorded per epoch. Text sizes of all
panels are set here.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_cifar_mlp import pick_font
from plot_e2e_multitask import VARIANTS, draw_gap_panel, load_stages
from plot_e2e_multitask_epochs import draw_epochs, load_epochs

FIGSIZE = (10.4, 8.4)      # inches
HEIGHT_RATIOS = (1.0, 1.1) # top row : bottom row
WSPACE = 0.09              # gap between (a) and (b), as a fraction of panel width
TITLE_SIZE = 14            # panel titles and the "Task k" labels of (c)
LABEL_SIZE = 13
TICK_SIZE = 12
LEGEND_SIZE = 11.5
TAG_SIZE = 16
EPOCH_YMIN = 0.5           # lower y limit of (c): leaves room for its legend


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, nargs="+",
                   help="Main CSV(s) of run_e2e_multitask.py")
    p.add_argument("--variant", choices=list(VARIANTS), default="norm")
    p.add_argument("--metric", choices=["acc", "loss"], default="acc",
                   help="quantity in panels (a) and (b); 'loss' needs {stem}_loss.csv")
    p.add_argument("--output", default=None,
                   help="file to write; default figs_paper/fig16_e2e_multitask, as pdf and png")
    args = p.parse_args()

    main_csvs = [Path(f) for f in args.input]
    if args.metric == "loss":
        wide, methods, keys, n_seq = load_stages(
            [f.with_name(f.stem + "_loss.csv") for f in main_csvs], args.variant, "test_mse")
    else:
        wide, methods, keys, n_seq = load_stages(main_csvs, args.variant)
    ep, ep_methods, ep_keys = load_epochs(
        [f.with_name(f.stem + "_epoch.csv") for f in main_csvs], args.variant)

    plt.style.use("seaborn-v0_8-darkgrid")
    plt.rcParams["font.family"] = pick_font()
    fig = plt.figure(figsize=FIGSIZE, constrained_layout=True)
    fig.get_layout_engine().set(wspace=WSPACE)
    gs = fig.add_gridspec(2, 2, height_ratios=HEIGHT_RATIOS)
    ax_a, ax_b = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    draw_gap_panel(ax_a, wide, methods, keys, "task1", args.metric)
    draw_gap_panel(ax_b, wide, methods, keys, "past", args.metric)
    draw_epochs(ax_c, ep, ep_methods, ep_keys)
    ax_a.get_legend().remove()            # same two rules as in (b)
    ax_c.set_ylim(bottom=EPOCH_YMIN)

    for ax in (ax_a, ax_b, ax_c):   # one set of text sizes for the whole figure
        ax.title.set_fontsize(TITLE_SIZE)
        ax.xaxis.label.set_fontsize(LABEL_SIZE)
        ax.yaxis.label.set_fontsize(LABEL_SIZE)
        ax.tick_params(labelsize=TICK_SIZE)
        if ax.get_legend() is not None:
            for text in ax.get_legend().get_texts():
                text.set_fontsize(LEGEND_SIZE)
    for text in ax_c.texts:               # the "Task k" labels above (c)
        text.set_fontsize(TITLE_SIZE)

    # Panel labels: left edge on the left edge of the panel's y-axis label,
    # just above the axes. The y labels of (a) and (c) are put on one vertical
    # line first, so their panel labels line up as well, and the layout is
    # fixed before the labels are placed so the positions hold.
    fig.align_ylabels([ax_a, ax_c])
    fig.canvas.draw()
    fig.set_layout_engine(None)
    to_fig = fig.transFigure.inverted()
    for ax, tag in ((ax_a, "(a)"), (ax_b, "(b)"), (ax_c, "(c)")):
        x_label = to_fig.transform(ax.yaxis.label.get_window_extent().p0)[0]
        y_top = ax.get_position().y1
        fig.text(x_label, y_top + 0.012, tag, fontsize=TAG_SIZE, fontweight="bold",
                 ha="left", va="bottom")

    if args.output:
        outs = [Path(args.output)]
    else:
        stem = "fig16_e2e_multitask"
        if args.metric != "loss":
            stem += f"_{args.metric}"
        if args.variant != "norm":
            stem += f"_{args.variant}"
        fig_dir = Path(__file__).resolve().parents[1] / "figs_paper"
        outs = [fig_dir / f"{stem}.png", fig_dir / f"{stem}.pdf"]
    for out in outs:
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        print(f"wrote {out} (n={n_seq} sequences, variant={args.variant}, metric={args.metric})")


if __name__ == "__main__":
    main()
