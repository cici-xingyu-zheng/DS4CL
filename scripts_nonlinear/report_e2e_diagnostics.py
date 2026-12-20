#!/usr/bin/env python3
"""
Diagnostics of the end-to-end sweep, printed as tables (no figure).

Reads the main CSV of run_e2e_sweep.py and, next to it, {stem}_drift.csv and,
when it exists, {stem}_probe.csv (analyze_e2e_probe.py). For each task-2 budget
and selection rule, means over task pairs of:

  forgetting    task-1 test accuracy before minus after task 2
  1 - CKA       one minus the linear CKA between the task-1 model's and the
                task-2 model's features of the task-1 test images
  weight change relative change ||delta|| / ||theta|| of all backbone
                weights during task 2 (the w_backbone column); the smallest
                and largest per-group values are printed on a second line
  own head / task-1 head / refit probe
                task-1 test accuracy after task 2 with the model's own readout,
                with the task-1 readout applied to the new features, and with a
                linear probe refit on the new features

and the Spearman correlation between 1 - CKA and forgetting over all
(pair, budget, rule) conditions shown.

Usage (repo root):
    python scripts_nonlinear/report_e2e_diagnostics.py --input results/nonlinear/e2e/e2e.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

VARIANTS = {
    "raw": {"novelty": "score_c", "residual": "score_a", "random": "random"},
    "norm": {"novelty": "score_c_norm", "residual": "score_a_norm", "random": "random"},
}
ORDER = ("novelty", "random", "residual")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Main CSV of run_e2e_sweep.py")
    p.add_argument("--variant", choices=list(VARIANTS), default="norm")
    p.add_argument("--metric", default="cka_t1_test")
    args = p.parse_args()

    final_path = Path(args.input)
    final = pd.read_csv(final_path)
    drift = pd.read_csv(final_path.with_name(final_path.stem + "_drift.csv"))
    methods = VARIANTS[args.variant]
    keys = [k for k in ORDER if (drift["method"] == methods[k]).any()]
    if not keys:
        raise SystemExit(f"No rows for variant '{args.variant}' in the drift CSV.")

    t2 = drift[drift["stage"] == "task2"].merge(
        final[["pair_name", "budget", "method", "acc1_W1", "acc1_W2", "acc2_W2"]],
        on=["pair_name", "budget", "method"], how="left")
    t2 = t2.assign(drift=1.0 - t2[args.metric], forgetting=t2["acc1_W1"] - t2["acc1_W2"])
    # w_backbone: relative L2 change of ALL backbone weights, ||delta|| / ||theta||,
    # as written by run_e2e_sweep.group_change (NaN when the backbone is frozen).
    if "w_backbone" not in t2.columns:
        t2["w_backbone"] = np.nan
    gcols = [c for c in t2.columns if c in ("w_embed", "w_final_norm") or c.startswith("w_block")]
    gcols = [c for c in gcols if t2[c].notna().any()]

    probe_path = final_path.with_name(final_path.stem + "_probe.csv")
    probe = pd.read_csv(probe_path) if probe_path.exists() else None

    print(f"n = {drift['pair_name'].nunique()} task pairs, variant = {args.variant}, metric = {args.metric}")
    print(f"task-1 test accuracy before task 2: {final['acc1_W1'].mean():.3f}")
    if probe is not None:
        ref = probe[probe["stage"] == "task1"]
        print(f"before task 2: own head {ref['acc_own'].mean():.3f}, refit probe {ref['acc_probe'].mean():.3f}")
    head = f"{'budget':>7s} {'rule':9s} {'acc1 after':>10s} {'acc2 after':>10s} {'forgetting':>10s} {'1 - CKA':>8s} {'weight chg':>10s}"
    if probe is not None:
        head += f" {'own head':>9s} {'task-1 head':>11s} {'refit probe':>11s}"
    print(head)
    for b in sorted(t2["budget"].unique()):
        for k in keys:
            g = t2[(t2["method"] == methods[k]) & np.isclose(t2["budget"], b)]
            line = (f"{b:7.0%} {k:9s} {g['acc1_W2'].mean():10.3f} {g['acc2_W2'].mean():10.3f} "
                    f"{g['forgetting'].mean():10.3f} {g['drift'].mean():8.3f} {g['w_backbone'].mean():10.2e}")
            if probe is not None:
                q = probe[(probe["method"] == methods[k]) & np.isclose(probe["budget"], b)]
                line += f" {q['acc_own'].mean():9.3f} {q['acc_oldhead'].mean():11.3f} {q['acc_probe'].mean():11.3f}"
            print(line)
            if gcols:
                gm = g[gcols].mean()
                print(f"{'':17s} per-group weight change: min {gm.min():.2e} ({gm.idxmin()[2:]}), "
                      f"max {gm.max():.2e} ({gm.idxmax()[2:]})")
    shown = t2[t2["method"].isin([methods[k] for k in keys])].dropna(subset=["drift", "forgetting"])
    if len(shown) >= 3 and shown["drift"].nunique() > 1 and shown["forgetting"].nunique() > 1:
        rho, _ = spearmanr(shown["drift"], shown["forgetting"])
        print(f"Spearman rho between 1 - CKA and forgetting: {rho:.2f} (n = {len(shown)} conditions)")


if __name__ == "__main__":
    main()
