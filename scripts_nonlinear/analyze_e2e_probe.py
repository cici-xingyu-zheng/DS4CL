#!/usr/bin/env python3
"""
Is task-1 forgetting in the end-to-end sweep in the readout or in the
representation? Reads the artifacts of run_e2e_sweep.py (--save-artifacts and
--save-task1-ckpt) and writes {stem}_probe.csv; no retraining.

For every task pair and stage (pretrained, task1, each task-2 condition) it
reports task-1 test accuracy with three readouts on that stage's features:

  acc_own      the model's own head at that stage (what the sweep measured)
  acc_oldhead  the task-1 head applied to that stage's features: the effect of
               the feature change alone, readout held fixed
  acc_probe    a linear probe (multinomial logistic regression on standardized
               features) refit on that stage's task-1 training features: how
               much task-1 information the representation still carries

The probe at stage "task1" is the reference for the probe at a task-2
condition, so that probe is compared with probe:
  representation part of forgetting = acc_probe(task1) - acc_probe(condition)
  readout part                      = total forgetting - representation part

acc_probe_c{C} repeats the probe with another regularization strength as a
robustness check. The probe is refit with task-1 training data, so it measures
what is recoverable from the features, not what the model retained by itself.
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

PROBE_C = 1.0          # main probe
PROBE_C_CHECK = 0.01   # robustness check (stronger regularization)


def probe_accuracy(F_train, y_train, F_test, y_test, C: float) -> float:
    scaler = StandardScaler().fit(F_train)
    clf = LogisticRegression(C=C, max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(scaler.transform(F_train), y_train)
    return float(clf.score(scaler.transform(F_test), y_test))


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Main CSV of run_e2e_sweep.py")
    p.add_argument("--limit-pairs", type=int, default=None)
    args = p.parse_args()

    main_csv = Path(args.input)
    art_dir = main_csv.with_name(main_csv.stem + "_artifacts")
    out = main_csv.with_name(main_csv.stem + "_probe.csv")
    files = sorted((f for f in art_dir.glob("*.pt") if not f.stem.endswith("_task1")
                    and "_b" not in f.stem),
                   key=lambda f: int(f.stem.rsplit("_s", 1)[1]))
    if args.limit_pairs:
        files = files[:args.limit_pairs]

    rows = []
    for f in files:
        art = torch.load(f, weights_only=False)
        head = torch.load(art_dir / f"{f.stem}_task1.pt", weights_only=True)
        W1, b1 = head["head.weight"].float().numpy(), head["head.bias"].float().numpy()
        y_tr, y_te = art["labels"]["t1_train"].numpy(), art["labels"]["t1_test"].numpy()

        for stage, snap in art["stages"].items():
            F_tr = snap["features"]["t1_train"].float().numpy()
            F_te = snap["features"]["t1_test"].float().numpy()
            budget, method = (-1.0, stage)
            if "/" in stage:
                b, method = stage.split("/")
                budget = float(b[1:])
            rows.append({
                "pair_name": art["pair_name"], "stage": stage,
                "budget": budget, "method": method,
                "acc_own": float((snap["logits"]["t1_test"].argmax(1).numpy() == y_te).mean()),
                "acc_oldhead": float(((F_te @ W1.T + b1).argmax(1) == y_te).mean()),
                "acc_probe": probe_accuracy(F_tr, y_tr, F_te, y_te, PROBE_C),
                f"acc_probe_c{PROBE_C_CHECK:g}": probe_accuracy(F_tr, y_tr, F_te, y_te,
                                                              PROBE_C_CHECK),
            })
        print(f"{art['pair_name']}: {len(art['stages'])} stages", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    ref = df[df["stage"] == "task1"]
    print(f"wrote {out} ({df['pair_name'].nunique()} pairs)")
    print(f"task-1 model: own head {ref['acc_own'].mean():.3f}, "
          f"probe {ref['acc_probe'].mean():.3f}; "
          f"max |own - oldhead| at task1 = "
          f"{np.abs(ref['acc_own'] - ref['acc_oldhead']).max():.3f} (should be ~0)")


if __name__ == "__main__":
    main()
