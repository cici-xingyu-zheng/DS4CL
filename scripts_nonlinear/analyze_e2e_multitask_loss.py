#!/usr/bin/env python3
"""
Test loss for the end-to-end multi-task sweep, computed from saved features.
Reads the artifacts written by ``run_e2e_multitask.py --diagnostics`` and
writes ``{stem}_loss.csv``; CPU only, no retraining.

The loss is the training objective evaluated on test images: the mean squared
error between the softmax output and the one-hot target, averaged over samples
and outputs. For every stage it is computed on each task learned so far, from
the stored test features of that task and the readout of that stage, so the
rows match those of the main CSV:

  seq_name, method, stage, eval_task, test_mse, acc

``acc`` is the accuracy recomputed the same way. The sweep evaluates the whole
network under bf16 autocast, while here the readout is applied in single
precision to features stored in half precision, so ``acc`` can differ from the
main CSV by a sample or two; the largest difference is printed as a check.
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F

TASK1_MARKER = "__task1__"


def loss_and_acc(feats, head, y):
    """Test MSE (softmax output vs one-hot target) and accuracy of a readout."""
    w, b = head
    logits = feats.float() @ w.float().T + b.float()
    probs = torch.softmax(logits, dim=1)
    mse = F.mse_loss(probs, F.one_hot(y, probs.shape[1]).float())
    return float(mse), float((logits.argmax(1) == y).float().mean())


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", required=True, help="Main CSV of run_e2e_multitask.py")
    args = p.parse_args()

    main_csv = Path(args.input)
    art_dir = main_csv.with_name(main_csv.stem + "_artifacts")
    out = main_csv.with_name(main_csv.stem + "_loss.csv")
    files = sorted(art_dir.glob("*.pt"), key=lambda f: int(f.stem.rsplit("_s", 1)[1]))
    if not files:
        raise SystemExit(f"No artifacts in {art_dir}; run the sweep with --diagnostics.")

    rows = []
    for f in files:
        art = torch.load(f, weights_only=False)
        ref1 = art["reference"][TASK1_MARKER][1]

        def row(method, stage, i, feats, head):
            mse, acc = loss_and_acc(feats, head, art["labels"][i]["test"])
            rows.append({"seq_name": art["seq_name"], "method": method, "stage": stage,
                         "eval_task": i, "test_mse": mse, "acc": acc})

        for method, stages in art["current"].items():
            # Stage 1 is shared by all methods.
            row(method, 1, 1, ref1["test"], (ref1["head_w"], ref1["head_b"]))
            for stage, earlier in sorted(stages.items()):
                head = art["heads"][method][stage]
                for i, snap in sorted(earlier.items()):
                    row(method, stage, i, snap["test"], head)
                # the task just learned
                row(method, stage, stage, art["reference"][method][stage]["test"], head)
        print(f"{art['seq_name']}: {len(rows)} rows so far", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"wrote {out} ({df['seq_name'].nunique()} sequences)")

    keys = ["seq_name", "method", "stage", "eval_task"]
    both = df.merge(pd.read_csv(main_csv)[keys + ["acc"]], on=keys, suffixes=("", "_main"))
    print(f"check: {len(both)}/{len(df)} rows matched in the main CSV, "
          f"largest accuracy difference {(both['acc'] - both['acc_main']).abs().max():.4f}")
    past = df[df["eval_task"] < df["stage"]]
    print("mean test MSE on earlier tasks:")
    print(past.groupby(["stage", "method"])["test_mse"].mean().round(4).unstack(1).to_string())


if __name__ == "__main__":
    main()
