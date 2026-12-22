# Nonlinear CIFAR-100 experiments (Figures 14, 15, 16)

This folder is self-contained: it has its own `src/` and does not import the
top-level one. Commands run from the repo root; outputs go to
`results/nonlinear/`. The summary CSVs of the runs behind the three figures are
tracked, so the plot and report commands below work from a fresh clone; saved
features and checkpoints are not tracked.

## Setting

The two-task and five-task CIFAR-100 problems of the
[linear experiments](../scripts_linear_cifar/README.md) (five classes per
task, one shared 5-output head), trained by SGD on the mean squared error
between the softmax output and the one-hot target, with hard top-$`k`$ selection
of the incoming task's samples. The task pairs are the first 30 of the 50 pairs
there and are read from `scripts_nonlinear/tasks/task_pairs.json`; the 30
five-task sequences extend them with three more tasks and are read from
`scripts_nonlinear/tasks/task_sequences.json`.

Scores are computed from the model trained on the earlier tasks and held fixed
while the next task is trained. By default they are the normalised scores of
the [top-level README](../README.md#conventions): the residual is
$`\Vert \mathrm{softmax}(f(x)) - y\Vert^2 / \Vert\phi(x)\Vert^2`$
and the novelty is $`\Vert P_\perp\phi(x)\Vert^2 / \Vert\phi(x)\Vert^2`$, with
$`P_\perp`$ removing the top $`k = 50`$ principal directions of the earlier
task's features (not $`k = 20`$ as in the linear experiments). The method names
are `score_a_norm` and `score_c_norm`; the unnormalised `score_a` and
`score_c` can be requested with `--methods`, and plotted with `--variant raw`.

**Seeds and bands.** Every run uses one seed (0) for the initialisation, the
batch order and the random subset. Nothing is repeated over seeds: the bands
and error bars in Figs. 14-16 are over the 30 task pairs or sequences.

**Rerunning.** With the tracked CSVs in place no sweep starts from scratch.
The Fig. 14 sweep appends to its CSVs: delete them first, including the tracked
`mlp_sweep_epoch_test_acc.csv` (the only file of that run that is tracked, and
the one the plot reads). The two end-to-end sweeps resume per task pair or
sequence and find every one done: delete the tracked CSVs or give another
`--output`.

## Fig. 14: two-layer MLP on frozen features

Needs only the CIFAR-100 feature cache (`cache/dino_features.pt`). The defaults
are the paper's settings: 30 pairs, a 256-unit ReLU hidden layer, SGD without
momentum, learning rate 0.1, batch size 16, 30 + 30 epochs, budgets 30 / 50 /
70%.

```bash
python scripts_nonlinear/run_nonlinear_random_sweep.py   # -> results/nonlinear/mlp/mlp_sweep*.csv
python scripts_nonlinear/plot_cifar_mlp.py \
    --input results/nonlinear/mlp/mlp_sweep_epoch_test_acc.csv
```

The sweep runs on CPU or a laptop GPU; with the three default selection rules
it took 11 minutes on an Apple-silicon laptop.

## Fig. 15: end-to-end ViT-B/16

Trains the backbone with a linear head: SGD with momentum 0.9, batch size 32,
learning rate $`10^{-3}`$ for the backbone and $`10^{-2}`$ for the head, 5 epochs
on task 1 and 15 on task 2, the same 30 pairs and budgets. It reads the raw
CIFAR-100 images from `data/` (downloaded on first use), not the feature cache.

```bash
python -u scripts_nonlinear/run_e2e_sweep.py --save-artifacts --save-task1-ckpt \
    --output results/nonlinear/e2e/e2e.csv
python scripts_nonlinear/analyze_e2e_probe.py --input results/nonlinear/e2e/e2e.csv   # -> e2e_probe.csv
python scripts_nonlinear/plot_cifar_mlp.py \
    --input results/nonlinear/e2e/e2e_epoch_test_acc.csv
python scripts_nonlinear/report_e2e_diagnostics.py --input results/nonlinear/e2e/e2e.csv
```

The report prints the diagnostics quoted in the text, as a table per budget
and rule: the linear CKA between the features before and after task 2, the
backbone weight change, and task-1 accuracy with the task-1 readout or a refit
linear readout on the new features. The readout-swap script
(`analyze_e2e_probe.py`) needs the features and task-1 checkpoints saved by
`--save-artifacts` and `--save-task1-ckpt`; the plot and the report need only
the tracked CSVs. Disk use: about 0.1 GB of saved features per pair and 0.34 GB
per task-1 checkpoint, so roughly 13 GB for the 30 pairs.

## Fig. 16: five sequential tasks, end to end

Same model and optimiser, 15 epochs for each task after the first, budget 70%.
The novelty score removes the top 50 principal directions stored for every
earlier task. `--diagnostics` saves the features the test-loss panels are
computed from, about 0.2 GB per sequence and 6 GB for the 30 sequences.

```bash
python -u scripts_nonlinear/run_e2e_multitask.py --diagnostics \
    --output results/nonlinear/e2e_multitask/e2e_multitask.csv
python scripts_nonlinear/analyze_e2e_multitask_loss.py \
    --input results/nonlinear/e2e_multitask/e2e_multitask.csv   # -> e2e_multitask_loss.csv
python scripts_nonlinear/plot_e2e_multitask_figure.py --metric loss \
    --input results/nonlinear/e2e_multitask/e2e_multitask.csv
```

The loss recomputation (`analyze_e2e_multitask_loss.py`) needs the features
saved by `--diagnostics`; the plot needs only the tracked CSVs.

## Where figures are written

Both plot scripts write a pdf and a png to `figs_paper/` by default.
`--output` takes a file path instead (the extension sets the format); to try
something without touching the tracked panels, write to `figs_testing/`, which
is not tracked:

```bash
python scripts_nonlinear/plot_cifar_mlp.py \
    --input results/nonlinear/e2e/e2e_epoch_test_acc.csv --output figs_testing/fig15_e2e.png
```

## Hardware and runtime of the end-to-end runs

`scripts_nonlinear/slurm_example.sh` is a one-GPU job script for the two
end-to-end runs, with placeholders for the account, partition and environment.

Both runs need a CUDA GPU. On CUDA the forward passes run under bfloat16
autocast, which is how the reported results were produced; on other devices the
scripts fall back to full precision, which is only meant for checking that the
code runs. Both were rerun in full for this release on one A100, with
diagnostics saved: Fig. 15 (30 pairs, three selection rules) took 2 h 31 min
and about 13 GB of disk, Fig. 16 (30 sequences) 4 h 31 min and about 6 GB.
Those runs used Python 3.10 with torch 2.6.0 (CUDA 12.4), torchvision 0.21.0,
timm 1.0.25, numpy 2.1.2 and matplotlib 3.10.8, which differ from the versions
pinned in `requirements.txt` (torch 2.10.0, torchvision 0.25.0, numpy 2.4.3).
The full package lists are `results/nonlinear/e2e/pip_freeze_*.txt` and
`results/nonlinear/e2e_multitask/pip_freeze_*.txt`.
