# Exploration: gradient projection and a class-incremental head

These are exploratory runs on the five-task end-to-end experiment (Fig. 16). They
are not part of the paper. Every number here comes from one training seed
(`--seed 0`); the means and SEMs in the tables are over the 30 task sequences,
not over seeds.

## What the branch adds

- **Projection chains** (`scripts_nonlinear/run_e2e_multitask_proj.py`). Chains
  that start from the same task-1 model as the existing random, novelty and
  residual chains and remove part of the gradient before every optimiser step:
  `proj_head` (readout weight only), `gpm_<eps>` (Gradient Projection Memory,
  Saha et al., 2021, on every linear layer), `freeze_only` (the control that
  freezes what GPM freezes and projects nothing), and `novelty_gpm_<eps>` /
  `residual_gpm_<eps>` (GPM on the subset chosen by the novelty or residual
  score).

  `<eps>` is the Gradient Projection Memory energy threshold, between 0 and 1.
  After each task, for every linear layer, the inputs of that layer are
  collected on a sample of the images the task was trained on. The part the
  stored basis already covers is removed, and the leading singular directions
  of the remainder are added to the basis until the stored directions hold a
  share `eps` of the activation energy (the sum of squared singular values of
  those inputs). If the basis already holds that share, nothing is added. The
  gradient of each layer's weight then has its components along the stored
  basis removed. A larger `eps` protects more directions and leaves less of the
  gradient. `gpm_0.95` means `eps = 0.95`; the runs here used 0.90 and 0.95.

  A linear layer computes `output = W x + b`. The ViT-B/16 has 49 of them: in
  each of the 12 blocks, the two matrices of the attention (the one producing
  queries, keys and values, and the one applied after attention) and the two
  matrices of the MLP, plus the final readout. The network as a whole is still
  nonlinear: the attention softmax, the GELU and the normalisation sit between
  these layers and have no weights that GPM projects. GPM trains and projects
  only the weight matrices `W` of these 49 layers: 84,938,496 of the model's
  85,802,501 parameters with the shared head (84,953,856 of 85,817,881 with
  `--head class`), about 99%. An update to `W` that is orthogonal to the stored
  input directions leaves the layer's output unchanged on earlier inputs that
  lie in the stored directions, whereas a change to a bias shifts the output
  for every input, so biases and the remaining parameters are frozen instead.
  After task 1 the GPM chains train only the weights of the linear layers and
  freeze everything else (all biases, including the readout's, the
  normalisation layers, the class token, the position embedding and the patch
  embedding); `freeze_only` freezes the same parameters and projects nothing.

- **Class-incremental head option** (`--head class` in `run_e2e_multitask.py`
  and `run_e2e_multitask_proj.py`). One output per class of the sequence, 25 in
  all, instead of five outputs reused by every task. Class-incremental and
  task-incremental accuracy are both recorded. The default, `--head shared`, is
  the setting of the paper.
- **Report scripts** (`plot_e2e_multitask_proj.py`, `plot_e2e_multitask_cil.py`)
  that write the tables and figures in this folder.
- `train()` in `run_e2e_sweep.py` takes two optional arguments, `grad_hook` and
  `epoch_eval`. With neither given it does what it did before.

## Head modes and the two accuracies

- `--head shared` (default, the paper's setting): one readout with five outputs,
  reused by every task. Each task's five classes are assigned to those same
  five outputs. The loss is the squared error of the softmax over the five
  outputs.
- `--head class`: 25 outputs from the start, task t owning outputs 5(t-1) to
  5t-1. Targets are one-hot over all 25 and the loss is over all 25.
- **Class-incremental accuracy (CIL):** argmax over the outputs of all tasks
  seen so far, so the model must identify the task as well as the class.
- **Task-incremental accuracy (TIL):** argmax over the task's own five outputs,
  with the task given.

TIL here is a second reading of the class-incremental model, not a separately
trained multi-head model. Every training step uses all 25 outputs, so these
numbers are not directly comparable to multi-head results in which each head is
trained only on its own task.

## Files

| file | content |
|---|---|
| `proj_full_report.md` | gradient-projection run: setup and findings |
| `proj_full_tables.md` | all tables of that run |
| `proj_full_epochs.png`, `proj_full_rank.png` | accuracy per epoch; size of the stored bases |
| `cil_full_report.md` | class-incremental run: setting and findings |
| `cil_full_tables.md` | all tables of that run |
| `cil_full_epochs_cil.png`, `cil_full_epochs_til.png` | class- and task-incremental accuracy per epoch |
| `cil_full_avg_cil.png`, `cil_full_avg_til.png` | average accuracy per stage |
| `cil_controls_report.md` | two-task CIL class-composition controls: setup and findings |
| `cil_controls_tables.md` | all tables of the 30-sequence controls run |
| `cil_controls.png` | new-task CIL accuracy, task-1 vs task-2 MSE and GPM gradient retained |
| `cil_controls_findings.png` | four-panel summary of matched-loss G_rel, class-imbalance collapse, TIL vs CIL bias and gradient-utility quadrant |
| `cil_logits_report.md` | 10-sequence Step 1 & Step 2 logit competition and oracle bias analysis: setup and findings |
| `cil_logits_tables.md` | all tables of the 10-sequence logit analysis run (epochs 15 and 50) |
| `cil_logits_ep50.png`, `cil_logits_ep15.png` | margin distributions, oracle matched-CIL_2 Pareto curves, novelty-quartile shift and head-swap probes |
| `cil_subspace_report.md` | Step 3a & 3b subspace-dependent error decomposition and fixed-FPR analysis: findings |
| `cil_subspace_tables.md` | all Step 3a & 3b tables (epochs 15 and 50) |
| `cil_subspace_ep50.png`, `cil_subspace_ep15.png` | quartile error decomposition, shift-invariant AUROC_q, fixed-FPR curves and Q1 cross-task error |
| `cil_mixed_quota_report.md` | Step 4 mixed high/low-novelty quota causal intervention: setup and findings |
| `cil_mixed_quota_tables.md` | all Step 4 dose-response and paired tables (epochs 15 and 50) |
| `cil_mixed_quota_ep50.png`, `cil_mixed_quota_ep15.png` | Q1 recovery, shift-invariant Q1 vs Q4 AUROC, stability–plasticity trajectory and bias/gradient retention |
| `cil_full_ep50_report.md` | five-task 50-epoch ViT-Base convergence, GPM leakage and class-balanced chains (10 sequences, 8 chains) |
| `cil_full_ep50_tables.md` | full 8-chain tables of the five-task 50-epoch ViT-Base run |
| `cil_full_ep50_epochs_cil.png`, `cil_full_ep50_epochs_til.png` | 8-chain 50-epoch class- and task-incremental learning curves on ViT-Base |
| `cil_full_ep50_avg_cil.png`, `cil_full_ep50_avg_til.png` | 8-chain average CIL and TIL accuracy per stage on ViT-Base |
| `cil_model_size_ep50_report.md` | Complete 3-capacity × 8-chain sweep (ViT-Base / Small / Tiny at 50 epochs, global & class-balanced, with/without GPM 0.95) |
| `cil_vit_small_ep50_tables.md`, `cil_vit_tiny_ep50_tables.md` | full 8-chain tables for ViT-Small (`pca_rank=25`) and ViT-Tiny (`pca_rank=13`) |
| `cil_vit_small_ep50_*.png`, `cil_vit_tiny_ep50_*.png` | 8-chain 50-epoch CIL/TIL learning curves and stage averages for ViT-Small and ViT-Tiny |

The reports name the branches the runs were made on (`gpm-test`, `cil-test`,
`zihan-explore-gpm-cil`); this branch contains all three. The raw results
(`results/nonlinear/proj_full/`, `results/nonlinear/cil_full/`,
`results/nonlinear/cil_controls/`, `results/nonlinear/cil_logits/`,
`results/nonlinear/cil_mixed_quota/`, `results/nonlinear/cil_full_ep50/`,
`results/nonlinear/cil_vit_small_ep50/`, `results/nonlinear/cil_vit_tiny_ep50/`) are not tracked.

## Commands

Run from the repository root, with the environment of the top-level README. Each
run needs one GPU; on an A100 the projection run took about 7.5 hours and the
class-incremental run about 5.5 hours. Both scripts skip the sequences already
in their output CSV, so a stopped run can be restarted with the same command.

Gradient projection, shared head:

```bash
python -u scripts_nonlinear/run_e2e_multitask_proj.py --n-seqs 30 \
    --chains gpm_0.90 gpm_0.95 freeze_only novelty_gpm_0.95 residual_gpm_0.95 \
    --output results/nonlinear/proj_full/proj.csv
python scripts_nonlinear/plot_e2e_multitask_proj.py \
    --proj results/nonlinear/proj_full/proj.csv \
    --out-dir exploration --prefix proj_full --title "Gradient projection, full run"
```

The random, novelty and residual chains in the projection report are read from
the tracked `results/nonlinear/e2e_multitask/e2e_multitask.csv`.

Class-incremental head:

```bash
python -u scripts_nonlinear/run_e2e_multitask.py --n-seqs 30 --head class \
    --methods random score_c_norm score_a_norm \
    --output results/nonlinear/cil_full/cil.csv
python -u scripts_nonlinear/run_e2e_multitask_proj.py --n-seqs 30 --head class \
    --chains gpm_0.95 novelty_gpm_0.95 \
    --output results/nonlinear/cil_full/cil_proj.csv
python scripts_nonlinear/plot_e2e_multitask_cil.py \
    --cil results/nonlinear/cil_full/cil.csv \
    --cil-proj results/nonlinear/cil_full/cil_proj.csv \
    --shared-proj results/nonlinear/proj_full/proj.csv \
    --out-dir exploration --prefix cil_full --title "Class-incremental run"
```

The class-incremental report compares with the shared-head GPM chains, so it
needs the projection run's `proj.csv` as well.

Five-task class-incremental 50-epoch pilot (`cil_full_ep50`, 10 sequences,
tasks 2–5 extended from 15 to 50 epochs):

```bash
out=results/nonlinear/cil_full_ep50
python -u scripts_nonlinear/run_e2e_multitask.py --n-seqs 10 --head class \
    --epochs-task1 5 --epochs-later 50 --methods random score_c_norm \
    --output "$out/cil.csv"
python -u scripts_nonlinear/run_e2e_multitask_proj.py --n-seqs 10 --head class \
    --epochs-task1 5 --epochs-later 50 --chains gpm_0.95 novelty_gpm_0.95 \
    --output "$out/cil_proj.csv"
python scripts_nonlinear/plot_e2e_multitask_cil.py \
    --cil "$out/cil.csv" --cil-proj "$out/cil_proj.csv" --no-shared \
    --out-dir exploration --prefix cil_full_ep50 \
    --title "Class-incremental 50-epoch pilot"
```

In the reported runs, sequences 0 to 9 were copied from an earlier 10-sequence
pilot after a rerun of sequence 0 reproduced the pilot's rows exactly (see the
reports); the commands above train all 30 sequences instead. The report files
(`*_report.md`) were written by hand from the tables and are not regenerated.

The correctness checks of the projection code (shared head only) run on one
sequence and write `proj_checks.txt` next to the output file:

```bash
python scripts_nonlinear/run_e2e_multitask_proj.py --checks \
    --output results/nonlinear/proj_full/proj.csv
```

## Two-task controls for class composition and GPM

Does novelty selection change retention under gradient projection when each
class contributes the same number of examples as in its random control?
The experiment trains just the first two tasks in each stored sequence and
keeps the original 25-output CIL head. Run from the repository root.

```bash
out=results/nonlinear/cil_controls
python scripts_nonlinear/run_cil_controls.py --output "$out/epochs.csv" --n-seqs 10
python scripts_nonlinear/plot_cil_controls.py --input "$out/epochs.csv" --outdir "$out"
python scripts_nonlinear/plot_cil_controls_findings.py \
    --epochs "$out/epochs.csv" --matched "$out/matched_loss.csv" \
    --output "$out/cil_controls_findings.png"
```

Use `--n-seqs 30` with the same CSV to extend the pilot. Completed sequences
are saved atomically. Use a fresh output path when changing training settings.
The defaults use pretrained ViT-B/16 on CIFAR-100, 5 epochs on task 1, then
50 epochs on 1,750 task-2 examples. Epoch 15 is available for comparison
with the previous run.

| Selection | Task-2 subset |
|---|---|
| `random` | Uniform sample without replacement |
| `novelty` | Global top 70% by norm-normalized novelty |
| `random_bal` | 350 random images per class |
| `novelty_bal` | 350 highest-scoring images per class |
| `random_matched` | Uniform within each class, matching the global novelty subset's label at every position |

Each subset runs with projection off and with GPM (energy threshold 0.95).
All ten conditions share the same task-1 weights, SGD shuffle seed and trainable
linear weights. The off condition freezes the same parameters as GPM, which
differs from the fully trainable random baseline in the five-task report.
All projected conditions share one task-1 projector. Matching labels by
position also matches minibatch composition under the shared shuffle.

- `epochs.csv` records the class counts, CIL and TIL accuracies, softmax MSE
  over all 25 outputs and the fraction of squared gradient norm retained by
  GPM, pooled within each epoch. Epoch zero evaluates both tasks before the
  first task-2 update. CIL considers ten classes throughout. Gradient fractions
  are blank for epoch zero and unprojected runs.
- `cil_controls.png` shows new-task learning, old versus new loss and the
  retained gradient fraction. The curves connect means across sequences.
- `matched_loss.csv` compares each novelty rule with its random controls
  within a sequence. At each task-2 test MSE target, interpolate task-1 MSE
  between adjacent epochs at the first downward crossing. Skip unreachable
  targets. Positive gain means lower task-1 MSE with novelty. Supply a custom
  grid with `--levels 0.005 0.01 0.02` on the plotting command.
- `interaction.csv` pairs those gains at the same target and sequence across
  both projection settings. A negative interaction means a smaller novelty
  gain with GPM. Check how many pairs reached each target before aggregating.

Run the CPU checks without downloading weights or CIFAR-100.

```bash
python scripts_nonlinear/test_cil_controls.py
```

## Inter-task logit competition and post-hoc bias correction (Step 1 & Step 2)

To separate genuine inter-task discrimination from a task-level logit shift,
`scripts_nonlinear/run_cil_logit_analysis.py` reruns the two-task CIL setup on
the balanced controls (`random_bal` and `novelty_bal`, with projection `off` and
with `gpm 0.95`) while saving per-epoch test logits, epoch-0 test novelty scores,
readout subspace metrics (`w1_drift`, `w2_v1_energy`) and final-epoch head-swap
probes (`_probe.csv`). `scripts_nonlinear/analyze_cil_logits.py` then runs Step 1 (inter-task margin
distributions and novelty-quartile breakdown) and Step 2 (**oracle** post-hoc
bias sweep `z_j + b` on task-2 test logits, computing exact optimal bias
intervals and per-sequence matched-`CIL_2` Pareto curves) with no retraining.

```bash
out=results/nonlinear/cil_logits
python -u scripts_nonlinear/run_cil_logit_analysis.py \
    --output "$out/epochs.csv" --n-seqs 10
python scripts_nonlinear/analyze_cil_logits.py \
    --input "$out/epochs.csv" --outdir "$out/analysis_ep50" --epoch 50
python scripts_nonlinear/analyze_cil_subspace_errors.py \
    --input "$out/epochs.csv" --outdir "$out/subspace_ep50" --epoch 50
```

Run the CPU checks without downloading weights or CIFAR-100:

```bash
python scripts_nonlinear/test_cil_logit_analysis.py
python scripts_nonlinear/test_cil_subspace_errors.py
python scripts_nonlinear/test_cil_mixed_quota.py
```

## Mixed high/low-novelty quota intervention (Step 4)

To test causally whether restoring low-novelty (Task-1-subspace-overlapping)
training coverage recovers Q1 performance while preserving Task-1 retention,
`scripts_nonlinear/run_cil_logit_analysis.py` supports class-balanced mixed
high/low-novelty quotas (`mix_100_0`, `mix_90_10`, `mix_80_20`, `mix_70_30`)
drawn from mutually exclusive per-class pools (`high_pool`: top `k_c` samples;
`low_pool`: remaining `N_c - k_c` samples) at the same 70% budget and exact
per-class counts (`k_c = 350`). `scripts_nonlinear/analyze_cil_mixed_quota.py`
analyzes a self-contained run or merges new mixed-quota runs with the existing
`random_bal` / `novelty_bal` logits (after verifying exact Task-1 checkpoint
parity) to produce dose-response tables and figures.

```bash
out=results/nonlinear/cil_mixed_quota
python -u scripts_nonlinear/run_cil_logit_analysis.py \
    --output "$out/epochs.csv" --n-seqs 10 \
    --selections mix_90_10 mix_80_20 mix_70_30
python scripts_nonlinear/analyze_cil_mixed_quota.py \
    --input results/nonlinear/cil_logits/epochs.csv "$out/epochs.csv" \
    --outdir "$out/analysis_ep50" --epoch 50
```
