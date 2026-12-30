# Gradient projection, full run: report

Branch `gpm-test` (local only). 30 five-task sequences, one A100 job (30526978, 7 h 32 min).
Figures: `proj_full_epochs.png`, `proj_full_rank.png`. All tables: `proj_full_tables.md`.
Raw results: `results/nonlinear/proj_full/` (untracked).

## Setup

- Chains: gpm 0.90, gpm 0.95, freeze_only, novelty + gpm 0.95, residual + gpm 0.95; 70% budget,
  15 epochs per task; novelty, random and residual from the tracked CSVs.
- Sequences 0-9 of gpm 0.90 and gpm 0.95 are copied from the pilot. A rerun of gpm 0.90 on
  sequence 0 (on a different A100 node) reproduced the pilot's accuracy, epoch and rank rows
  exactly, so the copy was allowed. Everything else was trained in this job.
- The task-1 training rows of all 30 sequences are identical to the tracked CSV, so every chain
  starts from the same task-1 model as the existing chains.
- freeze_only freezes what the gpm chains freeze after task 1 (biases, normalisation layers,
  class token, position and patch embeddings) and projects nothing.
- novelty/residual + gpm: normalised scores from the chain's own model before each task, top 70%
  over the whole task (as the existing chains); each gpm basis from the selected subset.

## After task 5 (mean ± SEM, 30 sequences)

| chain | task-1 acc | earlier-task acc | current-task acc | task-1 loss | earlier-task loss | current-task loss |
|---|---|---|---|---|---|---|
| Novelty | 0.723 ± 0.018 | 0.795 ± 0.010 | 0.969 ± 0.008 | 0.0873 ± 0.0061 | 0.0645 ± 0.0035 | 0.0091 ± 0.0022 |
| Random | 0.638 ± 0.022 | 0.741 ± 0.012 | 0.988 ± 0.002 | 0.1159 ± 0.0078 | 0.0835 ± 0.0041 | 0.0036 ± 0.0005 |
| Residual | 0.601 ± 0.027 | 0.701 ± 0.014 | 0.986 ± 0.003 | 0.1262 ± 0.0087 | 0.0959 ± 0.0049 | 0.0042 ± 0.0008 |
| GPM 0.90 | 0.920 ± 0.009 | 0.929 ± 0.004 | 0.960 ± 0.003 | 0.0252 ± 0.0031 | 0.0220 ± 0.0013 | 0.0125 ± 0.0009 |
| GPM 0.95 | 0.939 ± 0.007 | 0.935 ± 0.003 | 0.943 ± 0.006 | 0.0194 ± 0.0022 | 0.0203 ± 0.0009 | 0.0178 ± 0.0019 |
| Freeze only | 0.641 ± 0.023 | 0.747 ± 0.012 | 0.989 ± 0.002 | 0.1152 ± 0.0080 | 0.0819 ± 0.0042 | 0.0033 ± 0.0006 |
| Novelty + GPM 0.95 | 0.973 ± 0.003 | 0.917 ± 0.004 | 0.897 ± 0.008 | 0.0086 ± 0.0009 | 0.0265 ± 0.0013 | 0.0325 ± 0.0031 |
| Residual + GPM 0.95 | 0.932 ± 0.008 | 0.927 ± 0.004 | 0.951 ± 0.004 | 0.0219 ± 0.0024 | 0.0230 ± 0.0012 | 0.0147 ± 0.0010 |

Tables after tasks 2, 3 and 4 are in `proj_full_tables.md`.

## GPM against freeze_only

Freezing alone does almost nothing: after task 5 freeze_only is +0.003 ± 0.007 on task-1
accuracy and +0.006 ± 0.005 on earlier-task accuracy over random. GPM minus freeze_only is
+0.279 ± 0.018 (eps 0.90) and +0.298 ± 0.020 (eps 0.95) on task-1 accuracy, positive in all 30
sequences. Of GPM's advantage over random, 95-99% remains on task-1 accuracy and loss and 91-97%
on earlier-task accuracy and loss, depending on the stage. The current-task cost of GPM
(-0.03 to -0.05) is also entirely due to the projection.

## Selection + GPM against GPM 0.95 on the random subset (paired, after task 5)

| chain | task-1 acc | earlier-task acc | current-task acc | gradient kept (chain / GPM 0.95) |
|---|---|---|---|---|
| Novelty + GPM | +0.034 ± 0.006 (28 up / 1 down / 1 equal) | -0.018 ± 0.003 (3 / 27 / 0) | -0.046 ± 0.009 (3 / 27 / 0) | 0.049 / 0.044 (higher in 29) |
| Residual + GPM | -0.007 ± 0.003 (8 / 22 / 0) | -0.008 ± 0.002 (8 / 22 / 0) | +0.009 ± 0.004 (22 / 6 / 2) | 0.045 / 0.044 (higher in 17) |

Per-stage versions are in `proj_full_tables.md`. Novelty selection keeps more of the gradient at
every stage (0.104 against 0.077 at task 2, in all 30 sequences), with the gap shrinking as the
subspaces fill.

## Not as expected

- Novelty + GPM protects task 1 best (0.973) but learns each new task worst: current-task accuracy
  0.93, 0.90, 0.91, 0.90 for tasks 2-5, below 0.90 in 37 of 120 task runs and below 0.80 in 10
  (GPM 0.95 on the random subset: 2 and 0). Its mean earlier-task accuracy is therefore lower than
  GPM 0.95, although it forgets less of what it learned (tasks 2-4: 0.914 when learned, 0.898 at
  the end; GPM 0.95: 0.961 and 0.934).
- The top-70% subsets are strongly unbalanced across classes: the smallest class has about 150 of
  1750 images on average (350 if balanced) and as few as 2. This is equally true of the tracked
  novelty and residual chains. For novelty + GPM, current-task accuracy correlates with the size
  of the smallest class (r = 0.57 over the 120 task runs); for residual + GPM it does not
  (r = -0.06).
- Residual + GPM is close to GPM on the random subset in every measure (differences below 0.01),
  unlike the residual chain without projection, which is clearly worse than random.
- GPM still loses some of task 1 (0.988 to 0.92-0.94).
