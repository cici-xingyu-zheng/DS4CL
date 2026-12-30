# Class-incremental run: five-task end-to-end experiment, 30 sequences

Branch `cil-test`, exploratory. Job 30540786, one A100, 5 h 29 min, exit 0.
Results: `results/nonlinear/cil_full/` (not tracked). All tables: `cil_full_tables.md`.
Figures: `cil_full_epochs_cil.png` (class-incremental accuracy), `cil_full_epochs_til.png`
(task-incremental accuracy).

## Setting

- `--head class`: 25 outputs from the start, task t uses outputs 5(t−1) .. 5t−1, targets
  one-hot over all 25. Loss: squared error of the softmax over all 25 outputs.
- Class-incremental accuracy (CIL): argmax over the outputs of all tasks seen so far.
  Task-incremental accuracy (TIL): argmax over the task's own five outputs.
- Chains: random, novelty, residual; GPM 0.95 on the random subset; novelty + GPM 0.95.
  70% budget, 15 epochs per task, top 70% over the whole task, diagnostics and artifacts
  off. Same settings and code path as the pilot.

## How it was run

- Reuse: the job first reran the random chain on sequence 0 and compared it with the pilot
  as text: 15 accuracy rows and 65 epoch rows identical
  (`results/nonlinear/cil_full/reuse_check.txt`). The pilot's sequences 0–9 were therefore
  copied; sequences 10–29 were trained in this job. The earlier smoke run of all five
  chains on sequence 0 (another node) is also identical to the pilot, including the GPM
  rank rows.
- The copied rows in `cil_full/` are identical to `cil_test/` (all five CSVs).
- The task-1 training rows of the two scripts are identical for all 30 sequences (150
  sequence-epochs): all five chains start from the same task-1 model. Task-1 accuracy after
  task 1 is 0.984 ± 0.002.
- Resuming was not needed. Resubmitting `ds4cl_jobs/cil_full.sh` continues from the first
  sequence missing in each script's CSV; the reuse check is not repeated.

## Accuracy after task 5 (mean ± SEM, 30 sequences)

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.365 ± 0.026 | 0.564 ± 0.016 | 0.990 ± 0.002 | 0.948 ± 0.006 | 0.960 ± 0.002 | 0.990 ± 0.002 |
| Novelty | 0.411 ± 0.031 | 0.617 ± 0.020 | 0.953 ± 0.013 | 0.955 ± 0.005 | 0.959 ± 0.004 | 0.954 ± 0.013 |
| Residual | 0.374 ± 0.030 | 0.564 ± 0.017 | 0.987 ± 0.002 | 0.943 ± 0.007 | 0.953 ± 0.003 | 0.987 ± 0.002 |
| GPM 0.95 | 0.965 ± 0.004 | 0.886 ± 0.006 | 0.729 ± 0.025 | 0.979 ± 0.003 | 0.934 ± 0.006 | 0.827 ± 0.020 |
| Novelty + GPM 0.95 | 0.977 ± 0.002 | 0.855 ± 0.006 | 0.675 ± 0.017 | 0.983 ± 0.002 | 0.915 ± 0.006 | 0.791 ± 0.016 |

Five-task average after task 5:

| chain | CIL | TIL | shared head (same 30 sequences) |
|---|---|---|---|
| Random | 0.649 ± 0.013 | 0.966 ± 0.002 | 0.790 ± 0.009 |
| Novelty | 0.684 ± 0.015 | 0.958 ± 0.004 | 0.830 ± 0.008 |
| Residual | 0.649 ± 0.014 | 0.960 ± 0.002 | 0.758 ± 0.011 |
| GPM 0.95 | 0.855 ± 0.007 | 0.912 ± 0.006 | 0.936 ± 0.003 |
| Novelty + GPM 0.95 | 0.819 ± 0.006 | 0.890 ± 0.006 | 0.913 ± 0.004 |

Tables after tasks 2, 3 and 4 and the test losses are in `cil_full_tables.md`.

## Earlier-task images assigned to the newest task

The chains without projection shift towards the newest task, but do not collapse onto it.

| chain | task-1 images, after task 2 | after task 3 | after task 4 | after task 5 | all earlier tasks, after task 5 |
|---|---|---|---|---|---|
| Random | 0.426 ± 0.025 | 0.539 ± 0.037 | 0.538 ± 0.026 | 0.539 ± 0.026 | 0.382 ± 0.019 |
| Novelty | 0.296 ± 0.027 | 0.452 ± 0.031 | 0.487 ± 0.030 | 0.507 ± 0.034 | 0.338 ± 0.022 |
| Residual | 0.415 ± 0.025 | 0.507 ± 0.035 | 0.536 ± 0.024 | 0.537 ± 0.030 | 0.382 ± 0.019 |
| GPM 0.95 | 0.003 | 0.002 | 0.002 | 0.005 ± 0.001 | 0.010 ± 0.002 |
| Novelty + GPM 0.95 | 0.001 | 0.001 | 0.001 | 0.002 | 0.005 ± 0.001 |

- Range over sequences after task 5 (random chain): 26% to 88% of task-1 images; averaged
  over the earlier tasks, 21% to 67%. No sequence of any chain exceeds 90% averaged over
  the earlier tasks.
- This shift is nearly all of the class-incremental error: for the random chain the
  earlier-task CIL error is 0.436, of which 0.382 goes to the newest task and 0.053
  elsewhere. The TIL error on the same images is 0.040.
- It builds up during a stage: 7% of task-1 images after epoch 1, 43% after epoch 5, 51%
  after epoch 15 (random chain, mean over tasks 2–5).
- At the start of each new task, task-1 CIL accuracy rebounds and then falls again
  (random chain: 0.572 → 0.755, 0.418 → 0.721, 0.397 → 0.653 in the first epoch of tasks
  3, 4 and 5). Training the new task pushes down the outputs of the previous newest task.

## Paired comparisons (first minus second, 30 sequences; positive / negative / zero)

After task 5:

| comparison | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Novelty − Random | +0.046 ± 0.021 (22/7/1) | +0.052 ± 0.015 (26/4/0) | −0.037 ± 0.013 (4/21/5) | +0.006 ± 0.003 (21/7/2) | −0.001 ± 0.004 (20/10/0) | −0.036 ± 0.013 (5/21/4) |
| Residual − Random | +0.009 ± 0.015 (17/13/0) | −0.000 ± 0.008 (17/13/0) | −0.003 ± 0.001 (7/16/7) | −0.006 ± 0.004 (11/18/1) | −0.007 ± 0.002 (4/26/0) | −0.003 ± 0.001 (7/16/7) |
| GPM − Random | +0.600 ± 0.025 (30/0/0) | +0.322 ± 0.016 (30/0/0) | −0.261 ± 0.025 (0/30/0) | +0.030 ± 0.005 (29/1/0) | −0.027 ± 0.006 (9/21/0) | −0.163 ± 0.020 (0/30/0) |
| Novelty + GPM − GPM | +0.011 ± 0.002 (25/4/1) | −0.031 ± 0.005 (2/28/0) | −0.053 ± 0.017 (6/22/2) | +0.005 ± 0.001 (19/5/6) | −0.019 ± 0.004 (4/26/0) | −0.036 ± 0.014 (9/19/2) |

Five-task average after task 5:

| comparison | CIL | TIL |
|---|---|---|
| Novelty − Random | +0.035 ± 0.010 (26/4/0) | −0.008 ± 0.004 (14/16/0) |
| Residual − Random | −0.001 ± 0.007 (17/13/0) | −0.007 ± 0.001 (5/25/0) |
| GPM − Random | +0.205 ± 0.010 (30/0/0) | −0.054 ± 0.005 (0/30/0) |
| Novelty + GPM − GPM | −0.036 ± 0.005 (3/27/0) | −0.022 ± 0.005 (4/26/0) |

- Novelty against random: better earlier-task CIL accuracy at every stage, shrinking with
  the number of tasks: +0.128 ± 0.012 (30/0/0) after task 2, +0.084, +0.057, +0.052
  (26/4/0) after task 5. On TIL earlier-task accuracy the difference is +0.012 after task 2
  and zero after tasks 4 and 5. It costs current-task accuracy (−0.037 after task 5).
- Residual against random: no difference on CIL; slightly but consistently worse on TIL
  earlier-task accuracy (−0.007 ± 0.002, 4/26/0).
- GPM against random: large CIL gain on earlier tasks in all 30 sequences, at the cost of
  the current task. On TIL, GPM is better on task 1 only, and its five-task average is
  below random's in all 30 sequences.
- Novelty + GPM against GPM: slightly better on task 1, worse on the other earlier tasks
  and on the current task; five-task averages lower in 27 (CIL) and 26 (TIL) of 30.

Per-stage versions are in `cil_full_tables.md`.

## Shared head alongside (same 30 sequences, after task 5)

| chain | shared task 1 | shared earlier | shared current | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.638 | 0.741 | 0.988 | 0.365 | 0.564 | 0.990 | 0.948 | 0.960 | 0.990 |
| Novelty | 0.723 | 0.795 | 0.969 | 0.411 | 0.617 | 0.953 | 0.955 | 0.959 | 0.954 |
| Residual | 0.601 | 0.701 | 0.986 | 0.374 | 0.564 | 0.987 | 0.943 | 0.953 | 0.987 |
| GPM 0.95 | 0.939 | 0.935 | 0.943 | 0.965 | 0.886 | 0.729 | 0.979 | 0.934 | 0.827 |
| Novelty + GPM 0.95 | 0.973 | 0.917 | 0.897 | 0.977 | 0.855 | 0.675 | 0.983 | 0.915 | 0.791 |

Shared-head numbers: tracked CSVs (random, novelty, residual) and
`results/nonlinear/proj_full/` (GPM chains). SEMs and the other stages are in
`cil_full_tables.md`.

- Without projection, separate outputs nearly remove within-task forgetting (TIL 0.95–0.96
  on earlier tasks against 0.70–0.80 with the shared head; five-task TIL above the
  shared-head average in 30/30 for all three chains). CIL accuracy is below the
  shared-head accuracy because of the shift to the newest task.
- With GPM, task 1 is kept better than with the shared head (CIL 0.965 against 0.939), but
  new tasks are learned much worse (TIL current 0.827 against 0.943), so the five-task TIL
  average is below the shared-head average in 24 of 30 sequences.
- With the shared head, residual is worse than random on earlier tasks (0.701 against
  0.741); in class mode the two are equal on CIL.

## Class balance of the selected subsets

Smallest class among the 1750 selected images (350 if balanced): mean over sequences,
lowest in brackets.

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| Random (and GPM 0.95) | 337 (324) | 338 (316) | 340 (331) | 339 (327) |
| Novelty | 185 (15) | 145 (3) | 159 (22) | 130 (2) |
| Residual | 213 (75) | 216 (61) | 205 (37) | 192 (61) |
| Novelty + GPM 0.95 | 185 (15) | 166 (6) | 185 (16) | 159 (3) |

- Novelty subsets are the most unbalanced, and current-task TIL accuracy correlates with
  the size of the smallest class for the novelty chains (r = 0.49 novelty, 0.52 novelty +
  GPM over 120 task runs) but not for the others (random 0.04, residual −0.09, GPM 0.01).
- The novelty chain has current-task TIL below 0.90 in 11 of 120 task runs and below 0.80
  in 8; random and residual have none.

## Not as expected

- **GPM learns new tasks poorly in class mode, and worse with each task.** Current-task TIL
  after tasks 2–5: 0.940, 0.911, 0.905, 0.827; CIL 0.897, 0.836, 0.815, 0.729. With the
  shared head the same chain has 0.969, 0.962, 0.951, 0.943. Of 120 task runs, TIL is
  below 0.90 in 46 and below 0.80 in 23 (novelty + GPM: 66 and 36).
- **It is slow training, not a ceiling.** The curves are still rising at epoch 15 (see the
  figures); the training loss after the last epoch is 0.0098 (0.049 on the shared-head
  scale) against 0.0040 for GPM with the shared head. More epochs were not tried.
- **A likely reason, not tested:** the new task's five outputs start from their initial
  weights, the readout bias is frozen, and the readout weight can only change outside the
  stored input subspace (29% of the dimensions after task 2, 55% after task 5). With the
  shared head the five outputs are already trained.
- **GPM's bias runs towards old classes.** About 10% of new-task images are assigned to a
  class of an earlier task (CIL current 0.729 against TIL 0.827 after task 5), and on
  earlier tasks only 0.010 of the 0.114 CIL error goes to the newest task.
- **Tasks learned under GPM are then kept.** Tasks 2–4: CIL 0.849 when learned, 0.860
  after task 5; TIL 0.919 and 0.919. For the random chain: CIL 0.987 → 0.631, TIL
  0.987 → 0.964.
- **The pilot's picture holds at 30 sequences.** The largest change is that
  novelty − random on CIL is now clear at every stage (26/4/0 after task 5), and
  residual − random on CIL is zero.
- **Projection keeps a similar share of the gradient as with the shared head**: 6.7% at
  task 2 down to 3.9% at task 5 (GPM); 8.1% to 4.3% (novelty + GPM).

## Limits

- One seed per sequence; 15 epochs per task, which is not enough for GPM to finish
  learning a new task in class mode.
- `--diagnostics` and `--checks` are not implemented for class mode.
- Per-epoch columns during task 1 for the "current" task describe task 2 before training,
  with its outputs counted as seen.
