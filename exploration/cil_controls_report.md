# Two-task CIL class-composition controls: report

Branch `zihan-explore-gpm-cil`, exploratory. 30 two-task CIFAR-100 sequences (`randseq_s0` .. `randseq_s29`),
trained on NVIDIA A100-PCIE-40GB GPUs across two resumed jobs: 10-sequence pilot
(job `33742240`, node `n13`, 3 h 56 min, exit 0) extended to 30 sequences
(job `33804679`, node `n04`, 7 h 53 min, exit 0).
Figures: `cil_controls.png` (training dynamics), `cil_controls_findings.png` (four-panel quantitative findings). All tables: `cil_controls_tables.md`.
Raw results: `results/nonlinear/cil_controls/` (not tracked).

![Four-panel quantitative findings](cil_controls_findings.png)

![Training dynamics across 30 sequences](cil_controls.png)

## Question and setup

Does novelty selection change task-1 retention under Gradient Projection Memory (GPM) once
task-2 class counts are controlled and task-2 test loss is matched?

- First two tasks of the 30 stored five-task CIFAR-100 sequences, keeping the 25-output
  class-incremental head (`--head class`) and softmax squared-error loss over all 25 outputs.
- Five equal-size task-2 subsets (70% budget, 1,750 images): `random`, `novelty` (global top
  70% by norm-normalized novelty), `random_bal` (350 random per class), `novelty_bal` (top
  350 per class), and `random_matched` (uniform within each class, matching `novelty`'s label
  at every position so the shared SGD shuffle produces identical minibatch class counts).
- Each subset is trained for 50 task-2 epochs with projection `off` and with `gpm` (energy
  threshold 0.95). All ten conditions within a sequence share the exact same task-1 checkpoint
  (task-1 CIL/TIL accuracy `0.984 ± 0.002`, task-1 MSE `0.00107 ± 0.00013`), shuffle seed and
  trainable linear weights (the `off` condition freezes the same non-linear-weight parameters
  as GPM, matching the `freeze_only` control). All five `gpm` conditions share one task-1
  projector.
- Matched-loss comparisons interpolate task-1 test MSE at the first downward crossing of each
  task-2 test MSE target (`0.001, 0.002, 0.005, 0.01, 0.02, 0.03`). Positive gain means lower
  task-1 MSE with novelty (`control − method`).

## Main findings

### 1. Without projection, most of novelty's retention gain survives class-composition controls

At matched task-2 test MSE = `0.01` (`off`, 29–30 of 30 sequences):

| comparison | n | control MSE_1 | method MSE_1 | gain (ctrl − meth) | G_rel |
|---|---|---|---|---|---|
| Novelty − Random | 29/30 | 0.01121 ± 0.00107 | 0.00791 ± 0.00088 | +0.00330 ± 0.00039 (28/1/0) | +0.299 ± 0.022 |
| Balanced novelty − Balanced random | 30/30 | 0.01114 ± 0.00101 | 0.00874 ± 0.00095 | +0.00240 ± 0.00016 (30/0/0) | +0.236 ± 0.013 |
| Novelty − Count-matched random | 29/30 | 0.01027 ± 0.00108 | 0.00791 ± 0.00088 | +0.00236 ± 0.00025 (29/0/0) | +0.231 ± 0.015 |

- Class imbalance accounts for roughly 25–30% of the unprojected `Novelty − Random` retention
  gain: at epoch 50, `Count-matched random − Random` shifts task-1 CIL accuracy by
  `+0.031 ± 0.008` (25/4/1) out of `Novelty − Random`'s `+0.118 ± 0.011` (30/0/0).
- Controlling class composition still leaves a consistent ~70–75% net benefit from feature
  novelty: at epoch 50, `Balanced novelty − Balanced random` is `+0.080 ± 0.006` (30/0/0) on
  task-1 CIL accuracy and `-0.00450 ± 0.00032` (0/30/0) on task-1 MSE; `Novelty − Count-matched
  random` is `+0.087 ± 0.008` (29/0/1) and `-0.00516 ± 0.00044` (0/30/0).

### 2. Under GPM 0.95, novelty's matched-loss gain remains positive in sign but shrinks sharply

Paired GPM × Novelty interaction at matched task-2 test MSE = `0.01` and `0.02` (sequences
reaching the target under both `off` and `gpm`):

| comparison | target MSE_2 | n | off gain | gpm gain | interaction (gpm − off) | off G_rel | gpm G_rel |
|---|---|---|---|---|---|---|---|
| Novelty − Random | 0.01 | 26/30 | +0.00317 ± 0.00035 | +0.00003 ± 0.00001 | -0.00314 ± 0.00034 (1/25/0) | +0.310 | +0.026 |
| Balanced novelty − Balanced random | 0.01 | 29/30 | +0.00241 ± 0.00016 | +0.00004 ± 0.00001 | -0.00237 ± 0.00017 (0/29/0) | +0.238 | +0.039 |
| Novelty − Count-matched random | 0.01 | 26/30 | +0.00209 ± 0.00020 | +0.00006 ± 0.00002 | -0.00203 ± 0.00019 (0/26/0) | +0.230 | +0.055 |
| Novelty − Random | 0.02 | 30/30 | +0.00277 ± 0.00037 | +0.00002 ± 0.00001 | -0.00274 ± 0.00037 (0/30/0) | +0.318 | +0.028 |
| Balanced novelty − Balanced random | 0.02 | 30/30 | +0.00183 ± 0.00012 | +0.00002 ± 0.00001 | -0.00181 ± 0.00012 (0/30/0) | +0.240 | +0.025 |
| Novelty − Count-matched random | 0.02 | 30/30 | +0.00145 ± 0.00012 | +0.00002 ± 0.00001 | -0.00143 ± 0.00012 (0/30/0) | +0.218 | +0.028 |

- GPM compresses task-1 test MSE by an order of magnitude—keeping it close to the epoch-0
  floor (`0.00107`) at `0.00108–0.00122` across matched targets `0.005–0.03` (and `0.00192`
  even at epoch 50 for `random`, versus `0.02575` without projection).
- Consequently, the paired interaction `gain_gpm − gain_off` is negative across nearly every
  sequence and target (327 of 328 total paired observations across all levels and pairs; 30/30
  negative at `0.02` and `0.03` for all three comparisons). Relative reduction `G_rel` also
  drops from ~22–32% (`off`) to ~2–6% (`gpm`), because most of the remaining task-1 MSE under
  GPM is the irreducible epoch-0 baseline rather than new forgetting.
- Even within that narrow residual window, novelty still tilts retention favorably in most
  sequences once class counts are matched: at `MSE_2 = 0.01` under GPM, `Balanced novelty −
  Balanced random` is positive in 27/29 sequences (`+0.00004 ± 0.00001`, `G_rel = +0.039`) and
  `Novelty − Count-matched random` is positive in 23/26 (`+0.00006 ± 0.00002`, `G_rel = +0.055`).

### 3. Why `Novelty + GPM` lagged on task 2: slow convergence, class imbalance, and inter-task bias

Epoch 15 vs epoch 50 under GPM 0.95 (mean ± SEM, 30 sequences):

| selection | ep15 CIL_2 | ep50 CIL_2 | ep15 TIL_2 | ep50 TIL_2 | ep50 CIL_1 | ep50 MSE_2 |
|---|---|---|---|---|---|---|
| Random | 0.895 ± 0.018 | 0.960 ± 0.006 | 0.938 ± 0.013 | 0.974 ± 0.005 | 0.972 ± 0.004 | 0.00230 ± 0.00032 |
| Novelty | 0.847 ± 0.015 | 0.908 ± 0.011 | 0.908 ± 0.015 | 0.948 ± 0.011 | 0.982 ± 0.002 | 0.00560 ± 0.00079 |
| Balanced random | 0.896 ± 0.017 | 0.959 ± 0.007 | 0.940 ± 0.013 | 0.972 ± 0.006 | 0.973 ± 0.004 | 0.00231 ± 0.00034 |
| Balanced novelty | 0.887 ± 0.013 | 0.939 ± 0.005 | 0.951 ± 0.009 | 0.971 ± 0.005 | 0.978 ± 0.003 | 0.00352 ± 0.00029 |
| Count-matched random | 0.849 ± 0.019 | 0.929 ± 0.013 | 0.893 ± 0.018 | 0.947 ± 0.013 | 0.978 ± 0.002 | 0.00434 ± 0.00088 |

- **Extending from 15 to 50 epochs** confirms the five-task report's hypothesis: GPM learning
  was unfinished at epoch 15 (`Random + GPM` rises from `0.895` to `0.960`, and `Balanced
  novelty + GPM` rises from `0.887` to `0.939`, with zero sequences below `0.80` at epoch 50).
- **Class imbalance explains all of the epoch-15 CIL deficit and ~60% of the epoch-50 deficit**:
  at epoch 15, `Novelty − Random` under GPM is `-0.048 ± 0.011` and `Count-matched random −
  Random` is `-0.046 ± 0.012`, while `Balanced novelty − Balanced random` is only `-0.009 ± 0.009`
  (and `+0.011 ± 0.008` on TIL). At epoch 50, `Count-matched random − Random` accounts for
  `-0.031 ± 0.011` of the `-0.052 ± 0.009` gap, driven by the most unbalanced sequences (e.g.,
  `randseq_s2`, `s14`, `s23` with 22–51 images in the smallest class, where both `novelty` and
  `random_matched` stall at `0.74–0.78` while `novelty_bal` recovers to `0.89–0.94`). Smallest
  class count correlates strongly with epoch-50 task-2 CIL accuracy for `novelty + GPM`
  (`r = +0.62`) and `random_matched + GPM` (`r = +0.70`).
- **The remaining `-0.02` CIL penalty after balancing is inter-task bias, not within-task
  classification**: at epoch 50 under GPM, `Balanced novelty` matches `Balanced random` on
  task-2 TIL accuracy (`0.971` vs `0.972`, paired `-0.001 ± 0.003`), and `Novelty` matches
  `Count-matched random` (`0.948` vs `0.947`, paired `+0.001 ± 0.004`). Yet on CIL task 2,
  `Balanced novelty` trails `Balanced random` by `-0.019 ± 0.003` (1/29/0) and `Novelty` trails
  `Count-matched random` by `-0.021 ± 0.005` (1/28/1). Thus, with class counts equalized,
  novelty learns the five new classes just as well internally, but leaves task-2 logits weaker
  relative to task-1 outputs (`CIL_2` vs `TIL_2` gap of `0.032` for `Balanced novelty` vs
  `0.013` for `Balanced random`).

### 4. Higher gradient retention under GPM comes from feature novelty, not class imbalance

Averaged over epochs 1..50 under GPM 0.95:

- `Novelty`: `0.0802 ± 0.0024`; `Balanced novelty`: `0.0758 ± 0.0027`
- `Count-matched random`: `0.0683 ± 0.0020`; `Random` / `Balanced random`: `0.0660 ± 0.0022`
- Paired differences (30/30 positive for every novelty comparison):
  `Novelty − Random = +0.0142 ± 0.0010` (30/0/0),
  `Novelty − Count-matched random = +0.0120 ± 0.0008` (30/0/0),
  `Balanced novelty − Balanced random = +0.0098 ± 0.0008` (30/0/0),
  whereas class imbalance alone (`Count-matched random − Random`) is only `+0.0023 ± 0.0008` (22/8/0).

## Not as expected

- **Higher surviving gradient energy does not translate into faster CIL convergence on task 2**:
  `Balanced novelty + GPM` retains ~15% more squared gradient norm outside the task-1 subspace
  than `Balanced random + GPM` in every sequence (30/30), yet converges to higher task-2 MSE
  (`0.00352` vs `0.00231`, 29/1/0) and lower task-2 CIL accuracy (`0.939` vs `0.959`) while
  matching task-2 TIL accuracy (`0.971` vs `0.972`).
- **Freezing alone slightly improves unprojected retention relative to the five-task report**:
  in this experiment the `off` condition freezes the same non-linear-weight parameters as GPM,
  giving epoch-15 `Random` task-1 CIL `0.631` vs `0.572` for the unfrozen five-task `Random`
  after task 2 (`cil_full_tables.md`). Both `off` and `gpm` share the same frozen set here so
  the projection comparison is clean.

## Limits

- Two tasks only (one task-1 GPM basis); multi-task subspace accumulation over tasks 3–5 is
  not tested here.
- One seed (`--seed 0`) per sequence; error bars reflect variation across the 30 task pairs.
- Low task-2 MSE targets (`0.001`, `0.002`) are rarely reached under GPM within 50 epochs
  (`0/30` and `4/30` for `Balanced novelty`), and `0.005` is reached by `19/30` (`global`/`matched`)
  to `25/30` (`balanced`), so paired interactions are cleanest at `0.01`, `0.02` and `0.03`.
