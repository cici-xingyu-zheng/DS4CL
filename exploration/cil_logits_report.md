# Inter-task logit competition and oracle bias correction: report

Branch `zihan-explore-gpm-cil`, exploratory. 10 two-task CIFAR-100 sequences
(`randseq_s0` .. `randseq_s9`), one A100-PCIE-40GB job (`33959547`, node `n04`,
1 h 38 min, exit 0).
Figures: `cil_logits_ep50.png` (epoch 50), `cil_logits_ep15.png` (epoch 15).
All tables: `cil_logits_tables.md`.
Raw results and per-epoch test logits: `results/nonlinear/cil_logits/` (not tracked).

![Step 1 and Step 2 analysis at epoch 50](cil_logits_ep50.png)

## Question and setup

Does balanced novelty selection genuinely improve task-1 vs task-2 discrimination in
class-incremental learning (CIL), or does it primarily shift the inter-task logit balance
toward previously learned tasks?

- Four balanced conditions (`350` images per class, `1,750` total):
  `(random_bal, novelty_bal) × (off, gpm 0.95)`, keeping the exact task-1 checkpoints,
  25-output CIL head, frozen non-linear-weight parameter set, task-1 GPM projector and
  shuffle seeds of `cil_controls` (all verified bit-for-bit against `cil_controls`).
- **Step 1 (inter-task margin)**: at every epoch, save full 25-output test logits for both
  tasks and compute $m(x) = \max_{j \in C_2} z_j(x) - \max_{j \in C_1} z_j(x)$ on task-1 and
  task-2 test sets, plus task-2 breakdown by epoch-0 novelty quartile (Q1 = lowest novelty,
  most aligned with task-1 subspace $V_1$; Q4 = highest novelty).
- **Step 2 (oracle post-hoc bias correction)**: without retraining, sweep a scalar bias $b$
  added to task-2 outputs ($z'_j = z_j + b$ for $j \in C_2$). Because $b$ is selected on test
  logits, this is an **oracle diagnostic** separating decision-threshold calibration from
  discrimination. Per-sequence upper-envelope Pareto curves $\mathrm{CIL}_1(\mathrm{CIL}_2)$
  are averaged on a shared task-2 CIL grid so sequence-specific logit offsets cannot distort
  the aggregated curve.
- **Additional diagnostics**: readout norms/drift (`w1_drift`, `w2_v1_energy`) and
  final-epoch head-swap probes (`old head + new features`, `new head + old features`,
  feature cosine/CKA, and backbone relative weight change).

## Main findings (epoch 50, 10 sequences)

### 1. Novelty's CIL effect is primarily a ~1-logit shift toward task 1, not a large discrimination gain

| projection | selection | CIL 1 (b=0) | CIL 2 (b=0) | avg CIL (b=0) | oracle max avg CIL | margin AUROC | b=0 opt | oracle b* (closest 0) |
|---|---|---|---|---|---|---|---|---|
| No projection | Balanced random | 0.607 ± 0.038 | 0.974 ± 0.008 | 0.791 ± 0.019 | 0.950 ± 0.010 | 0.9919 ± 0.0045 | 0/10 | -5.53 ± 0.22 |
| No projection | Balanced novelty | 0.691 ± 0.047 | 0.968 ± 0.009 | 0.830 ± 0.024 | 0.950 ± 0.010 | 0.9923 ± 0.0049 | 0/10 | -4.62 ± 0.37 |
| GPM 0.95 | Balanced random | 0.969 ± 0.009 | 0.956 ± 0.008 | 0.963 ± 0.007 | 0.964 ± 0.007 | 0.9977 ± 0.0016 | 5/10 | +0.18 ± 0.16 |
| GPM 0.95 | Balanced novelty | 0.978 ± 0.005 | 0.930 ± 0.009 | 0.954 ± 0.006 | 0.960 ± 0.006 | 0.9974 ± 0.0015 | 1/10 | +1.14 ± 0.23 |

- **Symmetric shift in oracle bias $b^*$**: in both projection regimes, `Balanced novelty`
  shifts the oracle task-2 bias $b^*$ upward by almost the exact same amount—`+0.92 ± 0.28`
  without GPM (8/2/0) and `+0.96 ± 0.24` with GPM (8/1/1)—meaning both $m(T_1)$ and $m(T_2)$
  move negatively (toward task 1).
  - **Without GPM**, the model is strongly biased toward task 2 (`b* = -5.53`), so shifting
    the operating point toward task 1 improves uncorrected CIL (`+0.083` on task 1, `+0.039`
    average, 10/0/0). After oracle scalar bias correction, the gain disappears:
    `Δ oracle max avg CIL = +0.000 ± 0.001` (4/6/0), `Δ oracle Pareto AUC = +0.0001 ± 0.0026`,
    and `Δ margin AUROC = +0.0004 ± 0.0005`.
  - **With GPM 0.95**, `Balanced random` is already near-calibrated (`b* = +0.18`, with `b = 0`
    already optimal in 5/10 sequences). The same `+0.96` shift under `Balanced novelty`
    overshoots past `0` (`b* = +1.14`, `b = 0` optimal in only 1/10), reducing uncorrected
    task-2 CIL by `-0.026 ± 0.004` (0/10/0) while `margin AUROC` stays virtually unchanged
    (`0.9974` vs `0.9977`, `Δ = -0.0003`).
- **Contrast with GPM itself**: unlike novelty selection, GPM genuinely improves inter-task
  discrimination over `off` (e.g., on the hardest pair `randseq_s2`, AUROC rises from `0.952`
  to `0.983` and oracle max avg CIL from `0.864` to `0.911`).
- **Epoch 15 shows the same pattern** (`cil_logits_ep15.png`, `cil_logits_tables.md`):
  uncorrected `off` gains `+0.078` on task-1 CIL while `Δ oracle max avg CIL = -0.002` and
  `Δ margin AUROC = +0.0001`; under GPM, uncorrected task-2 CIL drops `-0.023` while
  `Δ oracle max avg CIL = -0.002` and `Δ margin AUROC = +0.0006`.

### 2. The margin shift is subspace-selective: 82% of the GPM task-2 CIL drop is in Q1

Paired `Balanced novelty − Balanced random` on task-2 test samples stratified by epoch-0
novelty quartile (Q1 = lowest novelty / most inside $V_1$, Q4 = highest novelty, epoch 50):

| projection | Q1 Δ m(x) | Q2 Δ m(x) | Q3 Δ m(x) | Q4 Δ m(x) | Q1 Δ CIL_2 | Q2 Δ CIL_2 | Q3 Δ CIL_2 | Q4 Δ CIL_2 |
|---|---|---|---|---|---|---|---|---|
| No projection | -0.564 ± 0.099 | -0.239 ± 0.048 | -0.138 ± 0.042 | +0.006 ± 0.048 | -0.014 | -0.008 | +0.002 | -0.002 |
| GPM 0.95 | -2.404 ± 0.184 | -1.794 ± 0.153 | -1.520 ± 0.125 | -1.314 ± 0.153 | **-0.086** | -0.014 | -0.002 | -0.003 |

- The margin shift is strictly monotonic from Q1 to Q4 in both regimes (`Q1 − Q4`:
  `-0.570 ± 0.106` under `off`, 1/9/0; `-1.090 ± 0.174` under `gpm`, 0/10/0).
- **Without GPM**, high-novelty task-2 images (Q4) experience zero margin drop (`+0.006`),
  whereas low-novelty images (Q1, excluded during training) drop `-0.564`, and task-1 images
  drop `-0.625` (10/10). Thus $m(T_2) - m(T_1)$ actually widens slightly (`+0.391`, `Δd' = +0.244`,
  10/0/0), consistent with novelty pushing $W_2$ slightly away from $V_1$ (`Δ w2_v1_energy =
  -0.0035 ± 0.0004`, 0/10/0).
- **With GPM 0.95**, novelty both globally lowers task-2 margins (`-1.314` even in Q4,
  mirroring smaller final readout norm `||W2||`: `1.749` vs `1.832`, 0/10/0) and imposes an
  extra `-1.090` penalty on Q1 (`-2.404` total). That Q1 tail crossing `m = 0` accounts for
  **82% of the entire task-2 CIL penalty** (`-0.086` on Q1, 0/10/0, vs `-0.002` to `-0.003`
  on Q3–Q4).

### 3. Head-swap probe: unprojected CIL forgetting comes from co-adapted feature + readout drift

Epoch-50 Task-1 CIL accuracy (10 sequences):

| projection | selection | Old head + new feat | New head + old feat | Final (new + new) | feat cos (T1) | backbone rel Δ |
|---|---|---|---|---|---|---|
| No projection | Balanced random | 0.976 ± 0.004 | 0.911 ± 0.030 | 0.607 ± 0.038 | 0.8725 | 0.000227 |
| No projection | Balanced novelty | 0.979 ± 0.003 | 0.927 ± 0.027 | 0.689 ± 0.047 | 0.8906 | 0.000211 |
| GPM 0.95 | Balanced random | 0.985 ± 0.002 | 0.984 ± 0.002 | 0.970 ± 0.009 | 0.9952 | 0.000388 |
| GPM 0.95 | Balanced novelty | 0.986 ± 0.002 | 0.985 ± 0.001 | 0.978 ± 0.005 | 0.9984 | 0.000308 |

- Without GPM, neither feature drift alone (`Old head + new feat = 0.976`) nor readout drift
  alone (`New head + old feat = 0.911`) causes the collapse to `0.607`: the large CIL drop
  emerges only when the drifted task-1 features are evaluated by the co-adapted new head.
- Novelty consistently reduces weight movement (`backbone_rel_change` and `w1_drift` lower
  in 10/10 sequences under both `off` and `gpm`) and increases task-1 feature cosine
  preservation (`9/10` under `off`, `10/10` under `gpm`).

## Epoch 15 figure

![Step 1 and Step 2 analysis at epoch 15](cil_logits_ep15.png)

## Limits

- 10-sequence pilot (`randseq_s0` .. `randseq_s9`), one seed (`--seed 0`). Extending to 30
  sequences can reuse `results/nonlinear/cil_logits/epochs.csv` directly.
- Step 2 uses test logits to find $b^*$ and is strictly an oracle mechanistic diagnostic, not
  a deployable calibration method.
- High baseline separability (`AUROC ~ 0.992–0.998`) leaves limited headroom for AUROC gains
  on most two-task pairs; multi-task sequences (tasks 3–5) may show larger separation gaps.
