# Step 3a & 3b: Subspace-dependent error decomposition: report

Branch `zihan-explore-gpm-cil`, exploratory. Zero retraining: post-hoc analysis on the
saved per-epoch test logits of the 10-sequence two-task CIL pilot
(`results/nonlinear/cil_logits/`, `randseq_s0` .. `randseq_s9`).
Figures: `cil_subspace_ep50.png` (epoch 50), `cil_subspace_ep15.png` (epoch 15).
All tables: `cil_subspace_tables.md`.

![Subspace-dependent error decomposition and fixed-FPR analysis at epoch 50](cil_subspace_ep50.png)

## Question and hypotheses

In Step 1 & 2, balanced novelty selection under GPM 0.95 concentrated 82% of its task-2
CIL drop in Q1 (the lowest-novelty quartile of task-2 test images, most aligned with
task-1's feature subspace $V_1$). Two mechanisms could explain this:

- **Hypothesis A (Global calibration effect)**: Q1 samples already lie closest to the
  inter-task decision boundary ($m = 0$), so a uniform scalar logit shift toward task 1
  pushes Q1 across the boundary first.
- **Hypothesis B (Subspace-specific learning effect)**: hard top-70% novelty selection
  excludes low-novelty training examples, leaving the shared-subspace region (Q1)
  under-learned relative to high-novelty samples (Q4).

Step 3a decomposes total error per quartile into exact non-negative parts,
$1 - \mathrm{CIL}_2 = (1 - \mathrm{TIL}_2) + (\mathrm{TIL}_2 - \mathrm{CIL}_2)$.
Step 3b removes global scalar bias in two shift-invariant ways: (1) per-quartile margin
$\mathrm{AUROC}_q = P(m(x_{2,q}) > m(x_1)) + \tfrac{1}{2}P(=)$ and $d'_q$; and (2)
per-sequence fixed Task-1 false-alarm rate calibration ($\mathrm{FPR}_1 \le \alpha$ for
$\alpha \in \{0.5\%, 1\%, 2\%, 5\%, 10\%\}$) plus each sequence's oracle bias $b^*$.

## Main findings (epoch 50, 10 sequences)

### 1. Both Hypothesis A (~66%) and Hypothesis B (~34%) contribute to Q1's +8.6 pp GPM error

Under GPM 0.95 at epoch 50 (`Balanced novelty − Balanced random` on Q1):

| calibration | Q1 Δ total err (-ΔCIL_2) | Q1 Δ within err (1−TIL_2) | Q1 Δ cross err (TIL_2−CIL_2) | Q4 Δ CIL_2 |
|---|---|---|---|---|
| Uncorrected (`b = 0`) | +8.6 ± 1.9 pp (10/0/0) | +1.7 ± 0.6 pp (5/0/5) | +6.9 ± 1.9 pp (10/0/0) | -0.3 ± 0.2 pp |
| Fixed Task-1 FPR ≤ 1% | +2.5 ± 1.0 pp (8/1/1) | +1.7 ± 0.6 pp (5/0/5) | +0.8 ± 0.9 pp (6/3/1) | +0.6 ± 1.0 pp |
| Fixed Task-1 FPR ≤ 2% | +2.9 ± 0.8 pp (9/0/1) | +1.7 ± 0.6 pp (5/0/5) | +1.2 ± 0.4 pp (8/0/2) | +0.5 ± 0.9 pp |
| Fixed Task-1 FPR ≤ 5% | +2.3 ± 0.7 pp (7/0/3) | +1.7 ± 0.6 pp (5/0/5) | +0.6 ± 0.2 pp (6/0/4) | -0.1 ± 0.3 pp |
| Oracle optimal `b*` | +4.6 ± 1.3 pp (10/0/0) | +1.7 ± 0.6 pp (5/0/5) | +3.0 ± 1.4 pp (8/1/1) | -0.2 ± 0.2 pp |

- **Global calibration (Hypothesis A) explains ~5.7 pp (~66%) of Q1's total error increase**
  (roughly 80–90% of Q1's `+6.9 pp` cross-task error): matching Task-1 FPR to `0.5%–5%`
  collapses Q1's excess cross-task error from `+6.9 pp` to `+0.6–1.2 pp`.
- **Subspace-specific under-learning (Hypothesis B) explains the remaining ~2.3–2.9 pp (~34%)**
  that persists across every fixed Task-1 FPR (`0.5%` through `10%`, Panel C):
  - `+1.7 pp` is within-task classification error (`1 − TIL_2`), completely unaffected by
    any scalar inter-task bias.
  - `+0.6` to `+1.2 pp` is genuine cross-task discrimination loss on Q1 (e.g., `+1.2 pp` at
    `FPR ≤ 2%`, 8/0/2; `+3.0 pp` at oracle `b*`, 8/1/1).

### 2. Shift-invariant AUROC reveals a consistent Q1-down / Q4-up subspace trade-off (10/10 sequences)

Paired `Balanced novelty − Balanced random` (epoch 50, completely invariant to any scalar bias $b$):

| projection | Q1 Δ AUROC | Q4 Δ AUROC | Q1 − Q4 Δ AUROC | Q1 Δ d' | Q4 Δ d' | Q1 − Q4 Δ d' |
|---|---|---|---|---|---|---|
| No projection | -0.0006 ± 0.0004 (3/7/0) | +0.0016 ± 0.0005 (9/1/0) | -0.0023 ± 0.0005 (0/10/0) | -0.052 | +0.498 (10/0/0) | -0.550 (0/10/0) |
| GPM 0.95 | -0.0026 ± 0.0010 (0/10/0) | +0.0004 ± 0.0004 (5/1/4) | -0.0030 ± 0.0014 (0/10/0) | -0.657 (0/10/0) | +0.333 (9/1/0) | -0.990 (0/10/0) |

- Under **GPM 0.95**, `Balanced novelty` lowers $\mathrm{AUROC}_{Q1}$ in **10/10 sequences**
  (`0.9948 → 0.9922`) while slightly raising $\mathrm{AUROC}_{Q2..Q4}$ and raising Q4's
  separation $d'_{Q4}$ in **9/10 sequences** (`+0.333 ± 0.108`).
- Under **No projection**, the same Q1-vs-Q4 tilt appears in **10/10 sequences** (`Q1 − Q4
  ΔAUROC = -0.0023`, `Δd' = -0.550`), with Q4 gaining `+0.0016` AUROC (9/1/0) and
  `+9.1 ± 3.5 pp` CIL accuracy at strict `FPR_1 ≤ 0.5%` (8/2/0).

### 3. Temporal progression (epoch 15 vs epoch 50)

![Subspace-dependent error decomposition at epoch 15](cil_subspace_ep15.png)

- At **epoch 15** under GPM, Q1's `+7.4 pp` excess error is **100% cross-task** (`+0.0 pp`
  within-task), and fixed-FPR calibration (`2%–5%`) nearly eliminates the Q1 gap (`+0.2` to
  `+0.5 pp`).
- Between epochs 15 and 50, `Balanced random + GPM` continues improving on Q1 (using the
  low-novelty training samples that hard top-70% novelty selection discarded), opening the
  persistent `2.3–2.9 pp` bias-corrected Q1 deficit by epoch 50.

## Connection to theory and next step (Step 4)

The paper's linear theory analyses **soft reweighting** ($\omega_i \propto \sigma_i$), which
assigns non-zero weight ($1 - \rho_a^2 > 0$) to shared-subspace samples, whereas hard top-70%
selection assigns zero weight to the lowest-novelty 30% (effectively Q1). Confirming both
Hypothesis A and Hypothesis B motivates Step 4: testing a class-balanced mixed-quota
intervention (retaining 10–30% low-novelty samples within the fixed 70% budget) to see
whether restoring Q1 coverage recovers task-2 accuracy without giving up novelty's retention
benefit.
