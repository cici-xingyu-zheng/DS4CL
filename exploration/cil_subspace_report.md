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

### 1. Most of Q1's +8.6 pp GPM gap disappears under scalar calibration; a persistent 2.3–2.9 pp residual remains

Under GPM 0.95 at epoch 50 (`Balanced novelty − Balanced random` on Q1):

| calibration | actual FPR_1 (rand / nov) | Q1 Δ total err (-ΔCIL_2) | Q1 Δ within err (1−TIL_2) | Q1 Δ cross err (TIL_2−CIL_2) | Q4 Δ CIL_2 |
|---|---|---|---|---|---|
| Uncorrected (`b = 0`) | 1.76% / 0.90% | +8.6 ± 1.9 pp (10/0/0) | +1.7 ± 0.6 pp (5/0/5) | +6.9 ± 1.9 pp (10/0/0) | -0.3 ± 0.2 pp |
| Task-1 FPR cap ≤ 1% | 1.00% / 0.96% | +2.5 ± 1.0 pp (8/1/1) | +1.7 ± 0.6 pp (5/0/5) | +0.8 ± 0.9 pp (6/3/1) | +0.6 ± 1.0 pp |
| Task-1 FPR cap ≤ 2% | 1.98% / 2.00% | +2.9 ± 0.8 pp (9/0/1) | +1.7 ± 0.6 pp (5/0/5) | +1.2 ± 0.4 pp (8/0/2) | +0.5 ± 0.9 pp |
| Task-1 FPR cap ≤ 5% | 5.00% / 5.00% | +2.3 ± 0.7 pp (7/0/3) | +1.7 ± 0.6 pp (5/0/5) | +0.6 ± 0.2 pp (6/0/4) | -0.1 ± 0.3 pp |
| Oracle optimal `b*` | 1.84% / 1.28% | +4.6 ± 1.3 pp (10/0/0) | +1.7 ± 0.6 pp (5/0/5) | +3.0 ± 1.4 pp (8/1/1) | -0.2 ± 0.2 pp |

- **Approximately 66% of the Q1 performance gap disappears after scalar bias calibration at a
  Task-1 FPR cap of 2%** (`+8.6 pp` → `+2.9 pp`; ~73% at an FPR cap of 5%, where Q1 excess
  cross-task error falls from `+6.9 pp` to `+0.6 pp`).
- **Actual FPR audit**: because $b_\alpha = \max\{b : \mathrm{FPR}_1(b) \le \alpha\}$ is an
  upper-bound cap on discrete $N_1 = 500$ test images (step `0.2%`, ties stay in task 1),
  we verified the actual achieved Task-1 FPRs for both methods (`cil_subspace_tables.md`).
  They match to within `≤ 0.04 pp` across every cap—and are identically equal in `10/10`
  sequences at `0.5%` cap (`0.40%` vs `0.40%`) and `5%` cap (`5.00%` vs `5.00%`)—ruling out
  FPR-mismatch artifacts.
- **The remaining 2.3–2.9 pp Q1 gap across all FPR caps is consistent with a subspace-specific
  learning effect** (`+1.7 pp` within-task error `1 − TIL_2`, plus `+0.6` to `+1.2 pp`
  residual cross-task error, e.g., `+1.2 pp` at FPR cap ≤ 2%, 8/0/2). Because post-hoc
  calibration is observational rather than a causal intervention (and other representation or
  optimization differences could also contribute to the residual), Step 4 is still needed to
  test causality directly.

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
selection assigns zero weight to the lowest-novelty 30% (effectively Q1). Because post-hoc
calibration eliminates roughly two-thirds of Q1's gap while leaving a consistent residual
aligned with Hypothesis B, Step 4 provides the causal test: a class-balanced mixed-quota
intervention (retaining 10–30% low-novelty samples within the fixed 70% budget) to test
whether restoring Q1 coverage causally recovers task-2 accuracy without giving up novelty's
retention benefit.
