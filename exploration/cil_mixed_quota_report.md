# Step 4: Mixed high/low-novelty quota intervention: report

Branch `zihan-explore-gpm-cil`, exploratory. Causal intervention on the 10-sequence
two-task CIL setup (`randseq_s0` .. `randseq_s9`, pretrained ViT-B/16, 25-output CIL head,
50 task-2 epochs, 70% budget, exact class balance `k_c = 350` per class). New runs
(`mix_90_10`, `mix_80_20`, `mix_70_30` × `off`, `gpm 0.95` in
`results/nonlinear/cil_mixed_quota/`) were merged with `results/nonlinear/cil_logits/`
(`random_bal`, `novelty_bal`) after verifying exact per-sequence checkpoint parity
(`y_task1`, `y_task2`, and epoch-0 `novelty_task2`).
Figures: `cil_mixed_quota_ep50.png` (epoch 50), `cil_mixed_quota_ep15.png` (epoch 15).
All tables: `cil_mixed_quota_tables.md`.

![Mixed high/low-novelty quota dose-response at epoch 50](cil_mixed_quota_ep50.png)

## Experimental design

In Step 3a & 3b, scalar bias calibration removed roughly two-thirds of pure novelty's
`-8.6 pp` Q1 accuracy deficit under GPM 0.95, leaving a persistent `2.3–2.9 pp` residual
(plus a 10/10-sequence drop in shift-invariant $\mathrm{AUROC}_{Q1}$). To test causally
whether excluding low-novelty training examples drives this residual (Hypothesis B), we
partition each task-2 class (`N_c = 500`, budget `k_c = 350`) by epoch-0 norm-normalized
novelty into two strictly disjoint pools:

- **`high_pool`**: top 350 samples per class (exact `novelty_bal` pool),
- **`low_pool`**: bottom 150 samples per class (excluded by hard top-70% novelty).

At the fixed 70% budget and identical per-position class labels (hence identical minibatch
class composition under the shared SGD shuffle), we sweep the low-novelty quota:

| Strategy | High-pool / Low-pool per class | Share of `low_pool` included |
|---|---:|---:|
| `100/0` (`novelty_bal`) | 350 / 0 | 0.0% |
| `90/10` (`mix_90_10`) | 315 / 35 | 23.3% |
| `80/20` (`mix_80_20`) | 280 / 70 | 46.7% |
| `70/30` (`mix_70_30`) | 245 / 105 | 70.0% (stratified random) |
| `Bal. random` (`random_bal`) | ~245 / ~105 (unstratified) | ~70.0% |

## Main findings (epoch 50, 10 sequences)

### 1. Restoring low-novelty coverage causally repairs Q1 under GPM 0.95 (10/10 sequences)

Paired change relative to pure novelty (`strategy − 100/0 (Pure nov)`) under GPM 0.95:

| Strategy | Δ CIL_1 | Δ CIL_2 | Δ Q1 CIL_2 (b = 0) | Δ Q1 CIL_2 (FPR≤2%) | Δ Q1 AUROC | Δ Oracle b* | Δ GPM grad kept |
|---|---|---|---|---|---|---|---|
| `90/10` | -0.4 ± 0.2 pp | +1.4 ± 0.4 pp (9/0/1) | +4.6 ± 1.4 pp (8/0/2) | +2.2 ± 0.5 pp (10/0/0) | +0.0016 (10/0/0) | -0.468 | -0.008 (0/10/0) |
| `80/20` | -0.7 ± 0.3 pp | +2.4 ± 0.4 pp (10/0/0) | +7.8 ± 1.8 pp (10/0/0) | +2.6 ± 0.9 pp (9/1/0) | +0.0023 (10/0/0) | -0.821 | -0.011 (0/10/0) |
| `70/30` | -0.9 ± 0.4 pp | +2.8 ± 0.5 pp (10/0/0) | +9.2 ± 2.0 pp (10/0/0) | +3.4 ± 1.0 pp (10/0/0) | +0.0026 (10/0/0) | -0.790 | -0.012 (0/10/0) |
| `Bal. random` | -0.8 ± 0.4 pp | +2.6 ± 0.4 pp (10/0/0) | +8.6 ± 1.9 pp (10/0/0) | +2.9 ± 0.8 pp (9/0/1) | +0.0026 (10/0/0) | -0.961 | -0.010 (0/10/0) |

- **10% low-novelty quota (`90/10`, just 35 low-novelty images per class)** already recovers
  **53%** of Q1's uncorrected collapse (`0.823 → 0.870`), **76%** of Q1's FPR-calibrated
  deficit (`0.871 → 0.893`, **10/0/0 sequences**), and **62%** of Q1's shift-invariant
  $\mathrm{AUROC}_{Q1}$ loss (`0.9922 → 0.9938`, **10/0/0 sequences**), while reducing
  `CIL_1` by only `0.4 pp` (`0.978 → 0.974`, retaining `+0.5 pp` over `Bal. random`).
- **20% low-novelty quota (`80/20`)** recovers **91%** of Q1's uncorrected gap (`0.902` vs
  `0.909`), **100%** of Q1's within-task `TIL_2` (`0.943` vs `0.943`), **88%** of
  $\mathrm{AUROC}_{Q1}$ (`0.9945` vs `0.9948`, **10/0/0**), and **100%** of the oracle
  average CIL ceiling (`0.964` vs `0.964`, eliminating pure novelty's `-0.4 pp` ceiling drop).
- **`70/30` matches (and slightly exceeds) `Bal. random`** across every metric (`Q1 CIL_2`:
  `0.915` vs `0.909`, `Q1 AUROC`: `0.9948` vs `0.9948`, `GPM grad kept`: `0.068` vs `0.069`),
  confirming that our mutually exclusive pool partition is unbiased and that stratified
  sampling reduces between-pool variance.
- **Actual Task-1 FPR audit**: under the `FPR ≤ 2%` cap, actual achieved Task-1 FPRs are
  `2.00%`, `2.00%`, `2.00%`, `1.98%`, `1.98%` across the five strategies (`cil_mixed_quota_tables.md`),
  ruling out calibration-mismatch artifacts.

### 2. Sharp dissociation between GPM and No projection (Panels B and C)

- **Under GPM 0.95 (horizontal trajectory in Panel C)**: GPM already pins Task-1 stability
  at `CIL_1 ≈ 0.97–0.98`, leaving `< 1 pp` stability range across quotas. Here, restoring
  low-novelty samples monotonically repairs shift-invariant `Q1 AUROC` (`-0.26 pp → 0.00 pp`
  vs `Bal. random`, 10/10 sequences) with negligible change in `Q4 AUROC` (`+0.04 pp → 0.00 pp`),
  while moving the model cleanly right in plasticity (`CIL_2`: `0.930 → 0.958`).
- **Without projection (vertical trajectory in Panel C)**: restoring low-novelty samples
  monotonically erodes Task-1 `CIL_1` (`0.691 → 0.650 → 0.628 → 0.610`, **0/10/0** at every
  step) and pushes `Oracle b*` more negative (`-4.62 → -5.51`, toward Task 2), while
  **`Oracle Avg CIL` stays flat (`0.950 → 0.950 → 0.949 → 0.948`)** and `Q1 AUROC` does **not**
  improve (`-0.06 pp → -0.09 pp`), whereas `Q4 AUROC` declines (`+0.16 pp → -0.17 pp`).
- **Mechanistic interpretation**: Without GPM, unprojected gradients allow the backbone to
  generalize to Q1 even from high-novelty training examples, so novelty selection acts mainly
  as a **bias-mediated stability–plasticity knob** along a single oracle frontier. With GPM
  blocking updates along $V_1$, omitting low-novelty examples starves the projected optimizer
  of Q1 supervision, causing genuine, causally reversible subspace-specific under-learning.

### 3. Higher GPM gradient retention is a symptom of dropping Q1, not better learning (Panel D)

Across quotas `100/0 → 90/10 → 80/20 → 70/30`, mean GPM gradient energy retained **decreases
monotonically in 10/10 sequences** (`0.080 → 0.072 → 0.069 → 0.068`), while overall Task-2
CIL (`0.930 → 0.958`), Q1 CIL (`0.823 → 0.915`), Q1 AUROC, and Oracle Avg CIL (`0.960 → 0.965`)
all **increase monotonically**. This resolves the gradient-utility paradox from `cil_controls`:
selecting high-novelty samples passes more gradient through GPM precisely because it omits
samples whose gradients overlap $V_1$—the exact samples required to learn the shared-subspace
region Q1 under projection.

### 4. Epoch 15 vs epoch 50: early high-$\rho_a$ transient

![Mixed high/low-novelty quota dose-response at epoch 15](cil_mixed_quota_ep15.png)

At epoch 15 under GPM 0.95, adding low-novelty quota already repairs uncorrected `Q1 CIL_2`
monotonically (`0.686 → 0.722 → 0.754 → 0.759`, 9–10/10 sequences) while `Q1 TIL_2` and
`Q1 CIL_2 (FPR ≤ 2%)` are nearly flat (`~0.869` and `~0.822–0.829`). In Panel B at epoch 15,
`Δ AUROC_Q1` has a positive mean (`+0.24 pp`) despite being negative on **9/10 sequences**:
the single highest-similarity sequence (`randseq_s2`, $\rho_{a,12} = 0.605$) is still
under-converged at epoch 15 (`Q1 AUROC = 0.639` random vs `0.680` pure novelty), reflecting
pure novelty's temporary early-epoch gradient-throughput advantage before being overtaken on
all 10/10 sequences by epoch 50.

## Synthesis back to the paper's theory

These four steps connect sample-level subspace overlap back to the paper's task-similarity
framework:

1. **Without GPM (unconstrained SGD)**: novelty selection shifts the inter-task decision bias
   toward Task 1 (`Δb* ≈ +0.9`, `CIL_1 +8.3 pp`) while preserving the oracle trade-off ceiling.
2. **With GPM (orthogonal subspace protection)**: task-1 forgetting is already suppressed by
   the projector, so **hard** top-70% novelty selection (assigning weight `0` to the bottom
   30% shared-subspace samples) incurs a double penalty on Q1—global logit shift plus causal
   subspace-specific under-learning—that is absent from the paper's **soft-reweighting** linear
   theory (which retains positive weight $1 - \rho_a^2 > 0$ on shared-subspace samples).
3. **Practical takeaway**: when combining data selection with orthogonal gradient projection,
   maintaining a **10–20% low-novelty floor** (soft reweighting or mixed-quota sampling)
   eliminates subspace starvation while preserving most of novelty's early-stage retention
   margin.
