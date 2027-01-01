# Class-incremental 50-epoch run: five-task convergence & long-horizon retention (10 sequences)

Branch `zihan-explore-gpm-cil`, exploratory. 10 five-task CIFAR-100 sequences
(`randseq_s0` .. `randseq_s9`), pretrained ViT-B/16, 25-output CIL head (`--head class`),
trained on NVIDIA A100-PCIE-40GB GPUs across two parallel jobs on node `n04`:
- Base chains (`random`, `score_c_norm`): job `33981571`, 2 h 52 min, exit 0.
- GPM chains (`gpm_0.95`, `novelty_gpm_0.95`): job `33981572`, 3 h 52 min, exit 0.

Raw results: `results/nonlinear/cil_full_ep50/` (not tracked; includes per-epoch `mse_task1`,
`mse_current`, and `grad_kept`). All tables: `cil_full_ep50_tables.md`.
Figures: `cil_full_ep50_epochs_cil.png`, `cil_full_ep50_epochs_til.png`,
`cil_full_ep50_avg_cil.png`, `cil_full_ep50_avg_til.png`.

![Class-incremental learning curves over 5 tasks x 50 epochs](cil_full_ep50_epochs_cil.png)

![Task-incremental learning curves over 5 tasks x 50 epochs](cil_full_ep50_epochs_til.png)

## Motivation and setup

In the 15-epoch five-task run (`cil_full`), `GPM 0.95` and `Novelty + GPM 0.95` were still
climbing steeply at epoch 15 (especially on Tasks 3–5, where current-task TIL ended at
`91.1%`, `90.5%`, `82.7%` for GPM), and `Novelty + GPM 0.95` consistently led early in each
task before being overtaken by `GPM 0.95`. This run repeats the exact `cil_full` five-task
setup on `randseq_s0 .. randseq_s9` while extending Task 2–5 training from **15 to 50 epochs**
(Task 1 unchanged at 5 epochs; identical hyperparameters, 70% budget, global top-70% novelty,
GPM threshold 0.95). Task-1 training rows of the two scripts match identically across all 50
sequence-epochs (`0.986 ± 0.002`).

## Main findings (10 sequences)

### 1. GPM 0.95 catches up almost completely by epoch 50 — slow optimization, not a plasticity ceiling

Current-task accuracy across Stages 2–5 (epoch 15 → epoch 50, mean ± SEM):

| Stage | `Random` TIL (ep 50) | `GPM 0.95` TIL (ep 15 → 50) | `GPM 0.95` CIL (ep 15 → 50) | `Novelty + GPM` TIL (ep 15 → 50) | `Novelty + GPM` CIL (ep 15 → 50) | `Novelty + GPM` min class (lowest) |
|---|---|---|---|---|---|---|
| Task 2 | 0.973 ± 0.008 | 0.944 → **0.967** | 0.907 → **0.956** | 0.937 → 0.943 | 0.875 → 0.910 | 234 (22) |
| Task 3 | 0.990 ± 0.002 | 0.915 → **0.984** | 0.851 → **0.967** | 0.879 → 0.922 | 0.794 → 0.865 | 130 (20) |
| Task 4 | 0.987 ± 0.002 | 0.886 → **0.976** | 0.777 → **0.960** | 0.850 → 0.941 | 0.701 → 0.863 | 173 (68) |
| Task 5 | 0.989 ± 0.003 | 0.857 → **0.980** | 0.754 → **0.966** | 0.774 → 0.938 | 0.639 → 0.891 | 148 (**2**) |

- Even on **Task 5**, where GPM stores **49%** of backbone linear input dimensions and **57%**
  of readout dimensions and retains only **4.3%** of squared gradient energy, `GPM 0.95`
  recovers from `85.7%` TIL / `75.4%` CIL at epoch 15 to **`98.0%` TIL / `96.6%` CIL** at
  epoch 50—within `0.9 pp` of unprojected `Random` (`98.9%`).
- Thus, the severe Task 3–5 plasticity drop seen in `cil_full` was overwhelmingly **slow
  optimization under strong projection**, not an unreachable plasticity ceiling.

### 2. Long-horizon training exposes 5% GPM leakage forgetting — and reverses the 5-task Novelty + GPM verdict

Accuracy and forgetting after Task 5 (200 total task-2..5 epochs):

| Chain | `CIL_t1` | `CIL_past` (T1–4) | `CIL_cur` (T5) | **5-task Avg CIL** | `TIL_t1` | **5-task Avg TIL** | Avg CIL forgetting (T1–4) | Avg TIL forgetting (T1–4) |
|---|---|---|---|---|---|---|---|---|
| `Random` | 0.277 ± 0.052 | 0.510 ± 0.026 | 0.989 ± 0.003 | 0.606 ± 0.021 | 0.940 | 0.962 ± 0.004 | 0.474 ± 0.027 | 0.029 ± 0.004 |
| `Novelty` | 0.343 ± 0.052 | 0.575 ± 0.033 | 0.965 ± 0.019 | 0.653 ± 0.027 | 0.950 | 0.963 ± 0.005 | 0.406 ± 0.033 | 0.020 ± 0.003 |
| `GPM 0.95` | **0.753 ± 0.041** | 0.849 ± 0.019 | **0.966 ± 0.004** | 0.872 ± 0.015 | 0.945 | 0.957 ± 0.005 | **0.118 ± 0.019** | **0.027 ± 0.005** |
| `Novelty + GPM 0.95` | **0.917 ± 0.024** | **0.876 ± 0.019** | 0.891 ± 0.025 | **0.879 ± 0.014** | **0.978** | 0.944 ± 0.006 | **0.031 ± 0.016** | **0.003 ± 0.004** |

Paired `Novelty + GPM 0.95 − GPM 0.95` after Task 5:
- **Task-1 CIL**: **`+0.165 ± 0.036` (10/0/0)** — `GPM 0.95` leaks steadily from `0.968`
  (Task 2) → `0.890` (Task 3) → `0.815` (Task 4) → `0.753` (Task 5), with `frac_newest`
  rising to `11.8%` and Task-1 test MSE rising from `0.0022` to `0.0143`. `Novelty + GPM 0.95`
  holds Task-1 CIL at `0.982 → 0.981 → 0.972 → 0.917` (`frac_newest = 5.4%`, MSE `0.0055`).
- **Task-1 TIL**: **`+0.033 ± 0.008` (8/2/0)** (`0.978` vs `0.945`).
- **Average CIL forgetting (Tasks 1–4)**: **`-0.088 ± 0.020` (0/10/0)** — cutting GPM's
  long-horizon forgetting by **74%** (`11.8% → 3.1%`).
- **Average TIL forgetting (Tasks 1–4)**: **`-0.025 ± 0.006` (0/10/0)** — reducing GPM's
  TIL forgetting from `2.7%` (indistinguishable from unprojected `Random`'s `2.9%`) down to
  essentially zero (`0.3%`).
- **Reversal of the 15-epoch conclusion**: At 15 epochs (`cil_full`), `GPM 0.95` had barely
  started leaking (`CIL_t1 = 96.5%`), making `Novelty + GPM` appear strictly worse on 5-task
  average CIL (`-3.6 pp`, 27/30 worse). At 50 epochs, `Novelty + GPM` **overtakes `GPM 0.95`**
  by Task 5 (`87.9%` vs `87.2%`, `+0.6 pp`, 5/5/0; `CIL_past +2.7 pp`, 7/3/0) despite severe
  class-imbalance losses on Task 5 (`CIL_cur -7.5 pp`).

![Average CIL accuracy vs number of tasks learned](cil_full_ep50_avg_cil.png)

### 3. Early-faster / late-slower crossover recurs on every stage, confounded by class imbalance

Paired `Novelty + GPM 0.95 − GPM 0.95` on current-task learning curves:

| Stage | Peak early TIL gain (epoch) | Peak early CIL gain (epoch) | Last positive epoch (TIL / CIL) | Ep 50 TIL diff | Ep 50 CIL diff |
|---|---:|---:|---:|---:|---:|
| Task 2 | +5.3 pp (ep 4) | +8.4 pp (ep 2) | ep 12 / ep 11 | -2.4 pp | -4.6 pp |
| Task 3 | +4.9 pp (ep 3) | +8.6 pp (ep 3) | ep 8 / ep 9 | -6.2 pp | -10.2 pp |
| Task 4 | +5.7 pp (ep 4) | +6.7 pp (ep 3) | ep 10 / ep 10 | -3.5 pp | -9.6 pp |
| Task 5 | +3.3 pp (ep 4) | +8.8 pp (ep 6) | ep 8 / ep 9 | -4.1 pp | -7.5 pp |

- Across all four stages, `Novelty + GPM` learns faster during the first **8–12 epochs**
  (consistent with its higher retained gradient fraction: `0.083 vs 0.068` at Task 2 down to
  `0.046 vs 0.043` at Task 5), then falls behind `GPM 0.95` for epochs 13–50.
- **Important confounder**: because this run deliberately held global top-70% selection fixed
  to match `cil_full`, `Novelty + GPM` suffers severe class imbalance (smallest class drops
  to **22, 20, 68, and 2 images** on Tasks 2–5; e.g. `randseq_s3` Task 5 drops to `0.736`
  CIL). From our two-task controls (`cil_controls` and Step 4), both **class imbalance** and
  **Q1 subspace starvation** contribute to this late-epoch ceiling gap.

## Next step

This experiment reveals that **data selection and GPM are complementary over long training
horizons**: GPM alone leaks ~12% CIL forgetting across 200 nonlinear epochs, while global
novelty cuts that forgetting by 74% (`11.8% → 3.1%`) at the cost of current-task imbalance
and Q1 under-learning. The natural Step B is to add class-balanced (`novelty_bal_gpm_0.95`)
and mixed-quota (`mix80_20_gpm_0.95`) chains on these exact 10 sequences × 50 epochs (reusing
`gpm_0.95` and `novelty_gpm_0.95` via `--reuse`) to test whether eliminating class imbalance
and Q1 starvation preserves the long-horizon anti-leakage shield while recovering current-task
plasticity above 95%.
