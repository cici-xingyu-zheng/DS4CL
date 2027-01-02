# Class-incremental 50-epoch run: five-task convergence, long-horizon retention & class-balanced GPM (10 sequences)

Branch `zihan-explore-gpm-cil`, exploratory. 10 five-task CIFAR-100 sequences
(`randseq_s0` .. `randseq_s9`), pretrained ViT-B/16 (`768d`, 85.8M params, `pca_rank=50`),
25-output CIL head (`--head class`), `5 + 50 × 4` epochs, 70% budget, GPM energy threshold
0.95. All 8 chains (global & class-balanced, with and without GPM 0.95) trained on NVIDIA
A100-PCIE-40GB GPUs across four jobs:
- Global chains (`random`, `score_c_norm`, `gpm_0.95`, `novelty_gpm_0.95`): jobs
  `33981571` / `33981572` on `n04` (2 h 52 min / 3 h 52 min, exit 0).
- Class-balanced chains (`random_bal`, `score_c_norm_bal`, `random_bal_gpm_0.95`,
  `novelty_bal_gpm_0.95`): jobs `33982961` / `33982962` on `n11` / `n12` (2 h 53 min /
  3 h 53 min, exit 0; reusing `gpm_0.95` and `novelty_gpm_0.95`, Task-1 parity verified
  identically across all 50 sequence-epochs: `0.986 ± 0.002`).

Raw results: `results/nonlinear/cil_full_ep50/` (not tracked; includes per-epoch `mse_task1`,
`mse_current`, and `grad_kept`). All tables: `cil_full_ep50_tables.md`.
Figures: `cil_full_ep50_epochs_cil.png`, `cil_full_ep50_epochs_til.png`,
`cil_full_ep50_avg_cil.png`, `cil_full_ep50_avg_til.png`.

![Class-incremental learning curves across all 8 chains over 5 tasks x 50 epochs](cil_full_ep50_epochs_cil.png)

![Task-incremental learning curves across all 8 chains over 5 tasks x 50 epochs](cil_full_ep50_epochs_til.png)

## Main findings (10 sequences, after Task 5)

### 1. Summary across all 8 chains (`5 + 50 × 4` epochs)

| Chain | `CIL_t1` | `CIL_past` (T1–4) | `CIL_cur` (T5) | **5-task Avg CIL** | `TIL_t1` | `TIL_past` | `TIL_cur` | **5-task Avg TIL** | Avg CIL / TIL forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Random` | 0.277 | 0.510 | 0.989 | 0.606 | 0.940 | 0.955 | 0.989 | 0.962 | 47.4% / 2.9% |
| `Novelty` | 0.343 | 0.575 | 0.965 | 0.653 | 0.950 | 0.962 | 0.966 | 0.963 | 40.6% / 2.0% |
| `Bal. random` | 0.280 | 0.516 | 0.989 | 0.611 | 0.926 | 0.952 | 0.989 | 0.959 | 46.8% / 3.2% |
| `Bal. novelty` | 0.303 | 0.550 | 0.984 | 0.637 | 0.945 | 0.956 | 0.985 | 0.962 | 43.1% / 2.5% |
| `GPM 0.95` | 0.753 | 0.849 | 0.966 | 0.872 | 0.945 | 0.951 | 0.980 | 0.957 | 11.8% / 2.7% |
| `Novelty + GPM 0.95` | **0.917** | 0.876 | 0.891 | 0.879 | **0.978** | 0.945 | 0.938 | 0.944 | **3.1%** / **0.3%** |
| `Bal. random + GPM 0.95` | 0.755 | 0.850 | 0.962 | 0.872 | 0.941 | 0.949 | 0.978 | 0.955 | 11.7% / 2.9% |
| **`Bal. novelty + GPM 0.95`** | 0.852 | **0.887** | 0.930 | **0.896** | 0.965 | **0.959** | 0.961 | **0.959** | **5.9%** / **1.5%** |

### 2. GPM 0.95 catches up by epoch 50 — slow optimization, not a plasticity ceiling

Even on Task 5 (49% backbone / 57% readout subspace filled, `4.3%` gradient retained),
`GPM 0.95` recovers from `85.7%` TIL / `75.4%` CIL at epoch 15 to **`98.0%` TIL / `96.6%`
CIL** at epoch 50 (within `0.9 pp` of `Random`'s `98.9%`). Thus, the Task 3–5 plasticity
drop seen in 15-epoch `cil_full` was overwhelmingly slow optimization under projection.

### 3. Long-horizon training exposes 5% GPM leakage — and `Bal. novelty + GPM 0.95` is #1 overall (`0.896` CIL / `0.959` TIL)

![Average CIL accuracy vs number of tasks learned](cil_full_ep50_avg_cil.png)

- Over 200 task-2..5 epochs, `GPM 0.95` leaks steadily (`CIL_t1`: `0.968 → 0.890 → 0.815 →
  0.753`; average CIL forgetting `11.8%`, TIL forgetting `2.7%`).
- **Global `Novelty + GPM 0.95`** cuts CIL forgetting by 74% (`11.8% → 3.1%`, 0/10/0) and
  holds `CIL_t1 = 0.917` (`+16.5 pp`, 10/0/0), overtaking `GPM 0.95` on 5-task Avg CIL
  (`0.879` vs `0.872`), but suffers severe class-imbalance losses on new tasks (`min_class`
  down to 2 images; `CIL_cur = 0.891`, `TIL_cur = 0.938`).
- **`Bal. novelty + GPM 0.95` combines the best of both worlds** (eliminating class
  imbalance while preserving novelty's long-horizon anti-leakage shield):
  - **Highest 5-task Avg CIL (`0.896 ± 0.011`) and highest GPM 5-task Avg TIL (`0.959 ± 0.004`)**,
    leading `GPM 0.95` from Task 3 onward (`0.939 vs 0.935` → `0.921 vs 0.907` → `0.896 vs 0.872`).
  - Paired vs `GPM 0.95`: **Avg CIL `+0.023 ± 0.010` (8/2/0)**, `CIL_t1` **`+0.099 ± 0.018`
    (10/0/0)**, `CIL_past` **`+0.038 ± 0.014` (9/1/0)** (beating GPM on every earlier task
    T1–T4), Avg CIL forgetting halved (`11.8% → 5.9%`, **`-0.059 ± 0.015`, 0/10/0**), Avg TIL
    forgetting halved (`2.7% → 1.5%`, `-0.013 ± 0.004`, 1/9/0).
  - Paired vs `Bal. random + GPM 0.95`: **Avg CIL `+0.024 ± 0.012` (7/3/0)**, `CIL_t1`
    **`+0.097 ± 0.022` (9/1/0)**, Avg CIL forgetting **`-0.058 ± 0.018` (1/9/0)**, Avg TIL
    forgetting **`-0.014 ± 0.005` (1/9/0)**.
  - Paired vs global `Novelty + GPM 0.95`: **Avg CIL `+0.017 ± 0.012` (7/3/0)**, **Avg TIL
    `+0.015 ± 0.004` (8/2/0)**, restoring Task-5 plasticity (`CIL_cur`: `0.891 → 0.930`,
    `TIL_cur`: `0.938 → 0.961`, reducing runs with `TIL < 0.90` from 8/40 to 1/40).

### 4. Early-faster / late-slower crossover under GPM

Across Tasks 2–5, global `Novelty + GPM 0.95` leads `GPM 0.95` during epochs 1–10 (`+3.3` to
`+5.7 pp` TIL, `+6.7` to `+8.8 pp` CIL) before crossing below due to class imbalance and Q1
under-learning. Balancing classes (`Bal. novelty + GPM 0.95`) closes most of the late-epoch
TIL gap (`0.961–0.979` vs `0.967–0.983` for `Bal. random + GPM`), leaving only the smaller
`~3 pp` late-epoch Q1/logit CIL gap that is far outweighed over 5 tasks by the `+9.7 pp`
Task-1 anti-leakage gain.

See `cil_model_size_ep50_report.md` for the complete `3 capacities (ViT-Base / Small / Tiny)
× 8 chains` comparison.
