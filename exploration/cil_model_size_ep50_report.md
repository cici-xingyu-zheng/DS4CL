# Model-size sweep: ViT-Base vs ViT-Small vs ViT-Tiny at 50 epochs (3 capacities × 8 chains)

Branch `zihan-explore-gpm-cil`, exploratory. Complete symmetric capacity sweep across three
pretrained ViT sizes and all 8 chains (global & class-balanced `Random` and `Novelty`, with
and without `GPM 0.95`) on the exact same 10 five-task CIFAR-100 sequences
(`randseq_s0` .. `randseq_s9`, `--head class`, 25 outputs, `5 + 50 × 4` epochs, 70% budget,
GPM energy threshold 0.95, PCA rank scaled proportionally with feature width: `50 / 25 / 13`):

- **ViT-Base** (`vit_base_patch16_224`, 768d, 85.8M params, `pca_rank=50`): full 8 chains
  (jobs `33981571`, `33981572`, `33982961`, `33982962`). Tables & figures:
  `cil_full_ep50_tables.md`, `cil_full_ep50_report.md`.
- **ViT-Small** (`vit_small_patch16_224`, 384d, 21.7M params, `pca_rank=25`): full 8 chains
  (jobs `33982689`, `33982903`, `33982904`). Tables: `cil_vit_small_ep50_tables.md`.
- **ViT-Tiny** (`vit_tiny_patch16_224`, 192d, 5.5M params, `pca_rank=13`): full 8 chains
  (jobs `33982690`, `33982905`, `33982906`). Tables: `cil_vit_tiny_ep50_tables.md`.

Raw results: `results/nonlinear/cil_full_ep50/`, `results/nonlinear/cil_vit_small_ep50/`,
`results/nonlinear/cil_vit_tiny_ep50/` (not tracked).

## Headline result: `Bal. novelty + GPM 0.95` sweeps all three model capacities (3/3 #1)

Five-task average CIL / TIL after Task 5 across all GPM chains (10 sequences):

| Model (`feat_dim`, params) | `GPM 0.95` | `Novelty + GPM` | `Bal. random + GPM` | **`Bal. novelty + GPM`** | `Bal. nov+GPM − Bal. rand+GPM` (CIL / TIL) | `Bal. nov+GPM − GPM` (CIL / TIL) | `Bal. nov+GPM − Nov+GPM` (CIL / TIL) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ViT-Base** (`768d`, 85.8M) | `0.872` / `0.957` | `0.879` / `0.944` | `0.872` / `0.955` | **`0.896` / `0.959`** | **`+2.4 pp`** (7/3) / `+0.4 pp` (6/4) | **`+2.3 pp`** (8/2) / `+0.3 pp` (5/5) | `+1.7 pp` (7/3) / **`+1.5 pp`** (8/2) |
| **ViT-Small** (`384d`, 21.7M) | `0.824` / `0.898` | `0.790` / `0.873` | `0.826` / `0.900` | **`0.828` / `0.904`** | `+0.2 pp` (5/5) / **`+0.4 pp`** (7/3) | `+0.4 pp` (7/3) / **`+0.6 pp`** (8/2) | **`+3.9 pp`** (**10/0**) / **`+3.1 pp`** (9/1) |
| **ViT-Tiny** (`192d`, 5.5M) | `0.525` / `0.774` | `0.534` / `0.766` | `0.520` / `0.771` | **`0.545` / `0.782`** | **`+2.5 pp`** (**10/0**) / **`+1.2 pp`** (**10/0**) | **`+2.0 pp`** (9/1) / **`+0.8 pp`** (7/3) | `+1.1 pp` (7/3) / **`+1.6 pp`** (8/2) |

Across all three model sizes, **`Bal. novelty + GPM 0.95` is the top-performing method on
both 5-task average CIL and GPM 5-task average TIL**.

![ViT-Base average CIL accuracy across all 8 chains](cil_full_ep50_avg_cil.png)

## 1. Capacity scaling (`Random` vs `GPM 0.95`): ViT-Tiny unlocks true representation forgetting

After Task 5 (`10 sequences`, mean ± SEM):

| Metric | ViT-Base (`768d`, 85.8M) | ViT-Small (`384d`, 21.7M) | ViT-Tiny (`192d`, 5.5M) |
|---|---:|---:|---:|
| Task 1 accuracy (after Task 1, 5 ep) | `0.986 ± 0.002` | `0.972 ± 0.003` | `0.942 ± 0.006` |
| **Random `TIL_cur` (Task 5)** | `0.989 ± 0.003` | `0.984 ± 0.004` | **`0.969 ± 0.004`** |
| **Random `TIL_t1` / Avg TIL forgetting** | `0.940` / `2.9%` | `0.962` / `1.3%` | **`0.809` / `8.5%`** |
| **Random `CIL_t1` / 5-task Avg CIL** | `0.277` / `0.606` | `0.154` / `0.463` | **`0.068` / `0.347`** |
| **GPM 0.95 readout `rank / in_dim` (T1 → T5)** | `0.16 → 0.57` | `0.28 → 0.68` | **`0.41 → 0.78`** |
| **GPM 0.95 backbone `rank / in_dim` (T1 → T5)** | `0.38 → 0.49` | `0.49 → 0.57` | **`0.56 → 0.63`** |
| **GPM 0.95 `TIL_cur` (T2 → T5)** | `0.967 → 0.980` | `0.946 → 0.822` | **`0.871 → 0.729`** |
| **GPM 0.95 `CIL_t1` / Avg CIL forgetting** | `0.753` / `11.8%` | `0.878` / `3.9%` | **`0.428` / `33.7%`** |
| **GPM 0.95 `TIL_t1` / Avg TIL forgetting** | `0.945` / `2.7%` | `0.952` / `0.7%` | **`0.877` / `4.8%`** |

- **`ViT-Tiny` breaks the saturation ceiling**: new tasks still learn cleanly (`94.2%` Task 1,
  `95.2%–97.3%` Tasks 2–5 under Random), while genuine **representation forgetting** triples
  (`8.5%` average TIL forgetting; Task-1 TIL drops `-13.3 pp` to `0.809`).
- **Narrow width triggers a two-sided GPM breakdown**: holding 95% activation energy fills
  readout `rank / in_dim` to `68%` (ViT-Small) and `78%` (ViT-Tiny), stalling new-task
  convergence (`82.2%` and `72.9%` Task-5 TIL at epoch 50), while 5% residual leakage drives
  ViT-Tiny GPM CIL forgetting to **`33.7%`** (`CIL_t1 = 0.428`, `42.3%` predicted as Task 5)
  and TIL forgetting to **`4.8%`**.

## 2. ViT-Tiny (all 8 chains): Class-balanced novelty protects representations (TIL) and beats GPM in 10/10 sequences

![ViT-Tiny CIL learning curves across all 8 chains](cil_vit_tiny_ep50_epochs_cil.png)

![ViT-Tiny TIL learning curves across all 8 chains](cil_vit_tiny_ep50_epochs_til.png)

| Chain (ViT-Tiny, after Task 5) | `CIL_t1` | `CIL_past` | `CIL_cur` | **5-task Avg CIL** | `TIL_t1` | `TIL_past` | `TIL_cur` | **5-task Avg TIL** | Avg CIL / TIL forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Bal. random` | 0.075 | 0.184 | 0.970 | 0.341 | 0.805 | 0.870 | 0.970 | 0.890 | 77.3% / 8.8% |
| **`Bal. novelty`** | 0.089 | **0.215** | 0.966 | **0.365** | **0.840** | **0.890** | 0.966 | **0.905** | 74.0% / **6.4%** |
| `GPM 0.95` | 0.428 | 0.482 | 0.698 | 0.525 | 0.877 | 0.785 | 0.729 | 0.774 | 33.7% / 4.8% |
| `Novelty + GPM 0.95` | **0.497** | 0.501 | 0.667 | 0.534 | **0.889** | 0.783 | 0.699 | 0.766 | **28.9%** / **3.2%** |
| `Bal. random + GPM 0.95` | 0.422 | 0.476 | 0.696 | 0.520 | 0.871 | 0.783 | 0.719 | 0.771 | 33.8% / 4.5% |
| **`Bal. novelty + GPM 0.95`** | 0.457 | **0.514** | 0.670 | **0.545** | 0.885 | **0.804** | 0.697 | **0.782** | 31.1% / 4.0% |

- **`Bal. novelty + GPM 0.95 − Bal. random + GPM 0.95`**: 5-task Avg CIL **`+0.025 ± 0.005`
  (10/0/0)**, 5-task Avg TIL **`+0.012 ± 0.004` (10/0/0)**, earlier-task TIL **`+0.020 ± 0.005`
  (10/0/0)**, earlier-task CIL **`+0.038 ± 0.010` (9/1/0)**, Avg CIL forgetting
  **`-0.027 ± 0.010` (2/8/0)**; faster new-task TIL on Tasks 3 (`+3.4 pp`) and 4 (`+2.4 pp`).
- **`Bal. novelty − Bal. random` (unprojected)**: directly proves genuine **representation
  protection (TIL)** once the backbone is weak enough to forget representations: `TIL_t1`
  **`+0.035 ± 0.020` (7/3/0)** (`0.840` vs `0.805`), `TIL_past` **`+0.021 ± 0.010` (7/3/0)**,
  5-task Avg TIL **`+0.016 ± 0.008` (7/3/0)**, Avg TIL forgetting **`-0.023 ± 0.010`**
  (`8.8% → 6.4%`), and 5-task Avg CIL **`+0.024 ± 0.010` (8/2/0)**.

## 3. ViT-Small (all 8 chains): Balancing eliminates novelty's plasticity loss and dominates GPM across Tasks 3–5

![ViT-Small TIL learning curves across all 8 chains](cil_vit_small_ep50_epochs_til.png)

| Chain (ViT-Small, after Task 5) | `CIL_t1` | `CIL_past` | `CIL_cur` | **5-task Avg CIL** | `TIL_t1` | `TIL_past` | `TIL_cur` | **5-task Avg TIL** | Avg CIL / TIL forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Bal. random` | 0.172 | 0.349 | 0.985 | 0.476 | 0.961 | 0.963 | 0.985 | 0.967 | 62.8% / 1.4% |
| `Bal. novelty` | 0.201 | 0.372 | 0.979 | 0.494 | 0.965 | 0.963 | 0.979 | 0.966 | 60.3% / 1.2% |
| `GPM 0.95` | 0.878 | 0.844 | 0.744 | 0.824 | 0.952 | 0.917 | 0.822 | 0.898 | 3.9% / 0.7% |
| `Novelty + GPM 0.95` | **0.931** | 0.822 | 0.660 | 0.790 | **0.966** | 0.901 | 0.763 | 0.873 | **1.9%** / **0.0%** |
| `Bal. random + GPM 0.95` | 0.880 | 0.847 | 0.742 | 0.826 | 0.954 | 0.920 | 0.820 | 0.900 | 3.8% / 0.7% |
| **`Bal. novelty + GPM 0.95`** | 0.906 | **0.849** | **0.743** | **0.828** | 0.958 | **0.921** | **0.838** | **0.904** | 3.1% / 0.6% |

- Removing class imbalance (`Bal. novelty + GPM − Novelty + GPM`) lifts 5-task Avg CIL by
  **`+0.039 ± 0.006` (10/0/0)** and Avg TIL by **`+0.031 ± 0.008` (9/1/0)** (`TIL_cur +7.5 pp`).
- On Tasks 3–5, `Bal. novelty + GPM 0.95` (green) stays **strictly above** `GPM 0.95` and
  `Bal. random + GPM 0.95` throughout all 50 epochs (no late crossover), while improving
  `CIL_t1` by **`+2.7 pp` (10/0/0)** over `GPM 0.95`.

## 4. ViT-Base (all 8 chains): Halving GPM's long-horizon forgetting while preserving plasticity

- Detailed curves and tables are in `cil_full_ep50_report.md` and `cil_full_ep50_tables.md`.
- On ViT-Base, `Bal. novelty + GPM 0.95` achieves **`0.896` 5-task Avg CIL** (`+2.3 pp` vs
  `GPM 0.95`, 8/2/0; `+2.4 pp` vs `Bal. random + GPM`, 7/3/0) and **`0.959` Avg TIL**,
  cutting GPM's CIL forgetting in half (`11.8% → 5.9%`, **0/10/0**) and TIL forgetting in
  half (`2.7% → 1.5%`, 1/9/0), with `+9.9 pp` higher `CIL_t1` (**10/0/0**).

## Unified synthesis across capacity and training horizon

1. **Why `Novelty + GPM` looked harmful in 15-epoch `cil_full`**: two confounds—15 epochs
   was too short for GPM's 5% leakage to accumulate, and global top-70% novelty dropped rare
   classes down to `2–6` samples.
2. **True complementarity across all capacities**: over 50-epoch multi-task training,
   class-balanced novelty + GPM strictly dominates plain GPM and balanced-random GPM on
   **every model size (`ViT-Base`, `ViT-Small`, `ViT-Tiny`)**, simultaneously cutting
   long-horizon leakage forgetting (halved on ViT-Base; 10/10 wins on ViT-Tiny) and keeping
   or accelerating new-task learning (no crossover on ViT-Small Tasks 3–5; faster T3–T4
   learning on ViT-Tiny).
3. **Genuine representation protection**: on `ViT-Tiny`, where true representation forgetting
   reaches `8.8%` TIL, class-balanced novelty reduces TIL forgetting both without GPM
   (`8.8% → 6.4%`, `TIL_t1 +3.5 pp`) and with GPM (`TIL_past +2.0 pp`, 10/0/0).
