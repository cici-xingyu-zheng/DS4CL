# Model-size sweep: ViT-Base vs ViT-Small vs ViT-Tiny at 50 epochs (Global & Class-Balanced)

Branch `zihan-explore-gpm-cil`, exploratory. Capacity sweep across three pretrained ViT
sizes on the exact same 10 five-task CIFAR-100 sequences (`randseq_s0` .. `randseq_s9`,
`--head class`, 25 outputs, `5 + 50 × 4` epochs, 70% budget, GPM energy threshold 0.95,
PCA rank scaled proportionally with feature width: `50 / 25 / 13`):

- **ViT-Base** (`vit_base_patch16_224`, 768d, 85.8M params, `pca_rank=50`): 4 global chains
  from `cil_full_ep50` (jobs `33981571` / `33981572`). Tables: `cil_full_ep50_tables.md`.
- **ViT-Small** (`vit_small_patch16_224`, 384d, 21.7M params, `pca_rank=25`): full 8 chains
  (global & class-balanced, with and without GPM 0.95; jobs `33982689`, `33982903`,
  `33982904`, reusing `gpm_0.95`). Tables: `cil_vit_small_ep50_tables.md`.
- **ViT-Tiny** (`vit_tiny_patch16_224`, 192d, 5.5M params, `pca_rank=13`): full 8 chains
  (global & class-balanced, with and without GPM 0.95; jobs `33982690`, `33982905`,
  `33982906`, reusing `gpm_0.95`). Tables: `cil_vit_tiny_ep50_tables.md`.

Raw results: `results/nonlinear/cil_full_ep50/`, `results/nonlinear/cil_vit_small_ep50/`,
`results/nonlinear/cil_vit_tiny_ep50/` (not tracked).

![ViT-Tiny CIL learning curves across all 8 chains](cil_vit_tiny_ep50_epochs_cil.png)

![ViT-Tiny TIL learning curves across all 8 chains](cil_vit_tiny_ep50_epochs_til.png)

## 1. Capacity scaling (Random vs GPM 0.95): ViT-Tiny unlocks true representation forgetting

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

After Task 5 (`10 sequences`):

| Chain | `CIL_t1` | `CIL_past` | `CIL_cur` | **5-task Avg CIL** | `TIL_t1` | `TIL_past` | `TIL_cur` | **5-task Avg TIL** | Avg CIL / TIL forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Random` | 0.068 | 0.192 | 0.969 | 0.347 | 0.809 | 0.874 | 0.969 | 0.893 | 76.7% / 8.5% |
| `Novelty` | 0.081 | 0.216 | 0.951 | 0.363 | 0.832 | 0.884 | 0.952 | 0.898 | 73.9% / 7.1% |
| `Bal. random` | 0.075 | 0.184 | 0.970 | 0.341 | 0.805 | 0.870 | 0.970 | 0.890 | 77.3% / 8.8% |
| **`Bal. novelty`** | 0.089 | **0.215** | 0.966 | **0.365** | **0.840** | **0.890** | 0.966 | **0.905** | 74.0% / **6.4%** |
| `GPM 0.95` | 0.428 | 0.482 | 0.698 | 0.525 | 0.877 | 0.785 | 0.729 | 0.774 | 33.7% / 4.8% |
| `Novelty + GPM 0.95` | **0.497** | 0.501 | 0.667 | 0.534 | **0.889** | 0.783 | 0.699 | 0.766 | **28.9%** / **3.2%** |
| `Bal. random + GPM 0.95` | 0.422 | 0.476 | 0.696 | 0.520 | 0.871 | 0.783 | 0.719 | 0.771 | 33.8% / 4.5% |
| **`Bal. novelty + GPM 0.95`** | 0.457 | **0.514** | 0.670 | **0.545** | 0.885 | **0.804** | 0.697 | **0.782** | 31.1% / 4.0% |

Key paired comparisons on `ViT-Tiny` (`mean ± SEM`, `pos/neg/eq`):
- **`Bal. novelty + GPM 0.95 − Bal. random + GPM 0.95`**:
  - **5-task Avg CIL**: **`+0.025 ± 0.005` (10/0/0)** — highest overall CIL among all 8 chains (`0.545`).
  - **5-task Avg TIL**: **`+0.012 ± 0.004` (10/0/0)** — highest TIL among all GPM chains (`0.782`).
  - **Earlier-task TIL (`TIL_past`)**: **`+0.020 ± 0.005` (10/0/0)**; `TIL_t1`: **`+0.014 ± 0.004` (9/1/0)**; `CIL_past`: **`+0.038 ± 0.010` (9/1/0)**; Avg CIL forgetting: **`-0.027 ± 0.010` (2/8/0)**.
  - **Faster new-task learning on Tasks 3 & 4**: `TIL_cur` leads by `+3.4 pp` (`0.805` vs `0.771`) on Task 3 and `+2.4 pp` (`0.764` vs `0.740`) on Task 4.
- **`Bal. novelty − Bal. random` (unprojected)**:
  - Once representation forgetting is non-trivial (`8.8%` TIL forgetting), class-balanced novelty **genuinely protects feature representations**, not just readout logit bias: `TIL_t1` **`+0.035 ± 0.020` (7/3/0)** (`0.840` vs `0.805`), `TIL_past` **`+0.021 ± 0.010` (7/3/0)**, 5-task Avg TIL **`+0.016 ± 0.008` (7/3/0)**, Avg TIL forgetting **`-0.023 ± 0.010`** (`8.8% → 6.4%`), and 5-task Avg CIL **`+0.024 ± 0.010` (8/2/0)**.

## 3. ViT-Small (all 8 chains): Balancing eliminates novelty's plasticity loss and dominates GPM across Tasks 3–5

![ViT-Small CIL learning curves across all 8 chains](cil_vit_small_ep50_epochs_cil.png)

![ViT-Small TIL learning curves across all 8 chains](cil_vit_small_ep50_epochs_til.png)

After Task 5 (`10 sequences`):

| Chain | `CIL_t1` | `CIL_past` | `CIL_cur` | **5-task Avg CIL** | `TIL_t1` | `TIL_past` | `TIL_cur` | **5-task Avg TIL** | Avg CIL / TIL forgetting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Random` | 0.154 | 0.333 | 0.984 | 0.463 | 0.962 | 0.963 | 0.984 | 0.968 | 64.4% / 1.3% |
| `Novelty` | 0.214 | 0.386 | 0.964 | 0.502 | 0.966 | 0.964 | 0.964 | 0.964 | 59.0% / 1.2% |
| `Bal. random` | 0.172 | 0.349 | 0.985 | 0.476 | 0.961 | 0.963 | 0.985 | 0.967 | 62.8% / 1.4% |
| `Bal. novelty` | 0.201 | 0.372 | 0.979 | 0.494 | 0.965 | 0.963 | 0.979 | 0.966 | 60.3% / 1.2% |
| `GPM 0.95` | 0.878 | 0.844 | 0.744 | 0.824 | 0.952 | 0.917 | 0.822 | 0.898 | 3.9% / 0.7% |
| `Novelty + GPM 0.95` | **0.931** | 0.822 | 0.660 | 0.790 | **0.966** | 0.901 | 0.763 | 0.873 | **1.9%** / **0.0%** |
| `Bal. random + GPM 0.95` | 0.880 | 0.847 | 0.742 | 0.826 | 0.954 | 0.920 | 0.820 | 0.900 | 3.8% / 0.7% |
| **`Bal. novelty + GPM 0.95`** | 0.906 | **0.849** | **0.743** | **0.828** | 0.958 | **0.921** | **0.838** | **0.904** | 3.1% / 0.6% |

Key paired comparisons on `ViT-Small`:
- **Removing class imbalance completely fixes novelty's plasticity penalty (`Bal. novelty + GPM − Novelty + GPM`)**:
  5-task Avg CIL **`+0.039 ± 0.006` (10/0/0)**, 5-task Avg TIL **`+0.031 ± 0.008` (9/1/0)**, Task-5 `CIL_cur` **`+0.082 ± 0.027`**, `TIL_cur` **`+0.075 ± 0.023` (9/1/0)**.
- **No late-epoch crossover on Tasks 3–5 (`Bal. novelty + GPM` vs `GPM 0.95` / `Bal. random + GPM`)**:
  In the lower TIL panel above, `Bal. novelty + GPM 0.95` (green) stays **strictly above** `GPM 0.95` (purple) and `Bal. random + GPM 0.95` (pink) across all 50 epochs of Tasks 3, 4, and 5 (`TIL_cur +1.6–1.8 pp` at Task 5), while simultaneously improving Task-1 CIL (`+0.027 ± 0.009`, **10/0/0** vs `GPM 0.95`), 5-task Avg CIL (`+0.004 ± 0.003`, 7/3/0), and 5-task Avg TIL (`+0.006 ± 0.002`, 8/2/0).

## Synthesis

1. **Class-balanced novelty and GPM are strictly synergistic when capacity is constrained or training is long**: global novelty's poor multi-task GPM average (`-3.4 pp` on ViT-Small, `-3.6 pp` in 15-epoch `cil_full`) was driven by class imbalance (`min_class` dropping to `2–6` images). Once classes are balanced (`Bal. novelty + GPM 0.95`), it becomes the **top-performing GPM method on both ViT-Small (`0.828` CIL / `0.904` TIL) and ViT-Tiny (`0.545` CIL / `0.782` TIL, beating `Bal. random + GPM` in 10/10 sequences on both metrics)**.
2. **Novelty protects representations, not only logit bias**: on ViT-Tiny where true representation forgetting reaches `8.8%` TIL, `Bal. novelty` cuts TIL forgetting to `6.4%` without GPM (`TIL_t1 +3.5 pp`) and boosts `TIL_past` by `+2.0 pp` (10/0/0) with GPM.
3. **Next**: completing the symmetric 4 class-balanced chains on `ViT-Base` (`cil_full_ep50`, reusing `gpm_0.95` and `novelty_gpm_0.95`) will give a complete 3-capacity × 8-chain grid.
