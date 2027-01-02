# Model-size sweep (Round 1): ViT-Base vs ViT-Small vs ViT-Tiny at 50 epochs

Branch `zihan-explore-gpm-cil`, exploratory. Round 1 of the capacity sweep tests `Random`
and `GPM 0.95` across three pretrained ViT sizes on the exact same 10 five-task CIFAR-100
sequences (`randseq_s0` .. `randseq_s9`, `--head class`, 25 outputs, `5 + 50 × 4` epochs,
70% budget, GPM energy threshold 0.95, PCA rank scaled proportionally with feature width:
`50 / 25 / 13`):

- **ViT-Base** (`vit_base_patch16_224`, 768d, 85.8M params, `pca_rank=50`): reused from
  `cil_full_ep50` (jobs `33981571` / `33981572`).
- **ViT-Small** (`vit_small_patch16_224`, 384d, 21.7M params, `pca_rank=25`): job
  `33982689`, A100 node `n04`, 1 h 22 min, exit 0. Tables: `cil_vit_small_ep50_tables.md`.
- **ViT-Tiny** (`vit_tiny_patch16_224`, 192d, 5.5M params, `pca_rank=13`): job
  `33982690`, A100 node `n04`, 1 h 07 min, exit 0. Tables: `cil_vit_tiny_ep50_tables.md`.

Raw results: `results/nonlinear/cil_full_ep50/`, `results/nonlinear/cil_vit_small_ep50/`,
`results/nonlinear/cil_vit_tiny_ep50/` (not tracked).

![ViT-Tiny TIL learning curves over 5 tasks x 50 epochs](cil_vit_tiny_ep50_epochs_til.png)

![ViT-Tiny CIL learning curves over 5 tasks x 50 epochs](cil_vit_tiny_ep50_epochs_cil.png)

## Motivation

On `ViT-Base`, ImageNet pretraining is strong enough that even unprojected `Random` retains
`94.0%` Task-1 TIL after 5 tasks (`2.9%` average TIL forgetting), concentrating almost all
forgetting in readout logit competition (CIL) rather than representation drift (TIL). Round
1 sweeps model capacity (`Base → Small → Tiny`) while keeping architecture (ViT),
normalization (LayerNorm), and GPM mechanics (`nn.Linear` projection) identical, to test
two prerequisites before adding class-balanced novelty in Round 2:
1. Does a weaker backbone exhibit substantial **representation (TIL) forgetting**?
2. Can the weaker backbone still learn each incoming task thoroughly?

## Side-by-side summary (after Task 5, 10 sequences, mean ± SEM)

| Metric | ViT-Base (`768d`, 85.8M) | ViT-Small (`384d`, 21.7M) | ViT-Tiny (`192d`, 5.5M) |
|---|---:|---:|---:|
| Task 1 accuracy (after Task 1, 5 ep) | `0.986 ± 0.002` | `0.972 ± 0.003` | `0.942 ± 0.006` |
| **Random `TIL_cur` (Task 5)** | `0.989 ± 0.003` | `0.984 ± 0.004` | **`0.969 ± 0.004`** |
| **Random `TIL_t1` (after Task 5)** | `0.940 ± 0.014` | `0.962 ± 0.005` | **`0.809 ± 0.013`** |
| **Random Avg TIL forgetting (T1–4)** | `0.029 ± 0.004` | `0.013 ± 0.003` | **`0.085 ± 0.008`** |
| **Random `CIL_t1` / 5-task Avg CIL** | `0.277` / `0.606` | `0.154` / `0.463` | **`0.068` / `0.347`** |
| **GPM 0.95 readout `rank / in_dim` (T1 → T5)** | `0.16 → 0.57` | `0.28 → 0.68` | **`0.41 → 0.78`** |
| **GPM 0.95 backbone `rank / in_dim` (T1 → T5)** | `0.38 → 0.49` | `0.49 → 0.57` | **`0.56 → 0.63`** |
| **GPM 0.95 `TIL_cur` (T2 → T5)** | `0.967 → 0.980` | `0.946 → 0.822` | **`0.871 → 0.729`** |
| **GPM 0.95 `CIL_t1` / Avg CIL forgetting** | `0.753` / `11.8%` | `0.878` / `3.9%` | **`0.428` / `33.7%`** |
| **GPM 0.95 `TIL_t1` / Avg TIL forgetting** | `0.945` / `2.7%` | `0.952` / `0.7%` | **`0.877` / `4.8%`** |
| **GPM 0.95 5-task Avg CIL / Avg TIL** | `0.872` / `0.957` | `0.824` / `0.898` | **`0.525` / `0.774`** |

## Key findings

### 1. ViT-Tiny achieves the desired non-saturated representation-forgetting regime
- **New tasks still learn cleanly**: under `Random`, ViT-Tiny learns Task 1 to `94.2%` in 5
  epochs and Tasks 2–5 to `95.2%`, `97.3%`, `96.6%`, `96.9%` TIL.
- **Substantial representation forgetting emerges**: `Random` Task-1 TIL drops **`13.3 pp`**
  (`94.2% → 80.9%`), average TIL forgetting triples to **`8.5%`** (vs `2.9%` on ViT-Base),
  and Task-1 CIL collapses to **`6.8%`** (`76.7%` average CIL forgetting).
- On `ViT-Small`, unprojected TIL forgetting is slightly lower than ViT-Base (`1.3%` vs
  `2.9%`, likely reflecting `timm`'s AugReg pretraining recipe for `vit_small_patch16_224`),
  while CIL forgetting is much steeper (`64.4%` vs `47.4%`).

### 2. Smaller width exposes a two-sided breakdown of GPM 0.95
- **Subspace saturation stalls plasticity**: as feature width shrinks (`768 → 384 → 192`),
  holding 95% activation energy consumes a much larger share of every layer's dimensions—by
  Task 5, readout `rank / in_dim` reaches **`68%`** on ViT-Small and **`78%`** on ViT-Tiny
  (backbone linear layers `57%` and `63%`). Consequently, unlike ViT-Base (which catches up
  to `98.0%` TIL by epoch 50), `GPM 0.95` on ViT-Small (`82.2%` T5 TIL) and ViT-Tiny
  (`72.9%` T5 TIL) is still rising steeply and unconverged at epoch 50.
- **Long-horizon 5% leakage becomes severe on ViT-Tiny**: despite retaining `TIL_t1` by
  `+6.8 pp` over Random (`87.7%` vs `80.9%`, 8/2/0), `ViT-Tiny + GPM 0.95` suffers **`33.7%`**
  average CIL forgetting (`CIL_t1 = 42.8%`, with `42.3%` of Task-1 images misclassified as
  Task 5) and **`4.8%`** average TIL forgetting, dragging 5-task average CIL down to `0.525`
  and average TIL down to `0.774` (`-11.9 pp` below Random in 10/10 sequences).

![ViT-Small TIL learning curves over 5 tasks x 50 epochs](cil_vit_small_ep50_epochs_til.png)

![ViT-Small CIL learning curves over 5 tasks x 50 epochs](cil_vit_small_ep50_epochs_cil.png)

## Implications for Round 2

1. **`ViT-Tiny` is an ideal testbed for class-balanced novelty**: it combines high new-task
   learnability (`95–97%` under Random) with large representation forgetting (`8.5%` TIL,
   `76.7%` CIL) and severe GPM leakage (`33.7%` CIL, `4.8%` TIL).
2. **Matched-performance alignment is essential under GPM**: because GPM 0.95 is unconverged
   at epoch 50 on ViT-Small and ViT-Tiny, Round 2 (`random_bal` / `novelty_bal` with and
   without GPM, reusing Round 1's `gpm_0.95` checkpoints) should compare retention both at
   fixed epoch 50 and at matched current-task test loss/accuracy.
