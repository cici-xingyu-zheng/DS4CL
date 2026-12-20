# DS4CL

Score-based data selection and reweighting for two-task continual learning on a
frozen representation.

Two tasks are learned in sequence and share one feature space and one linear
readout. Task 2 training samples are either **selected** (keep a budgeted top-k)
or **reweighted** (weight every sample by its score), and we measure what that
costs Task 1.

Task pairs are characterised by two scalars from the structured task model:

- $`\rho_a`$ (feature correlation): overlap of the two tasks' principal subspaces.
- $`\rho_b`$ (readout correlation): alignment of independently trained heads
  inside that shared subspace.

The regime boundary is $`\rho_b = \rho_a / 2`$: below it the pair is
**task-conflict**, above it **task-agreement** (`catastrophic` / `benign` in the
`regime` column of the result CSVs). The boundary is exact in the block-mean
theory, which holds at large target dimension $`N_y`$. At small $`N_y`$ the
residual rule's zero crossing sits above it (see the small-$`N_y`$ supplement
below).

## Scores

Two rules, plus a `random` baseline. `src/scores.py` returns exactly these.

| id | definition | intuition |
|----|-----------|-----------|
| `residual` | $`\dfrac{\Vert W_1\phi(x) - y\Vert ^2}{\Vert \phi(x)\Vert ^2}`$ | hard examples: where the Task 1 head is already wrong. Theory: $`s^\top R s`$ |
| `novelty` | $`\dfrac{\Vert P_\perp \phi(x)\Vert ^2}{\Vert \phi(x)\Vert ^2}`$ | energy outside the Task 1 subspace. Theory: $`s^\top \Sigma_\perp s`$ |

$`R`$ is the Task 1 residual covariance and $`P_\perp`$ projects onto the complement
of the Task 1 training subspace.

## The anchored solve

Task 2 is learned with an **anchored** (proximal) ridge solve that shrinks
toward the Task 1 head $`W_1`$, not toward zero:

$$(X_2^\top X_2 + \lambda I)\, V = X_2^\top Y_2 + \lambda V_1, \qquad V = W_2^\top,\ V_1 = W_1^\top$$

It is implemented in `src/reweight.py` (`anchored_sweep`: one float64
eigendecomposition of $`X_2^\top X_2`$ per run, then every $`\lambda`$ is a
diagonal rescale).

**Backward-Euler reading.** With $`G = X_2^\top X_2`$, $`H = X_2^\top Y_2`$ and
$`h = 1/\lambda`$, the solve reads $`(I + hG)V = V_1 + hH`$, i.e.
$`V = V_1 + h(H - GV)`$: exactly one implicit-Euler step of size $`h`$ of the
Task 2 gradient flow $`\dot V = -(GV - H)`$ started at $`V_1`$.

**$`\lambda`$ schedule.** The default
$`\lambda = 10^{-2}\,\mathrm{tr}(X_2^\top X_2)/D`$ is computed once per pair on
the full Task 2 training features and reused for every budget, method and
seed.

## Reweighting vs hard selection

The same solve handles reweighting, where each Task 2 sample
is weighted by its score $`\sigma_i`$ (normalised to mean 1):

$$(X^\top \mathrm{diag}(\sigma) X + \lambda I)\, V = X^\top \mathrm{diag}(\sigma) Y + \lambda V_1$$

Uniform is $`\sigma_i \equiv 1`$. Hard selection at budget $`B`$ instead keeps the
top-$`k`$ samples by score ($`k = B N`$) with equal weight.

**Matched-$`\epsilon_2`$ comparison.** Each rule is swept over the full $`\lambda`$
grid (73 log-spaced values from $`10^{4}`$ down to $`10^{-5}`$ times
$`\mathrm{tr}(X_2^\top X_2)/D`$, bracketed by the exact limits $`\lambda \to \infty`$
and $`\lambda \to 0`$), reduced to its monotone branch, and
compared to uniform **at equal Task 2 test error**:

$$G(\epsilon_2) = \epsilon_1^{\rm unif}(\epsilon_2) - \epsilon_1^{\rm rule}(\epsilon_2), \qquad G_{\rm rel} = G / \epsilon_1^{\rm unif}$$

reported on a 41-point grid in $`u`$, the normalised position along uniform's
reachable $`\epsilon_2`$ range. Positive $`G`$ means the rule forgets less than
uniform at the same Task 2 performance.

**Conventions of the shipped experiment** (`scripts_linear_cifar/run_reweight_sweep.py`,
`scripts_linear_cifar/run_selection_sweep.py`): 50 random 5-class CIFAR-100 pairs, a single
shared 5-neuron head, Task 1 ridge $`10^{-3}\,\mathrm{tr}(X_1^\top X_1)/D`$,
reweighting with $`\sigma_i^\beta`$ for $`\beta \in \{1, 2, 4\}`$ ($`\beta = 1`$ in
Fig. 4), fixed-$`\lambda`$ results at the default $`\lambda`$, and hard budgets
$`B \in \{0.7, 0.5, 0.3\}`$.

## Reproducing the results

Setup (Python 3.12; `requirements.txt` pins the versions every committed result
was produced with):

```bash
pip install -r requirements.txt
```

All commands run from the repo root. Every script is deterministic (fixed
seeds), so a rerun reproduces the committed results and figures; some PDFs (Figs.
3, 5, 8, 9 and 14-19) differ only in their embedded creation date.
Paper figures go to `figs_paper/`, named by their figure number in the paper;
most scripts also write a working copy to `figs_all/`, which is not tracked.

| Figure | Script | Output in `figs_paper/` |
|---|---|---|
| 1d | `scripts_theory/fig1_reweighting.py` | `fig1d_sampling_schemes` |
| 2a-f | `scripts_theory/fig2_model.py` | `fig2a_uniform_tradeoff`, `fig2b_agreement`, `fig2c_conflict`, `fig2d_retention_gap`, `fig2e_novelty_plane`, `fig2f_residual_plane` |
| 3 | `scripts_theory/fig3c_gap_vs_budget.py` | `fig3_hard_selection` |
| 4a-c | `scripts_linear_cifar/make_fig4.py --pair randpair_s2` | `fig4a_tradeoff`, `fig4b_matched_gap`, `fig4c_fixed_lambda` |
| 5b, 5c | `scripts_linear_attribute/plot_new_fig5.py --panel 5b` / `5c` | `fig5b_cub_reweight`, `fig5c_awa2_reweight` |
| 6 | `scripts_theory/plot_finite_n.py` | `fig6_finite_n` |
| 7a-c | `scripts_theory/plot_small_Ny.py` | `fig7a_residual_gap`, `fig7b_sign_accuracy`, `fig7c_similarity_plane` |
| 8a, 8b | `scripts_theory/plot_5tasks_manuscript_lambda.py` | `fig8a_five_tasks_lam750`, `fig8b_five_tasks_lam50` |
| 9 | `scripts_linear_attribute/plot_estimator_calibration.py --figs noise` | `fig9_estimator_calibration` |
| 10 | `scripts_linear_cifar/plot_rho_density.py` | `fig10_rho_density` |
| 11a | `scripts_linear_cifar/make_fig4.py --fig11` | `fig11a_randpair_s17`, `fig11a_randpair_s42`, `fig11a_randpair_s19` |
| 11b | `scripts_linear_cifar/make_fig4.py --pair randpair_s2` | `fig11b_task2_penalty` |
| 13 | `scripts_linear_cifar/run_5task_cifar_x1scale.py` | `fig13_five_task_cifar` |
| 14 | `scripts_nonlinear/plot_cifar_mlp.py` (MLP input) | `fig14_cifar_mlp` |
| 15 | `scripts_nonlinear/plot_cifar_mlp.py` (end-to-end input) | `fig15_e2e` |
| 16 | `scripts_nonlinear/plot_e2e_multitask_figure.py --metric loss` | `fig16_e2e_multitask` |
| 17 | `scripts_linear_attribute/plot_new_fig5.py --panel 17` | `fig17_awa2_hardsel` |
| 18a, 18b | `scripts_linear_attribute/plot_new_fig5.py --panel 18a` / `18b` | `fig18a_cub_15_outputs`, `fig18b_awa2_85_outputs` |
| 19 | `scripts_linear_attribute/plot_colmix_levels.py` | `fig19_awa2_permutation_levels` |

Each is a pdf and a png, except the attribute figures (5, 9, 17-19), which are
pdf only. Panels 1a-c and 5a are schematics with no script, and Fig. 12 is not
in this repo. The full commands, with the runs each plot needs, are below.

### Theory and simulation (Figures 1-3)

These use only numpy / scipy / matplotlib / seaborn: no torch, no dataset, no
GPU. Together they run in about a minute on a laptop CPU.

```bash
python scripts_theory/fig1_reweighting.py     # Fig. 1d: fig1d_sampling_schemes
python scripts_theory/fig2_model.py           # Fig. 2: fig2a_uniform_tradeoff .. fig2f_residual_plane
python scripts_theory/fig3c_gap_vs_budget.py  # Fig. 3: fig3_hard_selection
```

Pass a directory as the first argument to write the figures there instead.

All simulations use the linear teacher-student model: latent
$`s \sim \mathcal N(0, I_{N_s})`$, features $`x = A_\mu s \in \mathbb R^{N_x}`$,
targets $`y = B_\mu s \in \mathbb R^{N_y}`$, map entries $`\mathcal N(0, 1/N_s)`$.
The first $`d = \alpha N_s`$ latent coordinates are shared between the two tasks:
those columns of $`A_2`$ are coupled to $`A_1`$ at feature correlation $`\rho_a`$. The
readout $`B_2`$ is coupled to $`B_1`$ at $`\rho_b`$ on all $`N_s`$ columns.

| | Fig. 2 (b, c, d) | Fig. 3 |
|---|---|---|
| latent dim $`N_s`$ | 8 | 50 |
| shared latent dims $`d`$ ($`\alpha = 0.5`$) | 4 | 25 |
| feature dim $`N_x`$ ($`\gamma = N_s/N_x`$) | 4000 ($`\gamma = 0.002`$) | 2000 ($`\gamma = 0.025`$) |
| target dim $`N_y`$ | 256 | 120 |
| $`\rho_a`$ | 0.9 | 0.9 (dial: 0.3, 0.5, 0.7, 0.9) |
| $`\rho_b`$ (agreement / conflict) | 0.7 / 0.1 | 0.8 / 0.1 |
| latent samples drawn | pool of 300,000 per seed; 150,000 kept per rule | one pool of 200,000 |
| how samples are kept | uniform: first 150k; reweighting: 150k resampled with replacement, $`p_i \propto \sigma_i`$ | reweighting: all 200k, weight $`\sigma_i`$; selection: top 30% by score (60,000) in the gap panels, a range of budgets in the third panel |
| repeats | 32 seeds (map draw + pool each) | 1 map draw (seed 1), 1 pool (seed 0) |
| $`\lambda`$ grid (simulation) | 41 points, $`\gamma^{-1} \cdot 10^{[-3, 3]}`$ | $`\gamma^{-1}(1-p)/p`$: 12 points (markers), 40 (uniform reference), $`p`$ evenly spaced |
| error bars | mean $`\pm`$ SEM over seeds | none (single draw) |

Losses are evaluated as exact population quantities given the training
covariance; there is no test-set sampling. Fig. 2 panels a, e, f and all of
Fig. 1 are closed-form (Fig. 1 is grid quadrature, no sampling).

### Supplementary theory figures (Figures 6-8)

Also numpy / scipy / matplotlib only; each pair runs in under a minute.

```bash
# Fig. 6
python scripts_theory/run_finite_n.py    # -> results/finite_n_gap.csv
python scripts_theory/plot_finite_n.py   # fig6_finite_n
# Fig. 7
python scripts_theory/run_small_Ny.py    # -> results/small_Ny.json
python scripts_theory/plot_small_Ny.py   # fig7a_residual_gap, fig7b_sign_accuracy, fig7c_similarity_plane

# Fig. 8: five sequential tasks. Run before plotting: results/5tasks/ is not committed.
python scripts_theory/run_5tasks.py                     # ~1 min; -> results/5tasks/ (17 MB)
python scripts_theory/plot_5tasks_manuscript_lambda.py  # fig8a_five_tasks_lam750, fig8b_five_tasks_lam50
```

- **Finite pool** (`fig6_finite_n`): the matched-loss gap when the Task 2
  covariance is estimated from $`n`$ samples rather than known exactly, for
  $`n/N_s \in \{2, \ldots, 100\}`$ ($`N_s = 200`$, 12 pools per $`n`$).
- **Small target dimension** (`fig7a`-`fig7c`): the residual gap with the
  realised rank-$`N_y`$ score matrix instead of its block mean, against $`N_y`$
  and over the $`(\rho_a, \rho_b)`$ plane ($`N_s = 20`$).
- **Five tasks** (`fig8a`, `fig8b`): task-1 and average past-task loss gaps
  at matched current-task loss for agreement, conflict and switching sequences
  (the Fig. 2 model, 100 realizations, settings in `run_5tasks_config.json`).

### CIFAR-100 experiments (Figures 4, 10, 11, 13)

Setting: 50 random task pairs (`generate_random_pairs(seed=0)`, named
`randpair_s0` .. `randpair_s49`). Each pair is two disjoint sets of 5 CIFAR-100
fine classes, so each task has 2,500 training and 500 test images. Features are
the 768-d CLS embedding of a frozen ViT-B/16.
The two tasks share one 5-neuron linear head. Scores are computed on task-2
training features, and eps1 / eps2 are task-1 / task-2 test MSE. The task-1
subspace (for novelty, $`\rho_a`$ and $`\rho_b`$) is the top $`k = 20`$ principal
components of the task-1 training features. Empirically (`src/subspace.py`,
`src/pair_context.py`):

- $`\hat\rho_a`$ is the mean of the canonical correlations above 0.3 between the
  top-20 principal subspaces of the two tasks' training features.
- $`\hat\rho_b`$ is $`\sqrt 2`$ times the cosine between $`W_1`$ and an independently
  trained Task 2 head (ridge at the default $`\lambda`$), both projected onto the
  task-1 subspace.

**Features.** The backbone is timm's `vit_base_patch16_224` with the
`augreg2_in21k_ft_in1k` weights (supervised: ImageNet-21k pretraining, ImageNet-1k
fine-tuning), which is what the pinned `timm==1.0.25` loads for that name; the
feature is the 768-d CLS embedding. Images are resized to 224 and normalised
with the ImageNet mean and std (`src/data.py::load_cifar100`). The "dino" in
`cache/dino_features.pt` is historical: these are not DINO self-supervised
weights. Features extracted on other hardware agree with the reference cache to
about four significant figures, not bit for bit.

**Step 1: features (once).** This downloads CIFAR-100 (about 170 MB) into `data/` and
the pretrained ViT weights from Hugging Face. It needs a GPU (CUDA or Apple
MPS; it falls back to CPU, slowly). It writes `cache/dino_features.pt`
(about 185 MB: 50,000 x 768 train, 10,000 x 768 test). Everything after this step
runs on CPU.

```bash
python -m src.backbone --output cache/dino_features.pt
```

**Step 2: sweeps.** Each sweep is the anchored ridge solve over 73 log-spaced
values of $`\lambda`$ from $`10^{4}`$ down to $`10^{-5}`$ times $`\mathrm{tr}(X_2^\top X_2)/D`$
(8 per decade), bracketed by the exact limits $`\lambda \to \infty`$ (the head stays
at $`W_1`$) and $`\lambda \to 0`$ (the gradient-flow fixed point: least squares on the
Task 2 row space, $`W_1`$ elsewhere).

```bash
rm results/reweight/lambda_sweep.csv    # the sweep resumes per pair, see below
python scripts_linear_cifar/run_reweight_sweep.py    # ~2 min;  -> results/reweight/lambda_sweep.csv
python scripts_linear_cifar/run_selection_sweep.py   # ~3 min;  -> results/reweight/selection_sweep.csv
```

`run_reweight_sweep.py` covers reweighting (uniform, and novelty / residual at
$`\beta \in \{1, 2, 4\}`$). It is resumable per pair: pairs already in the output
file are skipped, so without the `rm` it does nothing on a fresh clone (or pass
`--output` to write elsewhere). `run_selection_sweep.py` covers hard selection
at $`B \in \{0.7, 0.5, 0.3\}`$; its uniform-at-$`B`$ reference uses seed = pair
index, and for the first 5 pairs $`B = 0.3`$ is repeated with three more seeds
as a sensitivity check. It rewrites its output on each run. Both accept
`--limit-pairs N` for a quick smoke run.

**Step 3: figures.** Order matters for the first two lines: they write
`results/reweight/gap_edge_u_lo.txt` and `selection_gap_u_lo.txt`, which
`make_fig4.py` requires. They also write the other diagnostic tables in
`results/reweight/`.

```bash
python scripts_linear_cifar/diagnose_gap_edge.py
python scripts_linear_cifar/plot_selection_gap.py

# Figure 4, and Fig. 11b
python scripts_linear_cifar/make_fig4.py --pair randpair_s2   # fig4a_tradeoff, fig4b_matched_gap, fig4c_fixed_lambda, fig11b_task2_penalty
# Figure 11a, its three pairs (panel b is written by the line above)
python scripts_linear_cifar/make_fig4.py --fig11              # fig11a_randpair_s17, fig11a_randpair_s42, fig11a_randpair_s19
```

Step 3 takes about a minute. The committed `results/` already holds the Step 2
outputs, so Step 3 can be run on a fresh clone without the feature cache.
A bare `make_fig4.py` picks the median-$`\rho_a`$ pair for panel a; the paper's
Fig. 4a needs `--pair randpair_s2`.

**Further figures.**

```bash
# Fig. 10: estimated (rho_a, rho_b) of the 50 pairs, from the committed sweep
python scripts_linear_cifar/plot_rho_density.py            # fig10_rho_density

# Fig. 13: five-task sequences. Needs the feature cache; run in this order,
# results/five_task_cifar/ is not committed.
python scripts_linear_cifar/run_5task_cifar.py             # ~4 min; -> results/five_task_cifar/
python scripts_linear_cifar/run_5task_cifar_x1scale.py     # ~1 min; fig13_five_task_cifar
```

The 50 sequences extend the 50 pairs with three more five-class tasks; their
class lists are read from `configs/five_task_cifar_sequences.json`.

### CUB-200 and AwA2 attribute regression (Figures 5, 9, 17, 18, 19)

Everything for these figures lives in `scripts_linear_attribute/`, which is
self-contained: it has its own `src/` and does not import the top-level one.
Commands still run from the repo root; outputs go to `results/attribute/`
(not tracked) and figures to `figs_paper/`.

Setting: two tasks are disjoint sets of classes from one dataset and regress
onto class-level continuous attributes through one shared linear head.

- **CUB-200**: tasks are random groups of 10 species. Each task reads out the
  top 8 (or all 15) attributes of one attribute group, and Task 2's group
  differs from Task 1's. 100 species groups x 15 attribute groups x 2 partners
  = 3,000 conditions.
- **AwA2**: tasks are 3 to 10 classes, capped at 1,500 training images. Both
  tasks regress onto the same 8 attributes (or all 85). On four fifths of the
  pairs, 2, 4, 6 or 8 of Task 2's target columns are permuted (21, 43, 64 or 85
  of 85). 5,000 pairs are generated; the 8-output figures show a fixed random
  3,000 of them.

Features are projected to 100 dimensions by a global PCA before any pair-level
computation. The Task 1 subspace is the top $`k = 10`$ principal components,
used for the novelty score and for both similarity estimators (`--pca-rank 10`;
the result CSVs record it as `pca_rank` and `score_rank`). $`\hat\rho_a`$ and
$`\hat\rho_b`$ are defined as in the CIFAR-100 section. The heatmaps show
$`G_{\rm rel}`$ averaged over $`u \in [0.4, 0.6]`$ on a 6 x 6 grid; cells with
fewer than 5 pairs are left blank with the pair count in grey, and the colour
scale is set by the displayed cells.

**Data.** Neither dataset is downloaded automatically.

- CUB-200-2011: <https://www.vision.caltech.edu/datasets/cub_200_2011/>
  (the "Images and annotations" download, 1.1 GB). Extract it inside
  `data/CUB_200_2011/`, which gives `data/CUB_200_2011/CUB_200_2011/` (images,
  `images.txt`, ...) next to `data/CUB_200_2011/attributes.txt`.
- Animals with Attributes 2: <https://cvml.ista.ac.at/AwA2/> (`AwA2-base.zip`,
  32K, for the attribute tables and `AwA2-data.zip`, 13 GB, for the images).
  Extract both into `data/`, which gives `data/Animals_with_Attributes2/`.

Other locations work too: pass them with `--cub-dir` / `--cub_dir` and
`--awa-dir`.

**Features.** The backbone is timm's `vit_small_patch16_224` with the
`augreg_in21k_ft_in1k` weights (supervised: ImageNet-21k pretraining,
ImageNet-1k fine-tuning), which is what the pinned `timm==1.0.25` loads for
that name; the feature is the 384-d CLS embedding. Images are resized to 256,
centre-cropped to 224 and normalised with the ImageNet mean and std
(0.485, 0.456, 0.406 / 0.229, 0.224, 0.225). The "dino" in the model alias
`dino_vits16`, in the cache file names and in some function names is
historical: these are not DINO self-supervised weights. CUB-200 uses its
official train/test split. AwA2 has no image-level split, so each class is
split 80/20 deterministically (`--test-frac 0.2 --split-seed 0`). As for
CIFAR-100, features extracted on other hardware agree to about four
significant figures, not bit for bit.

```bash
# needs a GPU (CUDA or Apple MPS); everything after this runs on CPU
python scripts_linear_attribute/extract_cub_features.py \
    --cub_dir data/CUB_200_2011/CUB_200_2011 --model dino_vits16
#   -> cache/dino_cub_features_dino_vits16.pt   (18 MB: 5,994 train, 5,794 test, 384-d)
python scripts_linear_attribute/extract_awa2_features.py \
    --awa-dir data/Animals_with_Attributes2 --model dino_vits16
#   -> cache/dino_awa2_features_dino_vits16.pt  (58 MB: 29,854 train, 7,468 test, 384-d)
```

**Solves.** One CSV per design, about 250 MB in total. The runners refuse to
overwrite an existing file. `PYTHONHASHSEED=0` is required for CUB-200: the
partner sampling uses Python's string hash. Runtimes are on an 8-core laptop
CPU.

```bash
CUB="--cub-dir data/CUB_200_2011/CUB_200_2011 --model dino_vits16 --random \
     --n-random-groups 100 --n-partners 2 --min-group-size 15 --pca-rank 10"
AWA="--mode solve --awa-dir data/Animals_with_Attributes2 --der-kind column --der-frac 0.8 \
     --n-seeds 2 --min-classes 3 --max-classes 10 --draw-offset 1000 --n-pairs 5000 --pca-rank 10"
R=results/attribute

# Fig. 5b: CUB-200, 8 outputs (~1 min)
PYTHONHASHSEED=0 python scripts_linear_attribute/run_matched_eps2_cub.py $CUB \
    --output $R/cub200_reweight_k8.csv
# Fig. 18a: CUB-200, 15 outputs (~1 min)
PYTHONHASHSEED=0 python scripts_linear_attribute/run_matched_eps2_cub.py $CUB --output-dim 15 \
    --output $R/cub200_reweight_k15.csv
# Fig. 5c: AwA2, 8 outputs (~5 min)
python scripts_linear_attribute/run_awa2_panel.py $AWA --attr-indices 53 73 75 18 36 74 45 19 \
    --output $R/awa2_reweight_k8.csv
# Fig. 17: AwA2 hard selection at B = 0.3, 0.5, 0.7 (~10 min)
python scripts_linear_attribute/run_awa2_panel.py $AWA --attr-indices 53 73 75 18 36 74 45 19 \
    --hardsel-budgets 0.3 0.5 0.7 --output $R/awa2_hardsel_k8.csv
# Figs. 18b and 19: AwA2, all 85 outputs (~16 min)
python scripts_linear_attribute/run_awa2_panel.py $AWA --attr-indices $(seq 0 84) \
    --der-grades 21 43 64 85 --output $R/awa2_reweight_k85.csv
```

The eight AwA2 attributes are plankton, ocean, water, flippers, swims, ground,
quadrapedal and hands (indices 53, 73, 75, 18, 36, 74, 45, 19).
`screen_awa2_attributes.py` ranks the 85 attributes.

```bash
python scripts_linear_attribute/screen_awa2_attributes.py \
    --awa-dir data/Animals_with_Attributes2 --model dino_vits16   # a few seconds; prints the ranked table
```

**Thread count.** The solves are deterministic for a fixed number of BLAS /
OpenMP threads. Changing it (for example `OMP_NUM_THREADS=4` against the
default 8) changes floating-point summation order, so the CSVs differ in their
last digits: at most about $`10^{-6}`$ in $`\hat\rho_b`$ and $`10^{-5}`$ in a
gap value, with no change to any cell of any figure at the printed precision.
The CUB-200 solves are unaffected.

**Figures.** Plotting takes a few seconds per panel and needs only the CSVs.

```bash
python scripts_linear_attribute/plot_new_fig5.py --panel 5b    # Fig. 5b  -> fig5b_cub_reweight.pdf
python scripts_linear_attribute/plot_new_fig5.py --panel 5c    # Fig. 5c  -> fig5c_awa2_reweight.pdf
python scripts_linear_attribute/plot_new_fig5.py --panel 17    # Fig. 17  -> fig17_awa2_hardsel.pdf
python scripts_linear_attribute/plot_new_fig5.py --panel 18a   # Fig. 18a -> fig18a_cub_15_outputs.pdf
python scripts_linear_attribute/plot_new_fig5.py --panel 18b   # Fig. 18b -> fig18b_awa2_85_outputs.pdf
# Fig. 19 -> fig19_awa2_permutation_levels.pdf
python scripts_linear_attribute/plot_colmix_levels.py --input results/attribute/awa2_reweight_k85.csv \
    --rho-b-alpha 0.5 --short-titles --min-count 5
```

`--panel` selects the CSV and the settings of that panel (`PANELS` in
`plot_new_fig5.py`) and writes it to `figs_paper/` under its figure name. All
five share the protocol `--gap grel --mean-u-lo 0.4 --rho-b-alpha 0.5
--draw-min-count 5 --min-count 5`: the relative gap, averaged over
$`u \in [0.4, 0.6]`$, with cells of fewer than 5 pairs left blank. The CUB-200
panels use `--cub-bins 6`; Figs. 5c and 17 use `--subsample awa2 3000`; the
AwA2 panels bin on the sweep estimators (`--coords awa2 sweep`). Options given
after `--panel` override the preset.

`--rho-b-alpha 0.5` applies the $`\sqrt 2`$ factor of $`\hat\rho_b`$ at plot
time (the CSV column `rho_b` is the plain cosine). `--subsample awa2 3000`
draws the 3,000 pairs with a fixed seed, so Figs. 5c and 17 show the same
pairs. The dashed line on the residual panels is $`\hat\rho_b = \hat\rho_a/2`$.
These scripts write PDFs only.

**Fig. 9: estimator calibration.** Simulated task pairs from the structured
model at the CIFAR-100 dimensions ($`D = 768`$, $`N = 2500`$, 5 outputs, PCA rank
20, latent dimension $`N_s \in \{10, 20, 50\}`$, 3 seeds per setting). No
dataset or feature cache is needed.

```bash
python scripts_linear_attribute/check_estimator_calibration.py --preset cifar --k 20 \
    --Ns 10 20 50 --alphas 0.5 --sigma-x 0 0.1 0.3 0.5 1.0 \
    --output results/attribute/estimator_calibration_cifar_k20_ns10-50.csv      # ~5 min
python scripts_linear_attribute/plot_estimator_calibration.py --figs noise \
    --input results/attribute/estimator_calibration_cifar_k20_ns10-50.csv
#   -> figs_paper/fig9_estimator_calibration.pdf
```

### Nonlinear CIFAR-100 experiments (Figures 14, 15, 16)

Everything for these figures lives in `scripts_nonlinear/`, which is
self-contained: it has its own `src/` and does not import the top-level one.
Commands run from the repo root; outputs go to `results/nonlinear/`. The
summary CSVs of the runs behind the three figures are tracked, so the plot and
report commands below work from a fresh clone; saved features and checkpoints
are not tracked.

Setting: the two-task and five-task CIFAR-100 problems above (five classes per
task, one shared 5-output head), trained by SGD on the mean squared error
between the softmax output and the one-hot target, with hard top-$`k`$ selection
of the incoming task's samples. The task pairs are the first 30 of the 50 pairs
above and are read from `scripts_nonlinear/tasks/task_pairs.json`; the 30
five-task sequences extend them with three more tasks and are read from
`tasks/task_sequences.json`.

Scores are computed from the model trained on the earlier tasks and held fixed
while the next task is trained. By default they are the normalised scores of
the Scores section: the residual is $`\Vert \mathrm{softmax}(f(x)) - y\Vert^2 / \Vert\phi(x)\Vert^2`$
and the novelty is $`\Vert P_\perp\phi(x)\Vert^2 / \Vert\phi(x)\Vert^2`$, with
$`P_\perp`$ removing the top $`k = 50`$ principal directions of the earlier
task's features (not $`k = 20`$ as in the linear experiments). The method names
are `score_a_norm` and `score_c_norm`; the unnormalised `score_a` and
`score_c` can be requested with `--methods`, and plotted with `--variant raw`.

**Fig. 14: two-layer MLP on frozen features.** Needs only the feature cache of
the CIFAR-100 section (`cache/dino_features.pt`). The defaults are the paper's
settings: 30 pairs, a 256-unit ReLU hidden layer, SGD without momentum,
learning rate 0.1, batch size 16, 30 + 30 epochs, budgets 30 / 50 / 70%.

```bash
python scripts_nonlinear/run_nonlinear_random_sweep.py   # -> results/nonlinear/mlp/mlp_sweep*.csv
python scripts_nonlinear/plot_cifar_mlp.py \
    --input results/nonlinear/mlp/mlp_sweep_epoch_test_acc.csv   # -> figs_paper/fig14_cifar_mlp
```

The sweep appends to its CSVs: delete them before rerunning, including the
tracked `mlp_sweep_epoch_test_acc.csv` (the only file of this run that is
tracked, and the one the plot reads). It runs on CPU or a laptop GPU; with the
three default selection rules it took 11 minutes on an Apple-silicon laptop.

**Fig. 15: end-to-end ViT-B/16.** Trains the backbone with a linear head:
SGD with momentum 0.9, batch size 32, learning rate $`10^{-3}`$ for the backbone
and $`10^{-2}`$ for the head, 5 epochs on task 1 and 15 on task 2, the same 30
pairs and budgets. It reads the raw CIFAR-100 images from `data/` (downloaded
on first use), not the feature cache.

```bash
python -u scripts_nonlinear/run_e2e_sweep.py --save-artifacts --save-task1-ckpt \
    --output results/nonlinear/e2e/e2e.csv
python scripts_nonlinear/analyze_e2e_probe.py --input results/nonlinear/e2e/e2e.csv   # -> e2e_probe.csv
python scripts_nonlinear/plot_cifar_mlp.py \
    --input results/nonlinear/e2e/e2e_epoch_test_acc.csv      # -> figs_paper/fig15_e2e
python scripts_nonlinear/report_e2e_diagnostics.py --input results/nonlinear/e2e/e2e.csv
```

The report prints the diagnostics quoted in the text, as a table per budget
and rule: the linear CKA between the features before and after task 2, the
backbone weight change, and task-1 accuracy with the task-1 readout or a refit
linear readout on the new features. The readout-swap script
(`analyze_e2e_probe.py`) needs the features and task-1 checkpoints saved by
`--save-artifacts` and `--save-task1-ckpt`; the plot and the report need only
the tracked CSVs. The sweep resumes per task pair, so with the tracked CSVs in
place it finds every pair done: to rerun it, delete them or give another
`--output`. Disk use: about 0.1 GB of saved features per pair and 0.34 GB per
task-1 checkpoint, so roughly 13 GB for the 30 pairs.

**Fig. 16: five sequential tasks, end to end.** Same model and optimiser, 15
epochs for each task after the first, budget 70%. The novelty score removes the
top 50 principal directions stored for every earlier task. `--diagnostics`
saves the features the test-loss panels are computed from, about 0.2 GB per
sequence and 6 GB for the 30 sequences.

```bash
python -u scripts_nonlinear/run_e2e_multitask.py --diagnostics \
    --output results/nonlinear/e2e_multitask/e2e_multitask.csv
python scripts_nonlinear/analyze_e2e_multitask_loss.py \
    --input results/nonlinear/e2e_multitask/e2e_multitask.csv   # -> e2e_multitask_loss.csv
python scripts_nonlinear/plot_e2e_multitask_figure.py --metric loss \
    --input results/nonlinear/e2e_multitask/e2e_multitask.csv   # -> figs_paper/fig16_e2e_multitask
```

The loss recomputation (`analyze_e2e_multitask_loss.py`) needs the features
saved by `--diagnostics`; the plot needs only the tracked CSVs. As for
Fig. 15, the sweep resumes from an existing CSV, so delete the tracked ones or
give another `--output` to rerun it.

**Seeds and bands.** Every run uses one seed (0) for the initialisation, the
batch order and the random subset. Nothing is repeated over seeds: the bands
and error bars in Figs. 14-16 are over the 30 task pairs or sequences.

**Where figures are written.** Both plot scripts write a pdf and a png to
`figs_paper/` by default. `--output` takes a file path instead (the extension
sets the format); to try something without touching the tracked panels, write
to `figs_testing/`, which is not tracked:

```bash
python scripts_nonlinear/plot_cifar_mlp.py \
    --input results/nonlinear/e2e/e2e_epoch_test_acc.csv --output figs_testing/fig15_e2e.png
```

`scripts_nonlinear/slurm_example.sh` is a one-GPU job script for the two
end-to-end runs, with placeholders for the account, partition and environment.

**Hardware and runtime of the end-to-end runs.** Both need a CUDA GPU. On
CUDA the forward passes run under bfloat16 autocast, which is how the reported
results were produced; on other devices the scripts fall back to full
precision, which is only meant for checking that the code runs. Both were
rerun in full for this release on one A100, with diagnostics saved: Fig. 15
(30 pairs, three selection rules) took 2 h 31 min and about 13 GB of disk,
Fig. 16 (30 sequences) 4 h 31 min and about 6 GB. Those runs used Python 3.10
with torch 2.6.0 (CUDA 12.4), torchvision 0.21.0, timm 1.0.25, numpy 2.1.2 and
matplotlib 3.10.8, which differ from the versions pinned in
`requirements.txt` (torch 2.10.0, torchvision 0.25.0, numpy 2.4.3). The full
package lists are `results/nonlinear/e2e/pip_freeze_*.txt` and
`results/nonlinear/e2e_multitask/pip_freeze_*.txt`.

**What was re-verified in this release.**

- Fig. 14 was rerun in full (30 pairs) with the normalised scores and novelty
  rank 50; `figs_paper/fig14_cifar_mlp` is that run. It differs from the figure
  in the first arXiv version, which plotted the unnormalised scores. Under
  both, task-1 accuracy orders novelty > random > residual at every budget.
  With the normalised scores, final task-1 accuracy at 30 / 50 / 70% is 0.914 /
  0.867 / 0.799 for novelty, 0.789 / 0.748 / 0.723 for random and 0.730 / 0.686
  / 0.664 for residual; task-2 accuracy is 0.873 / 0.930 / 0.955, 0.953 / 0.958
  / 0.962 and 0.902 / 0.939 / 0.954.
- Fig. 15 was rerun in full (30 pairs); `figs_paper/fig15_e2e` is that run.
  Task-1 accuracy is 0.988 before task 2. Final task-1 accuracy at 30 / 50 /
  70% is 0.956 / 0.954 / 0.925 for novelty, 0.854 / 0.853 / 0.848 for random
  and 0.796 / 0.805 / 0.801 for residual; task-2 accuracy is 0.847 / 0.927 /
  0.970, 0.982 / 0.983 / 0.986 and 0.897 / 0.968 / 0.981.
- The output of `report_e2e_diagnostics.py` on that run matches the published
  values: one minus CKA on task-1 test features at 30 / 50 / 70% is 0.031 /
  0.037 / 0.043 for novelty, 0.053 / 0.052 / 0.055 for random and 0.068 / 0.068
  / 0.071 for residual, and a linear readout refit on the new features recovers
  task-1 accuracy of 0.986 to 0.989 under every rule.
- Fig. 16 was rerun in full (30 sequences, budget 70%);
  `figs_paper/fig16_e2e_multitask` is that run. After five tasks, task-1
  accuracy is 0.723 for novelty, 0.638 for random and 0.601 for residual; the
  accuracy averaged over the four earlier tasks is 0.795 / 0.741 / 0.701; the
  test loss averaged over the four earlier tasks is 0.065 / 0.084 / 0.096; and
  accuracy on the fifth task is 0.970 / 0.988 / 0.986.
