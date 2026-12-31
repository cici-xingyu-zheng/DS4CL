# CUB-200 and AwA2 attribute regression (Figures 5, 9, 17, 18, 19 and the paired AwA2 panel)

This folder is self-contained: it has its own `src/` and does not import the
top-level one. Commands still run from the repo root; outputs go to
`results/attribute/` (not tracked) and figures to `figs_paper/`, as PDFs only.

## Setting

Both tasks use classes from the same dataset and regress onto continuous
class-level attributes through a shared linear head.

- **CUB-200**: each task uses a group of 10 species. The two groups can
  overlap. In each output setting, 1,770 of the 3,000 conditions use
  disjoint groups and 1,230 (41%) share at least one species. Each task
  uses a different attribute group and predicts 8 or 15 attributes from it.
  We use 100 species groups, 15 attribute groups and 2 partners per condition.
- **AwA2**: the two tasks use disjoint sets of 3 to 10 classes each, with
  at most 1,500 training images per task. Both predict the same 8 attributes
  (or all 85). We randomly choose how many Task 2 output columns to permute
  from 0, 2, 4, 6 or 8 for 8 outputs and 0, 21, 43, 64 or 85 for 85 outputs.
  Figs. 5c and 17 use a fixed random subset of 3,000 of the 5,000 cases.
  The paired panel uses all 960 fully permuted cases at both output sizes.

Features are projected to 100 dimensions by a global PCA before any pair-level
computation, and the shared head reads all 100. The Task 1 subspace is the
top $`k = 50`$ principal components, used for the novelty score and for both
similarity estimators (`--pca-rank 50 --score-rank 50`). 50 is the default of
`--pca-rank` in both runners (`PAPER_PCA_RANK` in `src/panel_common.py`) and
`--score-rank` follows it; the commands below pass both explicitly, and every
result CSV records them as `pca_rank` and `score_rank`. The plotting and table
scripts stop if a CSV was solved at other ranks or a spectra file does not
hold 50 canonical correlations per pair.
$`\hat\rho_a`$ (the mean of the canonical correlations above 0.3),
$`\hat\rho_b`$, the solve and $`G_{\rm rel}`$ are defined as in the
[CIFAR-100 README](../scripts_linear_cifar/README.md). The heatmaps show
$`G_{\rm rel}`$ averaged over $`u \in [0.4, 0.6]`$ on a 6 x 6 grid. Every cell
that holds at least one pair shows the mean of its pairs, only empty cells are
blank, and the colour scale is set by all displayed cells.

## Data

Neither dataset is downloaded automatically.

- CUB-200-2011: <https://www.vision.caltech.edu/datasets/cub_200_2011/>
  (the "Images and annotations" download, 1.1 GB). Extract it inside
  `data/CUB_200_2011/`, which gives `data/CUB_200_2011/CUB_200_2011/` (images,
  `images.txt`, ...) next to `data/CUB_200_2011/attributes.txt`.
- Animals with Attributes 2: <https://cvml.ista.ac.at/AwA2/> (`AwA2-base.zip`,
  32K, for the attribute tables and `AwA2-data.zip`, 13 GB, for the images).
  Extract both into `data/`, which gives `data/Animals_with_Attributes2/`.

Other locations work too: pass them with `--cub-dir` / `--cub_dir` and
`--awa-dir`.

## Features

The backbone is timm's `vit_small_patch16_224` with the `augreg_in21k_ft_in1k`
weights; the feature is the 384-d CLS embedding. Images are resized to 256,
centre-cropped to 224 and normalised with the ImageNet mean and std
(0.485, 0.456, 0.406 / 0.229, 0.224, 0.225). CUB-200 uses its official
train/test split. AwA2 has no image-level split, so each class is split 80/20
deterministically (`--test-frac 0.2 --split-seed 0`). The naming of the model
alias and the cross-hardware precision are covered in the
[top-level README](../README.md#quick-start).

```bash
# needs a GPU (CUDA or Apple MPS); everything after this runs on CPU
python scripts_linear_attribute/extract_cub_features.py \
    --cub_dir data/CUB_200_2011/CUB_200_2011 --model dino_vits16
#   -> cache/dino_cub_features_dino_vits16.pt   (18 MB: 5,994 train, 5,794 test, 384-d)
python scripts_linear_attribute/extract_awa2_features.py \
    --awa-dir data/Animals_with_Attributes2 --model dino_vits16
#   -> cache/dino_awa2_features_dino_vits16.pt  (58 MB: 29,854 train, 7,468 test, 384-d)
```

## Solves

One CSV per design, about 250 MB in total, each with a small
`<name>_spectra.csv` next to it (the canonical correlations behind
$`\hat\rho_a`$, one row per task pair). The runners refuse to overwrite an
existing file. `PYTHONHASHSEED=0` is required for CUB-200: the partner sampling
uses Python's string hash. Runtimes are on an 8-core laptop CPU.

```bash
CUB="--cub-dir data/CUB_200_2011/CUB_200_2011 --model dino_vits16 --random \
     --n-random-groups 100 --n-partners 2 --min-group-size 15 --pca-rank 50 --score-rank 50"
AWA="--mode solve --awa-dir data/Animals_with_Attributes2 --der-kind column --der-frac 0.8 \
     --n-seeds 2 --min-classes 3 --max-classes 10 --draw-offset 1000 --n-pairs 5000 \
     --pca-rank 50 --score-rank 50"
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
# Figs. 18b and 19: AwA2, all 85 outputs (~13 min)
python scripts_linear_attribute/run_awa2_panel.py $AWA --attr-indices $(seq 0 84) \
    --der-grades 21 43 64 85 --output $R/awa2_reweight_k85.csv

# Paired AwA2 panel: replay the fully permuted cases of the two reweighting solves
# with and without the permutation (~1 and ~4 min; needs the two CSVs above)
python scripts_linear_attribute/run_awa2_paired.py $AWA --attr-indices 53 73 75 18 36 74 45 19 \
    --source $R/awa2_reweight_k8.csv --output $R/awa2_paired_k8.csv
python scripts_linear_attribute/run_awa2_paired.py $AWA --attr-indices $(seq 0 84) \
    --der-grades 21 43 64 85 --source $R/awa2_reweight_k85.csv --output $R/awa2_paired_k85.csv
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

## Figures

Plotting takes a few seconds per panel and needs only the CSVs.

```bash
python scripts_linear_attribute/plot_new_fig5.py --panel 5b
python scripts_linear_attribute/plot_new_fig5.py --panel 5c
python scripts_linear_attribute/plot_new_fig5.py --panel 17
python scripts_linear_attribute/plot_new_fig5.py --panel 18a
python scripts_linear_attribute/plot_new_fig5.py --panel 18b
# Fig. 19
python scripts_linear_attribute/plot_colmix_levels.py --input results/attribute/awa2_reweight_k85.csv \
    --rho-b-alpha 0.5 --short-titles --min-count 1
# Paired AwA2 panel (figure number not assigned yet) and its tables
python scripts_linear_attribute/plot_awa2_paired.py
# Appendix table: the five feature-similarity estimators on every panel
python scripts_linear_attribute/compare_similarity_estimators.py
```

`--panel` selects the CSV and the settings of that panel (`PANELS` in
`plot_new_fig5.py`) and writes it under its figure name. All five share the
protocol `--gap grel --mean-u-lo 0.4 --rho-b-alpha 0.5 --draw-min-count 1
--min-count 1` (draw every occupied cell and let it set the colour scale). The CUB-200 panels use `--cub-bins 6`; Figs. 5c and 17 use
`--subsample awa2 3000`; the AwA2 panels bin on the sweep estimators
(`--coords awa2 sweep`). Options given after `--panel` override the preset.

`--rho-b-alpha 0.5` applies the $`\sqrt 2`$ factor of $`\hat\rho_b`$ at plot
time (the CSV column `rho_b` is the plain cosine). `--subsample awa2 3000`
draws the 3,000 pairs with a fixed seed, so Figs. 5c and 17 show the same
pairs. The dashed line on the residual panels is $`\hat\rho_b = \hat\rho_a/2`$.

## Paired AwA2 panel

Fig. 19 compares different cases at different permutation levels. The paired
panel (`figs_paper/fig_awa2_paired_permutation.pdf`) takes the 960 cases of the
5,000-case design in which every target column is permuted and solves each one
twice, with the permutation it was run with and with Task 2's natural targets.
Class subsets, sampled images, the 100-dimensional projection, the Task 1 fit
and the seeds are the same in both conditions (`run_awa2_paired.py` rebuilds a
case from its `draw_id` and `seed_id` with the runner's own `draw_pair` and
`draw_permutation`), and the permuted replay is checked against the existing
solve case by case. The same 960 cases, from 866 class-subset draws, are used
with 8 and with 85 outputs.

The panel shows the mean within-case change of $`G_{\rm rel}`$ (fully permuted
minus natural, $`u \in [0.4, 0.6]`$) by quartile of the feature overlap
$`S = \frac1k\sum_i \sigma_i^2`$, the mean squared canonical correlation.
Quartiles are cut on all 5,000 cases before the fully permuted ones are picked.

How far it goes: the output permutation is a paired intervention; feature
overlap is observed, not set. The quartiles differ in how the class subsets
were drawn (265 of the 267 cases in the top quartile draw both tasks from one
attribute cluster, against 4 of 221 in the bottom one), cases share classes, and
the two panels are the same cases. The trend across quartiles is descriptive,
and no interval that treats cases as independent is drawn.
`results/attribute_tables/` holds the numbers: `awa2_paired_summary.csv` (also
with quartiles of $`\hat\rho_a`$ in place of $`S`$), `awa2_paired_modes.csv`
(by class-sampling mode) and `awa2_paired_slopes.csv` (the slope on $`S`$ with
and without one intercept per sampling mode).

## Sensitivity to the feature-similarity estimator

`compare_similarity_estimators.py` puts the same pairs, the same
$`\hat\rho_b`$ and the same gaps on four other horizontal coordinates computed
from the same canonical correlations (`src/subspace.py::overlap_estimators`):
the mean of all correlations, the squared overlap $`S`$, $`S`$ minus its value
for independent isotropic subspaces, and the inversion of the Gaussian-model
overlap. For every panel and estimator
`results/attribute_tables/estimator_comparison.csv` (and `.md`) gives the pair
count, the balanced accuracy of the line $`\hat\rho_b = \hat\rho_a/2`$ for
the sign of the residual gap, the mean residual gap on each side, and how many
pairs each estimator clips. The estimators and $`\alpha = 0.5`$ are the same
for every dataset. CIFAR-100 is included from
`results/reweight/pair_spectra.csv`
(`scripts_linear_cifar/save_pair_spectra.py`, needs the CIFAR-100 feature
cache; its output is committed).

## Other ranks

**Rank 20.** The previous state of this repository (commit `fde6219`) used rank
20 for the novelty score and both estimators. On the current code the same
solves are `--pca-rank 20 --score-rank 20` in `$CUB` and `$AWA`; write them to
another folder (`--output`), then pass `--results <folder> --pca-rank 20` after
`--panel` to `plot_new_fig5.py`, and `--pca-rank 20` to
`plot_colmix_levels.py`, `plot_awa2_paired.py` and
`compare_similarity_estimators.py`. Without those flags the scripts refuse the
files.

**Rank 10.** An older state (commit `661ebed`, tag `arxiv-v1`) used rank 10 for
both; `--pca-rank 10 --score-rank 10` gives those solves.

**The figures of the first arXiv version** were not made with one rank setting,
and this repository does not reproduce them panel for panel:

- the reweighting panels (Figs. 5b, 5c, 18a, 18b, 19) used 10 principal
  components for the novelty score and 50 for the two similarity estimates
  (`--pca-rank 50 --score-rank 10`; plot such files with
  `--pca-rank 50 --score-rank 10`);
- the hard-selection panel (Fig. 17) used 50 for both, on 1,250 cases, with the
  gap normalised by the Task 1 error of the zero head instead of
  $`G_{\rm rel}`$.

The panels here all use one protocol: 50 for both, $`G_{\rm rel}`$ averaged over
$`u \in [0.4, 0.6]`$, 6 x 6 bins, every occupied cell shown, and for Figs. 5c and
17 the same fixed 3,000 of the 5,000 cases.

Fig. 9 does not depend on any of this: its simulation fixes the rank with
`--k 20`.

## Fig. 9: estimator calibration

Simulated task pairs from the structured model at the CIFAR-100 dimensions
($`D = 768`$, $`N = 2500`$, 5 outputs, PCA rank 20, latent dimension
$`N_s \in \{10, 20, 50\}`$, 3 seeds per setting). No dataset or feature cache
is needed.

```bash
python scripts_linear_attribute/check_estimator_calibration.py --preset cifar --k 20 \
    --Ns 10 20 50 --alphas 0.5 --sigma-x 0 0.1 0.3 0.5 1.0 \
    --output results/attribute/estimator_calibration_cifar_k20_ns10-50.csv      # ~5 min
python scripts_linear_attribute/plot_estimator_calibration.py --figs noise \
    --input results/attribute/estimator_calibration_cifar_k20_ns10-50.csv
```
