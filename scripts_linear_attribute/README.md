# CUB-200 and AwA2 attribute regression (Figures 5, 9, 17, 18, 19)

This folder is self-contained: it has its own `src/` and does not import the
top-level one. Commands still run from the repo root; outputs go to
`results/attribute/` (not tracked) and figures to `figs_paper/`, as PDFs only.

## Setting

Two tasks are disjoint sets of classes from one dataset and regress onto
class-level continuous attributes through one shared linear head.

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
the result CSVs record it as `pca_rank` and `score_rank`). $`\hat\rho_a`$,
$`\hat\rho_b`$, the solve and $`G_{\rm rel}`$ are defined as in the
[CIFAR-100 README](../scripts_linear_cifar/README.md). The heatmaps show
$`G_{\rm rel}`$ averaged over $`u \in [0.4, 0.6]`$ on a 6 x 6 grid; cells with
fewer than 10 pairs are left blank with the pair count in grey, and the colour
scale is set by the displayed cells.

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

One CSV per design, about 250 MB in total. The runners refuse to overwrite an
existing file. `PYTHONHASHSEED=0` is required for CUB-200: the partner sampling
uses Python's string hash. Runtimes are on an 8-core laptop CPU.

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
    --rho-b-alpha 0.5 --short-titles --min-count 10
```

`--panel` selects the CSV and the settings of that panel (`PANELS` in
`plot_new_fig5.py`) and writes it under its figure name. All five share the
protocol `--gap grel --mean-u-lo 0.4 --rho-b-alpha 0.5 --draw-min-count 10
--min-count 10`. The CUB-200 panels use `--cub-bins 6`; Figs. 5c and 17 use
`--subsample awa2 3000`; the AwA2 panels bin on the sweep estimators
(`--coords awa2 sweep`). Options given after `--panel` override the preset.

`--rho-b-alpha 0.5` applies the $`\sqrt 2`$ factor of $`\hat\rho_b`$ at plot
time (the CSV column `rho_b` is the plain cosine). `--subsample awa2 3000`
draws the 3,000 pairs with a fixed seed, so Figs. 5c and 17 show the same
pairs. The dashed line on the residual panels is $`\hat\rho_b = \hat\rho_a/2`$.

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
