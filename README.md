# Data Selection for Continual Learning: A Theoretical Analysis of Sample Scoring under Task Similarity

Code for [arXiv:2612.21719](https://arxiv.org/abs/2612.21719). This revision
uses PCA rank 50 for the CUB-200 and AwA2 experiments, for the novelty score
and both similarity estimates, and adds a paired AwA2 output-permutation
analysis. Earlier states of the code used rank 20
([`fde6219`](https://github.com/cici-xingyu-zheng/DS4CL/tree/fde6219085d9bf3323cbdda3bd23d1858f97df1a))
and rank 10
([`661ebed`](https://github.com/cici-xingyu-zheng/DS4CL/tree/661ebedda73a34b97442804b64acd34ddcaee3fa)).

```bibtex
@article{zheng2026dataselection,
  title   = {Data Selection for Continual Learning: A Theoretical Analysis of
             Sample Scoring under Task Similarity},
  author  = {Zheng, CiCi Xingyu and Zhang, Zihan and Li, Ziyan and
             Mihalas, Stefan and Hiratani, Naoki},
  journal = {arXiv preprint arXiv:2612.21719},
  year    = {2026}
}
```

## Setup

Python 3.12; `requirements.txt` pins the versions every committed result was
produced with:

```bash
pip install -r requirements.txt
```

All commands run from the repo root. Every script uses fixed seeds, so a rerun
reproduces the figures; some PDFs (Figs. 3, 5, 8, 9 and 14-19) differ only in
their embedded creation date. Result files agree with the committed ones to
about 1e-7 relative across Python and library versions, not byte for byte.
Paper figures go to `figs_paper/`, named by their figure number in the paper;
most scripts also write a working copy to `figs_all/`, which is not tracked.

## Figures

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
| 12a, 12b | `scripts_linear_cifar/plot_fig12.py` | `fig12a_tradeoff`, `fig12b_matched_gap` |
| 13 | `scripts_linear_cifar/run_5task_cifar_x1scale.py` | `fig13_five_task_cifar` |
| 14 | `scripts_nonlinear/plot_cifar_mlp.py` (MLP input) | `fig14_cifar_mlp` |
| 15 | `scripts_nonlinear/plot_cifar_mlp.py` (end-to-end input) | `fig15_e2e` |
| 16 | `scripts_nonlinear/plot_e2e_multitask_figure.py --metric loss` | `fig16_e2e_multitask` |
| 17 | `scripts_linear_attribute/plot_new_fig5.py --panel 17` | `fig17_awa2_hardsel` |
| 18a, 18b | `scripts_linear_attribute/plot_new_fig5.py --panel 18a` / `18b` | `fig18a_cub_15_outputs`, `fig18b_awa2_85_outputs` |
| 19 | `scripts_linear_attribute/plot_colmix_levels.py` | `fig19_awa2_permutation_levels` |
| paired AwA2 panel (number not assigned) | `scripts_linear_attribute/plot_awa2_paired.py` | `fig_awa2_paired_permutation` |

Each is a pdf and a png, except the attribute figures (5, 9, 17-19 and the
paired AwA2 panel), which are pdf only. Panels 1a-c and 5a are schematics with
no script. The full commands, with the runs each plot needs, are in the folder
READMEs linked at the end.

The CUB-200 and AwA2 figures (5b, 5c, 17, 18a, 18b, 19) and the paired panel use
the top 50 principal components of each task, in the 100-dimensional projected
feature space, for the novelty score and both similarity estimates. CIFAR-100
keeps rank 20 in 768 dimensions. How to rerun the rank-20 and rank-10
configurations, and how the figures of the first arXiv version were made, is in
the [attribute README](scripts_linear_attribute/README.md#other-ranks).

## Quick start

These run on a fresh clone with no dataset, feature cache or GPU, from the
committed `results/`:

```bash
# Figs. 1-3, 6-8: theory and simulation, a few minutes in total
python scripts_theory/fig1_reweighting.py
python scripts_theory/fig2_model.py
python scripts_theory/fig3c_gap_vs_budget.py
python scripts_theory/run_finite_n.py && python scripts_theory/plot_finite_n.py
python scripts_theory/run_small_Ny.py && python scripts_theory/plot_small_Ny.py
python scripts_theory/run_5tasks.py && python scripts_theory/plot_5tasks_manuscript_lambda.py

# Figs. 4, 10, 11: CIFAR-100, in this order
python scripts_linear_cifar/diagnose_gap_edge.py
python scripts_linear_cifar/plot_selection_gap.py
python scripts_linear_cifar/make_fig4.py --pair randpair_s2
python scripts_linear_cifar/make_fig4.py --fig11
python scripts_linear_cifar/plot_rho_density.py

# Figs. 14-16: nonlinear CIFAR-100, plots only
python scripts_nonlinear/plot_cifar_mlp.py --input results/nonlinear/mlp/mlp_sweep_epoch_test_acc.csv
python scripts_nonlinear/plot_cifar_mlp.py --input results/nonlinear/e2e/e2e_epoch_test_acc.csv
python scripts_nonlinear/plot_e2e_multitask_figure.py --metric loss \
    --input results/nonlinear/e2e_multitask/e2e_multitask.csv
```

Fig. 9 also needs no data, but its simulation must be run first
([scripts_linear_attribute](scripts_linear_attribute/README.md)). Figs. 5 and
17-19 and the paired AwA2 panel need the CUB-200 / AwA2 images and extracted features, Figs. 12 and 13 and
any rerun of the sweeps behind Figs. 4, 10, 11 and 14 need the CIFAR-100 feature
cache, and retraining Figs. 15 and 16 needs a CUDA GPU.

All features are CLS embeddings of frozen supervised ViTs (ImageNet-21k
pretraining, ImageNet-1k fine-tuning), as the pinned `timm==1.0.25` loads them.
The "dino" in `cache/dino_features.pt`, in the model alias `dino_vits16`, and in
the other cache file names and some function names is historical: these are not
DINO self-supervised weights. Features extracted on other hardware agree with
ours to about four significant figures, not bit for bit.

## Layout

- `scripts_theory/`: theory and simulation figures (numpy / scipy / matplotlib only).
- `scripts_linear_cifar/`: linear CIFAR-100 experiments; its library is the root `src/`.
- `scripts_linear_attribute/`: CUB-200 and AwA2 attribute regression; has its own `src/`.
- `scripts_nonlinear/`: MLP and end-to-end CIFAR-100 experiments; has its own `src/`.
- `src/`: the library for `scripts_linear_cifar/` (features, scores, solves, estimators).
- `configs/`: defaults and the five-task CIFAR-100 class lists.
- `results/`: committed sweep outputs; `results/attribute/` and `results/fig12/` are not tracked
  (`results/attribute_tables/` holds the small tables derived from them).
- `figs_paper/`: the paper panels. `figs_all/` and `figs_testing/` are scratch, not tracked.
- `data/`, `cache/`: datasets and extracted features, not tracked.

## Conventions

- **Scores** (Section 3; `src/scores.py`, plus a `random` baseline): `residual` is
  $`\Vert W_1\phi(x) - y\Vert^2 / \Vert\phi(x)\Vert^2`$, and `novelty` is
  $`\Vert P_\perp\phi(x)\Vert^2 / \Vert\phi(x)\Vert^2`$, the energy outside the Task 1 subspace.
- **Anchored solve** (Section 3, Appendix A.2): Task 2 is a ridge solve of strength
  $`\lambda`$ that shrinks toward the Task 1 head $`W_1`$, not toward zero.
- **Matched-$`\epsilon_2`$ gap** (Section 4, Appendix D.3): at equal Task 2 test error, $`G = \epsilon_1^{\rm unif} - \epsilon_1^{\rm rule}`$
  and $`G_{\rm rel} = G / \epsilon_1^{\rm unif}`$; positive means the rule forgets less than uniform.
- **Boundary** (Section 4, Appendix A.6): with $`\rho_a`$ the feature and $`\rho_b`$ the readout
  correlation, residual scoring helps above $`\rho_b = \rho_a / 2`$ (task-agreement, `benign` in
  the `regime` column of the CSVs) and hurts below it (task-conflict, `catastrophic`).

## Details per folder

- [scripts_theory/README.md](scripts_theory/README.md): Figures 1-3 and 6-8.
- [scripts_linear_cifar/README.md](scripts_linear_cifar/README.md): Figures 4, 10-13.
- [scripts_linear_attribute/README.md](scripts_linear_attribute/README.md): Figures 5, 9, 17-19, the paired AwA2 panel and the estimator comparison.
- [scripts_nonlinear/README.md](scripts_nonlinear/README.md): Figures 14-16.
