# Linear CIFAR-100 experiments (Figures 4, 10-13)

Commands run from the repo root; the library is the root `src/`. The scores
and the gap $`G`$ are summarised in the
[top-level README](../README.md#conventions).

## Setting

50 random task pairs (`generate_random_pairs(seed=0)`, named `randpair_s0` ..
`randpair_s49`). Each pair is two disjoint sets of 5 CIFAR-100 fine classes, so
each task has 2,500 training and 500 test images. The two tasks share one
5-neuron linear head. Scores are computed on task-2 training features, and
eps1 / eps2 are task-1 / task-2 test MSE. The task-1 subspace (for novelty,
$`\rho_a`$ and $`\rho_b`$) is the top $`k = 20`$ principal components of the
task-1 training features. Empirically (`src/subspace.py`,
`src/pair_context.py`):

- $`\hat\rho_a`$ is the mean of the canonical correlations above 0.3 between the
  top-20 principal subspaces of the two tasks' training features.
- $`\hat\rho_b`$ is $`\sqrt 2`$ times the cosine between $`W_1`$ and an independently
  trained Task 2 head (ridge at the default $`\lambda`$), both projected onto the
  task-1 subspace.

## The solve

Task 2 is learned with the anchored (proximal) ridge solve, with
$`V = W_2^\top`$ and $`V_1 = W_1^\top`$:

$$(X_2^\top X_2 + \lambda I)\, V = X_2^\top Y_2 + \lambda V_1$$

It is implemented in `src/reweight.py` (`anchored_sweep`: one float64
eigendecomposition of $`X_2^\top X_2`$ per run, then every $`\lambda`$ is a
diagonal rescale). It is exactly one implicit-Euler step of size $`1/\lambda`$ of
the Task 2 gradient flow $`\dot V = -(X_2^\top X_2 V - X_2^\top Y_2)`$ started
at $`V_1`$.

Reweighting uses the same solve with each Task 2 sample weighted by its score
$`\sigma_i`$ (normalised to mean 1):

$$(X^\top \mathrm{diag}(\sigma) X + \lambda I)\, V = X^\top \mathrm{diag}(\sigma) Y + \lambda V_1$$

Uniform is $`\sigma_i \equiv 1`$. Hard selection at budget $`B`$ instead keeps the
top-$`k`$ samples by score ($`k = B N`$) with equal weight.

**$`\lambda`$ grid.** Every sweep covers 73 log-spaced values of $`\lambda`$ from
$`10^{4}`$ down to $`10^{-5}`$ times $`\mathrm{tr}(X_2^\top X_2)/D`$ (8 per decade),
bracketed by the exact limits $`\lambda \to \infty`$ (the head stays at $`W_1`$)
and $`\lambda \to 0`$ (the gradient-flow fixed point: least squares on the Task 2
row space, $`W_1`$ elsewhere). The default
$`\lambda = 10^{-2}\,\mathrm{tr}(X_2^\top X_2)/D`$ is computed once per pair on
the full Task 2 training features and reused for every budget, method and
seed.

**Matched-$`\epsilon_2`$ comparison.** Each rule's sweep is reduced to its
monotone branch and compared to uniform at equal Task 2 test error:

$$G(\epsilon_2) = \epsilon_1^{\rm unif}(\epsilon_2) - \epsilon_1^{\rm rule}(\epsilon_2), \qquad G_{\rm rel} = G / \epsilon_1^{\rm unif}$$

reported on a 41-point grid in $`u`$, the normalised position along uniform's
reachable $`\epsilon_2`$ range.

**Other conventions of the shipped experiment:** Task 1 ridge
$`10^{-3}\,\mathrm{tr}(X_1^\top X_1)/D`$, reweighting with $`\sigma_i^\beta`$ for
$`\beta \in \{1, 2, 4\}`$ ($`\beta = 1`$ in Fig. 4), fixed-$`\lambda`$ results at
the default $`\lambda`$, and hard budgets $`B \in \{0.7, 0.5, 0.3\}`$.

## Step 1: features (once)

The backbone is timm's `vit_base_patch16_224` with the `augreg2_in21k_ft_in1k`
weights; the feature is the 768-d CLS embedding. Images are resized to 224 and
normalised with the ImageNet mean and std (`src/data.py::load_cifar100`).

This step downloads CIFAR-100 (about 170 MB) into `data/` and the pretrained
ViT weights from Hugging Face. It needs a GPU (CUDA or Apple MPS; it falls back
to CPU, slowly). It writes `cache/dino_features.pt` (about 185 MB: 50,000 x 768
train, 10,000 x 768 test). Everything after this step runs on CPU.

```bash
python -m src.backbone --output cache/dino_features.pt
```

## Step 2: sweeps

```bash
rm results/reweight/lambda_sweep.csv
python scripts_linear_cifar/run_reweight_sweep.py    # ~2 min;  -> results/reweight/lambda_sweep.csv
python scripts_linear_cifar/run_selection_sweep.py   # ~3 min;  -> results/reweight/selection_sweep.csv
```

`run_reweight_sweep.py` covers reweighting (uniform, and novelty / residual at
each $`\beta`$). It is resumable per pair: pairs already in the output file are
skipped, so without the `rm` it does nothing on a fresh clone (or pass
`--output` to write elsewhere). `run_selection_sweep.py` covers hard selection
at each budget; its uniform-at-$`B`$ reference uses seed = pair index, and for
the first 5 pairs $`B = 0.3`$ is repeated with three more seeds as a
sensitivity check. It rewrites its output on each run. Both accept
`--limit-pairs N` for a quick smoke run.

## Step 3: figures

Order matters for the first two lines: they write
`results/reweight/gap_edge_u_lo.txt` and `selection_gap_u_lo.txt`, which
`make_fig4.py` requires. They also write the other diagnostic tables in
`results/reweight/`.

```bash
python scripts_linear_cifar/diagnose_gap_edge.py
python scripts_linear_cifar/plot_selection_gap.py

# Figure 4, and Fig. 11b
python scripts_linear_cifar/make_fig4.py --pair randpair_s2
# Figure 11a, its three pairs
python scripts_linear_cifar/make_fig4.py --fig11
```

Step 3 takes about a minute. The committed `results/` already holds the Step 2
outputs, so Step 3 can be run on a fresh clone without the feature cache.
A bare `make_fig4.py` picks the median-$`\rho_a`$ pair for panel a; the paper's
Fig. 4a needs `--pair randpair_s2`.

## Further figures

```bash
# Fig. 10: estimated (rho_a, rho_b) of the 50 pairs, from the committed sweep
python scripts_linear_cifar/plot_rho_density.py

# Spectra of the 50 pairs for the estimator comparison of scripts_linear_attribute/.
# Needs the feature cache; its output results/reweight/pair_spectra.csv is committed.
python scripts_linear_cifar/save_pair_spectra.py

# Fig. 12: Fig. 4a / 4b with 50 classes per task. Needs the feature cache;
# results/fig12/ is not committed.
python scripts_linear_cifar/run_reweight_sweep.py --classes-per-task 50 \
    --output results/fig12/lambda_sweep.csv                # ~13 min
python scripts_linear_cifar/run_selection_sweep.py --classes-per-task 50 \
    --budgets 0.7 --output results/fig12/selection_sweep.csv   # ~4 min
python scripts_linear_cifar/plot_fig12.py                  # -> fig12a_tradeoff, fig12b_matched_gap

# Fig. 13: five-task sequences. Needs the feature cache; run in this order,
# results/five_task_cifar/ is not committed.
python scripts_linear_cifar/run_5task_cifar.py             # ~4 min; -> results/five_task_cifar/
python scripts_linear_cifar/run_5task_cifar_x1scale.py     # ~1 min
```

The 50 sequences extend the 50 pairs with three more five-class tasks; their
class lists are read from `configs/five_task_cifar_sequences.json`.

Fig. 12 repeats Fig. 4a and 4b with 50 classes per task: each of the 50 random
pairs (`generate_random_pairs(classes_per_task=50, seed=0)`) splits the 100
CIFAR-100 classes into two tasks of 50 that share one 50-output head. Every
task uses all 500 training and all 100 test images of each of its classes
(25,000 and 5,000 images). The PCA rank is 20, hard selection is at $`B = 0.7`$
only, panel a shows `randpair_s2`, and everything else is the Fig. 4 protocol.
