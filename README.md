# DS4CL

Score-based data selection and reweighting for two-task continual learning on a
frozen representation.

Two tasks are learned in sequence and share one feature space and one linear
readout. Task 2 training samples are either **selected** (keep a budgeted top-k)
or **reweighted** (weight every sample by its score), and we measure what that
costs Task 1. The question the code is built to answer is not "does selection
help" but "at the same Task 2 error, which rule forgets less".

Task pairs are characterised by two scalars from the structured task model:

- $\rho_a$ (feature correlation): overlap of the two tasks' principal subspaces.
- $\rho_b$ (readout correlation): alignment of independently trained heads
  inside that shared subspace.

The regime boundary is $\rho_b = \rho_a / 2$: below it the pair is
**task-conflict** (catastrophic), above it **task-agreement** (benign).

## Scores

Two rules, plus a `random` baseline. `src/scores.py` returns exactly these.

| id | definition | intuition |
|----|-----------|-----------|
| `residual` | $\dfrac{\|W_1\phi(x) - y\|^2}{\|\phi(x)\|^2}$ | hard examples: where the Task 1 head is already wrong. Theory: $s^\top R s$ |
| `novelty` | $\dfrac{\|P_\perp \phi(x)\|^2}{\|\phi(x)\|^2}$ | energy outside the Task 1 subspace. Theory: $s^\top \Sigma_\perp s$ |

$R$ is the Task 1 residual covariance and $P_\perp$ projects onto the complement
of the Task 1 training subspace.

**The normalization is the definition, not a variant.** Undivided, both
quantities grow with $\|\phi(x)\|$, so large-norm samples rank high regardless
of direction. Dividing by $\|\phi(x)\|^2$ isolates direction, which is what the
theory's isotropic-latent assumption describes.

## The anchored solve

`src/training.py::train_sequential(W1, X2, Y2, ridge_lambda)` is an **anchored**
(proximal) ridge solve. It shrinks toward the Task 1 head $W_1$, not toward zero:

$$(X_2^\top X_2 + \lambda I)\, V = X_2^\top Y_2 + \lambda V_1, \qquad V = W_2^\top,\ V_1 = W_1^\top$$

**Backward-Euler reading.** The solve is exactly one implicit-Euler step of the
Task 2 gradient flow $\dot V = -(GV - H)$, with $G = X_2^\top X_2$ and
$H = X_2^\top Y_2$, started at $V_1$ with step
$h = 1/\lambda$. Verified to relative Frobenius error 3.4e-13 in float64. So the
experiments sit at a finite-time, early-stopped operating point, *not* at the
gradient-flow fixed point, which would be the $\lambda \to 0$ least-squares
solution.

**The $\lambda$ schedule is fixed, not adaptive.**
The default
$\lambda = 10^{-2}\,\mathrm{tr}(X_2^\top X_2)/D$ is computed **once per pair on
the full Task 2 training features** and reused for every budget, method and
seed. It is *not* recomputed per selected subset, so every method is compared
at equal $\lambda$.

## Reweighting vs hard selection

`src/reweight.py` generalises the solve to reweighting, where each Task 2 sample
is weighted by its score $\sigma_i$ (normalised to mean 1):

$$(X^\top \mathrm{diag}(\sigma) X + \lambda I)\, V = X^\top \mathrm{diag}(\sigma) Y + \lambda V_1$$

Uniform is $\sigma_i \equiv 1$. Hard selection at budget $B$ instead keeps the
top-$k$ samples by score ($k = B N$) with equal weight.

**Matched-$\epsilon_2$ comparison.** Comparing rules at one $\lambda$ confounds
forgetting with how much Task 2 was learned. Instead each rule is swept over the
full $\lambda$ grid (73 log-spaced values from $10^{4}$ down to $10^{-5}$ times
$\mathrm{tr}(X_2^\top X_2)/D$, bracketed by the exact limits $\lambda \to \infty$
and $\lambda \to 0$), reduced to its monotone branch, and
compared to uniform **at equal Task 2 test error**:

$$G(\epsilon_2) = \epsilon_1^{\rm unif}(\epsilon_2) - \epsilon_1^{\rm rule}(\epsilon_2), \qquad G_{\rm rel} = G / \epsilon_1^{\rm unif}$$

reported on a 41-point grid in $u$, the normalised position along uniform's
reachable $\epsilon_2$ range. Positive $G$ means the rule forgets less than
uniform at the same Task 2 performance.

**Conventions of the shipped experiment** (`scripts/run_reweight_sweep.py`):
50 random 5-class CIFAR-100 pairs, a single shared 5-neuron head, Task 1 ridge
$10^{-3}\,\mathrm{tr}(X_1^\top X_1)/D$, fixed-$\lambda$ results at the default $\lambda$, and
hard budgets $B \in \{0.7, 0.5, 0.3\}$.

## Reproducing the results

Setup (Python 3.12; `requirements.txt` pins the versions every committed result
was produced with):

```bash
pip install -r requirements.txt
```

All commands run from the repo root. Every script is deterministic (fixed
seeds), so a rerun reproduces the committed results and figures exactly.

### Theory and simulation (Figures 1-3)

These use only numpy / scipy / matplotlib / seaborn: no torch, no dataset, no
GPU. Together they run in under a minute on a laptop CPU.

```bash
python theory_scripts/fig1_reweighting.py   # fig1b_1d
python theory_scripts/fig2_model.py         # fig2a..fig2f (+ _clean variants)
python theory_scripts/fig3_selection.py     # fig3
```

Figures go to `figs_paper/`; pass a directory as the first argument to write
them elsewhere.

All simulations use the linear teacher-student model: latent
$s \sim \mathcal N(0, I_{N_s})$, features $x = A_\mu s \in \mathbb R^{N_x}$,
targets $y = B_\mu s \in \mathbb R^{N_y}$, map entries $\mathcal N(0, 1/N_s)$.
The first $d = \alpha N_s$ latent coordinates are shared between the two tasks,
coupled at feature correlation $\rho_a$; the readouts are coupled at $\rho_b$.

| | Fig. 2 (b, c, d) | Fig. 3 |
|---|---|---|
| latent dim $N_s$ | 8 | 50 |
| shared latent dims $d$ ($\alpha = 0.5$) | 4 | 25 |
| feature dim $N_x$ ($\gamma = N_s/N_x$) | 4000 ($\gamma = 0.002$) | 2000 ($\gamma = 0.025$) |
| target dim $N_y$ | 256 | 120 |
| $\rho_a$ | 0.9 | 0.9 (dial: 0.3, 0.5, 0.7, 0.9) |
| $\rho_b$ (agreement / conflict) | 0.7 / 0.1 | 0.8 / 0.1 |
| latent samples drawn | pool of 300,000 per seed; 150,000 kept per rule | one pool of 200,000 |
| how samples are kept | uniform: first 150k; reweighting: 150k resampled with replacement, $p_i \propto \sigma_i$ | reweighting: all 200k, weight $\sigma_i$; selection: top 30% by score (60,000) |
| repeats | 32 seeds (map draw + pool each) | 1 map draw (seed 1), 1 pool (seed 0) |
| $\lambda$ grid | 41 points, $\gamma^{-1} \cdot 10^{[-3, 3]}$ | 12 points (markers), 40 (uniform reference) |
| error bars | mean $\pm$ SEM over seeds | none (single draw) |

Losses are evaluated as exact population quantities given the training
covariance; there is no test-set sampling. Fig. 2 panels a, e, f and all of
Fig. 1 are closed-form (Fig. 1 is grid quadrature, no sampling). Fig. 2 uses a
small $N_s$ on purpose, and Fig. 3 a large one; the reason is in the comment
block at the top of section 1 of each script.

### CIFAR-100 experiments (Figure 4)

Setting: 50 random task pairs (`generate_random_pairs(seed=0)`, named
`randpair_s0` .. `randpair_s49`). Each pair is two disjoint sets of 5 CIFAR-100
fine classes, so each task has 2,500 training and 500 test images. Features are
the 768-d CLS embedding of a frozen ViT-B/16.
The two tasks share one 5-neuron linear head. Scores are computed on task-2
training features, and eps1 / eps2 are task-1 / task-2 test MSE.

**Step 1: features (once).** This downloads CIFAR-100 (~170 MB) into `data/` and
the pretrained ViT weights from Hugging Face. It needs a GPU (CUDA or Apple
MPS; it falls back to CPU, slowly). It writes `cache/dino_features.pt`
(~185 MB: 50,000 x 768 train, 10,000 x 768 test). Everything after this step
runs on CPU. The backbone is timm's `vit_base_patch16_224`, which with the
pinned timm resolves to the supervised `augreg2_in21k_ft_in1k` weights.
Despite the names `load_dino_backbone` and `dino_features.pt`, these are
**not** DINO self-supervised weights.

```bash
python -m src.backbone --output cache/dino_features.pt
```

**Step 2: sweeps.** Each sweep is the anchored ridge solve over 73 log-spaced
values of $\lambda$ from $10^{4}$ down to $10^{-5}$ times $\mathrm{tr}(X_2^\top X_2)/D$
(8 per decade), bracketed by the exact limits $\lambda \to \infty$ (the head stays
at $W_1$) and $\lambda \to 0$ (the gradient-flow fixed point: least squares on the
Task 2 row space, $W_1$ elsewhere).

```bash
python scripts/run_reweight_sweep.py    # ~7 min;  -> results/reweight/lambda_sweep.csv
python scripts/run_selection_sweep.py   # ~3 min;  -> results/reweight/selection_sweep.csv
```

`run_reweight_sweep.py` covers reweighting (uniform, novelty, residual). It is
resumable per pair. `run_selection_sweep.py` covers hard selection at
$B \in \{0.7, 0.5, 0.3\}$; its uniform-at-$B$ reference uses seed = pair index.
It rewrites its output on each run. Both accept `--limit-pairs N` for a quick
smoke run.

**Step 3: figures.** Order matters for the first two lines: they write
`results/reweight/gap_edge_u_lo.txt` and `selection_gap_u_lo.txt`, which
`make_fig4.py` requires.

```bash
python scripts/diagnose_gap_edge.py
python scripts/plot_selection_gap.py

# Figure 4
python scripts/make_fig4.py --pair randpair_s2   # fig4a, fig4b, fig4c
python scripts/make_fig4.py --alts               # fig4a_alt1..11 (alternative pairs for panel a)
python scripts/make_fig4.py --lambdas            # fig4c_lambda{100,10,1,0p1,0p01}: 100x .. 0.01x the default lambda
```

Step 3 takes about 2 minutes. The committed `results/` already holds the Step 2
outputs, so Step 3 can be run on a fresh clone without the feature cache.
A bare `make_fig4.py` picks the median-$\rho_a$ pair for panel a; the paper's
fig4a uses `--pair randpair_s2`.
