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

These two ids are used unchanged across the whole pipeline: as keys of the
score dict, as selection method ids in `src/selection.py`, as the `rule` column
in `results/reweight/*.csv`, and as the keys of `plot_utils.COLORS`. A name is
never translated between layers.

## The anchored solve

This is the piece to understand before reading anything else.

`src/training.py::train_sequential(W1, X2, Y2, ridge_lambda)` is an **anchored**
(proximal) ridge solve. It shrinks toward the Task 1 head $W_1$, not toward zero:

$$(X_2^\top X_2 + \lambda I)\, V = X_2^\top Y_2 + \lambda V_1, \qquad V = W_2^\top,\ V_1 = W_1^\top$$

The code writes it as `W1 + correction on the residual`, which is algebraically
the same thing (the $X_2^\top X_2 V_1$ terms cancel, leaving $\lambda V_1$).

**Backward-Euler reading.** The solve is exactly one implicit-Euler step of the
Task 2 gradient flow $\dot V = -(GV - H)$ started at $V_1$, with step
$h = 1/\lambda$. Verified to relative Frobenius error 3.4e-13 in float64. So the
experiments sit at a finite-time, early-stopped operating point, *not* at the
gradient-flow fixed point, which would be the $\lambda \to 0$ least-squares
solution. The shipped solve runs in float32 by design.

**The $\lambda$ schedule is fixed, not adaptive.**
$\lambda_0 = 10^{-2}\,\mathrm{tr}(X_2^\top X_2)/D$ is computed **once per pair on
the full Task 2 training features** and reused for every budget, method and
seed. It is *not* recomputed per selected subset, so every method is compared
at equal $\lambda$.

## Reweighting vs hard selection

`src/reweight.py` generalises the solve to per-sample weights:

$$(X^\top \mathrm{diag}(w) X + \lambda I)\, V = X^\top \mathrm{diag}(w) Y + \lambda V_1$$

with raw-score power weights $w_i \propto \sigma_i^{\beta}$, normalised to mean 1.
$\beta = 0$ is uniform; hard selection at budget $B$ is the limiting case where
$w$ is an indicator on the top-$k$. Weights enter as a WLS diagonal, preserving
the covariance tilt the theory reasons about (rank weights do not, which is why
raw-score weights are the default).

**Matched-$\epsilon_2$ comparison.** Comparing rules at one $\lambda$ confounds
forgetting with how much Task 2 was learned. Instead each rule is swept over the
full $\lambda$ grid (`LAM_RATIOS`, 73 points from $10^{6}$ down to $10^{-3}$
times $\lambda_0$, 8 per decade, plus exact $\infty$ and $0$ brackets), reduced
to its monotone branch, and compared to uniform **at equal Task 2 test error**:

$$G(\epsilon_2) = \epsilon_1^{\rm unif}(\epsilon_2) - \epsilon_1^{\rm rule}(\epsilon_2), \qquad G_{\rm rel} = G / \epsilon_1^{\rm unif}$$

reported on a 41-point grid in $u$, the normalised position along uniform's
reachable $\epsilon_2$ range. Positive $G$ means the rule forgets less than
uniform at the same Task 2 performance. All of this runs in float64 on CPU from
a single `eigh` per weighting.

**Conventions of the shipped experiment** (`scripts/run_reweight_sweep.py`):
50 random 5-class CIFAR-100 pairs, a single shared 5-neuron head, Task 1 ridge
$10^{-3}\,\mathrm{tr}(X_1^\top X_1)/D$, $\lambda_{\rm ref} = \lambda_0$,
$\beta \in \{1, 2, 4\}$, and hard budgets $B \in \{0.7, 0.5, 0.3\}$.

## Structure

```
DS4CL/
├── src/                   # library of pure functions on CPU tensors
│   ├── backbone.py        # ViT-B/16 feature extraction -> cache/dino_features.pt
│   ├── data.py            # CIFAR-100 task pairs, readout layouts
│   ├── subspace.py        # PCA, rho_a / rho_b, projectors
│   ├── scores.py          # the novelty and residual scores
│   ├── selection.py       # budgeted top-k selection
│   ├── training.py        # the anchored solve (float32, shipped)
│   ├── reweight.py        # weighted anchored solve + matched-eps2 (float64)
│   ├── evaluation.py      # retention, task2_perf, transfer, joint_J
│   └── plot_utils.py      # colors, rcParams, display names
├── scripts/               # CIFAR-100 experiments (Figure 4)
│   ├── run_sweep_exp1.py          # per-pair setup shared by the sweeps (prepare_pair_context)
│   ├── run_reweight_sweep.py      # -> results/reweight/lambda_sweep.csv
│   ├── run_selection_sweep.py     # -> results/reweight/selection_sweep.csv
│   ├── make_fig4.py               # -> fig4a / fig4b / fig4c
│   ├── plot_reweight_tradeoff.py  # dense trade-off cache used by fig4a
│   ├── reweight_common.py         # shared helpers; save_both / out_dirs
│   ├── diagnose_gap_edge.py       # also writes gap_edge_u_lo.txt      <- make_fig4 needs it
│   └── plot_selection_gap.py      # also writes selection_gap_u_lo.txt <- make_fig4 needs it
├── theory_scripts/        # theory + simulation figures (no torch)
│   ├── fig1_reweighting.py        # -> fig1b_1d
│   ├── fig2_model.py              # -> fig2a..fig2f  (+ _clean variants)
│   ├── fig3_selection.py          # -> fig3
│   ├── run_finite_n.py            # -> results/finite_n_gap.csv
│   └── plot_finite_n.py           # -> fig_supp_finite_n
├── figs_paper/            # FINAL paper panels only: the numbered fig<N>* stems
├── figs_all/              # created on run: working copies + diagnostics (gitignored)
├── results/               # only what a current figure needs
└── configs/default.yaml
```

Everything runs from the repo root as `python scripts/<name>.py`; each inserts
the repo root and its own directory into `sys.path`. Nothing is pip-installed.

`data/` (CIFAR-100) and `cache/` (the feature cache `cache/dino_features.pt`,
about 185 MB) are gitignored; Step 1 below creates both.

**Two scripts are kept for their side outputs, not their figures.**
`make_fig4.py` opens `results/reweight/gap_edge_u_lo.txt` and
`selection_gap_u_lo.txt` with no fallback and asserts they agree; those are
written by `diagnose_gap_edge.py` and `plot_selection_gap.py`. Both must run
before fig4b can be built.

## Reproducing the results

Setup (Python 3.12; `requirements.txt` pins the versions every committed result
was produced with):

```bash
pip install -r requirements.txt
```

All commands run from the repo root. Every script is deterministic (fixed
seeds), so a rerun rewrites the committed CSVs and figures unchanged. This was
checked on 2026-09-23: the theory CSV and every theory and CIFAR figure
regenerated byte-identical (CSVs, captions) or pixel-identical (PNGs).

### Theory and simulation (Figures 1-3, finite-sample supplement)

These use only numpy / scipy / matplotlib / seaborn: no torch, no dataset, no
GPU. All four run in under a minute in total on a laptop CPU.

```bash
python theory_scripts/fig1_reweighting.py   # fig1b_1d
python theory_scripts/fig2_model.py         # fig2a..fig2f (+ _clean variants)
python theory_scripts/fig3_selection.py     # fig3
python theory_scripts/run_finite_n.py       # -> results/finite_n_gap.csv (~30 s)
python theory_scripts/plot_finite_n.py      # fig_supp_finite_n (+ _clean)
```

To write figures somewhere other than `figs_paper/` + `figs_all/`, pass a
directory as the first argument of `fig1`-`fig3`, or `--outdir` to
`plot_finite_n.py`.

All simulations use the linear teacher-student model: latent
$s \sim \mathcal N(0, I_{N_s})$, features $x = A_\mu s \in \mathbb R^{N_x}$,
targets $y = B_\mu s \in \mathbb R^{N_y}$, map entries $\mathcal N(0, 1/N_s)$.
The first $d = \alpha N_s$ latent coordinates are shared between the two tasks,
coupled at feature correlation $\rho_a$; the readouts are coupled at $\rho_b$.

| | Fig. 2 (b, c, d) | Fig. 3 | Supp. finite-$n$ |
|---|---|---|---|
| latent dim $N_s$ | 8 | 50 | 200 |
| shared latent dims $d$ ($\alpha = 0.5$) | 4 | 25 | 100 |
| feature dim $N_x$ ($\gamma = N_s/N_x$) | 4000 ($\gamma = 0.002$) | 2000 ($\gamma = 0.025$) | 4000 ($\gamma = 0.05$) |
| target dim $N_y$ | 256 | 120 | 1600 |
| $\rho_a$ | 0.9 | 0.9 (dial: 0.3, 0.5, 0.7, 0.9) | 0.8 |
| $\rho_b$ (agreement / conflict) | 0.7 / 0.1 | 0.8 / 0.1 | 0.2 (conflict only) |
| latent samples drawn | pool of 300,000 per seed; 150,000 kept per rule | one pool of 200,000 | $n = N_s \cdot \{2, 5, 10, 20, 50, 100\}$ = 400 ... 20,000 per pool |
| how samples are kept | uniform: first 150k; novelty / residual: 150k resampled with replacement, $p_i \propto$ score | reweighting: all 200k, weight $\propto$ score; selection: top 30% by score (60,000) | reweighting: all $n$, weight $\propto$ score; selection: top 25% by novelty |
| repeats | 32 seeds (map draw + pool each) | 1 map draw (seed 1), 1 pool (seed 0) | 1 map draw (seed 0), 12 pools per $n$ |
| $\lambda$ grid | 41 points, $\gamma^{-1} \cdot 10^{[-3, 3]}$ | 12 points (markers), 40 (uniform reference) | 15 points (schemes), 201 (reference) |
| error bars | mean $\pm$ SEM over seeds | none (single draw) | t-based 95% CI over pools |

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

**Step 2: sweeps.** Each sweep is the anchored ridge solve over 73 values of
$\lambda/\lambda_0$ from $10^6$ down to $10^{-3}$, plus exact $\lambda = \infty$ / $0$.

```bash
python scripts/run_reweight_sweep.py    # ~7 min;  -> results/reweight/lambda_sweep.csv
python scripts/run_selection_sweep.py   # ~3 min;  -> results/reweight/selection_sweep.csv
```

`run_reweight_sweep.py` covers soft reweighting (uniform, plus novelty and
residual at $\beta \in \{1,2,4\}$) and a first set of hard budgets. It is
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
python scripts/make_fig4.py --lambdas            # fig4c_lambda{100,10,1,0p1,0p01}
```

Step 3 takes about 2 minutes. The committed `results/` already holds the Step 2
outputs, so Step 3 can be run on a fresh clone without the feature cache.
A bare `make_fig4.py` picks the median-$\rho_a$ pair for panel a; the paper's
fig4a uses `--pair randpair_s2`.

## Figures

| stem | what | from |
|---|---|---|
| `fig1b_1d` | what reweighting vs a hard cutoff does to the latent population | `fig1_reweighting.py` |
| `fig2a`..`fig2f` | model panels, trade-off curves and task planes (also `_clean`) | `fig2_model.py` |
| `fig3` | retention gap by score and scheme, plus the inflation-ratio dial | `fig3_selection.py` |
| `fig4a`, `fig4b`, `fig4c` | single-pair trade-off, matched-$\epsilon_2$ gap, fixed-$\lambda$ bars (+ `fig4c_eps2`, `fig4a_alt*`, `fig4c_lambda*` variants) | `make_fig4.py` |
| `fig_supp_finite_n` | finite-sample validation: the gap vs pool size $n/N_s$ | `plot_finite_n.py` |

These are exactly the contents of `figs_paper/`; each is also copied to
`figs_all/`, which additionally holds working and diagnostic figures that are
not in the paper. Every figure is written as both `.pdf` and `.png`.

## License

MIT; see `LICENSE`.
