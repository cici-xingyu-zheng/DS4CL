# Theory and simulation (Figures 1-3, 6-8)

These scripts use only numpy / scipy / matplotlib / seaborn: no torch, no
dataset, no GPU. Commands run from the repo root. Notation is in the
[top-level README](../README.md#conventions).

## Figures 1-3

Together they run in about a minute on a laptop CPU.

```bash
python scripts_theory/fig1_reweighting.py
python scripts_theory/fig2_model.py
python scripts_theory/fig3c_gap_vs_budget.py
```

Pass a directory as the first argument to write the figures there instead.
`fig3c_gap_vs_budget.py` also writes its numerics to `results/fig3c_G/`, which
is not tracked.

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

## Figures 6-8

Each run / plot pair takes under a minute, except where noted.

```bash
# Fig. 6
python scripts_theory/run_finite_n.py    # -> results/finite_n_gap.csv
python scripts_theory/plot_finite_n.py
# Fig. 7
python scripts_theory/run_small_Ny.py    # -> results/small_Ny.json
python scripts_theory/plot_small_Ny.py

# Fig. 8: five sequential tasks. Run before plotting: results/5tasks/ is not committed.
python scripts_theory/run_5tasks.py                     # ~1 min; -> results/5tasks/ (17 MB)
python scripts_theory/plot_5tasks_manuscript_lambda.py
```

- **Finite pool** (`fig6_finite_n`): the matched-loss gap when the Task 2
  covariance is estimated from $`n`$ samples rather than known exactly, for
  $`n/N_s \in \{2, \ldots, 100\}`$ ($`N_s = 200`$, 12 pools per $`n`$).
- **Small target dimension** (`fig7a`-`fig7c`): the residual gap with the
  realised rank-$`N_y`$ score matrix instead of its block mean, against $`N_y`$
  and over the $`(\rho_a, \rho_b)`$ plane ($`N_s = 20`$). The boundary
  $`\rho_b = \rho_a / 2`$ is exact in the block-mean theory, which holds at large
  $`N_y`$; at small $`N_y`$ the residual rule's zero crossing sits above it.
- **Five tasks** (`fig8a`, `fig8b`): task-1 and average past-task loss gaps
  at matched current-task loss for agreement, conflict and switching sequences
  (the Fig. 2 model, 100 realizations, settings in `run_5tasks_config.json`).
