# Two-task CIL class-composition controls: 30 sequences (randseq_s0 .. randseq_s29)

## Task-1 baseline (epoch 0)

All ten conditions within each sequence start from the exact same task-1 checkpoint (verified identical across all 10 conditions in all 30 sequences). CIL accuracy uses the 10 outputs of tasks 1 and 2 throughout; MSE is the softmax squared error averaged over all 25 outputs.

| metric | mean ± SEM (30 sequences) | min | max |
|---|---|---|---|
| Task-1 CIL acc | 0.984 ± 0.002 | 0.944 | 0.996 |
| Task-1 TIL acc | 0.984 ± 0.002 | 0.944 | 0.996 |
| Task-1 test MSE | 0.00107 ± 0.00013 | 0.00033 | 0.00379 |
| Task-2 test MSE (before training) | 0.05563 ± 0.00063 | 0.04867 | 0.06466 |
| Feature subspace overlap rho_a (task 1 vs 2) | 0.520 ± 0.008 | 0.427 | 0.605 |

## Accuracy, test MSE and newest-task shift at epochs 15 and 50

Mean ± SEM over 30 sequences. `frac_newest` is the fraction of task-1 test images predicted as a task-2 class under CIL. `grad_kept` is the mean over epochs 1..E of the per-epoch fraction of squared gradient norm retained by GPM.

**Epoch 15**

| projection | selection | CIL task 1 | CIL task 2 | TIL task 1 | TIL task 2 | MSE task 1 | MSE task 2 | frac_newest | grad_kept (1..E) |
|---|---|---|---|---|---|---|---|---|---|
| No projection | Random | 0.631 ± 0.023 | 0.983 ± 0.004 | 0.971 ± 0.004 | 0.983 ± 0.004 | 0.02262 ± 0.00150 | 0.00107 ± 0.00021 | 0.366 ± 0.023 | – |
| No projection | Novelty | 0.759 ± 0.022 | 0.963 ± 0.010 | 0.980 ± 0.003 | 0.967 ± 0.010 | 0.01486 ± 0.00121 | 0.00226 ± 0.00061 | 0.237 ± 0.022 | – |
| No projection | Balanced random | 0.632 ± 0.023 | 0.985 ± 0.003 | 0.973 ± 0.003 | 0.985 ± 0.003 | 0.02269 ± 0.00151 | 0.00100 ± 0.00019 | 0.366 ± 0.023 | – |
| No projection | Balanced novelty | 0.709 ± 0.025 | 0.980 ± 0.004 | 0.976 ± 0.003 | 0.980 ± 0.004 | 0.01837 ± 0.00161 | 0.00130 ± 0.00022 | 0.287 ± 0.026 | – |
| No projection | Count-matched random | 0.675 ± 0.023 | 0.964 ± 0.011 | 0.975 ± 0.003 | 0.964 ± 0.011 | 0.01964 ± 0.00129 | 0.00200 ± 0.00053 | 0.322 ± 0.023 | – |
| GPM 0.95 | Random | 0.982 ± 0.002 | 0.895 ± 0.018 | 0.984 ± 0.002 | 0.938 ± 0.013 | 0.00124 ± 0.00012 | 0.00606 ± 0.00099 | 0.003 ± 0.001 | 0.0672 ± 0.0018 |
| GPM 0.95 | Novelty | 0.983 ± 0.002 | 0.847 ± 0.015 | 0.984 ± 0.002 | 0.908 ± 0.015 | 0.00113 ± 0.00012 | 0.00906 ± 0.00091 | 0.001 ± 0.000 | 0.0802 ± 0.0024 |
| GPM 0.95 | Balanced random | 0.982 ± 0.002 | 0.896 ± 0.017 | 0.984 ± 0.002 | 0.940 ± 0.013 | 0.00124 ± 0.00012 | 0.00602 ± 0.00098 | 0.003 ± 0.001 | 0.0673 ± 0.0018 |
| GPM 0.95 | Balanced novelty | 0.984 ± 0.002 | 0.887 ± 0.013 | 0.984 ± 0.002 | 0.951 ± 0.009 | 0.00116 ± 0.00012 | 0.00670 ± 0.00080 | 0.001 ± 0.000 | 0.0768 ± 0.0024 |
| GPM 0.95 | Count-matched random | 0.983 ± 0.002 | 0.849 ± 0.019 | 0.984 ± 0.002 | 0.893 ± 0.018 | 0.00119 ± 0.00012 | 0.00869 ± 0.00111 | 0.002 ± 0.000 | 0.0702 ± 0.0020 |

**Epoch 50**

| projection | selection | CIL task 1 | CIL task 2 | TIL task 1 | TIL task 2 | MSE task 1 | MSE task 2 | frac_newest | grad_kept (1..E) |
|---|---|---|---|---|---|---|---|---|---|
| No projection | Random | 0.580 ± 0.023 | 0.984 ± 0.003 | 0.970 ± 0.004 | 0.984 ± 0.003 | 0.02575 ± 0.00155 | 0.00100 ± 0.00021 | 0.418 ± 0.023 | – |
| No projection | Novelty | 0.699 ± 0.026 | 0.975 ± 0.007 | 0.978 ± 0.003 | 0.976 ± 0.007 | 0.01819 ± 0.00144 | 0.00154 ± 0.00038 | 0.298 ± 0.026 | – |
| No projection | Balanced random | 0.579 ± 0.022 | 0.985 ± 0.003 | 0.971 ± 0.004 | 0.985 ± 0.003 | 0.02586 ± 0.00155 | 0.00093 ± 0.00019 | 0.419 ± 0.023 | – |
| No projection | Balanced novelty | 0.659 ± 0.026 | 0.981 ± 0.004 | 0.974 ± 0.003 | 0.981 ± 0.004 | 0.02136 ± 0.00169 | 0.00119 ± 0.00023 | 0.337 ± 0.026 | – |
| No projection | Count-matched random | 0.611 ± 0.024 | 0.977 ± 0.007 | 0.974 ± 0.003 | 0.978 ± 0.007 | 0.02336 ± 0.00146 | 0.00133 ± 0.00035 | 0.386 ± 0.024 | – |
| GPM 0.95 | Random | 0.972 ± 0.004 | 0.960 ± 0.006 | 0.980 ± 0.003 | 0.974 ± 0.005 | 0.00192 ± 0.00028 | 0.00230 ± 0.00032 | 0.013 ± 0.004 | 0.0660 ± 0.0022 |
| GPM 0.95 | Novelty | 0.982 ± 0.002 | 0.908 ± 0.011 | 0.984 ± 0.002 | 0.948 ± 0.011 | 0.00124 ± 0.00012 | 0.00560 ± 0.00079 | 0.004 ± 0.001 | 0.0802 ± 0.0024 |
| GPM 0.95 | Balanced random | 0.973 ± 0.004 | 0.959 ± 0.007 | 0.981 ± 0.003 | 0.972 ± 0.006 | 0.00191 ± 0.00027 | 0.00231 ± 0.00034 | 0.013 ± 0.004 | 0.0660 ± 0.0022 |
| GPM 0.95 | Balanced novelty | 0.978 ± 0.003 | 0.939 ± 0.005 | 0.983 ± 0.002 | 0.971 ± 0.005 | 0.00146 ± 0.00017 | 0.00352 ± 0.00029 | 0.007 ± 0.002 | 0.0758 ± 0.0027 |
| GPM 0.95 | Count-matched random | 0.978 ± 0.002 | 0.929 ± 0.013 | 0.983 ± 0.002 | 0.947 ± 0.013 | 0.00149 ± 0.00013 | 0.00434 ± 0.00088 | 0.007 ± 0.001 | 0.0683 ± 0.0020 |

## Paired comparisons at epochs 15 and 50

First minus second within each sequence: mean ± SEM (positive / negative / equal).

**Epoch 15**

| projection | comparison | CIL task 1 | CIL task 2 | TIL task 2 | MSE task 1 | MSE task 2 |
|---|---|---|---|---|---|---|
| No projection | Novelty − Random | +0.127 ± 0.010 (30/0/0) | -0.019 ± 0.010 (3/16/11) | -0.016 ± 0.009 (3/13/14) | -0.00776 ± 0.00070 (0/30/0) | +0.00120 ± 0.00057 (25/5/0) |
| No projection | Balanced novelty − Balanced random | +0.078 ± 0.006 (30/0/0) | -0.005 ± 0.001 (1/20/9) | -0.005 ± 0.001 (1/19/10) | -0.00432 ± 0.00028 (0/30/0) | +0.00030 ± 0.00005 (29/1/0) |
| No projection | Novelty − Count-matched random | +0.084 ± 0.007 (30/0/0) | -0.000 ± 0.004 (5/19/6) | +0.002 ± 0.006 (5/18/7) | -0.00477 ± 0.00035 (0/30/0) | +0.00026 ± 0.00016 (24/6/0) |
| No projection | Count-matched random − Random | +0.043 ± 0.008 (26/3/1) | -0.019 ± 0.011 (11/9/10) | -0.019 ± 0.011 (12/9/9) | -0.00298 ± 0.00061 (3/27/0) | +0.00093 ± 0.00050 (19/11/0) |
| GPM 0.95 | Novelty − Random | +0.001 ± 0.000 (15/4/11) | -0.048 ± 0.011 (3/27/0) | -0.030 ± 0.012 (3/24/3) | -0.00011 ± 0.00002 (4/26/0) | +0.00300 ± 0.00050 (29/1/0) |
| GPM 0.95 | Balanced novelty − Balanced random | +0.001 ± 0.001 (16/8/6) | -0.009 ± 0.009 (4/26/0) | +0.011 ± 0.008 (7/18/5) | -0.00008 ± 0.00001 (1/29/0) | +0.00068 ± 0.00036 (25/5/0) |
| GPM 0.95 | Novelty − Count-matched random | +0.000 ± 0.000 (10/10/10) | -0.002 ± 0.008 (6/23/1) | +0.015 ± 0.007 (10/15/5) | -0.00007 ± 0.00001 (2/28/0) | +0.00037 ± 0.00040 (23/7/0) |
| GPM 0.95 | Count-matched random − Random | +0.001 ± 0.001 (12/4/14) | -0.046 ± 0.012 (5/24/1) | -0.045 ± 0.012 (2/20/8) | -0.00004 ± 0.00002 (8/22/0) | +0.00263 ± 0.00055 (28/2/0) |

**Epoch 50**

| projection | comparison | CIL task 1 | CIL task 2 | TIL task 2 | MSE task 1 | MSE task 2 |
|---|---|---|---|---|---|---|
| No projection | Novelty − Random | +0.118 ± 0.011 (30/0/0) | -0.009 ± 0.007 (6/18/6) | -0.008 ± 0.007 (6/17/7) | -0.00756 ± 0.00067 (0/30/0) | +0.00054 ± 0.00035 (27/3/0) |
| No projection | Balanced novelty − Balanced random | +0.080 ± 0.006 (30/0/0) | -0.004 ± 0.001 (2/21/7) | -0.004 ± 0.001 (2/21/7) | -0.00450 ± 0.00032 (0/30/0) | +0.00026 ± 0.00006 (27/3/0) |
| No projection | Novelty − Count-matched random | +0.087 ± 0.008 (29/0/1) | -0.002 ± 0.001 (7/19/4) | -0.001 ± 0.001 (7/19/4) | -0.00516 ± 0.00044 (0/30/0) | +0.00021 ± 0.00006 (23/7/0) |
| No projection | Count-matched random − Random | +0.031 ± 0.008 (25/4/1) | -0.007 ± 0.007 (10/10/10) | -0.007 ± 0.007 (10/9/11) | -0.00239 ± 0.00056 (3/27/0) | +0.00033 ± 0.00030 (18/12/0) |
| GPM 0.95 | Novelty − Random | +0.009 ± 0.003 (25/2/3) | -0.052 ± 0.009 (0/30/0) | -0.026 ± 0.009 (0/29/1) | -0.00068 ± 0.00023 (0/30/0) | +0.00330 ± 0.00064 (30/0/0) |
| GPM 0.95 | Balanced novelty − Balanced random | +0.005 ± 0.002 (23/4/3) | -0.019 ± 0.003 (1/29/0) | -0.001 ± 0.003 (4/20/6) | -0.00045 ± 0.00013 (0/30/0) | +0.00121 ± 0.00016 (29/1/0) |
| GPM 0.95 | Novelty − Count-matched random | +0.004 ± 0.001 (24/2/4) | -0.021 ± 0.005 (1/28/1) | +0.001 ± 0.004 (5/20/5) | -0.00025 ± 0.00003 (0/30/0) | +0.00126 ± 0.00024 (29/1/0) |
| GPM 0.95 | Count-matched random − Random | +0.006 ± 0.003 (15/6/9) | -0.031 ± 0.011 (3/23/4) | -0.027 ± 0.011 (8/20/2) | -0.00043 ± 0.00022 (4/26/0) | +0.00204 ± 0.00072 (27/3/0) |

## Matched task-2 test MSE comparisons (`matched_loss.csv`)

At each task-2 test MSE target, task-1 test MSE is linearly interpolated at the first downward crossing of each curve. Only sequences where both curves reach the target are included (`n / 30`). `gain = control_mse_task1 − method_mse_task1` (positive = novelty forgets less). `G_rel = gain / control_mse_task1`.

**No projection**

| comparison | target MSE_2 | n | control MSE_1 | method MSE_1 | gain (ctrl − meth) | G_rel |
|---|---|---|---|---|---|---|
| Novelty − Random | 0.001 | 15/30 | 0.01797 ± 0.00223 | 0.01318 ± 0.00179 | +0.00479 ± 0.00058 (15/0/0) | +0.276 ± 0.020 |
| Novelty − Random | 0.002 | 25/30 | 0.01522 ± 0.00129 | 0.01038 ± 0.00087 | +0.00483 ± 0.00059 (24/1/0) | +0.316 ± 0.024 |
| Novelty − Random | 0.005 | 28/30 | 0.01312 ± 0.00118 | 0.00906 ± 0.00100 | +0.00406 ± 0.00041 (28/0/0) | +0.326 ± 0.021 |
| Novelty − Random | 0.01 | 29/30 | 0.01121 ± 0.00107 | 0.00791 ± 0.00088 | +0.00330 ± 0.00039 (28/1/0) | +0.299 ± 0.022 |
| Novelty − Random | 0.02 | 30/30 | 0.00834 ± 0.00084 | 0.00558 ± 0.00052 | +0.00277 ± 0.00037 (30/0/0) | +0.318 ± 0.016 |
| Novelty − Random | 0.03 | 30/30 | 0.00586 ± 0.00064 | 0.00410 ± 0.00041 | +0.00177 ± 0.00027 (30/0/0) | +0.284 ± 0.018 |
| Balanced novelty − Balanced random | 0.001 | 17/30 | 0.01778 ± 0.00196 | 0.01524 ± 0.00221 | +0.00254 ± 0.00031 (16/1/0) | +0.180 ± 0.026 |
| Balanced novelty − Balanced random | 0.002 | 25/30 | 0.01547 ± 0.00126 | 0.01264 ± 0.00126 | +0.00284 ± 0.00026 (24/1/0) | +0.203 ± 0.023 |
| Balanced novelty − Balanced random | 0.005 | 29/30 | 0.01312 ± 0.00113 | 0.01039 ± 0.00108 | +0.00273 ± 0.00019 (29/0/0) | +0.228 ± 0.015 |
| Balanced novelty − Balanced random | 0.01 | 30/30 | 0.01114 ± 0.00101 | 0.00874 ± 0.00095 | +0.00240 ± 0.00016 (30/0/0) | +0.236 ± 0.013 |
| Balanced novelty − Balanced random | 0.02 | 30/30 | 0.00830 ± 0.00082 | 0.00647 ± 0.00074 | +0.00183 ± 0.00012 (30/0/0) | +0.240 ± 0.012 |
| Balanced novelty − Balanced random | 0.03 | 30/30 | 0.00586 ± 0.00063 | 0.00465 ± 0.00055 | +0.00121 ± 0.00010 (30/0/0) | +0.221 ± 0.012 |
| Novelty − Count-matched random | 0.001 | 14/30 | 0.01665 ± 0.00194 | 0.01337 ± 0.00191 | +0.00327 ± 0.00024 (14/0/0) | +0.221 ± 0.022 |
| Novelty − Count-matched random | 0.002 | 25/30 | 0.01315 ± 0.00097 | 0.01038 ± 0.00087 | +0.00277 ± 0.00028 (24/1/0) | +0.216 ± 0.020 |
| Novelty − Count-matched random | 0.005 | 28/30 | 0.01188 ± 0.00116 | 0.00906 ± 0.00100 | +0.00282 ± 0.00024 (28/0/0) | +0.250 ± 0.015 |
| Novelty − Count-matched random | 0.01 | 29/30 | 0.01027 ± 0.00108 | 0.00791 ± 0.00088 | +0.00236 ± 0.00025 (29/0/0) | +0.231 ± 0.015 |
| Novelty − Count-matched random | 0.02 | 30/30 | 0.00703 ± 0.00057 | 0.00558 ± 0.00052 | +0.00145 ± 0.00012 (30/0/0) | +0.218 ± 0.012 |
| Novelty − Count-matched random | 0.03 | 30/30 | 0.00499 ± 0.00045 | 0.00410 ± 0.00041 | +0.00089 ± 0.00009 (30/0/0) | +0.184 ± 0.012 |

**GPM 0.95**

| comparison | target MSE_2 | n | control MSE_1 | method MSE_1 | gain (ctrl − meth) | G_rel |
|---|---|---|---|---|---|---|
| Novelty − Random | 0.005 | 19/30 | 0.00119 ± 0.00017 | 0.00117 ± 0.00017 | +0.00002 ± 0.00001 (13/6/0) | +0.018 ± 0.013 |
| Novelty − Random | 0.01 | 26/30 | 0.00114 ± 0.00013 | 0.00112 ± 0.00013 | +0.00003 ± 0.00001 (21/5/0) | +0.026 ± 0.011 |
| Novelty − Random | 0.02 | 30/30 | 0.00111 ± 0.00012 | 0.00109 ± 0.00012 | +0.00002 ± 0.00001 (20/10/0) | +0.028 ± 0.014 |
| Novelty − Random | 0.03 | 30/30 | 0.00109 ± 0.00012 | 0.00107 ± 0.00012 | +0.00002 ± 0.00001 (23/7/0) | +0.025 ± 0.011 |
| Balanced novelty − Balanced random | 0.002 | 4/30 | 0.00108 ± 0.00024 | 0.00104 ± 0.00022 | +0.00004 ± 0.00003 (3/1/0) | +0.026 ± 0.030 |
| Balanced novelty − Balanced random | 0.005 | 25/30 | 0.00120 ± 0.00013 | 0.00117 ± 0.00013 | +0.00004 ± 0.00001 (21/4/0) | +0.033 ± 0.010 |
| Balanced novelty − Balanced random | 0.01 | 29/30 | 0.00122 ± 0.00013 | 0.00118 ± 0.00013 | +0.00004 ± 0.00001 (27/2/0) | +0.039 ± 0.010 |
| Balanced novelty − Balanced random | 0.02 | 30/30 | 0.00111 ± 0.00012 | 0.00109 ± 0.00012 | +0.00002 ± 0.00001 (25/5/0) | +0.025 ± 0.008 |
| Balanced novelty − Balanced random | 0.03 | 30/30 | 0.00109 ± 0.00012 | 0.00107 ± 0.00012 | +0.00001 ± 0.00001 (23/7/0) | +0.018 ± 0.008 |
| Novelty − Count-matched random | 0.005 | 19/30 | 0.00120 ± 0.00017 | 0.00117 ± 0.00017 | +0.00003 ± 0.00001 (16/3/0) | +0.034 ± 0.010 |
| Novelty − Count-matched random | 0.01 | 26/30 | 0.00118 ± 0.00013 | 0.00112 ± 0.00013 | +0.00006 ± 0.00002 (23/3/0) | +0.055 ± 0.015 |
| Novelty − Count-matched random | 0.02 | 30/30 | 0.00111 ± 0.00012 | 0.00109 ± 0.00012 | +0.00002 ± 0.00001 (22/8/0) | +0.028 ± 0.009 |
| Novelty − Count-matched random | 0.03 | 30/30 | 0.00108 ± 0.00012 | 0.00107 ± 0.00012 | +0.00001 ± 0.00001 (20/10/0) | +0.015 ± 0.009 |

## Paired GPM × Novelty interaction (`interaction.csv`)

Sequences reaching the task-2 test MSE target under BOTH projection settings (`off` and `gpm`). `interaction = gain_gpm − gain_off` (negative = smaller absolute novelty gain under GPM). `G_rel interaction = G_rel_gpm − G_rel_off` compares the relative reduction in task-1 MSE.

| comparison | target MSE_2 | n | off gain | gpm gain | interaction (gpm − off) | off G_rel | gpm G_rel | G_rel interaction |
|---|---|---|---|---|---|---|---|---|
| Novelty − Random | 0.005 | 19/30 | +0.00401 ± 0.00042 | +0.00002 ± 0.00001 | -0.00399 ± 0.00042 (0/19/0) | +0.345 ± 0.024 | +0.018 ± 0.013 | -0.327 ± 0.024 (0/19/0) |
| Novelty − Random | 0.01 | 26/30 | +0.00317 ± 0.00035 | +0.00003 ± 0.00001 | -0.00314 ± 0.00034 (1/25/0) | +0.310 ± 0.022 | +0.026 ± 0.011 | -0.284 ± 0.021 (0/26/0) |
| Novelty − Random | 0.02 | 30/30 | +0.00277 ± 0.00037 | +0.00002 ± 0.00001 | -0.00274 ± 0.00037 (0/30/0) | +0.318 ± 0.016 | +0.028 ± 0.014 | -0.289 ± 0.018 (0/30/0) |
| Novelty − Random | 0.03 | 30/30 | +0.00177 ± 0.00027 | +0.00002 ± 0.00001 | -0.00175 ± 0.00027 (0/30/0) | +0.284 ± 0.018 | +0.025 ± 0.011 | -0.260 ± 0.017 (0/30/0) |
| Balanced novelty − Balanced random | 0.002 | 4/30 | +0.00317 ± 0.00032 | +0.00004 ± 0.00003 | -0.00313 ± 0.00032 (0/4/0) | +0.246 ± 0.027 | +0.026 ± 0.030 | -0.220 ± 0.047 (0/4/0) |
| Balanced novelty − Balanced random | 0.005 | 25/30 | +0.00270 ± 0.00021 | +0.00004 ± 0.00001 | -0.00266 ± 0.00021 (0/25/0) | +0.240 ± 0.016 | +0.033 ± 0.010 | -0.207 ± 0.022 (1/24/0) |
| Balanced novelty − Balanced random | 0.01 | 29/30 | +0.00241 ± 0.00016 | +0.00004 ± 0.00001 | -0.00237 ± 0.00017 (0/29/0) | +0.238 ± 0.014 | +0.039 ± 0.010 | -0.199 ± 0.020 (2/27/0) |
| Balanced novelty − Balanced random | 0.02 | 30/30 | +0.00183 ± 0.00012 | +0.00002 ± 0.00001 | -0.00181 ± 0.00012 (0/30/0) | +0.240 ± 0.012 | +0.025 ± 0.008 | -0.215 ± 0.017 (2/28/0) |
| Balanced novelty − Balanced random | 0.03 | 30/30 | +0.00121 ± 0.00010 | +0.00001 ± 0.00001 | -0.00119 ± 0.00010 (0/30/0) | +0.221 ± 0.012 | +0.018 ± 0.008 | -0.203 ± 0.015 (0/30/0) |
| Novelty − Count-matched random | 0.005 | 19/30 | +0.00253 ± 0.00018 | +0.00003 ± 0.00001 | -0.00250 ± 0.00018 (0/19/0) | +0.257 ± 0.017 | +0.034 ± 0.010 | -0.224 ± 0.017 (0/19/0) |
| Novelty − Count-matched random | 0.01 | 26/30 | +0.00209 ± 0.00020 | +0.00006 ± 0.00002 | -0.00203 ± 0.00019 (0/26/0) | +0.230 ± 0.015 | +0.055 ± 0.015 | -0.176 ± 0.020 (1/25/0) |
| Novelty − Count-matched random | 0.02 | 30/30 | +0.00145 ± 0.00012 | +0.00002 ± 0.00001 | -0.00143 ± 0.00012 (0/30/0) | +0.218 ± 0.012 | +0.028 ± 0.009 | -0.190 ± 0.016 (2/28/0) |
| Novelty − Count-matched random | 0.03 | 30/30 | +0.00089 ± 0.00009 | +0.00001 ± 0.00001 | -0.00088 ± 0.00009 (0/30/0) | +0.184 ± 0.012 | +0.015 ± 0.009 | -0.169 ± 0.013 (1/29/0) |

## Fraction of squared gradient norm retained by GPM

Mean ± SEM over 30 sequences.

| selection | epoch 1 | epoch 15 | epoch 50 | mean (epochs 1..15) | mean (epochs 1..50) |
|---|---|---|---|---|---|
| Random | 0.0743 ± 0.0014 | 0.0640 ± 0.0020 | 0.0678 ± 0.0026 | 0.0672 ± 0.0018 | 0.0660 ± 0.0022 |
| Novelty | 0.0788 ± 0.0018 | 0.0788 ± 0.0026 | 0.0815 ± 0.0025 | 0.0802 ± 0.0024 | 0.0802 ± 0.0024 |
| Balanced random | 0.0743 ± 0.0014 | 0.0637 ± 0.0021 | 0.0667 ± 0.0024 | 0.0673 ± 0.0018 | 0.0660 ± 0.0022 |
| Balanced novelty | 0.0765 ± 0.0016 | 0.0739 ± 0.0028 | 0.0780 ± 0.0032 | 0.0768 ± 0.0024 | 0.0758 ± 0.0027 |
| Count-matched random | 0.0765 ± 0.0015 | 0.0664 ± 0.0023 | 0.0685 ± 0.0023 | 0.0702 ± 0.0020 | 0.0683 ± 0.0020 |

**Paired gradient-retained differences (mean over epochs 1..50)**

| comparison | mean ± SEM (pos/neg/eq) |
|---|---|
| Novelty − Random | +0.0142 ± 0.0010 (30/0/0) |
| Balanced novelty − Balanced random | +0.0098 ± 0.0008 (30/0/0) |
| Novelty − Count-matched random | +0.0120 ± 0.0008 (30/0/0) |
| Count-matched random − Random | +0.0023 ± 0.0008 (22/8/0) |

## Class balance of task-2 subsets and correlation with task-2 accuracy

Each task-2 subset has 1,750 images (350 per class if balanced). Below: smallest class count across the 30 sequences, number of sequences with task-2 CIL accuracy below 0.90 / 0.80, and Pearson correlation `r` between smallest class count and task-2 CIL accuracy.

| projection | selection | smallest class mean (min..max, median) | ep15 <0.90 / <0.80 | ep50 <0.90 / <0.80 | r(min_class, CIL_2) ep15 | r(min_class, CIL_2) ep50 |
|---|---|---|---|---|---|---|
| No projection | Random | 336.5 (324..345, 336) | 0 / 0 | 0 / 0 | +0.01 | -0.00 |
| No projection | Novelty | 182.3 (18..316, 214) | 3 / 2 | 1 / 1 | +0.47 | +0.24 |
| No projection | Balanced random | 350.0 (350..350, 350) | 0 / 0 | 0 / 0 | – | – |
| No projection | Balanced novelty | 350.0 (350..350, 350) | 1 / 0 | 0 / 0 | – | – |
| No projection | Count-matched random | 182.3 (18..316, 214) | 3 / 2 | 1 / 0 | +0.51 | +0.25 |
| GPM 0.95 | Random | 336.5 (324..345, 336) | 8 / 5 | 1 / 0 | +0.03 | +0.43 |
| GPM 0.95 | Novelty | 182.3 (18..316, 214) | 20 / 10 | 6 / 4 | +0.74 | +0.62 |
| GPM 0.95 | Balanced random | 350.0 (350..350, 350) | 9 / 6 | 1 / 1 | – | – |
| GPM 0.95 | Balanced novelty | 350.0 (350..350, 350) | 13 / 4 | 4 / 0 | – | – |
| GPM 0.95 | Count-matched random | 182.3 (18..316, 214) | 16 / 13 | 5 / 4 | +0.71 | +0.70 |

## Most unbalanced sequences (novelty smallest class < 100)

Sequences: randseq_s19, randseq_s2, randseq_s23, randseq_s12, randseq_s14, randseq_s16, randseq_s17 (7 of 30). Task-2 CIL accuracy at epoch 50:

| sequence | min class | random gpm | random_bal gpm | novelty_bal gpm | random_matched gpm | novelty gpm |
|---|---|---|---|---|---|---|
| randseq_s19 | 18 | 0.818 | 0.792 | 0.854 | 0.788 | 0.788 |
| randseq_s2 | 22 | 0.934 | 0.932 | 0.892 | 0.746 | 0.738 |
| randseq_s23 | 26 | 0.966 | 0.968 | 0.940 | 0.784 | 0.772 |
| randseq_s12 | 45 | 0.980 | 0.982 | 0.970 | 0.974 | 0.952 |
| randseq_s14 | 51 | 0.940 | 0.928 | 0.898 | 0.772 | 0.762 |
| randseq_s16 | 53 | 0.948 | 0.944 | 0.934 | 0.802 | 0.912 |
| randseq_s17 | 80 | 0.980 | 0.982 | 0.962 | 0.968 | 0.930 |

