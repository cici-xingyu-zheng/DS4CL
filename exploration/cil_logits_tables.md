# Inter-task logit competition and oracle bias correction: 10 sequences (randseq_s0 .. randseq_s9)

Two-task CIL pilot (25-output head, 70% budget = 1,750 images, 350/class balanced controls, seed 0). Mean ± SEM over the 10 sequences; paired comparisons report `Balanced novelty − Balanced random` as `mean ± SEM (positive / negative / equal)`.

## Epoch 50

### Step 1: Inter-task margin statistics (epoch 50)

Inter-task margin $m(x) = \max_{j \in C_2} z_j(x) - \max_{j \in C_1} z_j(x)$.

| projection | selection | m(T1) mean | m(T2) mean | gap m(T2) − m(T1) | d' | margin AUROC |
|---|---|---|---|---|---|---|
| No projection | Balanced random | -0.198 ± 0.368 | 9.830 ± 0.142 | 10.027 ± 0.327 | 4.333 ± 0.251 | 0.9919 ± 0.0045 |
| No projection | Balanced novelty | -0.822 ± 0.420 | 9.596 ± 0.164 | 10.418 ± 0.363 | 4.578 ± 0.303 | 0.9923 ± 0.0049 |
| GPM 0.95 | Balanced random | -7.403 ± 0.295 | 9.893 ± 0.176 | 17.296 ± 0.304 | 5.742 ± 0.317 | 0.9977 ± 0.0016 |
| GPM 0.95 | Balanced novelty | -7.852 ± 0.195 | 8.135 ± 0.127 | 15.987 ± 0.227 | 5.240 ± 0.283 | 0.9974 ± 0.0015 |

**Paired difference (`Balanced novelty − Balanced random`)**

| projection | Δ m(T1) mean | Δ m(T2) mean | Δ gap | Δ d' | Δ margin AUROC |
|---|---|---|---|---|---|
| No projection | -0.625 ± 0.073 (0/10/0) | -0.234 ± 0.045 (0/10/0) | +0.391 ± 0.044 (10/0/0) | +0.244 ± 0.062 (10/0/0) | +0.0004 ± 0.0005 (7/3/0) |
| GPM 0.95 | -0.449 ± 0.120 (0/10/0) | -1.758 ± 0.136 (0/10/0) | -1.309 ± 0.142 (0/10/0) | -0.502 ± 0.069 (0/10/0) | -0.0003 ± 0.0001 (1/9/0) |

### Step 2: Oracle post-hoc bias correction (epoch 50)

Scalar bias `b` added to task-2 logits on test data (oracle diagnostic). `b=0 opt` counts sequences where zero bias already attains the global maximum average CIL.

| projection | selection | TIL 1 | TIL 2 | CIL 1 (b=0) | CIL 2 (b=0) | avg CIL (b=0) | oracle max avg CIL | oracle Pareto AUC | b=0 opt | oracle b* (closest 0) | oracle b* (mid) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No projection | Balanced random | 0.968 ± 0.006 | 0.974 ± 0.008 | 0.607 ± 0.038 | 0.974 ± 0.008 | 0.791 ± 0.019 | 0.950 ± 0.010 | 0.9375 ± 0.0111 | 0/10 | -5.53 ± 0.22 | -5.57 ± 0.22 |
| No projection | Balanced novelty | 0.974 ± 0.004 | 0.969 ± 0.008 | 0.691 ± 0.047 | 0.968 ± 0.009 | 0.830 ± 0.024 | 0.950 ± 0.010 | 0.9375 ± 0.0107 | 0/10 | -4.62 ± 0.37 | -4.69 ± 0.38 |
| GPM 0.95 | Balanced random | 0.979 ± 0.006 | 0.967 ± 0.008 | 0.969 ± 0.009 | 0.956 ± 0.008 | 0.963 ± 0.007 | 0.964 ± 0.007 | 0.9464 ± 0.0102 | 5/10 | 0.18 ± 0.16 | 0.29 ± 0.20 |
| GPM 0.95 | Balanced novelty | 0.985 ± 0.002 | 0.961 ± 0.009 | 0.978 ± 0.005 | 0.930 ± 0.009 | 0.954 ± 0.006 | 0.960 ± 0.006 | 0.9453 ± 0.0097 | 1/10 | 1.14 ± 0.23 | 1.24 ± 0.24 |

**Paired difference (`Balanced novelty − Balanced random`)**

| projection | Δ CIL 1 (b=0) | Δ CIL 2 (b=0) | Δ avg CIL (b=0) | Δ oracle max avg CIL | Δ oracle Pareto AUC | Δ oracle b* (closest 0) |
|---|---|---|---|---|---|---|
| No projection | +0.083 ± 0.012 (10/0/0) | -0.005 ± 0.001 (0/9/1) | +0.039 ± 0.006 (10/0/0) | +0.000 ± 0.001 (4/6/0) | +0.0001 ± 0.0026 (6/4/0) | +0.92 ± 0.28 (8/2/0) |
| GPM 0.95 | +0.008 ± 0.004 (7/2/1) | -0.026 ± 0.004 (0/10/0) | -0.009 ± 0.002 (1/9/0) | -0.004 ± 0.001 (1/9/0) | -0.0011 ± 0.0055 (3/7/0) | +0.96 ± 0.24 (8/1/1) |

### Per-sequence matched-CIL_2 oracle Task-1 CIL comparison (epoch 50)

| projection | target CIL_2 | n paired | Bal. random CIL_1 | Bal. novelty CIL_1 | Δ CIL_1 (nov − rand) |
|---|---|---|---|---|---|
| GPM 0.95 | 0.50 | 10/10 | 0.979 ± 0.006 | 0.985 ± 0.002 | +0.006 ± 0.005 (5/2/3) |
| GPM 0.95 | 0.70 | 10/10 | 0.979 ± 0.006 | 0.985 ± 0.002 | +0.005 ± 0.005 (5/2/3) |
| GPM 0.95 | 0.80 | 10/10 | 0.979 ± 0.006 | 0.985 ± 0.002 | +0.006 ± 0.005 (5/2/3) |
| GPM 0.95 | 0.85 | 10/10 | 0.979 ± 0.006 | 0.984 ± 0.003 | +0.005 ± 0.004 (5/2/3) |
| GPM 0.95 | 0.90 | 9/10 | 0.976 ± 0.008 | 0.978 ± 0.007 | +0.002 ± 0.002 (5/1/3) |
| GPM 0.95 | 0.95 | 8/10 | 0.962 ± 0.020 | 0.946 ± 0.035 | -0.017 ± 0.015 (3/5/0) |
| No projection | 0.50 | 10/10 | 0.964 ± 0.008 | 0.970 ± 0.006 | +0.006 ± 0.003 (8/1/1) |
| No projection | 0.70 | 10/10 | 0.962 ± 0.010 | 0.967 ± 0.008 | +0.005 ± 0.002 (7/2/1) |
| No projection | 0.80 | 10/10 | 0.960 ± 0.011 | 0.964 ± 0.010 | +0.004 ± 0.002 (7/2/1) |
| No projection | 0.85 | 10/10 | 0.958 ± 0.012 | 0.962 ± 0.012 | +0.004 ± 0.002 (7/1/2) |
| No projection | 0.90 | 10/10 | 0.953 ± 0.015 | 0.957 ± 0.014 | +0.004 ± 0.003 (7/3/0) |
| No projection | 0.95 | 8/10 | 0.936 ± 0.026 | 0.933 ± 0.031 | -0.003 ± 0.005 (5/3/0) |

### Task-2 margin and CIL shift by epoch-0 novelty quartile (epoch 50)

Q1 = lowest novelty (most aligned with Task-1 subspace V1), Q4 = highest novelty. Paired `Balanced novelty − Balanced random`.

| projection | quartile | Δ m(x) | Δ CIL_2 | Δ TIL_2 |
|---|---|---|---|---|
| No projection | Q1 | -0.564 ± 0.099 (0/10/0) | -0.014 ± 0.004 (0/8/2) | -0.014 ± 0.004 (0/8/2) |
| No projection | Q2 | -0.239 ± 0.048 (0/10/0) | -0.008 ± 0.005 (2/5/3) | -0.008 ± 0.005 (2/5/3) |
| No projection | Q3 | -0.138 ± 0.042 (1/9/0) | +0.002 ± 0.003 (2/2/6) | +0.002 ± 0.003 (2/2/6) |
| No projection | Q4 | +0.006 ± 0.048 (6/4/0) | -0.002 ± 0.002 (1/2/7) | -0.002 ± 0.002 (1/2/7) |
| No projection | **Q1 − Q4** | -0.570 ± 0.106 (1/9/0) | -0.012 ± 0.004 (0/7/3) | -0.012 ± 0.004 (0/7/3) |
| GPM 0.95 | Q1 | -2.404 ± 0.184 (0/10/0) | -0.086 ± 0.019 (0/10/0) | -0.017 ± 0.006 (0/5/5) |
| GPM 0.95 | Q2 | -1.794 ± 0.153 (0/10/0) | -0.014 ± 0.004 (1/8/1) | -0.002 ± 0.002 (1/3/6) |
| GPM 0.95 | Q3 | -1.520 ± 0.125 (0/10/0) | -0.002 ± 0.004 (2/3/5) | -0.002 ± 0.004 (3/3/4) |
| GPM 0.95 | Q4 | -1.314 ± 0.153 (0/10/0) | -0.003 ± 0.002 (1/4/5) | -0.002 ± 0.002 (2/4/4) |
| GPM 0.95 | **Q1 − Q4** | -1.090 ± 0.174 (0/10/0) | -0.082 ± 0.020 (0/9/1) | -0.014 ± 0.006 (1/6/3) |

## Epoch 15

### Step 1: Inter-task margin statistics (epoch 15)

Inter-task margin $m(x) = \max_{j \in C_2} z_j(x) - \max_{j \in C_1} z_j(x)$.

| projection | selection | m(T1) mean | m(T2) mean | gap m(T2) − m(T1) | d' | margin AUROC |
|---|---|---|---|---|---|---|
| No projection | Balanced random | -0.608 ± 0.327 | 8.812 ± 0.116 | 9.419 ± 0.302 | 4.404 ± 0.257 | 0.9924 ± 0.0044 |
| No projection | Balanced novelty | -1.220 ± 0.382 | 8.567 ± 0.135 | 9.788 ± 0.335 | 4.635 ± 0.306 | 0.9925 ± 0.0050 |
| GPM 0.95 | Balanced random | -8.035 ± 0.120 | 6.732 ± 0.553 | 14.766 ± 0.549 | 5.191 ± 0.369 | 0.9899 ± 0.0091 |
| GPM 0.95 | Balanced novelty | -8.187 ± 0.118 | 5.799 ± 0.405 | 13.986 ± 0.429 | 4.879 ± 0.327 | 0.9905 ± 0.0081 |

**Paired difference (`Balanced novelty − Balanced random`)**

| projection | Δ m(T1) mean | Δ m(T2) mean | Δ gap | Δ d' | Δ margin AUROC |
|---|---|---|---|---|---|
| No projection | -0.613 ± 0.072 (0/10/0) | -0.244 ± 0.044 (0/10/0) | +0.368 ± 0.043 (10/0/0) | +0.231 ± 0.059 (9/1/0) | +0.0001 ± 0.0006 (8/2/0) |
| GPM 0.95 | -0.152 ± 0.023 (0/10/0) | -0.932 ± 0.181 (1/9/0) | -0.780 ± 0.159 (1/9/0) | -0.313 ± 0.074 (1/9/0) | +0.0006 ± 0.0011 (1/9/0) |

### Step 2: Oracle post-hoc bias correction (epoch 15)

Scalar bias `b` added to task-2 logits on test data (oracle diagnostic). `b=0 opt` counts sequences where zero bias already attains the global maximum average CIL.

| projection | selection | TIL 1 | TIL 2 | CIL 1 (b=0) | CIL 2 (b=0) | avg CIL (b=0) | oracle max avg CIL | oracle Pareto AUC | b=0 opt | oracle b* (closest 0) | oracle b* (mid) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| No projection | Balanced random | 0.971 ± 0.005 | 0.973 ± 0.008 | 0.660 ± 0.038 | 0.973 ± 0.008 | 0.817 ± 0.019 | 0.951 ± 0.010 | 0.9398 ± 0.0100 | 0/10 | -4.86 ± 0.26 | -4.90 ± 0.26 |
| No projection | Balanced novelty | 0.975 ± 0.004 | 0.966 ± 0.010 | 0.738 ± 0.046 | 0.966 ± 0.010 | 0.852 ± 0.023 | 0.950 ± 0.010 | 0.9368 ± 0.0113 | 0/10 | -4.20 ± 0.31 | -4.28 ± 0.30 |
| GPM 0.95 | Balanced random | 0.986 ± 0.001 | 0.944 ± 0.019 | 0.984 ± 0.002 | 0.906 ± 0.028 | 0.945 ± 0.014 | 0.954 ± 0.012 | 0.9273 ± 0.0211 | 0/10 | 2.03 ± 0.24 | 2.09 ± 0.24 |
| GPM 0.95 | Balanced novelty | 0.986 ± 0.002 | 0.943 ± 0.017 | 0.985 ± 0.002 | 0.883 ± 0.026 | 0.934 ± 0.013 | 0.952 ± 0.010 | 0.9274 ± 0.0186 | 0/10 | 2.58 ± 0.28 | 2.66 ± 0.29 |

**Paired difference (`Balanced novelty − Balanced random`)**

| projection | Δ CIL 1 (b=0) | Δ CIL 2 (b=0) | Δ avg CIL (b=0) | Δ oracle max avg CIL | Δ oracle Pareto AUC | Δ oracle b* (closest 0) |
|---|---|---|---|---|---|---|
| No projection | +0.078 ± 0.010 (10/0/0) | -0.007 ± 0.002 (0/8/2) | +0.035 ± 0.006 (10/0/0) | -0.002 ± 0.002 (4/6/0) | -0.0031 ± 0.0030 (6/4/0) | +0.65 ± 0.19 (10/0/0) |
| GPM 0.95 | +0.002 ± 0.001 (6/2/2) | -0.023 ± 0.006 (0/10/0) | -0.011 ± 0.003 (0/10/0) | -0.002 ± 0.002 (1/8/1) | +0.0001 ± 0.0031 (2/8/0) | +0.55 ± 0.16 (8/2/0) |

### Per-sequence matched-CIL_2 oracle Task-1 CIL comparison (epoch 15)

| projection | target CIL_2 | n paired | Bal. random CIL_1 | Bal. novelty CIL_1 | Δ CIL_1 (nov − rand) |
|---|---|---|---|---|---|
| GPM 0.95 | 0.50 | 10/10 | 0.986 ± 0.001 | 0.986 ± 0.002 | +0.000 ± 0.001 (4/3/3) |
| GPM 0.95 | 0.70 | 10/10 | 0.985 ± 0.002 | 0.986 ± 0.002 | +0.001 ± 0.001 (5/3/2) |
| GPM 0.95 | 0.80 | 9/10 | 0.986 ± 0.002 | 0.986 ± 0.002 | +0.000 ± 0.001 (4/3/2) |
| GPM 0.95 | 0.85 | 9/10 | 0.986 ± 0.002 | 0.986 ± 0.002 | +0.000 ± 0.001 (4/3/2) |
| GPM 0.95 | 0.90 | 8/10 | 0.985 ± 0.002 | 0.985 ± 0.002 | +0.000 ± 0.001 (4/2/2) |
| GPM 0.95 | 0.95 | 7/10 | 0.981 ± 0.001 | 0.978 ± 0.003 | -0.003 ± 0.003 (2/3/2) |
| No projection | 0.50 | 10/10 | 0.968 ± 0.007 | 0.972 ± 0.006 | +0.004 ± 0.001 (8/1/1) |
| No projection | 0.70 | 10/10 | 0.965 ± 0.008 | 0.969 ± 0.008 | +0.004 ± 0.001 (9/1/0) |
| No projection | 0.80 | 10/10 | 0.962 ± 0.011 | 0.966 ± 0.010 | +0.004 ± 0.001 (8/1/1) |
| No projection | 0.85 | 10/10 | 0.960 ± 0.011 | 0.963 ± 0.012 | +0.003 ± 0.002 (8/2/0) |
| No projection | 0.90 | 9/10 | 0.953 ± 0.015 | 0.958 ± 0.015 | +0.005 ± 0.001 (8/0/1) |
| No projection | 0.95 | 8/10 | 0.940 ± 0.024 | 0.936 ± 0.030 | -0.005 ± 0.006 (5/2/1) |

### Task-2 margin and CIL shift by epoch-0 novelty quartile (epoch 15)

Q1 = lowest novelty (most aligned with Task-1 subspace V1), Q4 = highest novelty. Paired `Balanced novelty − Balanced random`.

| projection | quartile | Δ m(x) | Δ CIL_2 | Δ TIL_2 |
|---|---|---|---|---|
| No projection | Q1 | -0.547 ± 0.100 (1/9/0) | -0.017 ± 0.005 (0/8/2) | -0.016 ± 0.004 (0/8/2) |
| No projection | Q2 | -0.258 ± 0.046 (1/9/0) | -0.008 ± 0.004 (2/5/3) | -0.008 ± 0.004 (2/5/3) |
| No projection | Q3 | -0.145 ± 0.037 (1/9/0) | -0.003 ± 0.003 (0/1/9) | -0.003 ± 0.003 (0/1/9) |
| No projection | Q4 | -0.027 ± 0.041 (5/5/0) | -0.002 ± 0.002 (1/2/7) | -0.002 ± 0.002 (1/2/7) |
| No projection | **Q1 − Q4** | -0.520 ± 0.101 (1/9/0) | -0.015 ± 0.004 (0/7/3) | -0.014 ± 0.004 (0/7/3) |
| GPM 0.95 | Q1 | -1.184 ± 0.265 (1/9/0) | -0.074 ± 0.019 (1/9/0) | +0.000 ± 0.011 (2/5/3) |
| GPM 0.95 | Q2 | -0.949 ± 0.174 (1/9/0) | -0.014 ± 0.004 (0/9/1) | -0.001 ± 0.001 (1/2/7) |
| GPM 0.95 | Q3 | -0.828 ± 0.151 (1/9/0) | -0.001 ± 0.003 (2/4/4) | +0.002 ± 0.002 (2/0/8) |
| GPM 0.95 | Q4 | -0.769 ± 0.169 (1/9/0) | -0.003 ± 0.001 (0/4/6) | -0.002 ± 0.001 (0/3/7) |
| GPM 0.95 | **Q1 − Q4** | -0.416 ± 0.168 (2/8/0) | -0.071 ± 0.019 (1/9/0) | +0.002 ± 0.010 (2/4/4) |

## Readout weight norms, drift and subspace energy (epoch 50)

`w1_drift` is relative Frobenius change `||W1 - W1_0|| / ||W1_0||`. `w2_v1_energy` is `||W2 V1||_F^2 / ||W2||_F^2`, the share of Task-2 readout weight energy in Task-1's top-50 PCA subspace.

| projection | selection | ||W1|| | ||W2|| | w1_drift | w2_v1_energy |
|---|---|---|---|---|---|
| No projection | Balanced random | 1.338 ± 0.003 | 1.423 ± 0.007 | 0.1538 ± 0.0081 | 0.0959 ± 0.0047 |
| No projection | Balanced novelty | 1.343 ± 0.003 | 1.418 ± 0.007 | 0.1450 ± 0.0082 | 0.0924 ± 0.0048 |
| GPM 0.95 | Balanced random | 1.559 ± 0.032 | 1.832 ± 0.025 | 0.5980 ± 0.0407 | 0.0577 ± 0.0027 |
| GPM 0.95 | Balanced novelty | 1.498 ± 0.030 | 1.749 ± 0.028 | 0.4956 ± 0.0433 | 0.0567 ± 0.0029 |

**Paired difference (`Balanced novelty − Balanced random`, epoch 50)**

| projection | Δ ||W1|| | Δ ||W2|| | Δ w1_drift | Δ w2_v1_energy |
|---|---|---|---|---|
| No projection | +0.005 ± 0.000 (10/0/0) | -0.005 ± 0.001 (1/9/0) | -0.0088 ± 0.0008 (0/10/0) | -0.0035 ± 0.0004 (0/10/0) |
| GPM 0.95 | -0.061 ± 0.004 (0/10/0) | -0.083 ± 0.008 (0/10/0) | -0.1024 ± 0.0066 (0/10/0) | -0.0010 ± 0.0006 (3/7/0) |

## Head-swap and representation drift probes (epoch 50)

`Old head + new feat` evaluates the untouched epoch-0 readout on final backbone features; `New head + old feat` evaluates the final readout on untouched epoch-0 features.

| projection | selection | Old head + new feat (CIL 1) | New head + old feat (CIL 1) | Final (CIL 1) | feat cos (T1) | feat CKA (T1) | feat cos (T2) | backbone rel Δ |
|---|---|---|---|---|---|---|---|---|
| No projection | Balanced random | 0.976 ± 0.004 | 0.911 ± 0.030 | 0.607 ± 0.038 | 0.8725 ± 0.0165 | 0.9604 ± 0.0041 | 0.8268 ± 0.0200 | 0.000227 ± 0.000013 |
| No projection | Balanced novelty | 0.979 ± 0.003 | 0.927 ± 0.027 | 0.689 ± 0.047 | 0.8906 ± 0.0146 | 0.9654 ± 0.0044 | 0.8470 ± 0.0178 | 0.000211 ± 0.000013 |
| GPM 0.95 | Balanced random | 0.985 ± 0.002 | 0.984 ± 0.002 | 0.970 ± 0.009 | 0.9952 ± 0.0027 | 0.9983 ± 0.0010 | 0.9832 ± 0.0040 | 0.000388 ± 0.000028 |
| GPM 0.95 | Balanced novelty | 0.986 ± 0.002 | 0.985 ± 0.001 | 0.978 ± 0.005 | 0.9984 ± 0.0006 | 0.9994 ± 0.0002 | 0.9912 ± 0.0013 | 0.000308 ± 0.000025 |

**Paired difference (`Balanced novelty − Balanced random`, epoch 50)**

| projection | Δ Old head + new feat | Δ New head + old feat | Δ Final CIL 1 | Δ feat cos (T1) | Δ feat CKA (T1) | Δ backbone rel Δ |
|---|---|---|---|---|---|---|
| No projection | +0.003 ± 0.002 (7/2/1) | +0.016 ± 0.005 (8/1/1) | +0.082 ± 0.011 (10/0/0) | +0.0181 ± 0.0054 (9/1/0) | +0.0049 ± 0.0018 (8/2/0) | -0.000016 ± 0.000002 (0/10/0) |
| GPM 0.95 | +0.000 ± 0.000 (1/0/9) | +0.001 ± 0.001 (3/2/5) | +0.008 ± 0.004 (8/2/0) | +0.0032 ± 0.0021 (10/0/0) | +0.0012 ± 0.0008 (10/0/0) | -0.000080 ± 0.000006 (0/10/0) |

