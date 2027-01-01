# Class-incremental 50-epoch pilot: 10 sequences (randseq_s0 .. randseq_s9)

## Task-1 model

Task-1 training rows of the two scripts (50 sequence-epochs: loss and four accuracies) are identical: all 4 chains start from the same task-1 model.

After task 1: class-incremental accuracy 0.986 ± 0.002, task-incremental 0.986 ± 0.002 (the same by construction with one task).

## Accuracy after each task

Mean ± SEM over the 10 sequences. Class-incremental (CIL): argmax over the outputs of all tasks seen so far. Task-incremental (TIL): argmax over the task's own five outputs. Earlier tasks: mean over all tasks learned before the current one.

**After task 2**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.506 ± 0.042 | 0.506 ± 0.042 | 0.973 ± 0.008 | 0.944 ± 0.017 | 0.944 ± 0.017 | 0.973 ± 0.008 |
| Novelty | 0.609 ± 0.047 | 0.609 ± 0.047 | 0.969 ± 0.009 | 0.964 ± 0.006 | 0.964 ± 0.006 | 0.969 ± 0.009 |
| GPM 0.95 | 0.968 ± 0.009 | 0.968 ± 0.009 | 0.956 ± 0.008 | 0.979 ± 0.005 | 0.979 ± 0.005 | 0.967 ± 0.008 |
| Novelty + GPM 0.95 | 0.982 ± 0.002 | 0.982 ± 0.002 | 0.910 ± 0.021 | 0.985 ± 0.002 | 0.985 ± 0.002 | 0.943 ± 0.021 |

**After task 3**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.359 ± 0.053 | 0.520 ± 0.046 | 0.990 ± 0.002 | 0.929 ± 0.014 | 0.942 ± 0.009 | 0.990 ± 0.002 |
| Novelty | 0.442 ± 0.056 | 0.592 ± 0.044 | 0.987 ± 0.002 | 0.958 ± 0.008 | 0.958 ± 0.008 | 0.987 ± 0.001 |
| GPM 0.95 | 0.890 ± 0.034 | 0.919 ± 0.016 | 0.967 ± 0.003 | 0.958 ± 0.011 | 0.960 ± 0.007 | 0.984 ± 0.002 |
| Novelty + GPM 0.95 | 0.981 ± 0.003 | 0.946 ± 0.011 | 0.865 ± 0.023 | 0.986 ± 0.002 | 0.965 ± 0.010 | 0.922 ± 0.026 |

**After task 4**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.335 ± 0.049 | 0.554 ± 0.025 | 0.987 ± 0.002 | 0.945 ± 0.012 | 0.955 ± 0.007 | 0.987 ± 0.002 |
| Novelty | 0.379 ± 0.030 | 0.590 ± 0.029 | 0.985 ± 0.003 | 0.956 ± 0.006 | 0.964 ± 0.005 | 0.985 ± 0.003 |
| GPM 0.95 | 0.815 ± 0.049 | 0.890 ± 0.017 | 0.960 ± 0.005 | 0.951 ± 0.011 | 0.961 ± 0.004 | 0.976 ± 0.003 |
| Novelty + GPM 0.95 | 0.972 ± 0.003 | 0.917 ± 0.008 | 0.863 ± 0.018 | 0.984 ± 0.002 | 0.949 ± 0.009 | 0.941 ± 0.015 |

**After task 5**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.277 ± 0.052 | 0.510 ± 0.026 | 0.989 ± 0.003 | 0.940 ± 0.014 | 0.955 ± 0.004 | 0.989 ± 0.003 |
| Novelty | 0.343 ± 0.052 | 0.575 ± 0.033 | 0.965 ± 0.019 | 0.950 ± 0.010 | 0.962 ± 0.003 | 0.966 ± 0.019 |
| GPM 0.95 | 0.753 ± 0.041 | 0.849 ± 0.019 | 0.966 ± 0.004 | 0.945 ± 0.009 | 0.951 ± 0.006 | 0.980 ± 0.004 |
| Novelty + GPM 0.95 | 0.917 ± 0.024 | 0.876 ± 0.019 | 0.891 ± 0.025 | 0.978 ± 0.004 | 0.945 ± 0.007 | 0.938 ± 0.020 |

**Average over the five tasks after task 5**

| chain | CIL | TIL |
|---|---|---|
| Random | 0.606 ± 0.021 | 0.962 ± 0.004 |
| Novelty | 0.653 ± 0.027 | 0.963 ± 0.005 |
| GPM 0.95 | 0.872 ± 0.015 | 0.957 ± 0.005 |
| Novelty + GPM 0.95 | 0.879 ± 0.014 | 0.944 ± 0.006 |

## Test loss after each task

MSE between the softmax over all 25 outputs and the one-hot target, mean over samples and outputs (so 1/5 of the shared-head scale for the same per-sample squared error).

**After task 2**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0289 ± 0.0027 | 0.0289 ± 0.0027 | 0.0017 ± 0.0006 |
| Novelty | 0.0229 ± 0.0026 | 0.0229 ± 0.0026 | 0.0019 ± 0.0006 |
| GPM 0.95 | 0.0022 ± 0.0007 | 0.0022 ± 0.0007 | 0.0025 ± 0.0005 |
| Novelty + GPM 0.95 | 0.0011 ± 0.0001 | 0.0011 ± 0.0001 | 0.0055 ± 0.0016 |

**After task 3**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0379 ± 0.0032 | 0.0284 ± 0.0025 | 0.0006 ± 0.0001 |
| Novelty | 0.0327 ± 0.0029 | 0.0239 ± 0.0023 | 0.0008 ± 0.0001 |
| GPM 0.95 | 0.0070 ± 0.0021 | 0.0050 ± 0.0010 | 0.0021 ± 0.0002 |
| Novelty + GPM 0.95 | 0.0014 ± 0.0001 | 0.0034 ± 0.0008 | 0.0087 ± 0.0017 |

**After task 4**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0390 ± 0.0029 | 0.0273 ± 0.0016 | 0.0008 ± 0.0001 |
| Novelty | 0.0354 ± 0.0018 | 0.0240 ± 0.0017 | 0.0010 ± 0.0002 |
| GPM 0.95 | 0.0117 ± 0.0029 | 0.0067 ± 0.0010 | 0.0025 ± 0.0002 |
| Novelty + GPM 0.95 | 0.0020 ± 0.0002 | 0.0052 ± 0.0006 | 0.0081 ± 0.0010 |

**After task 5**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0419 ± 0.0031 | 0.0298 ± 0.0016 | 0.0007 ± 0.0002 |
| Novelty | 0.0372 ± 0.0028 | 0.0250 ± 0.0020 | 0.0023 ± 0.0013 |
| GPM 0.95 | 0.0153 ± 0.0024 | 0.0092 ± 0.0011 | 0.0023 ± 0.0002 |
| Novelty + GPM 0.95 | 0.0054 ± 0.0015 | 0.0075 ± 0.0011 | 0.0067 ± 0.0015 |

## Earlier-task test images predicted as a class of the task just learned

Fraction of the test images of earlier tasks whose class-incremental prediction (argmax over all seen outputs) is one of the five classes of the task just learned; 1 means every earlier-task image is assigned to the newest task. Mean ± SEM over sequences; 'earlier' is the mean over all earlier tasks.

**Task-1 images**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.493 ± 0.041 | 0.619 ± 0.054 | 0.614 ± 0.045 | 0.626 ± 0.057 |
| Novelty | 0.389 ± 0.047 | 0.546 ± 0.054 | 0.576 ± 0.034 | 0.565 ± 0.063 |
| GPM 0.95 | 0.019 ± 0.009 | 0.071 ± 0.033 | 0.095 ± 0.031 | 0.118 ± 0.027 |
| Novelty + GPM 0.95 | 0.004 ± 0.001 | 0.003 ± 0.001 | 0.008 ± 0.002 | 0.054 ± 0.025 |

**All earlier tasks**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.493 ± 0.041 | 0.466 ± 0.048 | 0.417 ± 0.025 | 0.435 ± 0.034 |
| Novelty | 0.389 ± 0.047 | 0.397 ± 0.043 | 0.383 ± 0.030 | 0.369 ± 0.043 |
| GPM 0.95 | 0.019 ± 0.009 | 0.044 ± 0.017 | 0.057 ± 0.015 | 0.086 ± 0.022 |
| Novelty + GPM 0.95 | 0.004 ± 0.001 | 0.004 ± 0.001 | 0.009 ± 0.002 | 0.051 ± 0.023 |

**Earlier tasks after task 5: error and where it goes**

| chain | CIL error | predicted as newest task | error not to the newest task | TIL error | sequences with newest-task fraction > 0.9 |
|---|---|---|---|---|---|
| Random | 0.490 ± 0.026 | 0.435 ± 0.034 | 0.055 ± 0.013 | 0.045 ± 0.004 | 0/10 |
| Novelty | 0.425 ± 0.033 | 0.369 ± 0.043 | 0.055 ± 0.016 | 0.038 ± 0.003 | 0/10 |
| GPM 0.95 | 0.151 ± 0.019 | 0.086 ± 0.022 | 0.066 ± 0.011 | 0.049 ± 0.006 | 0/10 |
| Novelty + GPM 0.95 | 0.124 ± 0.019 | 0.051 ± 0.023 | 0.073 ± 0.008 | 0.055 ± 0.007 | 0/10 |

**Task-1 images assigned to the newest task: range over sequences after task 5, and build-up over the epochs of a stage (mean over tasks 2 to 5 and sequences)**

| chain | lowest sequence | highest sequence | after epoch 1 | after epoch 5 | after epoch 15 |
|---|---|---|---|---|---|
| Random | 0.300 | 0.878 | 0.069 | 0.462 | 0.537 |
| Novelty | 0.292 | 0.904 | 0.070 | 0.345 | 0.450 |
| GPM 0.95 | 0.000 | 0.250 | 0.000 | 0.000 | 0.008 |
| Novelty + GPM 0.95 | 0.000 | 0.206 | 0.000 | 0.000 | 0.002 |

**Task-1 CIL accuracy at the end of a stage and after the first epoch of the next** (mean over sequences)

| chain | end of task 2 → epoch 1 of task 3 | end of task 3 → epoch 1 of task 4 | end of task 4 → epoch 1 of task 5 |
|---|---|---|---|
| Random | 0.506 → 0.761 | 0.359 → 0.711 | 0.335 → 0.611 |
| Novelty | 0.609 → 0.836 | 0.442 → 0.722 | 0.379 → 0.672 |
| GPM 0.95 | 0.968 → 0.968 | 0.890 → 0.891 | 0.815 → 0.823 |
| Novelty + GPM 0.95 | 0.982 → 0.983 | 0.981 → 0.981 | 0.972 → 0.972 |

## Learning of the current task

Over the 40 task runs of each chain (tasks 2 to 5, 10 sequences): number with current-task accuracy below 0.90 / below 0.80; training loss after the last epoch; accuracy of tasks 2 to 4 when just learned and after task 5; correlation of current-task TIL accuracy with the size of the smallest class in the training subset.

| chain | TIL < 0.90 / < 0.80 | CIL < 0.90 / < 0.80 | final training loss | CIL learned → end | TIL learned → end | r(smallest class, TIL) |
|---|---|---|---|---|---|---|
| Random | 0 / 0 | 0 / 0 | 0.0000 | 0.983 → 0.588 | 0.983 → 0.960 | 0.24 |
| Novelty | 1 / 1 | 1 / 1 | 0.0000 | 0.980 → 0.653 | 0.981 → 0.965 | 0.22 |
| GPM 0.95 | 0 / 0 | 0 / 0 | 0.0010 | 0.961 → 0.881 | 0.976 → 0.953 | 0.36 |
| Novelty + GPM 0.95 | 8 / 4 | 17 / 7 | 0.0011 | 0.880 → 0.862 | 0.935 → 0.935 | 0.74 |

Current-task accuracy after each task (mean ± SEM):

| chain | kind | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|
| Random | CIL | 0.973 ± 0.008 | 0.990 ± 0.002 | 0.987 ± 0.002 | 0.989 ± 0.003 |
| Random | TIL | 0.973 ± 0.008 | 0.990 ± 0.002 | 0.987 ± 0.002 | 0.989 ± 0.003 |
| Novelty | CIL | 0.969 ± 0.009 | 0.987 ± 0.002 | 0.985 ± 0.003 | 0.965 ± 0.019 |
| Novelty | TIL | 0.969 ± 0.009 | 0.987 ± 0.001 | 0.985 ± 0.003 | 0.966 ± 0.019 |
| GPM 0.95 | CIL | 0.956 ± 0.008 | 0.967 ± 0.003 | 0.960 ± 0.005 | 0.966 ± 0.004 |
| GPM 0.95 | TIL | 0.967 ± 0.008 | 0.984 ± 0.002 | 0.976 ± 0.003 | 0.980 ± 0.004 |
| Novelty + GPM 0.95 | CIL | 0.910 ± 0.021 | 0.865 ± 0.023 | 0.863 ± 0.018 | 0.891 ± 0.025 |
| Novelty + GPM 0.95 | TIL | 0.943 ± 0.021 | 0.922 ± 0.026 | 0.941 ± 0.015 | 0.938 ± 0.020 |

## Paired comparisons

First chain minus second, paired over the 10 sequences: mean ± SEM and the number of sequences in which the difference is positive / negative / zero.

**Novelty − Random**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.103 ± 0.024 (8/1/1) | 0.103 ± 0.024 (8/1/1) | -0.004 ± 0.002 (3/6/1) | 0.020 ± 0.014 (8/2/0) | 0.020 ± 0.014 (8/2/0) | -0.004 ± 0.002 (3/6/1) |
| 3 | 0.082 ± 0.031 (9/1/0) | 0.072 ± 0.025 (9/1/0) | -0.003 ± 0.001 (2/8/0) | 0.029 ± 0.012 (8/1/1) | 0.017 ± 0.006 (9/1/0) | -0.003 ± 0.001 (2/8/0) |
| 4 | 0.044 ± 0.041 (7/3/0) | 0.036 ± 0.021 (8/2/0) | -0.002 ± 0.002 (3/5/2) | 0.011 ± 0.009 (5/4/1) | 0.009 ± 0.005 (7/3/0) | -0.001 ± 0.002 (2/4/4) |
| 5 | 0.066 ± 0.032 (8/2/0) | 0.065 ± 0.023 (9/1/0) | -0.024 ± 0.019 (1/7/2) | 0.011 ± 0.008 (6/3/1) | 0.007 ± 0.003 (10/0/0) | -0.023 ± 0.019 (1/6/3) |

Five-task average after task 5: CIL 0.047 ± 0.018 (9/1/0), TIL 0.001 ± 0.004 (7/2/1).

**GPM 0.95 − Random**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.462 ± 0.036 (10/0/0) | 0.462 ± 0.036 (10/0/0) | -0.018 ± 0.003 (0/10/0) | 0.035 ± 0.012 (10/0/0) | 0.035 ± 0.012 (10/0/0) | -0.007 ± 0.002 (1/8/1) |
| 3 | 0.531 ± 0.047 (10/0/0) | 0.399 ± 0.043 (10/0/0) | -0.023 ± 0.003 (0/10/0) | 0.029 ± 0.005 (10/0/0) | 0.019 ± 0.003 (10/0/0) | -0.006 ± 0.002 (1/8/1) |
| 4 | 0.480 ± 0.048 (10/0/0) | 0.336 ± 0.028 (10/0/0) | -0.027 ± 0.003 (0/10/0) | 0.006 ± 0.008 (7/3/0) | 0.006 ± 0.005 (6/4/0) | -0.011 ± 0.002 (0/10/0) |
| 5 | 0.475 ± 0.023 (10/0/0) | 0.339 ± 0.022 (10/0/0) | -0.023 ± 0.002 (0/10/0) | 0.006 ± 0.010 (4/6/0) | -0.004 ± 0.005 (5/5/0) | -0.009 ± 0.002 (1/8/1) |

Five-task average after task 5: CIL 0.266 ± 0.018 (10/0/0), TIL -0.005 ± 0.004 (4/6/0).

**Novelty + GPM 0.95 − GPM 0.95**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.014 ± 0.008 (8/1/1) | 0.014 ± 0.008 (8/1/1) | -0.046 ± 0.017 (0/10/0) | 0.006 ± 0.006 (5/2/3) | 0.006 ± 0.006 (5/2/3) | -0.024 ± 0.017 (0/9/1) |
| 3 | 0.091 ± 0.034 (10/0/0) | 0.026 ± 0.018 (6/4/0) | -0.102 ± 0.024 (0/10/0) | 0.029 ± 0.010 (9/0/1) | 0.005 ± 0.007 (7/3/0) | -0.062 ± 0.025 (0/10/0) |
| 4 | 0.157 ± 0.047 (9/0/1) | 0.027 ± 0.014 (6/4/0) | -0.096 ± 0.016 (0/10/0) | 0.033 ± 0.010 (8/2/0) | -0.012 ± 0.006 (2/8/0) | -0.035 ± 0.014 (0/10/0) |
| 5 | 0.165 ± 0.036 (10/0/0) | 0.027 ± 0.018 (7/3/0) | -0.075 ± 0.027 (0/10/0) | 0.033 ± 0.008 (8/2/0) | -0.005 ± 0.006 (3/7/0) | -0.041 ± 0.020 (0/9/1) |

Five-task average after task 5: CIL 0.006 ± 0.010 (5/5/0), TIL -0.013 ± 0.004 (1/9/0).

## Training subsets

Smallest class among the 1750 selected images (350 if balanced): mean over sequences, lowest in brackets.

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| Random | 338 (332) | 340 (336) | 340 (333) | 340 (332) |
| Novelty | 234 (22) | 135 (29) | 154 (54) | 130 (2) |
| GPM 0.95 | 338 (332) | 340 (336) | 340 (333) | 340 (332) |
| Novelty + GPM 0.95 | 234 (22) | 130 (20) | 173 (68) | 148 (2) |

Share of the squared gradient norm of the projected weights left after projection (pooled over the steps of a stage, mean over sequences):

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| GPM 0.95 | 0.068 | 0.048 | 0.043 | 0.043 |
| Novelty + GPM 0.95 | 0.083 | 0.058 | 0.046 | 0.046 |

Stored rank / input dimension (mean over layers and sequences):

| chain | layers | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| GPM 0.95 | backbone linear layers | 0.38 | 0.44 | 0.47 | 0.48 | 0.49 |
| GPM 0.95 | readout | 0.16 | 0.29 | 0.41 | 0.50 | 0.57 |
| Novelty + GPM 0.95 | backbone linear layers | 0.38 | 0.44 | 0.47 | 0.48 | 0.49 |
| Novelty + GPM 0.95 | readout | 0.16 | 0.29 | 0.40 | 0.48 | 0.55 |

## Average accuracy, final accuracy per task and forgetting

Mean ± SEM over the 10 sequences. In class mode the class-incremental accuracy of a task counts the outputs of all tasks seen at the time of the evaluation.

**Average accuracy after each stage** (after task t: mean over the t tasks learned so far)

| chain | accuracy | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.986 ± 0.002 | 0.740 ± 0.022 | 0.677 ± 0.031 | 0.662 ± 0.018 | 0.606 ± 0.021 |
| Random | TIL | 0.986 ± 0.002 | 0.959 ± 0.010 | 0.958 ± 0.006 | 0.963 ± 0.005 | 0.962 ± 0.004 |
| Novelty | CIL | 0.986 ± 0.002 | 0.789 ± 0.024 | 0.724 ± 0.029 | 0.688 ± 0.021 | 0.653 ± 0.027 |
| Novelty | TIL | 0.986 ± 0.002 | 0.967 ± 0.005 | 0.968 ± 0.005 | 0.970 ± 0.004 | 0.963 ± 0.005 |
| GPM 0.95 | CIL | 0.986 ± 0.002 | 0.962 ± 0.007 | 0.935 ± 0.010 | 0.907 ± 0.013 | 0.872 ± 0.015 |
| GPM 0.95 | TIL | 0.986 ± 0.002 | 0.973 ± 0.005 | 0.968 ± 0.005 | 0.965 ± 0.004 | 0.957 ± 0.005 |
| Novelty + GPM 0.95 | CIL | 0.986 ± 0.002 | 0.946 ± 0.011 | 0.919 ± 0.008 | 0.903 ± 0.006 | 0.879 ± 0.014 |
| Novelty + GPM 0.95 | TIL | 0.986 ± 0.002 | 0.964 ± 0.010 | 0.951 ± 0.009 | 0.947 ± 0.006 | 0.944 ± 0.006 |

**Final accuracy per task** (after task 5)

| chain | accuracy | task 1 | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.277 ± 0.052 | 0.602 ± 0.050 | 0.538 ± 0.052 | 0.624 ± 0.067 | 0.989 ± 0.003 |
| Random | TIL | 0.940 ± 0.014 | 0.949 ± 0.012 | 0.965 ± 0.009 | 0.967 ± 0.006 | 0.989 ± 0.003 |
| Novelty | CIL | 0.343 ± 0.052 | 0.662 ± 0.044 | 0.603 ± 0.051 | 0.692 ± 0.062 | 0.965 ± 0.019 |
| Novelty | TIL | 0.950 ± 0.010 | 0.954 ± 0.011 | 0.969 ± 0.008 | 0.973 ± 0.004 | 0.966 ± 0.019 |
| GPM 0.95 | CIL | 0.753 ± 0.041 | 0.890 ± 0.015 | 0.868 ± 0.045 | 0.886 ± 0.036 | 0.966 ± 0.004 |
| GPM 0.95 | TIL | 0.945 ± 0.009 | 0.948 ± 0.010 | 0.951 ± 0.017 | 0.959 ± 0.011 | 0.980 ± 0.004 |
| Novelty + GPM 0.95 | CIL | 0.917 ± 0.024 | 0.895 ± 0.028 | 0.837 ± 0.037 | 0.853 ± 0.017 | 0.891 ± 0.025 |
| Novelty + GPM 0.95 | TIL | 0.978 ± 0.004 | 0.947 ± 0.013 | 0.913 ± 0.025 | 0.944 ± 0.012 | 0.938 ± 0.020 |

**Average forgetting after task 5** (for each of tasks 1 to 4: accuracy right after it was learned minus accuracy after task 5; mean over those tasks)

| chain | CIL | TIL |
|---|---|---|
| Random | 0.474 ± 0.027 | 0.029 ± 0.004 |
| Novelty | 0.406 ± 0.033 | 0.020 ± 0.003 |
| GPM 0.95 | 0.118 ± 0.019 | 0.027 ± 0.005 |
| Novelty + GPM 0.95 | 0.031 ± 0.016 | 0.003 ± 0.004 |

**Paired differences on the five-task average after task 5** (first chain minus second; mean ± SEM; sequences positive / negative / zero)

| comparison | CIL | TIL |
|---|---|---|
| Novelty − Random | 0.047 ± 0.018 (9/1/0) | 0.001 ± 0.004 (7/2/1) |
| GPM 0.95 − Random | 0.266 ± 0.018 (10/0/0) | -0.005 ± 0.004 (4/6/0) |
| Novelty + GPM 0.95 − GPM 0.95 | 0.006 ± 0.010 (5/5/0) | -0.013 ± 0.004 (1/9/0) |

**Paired differences on the average forgetting** (same layout; negative = less forgetting)

| comparison | CIL | TIL |
|---|---|---|
| Novelty − Random | -0.067 ± 0.023 (1/9/0) | -0.009 ± 0.003 (0/10/0) |
| GPM 0.95 − Random | -0.356 ± 0.022 (0/10/0) | -0.002 ± 0.005 (5/5/0) |
| Novelty + GPM 0.95 − GPM 0.95 | -0.088 ± 0.020 (0/10/0) | -0.025 ± 0.006 (0/10/0) |

