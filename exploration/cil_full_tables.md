# Class-incremental run: 30 sequences (randseq_s0 .. randseq_s29)

## Task-1 model

Task-1 training rows of the two scripts (150 sequence-epochs: loss and four accuracies) are identical: all five chains start from the same task-1 model.

After task 1: class-incremental accuracy 0.984 ± 0.002, task-incremental 0.984 ± 0.002 (the same by construction with one task).

## Accuracy after each task

Mean ± SEM over the 30 sequences. Class-incremental (CIL): argmax over the outputs of all tasks seen so far. Task-incremental (TIL): argmax over the task's own five outputs. Earlier tasks: mean over all tasks learned before the current one.

**After task 2**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.572 ± 0.025 | 0.572 ± 0.025 | 0.984 ± 0.004 | 0.961 ± 0.006 | 0.961 ± 0.006 | 0.984 ± 0.004 |
| Novelty | 0.700 ± 0.027 | 0.700 ± 0.027 | 0.967 ± 0.010 | 0.972 ± 0.004 | 0.972 ± 0.004 | 0.969 ± 0.010 |
| Residual | 0.582 ± 0.025 | 0.582 ± 0.025 | 0.981 ± 0.004 | 0.956 ± 0.007 | 0.956 ± 0.007 | 0.982 ± 0.004 |
| GPM 0.95 | 0.982 ± 0.002 | 0.982 ± 0.002 | 0.897 ± 0.018 | 0.984 ± 0.002 | 0.984 ± 0.002 | 0.940 ± 0.013 |
| Novelty + GPM 0.95 | 0.983 ± 0.002 | 0.983 ± 0.002 | 0.845 ± 0.015 | 0.984 ± 0.002 | 0.984 ± 0.002 | 0.908 ± 0.015 |

**After task 3**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.418 ± 0.035 | 0.561 ± 0.026 | 0.989 ± 0.002 | 0.944 ± 0.006 | 0.952 ± 0.005 | 0.989 ± 0.002 |
| Novelty | 0.515 ± 0.030 | 0.644 ± 0.022 | 0.965 ± 0.011 | 0.965 ± 0.004 | 0.963 ± 0.004 | 0.965 ± 0.011 |
| Residual | 0.441 ± 0.033 | 0.571 ± 0.023 | 0.986 ± 0.002 | 0.947 ± 0.005 | 0.949 ± 0.004 | 0.986 ± 0.002 |
| GPM 0.95 | 0.979 ± 0.002 | 0.940 ± 0.008 | 0.836 ± 0.019 | 0.982 ± 0.002 | 0.961 ± 0.006 | 0.911 ± 0.014 |
| Novelty + GPM 0.95 | 0.982 ± 0.002 | 0.917 ± 0.007 | 0.802 ± 0.016 | 0.984 ± 0.002 | 0.946 ± 0.007 | 0.893 ± 0.014 |

**After task 4**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.397 ± 0.026 | 0.584 ± 0.014 | 0.988 ± 0.001 | 0.947 ± 0.006 | 0.959 ± 0.003 | 0.989 ± 0.001 |
| Novelty | 0.465 ± 0.028 | 0.641 ± 0.016 | 0.980 ± 0.007 | 0.960 ± 0.005 | 0.959 ± 0.005 | 0.981 ± 0.007 |
| Residual | 0.398 ± 0.023 | 0.574 ± 0.014 | 0.984 ± 0.002 | 0.943 ± 0.006 | 0.950 ± 0.004 | 0.985 ± 0.002 |
| GPM 0.95 | 0.974 ± 0.003 | 0.907 ± 0.007 | 0.815 ± 0.017 | 0.981 ± 0.002 | 0.943 ± 0.006 | 0.905 ± 0.015 |
| Novelty + GPM 0.95 | 0.980 ± 0.002 | 0.883 ± 0.007 | 0.753 ± 0.015 | 0.984 ± 0.002 | 0.929 ± 0.006 | 0.871 ± 0.015 |

**After task 5**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.365 ± 0.026 | 0.564 ± 0.016 | 0.990 ± 0.002 | 0.948 ± 0.006 | 0.960 ± 0.002 | 0.990 ± 0.002 |
| Novelty | 0.411 ± 0.031 | 0.617 ± 0.020 | 0.953 ± 0.013 | 0.955 ± 0.005 | 0.959 ± 0.004 | 0.954 ± 0.013 |
| Residual | 0.374 ± 0.030 | 0.564 ± 0.017 | 0.987 ± 0.002 | 0.943 ± 0.007 | 0.953 ± 0.003 | 0.987 ± 0.002 |
| GPM 0.95 | 0.965 ± 0.004 | 0.886 ± 0.006 | 0.729 ± 0.025 | 0.979 ± 0.003 | 0.934 ± 0.006 | 0.827 ± 0.020 |
| Novelty + GPM 0.95 | 0.977 ± 0.002 | 0.855 ± 0.006 | 0.675 ± 0.017 | 0.983 ± 0.002 | 0.915 ± 0.006 | 0.791 ± 0.016 |

**Average over the five tasks after task 5**

| chain | CIL | TIL |
|---|---|---|
| Random | 0.649 ± 0.013 | 0.966 ± 0.002 |
| Novelty | 0.684 ± 0.015 | 0.958 ± 0.004 |
| Residual | 0.649 ± 0.014 | 0.960 ± 0.002 |
| GPM 0.95 | 0.855 ± 0.007 | 0.912 ± 0.006 |
| Novelty + GPM 0.95 | 0.819 ± 0.006 | 0.890 ± 0.006 |

## Test loss after each task

MSE between the softmax over all 25 outputs and the one-hot target, mean over samples and outputs (so 1/5 of the shared-head scale for the same per-sample squared error).

**After task 2**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0258 ± 0.0016 | 0.0258 ± 0.0016 | 0.0010 ± 0.0002 |
| Novelty | 0.0182 ± 0.0015 | 0.0182 ± 0.0015 | 0.0021 ± 0.0005 |
| Residual | 0.0253 ± 0.0016 | 0.0253 ± 0.0016 | 0.0012 ± 0.0002 |
| GPM 0.95 | 0.0013 ± 0.0001 | 0.0013 ± 0.0001 | 0.0060 ± 0.0010 |
| Novelty + GPM 0.95 | 0.0011 ± 0.0001 | 0.0011 ± 0.0001 | 0.0091 ± 0.0009 |

**After task 3**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0343 ± 0.0020 | 0.0264 ± 0.0015 | 0.0008 ± 0.0001 |
| Novelty | 0.0283 ± 0.0017 | 0.0210 ± 0.0012 | 0.0022 ± 0.0006 |
| Residual | 0.0330 ± 0.0020 | 0.0258 ± 0.0014 | 0.0009 ± 0.0001 |
| GPM 0.95 | 0.0015 ± 0.0001 | 0.0037 ± 0.0005 | 0.0095 ± 0.0010 |
| Novelty + GPM 0.95 | 0.0013 ± 0.0001 | 0.0050 ± 0.0004 | 0.0119 ± 0.0009 |

**After task 4**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0352 ± 0.0014 | 0.0251 ± 0.0008 | 0.0008 ± 0.0001 |
| Novelty | 0.0306 ± 0.0015 | 0.0209 ± 0.0009 | 0.0013 ± 0.0003 |
| Residual | 0.0346 ± 0.0013 | 0.0253 ± 0.0008 | 0.0010 ± 0.0001 |
| GPM 0.95 | 0.0019 ± 0.0001 | 0.0055 ± 0.0004 | 0.0105 ± 0.0008 |
| Novelty + GPM 0.95 | 0.0014 ± 0.0001 | 0.0071 ± 0.0004 | 0.0140 ± 0.0008 |

**After task 5**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0364 ± 0.0015 | 0.0261 ± 0.0010 | 0.0007 ± 0.0001 |
| Novelty | 0.0332 ± 0.0015 | 0.0223 ± 0.0011 | 0.0028 ± 0.0008 |
| Residual | 0.0355 ± 0.0016 | 0.0258 ± 0.0010 | 0.0009 ± 0.0001 |
| GPM 0.95 | 0.0025 ± 0.0002 | 0.0067 ± 0.0003 | 0.0147 ± 0.0012 |
| Novelty + GPM 0.95 | 0.0017 ± 0.0002 | 0.0085 ± 0.0003 | 0.0177 ± 0.0009 |

## Earlier-task test images predicted as a class of the task just learned

Fraction of the test images of earlier tasks whose class-incremental prediction (argmax over all seen outputs) is one of the five classes of the task just learned; 1 means every earlier-task image is assigned to the newest task. Mean ± SEM over sequences; 'earlier' is the mean over all earlier tasks.

**Task-1 images**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.426 ± 0.025 | 0.539 ± 0.037 | 0.538 ± 0.026 | 0.539 ± 0.026 |
| Novelty | 0.296 ± 0.027 | 0.452 ± 0.031 | 0.487 ± 0.030 | 0.507 ± 0.034 |
| Residual | 0.415 ± 0.025 | 0.507 ± 0.035 | 0.536 ± 0.024 | 0.537 ± 0.030 |
| GPM 0.95 | 0.003 ± 0.000 | 0.002 ± 0.000 | 0.002 ± 0.000 | 0.005 ± 0.001 |
| Novelty + GPM 0.95 | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.001 ± 0.000 | 0.002 ± 0.000 |

**All earlier tasks**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.426 ± 0.025 | 0.415 ± 0.028 | 0.378 ± 0.014 | 0.382 ± 0.019 |
| Novelty | 0.296 ± 0.027 | 0.333 ± 0.023 | 0.324 ± 0.017 | 0.338 ± 0.022 |
| Residual | 0.415 ± 0.025 | 0.400 ± 0.025 | 0.385 ± 0.014 | 0.382 ± 0.019 |
| GPM 0.95 | 0.003 ± 0.000 | 0.005 ± 0.001 | 0.006 ± 0.001 | 0.010 ± 0.002 |
| Novelty + GPM 0.95 | 0.001 ± 0.000 | 0.003 ± 0.001 | 0.003 ± 0.000 | 0.005 ± 0.001 |

**Earlier tasks after task 5: error and where it goes**

| chain | CIL error | predicted as newest task | error not to the newest task | TIL error | sequences with newest-task fraction > 0.9 |
|---|---|---|---|---|---|
| Random | 0.436 ± 0.016 | 0.382 ± 0.019 | 0.053 ± 0.007 | 0.040 ± 0.002 | 0/30 |
| Novelty | 0.383 ± 0.020 | 0.338 ± 0.022 | 0.045 ± 0.006 | 0.041 ± 0.004 | 0/30 |
| Residual | 0.436 ± 0.017 | 0.382 ± 0.019 | 0.054 ± 0.007 | 0.047 ± 0.003 | 0/30 |
| GPM 0.95 | 0.114 ± 0.006 | 0.010 ± 0.002 | 0.104 ± 0.006 | 0.066 ± 0.006 | 0/30 |
| Novelty + GPM 0.95 | 0.145 ± 0.006 | 0.005 ± 0.001 | 0.140 ± 0.006 | 0.085 ± 0.006 | 0/30 |

**Task-1 images assigned to the newest task: range over sequences after task 5, and build-up over the epochs of a stage (mean over tasks 2 to 5 and sequences)**

| chain | lowest sequence | highest sequence | after epoch 1 | after epoch 5 | after epoch 15 |
|---|---|---|---|---|---|
| Random | 0.264 | 0.884 | 0.066 | 0.433 | 0.510 |
| Novelty | 0.148 | 0.862 | 0.070 | 0.335 | 0.436 |
| Residual | 0.232 | 0.864 | 0.073 | 0.404 | 0.499 |
| GPM 0.95 | 0.000 | 0.026 | 0.000 | 0.000 | 0.003 |
| Novelty + GPM 0.95 | 0.000 | 0.006 | 0.000 | 0.000 | 0.002 |

**Task-1 CIL accuracy at the end of a stage and after the first epoch of the next** (mean over sequences)

| chain | end of task 2 → epoch 1 of task 3 | end of task 3 → epoch 1 of task 4 | end of task 4 → epoch 1 of task 5 |
|---|---|---|---|
| Random | 0.572 → 0.755 | 0.418 → 0.721 | 0.397 → 0.653 |
| Novelty | 0.700 → 0.832 | 0.515 → 0.744 | 0.465 → 0.679 |
| Residual | 0.582 → 0.756 | 0.441 → 0.717 | 0.398 → 0.645 |
| GPM 0.95 | 0.982 → 0.982 | 0.979 → 0.979 | 0.974 → 0.974 |
| Novelty + GPM 0.95 | 0.983 → 0.984 | 0.982 → 0.982 | 0.980 → 0.980 |

## Learning of the current task

Over the 120 task runs of each chain (tasks 2 to 5, 30 sequences): number with current-task accuracy below 0.90 / below 0.80; training loss after the last epoch; accuracy of tasks 2 to 4 when just learned and after task 5; correlation of current-task TIL accuracy with the size of the smallest class in the training subset.

| chain | TIL < 0.90 / < 0.80 | CIL < 0.90 / < 0.80 | final training loss | CIL learned → end | TIL learned → end | r(smallest class, TIL) |
|---|---|---|---|---|---|---|
| Random | 0 / 0 | 0 / 0 | 0.0001 | 0.987 → 0.631 | 0.987 → 0.964 | 0.04 |
| Novelty | 11 / 8 | 11 / 9 | 0.0001 | 0.970 → 0.685 | 0.972 → 0.960 | 0.49 |
| Residual | 0 / 0 | 0 / 0 | 0.0001 | 0.984 → 0.627 | 0.984 → 0.956 | -0.09 |
| GPM 0.95 | 46 / 23 | 77 / 47 | 0.0098 | 0.849 → 0.860 | 0.919 → 0.919 | 0.01 |
| Novelty + GPM 0.95 | 66 / 36 | 105 / 73 | 0.0052 | 0.800 → 0.814 | 0.891 → 0.892 | 0.52 |

Current-task accuracy after each task (mean ± SEM):

| chain | kind | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|
| Random | CIL | 0.984 ± 0.004 | 0.989 ± 0.002 | 0.988 ± 0.001 | 0.990 ± 0.002 |
| Random | TIL | 0.984 ± 0.004 | 0.989 ± 0.002 | 0.989 ± 0.001 | 0.990 ± 0.002 |
| Novelty | CIL | 0.967 ± 0.010 | 0.965 ± 0.011 | 0.980 ± 0.007 | 0.953 ± 0.013 |
| Novelty | TIL | 0.969 ± 0.010 | 0.965 ± 0.011 | 0.981 ± 0.007 | 0.954 ± 0.013 |
| Residual | CIL | 0.981 ± 0.004 | 0.986 ± 0.002 | 0.984 ± 0.002 | 0.987 ± 0.002 |
| Residual | TIL | 0.982 ± 0.004 | 0.986 ± 0.002 | 0.985 ± 0.002 | 0.987 ± 0.002 |
| GPM 0.95 | CIL | 0.897 ± 0.018 | 0.836 ± 0.019 | 0.815 ± 0.017 | 0.729 ± 0.025 |
| GPM 0.95 | TIL | 0.940 ± 0.013 | 0.911 ± 0.014 | 0.905 ± 0.015 | 0.827 ± 0.020 |
| Novelty + GPM 0.95 | CIL | 0.845 ± 0.015 | 0.802 ± 0.016 | 0.753 ± 0.015 | 0.675 ± 0.017 |
| Novelty + GPM 0.95 | TIL | 0.908 ± 0.015 | 0.893 ± 0.014 | 0.871 ± 0.015 | 0.791 ± 0.016 |

## Paired comparisons

First chain minus second, paired over the 30 sequences: mean ± SEM and the number of sequences in which the difference is positive / negative / zero.

**Novelty − Random**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.128 ± 0.012 (30/0/0) | 0.128 ± 0.012 (30/0/0) | -0.017 ± 0.009 (6/19/5) | 0.012 ± 0.005 (25/4/1) | 0.012 ± 0.005 (25/4/1) | -0.015 ± 0.009 (6/19/5) |
| 3 | 0.096 ± 0.021 (25/5/0) | 0.084 ± 0.016 (25/4/1) | -0.024 ± 0.011 (3/20/7) | 0.020 ± 0.005 (25/5/0) | 0.011 ± 0.003 (25/4/1) | -0.023 ± 0.011 (4/20/6) |
| 4 | 0.069 ± 0.025 (24/6/0) | 0.057 ± 0.011 (26/4/0) | -0.009 ± 0.007 (10/15/5) | 0.013 ± 0.003 (23/5/2) | 0.000 ± 0.005 (22/7/1) | -0.008 ± 0.007 (12/13/5) |
| 5 | 0.046 ± 0.021 (22/7/1) | 0.052 ± 0.015 (26/4/0) | -0.037 ± 0.013 (4/21/5) | 0.006 ± 0.003 (21/7/2) | -0.001 ± 0.004 (20/10/0) | -0.036 ± 0.013 (5/21/4) |

Five-task average after task 5: CIL 0.035 ± 0.010 (26/4/0), TIL -0.008 ± 0.004 (14/16/0).

**Residual − Random**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.010 ± 0.008 (17/13/0) | 0.010 ± 0.008 (17/13/0) | -0.002 ± 0.001 (7/17/6) | -0.005 ± 0.001 (7/22/1) | -0.005 ± 0.001 (7/22/1) | -0.002 ± 0.001 (7/17/6) |
| 3 | 0.023 ± 0.014 (17/13/0) | 0.011 ± 0.012 (18/12/0) | -0.002 ± 0.001 (5/18/7) | 0.003 ± 0.004 (13/16/1) | -0.003 ± 0.003 (9/19/2) | -0.002 ± 0.001 (5/18/7) |
| 4 | 0.002 ± 0.019 (17/13/0) | -0.010 ± 0.009 (10/20/0) | -0.004 ± 0.001 (3/20/7) | -0.004 ± 0.004 (7/18/5) | -0.009 ± 0.002 (6/24/0) | -0.004 ± 0.001 (3/21/6) |
| 5 | 0.009 ± 0.015 (17/13/0) | -0.000 ± 0.008 (17/13/0) | -0.003 ± 0.001 (7/16/7) | -0.006 ± 0.004 (11/18/1) | -0.007 ± 0.002 (4/26/0) | -0.003 ± 0.001 (7/16/7) |

Five-task average after task 5: CIL -0.001 ± 0.007 (17/13/0), TIL -0.007 ± 0.001 (5/25/0).

**GPM 0.95 − Random**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.410 ± 0.025 (30/0/0) | 0.410 ± 0.025 (30/0/0) | -0.087 ± 0.017 (0/30/0) | 0.023 ± 0.006 (28/2/0) | 0.023 ± 0.006 (28/2/0) | -0.044 ± 0.013 (0/29/1) |
| 3 | 0.561 ± 0.034 (30/0/0) | 0.379 ± 0.027 (30/0/0) | -0.152 ± 0.018 (0/30/0) | 0.038 ± 0.006 (30/0/0) | 0.009 ± 0.007 (23/7/0) | -0.078 ± 0.014 (0/30/0) |
| 4 | 0.577 ± 0.025 (30/0/0) | 0.324 ± 0.013 (30/0/0) | -0.173 ± 0.017 (0/30/0) | 0.034 ± 0.004 (30/0/0) | -0.016 ± 0.006 (12/18/0) | -0.083 ± 0.015 (0/30/0) |
| 5 | 0.600 ± 0.025 (30/0/0) | 0.322 ± 0.016 (30/0/0) | -0.261 ± 0.025 (0/30/0) | 0.030 ± 0.005 (29/1/0) | -0.027 ± 0.006 (9/21/0) | -0.163 ± 0.020 (0/30/0) |

Five-task average after task 5: CIL 0.205 ± 0.010 (30/0/0), TIL -0.054 ± 0.005 (0/30/0).

**Novelty + GPM 0.95 − GPM 0.95**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.001 ± 0.001 (16/2/12) | 0.001 ± 0.001 (16/2/12) | -0.052 ± 0.012 (3/27/0) | 0.000 ± 0.001 (11/7/12) | 0.000 ± 0.001 (11/7/12) | -0.032 ± 0.012 (2/26/2) |
| 3 | 0.003 ± 0.001 (19/6/5) | -0.023 ± 0.006 (4/26/0) | -0.034 ± 0.009 (5/25/0) | 0.001 ± 0.000 (19/6/5) | -0.015 ± 0.006 (7/22/1) | -0.018 ± 0.009 (6/23/1) |
| 4 | 0.006 ± 0.001 (25/2/3) | -0.025 ± 0.004 (5/25/0) | -0.062 ± 0.010 (2/28/0) | 0.003 ± 0.001 (20/3/7) | -0.015 ± 0.004 (7/23/0) | -0.034 ± 0.008 (3/24/3) |
| 5 | 0.011 ± 0.002 (25/4/1) | -0.031 ± 0.005 (2/28/0) | -0.053 ± 0.017 (6/22/2) | 0.005 ± 0.001 (19/5/6) | -0.019 ± 0.004 (4/26/0) | -0.036 ± 0.014 (9/19/2) |

Five-task average after task 5: CIL -0.036 ± 0.005 (3/27/0), TIL -0.022 ± 0.005 (4/26/0).

## Training subsets

Smallest class among the 1750 selected images (350 if balanced): mean over sequences, lowest in brackets.

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| Random | 337 (324) | 338 (316) | 340 (331) | 339 (327) |
| Novelty | 185 (15) | 145 (3) | 159 (22) | 130 (2) |
| Residual | 213 (75) | 216 (61) | 205 (37) | 192 (61) |
| GPM 0.95 | 337 (324) | 338 (316) | 340 (331) | 339 (327) |
| Novelty + GPM 0.95 | 185 (15) | 166 (6) | 185 (16) | 159 (3) |

Share of the squared gradient norm of the projected weights left after projection (pooled over the steps of a stage, mean over sequences):

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| GPM 0.95 | 0.067 | 0.047 | 0.041 | 0.039 |
| Novelty + GPM 0.95 | 0.081 | 0.055 | 0.046 | 0.043 |

Stored rank / input dimension (mean over layers and sequences):

| chain | layers | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| GPM 0.95 | backbone linear layers | 0.38 | 0.44 | 0.46 | 0.48 | 0.48 |
| GPM 0.95 | readout | 0.16 | 0.29 | 0.40 | 0.49 | 0.55 |
| Novelty + GPM 0.95 | backbone linear layers | 0.38 | 0.44 | 0.46 | 0.48 | 0.48 |
| Novelty + GPM 0.95 | readout | 0.16 | 0.29 | 0.40 | 0.48 | 0.54 |

## Shared head, same sequences

The same 30 sequences with the shared five-output head (tracked CSVs for random, novelty and residual; results/nonlinear/proj_full for the GPM chains). With a shared head there is one accuracy: argmax over the five outputs. The class-mode columns are repeated for comparison.

**After task 2**

| chain | shared task 1 | shared earlier | shared current | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.848 ± 0.019 | 0.848 ± 0.019 | 0.986 ± 0.003 | 0.572 ± 0.025 | 0.572 ± 0.025 | 0.984 ± 0.004 | 0.961 ± 0.006 | 0.961 ± 0.006 | 0.984 ± 0.004 |
| Novelty | 0.925 ± 0.011 | 0.925 ± 0.011 | 0.970 ± 0.006 | 0.700 ± 0.027 | 0.700 ± 0.027 | 0.967 ± 0.010 | 0.972 ± 0.004 | 0.972 ± 0.004 | 0.969 ± 0.010 |
| Residual | 0.801 ± 0.023 | 0.801 ± 0.023 | 0.981 ± 0.004 | 0.582 ± 0.025 | 0.582 ± 0.025 | 0.981 ± 0.004 | 0.956 ± 0.007 | 0.956 ± 0.007 | 0.982 ± 0.004 |
| GPM 0.95 | 0.977 ± 0.004 | 0.977 ± 0.004 | 0.969 ± 0.005 | 0.982 ± 0.002 | 0.982 ± 0.002 | 0.897 ± 0.018 | 0.984 ± 0.002 | 0.984 ± 0.002 | 0.940 ± 0.013 |
| Novelty + GPM 0.95 | 0.986 ± 0.002 | 0.986 ± 0.002 | 0.930 ± 0.010 | 0.983 ± 0.002 | 0.983 ± 0.002 | 0.845 ± 0.015 | 0.984 ± 0.002 | 0.984 ± 0.002 | 0.908 ± 0.015 |

**After task 3**

| chain | shared task 1 | shared earlier | shared current | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.738 ± 0.025 | 0.787 ± 0.016 | 0.989 ± 0.002 | 0.418 ± 0.035 | 0.561 ± 0.026 | 0.989 ± 0.002 | 0.944 ± 0.006 | 0.952 ± 0.005 | 0.989 ± 0.002 |
| Novelty | 0.838 ± 0.020 | 0.858 ± 0.013 | 0.961 ± 0.010 | 0.515 ± 0.030 | 0.644 ± 0.022 | 0.965 ± 0.011 | 0.965 ± 0.004 | 0.963 ± 0.004 | 0.965 ± 0.011 |
| Residual | 0.691 ± 0.025 | 0.748 ± 0.017 | 0.987 ± 0.002 | 0.441 ± 0.033 | 0.571 ± 0.023 | 0.986 ± 0.002 | 0.947 ± 0.005 | 0.949 ± 0.004 | 0.986 ± 0.002 |
| GPM 0.95 | 0.965 ± 0.005 | 0.957 ± 0.004 | 0.962 ± 0.004 | 0.979 ± 0.002 | 0.940 ± 0.008 | 0.836 ± 0.019 | 0.982 ± 0.002 | 0.961 ± 0.006 | 0.911 ± 0.014 |
| Novelty + GPM 0.95 | 0.981 ± 0.002 | 0.951 ± 0.005 | 0.903 ± 0.012 | 0.982 ± 0.002 | 0.917 ± 0.007 | 0.802 ± 0.016 | 0.984 ± 0.002 | 0.946 ± 0.007 | 0.893 ± 0.014 |

**After task 4**

| chain | shared task 1 | shared earlier | shared current | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.673 ± 0.023 | 0.767 ± 0.011 | 0.990 ± 0.001 | 0.397 ± 0.026 | 0.584 ± 0.014 | 0.988 ± 0.001 | 0.947 ± 0.006 | 0.959 ± 0.003 | 0.989 ± 0.001 |
| Novelty | 0.765 ± 0.021 | 0.829 ± 0.009 | 0.982 ± 0.002 | 0.465 ± 0.028 | 0.641 ± 0.016 | 0.980 ± 0.007 | 0.960 ± 0.005 | 0.959 ± 0.005 | 0.981 ± 0.007 |
| Residual | 0.632 ± 0.022 | 0.719 ± 0.012 | 0.989 ± 0.002 | 0.398 ± 0.023 | 0.574 ± 0.014 | 0.984 ± 0.002 | 0.943 ± 0.006 | 0.950 ± 0.004 | 0.985 ± 0.002 |
| GPM 0.95 | 0.949 ± 0.006 | 0.946 ± 0.003 | 0.951 ± 0.003 | 0.974 ± 0.003 | 0.907 ± 0.007 | 0.815 ± 0.017 | 0.981 ± 0.002 | 0.943 ± 0.006 | 0.905 ± 0.015 |
| Novelty + GPM 0.95 | 0.977 ± 0.003 | 0.930 ± 0.005 | 0.907 ± 0.009 | 0.980 ± 0.002 | 0.883 ± 0.007 | 0.753 ± 0.015 | 0.984 ± 0.002 | 0.929 ± 0.006 | 0.871 ± 0.015 |

**After task 5**

| chain | shared task 1 | shared earlier | shared current | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|---|---|---|
| Random | 0.638 ± 0.022 | 0.741 ± 0.012 | 0.988 ± 0.002 | 0.365 ± 0.026 | 0.564 ± 0.016 | 0.990 ± 0.002 | 0.948 ± 0.006 | 0.960 ± 0.002 | 0.990 ± 0.002 |
| Novelty | 0.723 ± 0.018 | 0.795 ± 0.010 | 0.969 ± 0.008 | 0.411 ± 0.031 | 0.617 ± 0.020 | 0.953 ± 0.013 | 0.955 ± 0.005 | 0.959 ± 0.004 | 0.954 ± 0.013 |
| Residual | 0.601 ± 0.027 | 0.701 ± 0.014 | 0.986 ± 0.003 | 0.374 ± 0.030 | 0.564 ± 0.017 | 0.987 ± 0.002 | 0.943 ± 0.007 | 0.953 ± 0.003 | 0.987 ± 0.002 |
| GPM 0.95 | 0.939 ± 0.007 | 0.935 ± 0.003 | 0.943 ± 0.006 | 0.965 ± 0.004 | 0.886 ± 0.006 | 0.729 ± 0.025 | 0.979 ± 0.003 | 0.934 ± 0.006 | 0.827 ± 0.020 |
| Novelty + GPM 0.95 | 0.973 ± 0.003 | 0.917 ± 0.004 | 0.897 ± 0.008 | 0.977 ± 0.002 | 0.855 ± 0.006 | 0.675 ± 0.017 | 0.983 ± 0.002 | 0.915 ± 0.006 | 0.791 ± 0.016 |

Shared head, current-task accuracy after each task: Random 0.986, 0.989, 0.990, 0.988; Novelty 0.970, 0.961, 0.982, 0.969; Residual 0.981, 0.987, 0.989, 0.986; GPM 0.95 0.969, 0.962, 0.951, 0.943; Novelty + GPM 0.95 0.930, 0.903, 0.907, 0.897.

**Average over the five tasks after task 5**

| chain | shared head | CIL | TIL | TIL − shared (better/worse/equal) |
|---|---|---|---|---|
| Random | 0.790 ± 0.009 | 0.649 ± 0.013 | 0.966 ± 0.002 | 0.176 ± 0.009 (30/0/0) |
| Novelty | 0.830 ± 0.008 | 0.684 ± 0.015 | 0.958 ± 0.004 | 0.128 ± 0.008 (30/0/0) |
| Residual | 0.758 ± 0.011 | 0.649 ± 0.014 | 0.960 ± 0.002 | 0.202 ± 0.011 (30/0/0) |
| GPM 0.95 | 0.936 ± 0.003 | 0.855 ± 0.007 | 0.912 ± 0.006 | -0.024 ± 0.005 (6/24/0) |
| Novelty + GPM 0.95 | 0.913 ± 0.004 | 0.819 ± 0.006 | 0.890 ± 0.006 | -0.023 ± 0.005 (7/23/0) |

## Average accuracy, final accuracy per task and forgetting

Mean ± SEM over the 30 sequences. Shared head: the same sequences with the five-output head, where there is one accuracy. In class mode the class-incremental accuracy of a task counts the outputs of all tasks seen at the time of the evaluation.

**Average accuracy after each stage** (after task t: mean over the t tasks learned so far)

| chain | accuracy | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.984 ± 0.002 | 0.778 ± 0.013 | 0.703 ± 0.018 | 0.685 ± 0.010 | 0.649 ± 0.013 |
| Random | TIL | 0.984 ± 0.002 | 0.972 ± 0.004 | 0.964 ± 0.003 | 0.966 ± 0.002 | 0.966 ± 0.002 |
| Random | shared head | 0.988 ± 0.002 | 0.917 ± 0.010 | 0.854 ± 0.010 | 0.823 ± 0.008 | 0.790 ± 0.009 |
| Novelty | CIL | 0.984 ± 0.002 | 0.833 ± 0.014 | 0.751 ± 0.015 | 0.725 ± 0.012 | 0.684 ± 0.015 |
| Novelty | TIL | 0.984 ± 0.002 | 0.971 ± 0.005 | 0.964 ± 0.005 | 0.965 ± 0.004 | 0.958 ± 0.004 |
| Novelty | shared head | 0.988 ± 0.002 | 0.948 ± 0.007 | 0.892 ± 0.010 | 0.867 ± 0.007 | 0.830 ± 0.008 |
| Residual | CIL | 0.984 ± 0.002 | 0.782 ± 0.013 | 0.710 ± 0.016 | 0.677 ± 0.010 | 0.649 ± 0.014 |
| Residual | TIL | 0.984 ± 0.002 | 0.969 ± 0.004 | 0.961 ± 0.003 | 0.959 ± 0.003 | 0.960 ± 0.002 |
| Residual | shared head | 0.988 ± 0.002 | 0.891 ± 0.012 | 0.827 ± 0.011 | 0.786 ± 0.009 | 0.758 ± 0.011 |
| GPM 0.95 | CIL | 0.984 ± 0.002 | 0.940 ± 0.009 | 0.905 ± 0.007 | 0.884 ± 0.007 | 0.855 ± 0.007 |
| GPM 0.95 | TIL | 0.984 ± 0.002 | 0.962 ± 0.006 | 0.944 ± 0.006 | 0.934 ± 0.006 | 0.912 ± 0.006 |
| GPM 0.95 | shared head | 0.988 ± 0.002 | 0.973 ± 0.003 | 0.959 ± 0.003 | 0.947 ± 0.002 | 0.936 ± 0.003 |
| Novelty + GPM 0.95 | CIL | 0.984 ± 0.002 | 0.914 ± 0.007 | 0.878 ± 0.007 | 0.850 ± 0.006 | 0.819 ± 0.006 |
| Novelty + GPM 0.95 | TIL | 0.984 ± 0.002 | 0.946 ± 0.007 | 0.928 ± 0.006 | 0.914 ± 0.006 | 0.890 ± 0.006 |
| Novelty + GPM 0.95 | shared head | 0.988 ± 0.002 | 0.958 ± 0.005 | 0.935 ± 0.005 | 0.924 ± 0.004 | 0.913 ± 0.004 |

**Final accuracy per task** (after task 5)

| chain | accuracy | task 1 | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.365 ± 0.026 | 0.568 ± 0.028 | 0.593 ± 0.031 | 0.730 ± 0.029 | 0.990 ± 0.002 |
| Random | TIL | 0.948 ± 0.006 | 0.952 ± 0.006 | 0.966 ± 0.005 | 0.975 ± 0.003 | 0.990 ± 0.002 |
| Random | shared head | 0.638 ± 0.022 | 0.735 ± 0.022 | 0.765 ± 0.018 | 0.824 ± 0.024 | 0.988 ± 0.002 |
| Novelty | CIL | 0.411 ± 0.031 | 0.633 ± 0.029 | 0.653 ± 0.030 | 0.770 ± 0.028 | 0.953 ± 0.013 |
| Novelty | TIL | 0.955 ± 0.005 | 0.956 ± 0.007 | 0.954 ± 0.010 | 0.971 ± 0.007 | 0.954 ± 0.013 |
| Novelty | shared head | 0.723 ± 0.018 | 0.786 ± 0.017 | 0.799 ± 0.016 | 0.870 ± 0.017 | 0.969 ± 0.008 |
| Residual | CIL | 0.374 ± 0.030 | 0.581 ± 0.025 | 0.589 ± 0.028 | 0.712 ± 0.031 | 0.987 ± 0.002 |
| Residual | TIL | 0.943 ± 0.007 | 0.948 ± 0.006 | 0.954 ± 0.006 | 0.966 ± 0.004 | 0.987 ± 0.002 |
| Residual | shared head | 0.601 ± 0.027 | 0.705 ± 0.026 | 0.710 ± 0.019 | 0.788 ± 0.024 | 0.986 ± 0.003 |
| GPM 0.95 | CIL | 0.965 ± 0.004 | 0.902 ± 0.016 | 0.851 ± 0.018 | 0.826 ± 0.017 | 0.729 ± 0.025 |
| GPM 0.95 | TIL | 0.979 ± 0.003 | 0.938 ± 0.013 | 0.909 ± 0.014 | 0.909 ± 0.015 | 0.827 ± 0.020 |
| GPM 0.95 | shared head | 0.939 ± 0.007 | 0.932 ± 0.007 | 0.935 ± 0.005 | 0.933 ± 0.005 | 0.943 ± 0.006 |
| Novelty + GPM 0.95 | CIL | 0.977 ± 0.002 | 0.860 ± 0.015 | 0.819 ± 0.016 | 0.764 ± 0.016 | 0.675 ± 0.017 |
| Novelty + GPM 0.95 | TIL | 0.983 ± 0.002 | 0.909 ± 0.015 | 0.895 ± 0.014 | 0.873 ± 0.015 | 0.791 ± 0.016 |
| Novelty + GPM 0.95 | shared head | 0.973 ± 0.003 | 0.907 ± 0.010 | 0.894 ± 0.010 | 0.894 ± 0.010 | 0.897 ± 0.008 |

**Average forgetting after task 5** (for each of tasks 1 to 4: accuracy right after it was learned minus accuracy after task 5; mean over those tasks)

| chain | CIL | TIL | shared head |
|---|---|---|---|
| Random | 0.422 ± 0.017 | 0.026 ± 0.002 | 0.248 ± 0.012 |
| Novelty | 0.357 ± 0.019 | 0.016 ± 0.002 | 0.181 ± 0.010 |
| Residual | 0.420 ± 0.017 | 0.031 ± 0.002 | 0.285 ± 0.014 |
| GPM 0.95 | -0.003 ± 0.001 | 0.001 ± 0.001 | 0.033 ± 0.002 |
| Novelty + GPM 0.95 | -0.009 ± 0.001 | -0.001 ± 0.000 | 0.016 ± 0.001 |

**Paired differences on the five-task average after task 5** (first chain minus second; mean ± SEM; sequences positive / negative / zero)

| comparison | CIL | TIL | shared head |
|---|---|---|---|
| Novelty − Random | 0.035 ± 0.010 (26/4/0) | -0.008 ± 0.004 (14/16/0) | 0.039 ± 0.007 (26/4/0) |
| Residual − Random | -0.001 ± 0.007 (17/13/0) | -0.007 ± 0.001 (5/25/0) | -0.032 ± 0.006 (2/28/0) |
| GPM 0.95 − Random | 0.205 ± 0.010 (30/0/0) | -0.054 ± 0.005 (0/30/0) | 0.146 ± 0.008 (30/0/0) |
| Novelty + GPM 0.95 − GPM 0.95 | -0.036 ± 0.005 (3/27/0) | -0.022 ± 0.005 (4/26/0) | -0.024 ± 0.003 (0/30/0) |

**Paired differences on the average forgetting** (same layout; negative = less forgetting)

| comparison | CIL | TIL | shared head |
|---|---|---|---|
| Novelty − Random | -0.065 ± 0.015 (3/27/0) | -0.010 ± 0.002 (4/26/0) | -0.067 ± 0.008 (3/27/0) |
| Residual − Random | -0.002 ± 0.008 (12/18/0) | 0.005 ± 0.002 (22/8/0) | 0.037 ± 0.007 (28/2/0) |
| GPM 0.95 − Random | -0.425 ± 0.017 (0/30/0) | -0.025 ± 0.002 (0/30/0) | -0.215 ± 0.011 (0/30/0) |
| Novelty + GPM 0.95 − GPM 0.95 | -0.006 ± 0.001 (5/25/0) | -0.002 ± 0.001 (10/20/0) | -0.017 ± 0.003 (4/26/0) |

