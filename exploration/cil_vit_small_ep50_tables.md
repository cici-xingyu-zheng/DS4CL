# ViT-Small 50-epoch Round 1 (Random vs GPM 0.95): 10 sequences (randseq_s0 .. randseq_s9)

## Task-1 model

Task-1 training rows of the two scripts (50 sequence-epochs: loss and four accuracies) are identical: all 2 chains start from the same task-1 model.

After task 1: class-incremental accuracy 0.972 ± 0.003, task-incremental 0.972 ± 0.003 (the same by construction with one task).

## Accuracy after each task

Mean ± SEM over the 10 sequences. Class-incremental (CIL): argmax over the outputs of all tasks seen so far. Task-incremental (TIL): argmax over the task's own five outputs. Earlier tasks: mean over all tasks learned before the current one.

**After task 2**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.333 ± 0.035 | 0.333 ± 0.035 | 0.964 ± 0.010 | 0.963 ± 0.004 | 0.963 ± 0.004 | 0.964 ± 0.010 |
| GPM 0.95 | 0.952 ± 0.005 | 0.952 ± 0.005 | 0.918 ± 0.019 | 0.965 ± 0.004 | 0.965 ± 0.004 | 0.946 ± 0.011 |

**After task 3**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.237 ± 0.018 | 0.377 ± 0.024 | 0.989 ± 0.002 | 0.961 ± 0.004 | 0.957 ± 0.006 | 0.989 ± 0.002 |
| GPM 0.95 | 0.930 ± 0.005 | 0.919 ± 0.011 | 0.890 ± 0.014 | 0.959 ± 0.004 | 0.952 ± 0.007 | 0.948 ± 0.006 |

**After task 4**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.176 ± 0.031 | 0.363 ± 0.028 | 0.982 ± 0.003 | 0.965 ± 0.004 | 0.964 ± 0.005 | 0.982 ± 0.003 |
| GPM 0.95 | 0.898 ± 0.010 | 0.894 ± 0.007 | 0.751 ± 0.032 | 0.952 ± 0.004 | 0.947 ± 0.005 | 0.827 ± 0.034 |

**After task 5**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.154 ± 0.031 | 0.333 ± 0.019 | 0.984 ± 0.004 | 0.962 ± 0.005 | 0.963 ± 0.003 | 0.984 ± 0.004 |
| GPM 0.95 | 0.878 ± 0.018 | 0.844 ± 0.013 | 0.744 ± 0.049 | 0.952 ± 0.003 | 0.917 ± 0.010 | 0.822 ± 0.045 |

**Average over the five tasks after task 5**

| chain | CIL | TIL |
|---|---|---|
| Random | 0.463 ± 0.015 | 0.968 ± 0.003 |
| GPM 0.95 | 0.824 ± 0.012 | 0.898 ± 0.012 |

## Test loss after each task

MSE between the softmax over all 25 outputs and the one-hot target, mean over samples and outputs (so 1/5 of the shared-head scale for the same per-sample squared error).

**After task 2**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0395 ± 0.0023 | 0.0395 ± 0.0023 | 0.0021 ± 0.0006 |
| GPM 0.95 | 0.0031 ± 0.0003 | 0.0031 ± 0.0003 | 0.0047 ± 0.0010 |

**After task 3**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0452 ± 0.0014 | 0.0371 ± 0.0014 | 0.0007 ± 0.0001 |
| GPM 0.95 | 0.0043 ± 0.0003 | 0.0048 ± 0.0005 | 0.0062 ± 0.0008 |

**After task 4**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0490 ± 0.0021 | 0.0383 ± 0.0019 | 0.0010 ± 0.0002 |
| GPM 0.95 | 0.0060 ± 0.0006 | 0.0061 ± 0.0004 | 0.0132 ± 0.0016 |

**After task 5**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0490 ± 0.0026 | 0.0394 ± 0.0016 | 0.0010 ± 0.0002 |
| GPM 0.95 | 0.0070 ± 0.0009 | 0.0087 ± 0.0007 | 0.0140 ± 0.0026 |

## Earlier-task test images predicted as a class of the task just learned

Fraction of the test images of earlier tasks whose class-incremental prediction (argmax over all seen outputs) is one of the five classes of the task just learned; 1 means every earlier-task image is assigned to the newest task. Mean ± SEM over sequences; 'earlier' is the mean over all earlier tasks.

**Task-1 images**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.666 ± 0.035 | 0.738 ± 0.017 | 0.765 ± 0.040 | 0.765 ± 0.045 |
| GPM 0.95 | 0.022 ± 0.004 | 0.019 ± 0.002 | 0.031 ± 0.007 | 0.035 ± 0.012 |

**All earlier tasks**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.666 ± 0.035 | 0.608 ± 0.027 | 0.602 ± 0.035 | 0.617 ± 0.027 |
| GPM 0.95 | 0.022 ± 0.004 | 0.020 ± 0.002 | 0.024 ± 0.003 | 0.037 ± 0.009 |

**Earlier tasks after task 5: error and where it goes**

| chain | CIL error | predicted as newest task | error not to the newest task | TIL error | sequences with newest-task fraction > 0.9 |
|---|---|---|---|---|---|
| Random | 0.667 ± 0.019 | 0.617 ± 0.027 | 0.050 ± 0.012 | 0.037 ± 0.003 | 0/10 |
| GPM 0.95 | 0.156 ± 0.013 | 0.037 ± 0.009 | 0.120 ± 0.007 | 0.083 ± 0.010 | 0/10 |

**Task-1 images assigned to the newest task: range over sequences after task 5, and build-up over the epochs of a stage (mean over tasks 2 to 5 and sequences)**

| chain | lowest sequence | highest sequence | after epoch 1 | after epoch 5 | after epoch 15 |
|---|---|---|---|---|---|
| Random | 0.510 | 0.926 | 0.052 | 0.577 | 0.682 |
| GPM 0.95 | 0.012 | 0.138 | 0.001 | 0.001 | 0.003 |

**Task-1 CIL accuracy at the end of a stage and after the first epoch of the next** (mean over sequences)

| chain | end of task 2 → epoch 1 of task 3 | end of task 3 → epoch 1 of task 4 | end of task 4 → epoch 1 of task 5 |
|---|---|---|---|
| Random | 0.333 → 0.686 | 0.237 → 0.528 | 0.176 → 0.387 |
| GPM 0.95 | 0.952 → 0.951 | 0.930 → 0.929 | 0.898 → 0.898 |

## Learning of the current task

Over the 40 task runs of each chain (tasks 2 to 5, 10 sequences): number with current-task accuracy below 0.90 / below 0.80; training loss after the last epoch; accuracy of tasks 2 to 4 when just learned and after task 5; correlation of current-task TIL accuracy with the size of the smallest class in the training subset.

| chain | TIL < 0.90 / < 0.80 | CIL < 0.90 / < 0.80 | final training loss | CIL learned → end | TIL learned → end | r(smallest class, TIL) |
|---|---|---|---|---|---|---|
| Random | 1 / 0 | 1 / 0 | 0.0001 | 0.978 → 0.393 | 0.978 → 0.964 | 0.21 |
| GPM 0.95 | 14 / 7 | 25 / 14 | 0.0080 | 0.853 → 0.832 | 0.907 → 0.905 | -0.18 |

Current-task accuracy after each task (mean ± SEM):

| chain | kind | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|
| Random | CIL | 0.964 ± 0.010 | 0.989 ± 0.002 | 0.982 ± 0.003 | 0.984 ± 0.004 |
| Random | TIL | 0.964 ± 0.010 | 0.989 ± 0.002 | 0.982 ± 0.003 | 0.984 ± 0.004 |
| GPM 0.95 | CIL | 0.918 ± 0.019 | 0.890 ± 0.014 | 0.751 ± 0.032 | 0.744 ± 0.049 |
| GPM 0.95 | TIL | 0.946 ± 0.011 | 0.948 ± 0.006 | 0.827 ± 0.034 | 0.822 ± 0.045 |

## Paired comparisons

First chain minus second, paired over the 10 sequences: mean ± SEM and the number of sequences in which the difference is positive / negative / zero.

**GPM 0.95 − Random**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.618 ± 0.034 (10/0/0) | 0.618 ± 0.034 (10/0/0) | -0.046 ± 0.013 (0/10/0) | 0.002 ± 0.003 (5/4/1) | 0.002 ± 0.003 (5/4/1) | -0.018 ± 0.005 (0/10/0) |
| 3 | 0.693 ± 0.018 (10/0/0) | 0.542 ± 0.024 (10/0/0) | -0.099 ± 0.013 (0/10/0) | -0.002 ± 0.004 (4/6/0) | -0.005 ± 0.004 (5/4/1) | -0.040 ± 0.005 (0/10/0) |
| 4 | 0.722 ± 0.028 (10/0/0) | 0.530 ± 0.027 (10/0/0) | -0.231 ± 0.033 (0/10/0) | -0.013 ± 0.003 (1/9/0) | -0.017 ± 0.003 (0/10/0) | -0.155 ± 0.036 (0/10/0) |
| 5 | 0.724 ± 0.026 (10/0/0) | 0.511 ± 0.022 (10/0/0) | -0.240 ± 0.047 (0/10/0) | -0.011 ± 0.005 (2/8/0) | -0.047 ± 0.010 (0/10/0) | -0.162 ± 0.042 (0/10/0) |

Five-task average after task 5: CIL 0.360 ± 0.014 (10/0/0), TIL -0.070 ± 0.010 (0/10/0).

## Training subsets

Smallest class among the 1750 selected images (350 if balanced): mean over sequences, lowest in brackets.

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| Random | 338 (332) | 340 (336) | 340 (333) | 340 (332) |
| GPM 0.95 | 338 (332) | 340 (336) | 340 (333) | 340 (332) |

Share of the squared gradient norm of the projected weights left after projection (pooled over the steps of a stage, mean over sequences):

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| GPM 0.95 | 0.076 | 0.053 | 0.044 | 0.043 |

Stored rank / input dimension (mean over layers and sequences):

| chain | layers | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| GPM 0.95 | backbone linear layers | 0.49 | 0.54 | 0.56 | 0.57 | 0.57 |
| GPM 0.95 | readout | 0.28 | 0.47 | 0.59 | 0.65 | 0.68 |

## Average accuracy, final accuracy per task and forgetting

Mean ± SEM over the 10 sequences. In class mode the class-incremental accuracy of a task counts the outputs of all tasks seen at the time of the evaluation.

**Average accuracy after each stage** (after task t: mean over the t tasks learned so far)

| chain | accuracy | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.972 ± 0.003 | 0.649 ± 0.021 | 0.581 ± 0.016 | 0.518 ± 0.021 | 0.463 ± 0.015 |
| Random | TIL | 0.972 ± 0.003 | 0.963 ± 0.006 | 0.967 ± 0.004 | 0.968 ± 0.004 | 0.968 ± 0.003 |
| GPM 0.95 | CIL | 0.972 ± 0.003 | 0.935 ± 0.011 | 0.909 ± 0.007 | 0.858 ± 0.012 | 0.824 ± 0.012 |
| GPM 0.95 | TIL | 0.972 ± 0.003 | 0.956 ± 0.007 | 0.951 ± 0.005 | 0.917 ± 0.011 | 0.898 ± 0.012 |

**Final accuracy per task** (after task 5)

| chain | accuracy | task 1 | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.154 ± 0.031 | 0.351 ± 0.039 | 0.323 ± 0.044 | 0.505 ± 0.054 | 0.984 ± 0.004 |
| Random | TIL | 0.962 ± 0.005 | 0.946 ± 0.011 | 0.973 ± 0.004 | 0.971 ± 0.004 | 0.984 ± 0.004 |
| GPM 0.95 | CIL | 0.878 ± 0.018 | 0.895 ± 0.018 | 0.867 ± 0.014 | 0.734 ± 0.029 | 0.744 ± 0.049 |
| GPM 0.95 | TIL | 0.952 ± 0.003 | 0.940 ± 0.012 | 0.946 ± 0.005 | 0.828 ± 0.034 | 0.822 ± 0.045 |

**Average forgetting after task 5** (for each of tasks 1 to 4: accuracy right after it was learned minus accuracy after task 5; mean over those tasks)

| chain | CIL | TIL |
|---|---|---|
| Random | 0.644 ± 0.019 | 0.013 ± 0.003 |
| GPM 0.95 | 0.039 ± 0.005 | 0.007 ± 0.001 |

**Paired differences on the five-task average after task 5** (first chain minus second; mean ± SEM; sequences positive / negative / zero)

| comparison | CIL | TIL |
|---|---|---|
| GPM 0.95 − Random | 0.360 ± 0.014 (10/0/0) | -0.070 ± 0.010 (0/10/0) |

**Paired differences on the average forgetting** (same layout; negative = less forgetting)

| comparison | CIL | TIL |
|---|---|---|
| GPM 0.95 − Random | -0.604 ± 0.020 (0/10/0) | -0.007 ± 0.002 (2/8/0) |

