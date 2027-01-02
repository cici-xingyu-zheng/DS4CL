# ViT-Tiny 50-epoch Round 1 (Random vs GPM 0.95): 10 sequences (randseq_s0 .. randseq_s9)

## Task-1 model

Task-1 training rows of the two scripts (50 sequence-epochs: loss and four accuracies) are identical: all 2 chains start from the same task-1 model.

After task 1: class-incremental accuracy 0.942 ± 0.006, task-incremental 0.942 ± 0.006 (the same by construction with one task).

## Accuracy after each task

Mean ± SEM over the 10 sequences. Class-incremental (CIL): argmax over the outputs of all tasks seen so far. Task-incremental (TIL): argmax over the task's own five outputs. Earlier tasks: mean over all tasks learned before the current one.

**After task 2**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.180 ± 0.031 | 0.180 ± 0.031 | 0.952 ± 0.009 | 0.902 ± 0.008 | 0.902 ± 0.008 | 0.952 ± 0.009 |
| GPM 0.95 | 0.763 ± 0.035 | 0.763 ± 0.035 | 0.862 ± 0.029 | 0.911 ± 0.010 | 0.911 ± 0.010 | 0.871 ± 0.028 |

**After task 3**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.153 ± 0.033 | 0.241 ± 0.033 | 0.973 ± 0.003 | 0.846 ± 0.013 | 0.881 ± 0.011 | 0.973 ± 0.003 |
| GPM 0.95 | 0.631 ± 0.040 | 0.686 ± 0.032 | 0.759 ± 0.044 | 0.900 ± 0.003 | 0.873 ± 0.013 | 0.779 ± 0.043 |

**After task 4**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.088 ± 0.019 | 0.231 ± 0.018 | 0.966 ± 0.005 | 0.836 ± 0.009 | 0.881 ± 0.012 | 0.966 ± 0.005 |
| GPM 0.95 | 0.533 ± 0.042 | 0.594 ± 0.031 | 0.710 ± 0.054 | 0.884 ± 0.012 | 0.828 ± 0.016 | 0.741 ± 0.047 |

**After task 5**

| chain | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| Random | 0.068 ± 0.023 | 0.192 ± 0.020 | 0.969 ± 0.003 | 0.809 ± 0.013 | 0.874 ± 0.008 | 0.969 ± 0.004 |
| GPM 0.95 | 0.428 ± 0.054 | 0.482 ± 0.022 | 0.698 ± 0.038 | 0.877 ± 0.015 | 0.785 ± 0.009 | 0.729 ± 0.031 |

**Average over the five tasks after task 5**

| chain | CIL | TIL |
|---|---|---|
| Random | 0.347 ± 0.016 | 0.893 ± 0.006 |
| GPM 0.95 | 0.525 ± 0.014 | 0.774 ± 0.009 |

## Test loss after each task

MSE between the softmax over all 25 outputs and the one-hot target, mean over samples and outputs (so 1/5 of the shared-head scale for the same per-sample squared error).

**After task 2**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0527 ± 0.0024 | 0.0527 ± 0.0024 | 0.0031 ± 0.0006 |
| GPM 0.95 | 0.0144 ± 0.0020 | 0.0144 ± 0.0020 | 0.0079 ± 0.0015 |

**After task 3**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0547 ± 0.0026 | 0.0490 ± 0.0024 | 0.0016 ± 0.0002 |
| GPM 0.95 | 0.0213 ± 0.0022 | 0.0181 ± 0.0018 | 0.0132 ± 0.0023 |

**After task 4**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0585 ± 0.0014 | 0.0492 ± 0.0014 | 0.0021 ± 0.0003 |
| GPM 0.95 | 0.0261 ± 0.0022 | 0.0230 ± 0.0018 | 0.0163 ± 0.0030 |

**After task 5**

| chain | task 1 | earlier | current |
|---|---|---|---|
| Random | 0.0601 ± 0.0024 | 0.0522 ± 0.0015 | 0.0019 ± 0.0002 |
| GPM 0.95 | 0.0310 ± 0.0028 | 0.0281 ± 0.0012 | 0.0161 ± 0.0020 |

## Earlier-task test images predicted as a class of the task just learned

Fraction of the test images of earlier tasks whose class-incremental prediction (argmax over all seen outputs) is one of the five classes of the task just learned; 1 means every earlier-task image is assigned to the newest task. Mean ± SEM over sequences; 'earlier' is the mean over all earlier tasks.

**Task-1 images**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.819 ± 0.031 | 0.814 ± 0.037 | 0.845 ± 0.022 | 0.834 ± 0.043 |
| GPM 0.95 | 0.204 ± 0.039 | 0.254 ± 0.036 | 0.326 ± 0.044 | 0.423 ± 0.058 |

**All earlier tasks**

| chain | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|
| Random | 0.819 ± 0.031 | 0.738 ± 0.036 | 0.726 ± 0.024 | 0.749 ± 0.033 |
| GPM 0.95 | 0.204 ± 0.039 | 0.213 ± 0.032 | 0.293 ± 0.040 | 0.384 ± 0.039 |

**Earlier tasks after task 5: error and where it goes**

| chain | CIL error | predicted as newest task | error not to the newest task | TIL error | sequences with newest-task fraction > 0.9 |
|---|---|---|---|---|---|
| Random | 0.808 ± 0.020 | 0.749 ± 0.033 | 0.059 ± 0.017 | 0.126 ± 0.008 | 0/10 |
| GPM 0.95 | 0.518 ± 0.022 | 0.384 ± 0.039 | 0.135 ± 0.020 | 0.215 ± 0.009 | 0/10 |

**Task-1 images assigned to the newest task: range over sequences after task 5, and build-up over the epochs of a stage (mean over tasks 2 to 5 and sequences)**

| chain | lowest sequence | highest sequence | after epoch 1 | after epoch 5 | after epoch 15 |
|---|---|---|---|---|---|
| Random | 0.570 | 0.972 | 0.177 | 0.677 | 0.795 |
| GPM 0.95 | 0.056 | 0.636 | 0.004 | 0.008 | 0.050 |

**Task-1 CIL accuracy at the end of a stage and after the first epoch of the next** (mean over sequences)

| chain | end of task 2 → epoch 1 of task 3 | end of task 3 → epoch 1 of task 4 | end of task 4 → epoch 1 of task 5 |
|---|---|---|---|
| Random | 0.180 → 0.460 | 0.153 → 0.323 | 0.088 → 0.223 |
| GPM 0.95 | 0.763 → 0.764 | 0.631 → 0.632 | 0.533 → 0.536 |

## Learning of the current task

Over the 40 task runs of each chain (tasks 2 to 5, 10 sequences): number with current-task accuracy below 0.90 / below 0.80; training loss after the last epoch; accuracy of tasks 2 to 4 when just learned and after task 5; correlation of current-task TIL accuracy with the size of the smallest class in the training subset.

| chain | TIL < 0.90 / < 0.80 | CIL < 0.90 / < 0.80 | final training loss | CIL learned → end | TIL learned → end | r(smallest class, TIL) |
|---|---|---|---|---|---|---|
| Random | 0 / 0 | 0 / 0 | 0.0001 | 0.964 → 0.233 | 0.964 → 0.895 | 0.37 |
| GPM 0.95 | 31 / 22 | 33 / 22 | 0.0115 | 0.777 → 0.499 | 0.797 → 0.754 | -0.14 |

Current-task accuracy after each task (mean ± SEM):

| chain | kind | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|
| Random | CIL | 0.952 ± 0.009 | 0.973 ± 0.003 | 0.966 ± 0.005 | 0.969 ± 0.003 |
| Random | TIL | 0.952 ± 0.009 | 0.973 ± 0.003 | 0.966 ± 0.005 | 0.969 ± 0.004 |
| GPM 0.95 | CIL | 0.862 ± 0.029 | 0.759 ± 0.044 | 0.710 ± 0.054 | 0.698 ± 0.038 |
| GPM 0.95 | TIL | 0.871 ± 0.028 | 0.779 ± 0.043 | 0.741 ± 0.047 | 0.729 ± 0.031 |

## Paired comparisons

First chain minus second, paired over the 10 sequences: mean ± SEM and the number of sequences in which the difference is positive / negative / zero.

**GPM 0.95 − Random**

| after task | CIL task 1 | CIL earlier | CIL current | TIL task 1 | TIL earlier | TIL current |
|---|---|---|---|---|---|---|
| 2 | 0.583 ± 0.039 (10/0/0) | 0.583 ± 0.039 (10/0/0) | -0.090 ± 0.028 (0/10/0) | 0.009 ± 0.008 (6/4/0) | 0.009 ± 0.008 (6/4/0) | -0.081 ± 0.027 (0/10/0) |
| 3 | 0.477 ± 0.038 (10/0/0) | 0.445 ± 0.028 (10/0/0) | -0.215 ± 0.043 (0/10/0) | 0.055 ± 0.014 (8/2/0) | -0.008 ± 0.009 (3/7/0) | -0.194 ± 0.042 (0/10/0) |
| 4 | 0.445 ± 0.041 (10/0/0) | 0.363 ± 0.042 (10/0/0) | -0.255 ± 0.053 (0/10/0) | 0.048 ± 0.016 (8/2/0) | -0.053 ± 0.020 (3/7/0) | -0.225 ± 0.045 (0/10/0) |
| 5 | 0.360 ± 0.044 (10/0/0) | 0.290 ± 0.021 (10/0/0) | -0.271 ± 0.039 (0/10/0) | 0.068 ± 0.019 (8/2/0) | -0.089 ± 0.009 (0/10/0) | -0.240 ± 0.031 (0/10/0) |

Five-task average after task 5: CIL 0.178 ± 0.015 (10/0/0), TIL -0.119 ± 0.007 (0/10/0).

## Training subsets

Smallest class among the 1750 selected images (350 if balanced): mean over sequences, lowest in brackets.

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| Random | 338 (332) | 340 (336) | 340 (333) | 340 (332) |
| GPM 0.95 | 338 (332) | 340 (336) | 340 (333) | 340 (332) |

Share of the squared gradient norm of the projected weights left after projection (pooled over the steps of a stage, mean over sequences):

| chain | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|
| GPM 0.95 | 0.073 | 0.060 | 0.055 | 0.056 |

Stored rank / input dimension (mean over layers and sequences):

| chain | layers | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| GPM 0.95 | backbone linear layers | 0.56 | 0.60 | 0.62 | 0.62 | 0.63 |
| GPM 0.95 | readout | 0.41 | 0.61 | 0.71 | 0.75 | 0.78 |

## Average accuracy, final accuracy per task and forgetting

Mean ± SEM over the 10 sequences. In class mode the class-incremental accuracy of a task counts the outputs of all tasks seen at the time of the evaluation.

**Average accuracy after each stage** (after task t: mean over the t tasks learned so far)

| chain | accuracy | after task 1 | after task 2 | after task 3 | after task 4 | after task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.942 ± 0.006 | 0.566 ± 0.017 | 0.485 ± 0.022 | 0.414 ± 0.013 | 0.347 ± 0.016 |
| Random | TIL | 0.942 ± 0.006 | 0.927 ± 0.006 | 0.912 ± 0.007 | 0.902 ± 0.009 | 0.893 ± 0.006 |
| GPM 0.95 | CIL | 0.942 ± 0.006 | 0.812 ± 0.024 | 0.710 ± 0.021 | 0.623 ± 0.014 | 0.525 ± 0.014 |
| GPM 0.95 | TIL | 0.942 ± 0.006 | 0.891 ± 0.015 | 0.842 ± 0.018 | 0.806 ± 0.008 | 0.774 ± 0.009 |

**Final accuracy per task** (after task 5)

| chain | accuracy | task 1 | task 2 | task 3 | task 4 | task 5 |
|---|---|---|---|---|---|---|
| Random | CIL | 0.068 ± 0.023 | 0.191 ± 0.031 | 0.196 ± 0.031 | 0.312 ± 0.055 | 0.969 ± 0.003 |
| Random | TIL | 0.809 ± 0.013 | 0.866 ± 0.021 | 0.909 ± 0.012 | 0.911 ± 0.017 | 0.969 ± 0.004 |
| GPM 0.95 | CIL | 0.428 ± 0.054 | 0.568 ± 0.043 | 0.478 ± 0.048 | 0.453 ± 0.043 | 0.698 ± 0.038 |
| GPM 0.95 | TIL | 0.877 ± 0.015 | 0.821 ± 0.025 | 0.745 ± 0.039 | 0.697 ± 0.041 | 0.729 ± 0.031 |

**Average forgetting after task 5** (for each of tasks 1 to 4: accuracy right after it was learned minus accuracy after task 5; mean over those tasks)

| chain | CIL | TIL |
|---|---|---|
| Random | 0.767 ± 0.019 | 0.085 ± 0.008 |
| GPM 0.95 | 0.337 ± 0.021 | 0.048 ± 0.007 |

**Paired differences on the five-task average after task 5** (first chain minus second; mean ± SEM; sequences positive / negative / zero)

| comparison | CIL | TIL |
|---|---|---|
| GPM 0.95 − Random | 0.178 ± 0.015 (10/0/0) | -0.119 ± 0.007 (0/10/0) |

**Paired differences on the average forgetting** (same layout; negative = less forgetting)

| comparison | CIL | TIL |
|---|---|---|
| GPM 0.95 − Random | -0.430 ± 0.024 (0/10/0) | -0.036 ± 0.008 (0/10/0) |

