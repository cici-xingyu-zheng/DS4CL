"""
Data module: CIFAR-100 loading and random task-pair construction.

A task is a set of CIFAR-100 fine classes; a task pair is two disjoint tasks
with the same number of classes that share one linear head (TaskPair).
"""

from typing import Dict, List, Tuple
from dataclasses import dataclass, field

import numpy as np
import torch
from torchvision import datasets, transforms


# ===============================================================
# CIFAR-100 fine classes
# ===============================================================

# Official CIFAR-100 superclass structure.
# Each superclass contains exactly 5 fine classes.
SUPERCLASS_TO_FINE: Dict[str, List[str]] = {
    "aquatic_mammals":                ["beaver", "dolphin", "otter", "seal", "whale"],
    "fish":                           ["aquarium_fish", "flatfish", "ray", "shark", "trout"],
    "flowers":                        ["orchid", "poppy", "rose", "sunflower", "tulip"],
    "food_containers":                ["bottle", "bowl", "can", "cup", "plate"],
    "fruit_and_vegetables":           ["apple", "mushroom", "orange", "pear", "sweet_pepper"],
    "household_electrical_devices":   ["clock", "keyboard", "lamp", "telephone", "television"],
    "household_furniture":            ["bed", "chair", "couch", "table", "wardrobe"],
    "insects":                        ["bee", "beetle", "butterfly", "caterpillar", "cockroach"],
    "large_carnivores":               ["bear", "leopard", "lion", "tiger", "wolf"],
    "large_man-made_outdoor_things":  ["bridge", "castle", "house", "road", "skyscraper"],
    "large_natural_outdoor_scenes":   ["cloud", "forest", "mountain", "plain", "sea"],
    "large_omnivores_and_herbivores": ["camel", "cattle", "chimpanzee", "elephant", "kangaroo"],
    "medium_mammals":                 ["fox", "porcupine", "possum", "raccoon", "skunk"],
    "non-insect_invertebrates":       ["crab", "lobster", "snail", "spider", "worm"],
    "people":                         ["baby", "boy", "girl", "man", "woman"],
    "reptiles":                       ["crocodile", "dinosaur", "lizard", "snake", "turtle"],
    "small_mammals":                  ["hamster", "mouse", "rabbit", "shrew", "squirrel"],
    "trees":                          ["maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree"],
    "vehicles_1":                     ["bicycle", "bus", "motorcycle", "pickup_truck", "train"],
    "vehicles_2":                     ["lawn_mower", "rocket", "streetcar", "tank", "tractor"],
}

# Alphabetical list of all 100 fine classes (matches CIFAR-100's internal ordering)
ALL_FINE_CLASSES = sorted(
    [c for classes in SUPERCLASS_TO_FINE.values() for c in classes]
)

# Build reverse mapping: fine class name -> CIFAR-100 label index
FINE_CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(ALL_FINE_CLASSES)}

# ===============================================================
# Task split definition
# ===============================================================

@dataclass
class TaskSplit:
    """A single task's data specification."""
    name: str
    fine_classes: List[str]           # Fine class names in this task
    cifar_indices: List[int] = field(default_factory=list)  # Global CIFAR-100 label indices
    local_labels: Dict[int, int] = field(default_factory=dict)  # cifar_idx -> local neuron idx
    
    def __post_init__(self):
        self.cifar_indices = [FINE_CLASS_TO_IDX[c] for c in self.fine_classes]
        # Default: local labels are 0, 1, ..., n_classes-1 in order
        if not self.local_labels:
            self.local_labels = {idx: i for i, idx in enumerate(sorted(self.cifar_indices))}
    
    @property
    def n_classes(self) -> int:
        return len(self.fine_classes)


@dataclass
class TaskPair:
    """A pair of tasks sharing one linear head.

    Both tasks have the same number of classes and share the same output
    neurons: task-1 class i and task-2 class i both map to row i (in sorted
    CIFAR-100 label order within each task).
    """
    name: str
    task1: TaskSplit
    task2: TaskSplit
    n_output_neurons: int = 0

    def __post_init__(self):
        assert self.task1.n_classes == self.task2.n_classes, \
            "a shared head requires an equal number of classes per task"
        self.n_output_neurons = self.task1.n_classes


# ===============================================================
# Random task pairs
# ===============================================================

def generate_random_pairs(
    n_pairs: int = 50,
    classes_per_task: int = 5,
    seed: int = 0,
) -> List[TaskPair]:
    """Generate random task pairs by sampling arbitrary fine classes.

    Each task gets `classes_per_task` fine classes sampled uniformly
    (ignoring superclass boundaries), with no overlap between tasks. The two
    tasks share one `classes_per_task`-neuron head (see TaskPair).

    Args:
        n_pairs: Number of random pairs to generate.
        classes_per_task: Fine classes per task (default 5).
        seed: Base random seed.

    Returns:
        List of TaskPair objects, named 'randpair_s{i}'.
    """
    rng = np.random.RandomState(seed)
    pairs = []
    for i in range(n_pairs):
        # Sample 2 * classes_per_task distinct fine classes
        selected = rng.choice(
            ALL_FINE_CLASSES, size=2 * classes_per_task, replace=False
        )
        t1_classes = list(selected[:classes_per_task])
        t2_classes = list(selected[classes_per_task:])

        task1 = TaskSplit(name=f"randpair_s{i}_task1", fine_classes=t1_classes)
        task2 = TaskSplit(name=f"randpair_s{i}_task2", fine_classes=t2_classes)

        pairs.append(TaskPair(name=f"randpair_s{i}", task1=task1, task2=task2))
    return pairs


def subsample_per_class(labels: torch.Tensor, n_per_class: int, seed: int = 0) -> torch.Tensor:
    """Indices of `n_per_class` samples of every class in `labels`, drawn
    without replacement by one generator with a fixed seed (classes visited in
    increasing label order). Returned sorted, so the kept samples stay in
    their original order."""
    rng = np.random.RandomState(seed)
    keep = []
    for c in torch.unique(labels).tolist():
        idx = torch.where(labels == c)[0].numpy()
        assert len(idx) >= n_per_class, f"class {c} has {len(idx)} samples, fewer than {n_per_class}"
        keep.append(rng.choice(idx, size=n_per_class, replace=False))
    return torch.from_numpy(np.sort(np.concatenate(keep)))


# ===============================================================
# Data loading
# ===============================================================

def load_cifar100(data_dir: str = "./data") -> Tuple[datasets.CIFAR100, datasets.CIFAR100]:
    """Load CIFAR-100 train and test sets, resized to 224 x 224 for ViT-B/16.

    Images are normalised with the ImageNet mean / std. (The timm
    augreg2_in21k_ft_in1k weights were trained with mean = std = 0.5; the
    committed features were extracted with the normalisation below.)
    """
    import os
    os.makedirs(data_dir, exist_ok=True)

    transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])
    
    trainset = datasets.CIFAR100(
        root=data_dir, train=True, download=True, transform=transform
    )
    testset = datasets.CIFAR100(
        root=data_dir, train=False, download=True, transform=transform
    )
    
    return trainset, testset


def get_task_data(
    features: torch.Tensor,    # [N, D] precomputed backbone features
    labels: torch.Tensor,      # [N] CIFAR-100 label indices
    task: TaskSplit,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract features and local labels for a specific task.
    
    Returns:
        X:            [n_task, D] feature matrix
        y_local:      [n_task] local label indices (0..C-1)
        y_onehot:     [n_task, C] one-hot targets (for MSE)
    """
    # Find samples belonging to this task's classes
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for cifar_idx in task.cifar_indices:
        mask |= (labels == cifar_idx)
    
    X = features[mask]           # [n_task, D]
    y_cifar = labels[mask]       # [n_task] in CIFAR-100 label space
    
    # Map to local labels
    y_local = torch.zeros(len(y_cifar), dtype=torch.long)
    for cifar_idx, local_idx in task.local_labels.items():
        y_local[y_cifar == cifar_idx] = local_idx
    
    # One-hot encode for MSE loss (matching the theory's formulation)
    n_outputs = max(task.local_labels.values()) + 1
    y_onehot = torch.zeros(len(y_local), n_outputs)
    y_onehot.scatter_(1, y_local.unsqueeze(1), 1.0)
    
    return X, y_local, y_onehot


def get_full_head_targets(
    features: torch.Tensor,
    labels: torch.Tensor,
    task: TaskSplit,
    n_output_neurons: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Get features and targets sized for the full shared head.
    
    Returns:
        X:        [n_task, D]
        y_onehot: [n_task, n_output_neurons]  (zeros on non-task neurons)
    """
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for cifar_idx in task.cifar_indices:
        mask |= (labels == cifar_idx)
    
    X = features[mask]
    y_cifar = labels[mask]
    
    y_onehot = torch.zeros(len(y_cifar), n_output_neurons)
    for cifar_idx, local_idx in task.local_labels.items():
        rows = (y_cifar == cifar_idx)
        y_onehot[rows, local_idx] = 1.0
    
    return X, y_onehot
