"""
Data module: CIFAR-100 loading, superclass structure, task split creation.

Handles three readout configurations:
  - "disjoint":        Tasks have non-overlapping classes, separate output neurons
  - "partial_overlap":  Tasks share some classes, partially overlapping heads
  - "full_overlap":     Tasks share all classes, same head, different data subsets

Each configuration shapes rho_b differently while rho_a is controlled by superclass choice.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

import numpy as np
import torch
from torchvision import datasets, transforms


# ===============================================================
# CIFAR-100 superclass -> fine class mapping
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
IDX_TO_FINE_CLASS: Dict[int, str] = {i: name for i, name in enumerate(ALL_FINE_CLASSES)}

# Also: fine class name -> superclass name
FINE_TO_SUPERCLASS: Dict[str, str] = {}
for sc, fines in SUPERCLASS_TO_FINE.items():
    for f in fines:
        FINE_TO_SUPERCLASS[f] = sc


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
    """A pair of tasks for continual learning, with readout configuration."""
    name: str
    task1: TaskSplit
    task2: TaskSplit
    readout_config: str       # "disjoint", "partial_overlap", "full_overlap"
    n_output_neurons: int = 0 # Total output head dimension
    
    def __post_init__(self):
        if self.readout_config == "disjoint":
            # Task 1: neurons 0..C1-1, Task 2: neurons C1..C1+C2-1
            self.n_output_neurons = self.task1.n_classes + self.task2.n_classes
            # Task 2 labels are offset by Task 1's count
            self.task2.local_labels = {
                idx: i + self.task1.n_classes
                for i, idx in enumerate(sorted(self.task2.cifar_indices))
            }
        elif self.readout_config == "partial_overlap":
            # Shared classes use the same neuron; unique classes get separate neurons
            shared = set(self.task1.cifar_indices) & set(self.task2.cifar_indices)
            all_classes = sorted(set(self.task1.cifar_indices) | set(self.task2.cifar_indices))
            global_map = {idx: i for i, idx in enumerate(all_classes)}
            self.task1.local_labels = {idx: global_map[idx] for idx in self.task1.cifar_indices}
            self.task2.local_labels = {idx: global_map[idx] for idx in self.task2.cifar_indices}
            self.n_output_neurons = len(all_classes)
        elif self.readout_config == "full_overlap":
            # Both tasks use the same classes and same neurons
            assert set(self.task1.cifar_indices) == set(self.task2.cifar_indices), \
                "full_overlap requires identical class sets"
            self.n_output_neurons = self.task1.n_classes
            # Both use same local_labels
            shared_map = {idx: i for i, idx in enumerate(sorted(self.task1.cifar_indices))}
            self.task1.local_labels = shared_map
            self.task2.local_labels = shared_map
        elif self.readout_config == "single_head":
            # Both tasks share the SAME neurons: task1 class i -> row i,
            # task2 class i -> row i.  Pure erasure forgetting (no readout
            # corruption channel).  Requires equal class counts.
            assert self.task1.n_classes == self.task2.n_classes, \
                "single_head requires equal number of classes per task"
            self.n_output_neurons = self.task1.n_classes
            # Task 2 maps to rows 0..C-1 (same as task 1's default mapping)
            self.task2.local_labels = {
                idx: i
                for i, idx in enumerate(sorted(self.task2.cifar_indices))
            }
        elif self.readout_config == "label_permuted":
            # Both tasks use the same classes, shared 10-neuron head.
            # Task 1: standard sorted mapping. Task 2: permuted mapping.
            # local_labels are set by make_label_permuted_pair before construction.
            assert set(self.task1.cifar_indices) == set(self.task2.cifar_indices), \
                "label_permuted requires identical class sets"
            self.n_output_neurons = self.task1.n_classes
        else:
            raise ValueError(f"Unknown readout_config: {self.readout_config}")


# ===============================================================
# Task pair construction helpers
# ===============================================================

def make_task_pair_from_superclasses(
    name: str,
    task1_superclasses: List[str],
    task2_superclasses: List[str],
    readout_config: str = "disjoint",
    n_shared_classes: int = 0,
) -> TaskPair:
    """Create a TaskPair from superclass names.
    
    For "disjoint" and "partial_overlap": task1/task2 superclasses should not overlap.
    For "full_overlap": use the same superclasses for both and split data (handled elsewhere).
    """
    t1_classes = []
    for sc in task1_superclasses:
        t1_classes.extend(SUPERCLASS_TO_FINE[sc])
    
    t2_classes = []
    for sc in task2_superclasses:
        t2_classes.extend(SUPERCLASS_TO_FINE[sc])
    
    if readout_config == "partial_overlap" and n_shared_classes > 0:
        # Move some classes from task2-unique to shared
        # Take the first n_shared_classes from task1 and add them to task2
        shared = t1_classes[:n_shared_classes]
        t2_unique = [c for c in t2_classes if c not in shared]
        t2_classes = shared + t2_unique[:len(t2_classes) - n_shared_classes]
    
    task1 = TaskSplit(name=f"{name}_task1", fine_classes=t1_classes)
    task2 = TaskSplit(name=f"{name}_task2", fine_classes=t2_classes)
    
    return TaskPair(
        name=name,
        task1=task1,
        task2=task2,
        readout_config=readout_config,
    )


def make_random_task_pair(
    seed: int,
    classes_per_task: int = 10,
    readout_config: str = "disjoint",
) -> TaskPair:
    """Create a random task pair by sampling superclasses."""
    rng = np.random.RandomState(seed)
    all_superclasses = list(SUPERCLASS_TO_FINE.keys())

    # Each superclass gives 5 classes; we need classes_per_task / 5 superclasses per task
    sc_per_task = classes_per_task // 5
    assert sc_per_task * 5 == classes_per_task, \
        f"classes_per_task ({classes_per_task}) must be divisible by 5"

    selected = rng.choice(all_superclasses, size=2 * sc_per_task, replace=False)
    t1_sc = list(selected[:sc_per_task])
    t2_sc = list(selected[sc_per_task:])

    return make_task_pair_from_superclasses(
        name=f"random_s{seed}",
        task1_superclasses=t1_sc,
        task2_superclasses=t2_sc,
        readout_config=readout_config,
    )


# ===============================================================
# Systematic pair generation (1 superclass = 1 task)
# ===============================================================

ALL_SUPERCLASSES = sorted(SUPERCLASS_TO_FINE.keys())


def generate_all_superclass_pairs() -> List[TaskPair]:
    """Generate all 380 ordered pairs from 20 CIFAR-100 superclasses.

    Each task is a single superclass (5 fine classes). All pairs use
    readout_config='disjoint' with a 10-neuron head (5 per task).

    Returns:
        List of 380 TaskPair objects, named '{sc1}__vs__{sc2}'.
    """
    from itertools import permutations
    pairs = []
    for sc1, sc2 in permutations(ALL_SUPERCLASSES, 2):
        name = f"{sc1}__vs__{sc2}"
        pair = make_task_pair_from_superclasses(
            name=name,
            task1_superclasses=[sc1],
            task2_superclasses=[sc2],
            readout_config="disjoint",
        )
        pairs.append(pair)
    return pairs


def generate_random_pairs(
    n_pairs: int = 50,
    classes_per_task: int = 5,
    seed: int = 0,
) -> List[TaskPair]:
    """Generate random task pairs by sampling arbitrary fine classes.

    Each task gets `classes_per_task` fine classes sampled uniformly
    (ignoring superclass boundaries), with no overlap between tasks.
    Serves as a baseline to compare against structured superclass pairs.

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

        pair = TaskPair(
            name=f"randpair_s{i}",
            task1=task1,
            task2=task2,
            readout_config="disjoint",
        )
        pairs.append(pair)
    return pairs


# ===============================================================
# Data loading
# ===============================================================

def load_cifar100(data_dir: str = "./data") -> Tuple[datasets.CIFAR100, datasets.CIFAR100]:
    """Load CIFAR-100 train and test sets with standard preprocessing for DINO ViT."""
    import os
    os.makedirs(data_dir, exist_ok=True)

    # DINO ViT-B/16 expects ImageNet-normalized 224x224 images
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


# ===============================================================
# Label-permuted task pairs (regime transition experiment)

# ===============================================================

def _random_derangement(n: int, rng: np.random.RandomState) -> List[int]:
    """Generate a random derangement (permutation with no fixed points) of range(n).

    Uses rejection sampling -- expected ~e attempts for small n.
    """
    if n < 2:
        raise ValueError("Derangement requires n >= 2")
    while True:
        perm = list(range(n))
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm


def make_label_permuted_pair_from_indices(
    cifar_indices: List[int],
    pair_name: str,
    permutation_fraction: float = 0.0,
    seed: int = 0,
) -> TaskPair:
    """Like make_label_permuted_pair but takes raw CIFAR-100 class indices.

    Useful for random-class task pairs where classes are not drawn from
    superclass boundaries.
    """
    rng = np.random.RandomState(seed)
    cifar_indices = sorted(cifar_indices)
    n_classes = len(cifar_indices)

    # Resolve fine class names from indices
    fine_classes = [IDX_TO_FINE_CLASS[i] for i in cifar_indices]

    task1_local = {idx: i for i, idx in enumerate(cifar_indices)}

    n_to_permute = round(permutation_fraction * n_classes)
    if n_to_permute < 2:
        task2_local = dict(task1_local)
    else:
        task2_local = dict(task1_local)
        permute_positions = rng.choice(n_classes, size=n_to_permute, replace=False)
        permute_positions = sorted(permute_positions)
        permute_cifar = [cifar_indices[p] for p in permute_positions]
        permute_neurons = [task1_local[idx] for idx in permute_cifar]
        deranged = _random_derangement(n_to_permute, rng)
        new_neurons = [permute_neurons[deranged[i]] for i in range(n_to_permute)]
        for idx, new_neuron in zip(permute_cifar, new_neurons):
            task2_local[idx] = new_neuron

    task1 = TaskSplit(name="task1", fine_classes=fine_classes)
    task1.local_labels = task1_local
    task2 = TaskSplit(name="task2", fine_classes=fine_classes)
    task2.local_labels = task2_local

    return TaskPair(
        name=f"{pair_name}__perm{permutation_fraction:.1f}__s{seed}",
        task1=task1, task2=task2,
        readout_config="label_permuted",
    )


def make_label_permuted_pair(
    superclasses: List[str],
    permutation_fraction: float = 0.0,
    seed: int = 0,
) -> TaskPair:
    """Create a task pair where both tasks share the same classes but Task 2 has permuted labels.

    Both tasks use the same 10 classes (from the given superclasses) and a shared
    10-neuron head. Task 1 maps classes to neurons in sorted order (0-9). Task 2
    permutes a fraction of those mappings:
      - Select round(permutation_fraction * n_classes) classes to permute
      - Generate a random derangement of those selected classes
      - Remaining classes keep the same mapping as Task 1

    Args:
        superclasses: List of superclass names (e.g., ["aquatic_mammals", "fish"]).
        permutation_fraction: Fraction of classes to permute (0.0 = identical, 1.0 = full permutation).
        seed: Random seed for reproducibility.

    Returns:
        TaskPair with readout_config='label_permuted' and n_output_neurons=n_classes.
    """
    rng = np.random.RandomState(seed)

    # Collect all fine classes from the given superclasses
    all_classes = []
    for sc in superclasses:
        all_classes.extend(SUPERCLASS_TO_FINE[sc])
    n_classes = len(all_classes)

    # Task 1: standard sorted mapping
    cifar_indices = sorted([FINE_CLASS_TO_IDX[c] for c in all_classes])
    task1_local = {idx: i for i, idx in enumerate(cifar_indices)}

    # Task 2: permute a fraction of the classes
    n_to_permute = round(permutation_fraction * n_classes)

    if n_to_permute < 2:
        # No permutation (or only 1 class selected -- can't derange)
        task2_local = dict(task1_local)
    else:
        task2_local = dict(task1_local)
        # Randomly select which classes to permute
        permute_positions = rng.choice(n_classes, size=n_to_permute, replace=False)
        permute_positions = sorted(permute_positions)

        # Get the cifar indices and their current neuron assignments
        permute_cifar = [cifar_indices[p] for p in permute_positions]
        permute_neurons = [task1_local[idx] for idx in permute_cifar]

        # Generate a derangement of the neuron assignments
        deranged = _random_derangement(n_to_permute, rng)
        new_neurons = [permute_neurons[deranged[i]] for i in range(n_to_permute)]

        for idx, new_neuron in zip(permute_cifar, new_neurons):
            task2_local[idx] = new_neuron

    # Build TaskSplits with pre-set local_labels
    task1 = TaskSplit(name="task1", fine_classes=all_classes)
    task1.local_labels = task1_local

    task2 = TaskSplit(name="task2", fine_classes=all_classes)
    task2.local_labels = task2_local

    name = f"{'_'.join(superclasses)}__perm{permutation_fraction:.1f}__s{seed}"

    return TaskPair(
        name=name,
        task1=task1,
        task2=task2,
        readout_config="label_permuted",
    )


def split_data_for_shared_classes(
    features: torch.Tensor,     # [N, D] all training features
    labels: torch.Tensor,       # [N] all training labels
    task_pair: TaskPair,
    seed: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split training data 50/50 between Task 1 and Task 2 when tasks share the same classes.

    For each class, randomly assigns half the training samples to Task 1 and half to Task 2.
    Test data is NOT split -- both tasks evaluate on all test images.

    Args:
        features: [N, D] cached training features.
        labels: [N] cached training labels.
        task_pair: TaskPair with shared classes.
        seed: Random seed for the split.

    Returns:
        (X1_train, Y1_train, X2_train, Y2_train) where Y is full-head one-hot targets.
    """
    rng = np.random.RandomState(seed)
    C = task_pair.n_output_neurons
    D = features.shape[1]

    idx1_list = []
    idx2_list = []

    for cifar_idx in sorted(task_pair.task1.cifar_indices):
        class_mask = (labels == cifar_idx).nonzero(as_tuple=True)[0]
        class_indices = class_mask.numpy()
        rng.shuffle(class_indices)
        mid = len(class_indices) // 2
        idx1_list.append(class_indices[:mid])
        idx2_list.append(class_indices[mid:])

    idx1 = np.concatenate(idx1_list)
    idx2 = np.concatenate(idx2_list)

    X1 = features[idx1]
    X2 = features[idx2]

    # Build full-head one-hot targets
    labels1 = labels[idx1]
    labels2 = labels[idx2]

    Y1 = torch.zeros(len(labels1), C)
    for cifar_idx, neuron in task_pair.task1.local_labels.items():
        rows = (labels1 == cifar_idx)
        Y1[rows, neuron] = 1.0

    Y2 = torch.zeros(len(labels2), C)
    for cifar_idx, neuron in task_pair.task2.local_labels.items():
        rows = (labels2 == cifar_idx)
        Y2[rows, neuron] = 1.0

    return X1, Y1, X2, Y2
