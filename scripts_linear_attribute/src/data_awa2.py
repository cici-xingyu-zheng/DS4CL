"""
Data module for Animals with Attributes 2 (AwA2).

Mirrors the interface of src/data_cub.py so the rest of the pipeline (backbone
extraction, subspace analysis, scores, training, evaluation) is reused unchanged.

Expected directory structure for `awa_root`:
    Animals_with_Attributes2/
    ├── JPEGImages/
    │   ├── antelope/ ...
    ├── classes.txt                          (50 lines: "<idx> <name>")
    ├── predicates.txt                       (85 lines: "<idx> <name>")
    ├── predicate-matrix-continuous.txt      (50 x 85, values 0-100, -1 = missing)
    └── predicate-matrix-binary.txt

Download: https://cvml.ista.ac.at/AwA2/ (AwA2-data.zip, 12.97 GB; the matrices alone
are in AwA2-base.zip, 32 KB).

Differences from CUB worth knowing:
  * attributes are CLASS-level continuous values in [0, 100] (rescaled here to [0, 1]);
    there are no per-image annotations, and 4 of the 4,250 entries are missing (-1),
    imputed here with the attribute's mean over the other classes;
  * AwA2 ships no official train/test image split (its published split partitions
    CLASSES for zero-shot learning), so `train_test_split` here is a deterministic
    per-class image split with a fixed seed;
  * the 85 predicates have no "::" prefixes; ATTRIBUTE_GROUPS below encodes the
    dataset's own semantic blocks, in the order of predicates.txt.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .data_cub import _dino_transform


# ===============================================================
# Semantic attribute blocks (indices are 0-based into the 85 predicates,
# in the order of predicates.txt; the blocks follow the dataset's own layout)
# ===============================================================

ATTRIBUTE_GROUPS: Dict[str, List[int]] = {
    "colour":       list(range(0, 8)),     # black white blue brown gray orange red yellow
    "pattern":      list(range(8, 11)),    # patches spots stripes
    "texture":      list(range(11, 14)),   # furry hairless toughskin
    "build":        list(range(14, 18)),   # big small bulbous lean
    "body_parts":   list(range(18, 34)),   # flippers ... tusks
    "locomotion":   list(range(34, 39)),   # smelly? no: flys hops swims tunnels walks
    "physique":     list(range(39, 51)),   # fast slow strong weak muscle bipedal ... hibernate
    "diet":         list(range(51, 62)),   # agility? see note; fish meat plankton ... stalker
    "habitat":      list(range(62, 78)),   # newworld oldworld arctic ... cave
    "character":    list(range(78, 85)),   # fierce timid smart group solitary nestspot domestic
}
# note: index 33 is "smelly" and index 50 is "agility"; they sit at block boundaries and are
# folded into body_parts and diet respectively by the ranges above.


def load_classes(awa_root: str) -> List[str]:
    path = Path(awa_root) / "classes.txt"
    return [ln.split()[1] for ln in open(path) if ln.strip()]


def load_predicates(awa_root: str) -> List[str]:
    path = Path(awa_root) / "predicates.txt"
    return [ln.split()[1] for ln in open(path) if ln.strip()]


def load_class_attributes(awa_root: str) -> np.ndarray:
    """[50, 85] float32 in [0, 1]. Missing entries (-1) are imputed with the attribute's
    mean over the classes that have it. Mirrors data_cub.load_class_attributes."""
    path = Path(awa_root) / "predicate-matrix-continuous.txt"
    if not path.exists():
        raise FileNotFoundError(f"Attribute matrix not found: {path}")
    A = np.loadtxt(str(path), dtype=np.float32)
    if A.shape != (50, 85):
        raise ValueError(f"Unexpected attribute matrix shape: {A.shape}")
    miss = A < 0
    if miss.any():
        col_mean = np.where(miss, np.nan, A)
        A = np.where(miss, np.nanmean(col_mean, axis=0, keepdims=True), A)
    return (A / 100.0).astype(np.float32)


def parse_attribute_groups(awa_root: str = None) -> Dict[str, List[int]]:
    """Group name -> attribute indices (the semantic blocks above).
    Signature mirrors data_cub.parse_attribute_groups, whose argument is unused here."""
    return {k: list(v) for k, v in ATTRIBUTE_GROUPS.items()}


def select_top_k_attributes_by_variance(attr_indices: List[int], attributes: np.ndarray,
                                        k: int, seed: int = 0) -> List[int]:
    """The k highest-variance attributes (across classes) within the given group."""
    v = attributes[:, attr_indices].var(axis=0)
    order = np.argsort(-v)[:k]
    return [attr_indices[i] for i in sorted(order.tolist())]


def get_k_dim_attribute_targets(labels: torch.Tensor, attributes: np.ndarray,
                                attr_indices: List[int], k: int = 8,
                                seed: int = 0) -> Tuple[torch.Tensor, List[int]]:
    """[n, k] class-level attribute targets; mirrors data_cub.get_k_dim_attribute_targets."""
    sel = select_top_k_attributes_by_variance(attr_indices, attributes, k, seed)
    Y = torch.from_numpy(attributes[labels.numpy()][:, sel]).float()
    if len(sel) < k:
        pad = torch.zeros(len(Y), k - len(sel))
        Y = torch.cat([Y, pad], 1)
        sel = sel + [-1] * (k - len(sel))
    return Y, sel


# ===============================================================
# Dataset
# ===============================================================

class AwA2Dataset(Dataset):
    """AwA2 images with a deterministic per-class train/test split (AwA2 ships none)."""

    def __init__(self, root: str, train: bool = True, transform=None, img_size: int = 224,
                 test_frac: float = 0.2, split_seed: int = 0, classes: Optional[List[str]] = None):
        self.root = Path(root)
        self.transform = transform or _dino_transform(img_size)
        names = classes or load_classes(root)
        self.class_names = names
        idx_of = {n: i for i, n in enumerate(load_classes(root))}
        self.samples: List[Tuple[str, int]] = []
        for n in names:
            d = self.root / "JPEGImages" / n
            files = sorted(p.name for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            rng = np.random.RandomState(split_seed + idx_of[n])
            order = rng.permutation(len(files))
            n_test = int(round(test_frac * len(files)))
            pick = order[:n_test] if not train else order[n_test:]
            for j in sorted(pick.tolist()):
                self.samples.append((f"{n}/{files[j]}", idx_of[n]))
        self.n_classes = 50

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int]:
        rel, label = self.samples[i]
        img = Image.open(self.root / "JPEGImages" / rel).convert("RGB")
        return self.transform(img), label


# ===============================================================
# Class similarity / taxonomy helper (for pair construction)
# ===============================================================

def class_clusters(attributes: np.ndarray, n_clusters: int = 8) -> np.ndarray:
    """Agglomerative (Ward) clusters of the 50 classes in attribute space -- a data-driven
    stand-in for taxonomy, used to build sibling-heavy vs distant task pairs."""
    from scipy.cluster.hierarchy import fcluster, linkage
    Z = linkage(attributes, method="ward")
    return fcluster(Z, t=n_clusters, criterion="maxclust") - 1
