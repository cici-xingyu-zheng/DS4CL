"""
Data module for CUB-200-2011 (Caltech-UCSD Birds 200).

Mirrors the interface of src/data.py so the rest of the pipeline
(backbone extraction, subspace analysis, scores, training, evaluation)
can be reused without changes.

Expected directory structure for `cub_root`:
    CUB_200_2011/
    ├── images/
    │   ├── 001.Black_footed_Albatross/
    │   └── ...
    ├── images.txt
    ├── image_class_labels.txt
    ├── train_test_split.txt
    └── classes.txt

Download: https://www.vision.caltech.edu/datasets/cub_200_2011/
"""

import os
from dataclasses import dataclass, field
from itertools import combinations, permutations
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


# ===============================================================
# CUB-200-2011 species index mapping
# Key: clean species name (matches folder name after "NNN." prefix)
# Value: 0-indexed class ID (species_number - 1)
# ===============================================================

SPECIES_TO_IDX: Dict[str, int] = {
    "Black_footed_Albatross": 0,
    "Laysan_Albatross": 1,
    "Sooty_Albatross": 2,
    "Groove_billed_Ani": 3,
    "Crested_Auklet": 4,
    "Least_Auklet": 5,
    "Parakeet_Auklet": 6,
    "Rhinoceros_Auklet": 7,
    "Brewer_Blackbird": 8,
    "Red_winged_Blackbird": 9,
    "Rusty_Blackbird": 10,
    "Yellow_headed_Blackbird": 11,
    "Bobolink": 12,
    "Indigo_Bunting": 13,
    "Lazuli_Bunting": 14,
    "Painted_Bunting": 15,
    "Cardinal": 16,
    "Spotted_Catbird": 17,
    "Gray_Catbird": 18,
    "Yellow_breasted_Chat": 19,
    "Eastern_Towhee": 20,
    "Chuck_will_Widow": 21,
    "Brandt_Cormorant": 22,
    "Red_faced_Cormorant": 23,
    "Pelagic_Cormorant": 24,
    "Bronzed_Cowbird": 25,
    "Shiny_Cowbird": 26,
    "Brown_Creeper": 27,
    "American_Crow": 28,
    "Fish_Crow": 29,
    "Black_billed_Cuckoo": 30,
    "Mangrove_Cuckoo": 31,
    "Yellow_billed_Cuckoo": 32,
    "Gray_crowned_Rosy_Finch": 33,
    "Purple_Finch": 34,
    "House_Finch": 35,
    "Least_Flycatcher": 36,
    "Olive_sided_Flycatcher": 37,
    "Scissor_tailed_Flycatcher": 38,
    "Great_Crested_Flycatcher": 39,
    "Acadian_Flycatcher": 40,
    "Vermilion_Flycatcher": 41,
    "Yellow_bellied_Flycatcher": 42,
    "Frigatebird": 43,
    "Northern_Fulmar": 44,
    "Gadwall": 45,
    "American_Goldfinch": 46,
    "European_Goldfinch": 47,
    "Boat_tailed_Grackle": 48,
    "Eared_Grebe": 49,
    "Horned_Grebe": 50,
    "Pied_billed_Grebe": 51,
    "Western_Grebe": 52,
    "Blue_Grosbeak": 53,
    "Evening_Grosbeak": 54,
    "Pine_Grosbeak": 55,
    "Rose_breasted_Grosbeak": 56,
    "Pigeon_Guillemot": 57,
    "California_Gull": 58,
    "Glaucous_winged_Gull": 59,
    "Heermann_Gull": 60,
    "Herring_Gull": 61,
    "Ivory_Gull": 62,
    "Ring_billed_Gull": 63,
    "Slaty_backed_Gull": 64,
    "Western_Gull": 65,
    "Anna_Hummingbird": 66,
    "Ruby_throated_Hummingbird": 67,
    "Rufous_Hummingbird": 68,
    "Green_Violetear": 69,
    "Long_tailed_Jaeger": 70,
    "Pomarine_Jaeger": 71,
    "Blue_Jay": 72,
    "Florida_Jay": 73,
    "Green_Jay": 74,
    "Dark_eyed_Junco": 75,
    "Tropical_Kingbird": 76,
    "Gray_Kingbird": 77,
    "Belted_Kingfisher": 78,
    "Green_Kingfisher": 79,
    "Pied_Kingfisher": 80,
    "Ringed_Kingfisher": 81,
    "White_breasted_Kingfisher": 82,
    "Red_legged_Kittiwake": 83,
    "Horned_Lark": 84,
    "Pacific_Loon": 85,
    "Mallard": 86,
    "Western_Meadowlark": 87,
    "Hooded_Merganser": 88,
    "Red_breasted_Merganser": 89,
    "Mockingbird": 90,
    "Nighthawk": 91,
    "Clark_Nutcracker": 92,
    "White_breasted_Nuthatch": 93,
    "Baltimore_Oriole": 94,
    "Hooded_Oriole": 95,
    "Orchard_Oriole": 96,
    "Scott_Oriole": 97,
    "Ovenbird": 98,
    "Brown_Pelican": 99,
    "White_Pelican": 100,
    "Western_Wood_Pewee": 101,
    "Sayornis": 102,
    "American_Pipit": 103,
    "Whip_poor_Will": 104,
    "Horned_Puffin": 105,
    "Common_Raven": 106,
    "White_necked_Raven": 107,
    "American_Redstart": 108,
    "Geococcyx": 109,
    "Loggerhead_Shrike": 110,
    "Great_Grey_Shrike": 111,
    "Baird_Sparrow": 112,
    "Black_throated_Sparrow": 113,
    "Brewer_Sparrow": 114,
    "Chipping_Sparrow": 115,
    "Clay_colored_Sparrow": 116,
    "House_Sparrow": 117,
    "Field_Sparrow": 118,
    "Fox_Sparrow": 119,
    "Grasshopper_Sparrow": 120,
    "Harris_Sparrow": 121,
    "Henslow_Sparrow": 122,
    "Le_Conte_Sparrow": 123,
    "Lincoln_Sparrow": 124,
    "Nelson_Sharp_tailed_Sparrow": 125,
    "Savannah_Sparrow": 126,
    "Seaside_Sparrow": 127,
    "Song_Sparrow": 128,
    "Tree_Sparrow": 129,
    "Vesper_Sparrow": 130,
    "White_crowned_Sparrow": 131,
    "White_throated_Sparrow": 132,
    "Cape_Glossy_Starling": 133,
    "Bank_Swallow": 134,
    "Barn_Swallow": 135,
    "Cliff_Swallow": 136,
    "Tree_Swallow": 137,
    "Scarlet_Tanager": 138,
    "Summer_Tanager": 139,
    "Artic_Tern": 140,
    "Black_Tern": 141,
    "Caspian_Tern": 142,
    "Common_Tern": 143,
    "Elegant_Tern": 144,
    "Forster_Tern": 145,
    "Least_Tern": 146,
    "Green_tailed_Towhee": 147,
    "Brown_Thrasher": 148,
    "Sage_Thrasher": 149,
    "Black_capped_Vireo": 150,
    "Blue_headed_Vireo": 151,
    "Philadelphia_Vireo": 152,
    "Red_eyed_Vireo": 153,
    "Warbling_Vireo": 154,
    "White_eyed_Vireo": 155,
    "Yellow_throated_Vireo": 156,
    "Bay_breasted_Warbler": 157,
    "Black_and_white_Warbler": 158,
    "Black_throated_Blue_Warbler": 159,
    "Blue_winged_Warbler": 160,
    "Canada_Warbler": 161,
    "Cape_May_Warbler": 162,
    "Cerulean_Warbler": 163,
    "Chestnut_sided_Warbler": 164,
    "Golden_winged_Warbler": 165,
    "Hooded_Warbler": 166,
    "Kentucky_Warbler": 167,
    "Magnolia_Warbler": 168,
    "Mourning_Warbler": 169,
    "Myrtle_Warbler": 170,
    "Nashville_Warbler": 171,
    "Orange_crowned_Warbler": 172,
    "Palm_Warbler": 173,
    "Pine_Warbler": 174,
    "Prairie_Warbler": 175,
    "Prothonotary_Warbler": 176,
    "Swainson_Warbler": 177,
    "Tennessee_Warbler": 178,
    "Wilson_Warbler": 179,
    "Worm_eating_Warbler": 180,
    "Yellow_Warbler": 181,
    "Northern_Waterthrush": 182,
    "Louisiana_Waterthrush": 183,
    "Bohemian_Waxwing": 184,
    "Cedar_Waxwing": 185,
    "American_Three_toed_Woodpecker": 186,
    "Pileated_Woodpecker": 187,
    "Red_bellied_Woodpecker": 188,
    "Red_cockaded_Woodpecker": 189,
    "Red_headed_Woodpecker": 190,
    "Downy_Woodpecker": 191,
    "Bewick_Wren": 192,
    "Cactus_Wren": 193,
    "Carolina_Wren": 194,
    "House_Wren": 195,
    "Marsh_Wren": 196,
    "Rock_Wren": 197,
    "Winter_Wren": 198,
    "Common_Yellowthroat": 199,
}

assert len(SPECIES_TO_IDX) == 200, "Expected 200 species"
IDX_TO_SPECIES: Dict[int, str] = {v: k for k, v in SPECIES_TO_IDX.items()}


# ===============================================================
# Taxonomic supergroups  (analogous to CIFAR-100 superclasses)
#
# 19 groups covering all 200 species.
# Grouping principle:
#   - Non-passerines: by order (or merged small orders)
#   - Passerines: by family (large families split into _a / _b halves)
# ===============================================================

SUPERGROUP_TO_SPECIES: Dict[str, List[str]] = {
    # --- Non-passerines: aquatic / seabirds ---
    "seabirds": [
        # Procellariiformes (tube-nosed)
        "Black_footed_Albatross", "Laysan_Albatross", "Sooty_Albatross",
        "Northern_Fulmar",
        # Suliformes
        "Frigatebird",
        "Brandt_Cormorant", "Red_faced_Cormorant", "Pelagic_Cormorant",
        # Pelecaniformes
        "Brown_Pelican", "White_Pelican",
    ],
    "waterfowl": [
        # Anseriformes
        "Gadwall", "Mallard", "Hooded_Merganser", "Red_breasted_Merganser",
        # Podicipediformes (grebes)
        "Eared_Grebe", "Horned_Grebe", "Pied_billed_Grebe", "Western_Grebe",
    ],

    # --- Non-passerines: Charadriiformes ---
    "alcids": [
        # Alcidae (auks, guillemots, puffins)
        "Crested_Auklet", "Least_Auklet", "Parakeet_Auklet", "Rhinoceros_Auklet",
        "Pigeon_Guillemot", "Horned_Puffin",
        # Stercorariidae (jaegers) -- ecologically similar, open-ocean
        "Long_tailed_Jaeger", "Pomarine_Jaeger",
    ],
    "gulls": [
        # Laridae (gulls + kittiwake)
        "California_Gull", "Glaucous_winged_Gull", "Heermann_Gull", "Herring_Gull",
        "Ivory_Gull", "Ring_billed_Gull", "Slaty_backed_Gull", "Western_Gull",
        "Red_legged_Kittiwake",
    ],
    "terns": [
        # Sternidae
        "Artic_Tern", "Black_Tern", "Caspian_Tern", "Common_Tern",
        "Elegant_Tern", "Forster_Tern", "Least_Tern",
    ],

    # --- Non-passerines: land birds ---
    "non_passerine_misc": [
        # Cuculiformes (cuckoos, ani, roadrunner)
        "Groove_billed_Ani",
        "Black_billed_Cuckoo", "Mangrove_Cuckoo", "Yellow_billed_Cuckoo",
        "Geococcyx",
        # Caprimulgiformes (nightjars)
        "Chuck_will_Widow", "Nighthawk", "Whip_poor_Will",
        # Gaviiformes (loons)
        "Pacific_Loon",
    ],
    "hummingbirds_kingfishers": [
        # Apodiformes (hummingbirds)
        "Anna_Hummingbird", "Ruby_throated_Hummingbird",
        "Rufous_Hummingbird", "Green_Violetear",
        # Coraciiformes (kingfishers)
        "Belted_Kingfisher", "Green_Kingfisher", "Pied_Kingfisher",
        "Ringed_Kingfisher", "White_breasted_Kingfisher",
    ],
    "woodpeckers": [
        # Piciformes
        "American_Three_toed_Woodpecker", "Pileated_Woodpecker",
        "Red_bellied_Woodpecker", "Red_cockaded_Woodpecker",
        "Red_headed_Woodpecker", "Downy_Woodpecker",
    ],

    # --- Passerines: suboscines ---
    "flycatchers": [
        # Tyrannidae (New World flycatchers, pewees, kingbirds)
        "Least_Flycatcher", "Olive_sided_Flycatcher", "Scissor_tailed_Flycatcher",
        "Great_Crested_Flycatcher", "Acadian_Flycatcher", "Vermilion_Flycatcher",
        "Yellow_bellied_Flycatcher",
        "Tropical_Kingbird", "Gray_Kingbird",
        "Western_Wood_Pewee", "Sayornis",
    ],

    # --- Passerines: corvids and allies ---
    "corvids": [
        # Corvidae (jays, crows, ravens, nutcracker)
        "Blue_Jay", "Florida_Jay", "Green_Jay",
        "American_Crow", "Fish_Crow",
        "Clark_Nutcracker",
        "Common_Raven", "White_necked_Raven",
    ],

    # --- Passerines: Icteridae ---
    "icterids": [
        # Blackbirds, bobolink, cowbirds, grackle, meadowlark, orioles
        "Brewer_Blackbird", "Red_winged_Blackbird", "Rusty_Blackbird",
        "Yellow_headed_Blackbird", "Bobolink",
        "Bronzed_Cowbird", "Shiny_Cowbird",
        "Boat_tailed_Grackle",
        "Western_Meadowlark",
        "Baltimore_Oriole", "Hooded_Oriole", "Orchard_Oriole", "Scott_Oriole",
    ],

    # --- Passerines: Cardinalidae + Fringillidae ---
    "cardinals_finches": [
        # Cardinalidae (buntings, cardinal, grosbeaks, tanagers)
        "Indigo_Bunting", "Lazuli_Bunting", "Painted_Bunting",
        "Cardinal",
        "Blue_Grosbeak", "Rose_breasted_Grosbeak",
        "Scarlet_Tanager", "Summer_Tanager",
        # Fringillidae (finches, goldfinches, grosbeaks)
        "Gray_crowned_Rosy_Finch", "Purple_Finch", "House_Finch",
        "American_Goldfinch", "European_Goldfinch",
        "Evening_Grosbeak", "Pine_Grosbeak",
    ],

    # --- Passerines: Vireonidae ---
    "vireos": [
        "Black_capped_Vireo", "Blue_headed_Vireo", "Philadelphia_Vireo",
        "Red_eyed_Vireo", "Warbling_Vireo", "White_eyed_Vireo",
        "Yellow_throated_Vireo",
    ],

    # --- Passerines: Parulidae (split in half for comparable group sizes) ---
    "warblers_a": [
        # First 15 warblers alphabetically within Parulidae
        "Bay_breasted_Warbler", "Black_and_white_Warbler",
        "Black_throated_Blue_Warbler", "Blue_winged_Warbler",
        "Canada_Warbler", "Cape_May_Warbler", "Cerulean_Warbler",
        "Chestnut_sided_Warbler", "Golden_winged_Warbler",
        "Hooded_Warbler", "Kentucky_Warbler", "Magnolia_Warbler",
        "Mourning_Warbler", "Myrtle_Warbler", "Nashville_Warbler",
    ],
    "warblers_b": [
        # Remaining Parulidae + warbler-adjacent species
        "Orange_crowned_Warbler", "Palm_Warbler", "Pine_Warbler",
        "Prairie_Warbler", "Prothonotary_Warbler", "Swainson_Warbler",
        "Tennessee_Warbler", "Wilson_Warbler", "Worm_eating_Warbler",
        "Yellow_Warbler",
        "Northern_Waterthrush", "Louisiana_Waterthrush",
        "Ovenbird", "American_Redstart",
        "Yellow_breasted_Chat",  # Icteriidae (formerly Parulidae)
        "Common_Yellowthroat",
    ],

    # --- Passerines: Emberizidae / Passerellidae (sparrows, towhees, junco) ---
    "sparrows_a": [
        # First 12 sparrows alphabetically
        "Baird_Sparrow", "Black_throated_Sparrow", "Brewer_Sparrow",
        "Chipping_Sparrow", "Clay_colored_Sparrow", "House_Sparrow",
        "Field_Sparrow", "Fox_Sparrow", "Grasshopper_Sparrow",
        "Harris_Sparrow", "Henslow_Sparrow", "Le_Conte_Sparrow",
    ],
    "sparrows_b": [
        # Remaining sparrows + towhees + junco
        "Lincoln_Sparrow", "Nelson_Sharp_tailed_Sparrow", "Savannah_Sparrow",
        "Seaside_Sparrow", "Song_Sparrow", "Tree_Sparrow",
        "Vesper_Sparrow", "White_crowned_Sparrow", "White_throated_Sparrow",
        "Eastern_Towhee", "Green_tailed_Towhee",
        "Dark_eyed_Junco",
    ],

    # --- Passerines: Troglodytidae + Mimidae ---
    "wrens_mimids": [
        # Troglodytidae (wrens)
        "Bewick_Wren", "Cactus_Wren", "Carolina_Wren",
        "House_Wren", "Marsh_Wren", "Rock_Wren", "Winter_Wren",
        # Mimidae (mockingbirds, catbirds, thrashers)
        "Spotted_Catbird", "Gray_Catbird", "Mockingbird",
        "Brown_Thrasher", "Sage_Thrasher",
    ],

    # --- Passerines: small families (catch-all group) ---
    "passerine_misc": [
        # Certhiidae
        "Brown_Creeper",
        # Alaudidae
        "Horned_Lark",
        # Sittidae
        "White_breasted_Nuthatch",
        # Motacillidae
        "American_Pipit",
        # Laniidae
        "Loggerhead_Shrike", "Great_Grey_Shrike",
        # Sturnidae
        "Cape_Glossy_Starling",
        # Hirundinidae (swallows)
        "Bank_Swallow", "Barn_Swallow", "Cliff_Swallow", "Tree_Swallow",
        # Bombycillidae (waxwings)
        "Bohemian_Waxwing", "Cedar_Waxwing",
    ],
}

# Validate: every species appears exactly once
_all_assigned = [s for species in SUPERGROUP_TO_SPECIES.values() for s in species]
assert len(_all_assigned) == 200, f"Expected 200, got {len(_all_assigned)}"
assert len(set(_all_assigned)) == 200, "Duplicate species in group assignments"
assert set(_all_assigned) == set(SPECIES_TO_IDX.keys()), "Mismatch with SPECIES_TO_IDX"

ALL_SUPERGROUPS: List[str] = sorted(SUPERGROUP_TO_SPECIES.keys())

# Short human-readable label for each group (used in plots)
GROUP_LABELS: Dict[str, str] = {
    "seabirds":                "Seabirds",
    "waterfowl":               "Waterfowl\n& Grebes",
    "alcids":                  "Alcids\n& Jaegers",
    "gulls":                   "Gulls",
    "terns":                   "Terns",
    "non_passerine_misc":      "Cuckoos &\nNightjars",
    "hummingbirds_kingfishers":"Hummingbirds\n& Kingfishers",
    "woodpeckers":             "Woodpeckers",
    "flycatchers":             "Flycatchers",
    "corvids":                 "Corvids",
    "icterids":                "Icterids",
    "cardinals_finches":       "Cardinals\n& Finches",
    "vireos":                  "Vireos",
    "warblers_a":              "Warblers A",
    "warblers_b":              "Warblers B",
    "sparrows_a":              "Sparrows A",
    "sparrows_b":              "Sparrows B",
    "wrens_mimids":            "Wrens\n& Mimids",
    "passerine_misc":          "Passerine\nMisc",
}


# ===============================================================
# CUB-200-2011 Dataset
# ===============================================================

def _dino_transform(img_size: int = 224) -> transforms.Compose:
    """Standard ImageNet-style transform for DINO / DINOv2 backbones.

    Uses the same resize→crop→normalize pipeline for all model sizes.
    The resize target is scaled proportionally from the standard 256→224
    ratio, so the crop margin is preserved regardless of img_size.

    Args:
        img_size: Square input resolution expected by the backbone
                  (224 for DINO ViT-B/16; 518 for DINOv2 ViT-B/14).
    """
    resize_size = round(img_size * 256 / 224)   # e.g. 256 for 224, 593 for 518
    return transforms.Compose([
        transforms.Resize(resize_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


class CUB200Dataset(Dataset):
    """CUB-200-2011 dataset.

    Reads the official file structure produced by extracting the
    CUB_200_2011.tgz archive. Labels are 0-indexed (0–199).

    Args:
        root:      Path to the CUB_200_2011 directory.
        train:     If True, load training images; else test images.
        transform: Optional transform applied to each PIL image.
    """

    def __init__(
        self,
        root: str,
        train: bool = True,
        transform=None,
        img_size: int = 224,
    ):
        self.root = Path(root)
        self.train = train
        self.transform = transform or _dino_transform(img_size)

        # Load image id → filename
        img_id_to_file: Dict[int, str] = {}
        with open(self.root / "images.txt") as f:
            for line in f:
                img_id, filename = line.strip().split()
                img_id_to_file[int(img_id)] = filename

        # Load image id → 0-indexed class label
        img_id_to_label: Dict[int, int] = {}
        with open(self.root / "image_class_labels.txt") as f:
            for line in f:
                img_id, class_id = line.strip().split()
                img_id_to_label[int(img_id)] = int(class_id) - 1  # 1-indexed → 0-indexed

        # Load train/test split
        img_id_to_split: Dict[int, int] = {}
        with open(self.root / "train_test_split.txt") as f:
            for line in f:
                img_id, is_train = line.strip().split()
                img_id_to_split[int(img_id)] = int(is_train)

        target_split = 1 if train else 0
        self.samples: List[Tuple[str, int]] = []
        for img_id in sorted(img_id_to_file.keys()):
            if img_id_to_split[img_id] == target_split:
                self.samples.append(
                    (img_id_to_file[img_id], img_id_to_label[img_id])
                )

        # Verify class count
        self.n_classes = 200

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        filename, label = self.samples[idx]
        img_path = self.root / "images" / filename
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# ===============================================================
# Task split / pair definitions (mirrors data.py interface)
# ===============================================================

@dataclass
class CUBTaskSplit:
    """A single CUB task's data specification.

    Mirrors TaskSplit from data.py so downstream code (get_task_data,
    training, evaluation) can be reused with minimal changes.
    """
    name: str
    species: List[str]                    # Clean species names in this task
    class_indices: List[int] = field(default_factory=list)   # 0-indexed CUB class IDs
    local_labels: Dict[int, int] = field(default_factory=dict)

    # Alias used by get_cub_task_data (mirrors TaskSplit.cifar_indices)
    @property
    def cifar_indices(self) -> List[int]:
        return self.class_indices

    def __post_init__(self):
        self.class_indices = [SPECIES_TO_IDX[s] for s in self.species]
        if not self.local_labels:
            self.local_labels = {
                idx: i for i, idx in enumerate(sorted(self.class_indices))
            }

    @property
    def n_classes(self) -> int:
        return len(self.species)


@dataclass
class CUBTaskPair:
    """A pair of CUB tasks for continual learning.

    Uses disjoint output neurons by default so ρ_b ≈ 0 (catastrophic
    regime), mirroring CIFAR-100 Experiment 1.
    """
    name: str
    task1: CUBTaskSplit
    task2: CUBTaskSplit
    readout_config: str = "disjoint"
    n_output_neurons: int = 0

    def __post_init__(self):
        if self.readout_config == "disjoint":
            self.n_output_neurons = self.task1.n_classes + self.task2.n_classes
            self.task2.local_labels = {
                idx: i + self.task1.n_classes
                for i, idx in enumerate(sorted(self.task2.class_indices))
            }
        elif self.readout_config == "shared":
            self.n_output_neurons = max(self.task1.n_classes, self.task2.n_classes)
            self.task1.local_labels = {
                idx: i for i, idx in enumerate(sorted(self.task1.class_indices))
            }
            self.task2.local_labels = {
                idx: i for i, idx in enumerate(sorted(self.task2.class_indices))
            }
        else:
            raise ValueError(
                f"CUBTaskPair supports 'disjoint' or 'shared' readout; "
                f"got '{self.readout_config}'"
            )


# ===============================================================
# Pair generation
# ===============================================================

def generate_all_supergroup_pairs(
    readout_config: str = "disjoint",
) -> List[CUBTaskPair]:
    """Generate all P(19, 2) = 342 ordered supergroup pairs (no self-pairs).

    Each task is one supergroup (variable number of species per group).
    Order matters: (A→B) trains W1 on A then learns B, while (B→A) does
    the reverse.
    """
    pairs = []
    for g1, g2 in permutations(ALL_SUPERGROUPS, 2):
        name = f"{g1}__vs__{g2}"
        task1 = CUBTaskSplit(name=f"{name}_task1", species=SUPERGROUP_TO_SPECIES[g1])
        task2 = CUBTaskSplit(name=f"{name}_task2", species=SUPERGROUP_TO_SPECIES[g2])
        pairs.append(CUBTaskPair(name=name, task1=task1, task2=task2,
                                 readout_config=readout_config))
    return pairs


def generate_random_cub_pairs(
    n_pairs: int = 30,
    species_per_task: int = 8,
    seed: int = 0,
    readout_config: str = "disjoint",
) -> List[CUBTaskPair]:
    """Generate random CUB task pairs ignoring supergroup boundaries.

    Each task gets `species_per_task` species sampled uniformly at random
    (no overlap between task 1 and task 2). Serves as a baseline against
    the structured supergroup pairs.
    """
    rng = np.random.RandomState(seed)
    all_species = list(SPECIES_TO_IDX.keys())
    pairs = []

    for i in range(n_pairs):
        selected = rng.choice(all_species, size=2 * species_per_task, replace=False)
        t1_species = list(selected[:species_per_task])
        t2_species = list(selected[species_per_task:])

        task1 = CUBTaskSplit(name=f"randpair_s{i}_task1", species=t1_species)
        task2 = CUBTaskSplit(name=f"randpair_s{i}_task2", species=t2_species)
        pairs.append(CUBTaskPair(name=f"randpair_s{i}", task1=task1, task2=task2,
                                 readout_config=readout_config))

    return pairs


def generate_random_species_groups(
    n_groups: int = 19,
    species_per_group: int = 10,
    seed: int = 0,
) -> Dict[str, List[str]]:
    """Generate random species groups ignoring supergroup boundaries.

    Each group gets ``species_per_group`` species sampled without replacement
    from all 200 CUB species.  Groups are independent (species may appear in
    multiple groups).

    Returns:
        Dict mapping group name (e.g. "rand_g00") to list of species names.
    """
    rng = np.random.RandomState(seed)
    all_species = sorted(SPECIES_TO_IDX.keys())
    groups: Dict[str, List[str]] = {}
    for i in range(n_groups):
        selected = rng.choice(all_species, size=species_per_group, replace=False)
        groups[f"rand_g{i:02d}"] = list(selected)
    return groups


# ===============================================================
# Data extraction from feature cache
# ===============================================================

def get_cub_task_data(
    features: torch.Tensor,    # [N, D] precomputed backbone features
    labels: torch.Tensor,      # [N] 0-indexed CUB class labels
    task: CUBTaskSplit,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract features and local labels for a CUB task.

    Mirrors get_task_data() from data.py.

    Returns:
        X:         [n_task, D] feature matrix
        y_local:   [n_task] local label indices (0..C-1)
        y_onehot:  [n_task, C] one-hot targets (for MSE training)
    """
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for idx in task.class_indices:
        mask |= (labels == idx)

    X = features[mask]
    y_global = labels[mask]

    y_local = torch.zeros(len(y_global), dtype=torch.long)
    for global_idx, local_idx in task.local_labels.items():
        y_local[y_global == global_idx] = local_idx

    n_local = max(task.local_labels.values()) + 1
    y_onehot = torch.zeros(len(y_local), n_local)
    y_onehot.scatter_(1, y_local.unsqueeze(1), 1.0)

    return X, y_local, y_onehot


def parse_attribute_groups(cub_root: str) -> Dict[str, List[int]]:
    """Parse CUB attribute names into groups.

    Reads ``<cub_root>/attributes/attributes.txt`` (one line per attribute,
    format ``"N has_group::value"``).  Groups by the prefix before ``"::"``
    so that e.g. ``has_wing_color::blue`` and ``has_wing_color::brown`` both
    map to the group ``"has_wing_color"``.

    Args:
        cub_root: Path to the CUB_200_2011/ directory.

    Returns:
        Dict mapping group name (str) to a sorted list of 0-indexed attribute
        indices.  Typically 28 groups totalling 312 indices.
    """
    # attributes.txt lives one level above the CUB_200_2011/ subdirectory,
    # i.e. at data/CUB_200_2011/attributes.txt when cub_root is
    # data/CUB_200_2011/CUB_200_2011/.  Fall back to that parent path if the
    # nested path doesn't exist.
    path = Path(cub_root) / "attributes" / "attributes.txt"
    if not path.exists():
        path = Path(cub_root).parent / "attributes.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Attribute names file not found.  Tried:\n"
            f"  {Path(cub_root) / 'attributes' / 'attributes.txt'}\n"
            f"  {Path(cub_root).parent / 'attributes.txt'}"
        )
    groups: Dict[str, List[int]] = {}
    with open(path) as fh:
        for line in fh:
            parts = line.strip().split(maxsplit=1)
            if len(parts) != 2:
                continue
            attr_idx = int(parts[0]) - 1            # 1-indexed → 0-indexed
            group = parts[1].split("::")[0]          # "has_bill_shape::dagger" → "has_bill_shape"
            groups.setdefault(group, []).append(attr_idx)
    return {g: sorted(idxs) for g, idxs in sorted(groups.items())}


def mask_attribute_targets(
    labels: torch.Tensor,
    attributes: np.ndarray,
    attr_indices: List[int],
) -> torch.Tensor:
    """Build masked attribute targets from pre-extracted global labels.

    Produces a [n, 312] tensor where only the columns listed in
    ``attr_indices`` carry non-zero values; all other columns are zero.
    Used in Exp 2 to let Task 1 and Task 2 use different attribute groups
    while embedding targets in the shared 312-dim output space.

    Args:
        labels:       [n] global (0-indexed) class IDs.
        attributes:   [200, 312] per-class attribute matrix from
                      ``load_class_attributes()``.
        attr_indices: Attribute column indices to keep (0-indexed).

    Returns:
        Y_masked: [n, 312] float32 tensor.
    """
    Y_full = torch.from_numpy(attributes[labels.numpy()]).float()   # [n, 312]
    Y_masked = torch.zeros_like(Y_full)
    Y_masked[:, attr_indices] = Y_full[:, attr_indices]
    return Y_masked


def interpolate_attribute_targets(
    labels: torch.Tensor,
    attributes: np.ndarray,
    attr_indices_A: List[int],
    attr_indices_B: List[int],
    alpha: float,
) -> torch.Tensor:
    """Build interpolated attribute targets: α * group_A + (1-α) * group_B.

    Used in Exp 2 (Option 2) to sweep rho_b continuously:
      alpha=1.0 → Task 2 targets = Task 1 targets (group A only) → rho_b ≈ 1
      alpha=0.0 → Task 2 targets = group B only                  → rho_b ≈ 0
      Intermediate α → mixture                                   → rho_b ∈ (0, 1)

    Groups A and B occupy non-overlapping columns of the 312-dim space, so
    there is no cancellation between the two components.

    Args:
        labels:         [n] global (0-indexed) class IDs.
        attributes:     [200, 312] per-class attribute matrix.
        attr_indices_A: Group A column indices (Task 1's group).
        attr_indices_B: Group B column indices (orthogonal group).
        alpha:          Mixing weight for group A (0.0 ≤ alpha ≤ 1.0).

    Returns:
        Y: [n, 312] float32 tensor.
    """
    Y_full = torch.from_numpy(attributes[labels.numpy()]).float()  # [n, 312]
    Y = torch.zeros_like(Y_full)
    if alpha > 0.0:
        Y[:, attr_indices_A] = alpha * Y_full[:, attr_indices_A]
    if alpha < 1.0:
        Y[:, attr_indices_B] = (1.0 - alpha) * Y_full[:, attr_indices_B]
    return Y


def select_top_k_attributes_by_variance(
    attr_indices: List[int],
    attributes: np.ndarray,
    k: int,
    seed: int = 0,
) -> List[int]:
    """Select top-k attributes by variance across classes.

    Args:
        attr_indices: List of attribute indices to select from (e.g., all
                      indices in the has_wing_color group).
        attributes:   [200, 312] per-class attribute matrix.
        k:            Number of attributes to select.
        seed:         Random seed for tie-breaking (not used if k ≥ len(attr_indices)).

    Returns:
        selected: List of k attribute indices sorted by descending variance.
                  If len(attr_indices) <= k, returns all indices unchanged.
    """
    if len(attr_indices) <= k:
        return list(attr_indices)

    # Compute variance for each attribute across 200 classes
    attr_subset = attributes[:, attr_indices]  # [200, len(attr_indices)]
    variances = np.var(attr_subset, axis=0)    # [len(attr_indices)]

    # Select top k by variance
    top_k_local_indices = np.argsort(variances)[::-1][:k]  # Descending order
    selected = [attr_indices[i] for i in top_k_local_indices]
    return selected


def get_k_dim_attribute_targets(
    labels: torch.Tensor,
    attributes: np.ndarray,
    attr_indices: List[int],
    k: int = 8,
    seed: int = 0,
) -> Tuple[torch.Tensor, List[int]]:
    """Get K-dimensional attribute targets by downsampling a group.

    Selects the top-k highest-variance attributes from the given group and
    returns targets in a K-dimensional space. If the group has fewer than k
    attributes, pads with zeros to ensure output shape is [n, k].

    Args:
        labels:       [n] global (0-indexed) class IDs.
        attributes:   [200, 312] per-class attribute matrix.
        attr_indices: Attribute column indices for the group (e.g., wing_color).
        k:            Target output dimension (default 8).
        seed:         Random seed for downsampling (currently unused with
                      variance-based selection).

    Returns:
        Y:                [n, k] attribute targets (padded with zeros if needed).
        selected_indices: The k attribute indices that were selected (global).
                          If group has < k attributes, padded with -1s.
    """
    # Select top k attributes by variance
    selected_indices = select_top_k_attributes_by_variance(
        attr_indices, attributes, k, seed
    )

    # Extract targets for selected attributes
    Y_full = torch.from_numpy(attributes[labels.numpy()]).float()  # [n, 312]
    Y_selected = Y_full[:, selected_indices]  # [n, len(selected_indices)]

    # Pad to k dimensions if needed
    n = Y_selected.shape[0]
    actual_k = len(selected_indices)
    if actual_k < k:
        # Pad with zeros
        Y = torch.zeros(n, k, dtype=torch.float32)
        Y[:, :actual_k] = Y_selected
        # Pad selected_indices with -1 to indicate unused dimensions
        selected_indices = selected_indices + [-1] * (k - actual_k)
    else:
        Y = Y_selected

    return Y, selected_indices


def load_class_attributes(cub_root: str) -> np.ndarray:
    """Load per-class attribute vectors for CUB-200-2011.

    Reads ``<cub_root>/attributes/class_attribute_labels_continuous.txt``,
    which has one row per class (class order 1–200, i.e. 0-indexed 0–199)
    and 312 columns. Values are percentages; returned normalised to [0, 1].

    Args:
        cub_root: Path to the CUB_200_2011/ directory (same root passed to
                  ``CUB200Dataset``).

    Returns:
        attr: [200, 312] float32 array. Row ``i`` is the attribute vector for
              the class with 0-indexed ID ``i``.
    """
    path = Path(cub_root) / "attributes" / "class_attribute_labels_continuous.txt"
    if not path.exists():
        raise FileNotFoundError(
            f"Attribute file not found: {path}\n"
            "Expected <cub_root>/attributes/class_attribute_labels_continuous.txt"
        )
    attr = np.loadtxt(str(path), dtype=np.float32)   # [200, 312]
    attr = attr / 100.0                               # percent → fraction [0, 1]
    if attr.shape != (200, 312):
        raise ValueError(f"Unexpected attribute matrix shape: {attr.shape}")
    return attr


def get_cub_attribute_targets(
    features: torch.Tensor,    # [N, D] precomputed backbone features
    labels: torch.Tensor,      # [N] 0-indexed CUB class labels
    task: CUBTaskSplit,
    attributes: np.ndarray,    # [200, 312] per-class attribute vectors
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract features and per-image CUB attribute-vector targets for a task.

    Used by Experiment 2 (regression into the shared 312-dim attribute space).
    Both tasks in a pair produce Y in the *same* output space, so the
    readouts W1 and W2 live in a common space and rho_b is non-degenerate.

    Returns:
        X:        [n_task, D] feature matrix
        Y_attr:   [n_task, 312] attribute-vector targets (row per image,
                  copied from the class-attribute table).
    """
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for idx in task.class_indices:
        mask |= (labels == idx)

    X = features[mask]
    y_global = labels[mask].numpy()

    Y_attr = torch.from_numpy(attributes[y_global]).float()
    return X, Y_attr


def get_masked_attribute_targets(
    features: torch.Tensor,
    labels: torch.Tensor,
    task: CUBTaskSplit,
    attributes: np.ndarray,
    attr_indices: List[int],
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract features and masked attribute targets for a task.

    Like ``get_cub_attribute_targets()`` but zeroes out all attribute
    dimensions not in ``attr_indices``.  Used when each task in a pair
    targets a different attribute group while both embed targets in the
    shared 312-dim output space.

    Args:
        features:     [N, D] pre-extracted backbone features.
        labels:       [N] 0-indexed CUB class labels.
        task:         Task split specifying which class indices to select.
        attributes:   [200, 312] per-class attribute matrix.
        attr_indices: Column indices (0-indexed) to keep; all others → 0.

    Returns:
        X:         [n_task, D] feature matrix.
        Y_masked:  [n_task, 312] targets with non-zeros only at attr_indices.
    """
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for idx in task.class_indices:
        mask |= (labels == idx)
    X = features[mask]
    y_global = labels[mask]
    return X, mask_attribute_targets(y_global, attributes, attr_indices)


def get_cub_full_head_targets(
    features: torch.Tensor,
    labels: torch.Tensor,
    task: CUBTaskSplit,
    n_output_neurons: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Get features and full-head one-hot targets for a CUB task.

    Mirrors get_full_head_targets() from data.py.

    Returns:
        X:        [n_task, D]
        y_onehot: [n_task, n_output_neurons]  (zeros on non-task neurons)
    """
    mask = torch.zeros(len(labels), dtype=torch.bool)
    for idx in task.class_indices:
        mask |= (labels == idx)

    X = features[mask]
    y_global = labels[mask]

    y_onehot = torch.zeros(len(y_global), n_output_neurons)
    for global_idx, local_idx in task.local_labels.items():
        rows = (y_global == global_idx)
        y_onehot[rows, local_idx] = 1.0

    return X, y_onehot
