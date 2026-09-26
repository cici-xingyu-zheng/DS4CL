"""
Utility functions: device detection, seeding, config loading, logging.
"""

import random
from pathlib import Path
from datetime import datetime

import yaml
import numpy as np
import torch


# -- Device detection -----------------------------------------

def get_device() -> torch.device:
    """Auto-detect best available device: CUDA > MPS > CPU."""
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        print(f"[device] Using CUDA: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        print("[device] Using Apple MPS")
    else:
        dev = torch.device("cpu")
        print("[device] Using CPU")
    return dev


# -- Reproducibility ------------------------------------------

def set_seed(seed: int):
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministic operations where possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# -- Config loading -------------------------------------------

def load_config(path: str = "configs/default.yaml") -> dict:
    """Load YAML config file."""
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


# -- I/O helpers ----------------------------------------------

def ensure_dir(path: str) -> Path:
    """Create directory if it doesn't exist, return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


# -- Logging --------------------------------------------------

def log(msg: str, level: str = "info"):
    """Simple timestamped logging."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    prefix = {"info": "[i]", "ok": "[ok]", "warn": "[!]", "err": "[x]"}.get(level, "*")
    print(f"  [{timestamp}] {prefix} {msg}")
