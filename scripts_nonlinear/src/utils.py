"""
Utility functions: device detection, seeding, config loading, I/O.
"""

import os
import json
import csv
import random
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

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


def override_config(cfg: dict, overrides: dict) -> dict:
    """Override config values from CLI arguments.
    
    Supports dot notation: {"task.classes_per_task": 20}
    """
    for key, val in overrides.items():
        parts = key.split(".")
        d = cfg
        for p in parts[:-1]:
            d = d[p]
        d[parts[-1]] = val
    return cfg


# -- I/O helpers ----------------------------------------------

def ensure_dir(path: str) -> Path:
    """Create directory if it doesn't exist, return Path object."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_results(results: dict, path: str):
    """Save results dict as JSON with numpy/torch type handling."""
    
    def convert(obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, torch.Tensor):
            return obj.detach().cpu().numpy().tolist()
        return obj
    
    ensure_dir(os.path.dirname(path))
    with open(path, "w") as f:
        json.dump(results, f, indent=2, default=convert)
    print(f"[io] Saved results to {path}")


def load_results(path: str) -> dict:
    """Load results from JSON."""
    with open(path, "r") as f:
        return json.load(f)


def append_rows_to_csv(
    path: str,
    rows: List[Dict],
    fieldnames: Optional[List[str]] = None,
) -> None:
    """Append rows to a CSV file, writing header only once.

    Args:
        path: CSV file path.
        rows: List of row dictionaries to append.
        fieldnames: Optional fixed column order. If omitted, uses keys of
            the first row.
    """
    if not rows:
        return

    if fieldnames is None:
        fieldnames = list(rows[0].keys())

    ensure_dir(os.path.dirname(os.path.abspath(path)) or ".")
    needs_header = (not os.path.exists(path)) or (os.path.getsize(path) == 0)

    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if needs_header:
            writer.writeheader()
        writer.writerows(rows)


def experiment_id(task_pair: str, readout: str, budget: float,
                  method: str, seed: int, **kwargs) -> str:
    """Generate a unique, human-readable experiment ID."""
    return f"{task_pair}__{readout}__b{budget:.2f}__{method}__s{seed}"


def results_path(results_dir: str, exp_id: str) -> str:
    """Standard path for an experiment's result file."""
    return os.path.join(results_dir, f"{exp_id}.json")


# -- Logging --------------------------------------------------

def log(msg: str, level: str = "info"):
    """Simple timestamped logging."""
    timestamp = datetime.now().strftime("%H:%M:%S")
    prefix = {"info": "[i]", "ok": "[ok]", "warn": "[!]", "err": "[x]"}.get(level, "*")
    print(f"  [{timestamp}] {prefix} {msg}")
