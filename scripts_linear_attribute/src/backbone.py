"""
Backbone module: DINO / DINOv2 feature extraction with caching.

Extracts penultimate-layer (CLS token) features and saves them to disk.
Subsequent experiments load from cache -- no GPU needed.

Supports multiple backbone variants via a model registry (short aliases
like "dino_vits16" resolve to the corresponding timm model name).
"""

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import get_device, ensure_dir, log


# -- Model registry -----------------------------------------------------------

DINO_MODEL_REGISTRY: Dict[str, Dict] = {
    "dino_vits16": {
        "timm_name": "vit_small_patch16_224",
        "feature_dim": 384,
    },
    "dino_vits8": {
        "timm_name": "vit_small_patch8_224",
        "feature_dim": 384,
    },
    "dino_vitb16": {
        "timm_name": "vit_base_patch16_224",
        "feature_dim": 768,
    },
    "dino_vitb8": {
        "timm_name": "vit_base_patch8_224",
        "feature_dim": 768,
    },
    "dinov2_vits14": {
        "timm_name": "vit_small_patch14_dinov2",
        "feature_dim": 384,
    },
    "dinov2_vitb14": {
        "timm_name": "vit_base_patch14_dinov2",
        "feature_dim": 768,
    },
    "dinov2_vitl14": {
        "timm_name": "vit_large_patch14_dinov2",
        "feature_dim": 1024,
    },
}

DEFAULT_MODEL_ALIAS = "dino_vitb16"


def resolve_model(alias: str) -> Dict:
    """Look up a short alias in the registry.

    Returns dict with 'timm_name' and 'feature_dim'.
    """
    if alias not in DINO_MODEL_REGISTRY:
        valid = ", ".join(sorted(DINO_MODEL_REGISTRY.keys()))
        raise KeyError(f"Unknown model alias '{alias}'. Valid: {valid}")
    return DINO_MODEL_REGISTRY[alias]


def cache_path_for_model(
    alias: Optional[str],
    dataset: str = "cub",
    cache_dir: str = "cache",
) -> str:
    """Return the canonical cache path for a given model alias.

    The default alias (dino_vitb16) maps to the legacy path without
    a suffix for backward compatibility.
    """
    if alias is None or alias == DEFAULT_MODEL_ALIAS:
        return f"{cache_dir}/dino_{dataset}_features.pt"
    return f"{cache_dir}/dino_{dataset}_features_{alias}.pt"


def add_model_args(parser, dataset: str = "cub") -> None:
    """Add --model and --cache arguments to an argparse parser."""
    legacy_default = f"cache/dino_{dataset}_features.pt"
    parser.add_argument(
        "--model", default=None,
        choices=list(DINO_MODEL_REGISTRY.keys()),
        help=f"DINO model alias (determines cache path). "
             f"Choices: {', '.join(sorted(DINO_MODEL_REGISTRY.keys()))}",
    )
    parser.add_argument(
        "--cache", default=None,
        help=f"Explicit cache path override "
             f"(default: auto from --model, or {legacy_default})",
    )


def resolve_cache_args(args, dataset: str = "cub") -> str:
    """Resolve the effective cache path from parsed args.

    Priority: explicit --cache > --model-derived path > legacy default.
    Also sets args._model_info for downstream feature-dim checks.
    """
    args._model_info = None
    if args.cache is not None:
        if args.model is not None:
            args._model_info = resolve_model(args.model)
        return args.cache
    if args.model is not None:
        args._model_info = resolve_model(args.model)
        return cache_path_for_model(args.model, dataset=dataset)
    return cache_path_for_model(None, dataset=dataset)


# -- Backbone loading ---------------------------------------------------------

def load_dino_backbone(model_name: str = "vit_base_patch16_224",
                       device: torch.device = None) -> nn.Module:
    """Load a pretrained DINO backbone as a feature extractor.

    ``model_name`` can be a registry alias (e.g. "dino_vits16") or a raw
    timm model name.  Returns a model that maps [B, 3, H, H] -> [B, D].
    """
    import timm

    if device is None:
        device = get_device()

    timm_name = model_name
    if model_name in DINO_MODEL_REGISTRY:
        timm_name = DINO_MODEL_REGISTRY[model_name]["timm_name"]

    model = timm.create_model(timm_name, pretrained=True, num_classes=0)
    model = model.to(device)
    model.eval()

    log(f"Loaded {timm_name} → feature dim {model.num_features}", "ok")
    return model


@torch.no_grad()
def extract_features(
    model: nn.Module,
    dataset,
    batch_size: int = 128,
    device: torch.device = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract features for an entire dataset.
    
    Args:
        model: Feature extractor (backbone with head removed)
        dataset: torchvision dataset with (image, label) pairs
        batch_size: Batch size for forward passes
        device: Compute device
    
    Returns:
        features: [N, D] float32 tensor (on CPU)
        labels:   [N] int64 tensor (on CPU)
    """
    if device is None:
        device = next(model.parameters()).device
    
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0, pin_memory=False)
    
    all_features = []
    all_labels = []
    
    n_batches = len(loader)
    for i, (images, labels) in enumerate(loader):
        images = images.to(device)
        feats = model(images)         # [B, D]
        all_features.append(feats.cpu())
        all_labels.append(labels)
        
        if (i + 1) % 20 == 0 or (i + 1) == n_batches:
            log(f"Extracted {i+1}/{n_batches} batches")
    
    features = torch.cat(all_features, dim=0)   # [N, D]
    labels = torch.cat(all_labels, dim=0)        # [N]
    
    log(f"Features: {features.shape}, Labels: {labels.shape}", "ok")
    return features, labels


def extract_and_cache(
    data_dir: str = "./data",
    cache_path: str = "./cache/dino_features.pt",
    model_name: str = "vit_base_patch16_224",
    batch_size: int = 128,
    force: bool = False,
) -> dict:
    """Extract DINO features for all of CIFAR-100 and cache to disk.
    
    Returns dict with keys: train_features, train_labels, test_features, test_labels
    """
    cache_file = Path(cache_path)
    
    if cache_file.exists() and not force:
        log(f"Loading cached features from {cache_path}", "ok")
        return torch.load(cache_path, weights_only=False)
    
    from .data import load_cifar100
    
    log("Downloading / loading CIFAR-100...")
    trainset, testset = load_cifar100(data_dir)
    
    log("Loading DINO backbone...")
    device = get_device()
    model = load_dino_backbone(model_name, device)
    
    log("Extracting train features...")
    train_feats, train_labels = extract_features(model, trainset, batch_size, device)
    
    log("Extracting test features...")
    test_feats, test_labels = extract_features(model, testset, batch_size, device)
    
    cache_data = {
        "train_features": train_feats,
        "train_labels": train_labels,
        "test_features": test_feats,
        "test_labels": test_labels,
        "model_name": model_name,
        "feature_dim": train_feats.shape[1],
    }
    
    import os
    os.makedirs(cache_file.parent, exist_ok=True)
    torch.save(cache_data, cache_path)
    log(f"Cached features to {cache_path} ({cache_file.stat().st_size / 1e6:.1f} MB)", "ok")
    
    # Free GPU memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    return cache_data

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Extract and cache backbone features")
    parser.add_argument("--dataset", default="cifar100")
    parser.add_argument("--output", default="cache/dino_features.pt")
    parser.add_argument("--data_dir", default="./data")
    parser.add_argument("--model_name", default="vit_base_patch16_224")
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.dataset.lower() != "cifar100":
        raise ValueError("Only cifar100 is currently supported.")

    extract_and_cache(
        data_dir=args.data_dir,
        cache_path=args.output,
        model_name=args.model_name,
        batch_size=args.batch_size,
        force=args.force,
    )