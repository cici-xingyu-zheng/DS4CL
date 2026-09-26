"""
Backbone module: ViT-B/16 feature extraction with caching.

Extracts the 768-d CLS-token embedding of timm's `vit_base_patch16_224`
(supervised; with the pinned timm this resolves to the augreg2_in21k_ft_in1k
weights, not DINO, despite the cache file name) for all CIFAR-100 images and
saves it to disk. Subsequent experiments load from the cache -- no GPU needed.

Usage:
    python -m src.backbone --output cache/dino_features.pt
"""

from pathlib import Path
from typing import Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .utils import get_device, log


def load_backbone(model_name: str = "vit_base_patch16_224",
                       device: torch.device = None) -> nn.Module:
    """Load a pretrained timm ViT as a feature extractor.
    
    Returns a model that maps [B, 3, 224, 224] -> [B, 768].
    """
    import timm
    
    if device is None:
        device = get_device()
    
    model = timm.create_model(model_name, pretrained=True, num_classes=0)
    # num_classes=0 removes the classification head, returning the CLS token embedding
    model = model.to(device)
    model.eval()
    
    log(f"Loaded {model_name} -> feature dim {model.num_features}", "ok")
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
    """Extract backbone features for all of CIFAR-100 and cache to disk.
    
    Returns dict with keys: train_features, train_labels, test_features, test_labels
    """
    cache_file = Path(cache_path)
    
    if cache_file.exists() and not force:
        log(f"Loading cached features from {cache_path}", "ok")
        return torch.load(cache_path, weights_only=False)
    
    from .data import load_cifar100
    
    log("Downloading / loading CIFAR-100...")
    trainset, testset = load_cifar100(data_dir)
    
    log("Loading backbone...")
    device = get_device()
    model = load_backbone(model_name, device)
    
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