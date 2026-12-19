#!/usr/bin/env python3
"""
Extract and cache DINO / DINOv2 features for CUB-200-2011.

Usage:
    # Default (DINO ViT-B/16, D=768) — backward compatible
    python scripts_linear_attribute/extract_cub_features.py --cub_dir data/CUB_200_2011/CUB_200_2011

    # Smaller model (DINO ViT-S/16, D=384)
    python scripts_linear_attribute/extract_cub_features.py --cub_dir data/CUB_200_2011/CUB_200_2011 \
        --model dino_vits16

    # DINOv2 ViT-S/14 (D=384)
    python scripts_linear_attribute/extract_cub_features.py --cub_dir data/CUB_200_2011/CUB_200_2011 \
        --model dinov2_vits14

Cache files are saved with a model-specific name:
    cache/dino_cub_features.pt             (dino_vitb16, legacy default)
    cache/dino_cub_features_dino_vits16.pt
    cache/dino_cub_features_dinov2_vits14.pt

The output .pt file schema:
    {
        "train_features":  [N_train, D] float32,
        "train_labels":    [N_train]    int64,
        "test_features":   [N_test,  D] float32,
        "test_labels":     [N_test]     int64,
        "model_name":      str (timm name),
        "model_alias":     str (registry alias),
        "feature_dim":     int,
        "dataset":         "cub200",
    }
"""

import argparse
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

from src.backbone import (
    load_dino_backbone, extract_features,
    DINO_MODEL_REGISTRY, resolve_model, cache_path_for_model,
    DEFAULT_MODEL_ALIAS,
)
from src.data_cub import CUB200Dataset
from src.utils import get_device, log, ensure_dir


def parse_args():
    p = argparse.ArgumentParser(description="Extract DINO features for CUB-200-2011")
    p.add_argument("--cub_dir", required=True,
                   help="Path to CUB_200_2011/ directory (contains images.txt etc.)")
    p.add_argument("--output", default=None,
                   help="Output .pt cache path (default: auto from --model)")
    p.add_argument("--model", default=DEFAULT_MODEL_ALIAS,
                   choices=list(DINO_MODEL_REGISTRY.keys()),
                   help=f"DINO model alias (default: {DEFAULT_MODEL_ALIAS})")
    p.add_argument("--model_name", default=None,
                   help="Raw timm model name (advanced; overrides --model)")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--force", action="store_true",
                   help="Re-extract even if cache already exists")
    args = p.parse_args()

    if args.model_name is not None:
        args._timm_name = args.model_name
        args._alias = None
        if args.output is None:
            args.output = "cache/dino_cub_features.pt"
    else:
        info = resolve_model(args.model)
        args._timm_name = info["timm_name"]
        args._alias = args.model
        if args.output is None:
            args.output = cache_path_for_model(args.model, dataset="cub")

    return args


def main():
    args = parse_args()
    cache_path = Path(args.output)

    log(f"Model: {args._timm_name}  "
        f"(alias: {args._alias or 'none — raw timm name'})")
    log(f"Cache: {cache_path}")

    if cache_path.exists() and not args.force:
        log(f"Cache already exists at {cache_path}. Use --force to re-extract.", "ok")
        cache = torch.load(cache_path, weights_only=False)
        log(f"  train: {tuple(cache['train_features'].shape)}", "ok")
        log(f"  test:  {tuple(cache['test_features'].shape)}", "ok")
        return

    cub_dir = Path(args.cub_dir)
    if not cub_dir.exists():
        raise FileNotFoundError(
            f"CUB directory not found: {cub_dir}\n"
            "Download CUB-200-2011 from:\n"
            "  https://www.vision.caltech.edu/datasets/cub_200_2011/\n"
            "and extract so that CUB_200_2011/images.txt exists."
        )

    device = get_device()
    log(f"Loading backbone: {args._timm_name}")
    model = load_dino_backbone(args._timm_name, device)

    img_size = model.default_cfg.get("input_size", (3, 224, 224))[1]
    log(f"  input resolution: {img_size}×{img_size}", "ok")

    log("Building CUB-200-2011 train dataset...")
    trainset = CUB200Dataset(root=str(cub_dir), train=True, img_size=img_size)
    log(f"  {len(trainset)} training images")

    log("Building CUB-200-2011 test dataset...")
    testset = CUB200Dataset(root=str(cub_dir), train=False, img_size=img_size)
    log(f"  {len(testset)} test images")

    log("Extracting train features...")
    train_feats, train_labels = extract_features(
        model, trainset, batch_size=args.batch_size, device=device
    )

    log("Extracting test features...")
    test_feats, test_labels = extract_features(
        model, testset, batch_size=args.batch_size, device=device
    )

    cache_data = {
        "train_features": train_feats,
        "train_labels":   train_labels,
        "test_features":  test_feats,
        "test_labels":    test_labels,
        "model_name":     args._timm_name,
        "model_alias":    args._alias,
        "feature_dim":    int(train_feats.shape[1]),
        "dataset":        "cub200",
    }

    ensure_dir(str(cache_path.parent))
    torch.save(cache_data, cache_path)
    size_mb = cache_path.stat().st_size / 1e6
    log(f"Saved cache to {cache_path} ({size_mb:.1f} MB)", "ok")
    log(f"  feature_dim: {train_feats.shape[1]}", "ok")

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
