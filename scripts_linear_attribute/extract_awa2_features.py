#!/usr/bin/env python3
"""
Extract backbone features for Animals with Attributes 2, mirroring
extract_cub_features.py (same registry aliases, same cache schema).

Cache schema (identical to the CUB cache):
    train_features [N, D], train_labels [N], test_features, test_labels,
    model_name, model_alias, feature_dim, dataset ("awa2"), class_names

Usage:
    python scripts_linear_attribute/extract_awa2_features.py --awa-dir data/Animals_with_Attributes2 \
        --model dino_vits16
"""
import argparse, os, sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # this folder: its own src/ and the sibling scripts

import torch

from src.backbone import (load_dino_backbone, extract_features, DINO_MODEL_REGISTRY,
                          resolve_model, DEFAULT_MODEL_ALIAS)
from src.data_awa2 import AwA2Dataset, load_classes
from src.utils import get_device, log, ensure_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--awa-dir", required=True)
    p.add_argument("--model", default=DEFAULT_MODEL_ALIAS, choices=list(DINO_MODEL_REGISTRY))
    p.add_argument("--output", default=None)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--split-seed", type=int, default=0)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    info = resolve_model(a.model)
    out = Path(a.output or f"cache/dino_awa2_features_{a.model}.pt")
    if out.exists() and not a.force:
        log(f"cache exists: {out} (use --force)", "ok"); return
    device = get_device()
    model = load_dino_backbone(info["timm_name"], device)
    img_size = model.default_cfg.get("input_size", (3, 224, 224))[1]
    tr = AwA2Dataset(a.awa_dir, train=True, img_size=img_size, test_frac=a.test_frac, split_seed=a.split_seed)
    te = AwA2Dataset(a.awa_dir, train=False, img_size=img_size, test_frac=a.test_frac, split_seed=a.split_seed)
    log(f"AwA2: {len(load_classes(a.awa_dir))} classes, {len(tr)} train / {len(te)} test images")
    trf, trl = extract_features(model, tr, a.batch_size, device)
    tef, tel = extract_features(model, te, a.batch_size, device)
    ensure_dir(str(out.parent))
    torch.save(dict(train_features=trf, train_labels=trl, test_features=tef, test_labels=tel,
                    model_name=info["timm_name"], model_alias=a.model, feature_dim=int(trf.shape[1]),
                    dataset="awa2", class_names=load_classes(a.awa_dir)), out)
    log(f"saved {out} ({out.stat().st_size / 1e6:.1f} MB)", "ok")


if __name__ == "__main__":
    main()
