"""Offline 3D gallery embedding indexer for T-3DPS (~100 ms online deployment mode).

Pre-encodes all 3D pedestrian gallery point clouds {P_j^g} into cached 256-d
L2-normalised vectors {z_j^p} saved as a single `.pt` archive for fast online
text-to-3D cosine similarity lookup via `eval.py --gallery_cache`.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.datasets import DummyT3DPSDataset, T3DPSGalleryDataset
from models.t3dps import T3DPSModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline cached 256-d 3D gallery embeddings")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--recon_tier", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--num_points", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--output_cache", type=str, default="outputs/gallery_256d.pt")
    parser.add_argument("--dummy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu" else "cpu")

    ckpt = torch.load(args.checkpoint, map_location="cpu") if args.checkpoint and os.path.isfile(args.checkpoint) else None
    margs = ckpt.get("model_args", {}) if ckpt else {}
    num_classes = int(ckpt.get("num_classes", 8)) if ckpt else 8

    model = T3DPSModel(
        num_classes=num_classes,
        embed_dim=int(cfg["model"]["embed_dim"]),
        point_backbone=margs.get("point_backbone", cfg["model"]["point_backbone"]),
        image_backbone=margs.get("image_backbone", cfg["model"]["image_backbone"]),
        text_backbone=margs.get("text_backbone", cfg["model"]["text_backbone"]),
        pretrained=False,
        use_msgf=bool(margs.get("use_msgf", True)),
        use_nlsc=bool(margs.get("use_nlsc", True)),
        use_cross_modal=bool(margs.get("use_cross_modal", True)),
    ).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    num_points = args.num_points or (256 if args.dummy else int(cfg["data"]["num_points"]))
    if args.dummy:
        ds = DummyT3DPSDataset(num_samples=32, num_classes=8, num_points=num_points)
    else:
        ds = T3DPSGalleryDataset(
            data_root=args.data_root or cfg["data"]["data_root"],
            dataset=args.dataset or cfg["data"]["dataset"],
            recon_tier=args.recon_tier or cfg["data"]["recon_tier"],
            split="test",
            num_points=num_points,
        )

    loader = DataLoader(ds, batch_size=int(cfg["eval"].get("batch_size", 64)), shuffle=False)
    feats, pids = [], []
    for batch in tqdm(loader, desc="Encoding 3D gallery cache"):
        pts = batch["point_cloud"].to(device)
        feats.append(model.encode_point_cloud(pts).cpu())
        pids.append(batch["person_id"].numpy())

    os.makedirs(os.path.dirname(args.output_cache) or ".", exist_ok=True)
    torch.save({"feats": torch.cat(feats, dim=0), "pids": np.concatenate(pids, axis=0)}, args.output_cache)
    print(f"Saved cached 256-d 3D gallery index -> {args.output_cache}")


if __name__ == "__main__":
    main()
