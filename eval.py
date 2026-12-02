"""Decoupled inference evaluation for T-3DPS (in-domain and 6-pair zero-shot transfer).

Inference protocol:
- Removes auxiliary single-view ViT and cross-modal encoder completely at test time
- Encodes 3D gallery point clouds offline (or loads cached 256-d embeddings)
- Encodes text queries online via BERT and ranks by cosine similarity
- Reports Rank@1, Rank@5, Rank@10, mAP, and average online query latency (ms).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import DummyT3DPSDataset, T3DPSGalleryDataset, T3DPSQueryDataset
from models.t3dps import T3DPSModel
from utils.metrics import compute_retrieval_metrics


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate T-3DPS text-to-3D pedestrian retrieval")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None)
    parser.add_argument("--recon_tier", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--num_points", type=int, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--gallery_cache", type=str, default=None, help="Pre-computed offline 3D gallery .pt cache")
    parser.add_argument("--save_results", type=str, default=None)
    parser.add_argument("--dummy", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu" else "cpu")

    ckpt = None
    num_classes = 8
    margs: Dict = {}
    if args.checkpoint and os.path.isfile(args.checkpoint):
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        num_classes = int(ckpt.get("num_classes", num_classes))
        margs = ckpt.get("model_args", {})

    model = T3DPSModel(
        num_classes=num_classes,
        embed_dim=int(cfg["model"]["embed_dim"]),
        point_backbone=margs.get("point_backbone", cfg["model"]["point_backbone"]),
        image_backbone=margs.get("image_backbone", cfg["model"]["image_backbone"]),
        text_backbone=margs.get("text_backbone", cfg["model"]["text_backbone"]),
        bert_model_name=cfg["model"].get("bert_model_name", "bert-base-uncased"),
        pretrained=(ckpt is None and not args.dummy),
        dgc_k=int(cfg["model"].get("dgc_k", 16)),
        msgf_scales=tuple(cfg["model"].get("msgf_scales", [8, 16, 32])),
        point_hidden_dim=int(cfg["model"].get("point_hidden_dim", 256)),
        se_reduction=int(cfg["model"].get("se_reduction", 8)),
        num_cross_tokens=int(cfg["model"].get("num_cross_tokens", 64)),
        cross_num_heads=int(cfg["model"].get("cross_num_heads", 4)),
        use_msgf=bool(margs.get("use_msgf", cfg["model"].get("use_msgf", True))),
        use_nlsc=bool(margs.get("use_nlsc", cfg["model"].get("use_nlsc", True))),
        use_cross_modal=bool(margs.get("use_cross_modal", cfg["model"].get("use_cross_modal", True))),
        max_text_len=int(cfg["data"].get("max_text_len", 77)),
    ).to(device)
    if ckpt is not None:
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()

    eval_bs = int(cfg["eval"].get("batch_size", 64))
    num_points = args.num_points or (256 if args.dummy else int(cfg["data"]["num_points"]))
    num_workers = 0 if args.dummy else int(cfg["data"].get("num_workers", 4))

    # 1. Load or compute offline 3D gallery embeddings {z_j^p}
    if args.gallery_cache and os.path.isfile(args.gallery_cache):
        cached = torch.load(args.gallery_cache, map_location="cpu")
        gallery_feats, gallery_pids = cached["feats"], cached["pids"]
    else:
        if args.dummy:
            gallery_ds = DummyT3DPSDataset(num_samples=32, num_classes=8, num_points=num_points)
        else:
            gallery_ds = T3DPSGalleryDataset(
                data_root=args.data_root or cfg["data"]["data_root"],
                dataset=args.dataset or cfg["data"]["dataset"],
                recon_tier=args.recon_tier or cfg["data"]["recon_tier"],
                split="test",
                num_points=num_points,
                sampling_method=cfg["data"].get("sampling_method", "fps"),
            )
        gallery_loader = DataLoader(gallery_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers)
        g_feats, g_pids = [], []
        for batch in tqdm(gallery_loader, desc="Indexing 3D gallery", leave=False):
            pts = batch["point_cloud"].to(device, non_blocking=True)
            g_feats.append(model.encode_point_cloud(pts).cpu())
            g_pids.append(batch["person_id"].numpy())
        gallery_feats = torch.cat(g_feats, dim=0)
        gallery_pids = np.concatenate(g_pids, axis=0)

    # 2. Online text query encoding + cosine similarity ranking
    if args.dummy:
        query_ds = DummyT3DPSDataset(num_samples=24, num_classes=8, num_points=num_points)
    else:
        query_ds = T3DPSQueryDataset(
            data_root=args.data_root or cfg["data"]["data_root"],
            dataset=args.dataset or cfg["data"]["dataset"],
            recon_tier=args.recon_tier or cfg["data"]["recon_tier"],
            split="test",
        )
    query_loader = DataLoader(query_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers)

    t0 = time.perf_counter()
    q_feats, q_pids = [], []
    for batch in tqdm(query_loader, desc="Encoding text queries", leave=False):
        q_feats.append(model.encode_text(list(batch["text"]), device=device).cpu())
        q_pids.append(batch["person_id"].numpy())
    query_feats = torch.cat(q_feats, dim=0)
    query_pids = np.concatenate(q_pids, axis=0)

    ranks = tuple(cfg["eval"].get("ranks", [1, 5, 10]))
    metrics = compute_retrieval_metrics(query_feats, query_pids, gallery_feats, gallery_pids, ranks=ranks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(len(query_pids), 1)
    metrics["avg_query_latency_ms"] = float(elapsed_ms)

    print("T-3DPS Evaluation Results:")
    for k in ranks:
        print(f"  Rank@{k:<2d}: {metrics[f'R@{k}']:.2f}%")
    print(f"  mAP    : {metrics['mAP']:.2f}%")
    print(f"  Online query latency: {elapsed_ms:.2f} ms/query")

    if args.save_results:
        os.makedirs(os.path.dirname(args.save_results) or ".", exist_ok=True)
        with open(args.save_results, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()
