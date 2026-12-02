"""End-to-end tri-modal training script for T-3DPS.

Default training setup:
- Adam optimiser, cosine-annealed learning rate starting at 5e-5
- Batch size 64, 1,000 epochs
- Point cloud sampling density in {1024, 2048, 4096, 8192} (default 2048 optimal)
- Supports both HMR and PIFuHD reconstruction tiers, controlled 3D baselines
  (PointNet++, PointMLP, PointTransformer), and component ablations.
"""

from __future__ import annotations

import argparse
import os
import random
from typing import Dict

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.datasets import DummyT3DPSDataset, T3DPSTriModalDataset
from losses.t3dps_losses import T3DPSLoss
from models.t3dps import T3DPSModel


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train T-3DPS Tri-Modal Text-to-3D Person Retrieval")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--dataset", type=str, default=None, help="cuhk_pedes_3d | icfg_pedes_3d | rstpreid_3d")
    parser.add_argument("--recon_tier", type=str, default=None, help="hmr | pifuhd")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--num_points", type=int, default=None, help="1024 | 2048 | 4096 | 8192")
    parser.add_argument("--point_backbone", type=str, default=None, help="t3dps | pointnet2 | pointmlp | pointtransformer")
    parser.add_argument("--image_backbone", type=str, default=None, help="vit | resnet50")
    parser.add_argument("--text_backbone", type=str, default=None, help="bert | bilstm")
    parser.add_argument("--no_msgf", action="store_true", help="Ablation: disable MSGF multi-scale grouping")
    parser.add_argument("--no_nlsc", action="store_true", help="Ablation: disable NLSC global spatial context")
    parser.add_argument("--no_cross_modal", action="store_true", help="Ablation: disable cross-modal attention")
    parser.add_argument("--no_align_loss", action="store_true", help="Ablation: disable contrastive + triplet losses")
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output_dir", type=str, default="outputs/t3dps")
    parser.add_argument("--dummy", action="store_true", help="Zero-data synthetic smoke training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    seed = args.seed if args.seed is not None else int(cfg.get("seed", 42))
    set_seed(seed)

    dataset_name = args.dataset or cfg["data"]["dataset"]
    recon_tier = args.recon_tier or cfg["data"]["recon_tier"]
    data_root = args.data_root or cfg["data"]["data_root"]
    num_points = args.num_points or (256 if args.dummy else int(cfg["data"]["num_points"]))

    point_backbone = args.point_backbone or cfg["model"]["point_backbone"]
    image_backbone = args.image_backbone or cfg["model"]["image_backbone"]
    text_backbone = args.text_backbone or cfg["model"]["text_backbone"]
    use_msgf = (not args.no_msgf) and bool(cfg["model"].get("use_msgf", True))
    use_nlsc = (not args.no_nlsc) and bool(cfg["model"].get("use_nlsc", True))
    use_cross_modal = (not args.no_cross_modal) and bool(cfg["model"].get("use_cross_modal", True))
    pretrained = (not args.no_pretrained) and (not args.dummy) and bool(cfg["model"].get("pretrained", True))

    epochs = args.epochs or int(cfg["train"]["epochs"])
    batch_size = args.batch_size or (8 if args.dummy else int(cfg["train"]["batch_size"]))
    lr = args.lr or float(cfg["train"]["lr"])
    device = torch.device("cuda" if torch.cuda.is_available() and cfg.get("device", "cuda") != "cpu" else "cpu")

    if args.dummy:
        train_ds = DummyT3DPSDataset(
            num_samples=32,
            num_classes=8,
            num_points=num_points,
            image_size=int(cfg["data"]["image_size"]),
        )
        num_classes = train_ds.num_classes
    else:
        train_ds = T3DPSTriModalDataset(
            data_root=data_root,
            dataset=dataset_name,
            recon_tier=recon_tier,
            split="train",
            num_points=num_points,
            sampling_method=cfg["data"].get("sampling_method", "fps"),
            image_size=int(cfg["data"]["image_size"]),
            augment_3d=True,
        )
        num_classes = train_ds.num_classes

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0 if args.dummy else int(cfg["data"].get("num_workers", 4)),
        pin_memory=(device.type == "cuda"),
        drop_last=len(train_ds) >= batch_size,
    )

    model = T3DPSModel(
        num_classes=num_classes,
        embed_dim=int(cfg["model"]["embed_dim"]),
        point_backbone=point_backbone,
        image_backbone=image_backbone,
        text_backbone=text_backbone,
        bert_model_name=cfg["model"].get("bert_model_name", "bert-base-uncased"),
        pretrained=pretrained,
        dgc_k=int(cfg["model"].get("dgc_k", 16)),
        msgf_scales=tuple(cfg["model"].get("msgf_scales", [8, 16, 32])),
        point_hidden_dim=int(cfg["model"].get("point_hidden_dim", 256)),
        se_reduction=int(cfg["model"].get("se_reduction", 8)),
        num_cross_tokens=int(cfg["model"].get("num_cross_tokens", 64)),
        cross_num_heads=int(cfg["model"].get("cross_num_heads", 4)),
        use_msgf=use_msgf,
        use_nlsc=use_nlsc,
        use_cross_modal=use_cross_modal,
        max_text_len=int(cfg["data"].get("max_text_len", 77)),
        dropout=float(cfg["model"].get("dropout", 0.1)),
    ).to(device)

    criterion = T3DPSLoss(
        lambda_con=float(cfg["loss"]["lambda_con"]),
        lambda_tri=float(cfg["loss"]["lambda_tri"]),
        lambda_id=float(cfg["loss"]["lambda_id"]),
        lambda_fusion_id=float(cfg["loss"].get("lambda_fusion_id", 0.5)),
        temperature=float(cfg["loss"].get("temperature", 0.07)),
        triplet_margin=float(cfg["loss"].get("triplet_margin", 0.3)),
        use_align_loss=(not args.no_align_loss),
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        weight_decay=float(cfg["train"].get("weight_decay", 1e-4)),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(epochs, 1),
        eta_min=float(cfg["train"].get("min_lr", 1e-6)),
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        stats = {"total": 0.0, "con": 0.0, "tri": 0.0, "id": 0.0}
        steps = 0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False):
            points = batch["point_cloud"].to(device, non_blocking=True)
            images = batch["image"].to(device, non_blocking=True)
            texts = list(batch["text"])
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad()
            out = model(points=points, texts=texts, images=images)
            losses = criterion(
                z_p=out["z_p"],
                z_v=out["z_v"],
                z_t=out["z_t"],
                branch_logits=out["branch_logits"],
                labels=labels,
                fusion_logits=out["fusion_logits"],
            )
            losses["total"].backward()
            grad_clip = float(cfg["train"].get("grad_clip", 1.0))
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            for k in stats:
                stats[k] += float(losses[k].item())
            steps += 1

        scheduler.step()
        avg = {k: v / max(steps, 1) for k, v in stats.items()}
        print(
            f"[Epoch {epoch:04d}/{epochs:04d}] lr={scheduler.get_last_lr()[0]:.2e} "
            f"loss={avg['total']:.4f} (con={avg['con']:.4f}, tri={avg['tri']:.4f}, id={avg['id']:.4f})"
        )

        ckpt = {
            "epoch": epoch,
            "num_classes": num_classes,
            "model_args": {
                "point_backbone": point_backbone,
                "image_backbone": image_backbone,
                "text_backbone": text_backbone,
                "use_msgf": use_msgf,
                "use_nlsc": use_nlsc,
                "use_cross_modal": use_cross_modal,
            },
            "model_state_dict": model.state_dict(),
            "config": cfg,
        }
        torch.save(ckpt, os.path.join(args.output_dir, "last.pt"))
        if avg["total"] < best_loss:
            best_loss = avg["total"]
            torch.save(ckpt, os.path.join(args.output_dir, "best.pt"))

    print(f"T-3DPS training finished. Checkpoints saved to {args.output_dir}")


if __name__ == "__main__":
    main()
