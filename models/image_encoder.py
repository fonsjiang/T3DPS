"""Training-Only Pedestrian Single-View Encoders for T-3DPS.

- Primary: Vision Transformer (ViT-B/16) outputting patch tokens H_i^v and pooled
  embedding z_i^v = ReLU(W_v [AvgPool(H_i^v); MaxPool(H_i^v)] + b_v) in R^{256}.
- Ablation: ResNet-50 single-view replacement.

This branch operates exclusively during training as a semantic appearance bridge
and is completely removed during text-to-3D inference.
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ViTSingleViewEncoder(nn.Module):
    """ViT-B/16 training-only auxiliary image encoder."""

    def __init__(self, embed_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = models.vit_b_16(weights=weights)
        self.hidden_dim = self.vit.hidden_dim
        self.token_proj = nn.Linear(self.hidden_dim, embed_dim)
        self.pool_proj = nn.Linear(self.hidden_dim * 2, embed_dim)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Follow torchvision ViT forward up to encoder token output H_i^v
        x = self.vit._process_input(images)                              # [B, L_v, D]
        cls_tokens = self.vit.class_token.expand(x.size(0), -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        h_v = self.vit.encoder(x)                                        # [B, 1 + L_v, D]

        avg_p = h_v.mean(dim=1)
        max_p = h_v.max(dim=1).values
        z_v = F.relu(self.pool_proj(torch.cat([avg_p, max_p], dim=-1)))  # [B, 256]
        tokens_v = self.token_proj(h_v)                                  # [B, 1 + L_v, 256]
        return z_v, tokens_v


class ResNet50SingleViewEncoder(nn.Module):
    """ResNet-50 auxiliary single-view replacement for backbone ablation."""

    def __init__(self, embed_dim: int = 256, pretrained: bool = True) -> None:
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet50(weights=weights)
        self.stem_layers = nn.Sequential(
            net.conv1, net.bn1, net.relu, net.maxpool,
            net.layer1, net.layer2, net.layer3, net.layer4,
        )
        feat_dim = 2048
        self.token_proj = nn.Linear(feat_dim, embed_dim)
        self.pool_proj = nn.Linear(feat_dim * 2, embed_dim)

    def forward(self, images: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fmap = self.stem_layers(images)                                  # [B, 2048, H', W']
        h_v = fmap.flatten(2).transpose(1, 2)                            # [B, H'*W', 2048]
        avg_p = h_v.mean(dim=1)
        max_p = h_v.max(dim=1).values
        z_v = F.relu(self.pool_proj(torch.cat([avg_p, max_p], dim=-1)))
        tokens_v = self.token_proj(h_v)
        return z_v, tokens_v


def build_image_encoder(name: str = "vit", embed_dim: int = 256, pretrained: bool = True) -> nn.Module:
    key = name.lower()
    if key in ("vit", "vit_b_16"):
        return ViTSingleViewEncoder(embed_dim=embed_dim, pretrained=pretrained)
    if key in ("resnet50", "resnet"):
        return ResNet50SingleViewEncoder(embed_dim=embed_dim, pretrained=pretrained)
    raise ValueError(f"Unknown image backbone '{name}'. Choose from: vit, resnet50.")
