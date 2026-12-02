"""Full T-3DPS tri-modal training model with decoupled text-to-3D inference interface.

Training path:
  - 3D Geometric Encoder (DGC + NLSC + MSGF + CRFF) -> z_p, H_p
  - Auxiliary Single-View ViT Encoder               -> z_v, H_v  (training-only)
  - BERT Description Encoder                        -> z_t, H_t
  - Cross-Modal Encoder (t<->p, t<->v, v<->p)       -> fused descriptors (training-only)
  - Branch & fusion identity classifiers

Inference path (decoupled, ~100 ms online with cached 3D gallery):
  - encode_point_cloud(points) -> L2-normalised z_p in R^{256} (offline indexing)
  - encode_text(texts, device) -> L2-normalised z_t in R^{256} (online query)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cross_modal import T3DPSCrossModalEncoder
from .image_encoder import build_image_encoder
from .point_encoder import build_point_encoder
from .text_encoder import build_text_encoder


class T3DPSModel(nn.Module):
    """Tri-modal T-3DPS framework."""

    def __init__(
        self,
        num_classes: int,
        embed_dim: int = 256,
        point_backbone: str = "t3dps",
        image_backbone: str = "vit",
        text_backbone: str = "bert",
        bert_model_name: str = "bert-base-uncased",
        pretrained: bool = True,
        dgc_k: int = 16,
        msgf_scales: Sequence[int] = (8, 16, 32),
        point_hidden_dim: int = 256,
        se_reduction: int = 8,
        num_cross_tokens: int = 64,
        cross_num_heads: int = 4,
        use_msgf: bool = True,
        use_nlsc: bool = True,
        use_cross_modal: bool = True,
        max_text_len: int = 77,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.use_cross_modal = use_cross_modal

        self.point_encoder = build_point_encoder(
            name=point_backbone,
            in_channels=6,
            hidden_dim=point_hidden_dim,
            embed_dim=embed_dim,
            dgc_k=dgc_k,
            msgf_scales=msgf_scales,
            se_reduction=se_reduction,
            num_cross_tokens=num_cross_tokens,
            use_msgf=use_msgf,
            use_nlsc=use_nlsc,
            dropout=dropout,
        )
        self.text_encoder = build_text_encoder(
            name=text_backbone,
            embed_dim=embed_dim,
            model_name=bert_model_name,
            max_length=max_text_len,
            pretrained=pretrained,
        )
        # Training-only auxiliary single-view visual anchor
        self.image_encoder = build_image_encoder(
            name=image_backbone,
            embed_dim=embed_dim,
            pretrained=pretrained,
        )
        # Training-only cross-modal encoder
        self.cross_modal_encoder = (
            T3DPSCrossModalEncoder(embed_dim=embed_dim, num_heads=cross_num_heads, dropout=dropout)
            if use_cross_modal
            else None
        )

        # Shared identity classifier head over the 256-d latent space
        self.id_classifier = nn.Linear(embed_dim, num_classes)
        self.fusion_classifier = nn.Linear(embed_dim, num_classes) if use_cross_modal else None

    @torch.no_grad()
    def encode_point_cloud(self, points: torch.Tensor) -> torch.Tensor:
        """Offline 3D gallery encoding (decoupled from ViT and Cross-Modal Encoder)."""
        z_p, _ = self.point_encoder(points)
        return F.normalize(z_p, p=2, dim=-1)

    @torch.no_grad()
    def encode_text(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        """Online natural-language query encoding (decoupled from ViT and Cross-Modal Encoder)."""
        z_t, _, _ = self.text_encoder(texts, device=device)
        return F.normalize(z_t, p=2, dim=-1)

    def forward(
        self,
        points: torch.Tensor,
        texts: Sequence[str],
        images: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        device = points.device
        z_p, tokens_p = self.point_encoder(points)
        z_t, tokens_t, text_mask = self.text_encoder(texts, device=device)

        z_v: Optional[torch.Tensor] = None
        tokens_v: Optional[torch.Tensor] = None
        if images is not None and self.training:
            z_v, tokens_v = self.image_encoder(images)

        branch_logits: Dict[str, torch.Tensor] = {
            "p": self.id_classifier(z_p),
            "t": self.id_classifier(z_t),
        }
        if z_v is not None:
            branch_logits["v"] = self.id_classifier(z_v)

        fusion_logits: List[torch.Tensor] = []
        if self.training and self.use_cross_modal and self.cross_modal_encoder is not None and self.fusion_classifier is not None:
            fused = self.cross_modal_encoder(
                tokens_p=tokens_p,
                tokens_t=tokens_t,
                tokens_v=tokens_v,
                text_attn_mask=text_mask,
            )
            for feat in fused.values():
                fusion_logits.append(self.fusion_classifier(feat))

        return {
            "z_p": z_p,
            "z_v": z_v,
            "z_t": z_t,
            "branch_logits": branch_logits,
            "fusion_logits": fusion_logits,
        }
