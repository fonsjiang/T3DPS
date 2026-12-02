"""Training-Only T-3DPS Cross-Modal Encoder.

Aligns all three modality pairs during training via:
  1. Multi-head Cross-Attention + residual LayerNorm
  2. Multi-head Self-Attention + Feed-Forward Network + residual LayerNorm

Pairs aligned during training:
  - text (Q)  <-> point cloud (K, V)
  - text (Q)  <-> single-view image (K, V)
  - image (Q) <-> point cloud (K, V)

This module is removed completely during decoupled online text-to-3D inference.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class PairwiseCrossModalBlock(nn.Module):
    """Single pairwise Cross-Attention -> Self-Attention -> FFN alignment block."""

    def __init__(self, dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(
        self,
        query_tokens: torch.Tensor,
        kv_tokens: torch.Tensor,
        query_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Align query tokens [B, L_q, D] against key/value tokens [B, L_kv, D]."""
        cross_out, _ = self.cross_attn(query=query_tokens, key=kv_tokens, value=kv_tokens, need_weights=False)
        h_cross = self.norm1(query_tokens + cross_out)

        self_out, _ = self.self_attn(
            query=h_cross,
            key=h_cross,
            value=h_cross,
            key_padding_mask=query_padding_mask,
            need_weights=False,
        )
        h_fusion = self.norm2(h_cross + self.ffn(self_out))

        if query_padding_mask is not None:
            valid = (~query_padding_mask).unsqueeze(-1).float()
            pooled = (h_fusion * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        else:
            pooled = h_fusion.mean(dim=1)
        return pooled


class T3DPSCrossModalEncoder(nn.Module):
    """Tri-modal pairwise cross-attention alignment head active during training only."""

    def __init__(self, embed_dim: int = 256, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.text_to_point = PairwiseCrossModalBlock(embed_dim, num_heads=num_heads, dropout=dropout)
        self.text_to_image = PairwiseCrossModalBlock(embed_dim, num_heads=num_heads, dropout=dropout)
        self.image_to_point = PairwiseCrossModalBlock(embed_dim, num_heads=num_heads, dropout=dropout)

    def forward(
        self,
        tokens_p: torch.Tensor,
        tokens_t: torch.Tensor,
        tokens_v: Optional[torch.Tensor] = None,
        text_attn_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        text_pad_mask = (text_attn_mask == 0) if text_attn_mask is not None else None
        fused: Dict[str, torch.Tensor] = {
            "t2p": self.text_to_point(tokens_t, tokens_p, query_padding_mask=text_pad_mask),
        }
        if tokens_v is not None:
            fused["t2v"] = self.text_to_image(tokens_t, tokens_v, query_padding_mask=text_pad_mask)
            fused["v2p"] = self.image_to_point(tokens_v, tokens_p, query_padding_mask=None)
        return fused
