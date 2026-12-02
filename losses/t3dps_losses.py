"""Tri-modal contrastive, triplet, and identity losses for T-3DPS.

Objectives:
- Tri-Modal Symmetric InfoNCE across all three modality pairs {p, v}, {p, t}, {v, t}
- Identity-aware batch-hard triplet loss (margin m = 0.3)
- Averaged cross-entropy identity loss across all three branches (plus optional
  auxiliary supervision on the training-only cross-modal fusion descriptors).
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class TriModalSymmetricInfoNCE(nn.Module):
    """Symmetric InfoNCE summed over all three modality pairs {p, v, t}."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def _pair_nce(self, z_a: torch.Tensor, z_b: torch.Tensor) -> torch.Tensor:
        a = F.normalize(z_a, p=2, dim=-1)
        b = F.normalize(z_b, p=2, dim=-1)
        logits = (a @ b.t()) / self.temperature
        targets = torch.arange(a.size(0), device=a.device)
        loss_ab = F.cross_entropy(logits, targets)
        loss_ba = F.cross_entropy(logits.t(), targets)
        return 0.5 * (loss_ab + loss_ba)

    def forward(
        self,
        z_p: torch.Tensor,
        z_v: Optional[torch.Tensor],
        z_t: torch.Tensor,
    ) -> torch.Tensor:
        loss = self._pair_nce(z_p, z_t)
        if z_v is not None:
            loss = loss + self._pair_nce(z_p, z_v) + self._pair_nce(z_t, z_v)
        return loss


class CrossModalBatchHardTripletLoss(nn.Module):
    """Identity-aware cross-modal triplet loss with margin m = 0.3."""

    def __init__(self, margin: float = 0.3) -> None:
        super().__init__()
        self.margin = margin

    def _directional_triplet(
        self,
        anchor: torch.Tensor,
        target: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        a = F.normalize(anchor, p=2, dim=-1)
        b = F.normalize(target, p=2, dim=-1)
        dist = 1.0 - (a @ b.t())  # Cosine distance in [0, 2]

        same_id = labels.unsqueeze(1) == labels.unsqueeze(0)
        diff_id = ~same_id

        losses = []
        for i in range(a.size(0)):
            if not same_id[i].any() or not diff_id[i].any():
                continue
            hardest_pos = dist[i][same_id[i]].max()
            hardest_neg = dist[i][diff_id[i]].min()
            losses.append(F.relu(self.margin + hardest_pos - hardest_neg))
        if not losses:
            return a.new_tensor(0.0)
        return torch.stack(losses).mean()

    def forward(
        self,
        z_p: torch.Tensor,
        z_v: Optional[torch.Tensor],
        z_t: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        l_tp = 0.5 * (
            self._directional_triplet(z_t, z_p, labels)
            + self._directional_triplet(z_p, z_t, labels)
        )
        if z_v is None:
            return l_tp
        l_pv = 0.5 * (
            self._directional_triplet(z_p, z_v, labels)
            + self._directional_triplet(z_v, z_p, labels)
        )
        l_tv = 0.5 * (
            self._directional_triplet(z_t, z_v, labels)
            + self._directional_triplet(z_v, z_t, labels)
        )
        return (l_tp + l_pv + l_tv) / 3.0


class T3DPSLoss(nn.Module):
    """Composite T-3DPS objective: lambda_con*L_con + lambda_tri*L_tri + lambda_id*L_id."""

    def __init__(
        self,
        lambda_con: float = 1.0,
        lambda_tri: float = 1.0,
        lambda_id: float = 1.0,
        lambda_fusion_id: float = 0.5,
        temperature: float = 0.07,
        triplet_margin: float = 0.3,
        use_align_loss: bool = True,
    ) -> None:
        super().__init__()
        self.lambda_con = lambda_con
        self.lambda_tri = lambda_tri
        self.lambda_id = lambda_id
        self.lambda_fusion_id = lambda_fusion_id
        self.use_align_loss = use_align_loss
        self.con_loss = TriModalSymmetricInfoNCE(temperature=temperature)
        self.tri_loss = CrossModalBatchHardTripletLoss(margin=triplet_margin)
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self,
        z_p: torch.Tensor,
        z_v: Optional[torch.Tensor],
        z_t: torch.Tensor,
        branch_logits: Dict[str, torch.Tensor],
        labels: torch.Tensor,
        fusion_logits: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        # Averaged identity classification loss across active branches {p, v, t}
        id_terms = [self.ce(logits, labels) for logits in branch_logits.values()]
        l_id = sum(id_terms) / max(len(id_terms), 1)

        if fusion_logits:
            l_fus = sum(self.ce(logits, labels) for logits in fusion_logits) / len(fusion_logits)
        else:
            l_fus = z_p.new_tensor(0.0)

        if self.use_align_loss:
            l_con = self.con_loss(z_p, z_v, z_t)
            l_tri = self.tri_loss(z_p, z_v, z_t, labels)
        else:
            # Ablation: disable contrastive and triplet alignment losses
            l_con = z_p.new_tensor(0.0)
            l_tri = z_p.new_tensor(0.0)

        total = (
            self.lambda_con * l_con
            + self.lambda_tri * l_tri
            + self.lambda_id * l_id
            + self.lambda_fusion_id * l_fus
        )
        return {
            "total": total,
            "con": l_con.detach(),
            "tri": l_tri.detach(),
            "id": l_id.detach(),
            "fusion_id": l_fus.detach(),
        }
