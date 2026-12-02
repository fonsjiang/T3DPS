"""3D Pedestrian Geometric Encoder for T-3DPS.

Cascades four dedicated geometric modules over R^6 point clouds (xyz + projected rgb),
augmented with a coordinate-only (x, y, z) geometric skip pathway:
1. DGC  — Dynamic Graph Convolution
2. NLSC — Non-Local Spatial Context with Gaussian-kernel global affinity
3. MSGF — Multi-Scale Geometric Feature grouping across k in {8, 16, 32}
4. CRFF — Channel Refinement and Feature Fusion via Shared SE + summation +
          Max/Avg pooling + MLP into d = 256.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def knn_indices(features: torch.Tensor, k: int) -> torch.Tensor:
    """Compute dynamic k-NN indices in feature space using Euclidean distance.

    Args:
        features: [B, M, C]
        k: number of nearest neighbours
    Returns:
        idx: [B, M, k]
    """
    bsz, n_pts, _ = features.shape
    k_eff = min(k, n_pts)
    dist_sq = torch.cdist(features, features, p=2.0).pow(2)  # [B, M, M]
    _, idx = dist_sq.topk(k=k_eff, dim=-1, largest=False, sorted=False)
    return idx


def gather_neighbors(features: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """Gather neighbour features of shape [B, M, k, C] from features [B, M, C]."""
    bsz, n_pts, ch = features.shape
    k = idx.size(-1)
    batch_offsets = torch.arange(bsz, device=features.device).view(bsz, 1, 1) * n_pts
    flat_idx = (idx + batch_offsets).reshape(-1)
    gathered = features.reshape(bsz * n_pts, ch)[flat_idx]
    return gathered.view(bsz, n_pts, k, ch)


class DGCModule(nn.Module):
    """Dynamic Graph Convolution: h'_m = sigma(sum_{j in N_k(m)} theta(h_j - h_m) + phi(h_m))."""

    def __init__(self, in_dim: int, out_dim: int, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.theta = nn.Linear(in_dim, out_dim, bias=False)
        self.phi = nn.Linear(in_dim, out_dim, bias=True)
        self.bn = nn.BatchNorm1d(out_dim)
        self.act = nn.ReLU(inplace=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, M, C]
        idx = knn_indices(h, self.k)
        neigh = gather_neighbors(h, idx)                     # [B, M, k, C]
        edge_diff = neigh - h.unsqueeze(2)                   # [B, M, k, C]
        agg = self.theta(edge_diff).mean(dim=2)              # scaled sum/mean for stability
        out = agg + self.phi(h)                              # [B, M, out_dim]
        out = self.bn(out.transpose(1, 2)).transpose(1, 2)
        return self.act(out)


class NLSCModule(nn.Module):
    """Non-Local Spatial Context: global Gaussian-kernel pairwise affinity across M points."""

    def __init__(self, dim: int, inter_dim: int | None = None, tau: float = 1.0) -> None:
        super().__init__()
        inter = inter_dim or max(dim // 2, 64)
        self.embed_q = nn.Linear(dim, inter, bias=False)
        self.embed_k = nn.Linear(dim, inter, bias=False)
        self.psi = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.bn = nn.BatchNorm1d(dim)
        self.log_tau = nn.Parameter(torch.log(torch.tensor(float(tau))))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, M, C]
        q = self.embed_q(h)                                  # [B, M, C']
        k = self.embed_k(h)                                  # [B, M, C']
        v = self.psi(h)                                      # [B, M, C]

        # Gaussian kernel kappa(h_m, h_j) = exp(-||q_m - k_j||^2 / (2 * tau^2))
        dist_sq = torch.cdist(q, k, p=2.0).pow(2)            # [B, M, M]
        tau = self.log_tau.exp().clamp(min=0.1, max=10.0)
        attn = torch.softmax(-dist_sq / (2.0 * tau * tau * (q.size(-1) ** 0.5)), dim=-1)
        context = torch.bmm(attn, v)                         # [B, M, C]

        refined = self.out_proj(context)
        refined = self.bn(refined.transpose(1, 2)).transpose(1, 2)
        return F.relu(h + refined)


class SharedSEBlock(nn.Module):
    """Shared Squeeze-and-Excitation (SE) block recalibrating multi-scale point features."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B, M, C]
        u_s = feat.mean(dim=1)                               # Global average pooling over M points
        w_s = torch.sigmoid(self.fc2(F.relu(self.fc1(u_s)))) # [B, C]
        return feat * w_s.unsqueeze(1)


class MSGFModule(nn.Module):
    """Multi-Scale Geometric Feature grouping across k in {8, 16, 32} + Linear + BN."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        scales: Sequence[int] = (8, 16, 32),
    ) -> None:
        super().__init__()
        self.scales = tuple(scales)
        self.linears = nn.ModuleList([nn.Linear(in_dim * 2, out_dim) for _ in self.scales])
        self.bns = nn.ModuleList([nn.BatchNorm1d(out_dim) for _ in self.scales])

    def forward(self, h: torch.Tensor) -> list[torch.Tensor]:
        # h: [B, M, C]
        scale_outputs = []
        for s, linear, bn in zip(self.scales, self.linears, self.bns):
            idx = knn_indices(h, s)
            neigh = gather_neighbors(h, idx)                 # [B, M, s, C]
            rel = neigh - h.unsqueeze(2)
            # Local max + mean summary concatenating relative contour and centre context
            local_max = rel.max(dim=2).values
            combined = torch.cat([h, local_max], dim=-1)     # [B, M, 2C]
            proj = linear(combined)                          # [B, M, out_dim]
            proj = bn(proj.transpose(1, 2)).transpose(1, 2)
            scale_outputs.append(F.relu(proj))
        return scale_outputs


class CRFFModule(nn.Module):
    """Channel Refinement and Feature Fusion: Shared SE -> Linear+BN -> multi-scale addition."""

    def __init__(
        self,
        channels: int,
        num_scales: int = 3,
        se_reduction: int = 8,
    ) -> None:
        super().__init__()
        self.shared_se = SharedSEBlock(channels, reduction=se_reduction)
        self.post_linears = nn.ModuleList([nn.Linear(channels, channels) for _ in range(num_scales)])
        self.post_bns = nn.ModuleList([nn.BatchNorm1d(channels) for _ in range(num_scales)])

    def forward(self, scale_features: Sequence[torch.Tensor]) -> torch.Tensor:
        refined = []
        for feat, linear, bn in zip(scale_features, self.post_linears, self.post_bns):
            se_feat = self.shared_se(feat)
            out = linear(se_feat)
            out = bn(out.transpose(1, 2)).transpose(1, 2)
            refined.append(F.relu(out))
        return sum(refined)


class T3DPSPointEncoder(nn.Module):
    """Full T-3DPS 3D Pedestrian Geometric Encoder (DGC + NLSC + MSGF + CRFF + xyz bypass)."""

    def __init__(
        self,
        in_channels: int = 6,
        hidden_dim: int = 256,
        embed_dim: int = 256,
        dgc_k: int = 16,
        msgf_scales: Sequence[int] = (8, 16, 32),
        se_reduction: int = 8,
        num_cross_tokens: int = 64,
        use_msgf: bool = True,
        use_nlsc: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.use_msgf = use_msgf
        self.use_nlsc = use_nlsc
        self.num_cross_tokens = num_cross_tokens

        # Main R^6 (xyz + rgb) lifting MLP
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )
        self.input_bn = nn.BatchNorm1d(hidden_dim)

        # Dedicated coordinate-only (x, y, z) geometric skip pathway
        self.xyz_skip_proj = nn.Sequential(
            nn.Linear(3, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 2, hidden_dim),
        )

        # Stage 1: Dynamic Graph Convolution
        self.dgc = DGCModule(hidden_dim, hidden_dim, k=dgc_k)

        # Stage 2: Non-Local Spatial Context
        self.nlsc = NLSCModule(hidden_dim) if use_nlsc else nn.Identity()

        # Stage 3 & 4: Multi-Scale Geometric Feature + Channel Refinement & Feature Fusion
        if use_msgf:
            self.msgf = MSGFModule(hidden_dim, hidden_dim, scales=msgf_scales)
            self.crff = CRFFModule(hidden_dim, num_scales=len(msgf_scales), se_reduction=se_reduction)
        else:
            # Single-scale ablation (w/o MSGF)
            self.msgf = None
            self.crff = None
            self.single_scale_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(inplace=True),
            )

        # Global MaxPool + AvgPool -> ReLU -> BN -> MLP -> R^{256}
        self.pool_bn = nn.BatchNorm1d(hidden_dim * 2)
        self.head_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, embed_dim),
        )
        self.token_proj = nn.Linear(hidden_dim, embed_dim)

    def forward(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode [B, M, 6] point cloud into (z_p [B, embed_dim], H_p [B, K_tok, embed_dim])."""
        xyz = points[:, :, :3]
        h = self.input_proj(points)
        h = F.relu(self.input_bn(h.transpose(1, 2)).transpose(1, 2))

        h = self.dgc(h)
        h = self.nlsc(h)

        if self.use_msgf and self.msgf is not None and self.crff is not None:
            scale_feats = self.msgf(h)
            fused = self.crff(scale_feats)
        else:
            fused = self.single_scale_proj(h)

        # Add coordinate-only geometric skip representation
        fused = fused + self.xyz_skip_proj(xyz)              # [B, M, hidden_dim]

        # Global max + average pooling projection
        max_pool = fused.max(dim=1).values
        avg_pool = fused.mean(dim=1)
        f_cat = torch.cat([max_pool, avg_pool], dim=-1)      # [B, 2 * hidden_dim]
        z_p = self.head_mlp(self.pool_bn(F.relu(f_cat)))     # [B, embed_dim]

        # Compact local geometric token matrix H_i^p for training-only cross-modal attention
        tokens = self.token_proj(fused)                      # [B, M, embed_dim]
        if tokens.size(1) > self.num_cross_tokens:
            tokens = F.adaptive_avg_pool1d(
                tokens.transpose(1, 2),
                output_size=self.num_cross_tokens,
            ).transpose(1, 2)
        return z_p, tokens


def build_point_encoder(name: str, **kwargs) -> nn.Module:
    """Factory for T-3DPS point encoder and controlled 3D baselines."""
    from .baselines_3d import PointMLPEncoder, PointNetPlusPlusEncoder, PointTransformerEncoder

    key = name.lower()
    if key in ("t3dps", "ours"):
        return T3DPSPointEncoder(**kwargs)
    if key in ("pointnet2", "pointnet++"):
        return PointNetPlusPlusEncoder(
            in_channels=kwargs.get("in_channels", 6),
            embed_dim=kwargs.get("embed_dim", 256),
            num_cross_tokens=kwargs.get("num_cross_tokens", 64),
        )
    if key == "pointmlp":
        return PointMLPEncoder(
            in_channels=kwargs.get("in_channels", 6),
            embed_dim=kwargs.get("embed_dim", 256),
            num_cross_tokens=kwargs.get("num_cross_tokens", 64),
        )
    if key in ("pointtransformer", "point_transformer"):
        return PointTransformerEncoder(
            in_channels=kwargs.get("in_channels", 6),
            embed_dim=kwargs.get("embed_dim", 256),
            num_cross_tokens=kwargs.get("num_cross_tokens", 64),
        )
    raise ValueError(f"Unknown 3D point backbone '{name}'. Choose from: t3dps, pointnet2, pointmlp, pointtransformer.")
