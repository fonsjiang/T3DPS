"""Controlled 3D point-cloud baseline backbones for T-3DPS benchmarking.

All baselines share the identical (z_p [B, 256], tokens [B, K_tok, 256]) interface
so the BERT text encoder, 256-d projection heads, training objectives, and optimiser
schedule remain strictly identical when benchmarking against T-3DPS:
- PointNetPlusPlusEncoder (Qi et al., 2017)
- PointMLPEncoder (Ma et al., 2022)
- PointTransformerEncoder (Zhao et al., 2021)
"""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .point_encoder import gather_neighbors, knn_indices


def _farthest_point_sample_torch(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """Batch Farthest Point Sampling in PyTorch. xyz: [B, N, 3] -> idx: [B, npoint]."""
    device = xyz.device
    bsz, n, _ = xyz.shape
    npoint = min(npoint, n)
    centroids = torch.zeros(bsz, npoint, dtype=torch.long, device=device)
    distance = torch.full((bsz, n), 1e10, device=device)
    farthest = torch.zeros(bsz, dtype=torch.long, device=device)
    batch_indices = torch.arange(bsz, dtype=torch.long, device=device)

    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].unsqueeze(1)
        dist = torch.sum((xyz - centroid) ** 2, dim=-1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, dim=-1).indices
    return centroids


def _index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    bsz = points.size(0)
    batch_idx = torch.arange(bsz, device=points.device).view(bsz, 1)
    return points[batch_idx, idx]


class _SetAbstractionLayer(nn.Module):
    """Single PointNet++ Set Abstraction layer using FPS + k-NN ball/local MLP pooling."""

    def __init__(self, npoint: int, k: int, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.npoint = npoint
        self.k = k
        self.mlp = nn.Sequential(
            nn.Linear(in_dim + 3, out_dim),
            nn.ReLU(inplace=True),
            nn.Linear(out_dim, out_dim),
        )
        self.bn = nn.BatchNorm1d(out_dim)

    def forward(self, xyz: torch.Tensor, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        fps_idx = _farthest_point_sample_torch(xyz, self.npoint)
        new_xyz = _index_points(xyz, fps_idx)                           # [B, S, 3]
        dist = torch.cdist(new_xyz, xyz, p=2.0)                         # [B, S, N]
        k_eff = min(self.k, xyz.size(1))
        knn_idx = dist.topk(k=k_eff, dim=-1, largest=False).indices     # [B, S, k]

        grouped_xyz = gather_neighbors(xyz, knn_idx) - new_xyz.unsqueeze(2)
        grouped_feat = gather_neighbors(feat, knn_idx)
        cat = torch.cat([grouped_xyz, grouped_feat], dim=-1)
        out = self.mlp(cat).max(dim=2).values                           # [B, S, out_dim]
        out = F.relu(self.bn(out.transpose(1, 2)).transpose(1, 2))
        return new_xyz, out


class PointNetPlusPlusEncoder(nn.Module):
    """Hierarchical Set-Abstraction PointNet++ baseline (G+L)."""

    def __init__(self, in_channels: int = 6, embed_dim: int = 256, num_cross_tokens: int = 64) -> None:
        super().__init__()
        self.sa1 = _SetAbstractionLayer(npoint=256, k=16, in_dim=in_channels, out_dim=128)
        self.sa2 = _SetAbstractionLayer(npoint=num_cross_tokens, k=16, in_dim=128, out_dim=embed_dim)
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 2, embed_dim),
            nn.BatchNorm1d(embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, embed_dim),
        )

    def forward(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xyz = points[:, :, :3]
        xyz1, f1 = self.sa1(xyz, points)
        _, f2 = self.sa2(xyz1, f1)
        pooled = torch.cat([f2.max(dim=1).values, f2.mean(dim=1)], dim=-1)
        return self.head(pooled), f2


class _GeometricAffineBlock(nn.Module):
    """PointMLP geometric affine normalization + residual MLP block."""

    def __init__(self, dim: int, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.alpha = nn.Parameter(torch.ones(1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))
        self.pre_mlp = nn.Sequential(nn.Linear(dim * 2, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.post_mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        idx = knn_indices(h, self.k)
        neigh = gather_neighbors(h, idx)
        diff = neigh - h.unsqueeze(2)
        std = diff.std(dim=(2, 3), keepdim=True).clamp(min=1e-5)
        normed = self.alpha * (diff / std) + self.beta
        agg = self.pre_mlp(torch.cat([normed, h.unsqueeze(2).expand_as(normed)], dim=-1)).max(dim=2).values
        return self.norm(h + self.post_mlp(agg))


class PointMLPEncoder(nn.Module):
    """PointMLP baseline (Ma et al., 2022) under identical 256-d retrieval interface."""

    def __init__(self, in_channels: int = 6, embed_dim: int = 256, num_cross_tokens: int = 64) -> None:
        super().__init__()
        self.num_cross_tokens = num_cross_tokens
        self.stem = nn.Sequential(nn.Linear(in_channels, 128), nn.ReLU(inplace=True), nn.Linear(128, embed_dim))
        self.block1 = _GeometricAffineBlock(embed_dim, k=16)
        self.block2 = _GeometricAffineBlock(embed_dim, k=16)
        self.head = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.ReLU(inplace=True), nn.Linear(embed_dim, embed_dim))

    def forward(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(points)
        h = self.block2(self.block1(h))
        pooled = torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=-1)
        tokens = F.adaptive_avg_pool1d(h.transpose(1, 2), output_size=self.num_cross_tokens).transpose(1, 2)
        return self.head(pooled), tokens


class _VectorAttentionLayer(nn.Module):
    """Local PointTransformer vector self-attention block with relative 3D positional encoding."""

    def __init__(self, dim: int, k: int = 16) -> None:
        super().__init__()
        self.k = k
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.pos_mlp = nn.Sequential(nn.Linear(3, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.attn_mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(inplace=True), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)

    def forward(self, xyz: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        idx = knn_indices(xyz, self.k)
        rel_pos = xyz.unsqueeze(2) - gather_neighbors(xyz, idx)
        delta = self.pos_mlp(rel_pos)

        q = self.q_proj(h).unsqueeze(2)
        k = gather_neighbors(self.k_proj(h), idx)
        v = gather_neighbors(self.v_proj(h), idx)
        weights = torch.softmax(self.attn_mlp(q - k + delta) / (h.size(-1) ** 0.5), dim=2)
        out = (weights * (v + delta)).sum(dim=2)
        return self.norm(h + out)


class PointTransformerEncoder(nn.Module):
    """PointTransformer baseline (Zhao et al., 2021) under identical 256-d interface."""

    def __init__(self, in_channels: int = 6, embed_dim: int = 256, num_cross_tokens: int = 64) -> None:
        super().__init__()
        self.num_cross_tokens = num_cross_tokens
        self.stem = nn.Sequential(nn.Linear(in_channels, 128), nn.ReLU(inplace=True), nn.Linear(128, embed_dim))
        self.layer1 = _VectorAttentionLayer(embed_dim, k=16)
        self.layer2 = _VectorAttentionLayer(embed_dim, k=16)
        self.head = nn.Sequential(nn.Linear(embed_dim * 2, embed_dim), nn.ReLU(inplace=True), nn.Linear(embed_dim, embed_dim))

    def forward(self, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xyz = points[:, :, :3]
        h = self.stem(points)
        h = self.layer2(xyz, self.layer1(xyz, h))
        pooled = torch.cat([h.max(dim=1).values, h.mean(dim=1)], dim=-1)
        tokens = F.adaptive_avg_pool1d(h.transpose(1, 2), output_size=self.num_cross_tokens).transpose(1, 2)
        return self.head(pooled), tokens
