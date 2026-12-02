"""Point-cloud normalisation, sampling density selection, and 3D augmentations for T-3DPS.

Operations:
- Unit-sphere spatial normalisation preserving vertex RGB channels
- Sampling across {1024, 2048, 4096, 8192} points (FPS or uniform)
- 3D training augmentations: random anisotropic/isotropic scaling, 3D rotation,
  and Gaussian coordinate jitter.
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def normalize_unit_sphere(points: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Centre xyz coordinates at the centroid and scale into the unit sphere."""
    pts = np.asarray(points, dtype=np.float32).copy()
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"Expected point cloud of shape (M, >=3), got {pts.shape}")

    xyz = pts[:, :3]
    centroid = xyz.mean(axis=0, keepdims=True)
    xyz = xyz - centroid
    max_norm = float(np.linalg.norm(xyz, axis=1).max())
    xyz = xyz / max(max_norm, eps)
    pts[:, :3] = xyz

    if pts.shape[1] >= 6:
        rgb = pts[:, 3:6]
        if rgb.max() > 1.0:
            rgb = rgb / 255.0
        pts[:, 3:6] = np.clip(rgb, 0.0, 1.0)
    elif pts.shape[1] == 3:
        zeros_rgb = np.zeros((pts.shape[0], 3), dtype=np.float32)
        pts = np.concatenate([pts, zeros_rgb], axis=1)
    return pts[:, :6]


def farthest_point_sample_numpy(xyz: np.ndarray, num_points: int, rng: np.random.Generator) -> np.ndarray:
    """Iterative Farthest Point Sampling (FPS) returning selected vertex indices."""
    n = xyz.shape[0]
    if n <= num_points:
        extra = rng.choice(n, size=num_points - n, replace=True) if n < num_points else np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(n, dtype=np.int64), extra])

    centroids = np.zeros(num_points, dtype=np.int64)
    distances = np.full(n, np.inf, dtype=np.float32)
    farthest = int(rng.integers(0, n))
    for i in range(num_points):
        centroids[i] = farthest
        ref = xyz[farthest]
        dist = np.sum((xyz - ref) ** 2, axis=1)
        distances = np.minimum(distances, dist)
        farthest = int(np.argmax(distances))
    return centroids


def sample_point_cloud(
    points: np.ndarray,
    num_points: int = 2048,
    method: str = "fps",
    seed: int | None = None,
) -> np.ndarray:
    """Resample an (M, 6) point cloud to exactly `num_points` vertices."""
    rng = np.random.default_rng(seed)
    n = points.shape[0]
    if n == num_points:
        return points.astype(np.float32)

    if method == "fps" and n > num_points:
        # Sub-pool to 4x target if raw cloud is very large to keep CPU FPS fast
        pool_pts = points
        if n > num_points * 4:
            pre_idx = rng.choice(n, size=num_points * 4, replace=False)
            pool_pts = points[pre_idx]
        idx = farthest_point_sample_numpy(pool_pts[:, :3], num_points, rng)
        return pool_pts[idx].astype(np.float32)

    replace = n < num_points
    idx = rng.choice(n, size=num_points, replace=replace)
    return points[idx].astype(np.float32)


class PointCloudAugmentor:
    """Training-time 3D augmentations: random scale, rotation, and Gaussian jitter."""

    def __init__(
        self,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        rot_deg: float = 15.0,
        jitter_std: float = 0.01,
        jitter_clip: float = 0.03,
    ) -> None:
        self.scale_range = scale_range
        self.rot_deg = rot_deg
        self.jitter_std = jitter_std
        self.jitter_clip = jitter_clip

    def __call__(self, points: np.ndarray) -> np.ndarray:
        pts = points.copy()
        xyz = pts[:, :3]

        # 1. Random 3D scaling
        scale = np.random.uniform(self.scale_range[0], self.scale_range[1], size=(1, 3)).astype(np.float32)
        xyz = xyz * scale

        # 2. Random 3D rotation (primarily yaw around vertical Y-axis + mild pitch/roll)
        yaw = math.radians(np.random.uniform(-self.rot_deg, self.rot_deg))
        pitch = math.radians(np.random.uniform(-self.rot_deg * 0.35, self.rot_deg * 0.35))
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        rot_y = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
        rot_x = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
        xyz = xyz @ (rot_y @ rot_x).T

        # 3. Gaussian coordinate jitter
        noise = np.clip(
            np.random.normal(0.0, self.jitter_std, size=xyz.shape),
            -self.jitter_clip,
            self.jitter_clip,
        ).astype(np.float32)
        xyz = xyz + noise

        pts[:, :3] = xyz
        return pts
