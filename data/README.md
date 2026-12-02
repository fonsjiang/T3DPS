# T-3DPS Data Interface Specification

T-3DPS constructs three paired text–image–3D pedestrian benchmarks strictly preserving the identity-disjoint splits of **CUHK-PEDES**, **ICFG-PEDES**, and **RSTPReid**:

| Benchmark | IDs | 3D Instances | Texts | Reconstruction Tiers |
| :--- | ---: | ---: | ---: | :--- |
| `cuhk_pedes_3d` | 13,003 | 40,206 | 80,412 | `hmr` (SMPL) & `pifuhd` (with details) |
| `icfg_pedes_3d` | 4,102 | 54,522 | 54,522 | `hmr` & `pifuhd` |
| `rstpreid_3d` | 4,101 | 20,505 | 41,010 | `hmr` & `pifuhd` |

## Expected Directory Structure

```text
<data_root>/
├── annotations.json          # Or reid_raw.json / ICFG-PEDES.json / data_captions.json
├── imgs/                     # Source 2D pedestrian photographs (used during training only)
│   └── ...
└── pointclouds/
    ├── hmr/                  # Parametric SMPL point clouds (.npy or .ply, shape [M, 6])
    │   └── <rel_path_stem>.npy
    └── pifuhd/               # High-fidelity PIFuHD point clouds (.npy or .ply, shape [M, 6])
        └── <rel_path_stem>.npy
```

## Point Cloud Tensor Format

Each stored point cloud file (`.npy`, `.npz`, or `.ply`) holds an `(M, 6)` float32 array (`M` up to `8192`):
- Columns `0:3` — 3D spatial coordinates `(x, y, z)`
- Columns `3:6` — Weak-perspective projected vertex RGB colours `(r, g, b)` normalized in `[0, 1]`

At load time, `data/transforms_3d.py` normalizes `(x, y, z)` into a unit sphere and samples `num_points` (default `2048` optimal operating density).

## Annotation JSON Entry Schema

```json
[
  {
    "id": 1,
    "file_path": "CUHK01/0363004.png",
    "pc_path": "pointclouds/pifuhd/CUHK01/0363004.npy",
    "captions": [
      "A woman in a rose-pink coat and a red beret walking...",
      "The pedestrian wears dark pants and a light coat..."
    ],
    "split": "train"
  }
]
```
If `pc_path` is omitted, the loader automatically maps `file_path` to `<data_root>/pointclouds/<recon_tier>/<stem>.npy`.

## Offline Reconstruction & Silhouette IoU Quality Check

Use `data/reconstruct_3d.py` to integrate external HMR / PIFuHD checkpoints, back-project RGB vertex colours from source 2D crops, normalize to unit sphere, and evaluate reprojection-based Silhouette IoU against 2D foreground human segmentation masks.

## Zero-Data Dry Run

Pass `--dummy` to `train.py`, `eval.py`, or `scripts/build_gallery_cache.py` to test every module with synthetic in-memory point clouds, images, and captions.
