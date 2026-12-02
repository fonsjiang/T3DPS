# T3DPS

# Text-based Three-dimensional Geometric Person Retrieval

[![Paper](https://img.shields.io/badge/Paper-EAAI-blue)](#citation)
[![License](https://img.shields.io/badge/License-Apache%202.0-green)](#license)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](#installation)

Official PyTorch implementation of **Text-based Three-dimensional Geometric Person Retrieval** (*Engineering Applications of Artificial Intelligence*, vol. 171, art. 114224, 2026, doi: [10.1016/j.engappai.2026.114224](https://doi.org/10.1016/j.engappai.2026.114224)).

---

## Highlights
- Pioneering integration of textual descriptions with synthesized 3D geometric pedestrian data for text-based person re-identification.
- Geometry-aware 3D encoder cascading **Dynamic Graph Convolution (DGC)**, **Non-Local Spatial Context (NLSC)**, **Multi-Scale Geometric Feature (MSGF)** grouping ($k \in \lbrace 8, 16, 32 \rbrace$), and **Channel Refinement & Feature Fusion (CRFF)** via shared Squeeze-and-Excitation.
- Training-only auxiliary single-view **ViT** branch and pairwise **Cross-Modal Encoder** that are removed at test time, enabling decoupled offline 3D gallery indexing and fast (~100 ms) online text-to-3D cosine similarity search.
- Extensive benchmarks across **CUHK-PEDES-3D**, **ICFG-PEDES-3D**, and **RSTPReid-3D** under both parametric **HMR** and high-fidelity **PIFuHD** reconstruction tiers, including zero-shot cross-dataset transfer.

---

## News
- **2026-02-18**: Repository initialized.
- **2026-12-02**: Released complete T-3DPS PyTorch codebase, controlled 3D baselines, offline gallery indexer, and dataset interfaces.

---

## Method Overview
<p align="center">
  <img src="t_3dps.png" width="85%">
</p>

---

## Results
<p align="center">
  <img src="Results.png" width="85%">
</p>

---

## Project Structure

```text
T3DPS/
├── configs/
│   └── default.yaml              # Complete training, sampling, ablation, and eval settings
├── data/
│   ├── README.md                 # Expected CUHK-PEDES-3D / ICFG-PEDES-3D / RSTPReid-3D schema
│   ├── __init__.py
│   ├── datasets.py               # Tri-modal training, 3D gallery, text query, and Dummy datasets
│   ├── reconstruct_3d.py         # Offline HMR/PIFuHD reconstruction hooks + Silhouette IoU QA
│   └── transforms_3d.py          # Unit-sphere norm, FPS/uniform sampling, 3D augmentations
├── losses/
│   ├── __init__.py
│   └── t3dps_losses.py           # Tri-modal Symmetric InfoNCE + Triplet (m=0.3) + 3-Branch ID
├── models/
│   ├── __init__.py
│   ├── baselines_3d.py           # Controlled 3D baselines: PointNet++, PointMLP, PointTransformer
│   ├── cross_modal.py            # Training-only pairwise Cross-Attention + Self-Attention + FFN
│   ├── image_encoder.py          # Training-only ViT single-view anchor (and ResNet-50 ablation)
│   ├── point_encoder.py          # DGC + NLSC + MSGF (k=8,16,32) + CRFF (Shared SE)
│   ├── t3dps.py                  # Full tri-modal model with decoupled text-to-3D inference API
│   └── text_encoder.py           # BERT-base description encoder (and BiLSTM ablation)
├── scripts/
│   └── build_gallery_cache.py    # Offline 3D gallery embedding indexing for ~100ms online search
├── utils/
│   ├── __init__.py
│   └── metrics.py                # Rank@1, Rank@5, Rank@10, and multi-positive mAP
├── train.py                      # End-to-end tri-modal training (supports all ablations/baselines)
├── eval.py                       # In-domain and 6-pair zero-shot cross-dataset evaluation
└── requirements.txt
```

---

## Environment
- OS: Linux/macOS/Windows
- Python: 3.9+
- PyTorch: 2.x
- CUDA: 11.x+ (optional, recommended)

---

## Installation
```bash
git clone https://github.com/fonsjiang/T3DPS.git
cd T3DPS

# (Recommended) create env
conda create -n t3dpr python=3.10 -y
conda activate t3dpr

# install deps
pip install -r requirements.txt
```

---

## Data Interface

No raw dataset or point-cloud files are included. See [`data/README.md`](data/README.md) for the expected directory structure, `.npy`/`.ply` $\mathbb{R}^6$ (`xyzrgb`) point-cloud format, and annotation JSON schema. Pass `--dummy` to any training/evaluation script for a zero-data verification run.

---

## Quick Start

### 1. Train Full T-3DPS (PIFuHD or HMR tier)
```bash
python train.py \
  --config configs/default.yaml \
  --dataset cuhk_pedes_3d \
  --recon_tier pifuhd \
  --data_root /path/to/CUHK-PEDES-3D \
  --num_points 2048 \
  --output_dir outputs/cuhk_pifuhd_t3dps
```

### 2. Evaluate In-Domain or Zero-Shot Cross-Dataset Transfer
```bash
# Example: CUHK-PEDES-3D -> ICFG-PEDES-3D zero-shot transfer
python eval.py \
  --config configs/default.yaml \
  --dataset icfg_pedes_3d \
  --recon_tier pifuhd \
  --data_root /path/to/ICFG-PEDES-3D \
  --checkpoint outputs/cuhk_pifuhd_t3dps/best.pt
```

### 3. Build Offline Cached 3D Gallery Index
```bash
python scripts/build_gallery_cache.py \
  --config configs/default.yaml \
  --dataset cuhk_pedes_3d \
  --recon_tier pifuhd \
  --data_root /path/to/CUHK-PEDES-3D \
  --checkpoint outputs/cuhk_pifuhd_t3dps/best.pt \
  --output_cache outputs/cuhk_gallery_256d.pt
```

### 4. Controlled Baselines & Ablations
```bash
# Controlled 3D backbone comparisons: pointnet2 | pointmlp | pointtransformer
python train.py --point_backbone pointnet2 --dummy --epochs 2

# Component ablations
python train.py --no_msgf --dummy --epochs 2
python train.py --no_cross_modal --dummy --epochs 2
python train.py --no_align_loss --dummy --epochs 2
python train.py --text_backbone bilstm --dummy --epochs 2
python train.py --image_backbone resnet50 --dummy --epochs 2
```

---

## Default Hyperparameters

| Parameter | Value |
| :--- | :--- |
| Shared Embedding Dimension ($d$) | `256` |
| Input Point Cloud | $\mathbb{R}^6$ (`xyzrgb`), unit sphere, `8192` archival / `2048` optimal |
| Multi-Scale $k$-NN (MSGF) | `k in {8, 16, 32}` |
| Auxiliary Image / Text Backbones | ViT-B/16 (train-only) / BERT-base |
| Objectives | $\lambda_{\mathrm{con}}\mathcal{L}_{\mathrm{con}} + \lambda_{\mathrm{tri}}\mathcal{L}_{\mathrm{tri}}\,(m=0.3) + \lambda_{\mathrm{id}}\mathcal{L}_{\mathrm{id}}$ |
| Optimiser & Schedule | Adam, cosine-annealed `lr = 5e-5` |
| Batch Size / Epochs | `64` / `1000` |
| 3D Augmentations | Random scaling, 3D rotation, Gaussian coordinate jitter |

---

## Citation

```bibtex
@article{jiang2026text,
  title={Text-based three-dimensional geometric person retrieval},
  author={Jiang, Fanzhi and Wang, Kexin and Ren, Hanchi and Li, Yiming and Zhang, Liumei and Hu, Yuanjiao and Xie, Xianghua and Yang, Su},
  journal={Engineering Applications of Artificial Intelligence},
  volume={171},
  pages={114224},
  year={2026},
  publisher={Elsevier},
  doi={10.1016/j.engappai.2026.114224}
}
```

## License

This project is released under the Apache License 2.0. See `LICENSE` for details.
