"""Tri-modal dataset interfaces for CUHK-PEDES-3D, ICFG-PEDES-3D, and RSTPReid-3D.

Supports:
- Tri-modal training tuples (text, single-view 2D image, reconstructed 3D point cloud, id)
- Decoupled test-time 3D gallery and text query datasets
- Both HMR (parametric) and PIFuHD (high-fidelity) reconstruction tiers
- Zero-data DummyT3DPSDataset for pipeline verification
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .transforms_3d import PointCloudAugmentor, normalize_unit_sphere, sample_point_cloud


ANN_CANDIDATES: Dict[str, Sequence[str]] = {
    "cuhk_pedes_3d": ("annotations.json", "reid_raw.json", "caption_all.json"),
    "icfg_pedes_3d": ("annotations.json", "ICFG-PEDES.json", "icfg_pedes.json"),
    "rstpreid_3d": ("annotations.json", "data_captions.json", "rstpreid.json"),
}


@dataclass
class T3DPSRecord:
    """Single paired pedestrian entry across text, 2D image, and reconstructed 3D point cloud."""

    person_id: int
    image_path: str
    pointcloud_path: str
    captions: List[str]
    split: str


def _load_point_cloud_file(path: str) -> np.ndarray:
    """Load an (M, 6) point cloud from .npy, .npz, .txt, or .ply."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        arr = np.load(path)
    elif ext == ".npz":
        data = np.load(path)
        arr = data["points"] if "points" in data else data[data.files[0]]
    elif ext in (".txt", ".xyz"):
        arr = np.loadtxt(path, dtype=np.float32)
    elif ext == ".ply":
        import trimesh  # type: ignore

        geom = trimesh.load(path)
        xyz = np.asarray(geom.vertices, dtype=np.float32)
        if hasattr(geom, "colors") and geom.colors is not None and len(geom.colors) == len(xyz):
            rgb = np.asarray(geom.colors[:, :3], dtype=np.float32) / 255.0
            arr = np.concatenate([xyz, rgb], axis=1)
        else:
            arr = xyz
    else:
        raise ValueError(f"Unsupported point cloud extension: {ext} ({path})")
    return np.asarray(arr, dtype=np.float32)


def _resolve_annotation_file(data_root: str, dataset: str) -> str:
    candidates = ANN_CANDIDATES.get(dataset.lower(), ("annotations.json",))
    for name in candidates:
        p = os.path.join(data_root, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        f"No annotation JSON found for '{dataset}' under '{data_root}'. Expected one of {list(candidates)}."
    )


def _resolve_image_file(data_root: str, rel_path: str) -> str:
    direct = os.path.join(data_root, rel_path)
    if os.path.isfile(direct):
        return direct
    return os.path.join(data_root, "imgs", rel_path)


def _resolve_pointcloud_file(data_root: str, item: Dict, recon_tier: str, rel_img_path: str) -> str:
    pc_rel = item.get("pc_path") or item.get(f"pc_path_{recon_tier}")
    if pc_rel:
        return pc_rel if os.path.isabs(pc_rel) else os.path.join(data_root, pc_rel)
    stem = os.path.splitext(rel_img_path)[0]
    for ext in (".npy", ".npz", ".ply"):
        cand = os.path.join(data_root, "pointclouds", recon_tier, stem + ext)
        if os.path.isfile(cand):
            return cand
    return os.path.join(data_root, "pointclouds", recon_tier, stem + ".npy")


def load_t3dps_records(
    data_root: str,
    dataset: str = "cuhk_pedes_3d",
    recon_tier: str = "pifuhd",
    split: str = "train",
) -> List[T3DPSRecord]:
    """Load identity-disjoint records for CUHK-PEDES-3D, ICFG-PEDES-3D, or RSTPReid-3D."""
    ann_path = _resolve_annotation_file(data_root, dataset)
    with open(ann_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    split_key = split.lower()
    records: List[T3DPSRecord] = []
    for item in raw:
        item_split = str(item.get("split", "train")).lower()
        if split_key != "all" and item_split != split_key:
            continue
        rel_img = item.get("file_path") or item.get("img_path")
        if not rel_img:
            continue
        captions = item.get("captions") or item.get("caption") or []
        if isinstance(captions, str):
            captions = [captions]
        records.append(
            T3DPSRecord(
                person_id=int(item["id"]),
                image_path=_resolve_image_file(data_root, rel_img),
                pointcloud_path=_resolve_pointcloud_file(data_root, item, recon_tier, rel_img),
                captions=[str(c) for c in captions if str(c).strip()],
                split=item_split,
            )
        )
    return records


def build_image_transform(image_size: int = 224, is_train: bool = True) -> transforms.Compose:
    ops = [transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.BICUBIC)]
    if is_train:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    ops.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    return transforms.Compose(ops)


class T3DPSTriModalDataset(Dataset):
    """Training dataset returning paired (text, single-view image, 3D point cloud, label)."""

    def __init__(
        self,
        data_root: str,
        dataset: str = "cuhk_pedes_3d",
        recon_tier: str = "pifuhd",
        split: str = "train",
        num_points: int = 2048,
        sampling_method: str = "fps",
        image_size: int = 224,
        augment_3d: bool = True,
    ) -> None:
        self.records = load_t3dps_records(data_root, dataset, recon_tier=recon_tier, split=split)
        self.num_points = num_points
        self.sampling_method = sampling_method
        self.img_transform = build_image_transform(image_size=image_size, is_train=(split == "train"))
        self.pc_augmentor = PointCloudAugmentor() if augment_3d and split == "train" else None

        unique_ids = sorted({r.person_id for r in self.records})
        self.id_to_label = {pid: idx for idx, pid in enumerate(unique_ids)}
        self.num_classes = len(unique_ids)

        self.samples: List[tuple[T3DPSRecord, str]] = []
        for rec in self.records:
            for cap in rec.captions or [""]:
                self.samples.append((rec, cap))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Dict[str, object]:
        rec, caption = self.samples[index]
        raw_pc = _load_point_cloud_file(rec.pointcloud_path)
        pc = normalize_unit_sphere(raw_pc)
        pc = sample_point_cloud(pc, num_points=self.num_points, method=self.sampling_method)
        if self.pc_augmentor is not None:
            pc = self.pc_augmentor(pc)

        img = Image.open(rec.image_path).convert("RGB")
        img_tensor = self.img_transform(img)

        return {
            "point_cloud": torch.from_numpy(pc).float(),  # [M, 6]
            "image": img_tensor,                          # [3, 224, 224]
            "text": caption,
            "label": self.id_to_label[rec.person_id],
            "person_id": rec.person_id,
        }


class T3DPSGalleryDataset(Dataset):
    """Decoupled inference-time 3D point-cloud gallery dataset (no 2D images required)."""

    def __init__(
        self,
        data_root: str,
        dataset: str = "cuhk_pedes_3d",
        recon_tier: str = "pifuhd",
        split: str = "test",
        num_points: int = 2048,
        sampling_method: str = "fps",
    ) -> None:
        self.records = load_t3dps_records(data_root, dataset, recon_tier=recon_tier, split=split)
        self.num_points = num_points
        self.sampling_method = sampling_method

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Dict[str, object]:
        rec = self.records[index]
        raw_pc = _load_point_cloud_file(rec.pointcloud_path)
        pc = normalize_unit_sphere(raw_pc)
        pc = sample_point_cloud(pc, num_points=self.num_points, method=self.sampling_method, seed=index)
        return {
            "point_cloud": torch.from_numpy(pc).float(),
            "person_id": rec.person_id,
            "pointcloud_path": rec.pointcloud_path,
        }


class T3DPSQueryDataset(Dataset):
    """Decoupled inference-time natural-language query dataset."""

    def __init__(
        self,
        data_root: str,
        dataset: str = "cuhk_pedes_3d",
        recon_tier: str = "pifuhd",
        split: str = "test",
    ) -> None:
        records = load_t3dps_records(data_root, dataset, recon_tier=recon_tier, split=split)
        self.queries: List[tuple[int, str]] = []
        for rec in records:
            for cap in rec.captions:
                self.queries.append((rec.person_id, cap))

    def __len__(self) -> int:
        return len(self.queries)

    def __getitem__(self, index: int) -> Dict[str, object]:
        pid, caption = self.queries[index]
        return {"text": caption, "person_id": pid}


class DummyT3DPSDataset(Dataset):
    """Zero-data synthetic tri-modal dataset for testing T-3DPS end-to-end."""

    SAMPLE_CAPTIONS = (
        "A man wearing a bright blue down jacket, grey trousers, and carrying a black backpack.",
        "A woman in a rose pink coat, dark jeans, and wearing a red beret.",
        "A pedestrian wearing a yellow hooded puffer jacket and black leggings.",
        "A person wearing a red windbreaker jacket, black pants, and white sneakers.",
    )

    def __init__(
        self,
        num_samples: int = 32,
        num_classes: int = 8,
        num_points: int = 256,
        image_size: int = 224,
    ) -> None:
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.num_points = num_points
        self.image_size = image_size

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, object]:
        pid = index % self.num_classes
        rng = np.random.default_rng(2000 + index)
        xyz = rng.normal(0.0, 0.35, size=(self.num_points, 3)).astype(np.float32)
        rgb = rng.uniform(0.0, 1.0, size=(self.num_points, 3)).astype(np.float32)
        pc = normalize_unit_sphere(np.concatenate([xyz, rgb], axis=1))
        gen = torch.Generator().manual_seed(3000 + index)
        img = torch.randn(3, self.image_size, self.image_size, generator=gen)
        caption = f"Identity {pid}: {self.SAMPLE_CAPTIONS[pid % len(self.SAMPLE_CAPTIONS)]}"
        return {
            "point_cloud": torch.from_numpy(pc),
            "image": img,
            "text": caption,
            "label": pid,
            "person_id": pid,
        }
