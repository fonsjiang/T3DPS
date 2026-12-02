"""Cross-modal text-to-3D retrieval metrics (Rank@K and multi-positive mAP).

Computes cosine similarity ranking between BERT query embeddings
z_q^t and pre-encoded 3D pedestrian gallery embeddings {z_j^p}.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def cosine_similarity_matrix(query_feats: torch.Tensor, gallery_feats: torch.Tensor) -> torch.Tensor:
    q = F.normalize(query_feats.float(), p=2, dim=-1)
    g = F.normalize(gallery_feats.float(), p=2, dim=-1)
    return q @ g.t()


def compute_retrieval_metrics(
    query_feats: torch.Tensor,
    query_pids: Sequence[int] | np.ndarray | torch.Tensor,
    gallery_feats: torch.Tensor,
    gallery_pids: Sequence[int] | np.ndarray | torch.Tensor,
    ranks: Iterable[int] = (1, 5, 10),
) -> Dict[str, float]:
    """Compute Rank@1/5/10 (%) and multi-positive mAP (%)."""
    sim = cosine_similarity_matrix(query_feats, gallery_feats).cpu().numpy()
    q_ids = np.asarray(query_pids, dtype=np.int64)
    g_ids = np.asarray(gallery_pids, dtype=np.int64)

    order = np.argsort(-sim, axis=1)
    matches = (g_ids[order] == q_ids[:, None]).astype(np.int32)
    valid = matches.sum(axis=1) > 0
    if not np.any(valid):
        out = {f"R@{k}": 0.0 for k in ranks}
        out["mAP"] = 0.0
        return out

    matches = matches[valid]
    num_gallery = matches.shape[1]

    results: Dict[str, float] = {}
    for k in ranks:
        k_eff = min(int(k), num_gallery)
        results[f"R@{k}"] = float((matches[:, :k_eff].sum(axis=1) > 0).mean() * 100.0)

    rank_pos = np.arange(1, num_gallery + 1, dtype=np.float64)
    aps = []
    for row in matches:
        cum = np.cumsum(row)
        prec = cum / rank_pos
        aps.append(float((prec * row).sum() / max(int(row.sum()), 1)))
    results["mAP"] = float(np.mean(aps) * 100.0)
    return results
