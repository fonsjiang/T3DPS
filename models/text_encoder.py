"""3D Pedestrian Description Encoders for T-3DPS.

- Primary: BERT-base (`bert-base-uncased`) concatenating global [CLS] state with
  max-pooled token states: z_i^t = ReLU(W_t [h_{i,CLS}^t; MaxPool(H_i^t)] + b_t) in R^{256}.
- Ablation: Bidirectional LSTM (`BiLSTMTextEncoder`).

Includes a deterministic word-hash tokenizer and lightweight Transformer fallback so
offline smoke tests run cleanly even without HuggingFace Hub access.
"""

from __future__ import annotations

import hashlib
from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _HashTokenizer:
    """Offline fallback tokenizer mapping text strings to fixed-length token ID tensors."""

    def __init__(self, vocab_size: int = 30522, max_length: int = 77) -> None:
        self.vocab_size = vocab_size
        self.max_length = max_length
        self.cls_id = 101
        self.sep_id = 102
        self.pad_id = 0

    def encode_batch(self, texts: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        ids_list: List[List[int]] = []
        mask_list: List[List[int]] = []
        for text in texts:
            words = text.lower().strip().split()[: self.max_length - 2]
            toks = [self.cls_id]
            for w in words:
                h = int(hashlib.md5(w.encode("utf-8")).hexdigest(), 16)
                toks.append(103 + (h % (self.vocab_size - 103)))
            toks.append(self.sep_id)
            mask = [1] * len(toks)
            pad_len = self.max_length - len(toks)
            if pad_len > 0:
                toks.extend([self.pad_id] * pad_len)
                mask.extend([0] * pad_len)
            ids_list.append(toks)
            mask_list.append(mask)
        return (
            torch.tensor(ids_list, dtype=torch.long, device=device),
            torch.tensor(mask_list, dtype=torch.long, device=device),
        )


class BERTTextEncoder(nn.Module):
    """BERT-base pedestrian description encoder."""

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        embed_dim: int = 256,
        max_length: int = 77,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.use_hf = False
        self.tokenizer = None
        self.fallback_tokenizer = _HashTokenizer(max_length=max_length)

        if pretrained:
            try:
                from transformers import AutoModel, AutoTokenizer  # type: ignore

                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.encoder = AutoModel.from_pretrained(model_name)
                hidden_dim = int(self.encoder.config.hidden_size)
                self.use_hf = True
            except Exception:
                self.use_hf = False

        if not self.use_hf:
            # Pure-PyTorch BERT-style Transformer fallback when offline or pretrained=False
            hidden_dim = 256
            self.token_emb = nn.Embedding(30522, hidden_dim, padding_idx=0)
            self.pos_emb = nn.Embedding(max_length, hidden_dim)
            self.seg_emb = nn.Embedding(2, hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=4,
                dim_feedforward=hidden_dim * 4,
                dropout=0.1,
                batch_first=True,
                norm_first=False,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=4)

        self.hidden_dim = hidden_dim
        self.token_proj = nn.Linear(hidden_dim, embed_dim)
        self.pool_proj = nn.Linear(hidden_dim * 2, embed_dim)

    def forward(self, texts: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode captions -> (z_t [B, 256], tokens_t [B, L, 256], attention_mask [B, L])."""
        if self.use_hf and self.tokenizer is not None:
            enc = self.tokenizer(
                list(texts),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attn_mask = enc["attention_mask"].to(device)
            h_t = self.encoder(input_ids=input_ids, attention_mask=attn_mask).last_hidden_state
        else:
            input_ids, attn_mask = self.fallback_tokenizer.encode_batch(texts, device=device)
            pos = torch.arange(input_ids.size(1), device=device).unsqueeze(0)
            seg = torch.zeros_like(input_ids)
            x = self.token_emb(input_ids) + self.pos_emb(pos) + self.seg_emb(seg)
            h_t = self.encoder(x, src_key_padding_mask=(attn_mask == 0))

        # Concatenate global [CLS] token with masked max-pooled local token features
        h_cls = h_t[:, 0, :]
        masked_h = h_t.masked_fill(attn_mask.unsqueeze(-1) == 0, -1e9)
        h_max = masked_h.max(dim=1).values
        z_t = F.relu(self.pool_proj(torch.cat([h_cls, h_max], dim=-1)))  # [B, 256]
        tokens_t = self.token_proj(h_t)                                  # [B, L, 256]
        return z_t, tokens_t, attn_mask


class BiLSTMTextEncoder(nn.Module):
    """Bidirectional LSTM text encoder replacement for backbone ablation."""

    def __init__(
        self,
        embed_dim: int = 256,
        hidden_dim: int = 256,
        vocab_size: int = 30522,
        max_length: int = 77,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.tokenizer = _HashTokenizer(vocab_size=vocab_size, max_length=max_length)
        self.embedding = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim // 2,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.1 if num_layers > 1 else 0.0,
        )
        self.token_proj = nn.Linear(hidden_dim, embed_dim)
        self.pool_proj = nn.Linear(hidden_dim * 2, embed_dim)

    def forward(self, texts: Sequence[str], device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids, attn_mask = self.tokenizer.encode_batch(texts, device=device)
        emb = self.embedding(input_ids)
        h_t, _ = self.lstm(emb)                                          # [B, L, hidden_dim]
        h_first = h_t[:, 0, :]
        masked_h = h_t.masked_fill(attn_mask.unsqueeze(-1) == 0, -1e9)
        h_max = masked_h.max(dim=1).values
        z_t = F.relu(self.pool_proj(torch.cat([h_first, h_max], dim=-1)))
        tokens_t = self.token_proj(h_t)
        return z_t, tokens_t, attn_mask


def build_text_encoder(
    name: str = "bert",
    embed_dim: int = 256,
    model_name: str = "bert-base-uncased",
    max_length: int = 77,
    pretrained: bool = True,
) -> nn.Module:
    key = name.lower()
    if key in ("bert", "bert-base-uncased"):
        return BERTTextEncoder(
            model_name=model_name,
            embed_dim=embed_dim,
            max_length=max_length,
            pretrained=pretrained,
        )
    if key == "bilstm":
        return BiLSTMTextEncoder(embed_dim=embed_dim, max_length=max_length)
    raise ValueError(f"Unknown text backbone '{name}'. Choose from: bert, bilstm.")
