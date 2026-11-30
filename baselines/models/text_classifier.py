"""Transformer encoder text classifier (encoder half of Vaswani et al. 2017, mean pooled).

Token embeddings (scaled by sqrt(dim)) + sinusoidal position encoding ->
pre-norm nn.TransformerEncoder -> final layer normalization -> mean over the
non-padding positions -> linear layer over the classes. Consumes the batches
of common/agnews_data.py:

    logits = model(batch["tokens"], batch["pad_mask"])  # (B, num_classes), compare with batch["label"]
"""
from __future__ import annotations

import math

import torch
from torch import nn

from common.text_data import PAD_ID
from models.seq2seq_transformer import PositionalEncoding


class TextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        dim: int = 256,
        heads: int = 8,
        layers: int = 3,
        ff_dim: int = 1024,
        dropout: float = 0.1,
        max_len: int = 512,
    ):
        super().__init__()
        self.dim = dim
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
        self.pos = PositionalEncoding(dim, max_len)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(dim, heads, ff_dim, dropout, batch_first=True, norm_first=True)
        # Pre-norm stacks need a closing layer normalization; nested tensors are unsupported with norm_first.
        self.encoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, tokens: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.pos(self.emb(tokens) * math.sqrt(self.dim)))
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        keep = (~pad_mask).unsqueeze(-1).to(h.dtype)
        pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1.0)
        return self.head(pooled)
