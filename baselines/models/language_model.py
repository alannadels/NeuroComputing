"""Decoder-only causal Transformer language model (GPT style, Vaswani et al. 2017 blocks).

Token embeddings (scaled by sqrt(dim)) + sinusoidal position encoding ->
pre-norm nn.TransformerEncoder with a causal attention mask -> final layer
normalization -> linear layer over the vocabulary (weights tied to the
embedding by default, Press and Wolf 2017). Consumes the batches of
common/wikitext_data.py:

    logits = model(batch["input"])  # (B, L, vocab), compare with batch["target"]

Padding only ever appears at the end of a block, after every real token, so
the causal mask alone keeps it from influencing any scored position.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from models.seq2seq_transformer import PositionalEncoding, Seq2SeqTransformer


class TransformerLanguageModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int = 256,
        heads: int = 8,
        layers: int = 4,
        ff_dim: int = 1024,
        dropout: float = 0.2,
        max_len: int = 512,
        tie_weights: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.emb = nn.Embedding(vocab_size, dim)
        self.pos = PositionalEncoding(dim, max_len)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(dim, heads, ff_dim, dropout, batch_first=True, norm_first=True)
        # Pre-norm stacks need a closing layer normalization; nested tensors are unsupported with norm_first.
        self.decoder = nn.TransformerEncoder(layer, layers, norm=nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Linear(dim, vocab_size)
        # Standard deviation dim**-0.5: the scaled embedding has unit size and, with tied weights, the
        # initial logits stay near unit size too (the default N(0, 1) gives a starting loss above 100).
        nn.init.normal_(self.emb.weight, std=dim ** -0.5)
        nn.init.zeros_(self.head.bias)
        if tie_weights:
            self.head.weight = self.emb.weight

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.pos(self.emb(tokens) * math.sqrt(self.dim)))
        mask = Seq2SeqTransformer.causal_mask(tokens.size(1), tokens.device)
        h = self.decoder(h, mask=mask)
        return self.head(h)
