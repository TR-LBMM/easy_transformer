# -*- coding: utf-8 -*-
"""Transformer building blocks: LayerNorm, residual connection, feed-forward
network, token embeddings, and positional encoding.

All modules use stable parameter names for easy loading of trained weights.
"""

from __future__ import annotations

import copy
import math
from typing import Callable

import torch
import torch.nn as nn


def clone_layers(module: nn.Module, num_layers: int) -> nn.ModuleList:
    """Deep-copy to obtain num_layers layers with identical structure and independent parameters."""
    return nn.ModuleList(
        [copy.deepcopy(module) for _ in range(num_layers)]
    )


class LayerNorm(nn.Module):
    """LayerNorm as used in the paper: ``a_2 * (x - mean) / (std + eps) + b_2``.

    Input/output shape: ``(..., features)``.
    """

    def __init__(self, features: int, eps: float = 1e-6):
        super().__init__()
        self.a_2 = nn.Parameter(torch.ones(features))
        self.b_2 = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.a_2 * (x - mean) / (std + self.eps) + self.b_2


class SublayerConnection(nn.Module):
    """Residual connection + normalization.

    The actual computation is ``x + dropout(sublayer(norm(x)))`` (Pre-LN form).
    ``sublayer`` can be any callable module with the same dimensionality.
    """

    def __init__(self, size: int, dropout: float):
        super().__init__()
        self.norm = LayerNorm(size)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, sublayer: Callable[[torch.Tensor], torch.Tensor]
    ) -> torch.Tensor:
        return x + self.dropout(sublayer(self.norm(x)))


class PositionwiseFeedForward(nn.Module):
    """Position-wise feed-forward network: ``FFN(x) = max(0, x W1 + b1) W2 + b2``.

    Input/output shape: ``(batch, seq_len, d_model)``.
    """

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(self.dropout(self.w_1(x).relu()))


class Embeddings(nn.Module):
    """Token embeddings, scaled by sqrt(d_model) as in the paper.

    Input shape ``(batch, seq_len)`` of token ids,
    output shape ``(batch, seq_len, d_model)``.
    """

    def __init__(self, d_model: int, vocab_size: int):
        super().__init__()
        self.lut = nn.Embedding(vocab_size, d_model)
        self.d_model = d_model

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.lut(token_ids) * math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding.

    Positional encoding depends only on position and is not trained; it is
    registered as buffer ``pe``.
    """

    def __init__(
        self, d_model: int, dropout: float, max_len: int = 5000
    ):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * -(math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)
