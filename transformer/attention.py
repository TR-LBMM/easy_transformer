# -*- coding: utf-8 -*-
"""Scaled dot-product attention and multi-head attention.

Read the code in two steps:
1. ``scaled_dot_product_attention``: ``softmax(QK^T / sqrt(d_k)) V`` within a
   single attention head;
2. ``MultiHeadedAttention``: split d_model into h heads, compute attention on
   each, then concatenate and fuse them with a linear layer.
"""

from __future__ import annotations

import copy
import math
from typing import Optional

import torch
import torch.nn as nn


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    dropout: Optional[nn.Dropout] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute scaled dot-product attention.

    Args:
        query: shape ``(batch, heads, query_len, d_k)``
        key:   shape ``(batch, heads, key_len, d_k)``
        value: shape ``(batch, heads, key_len, d_v)``
        mask:  shape broadcastable to ``(batch, heads, query_len, key_len)``,
               True means the position is visible
        dropout: optional dropout on attention weights

    Returns:
        (output, attention weights), with output shape
        ``(batch, heads, query_len, d_v)``.
    """
    d_k = query.size(-1)
    scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

    if mask is not None:
        scores = scores.masked_fill(~mask.bool(), -1e9)

    attention_weights = scores.softmax(dim=-1)
    if dropout is not None:
        attention_weights = dropout(attention_weights)

    output = torch.matmul(attention_weights, value)
    return output, attention_weights


class MultiHeadedAttention(nn.Module):
    """Multi-head attention.

    Input/output shape is ``(batch, seq_len, d_model)``.
    """

    def __init__(self, num_heads: int, d_model: int, dropout: float = 0.1):
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(
                f"d_model({d_model}) must be divisible by num_heads({num_heads})"
            )

        self.d_k = d_model // num_heads
        self.num_heads = num_heads

        projection = nn.Linear(d_model, d_model)
        self.linears = nn.ModuleList(
            [copy.deepcopy(projection) for _ in range(4)]
        )
        self.dropout = nn.Dropout(p=dropout)
        self.attn: Optional[torch.Tensor] = None

    def _split_heads(
        self, x: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """(batch, seq_len, d_model) -> (batch, heads, seq_len, d_k)。"""
        return (
            x.view(batch_size, -1, self.num_heads, self.d_k)
            .transpose(1, 2)
        )

    def _merge_heads(
        self, x: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """(batch, heads, seq_len, d_k) -> (batch, seq_len, d_model)。"""
        return (
            x.transpose(1, 2)
            .contiguous()
            .view(batch_size, -1, self.num_heads * self.d_k)
        )

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size = query.size(0)

        if mask is not None:
            # Apply the same mask to all attention heads.
            mask = mask.unsqueeze(1)

        # 1) Compute Q/K/V projections and split into multiple heads.
        query, key, value = [
            self._split_heads(linear(x), batch_size)
            for linear, x in zip(
                self.linears, (query, key, value)
            )
        ]

        # 2) Compute scaled dot-product attention independently per head.
        attended, self.attn = scaled_dot_product_attention(
            query, key, value, mask=mask, dropout=self.dropout
        )

        # 3) Concatenate all heads, then apply the output linear transform.
        merged = self._merge_heads(attended, batch_size)
        return self.linears[-1](merged)
