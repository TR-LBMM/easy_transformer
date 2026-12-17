# -*- coding: utf-8 -*-
"""Encoder layer, decoder layer, and Encoder / Decoder stacks of N layers.

The structure corresponds to Figure 1 of the paper:
- EncoderLayer: self-attention -> feed-forward network
- DecoderLayer: self-attention -> encoder-decoder attention -> feed-forward network
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .attention import MultiHeadedAttention
from .modules import (
    LayerNorm,
    PositionwiseFeedForward,
    SublayerConnection,
    clone_layers,
)


class EncoderLayer(nn.Module):
    """Single encoder layer: self-attention sublayer + position-wise feed-forward sublayer."""

    def __init__(
        self,
        size: int,
        self_attn: MultiHeadedAttention,
        feed_forward: PositionwiseFeedForward,
        dropout: float,
    ):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.feed_forward = feed_forward
        self.sublayer = clone_layers(
            SublayerConnection(size, dropout), 2
        )

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        # Sublayer 1: self-attention where all positions can see each other (subject to mask).
        x = self.sublayer[0](
            x, lambda normed: self.self_attn(
                normed, normed, normed, mask
            )
        )
        # Sublayer 2: position-wise feed-forward network.
        return self.sublayer[1](x, self.feed_forward)


class DecoderLayer(nn.Module):
    """Single decoder layer: self-attention + encoder-decoder attention + feed-forward network."""

    def __init__(
        self,
        size: int,
        self_attn: MultiHeadedAttention,
        src_attn: MultiHeadedAttention,
        feed_forward: PositionwiseFeedForward,
        dropout: float,
    ):
        super().__init__()
        self.size = size
        self.self_attn = self_attn
        self.src_attn = src_attn
        self.feed_forward = feed_forward
        self.sublayer = clone_layers(
            SublayerConnection(size, dropout), 3
        )

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Sublayer 1: decoder self-attention, with a mask blocking both padding and future positions.
        x = self.sublayer[0](
            x, lambda normed: self.self_attn(
                normed, normed, normed, tgt_mask
            )
        )
        # Sublayer 2: Query comes from the decoder, Key/Value come from encoder output memory.
        x = self.sublayer[1](
            x, lambda normed: self.src_attn(
                normed, memory, memory, src_mask
            )
        )
        # Sublayer 3: position-wise feed-forward network.
        return self.sublayer[2](x, self.feed_forward)


class Encoder(nn.Module):
    """N-layer encoder stack followed by a final LayerNorm.

    Input/output shape is ``(batch, src_len, d_model)``.
    """

    def __init__(self, layer: EncoderLayer, num_layers: int):
        super().__init__()
        self.layers = clone_layers(layer, num_layers)
        self.norm = LayerNorm(layer.size)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)


class Decoder(nn.Module):
    """N-layer decoder stack followed by a final LayerNorm.

    Output shape ``(batch, tgt_len, d_model)``.
    """

    def __init__(self, layer: DecoderLayer, num_layers: int):
        super().__init__()
        self.layers = clone_layers(layer, num_layers)
        self.norm = LayerNorm(layer.size)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        src_mask: torch.Tensor,
        tgt_mask: torch.Tensor,
    ) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.norm(x)
