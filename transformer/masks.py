# -*- coding: utf-8 -*-
"""Boolean masks used by attention.

All masks in this project use ``True = visible/keep``, ``False = masked``:
- when applying a mask to the attention score matrix, False positions are
  filled with a large negative number;
- thus after softmax their weights are approximately 0.
"""

from __future__ import annotations

import torch


def causal_mask(
    size: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Generate a lower-triangular causal mask preventing each position from seeing future tokens.

    Returns shape ``(1, size, size)``, directly broadcastable to
    ``(batch, heads, query_len, key_len)``.
    """
    future = torch.triu(
        torch.ones(size, size, dtype=torch.bool, device=device),
        diagonal=1,
    )
    return (~future).unsqueeze(0)


def make_padding_mask(
    tokens: torch.Tensor, pad_id: int
) -> torch.Tensor:
    """Mark non-padding tokens.

    Input ``tokens`` shape ``(batch, seq_len)``,
    output shape ``(batch, 1, seq_len)``.
    """
    return (tokens != pad_id).unsqueeze(-2)


def make_target_mask(
    tgt: torch.Tensor, pad_id: int
) -> torch.Tensor:
    """Mask both padding and future positions in the target.

    Input shape ``(batch, seq_len)``, output shape ``(batch, seq_len, seq_len)``.
    """
    padding = make_padding_mask(tgt, pad_id)
    causal = causal_mask(tgt.size(-1), device=tgt.device)
    return padding & causal
