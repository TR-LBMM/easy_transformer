# -*- coding: utf-8 -*-
"""Autoregressive greedy decoding: feed the generated sequence back into the
Decoder each time and append the highest-probability token at the last
position to the output."""

from __future__ import annotations

import torch

from .masks import causal_mask
from .model import EncoderDecoder


def greedy_decode(
    model: EncoderDecoder,
    src: torch.Tensor,
    src_mask: torch.Tensor,
    max_len: int,
    start_symbol: int,
) -> torch.Tensor:
    """Greedy decoding producing a token id sequence of shape ``(1, max_len)``.

    Note: no early stopping is performed here; callers may truncate the
    result at ``</s>``.
    """
    memory = model.encode(src, src_mask)

    ys = torch.full(
        (1, 1),
        start_symbol,
        dtype=src.dtype,
        device=src.device,
    )
    for _ in range(max_len - 1):
        tgt_mask = causal_mask(ys.size(1), device=src.device)
        out = model.decode(memory, src_mask, ys, tgt_mask)
        log_probs = model.generator(out[:, -1])
        next_word = log_probs.argmax(dim=-1)
        ys = torch.cat([ys, next_word.unsqueeze(1)], dim=1)
    return ys
