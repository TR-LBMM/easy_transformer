# -*- coding: utf-8 -*-
"""Training Batch object: holds one batch of data and its masks.

For a padded (src, tgt) batch:
- src_mask: masks source sequence padding, shape (batch, 1, src_len)
- tgt = tgt[:, :-1], used as decoder input (shifted right by one)
- tgt_y = tgt[:, 1:], used as target labels to predict
- tgt_mask: masks both padding and future positions
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch

from .masks import causal_mask, make_padding_mask


@dataclass
class Batch:
    src: torch.Tensor
    tgt: Optional[torch.Tensor] = None
    pad: int = 2

    src_mask: torch.Tensor = field(init=False)
    tgt_y: Optional[torch.Tensor] = field(init=False, default=None)
    tgt_mask: Optional[torch.Tensor] = field(init=False, default=None)
    ntokens: Optional[torch.Tensor] = field(init=False, default=None)

    def __post_init__(self) -> None:
        self.src_mask = make_padding_mask(self.src, self.pad)
        if self.tgt is not None:
            self.tgt, self.tgt_y = self.tgt[:, :-1], self.tgt[:, 1:]
            self.tgt_mask = (
                make_padding_mask(self.tgt, self.pad)
                & causal_mask(self.tgt.size(-1), device=self.tgt.device)
            )
            self.ntokens = (self.tgt_y != self.pad).sum()
