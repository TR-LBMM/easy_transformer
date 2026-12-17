# -*- coding: utf-8 -*-
"""Label smoothing loss and a simple loss computation wrapper."""

from __future__ import annotations

import torch
import torch.nn as nn

from .model import Generator


class LabelSmoothing(nn.Module):
    """Label smoothing (KL divergence).

    For each target token:
    - the correct class probability is ``1 - smoothing``;
    - the remaining ``smoothing`` mass is distributed evenly across all
      classes except padding;
    - rows whose target is padding are set to 0 and contribute no loss.
    """

    def __init__(
        self, size: int, padding_idx: int, smoothing: float = 0.0
    ):
        super().__init__()
        self.criterion = nn.KLDivLoss(reduction="sum")
        self.padding_idx = padding_idx
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.size = size
        self.true_dist: torch.Tensor | None = None

    def forward(
        self, log_probs: torch.Tensor, target: torch.Tensor
    ) -> torch.Tensor:
        if log_probs.size(1) != self.size:
            raise ValueError(
                f"Vocabulary dimension mismatch: {log_probs.size(1)} != {self.size}"
            )

        true_dist = log_probs.detach().clone()
        true_dist.fill_(self.smoothing / (self.size - 2))
        true_dist.scatter_(
            1,
            target.detach().unsqueeze(1),
            self.confidence,
        )
        true_dist[:, self.padding_idx] = 0

        pad_rows = torch.nonzero(target.detach() == self.padding_idx)
        if pad_rows.dim() > 0:
            true_dist.index_fill_(0, pad_rows.squeeze(), 0.0)

        self.true_dist = true_dist
        return self.criterion(log_probs, true_dist.detach())


class SimpleLossCompute:
    """Compute loss between Generator output and labels, then normalize by the number of non-padding tokens.

    ``__call__`` returns ``(unnormalized loss for logging, normalized loss for backpropagation)``.
    """

    def __init__(
        self, generator: Generator, criterion: LabelSmoothing
    ):
        self.generator = generator
        self.criterion = criterion

    def __call__(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        norm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        log_probs = self.generator(x)
        loss = (
            self.criterion(
                log_probs.contiguous().view(-1, log_probs.size(-1)),
                y.contiguous().view(-1),
            )
            / norm
        )
        return loss.detach() * norm, loss
