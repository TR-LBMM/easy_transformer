# -*- coding: utf-8 -*-
"""Noam learning rate schedule from the paper: linear warmup, then decay by inverse square root of step count."""

from __future__ import annotations


def rate(
    step: int,
    model_size: int,
    factor: float = 1.0,
    warmup: int = 4000,
) -> float:
    """Compute the learning rate at step ``step``.

    ``step == 0`` is treated as 1 to avoid a negative power of zero raising an
    error on LambdaLR's first call.
    """
    if step == 0:
        step = 1
    return factor * (
        model_size ** (-0.5)
        * min(step ** (-0.5), step * warmup ** (-1.5))
    )
