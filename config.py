# -*- coding: utf-8 -*-
"""Centralized configuration for training and model, avoiding magic numbers scattered across functions."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelConfig:
    """Transformer Base model architecture parameters (paper defaults)."""

    d_model: int = 512
    d_ff: int = 2048
    num_layers: int = 6
    num_heads: int = 8
    dropout: float = 0.1
    max_len: int = 5000


@dataclass(frozen=True)
class TrainConfig:
    """Training hyperparameters."""

    model: ModelConfig = field(default_factory=ModelConfig)
    batch_size: int = 32
    num_epochs: int = 8
    accumulation_steps: int = 10
    base_lr: float = 1.0
    warmup_steps: int = 3000
    max_padding: int = 72
    label_smoothing: float = 0.1
    checkpoint_prefix: str = "multi30k_model_"
    distributed: bool = False
