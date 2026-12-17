# -*- coding: utf-8 -*-
"""Train the Multi30k German->English translation model as a standalone script.

Usage:
    python train.py                     # Single-GPU training for 8 epochs (default config)
    python train.py --epochs 2          # Custom number of epochs
    python train.py --device cpu        # CPU training (very slow, only for verification)
    python train.py --device cuda:1     # Train on a specified single GPU
    python train.py --distributed       # DDP distributed training using all GPUs
    python train.py --prefix exp1_      # Custom checkpoint filename prefix

Outputs: each epoch saves <prefix><epoch>.pt, and finally saves <prefix>final.pt
"""

from __future__ import annotations

import argparse

import torch

from config import TrainConfig
from data import load_tokenizers, load_vocab
from training import train_model


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs", type=int, default=8, help="Number of training epochs (default 8)"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size (default 32)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Single-process training device: cpu / cuda / cuda:0 / cuda:1 ..."
        " (default cuda:0 if available; CPU training is very slow, only for verification)",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Use all available GPUs for DDP distributed training (takes precedence over --device)",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="multi30k_model_",
        help="Checkpoint filename prefix (default multi30k_model_)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading tokenizers ...")
    tokenizers = load_tokenizers()
    print("Loading / building vocabulary ...")
    vocab_src, vocab_tgt = load_vocab(*tokenizers)

    config = TrainConfig(
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        checkpoint_prefix=args.prefix,
        distributed=args.distributed,
    )

    train_model(
        vocab_src,
        vocab_tgt,
        tokenizers,
        config,
        device=torch.device(args.device),
    )


if __name__ == "__main__":
    main()
