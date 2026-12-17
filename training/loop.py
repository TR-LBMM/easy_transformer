# -*- coding: utf-8 -*-
"""Training loop and entry functions for single-process and DDP multiprocess training."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR

from config import ModelConfig, TrainConfig
from data import create_dataloaders
from transformer import (
    Batch,
    LabelSmoothing,
    SimpleLossCompute,
    make_model,
    rate,
)


@dataclass
class TrainState:
    """Training statistics accumulated across epochs."""

    step: int = 0
    accum_step: int = 0
    samples: int = 0
    tokens: int = 0


def _forward_loss(model, loss_compute, batch: Batch):
    out = model(
        batch.src, batch.tgt, batch.src_mask, batch.tgt_mask
    )
    return loss_compute(out, batch.tgt_y, batch.ntokens)


@torch.no_grad()
def evaluate(data_iter, model, loss_compute) -> torch.Tensor:
    """Compute token-weighted average loss on the validation set."""
    total_loss = 0.0
    total_tokens = 0
    for batch in data_iter:
        loss, _ = _forward_loss(model, loss_compute, batch)
        total_loss += loss
        total_tokens += batch.ntokens
    return total_loss / total_tokens


def train_one_epoch(
    data_iter,
    model,
    loss_compute,
    optimizer,
    scheduler,
    accumulation_steps: int,
    train_state: TrainState,
    log_every: int = 40,
):
    """Train one epoch: forward pass, backward pass, gradient accumulation updates, and logging."""
    start = time.time()
    total_loss = 0.0
    total_tokens = 0
    logged_tokens = 0
    log_accum_steps = 0

    for i, batch in enumerate(data_iter):
        loss, loss_node = _forward_loss(model, loss_compute, batch)

        loss_node.backward()
        train_state.step += 1
        train_state.samples += batch.src.shape[0]
        train_state.tokens += batch.ntokens

        # Actually update parameters once every accumulation_steps batches.
        if i % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            log_accum_steps += 1
            train_state.accum_step += 1
        scheduler.step()

        total_loss += loss
        total_tokens += batch.ntokens
        logged_tokens += batch.ntokens

        if i % log_every == 1:
            elapsed = time.time() - start
            lr = optimizer.param_groups[0]["lr"]
            print(
                "Epoch Step: %6d | Accumulation Step: %3d | Loss: %6.2f "
                "| Tokens / Sec: %7.1f | Learning Rate: %6.1e"
                % (
                    i,
                    log_accum_steps,
                    loss / batch.ntokens,
                    logged_tokens / elapsed,
                    lr,
                )
            )
            start = time.time()
            logged_tokens = 0

        del loss, loss_node

    return total_loss / total_tokens, train_state


def _build_training_objects(
    device: torch.device,
    vocab_src,
    vocab_tgt,
    tokenizers,
    config: TrainConfig,
    batch_size: int,
    is_distributed: bool,
):
    """Assemble model, loss function, DataLoader, optimizer, and learning rate scheduler."""
    pad_idx = vocab_tgt["<blank>"]
    model_cfg: ModelConfig = config.model

    model = make_model(
        len(vocab_src),
        len(vocab_tgt),
        num_layers=model_cfg.num_layers,
        d_model=model_cfg.d_model,
        d_ff=model_cfg.d_ff,
        num_heads=model_cfg.num_heads,
        dropout=model_cfg.dropout,
    ).to(device)

    criterion = LabelSmoothing(
        size=len(vocab_tgt),
        padding_idx=pad_idx,
        smoothing=config.label_smoothing,
    ).to(device)

    train_loader, valid_loader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        tokenizers,
        batch_size=batch_size,
        max_padding=config.max_padding,
        is_distributed=is_distributed,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.base_lr,
        betas=(0.9, 0.98),
        eps=1e-9,
    )
    scheduler = LambdaLR(
        optimizer=optimizer,
        lr_lambda=lambda step: rate(
            step,
            model_cfg.d_model,
            factor=1.0,
            warmup=config.warmup_steps,
        ),
    )
    return model, criterion, train_loader, valid_loader, optimizer, scheduler


def _run_epochs(
    model,
    module,
    criterion,
    train_loader,
    valid_loader,
    optimizer,
    scheduler,
    config: TrainConfig,
    device: torch.device,
    pad_idx: int,
    is_main_process: bool = True,
    distributed: bool = False,
):
    """Run all epochs, including validation and checkpoint saving."""
    train_state = TrainState()
    loss_compute = SimpleLossCompute(module.generator, criterion)

    for epoch in range(config.num_epochs):
        if distributed:
            train_loader.sampler.set_epoch(epoch)
            valid_loader.sampler.set_epoch(epoch)

        model.train()
        print(
            f"[{device}] Epoch {epoch} Training ====",
            flush=True,
        )
        _, train_state = train_one_epoch(
            (Batch(b[0], b[1], pad_idx) for b in train_loader),
            model,
            loss_compute,
            optimizer,
            scheduler,
            accumulation_steps=config.accumulation_steps,
            train_state=train_state,
        )

        if is_main_process:
            checkpoint = (
                f"{config.checkpoint_prefix}{epoch:02d}.pt"
            )
            torch.save(module.state_dict(), checkpoint)
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(
            f"[{device}] Epoch {epoch} Validation ====",
            flush=True,
        )
        model.eval()
        validation_loss = evaluate(
            (Batch(b[0], b[1], pad_idx) for b in valid_loader),
            model,
            loss_compute,
        )
        print(validation_loss)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if is_main_process:
        final_path = f"{config.checkpoint_prefix}final.pt"
        torch.save(module.state_dict(), final_path)


def train_single_process(
    device: torch.device,
    vocab_src,
    vocab_tgt,
    tokenizers,
    config: TrainConfig,
) -> None:
    """Train on a single specified device (CPU or one GPU)."""
    print(f"Train worker process using device: {device}", flush=True)

    model, criterion, train_loader, valid_loader, optimizer, scheduler = (
        _build_training_objects(
            device,
            vocab_src,
            vocab_tgt,
            tokenizers,
            config,
            batch_size=config.batch_size,
            is_distributed=False,
        )
    )
    pad_idx = vocab_tgt["<blank>"]

    _run_epochs(
        model,
        model,
        criterion,
        train_loader,
        valid_loader,
        optimizer,
        scheduler,
        config,
        device,
        pad_idx,
    )


def _distributed_worker(
    rank: int,
    world_size: int,
    vocab_src,
    vocab_tgt,
    tokenizers,
    config: TrainConfig,
) -> None:
    """Entry point for each GPU subprocess: initialize the process group and train on its data shard."""
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    dist.init_process_group(
        "nccl",
        init_method="env://",
        rank=rank,
        world_size=world_size,
    )
    try:
        (
            model,
            criterion,
            train_loader,
            valid_loader,
            optimizer,
            scheduler,
        ) = _build_training_objects(
            device,
            vocab_src,
            vocab_tgt,
            tokenizers,
            config,
            batch_size=config.batch_size // world_size,
            is_distributed=True,
        )

        ddp_model = DDP(model, device_ids=[rank])
        pad_idx = vocab_tgt["<blank>"]

        _run_epochs(
            ddp_model,
            ddp_model.module,
            criterion,
            train_loader,
            valid_loader,
            optimizer,
            scheduler,
            config,
            device,
            pad_idx,
            is_main_process=(rank == 0),
            distributed=True,
        )
    finally:
        dist.destroy_process_group()


def train_distributed_model(
    vocab_src,
    vocab_tgt,
    tokenizers,
    config: TrainConfig,
) -> None:
    """Launch DDP training using all visible GPUs."""
    num_gpus = torch.cuda.device_count()
    if num_gpus < 1:
        raise RuntimeError("DDP training requires at least 1 available GPU")

    os.environ["MASTER_ADDR"] = "localhost"
    os.environ["MASTER_PORT"] = "12356"
    print(f"Number of GPUs detected: {num_gpus}")
    print("Spawning training processes ...")

    mp.spawn(
        _distributed_worker,
        nprocs=num_gpus,
        args=(
            num_gpus,
            vocab_src,
            vocab_tgt,
            tokenizers,
            config,
        ),
    )


def train_model(
    vocab_src,
    vocab_tgt,
    tokenizers,
    config: TrainConfig,
    device: Optional[torch.device] = None,
) -> None:
    """Dispatch to DDP or single-process training based on configuration."""
    if config.distributed:
        train_distributed_model(
            vocab_src, vocab_tgt, tokenizers, config
        )
    else:
        if device is None:
            device = torch.device(
                "cuda:0"
                if torch.cuda.is_available()
                else "cpu"
            )
        train_single_process(
            device, vocab_src, vocab_tgt, tokenizers, config
        )
