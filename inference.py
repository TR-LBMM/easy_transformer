# -*- coding: utf-8 -*-
"""Inference utilities: load model, greedy single-sentence translation, validation set output comparison."""

from __future__ import annotations

from typing import Optional

import torch

from config import ModelConfig
from transformer import Batch, greedy_decode, make_model
from data import tokenize


def load_model(
    device: torch.device,
    vocab_src,
    vocab_tgt,
    model_config: Optional[ModelConfig] = None,
    model_path: str = "multi30k_model_final.pt",
):
    """Load a trained checkpoint."""
    model_config = model_config or ModelConfig()
    model = make_model(
        len(vocab_src),
        len(vocab_tgt),
        num_layers=model_config.num_layers,
        d_model=model_config.d_model,
        d_ff=model_config.d_ff,
        num_heads=model_config.num_heads,
        dropout=model_config.dropout,
    )
    state_dict = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def translate_sentence(
    model,
    sentence: str,
    vocab_src,
    vocab_tgt,
    source_tokenizer,
    device: torch.device,
    max_len: int = 72,
) -> str:
    """Translate a German sentence with greedy decoding and return space-separated English text."""
    model.eval()
    tokens = (
        ["<s>"]
        + tokenize(sentence, source_tokenizer)
        + ["</s>"]
    )
    src = torch.tensor(
        vocab_src(tokens),
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)
    src_mask = torch.ones(
        1, 1, src.size(1), dtype=torch.bool, device=device
    )

    output_ids = greedy_decode(
        model,
        src,
        src_mask,
        max_len=max_len,
        start_symbol=vocab_tgt["<s>"],
    )[0]

    itos = vocab_tgt.get_itos()
    words = []
    for index in output_ids:
        word = itos[index]
        if word == "</s>":
            break
        if word not in ("<s>", "<blank>"):
            words.append(word)
    return " ".join(words)


def check_outputs(
    valid_dataloader,
    model,
    vocab_src,
    vocab_tgt,
    n_examples: int = 15,
    pad_idx: int = 2,
    eos_string: str = "</s>",
):
    """Compare source text, reference translation, and model output for the first n validation sentences one by one."""
    results = []
    src_itos = vocab_src.get_itos()
    tgt_itos = vocab_tgt.get_itos()

    for idx, batch_data in enumerate(valid_dataloader):
        if idx >= n_examples:
            break

        print("\nExample %d ========\n" % idx)
        batch = Batch(batch_data[0], batch_data[1], pad_idx)

        # Decode once first to trigger and retain decoder attention weights.
        greedy_decode(
            model,
            batch.src,
            batch.src_mask,
            64,
            0,
        )

        src_tokens = [
            src_itos[token]
            for token in batch.src[0]
            if token != pad_idx
        ]
        tgt_tokens = [
            tgt_itos[token]
            for token in batch.tgt[0]
            if token != pad_idx
        ]

        print(
            "Source Text (Input)        : "
            + " ".join(src_tokens).replace("\n", "")
        )
        print(
            "Target Text (Ground Truth) : "
            + " ".join(tgt_tokens).replace("\n", "")
        )

        model_out = greedy_decode(
            model,
            batch.src,
            batch.src_mask,
            72,
            0,
        )[0]
        model_text = (
            " ".join(
                tgt_itos[token]
                for token in model_out
                if token != pad_idx
            ).split(eos_string, 1)[0]
            + eos_string
        )
        print(
            "Model Output               : "
            + model_text.replace("\n", "")
        )
        results.append(
            (batch, src_tokens, tgt_tokens, model_out, model_text)
        )

    return results
