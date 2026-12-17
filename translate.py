# -*- coding: utf-8 -*-
"""Run inference translation as a standalone script: loads the trained multi30k_model_final.pt.

Usage:
    python translate.py
        # Default behavior: greedy-decode the first 3 validation sentences and compare with reference translations

    python translate.py "Zwei junge Männer spielen Fußball."
        # Translate specified German sentences (multiple allowed)

    python translate.py -n 10
        # Compare the first 10 validation sentences

    python translate.py --device cpu "...sentence..."
    python translate.py --device cuda:0 "...sentence..."
    python translate.py --device cuda:1 "...sentence..."
        # Specify inference device (default: cuda:0 if CUDA is available, else cpu)

    python translate.py --device cuda:all "sentence1" "sentence2" ... "sentenceN"
        # Parallel batch: spawn one subprocess per GPU, each loading a model copy,
        # and split the sentence set evenly across GPUs for parallel translation.
        # (Only suitable when translating multiple sentences at once; single-sentence
        # autoregressive decoding cannot be accelerated with multiple GPUs)

Prerequisite: train.py has been run, and multi30k_model_final.pt and vocab.pt
exist in the current directory.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import torch

from data import create_dataloaders, load_tokenizers, load_vocab
from inference import check_outputs, load_model, translate_sentence


def run_dual_gpu(sentences):
    """Split the sentence set evenly across all available GPUs, one subprocess per GPU for parallel translation."""
    num_gpus = torch.cuda.device_count()
    count = len(sentences)
    chunk_size = (count + num_gpus - 1) // num_gpus
    chunks = [
        sentences[i : i + chunk_size]
        for i in range(0, count, chunk_size)
    ]

    processes = []
    for gpu_index, chunk in enumerate(chunks):
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu_index),
        )
        command = [
            sys.executable,
            os.path.abspath(__file__),
            "--device",
            "cuda",
        ] + chunk
        processes.append(
            subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
        )

    for process in processes:
        output, _ = process.communicate()
        for line in output.splitlines():
            if line.startswith(("DE:", "EN:")):
                print(line)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sentences",
        nargs="*",
        help="German sentences to translate",
    )
    parser.add_argument(
        "-n",
        type=int,
        default=3,
        help="When no sentence arguments are given, compare the first n validation sentences (default 3)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Inference device: cpu / cuda / cuda:0 / cuda:1 ... / cuda:all"
        " (cuda:all = multi-GPU parallel batch translation, default cuda:0 if available)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.device == "cuda:all":
        if not args.sentences:
            raise SystemExit(
                "cuda:all is only for multi-sentence parallel translation; please provide sentences to translate"
            )
        if torch.cuda.device_count() < 2:
            print("Fewer than 2 GPUs available; falling back to single GPU cuda:0")
            args.device = "cuda:0"
        else:
            run_dual_gpu(args.sentences)
            return

    device = torch.device(args.device)

    tokenizers = load_tokenizers()
    vocab_src, vocab_tgt = load_vocab(*tokenizers)
    model = load_model(device, vocab_src, vocab_tgt)

    print(f"Inference device: {device}\n")

    if args.sentences:
        source_tokenizer = tokenizers[0]
        for sentence in args.sentences:
            print(f"DE: {sentence}")
            translation = translate_sentence(
                model,
                sentence,
                vocab_src,
                vocab_tgt,
                source_tokenizer,
                device,
            )
            print(f"EN: {translation}\n")
        return

    print("Preparing Data ...")
    _, valid_dataloader = create_dataloaders(
        device,
        vocab_src,
        vocab_tgt,
        tokenizers,
        batch_size=1,
        is_distributed=False,
    )
    print("Checking Model Outputs:")
    check_outputs(
        valid_dataloader,
        model,
        vocab_src,
        vocab_tgt,
        n_examples=args.n,
    )


if __name__ == "__main__":
    main()
