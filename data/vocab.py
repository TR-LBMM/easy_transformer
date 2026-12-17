# -*- coding: utf-8 -*-
"""Vocabulary implementation.

Provides ``vocab[token]``, ``vocab(list_of_tokens)``, ``get_stoi/get_itos``,
``set_default_index`` and other interfaces.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Iterator, Sequence

import torch

SPECIALS = ["<s>", "</s>", "<blank>", "<unk>"]


class Vocab:
    """Simple vocabulary supporting special tokens and a default index."""

    def __init__(
        self,
        tokens: Iterable[str],
        min_freq: int = 1,
        specials: Sequence[str] | None = None,
        default_index: int | None = None,
    ):
        specials = list(specials or [])
        counter = Counter(tokens)

        # Special tokens are always first; the rest are ordered by descending frequency, then token lexicographic order.
        self.itos = list(specials)
        for token, freq in sorted(
            counter.items(), key=lambda item: (-item[1], item[0])
        ):
            if freq >= min_freq and token not in specials:
                self.itos.append(token)

        self.stoi = {
            token: index for index, token in enumerate(self.itos)
        }
        self._default_index = default_index

    def __getitem__(self, token: str) -> int:
        if token in self.stoi:
            return self.stoi[token]
        if self._default_index is not None:
            return self._default_index
        raise KeyError(
            f"Token '{token}' not found and no default index set."
        )

    def __call__(self, tokens: Iterable[str]) -> list[int]:
        return [self[token] for token in tokens]

    def __len__(self) -> int:
        return len(self.itos)

    def __contains__(self, token: str) -> bool:
        return token in self.stoi

    def get_stoi(self) -> dict[str, int]:
        return dict(self.stoi)

    def get_itos(self) -> list[str]:
        return list(self.itos)

    def set_default_index(self, index: int) -> None:
        self._default_index = index

    def lookup_indices(self, tokens: Iterable[str]) -> list[int]:
        return self(tokens)

    def lookup_tokens(self, indices: Iterable[int]) -> list[str]:
        return [self.itos[index] for index in indices]


def build_vocab_from_iterator(
    token_iterator: Iterator[Iterable[str]],
    min_freq: int = 1,
    specials: Sequence[str] | None = None,
) -> Vocab:
    """Build a Vocab by merging token streams from multiple sentences."""
    tokens: list[str] = []
    for sentence_tokens in token_iterator:
        tokens.extend(sentence_tokens)
    return Vocab(tokens, min_freq=min_freq, specials=specials)


def load_vocab_file(path: str):
    """Load a vocabulary file."""
    return torch.load(path, weights_only=False)
