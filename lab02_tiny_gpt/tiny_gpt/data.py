"""Character-level tokenizer and batch sampler.

SCAFFOLDING (provided). Lab 2 uses one token per character so the vocabulary
stays tiny (~100 symbols) and almost all parameters sit in the transformer
itself. Lab 1 replaces this with a trained BPE tokenizer.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

UNK = "\u0000"  # id 0 is reserved for characters never seen in training


class CharTokenizer:
    def __init__(self, chars: list[str]) -> None:
        if UNK in chars:
            chars = [c for c in chars if c != UNK]
        self.itos: list[str] = [UNK] + sorted(set(chars))
        self.stoi: dict[str, int] = {c: i for i, c in enumerate(self.itos)}

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls(list(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.itos)

    def encode(self, text: str) -> list[int]:
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.itos[1:]), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


def train_val_split(ids: torch.Tensor, val_fraction: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a 1-D token tensor into contiguous train and validation parts."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1")
    n_val = max(1, int(len(ids) * val_fraction))
    return ids[:-n_val], ids[-n_val:]


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    block_size: int,
    generator: torch.Generator,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random windows. y is x shifted one token to the right:
    at every position the model learns to predict the next character."""
    if len(data) <= block_size:
        raise ValueError(
            f"data has {len(data)} tokens; need more than block_size={block_size}"
        )
    starts = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + 1 + block_size] for s in starts])
    return x.to(device), y.to(device)
