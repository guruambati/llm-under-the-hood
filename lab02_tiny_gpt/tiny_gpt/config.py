"""Model and training configuration.

SCAFFOLDING (provided). You don't need to change this file, but read it:
every number here shows up in your parameter-count formula.
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 128     # set from the tokenizer at runtime
    block_size: int = 256     # context length: how many tokens the model sees at once
    n_layer: int = 6          # number of transformer blocks stacked
    n_head: int = 6           # attention heads per block
    n_embd: int = 384         # width of every token vector (d_model)
    dropout: float = 0.1
    bias: bool = True         # whether Linear and LayerNorm layers have a bias vector

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(
                f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})"
            )


@dataclass
class TrainConfig:
    batch_size: int = 64
    max_steps: int = 3000
    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-4
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_batches: int = 20
    seed: int = 42
