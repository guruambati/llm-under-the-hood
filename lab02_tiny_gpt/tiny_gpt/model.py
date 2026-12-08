"""The transformer.

Three classes are YOURS to write: CausalSelfAttention, MLP and Block.
Everything marked SCAFFOLDING is provided. docs/GUIDE.md walks through each
step; the tests in tests/test_model.py tell you when a step is done.

Keep the attribute names exactly as listed in each docstring. The tests and
the parameter-count check depend on them.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn import functional as F

from .config import GPTConfig


# ---------------------------------------------------------------------------
# YOUR CODE: Step 2
# ---------------------------------------------------------------------------
class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Required attributes (create them in __init__):
        self.c_attn  = nn.Linear(n_embd, 3 * n_embd, bias=config.bias)  # q, k, v in one matmul
        self.c_proj  = nn.Linear(n_embd, n_embd, bias=config.bias)      # mix the heads back together
        self.attn_dropout  = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.n_head, self.n_embd

    forward(x): x has shape (B, T, C) -> returns shape (B, T, C).
    A token at position t may only look at positions <= t (the "causal" part).
    Write the attention maths yourself; don't call F.scaled_dot_product_attention.
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        raise NotImplementedError("Step 2: CausalSelfAttention.__init__ (see docs/GUIDE.md)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Step 2: CausalSelfAttention.forward (see docs/GUIDE.md)")


# ---------------------------------------------------------------------------
# YOUR CODE: Step 3
# ---------------------------------------------------------------------------
class MLP(nn.Module):
    """Position-wise feed-forward network.

    Required attributes:
        self.c_fc    = nn.Linear(n_embd, 4 * n_embd, bias=config.bias)
        self.gelu    = nn.GELU()
        self.c_proj  = nn.Linear(4 * n_embd, n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    forward(x): (B, T, C) -> (B, T, C)
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        raise NotImplementedError("Step 3: MLP.__init__ (see docs/GUIDE.md)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Step 3: MLP.forward (see docs/GUIDE.md)")


# ---------------------------------------------------------------------------
# YOUR CODE: Step 4
# ---------------------------------------------------------------------------
class Block(nn.Module):
    """One transformer block, pre-LayerNorm style.

    Required attributes:
        self.ln_1 = nn.LayerNorm(n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(n_embd, bias=config.bias)
        self.mlp  = MLP(config)

    forward(x): two residual connections
        x = x + attn(ln_1(x))
        x = x + mlp(ln_2(x))
    """

    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        raise NotImplementedError("Step 4: Block.__init__ (see docs/GUIDE.md)")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Step 4: Block.forward (see docs/GUIDE.md)")


# ---------------------------------------------------------------------------
# SCAFFOLDING: the full model around your blocks
# ---------------------------------------------------------------------------
class GPT(nn.Module):
    def __init__(self, config: GPTConfig) -> None:
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)   # token embeddings
        self.wpe = nn.Embedding(config.block_size, config.n_embd)   # position embeddings
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # Weight tying: the output layer reuses the token-embedding matrix,
        # so it adds no new parameters. Remember this for your formula.
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)
        # Scaled init for layers that write into the residual stream (GPT-2 paper)
        for name, p in self.named_parameters():
            if name.endswith("c_proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_parameters(self) -> int:
        """Ground truth: count the real tensors. Shared (tied) weights count once."""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(f"sequence length {T} > block_size {self.config.block_size}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int | None = 40,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Sample one token at a time, feeding each choice back in."""
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                k = min(top_k, logits.size(-1))
                kth = torch.topk(logits, k).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        return idx
