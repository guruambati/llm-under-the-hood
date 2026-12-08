"""Parameter counting by hand.

YOUR CODE: Step 5. Write the closed-form formula, then the test compares it to
GPT.num_parameters(), which counts the real tensors. If they disagree, your
mental model of the architecture is off somewhere. That gap is the lesson.
"""

from __future__ import annotations

from .config import GPTConfig


def count_parameters_formula(config: GPTConfig) -> int:
    """Return the exact number of parameters in GPT(config), from the config alone.

    Do it piece by piece (V = vocab_size, T = block_size, d = n_embd, L = n_layer):
      - token embedding
      - position embedding
      - per block: ln_1, attention (c_attn + c_proj), ln_2, MLP (c_fc + c_proj)
      - final LayerNorm
      - lm_head (careful: weight tying)
    Handle config.bias=False too: Linear and LayerNorm then have no bias vectors.
    """
    raise NotImplementedError("Step 5: count_parameters_formula (see docs/GUIDE.md)")


def parameter_breakdown(config: GPTConfig) -> dict[str, int]:
    """Optional stretch: return {"embeddings": ..., "attention": ..., "mlp": ...,
    "layernorm": ...} so your README can say where the parameters live."""
    raise NotImplementedError("Optional: parameter_breakdown")
