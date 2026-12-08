"""Tests for the parts you write: attention, MLP, block and the full model.

Each test is skipped as TODO until its stub is implemented.
"""

import math

import pytest
import torch
from torch.nn import functional as F

from tiny_gpt.config import GPTConfig
from tiny_gpt.model import GPT, MLP, Block, CausalSelfAttention

pytestmark = pytest.mark.student

SMALL = dict(vocab_size=50, block_size=16, n_layer=2, n_head=4, n_embd=32, dropout=0.0)


def small_config(**overrides) -> GPTConfig:
    return GPTConfig(**{**SMALL, **overrides})


# ---- Step 2: attention ------------------------------------------------------

def test_attention_keeps_shape():
    attn = CausalSelfAttention(small_config()).eval()
    x = torch.randn(2, 8, 32)
    assert attn(x).shape == (2, 8, 32)


def test_attention_cannot_see_the_future():
    """Changing token 5 must not change outputs at positions 0..4."""
    attn = CausalSelfAttention(small_config()).eval()
    x = torch.randn(1, 8, 32)
    x2 = x.clone()
    x2[0, 5] += 10.0
    a, b = attn(x), attn(x2)
    assert torch.allclose(a[0, :5], b[0, :5], atol=1e-6)
    assert not torch.allclose(a[0, 5:], b[0, 5:])


def test_attention_does_see_the_past():
    attn = CausalSelfAttention(small_config()).eval()
    x = torch.randn(1, 8, 32)
    x2 = x.clone()
    x2[0, 0] += 10.0
    assert not torch.allclose(attn(x)[0, 7], attn(x2)[0, 7])


def test_attention_matches_pytorch_reference():
    """Your hand-written maths must equal PyTorch's fused kernel.
    Split order: c_attn output -> q, k, v (in that order) along the last dim,
    then each of those -> (B, n_head, T, head_size)."""
    cfg = small_config()
    attn = CausalSelfAttention(cfg).eval()
    x = torch.randn(2, 8, 32)
    B, T, C = x.shape
    hs = C // cfg.n_head
    q, k, v = attn.c_attn(x).split(C, dim=2)
    q, k, v = (t.view(B, T, cfg.n_head, hs).transpose(1, 2) for t in (q, k, v))
    ref = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    ref = attn.c_proj(ref.transpose(1, 2).contiguous().view(B, T, C))
    assert torch.allclose(attn(x), ref, atol=1e-5)


def test_attention_layer_sizes():
    attn = CausalSelfAttention(small_config())
    assert tuple(attn.c_attn.weight.shape) == (96, 32)
    assert tuple(attn.c_proj.weight.shape) == (32, 32)


# ---- Step 3: MLP --------------------------------------------------------------

def test_mlp_shape_and_maths():
    mlp = MLP(small_config()).eval()
    x = torch.randn(2, 8, 32)
    assert tuple(mlp.c_fc.weight.shape) == (128, 32)
    assert torch.allclose(mlp(x), mlp.c_proj(F.gelu(mlp.c_fc(x))), atol=1e-6)


# ---- Step 4: block ------------------------------------------------------------

def test_block_keeps_shape():
    block = Block(small_config()).eval()
    assert block(torch.randn(2, 8, 32)).shape == (2, 8, 32)


def test_block_has_residual_connections():
    """If both sub-layers output zero, the block must return its input unchanged."""
    block = Block(small_config()).eval()
    for layer in (block.attn.c_proj, block.mlp.c_proj):
        torch.nn.init.zeros_(layer.weight)
        torch.nn.init.zeros_(layer.bias)
    x = torch.randn(2, 8, 32)
    assert torch.allclose(block(x), x)


def test_block_uses_pre_layernorm():
    block = Block(small_config()).eval()
    x = torch.randn(2, 8, 32)
    expected_mid = x + block.attn(block.ln_1(x))
    expected = expected_mid + block.mlp(block.ln_2(expected_mid))
    assert torch.allclose(block(x), expected, atol=1e-6)


# ---- Full model ---------------------------------------------------------------

def test_untrained_loss_is_close_to_random_guessing():
    """At initialisation every character is roughly equally likely,
    so loss should be about ln(vocab_size)."""
    cfg = small_config()
    model = GPT(cfg).eval()
    idx = torch.randint(0, cfg.vocab_size, (4, 16))
    targets = torch.randint(0, cfg.vocab_size, (4, 16))
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(cfg.vocab_size)) < 0.3


def test_model_can_memorise_one_batch():
    """If a model can't overfit a single batch, something is broken."""
    cfg = small_config()
    model = GPT(cfg)
    idx = torch.randint(0, cfg.vocab_size, (4, 16))
    x, y = idx[:, :-1], idx[:, 1:]
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.2


def test_generate_is_deterministic_with_seeded_generator():
    cfg = small_config()
    model = GPT(cfg).eval()
    prompt = torch.zeros((1, 1), dtype=torch.long)
    a = model.generate(prompt, 20, generator=torch.Generator().manual_seed(1))
    b = model.generate(prompt, 20, generator=torch.Generator().manual_seed(1))
    assert a.shape == (1, 21)
    assert torch.equal(a, b)
