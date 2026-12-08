"""Step 5: your parameter formula must match the real tensor count exactly."""

import pytest

from tiny_gpt.config import GPTConfig
from tiny_gpt.model import GPT
from tiny_gpt.params import count_parameters_formula

pytestmark = pytest.mark.student

CONFIGS = [
    dict(vocab_size=50, block_size=16, n_layer=1, n_head=2, n_embd=16),
    dict(vocab_size=65, block_size=64, n_layer=4, n_head=4, n_embd=64),
    dict(vocab_size=65, block_size=64, n_layer=4, n_head=4, n_embd=64, bias=False),
    dict(vocab_size=128, block_size=256, n_layer=6, n_head=6, n_embd=384),  # Lab 2 main
]


@pytest.mark.parametrize("cfg", CONFIGS, ids=lambda c: f"L{c['n_layer']}-d{c['n_embd']}-bias{c.get('bias', True)}")
def test_formula_matches_real_count(cfg):
    config = GPTConfig(**cfg)
    assert count_parameters_formula(config) == GPT(config).num_parameters()


def test_main_model_is_about_ten_million():
    n = count_parameters_formula(GPTConfig(vocab_size=128))
    assert 10_000_000 < n < 11_500_000
