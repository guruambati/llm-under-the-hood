"""Scaffolding tests: tokenizer and batching. These pass from day one."""

from pathlib import Path

import pytest
import torch

from tiny_gpt.data import CharTokenizer, get_batch, train_val_split

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "tiny_sample.txt"


def test_roundtrip_is_lossless():
    text = SAMPLE.read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    assert tok.decode(tok.encode(text)) == text


def test_unknown_char_maps_to_id_zero():
    tok = CharTokenizer.from_text("abc")
    assert tok.encode("aZc") == [tok.stoi["a"], 0, tok.stoi["c"]]


def test_vocab_is_small_and_sorted():
    tok = CharTokenizer.from_text("cab cab")
    assert tok.itos[1:] == [" ", "a", "b", "c"]
    assert tok.vocab_size == 5  # 4 chars + UNK


def test_save_and_load(tmp_path):
    tok = CharTokenizer.from_text("hello world")
    tok.save(tmp_path / "tok.json")
    again = CharTokenizer.load(tmp_path / "tok.json")
    assert again.itos == tok.itos


def test_split_is_contiguous_and_complete():
    ids = torch.arange(100)
    train, val = train_val_split(ids, 0.1)
    assert len(train) == 90 and len(val) == 10
    assert torch.equal(torch.cat([train, val]), ids)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.5])
def test_split_rejects_bad_fraction(bad):
    with pytest.raises(ValueError):
        train_val_split(torch.arange(10), bad)


def test_batch_shapes_and_next_token_targets():
    data = torch.arange(1000)
    g = torch.Generator().manual_seed(0)
    x, y = get_batch(data, batch_size=4, block_size=16, generator=g)
    assert x.shape == y.shape == (4, 16)
    # targets are the inputs shifted by one position
    assert torch.equal(y[:, :-1], x[:, 1:])
    assert torch.equal(y[:, -1], x[:, -1] + 1)


def test_batches_are_deterministic_for_same_seed():
    data = torch.arange(1000)
    a = get_batch(data, 4, 16, torch.Generator().manual_seed(7))
    b = get_batch(data, 4, 16, torch.Generator().manual_seed(7))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_batch_rejects_too_little_data():
    with pytest.raises(ValueError):
        get_batch(torch.arange(10), 2, 16, torch.Generator().manual_seed(0))
