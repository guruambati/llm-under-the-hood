"""Training pipeline tests. The learning-rate tests pass from day one; the
end-to-end smoke run needs your model, so it is a student test."""

import json
from pathlib import Path

import pytest

from tiny_gpt.config import GPTConfig, TrainConfig
from tiny_gpt.train import PRESETS, lr_at, train

SAMPLE = Path(__file__).resolve().parent.parent / "sample_data" / "tiny_sample.txt"


def test_lr_warms_up_then_decays_to_minimum():
    tc = TrainConfig(max_steps=1000, warmup_steps=100, learning_rate=1e-3, min_learning_rate=1e-4)
    assert lr_at(0, tc) == pytest.approx(1e-5)
    assert lr_at(99, tc) == pytest.approx(1e-3)
    assert lr_at(550, tc) == pytest.approx(5.5e-4)
    assert lr_at(1000, tc) == pytest.approx(1e-4)
    assert lr_at(5000, tc) == pytest.approx(1e-4)


def test_lr_never_increases_after_warmup():
    tc = TrainConfig()
    values = [lr_at(s, tc) for s in range(tc.warmup_steps, tc.max_steps)]
    assert all(a >= b for a, b in zip(values, values[1:]))


@pytest.mark.student
def test_smoke_training_run_learns_and_writes_outputs(tmp_path):
    model_kw, train_kw = PRESETS["smoke"]
    text = SAMPLE.read_text(encoding="utf-8")
    m = train(text, GPTConfig(**model_kw), TrainConfig(**{**train_kw, "max_steps": 120}),
              tmp_path, device="cpu", log=lambda *_: None)
    assert m["final_val_loss"] < m["initial_val_loss"] - 0.5
    for name in ("metrics.json", "loss_curve.png", "sample.txt", "tokenizer.json", "model.pt"):
        assert (tmp_path / name).exists(), name
    saved = json.loads((tmp_path / "metrics.json").read_text())
    assert saved["num_parameters"] == m["num_parameters"]


@pytest.mark.student
def test_training_is_reproducible(tmp_path):
    model_kw, train_kw = PRESETS["smoke"]
    text = SAMPLE.read_text(encoding="utf-8")
    runs = [
        train(text, GPTConfig(**model_kw), TrainConfig(**{**train_kw, "max_steps": 30}),
              tmp_path / str(i), device="cpu", log=lambda *_: None)
        for i in range(2)
    ]
    assert runs[0]["history"] == [{**h, "elapsed_s": runs[0]["history"][j]["elapsed_s"]}
                                  for j, h in enumerate(runs[1]["history"])]
