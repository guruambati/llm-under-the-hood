# Lab 2: Tiny GPT from scratch

> **Status: in progress.** Results below are filled in after the Colab run.

A ~10.8M-parameter character-level transformer trained on TinyStories. I wrote
the attention, MLP, transformer block and the closed-form parameter count
myself. Tokenizer, training loop, tests and plots are supporting scaffolding.

**Interview questions it answers:** What is a parameter? How does pretraining
work? What does attention compute?

## Disclosure

This is a **learning experiment**, not production work. It follows the
structure of Stanford CS336 (Assignment 1, simplified) and the Hugging Face LLM
Course. It uses public data (TinyStories, Eldan & Li 2023, CDLA-Sharing-1.0).
Training ran on a free Google Colab GPU. Nothing here is simulated: every
number below comes from a real run, recorded in `example_output/metrics.json`.

## What I measured

| Metric | Value |
|---|---|
| Parameters (formula = tensor count) | _fill in_ |
| Training steps / tokens seen | _fill in_ |
| Initial → final validation loss | _fill in_ |
| Final validation perplexity (uniform guess = vocab size) | _fill in_ |
| Hardware / wall-clock time | _fill in_ |

![loss curve](example_output/loss_curve.png)

**Sample** (prompt "Once upon a time", temperature 0.8, top-k 40):

```
fill in from example_output/sample.txt
```

## What surprised me

_fill in: 2–4 honest bullets_

## Limits

- Character-level tokens: the model spends capacity learning spelling.
- Trained on the TinyStories validation file only (~20M characters).
- Validation split is the last 10% of the same file, not a separate corpus.
- One seed, one run: no error bars.

## Run it

```bash
pip install -r ../requirements.txt
pytest -rs                       # tests (shapes, causality, parameter formula, reproducibility)
python scripts/download_tinystories.py
python -m tiny_gpt.train --data data/tinystories_valid.txt --out runs/main
```

See [`docs/GUIDE.md`](docs/GUIDE.md) for the build steps.
