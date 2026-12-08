"""Training loop, evaluation, metrics and plots.

SCAFFOLDING (provided). Read it anyway: the interview question "how does
pretraining work?" is answered by the ~15 lines inside `train()`'s for-loop.

Usage:
    python -m tiny_gpt.train --data data/tinystories_valid.txt --out runs/main
    python -m tiny_gpt.train --data sample_data/tiny_sample.txt --preset smoke --out runs/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from .config import GPTConfig, TrainConfig
from .data import CharTokenizer, get_batch, train_val_split
from .model import GPT

PRESETS: dict[str, tuple[dict, dict]] = {
    # ~10.7M parameters. Takes roughly 15-25 min on a free Colab T4 GPU.
    "main": ({}, {}),
    # Tiny and fast: proves the pipeline works on a laptop CPU in under a minute.
    "smoke": (
        dict(block_size=64, n_layer=2, n_head=2, n_embd=64, dropout=0.0),
        dict(batch_size=16, max_steps=200, eval_every=50, eval_batches=5, warmup_steps=20),
    ),
}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step: int, tc: TrainConfig) -> float:
    """Linear warmup, then cosine decay down to min_learning_rate."""
    if step < tc.warmup_steps:
        return tc.learning_rate * (step + 1) / tc.warmup_steps
    progress = (step - tc.warmup_steps) / max(1, tc.max_steps - tc.warmup_steps)
    progress = min(1.0, progress)
    return tc.min_learning_rate + 0.5 * (1 + math.cos(math.pi * progress)) * (
        tc.learning_rate - tc.min_learning_rate
    )


@torch.no_grad()
def estimate_loss(model, train_ids, val_ids, tc, block_size, device) -> dict[str, float]:
    """Average loss over a fixed set of batches. A fresh seeded generator each
    time means every evaluation sees the same windows, so curves are comparable."""
    model.eval()
    out = {}
    for split, data in (("train", train_ids), ("val", val_ids)):
        g = torch.Generator().manual_seed(tc.seed + 1)
        losses = []
        for _ in range(tc.eval_batches):
            x, y = get_batch(data, tc.batch_size, block_size, g, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def train(
    text: str,
    gc: GPTConfig,
    tc: TrainConfig,
    out_dir: str | Path,
    device: str | None = None,
    sample_prompt: str = "Once upon a time",
    log=print,
) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = device or pick_device()
    torch.manual_seed(tc.seed)

    tok = CharTokenizer.from_text(text)
    gc.vocab_size = tok.vocab_size
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    train_ids, val_ids = train_val_split(ids, 0.1)

    model = GPT(gc).to(device)
    n_params = model.num_parameters()
    log(f"device={device} params={n_params:,} vocab={tok.vocab_size} "
        f"train_tokens={len(train_ids):,} val_tokens={len(val_ids):,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=tc.learning_rate, weight_decay=tc.weight_decay, betas=(0.9, 0.95)
    )
    batch_gen = torch.Generator().manual_seed(tc.seed)
    history: list[dict] = []
    t0 = time.time()

    for step in range(tc.max_steps + 1):
        if step % tc.eval_every == 0 or step == tc.max_steps:
            losses = estimate_loss(model, train_ids, val_ids, tc, gc.block_size, device)
            row = {
                "step": step,
                "train_loss": round(losses["train"], 4),
                "val_loss": round(losses["val"], 4),
                "val_perplexity": round(math.exp(losses["val"]), 3),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(row)
            log(json.dumps(row))
        if step == tc.max_steps:
            break

        # --- one step of pretraining -------------------------------------
        for group in optimizer.param_groups:
            group["lr"] = lr_at(step, tc)
        x, y = get_batch(train_ids, tc.batch_size, gc.block_size, batch_gen, device)
        _, loss = model(x, y)                  # 1. predict the next char everywhere
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                        # 2. how should each parameter move?
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        optimizer.step()                       # 3. move them a little
        # ------------------------------------------------------------------

    model.eval()
    g = torch.Generator(device=device).manual_seed(tc.seed)
    prompt = torch.tensor([tok.encode(sample_prompt)], dtype=torch.long, device=device)
    sample = tok.decode(model.generate(prompt, 300, generator=g)[0].tolist())

    metrics = {
        "num_parameters": n_params,
        "vocab_size": tok.vocab_size,
        "device": device,
        "model_config": asdict(gc),
        "train_config": asdict(tc),
        "initial_val_loss": history[0]["val_loss"],
        "final_val_loss": history[-1]["val_loss"],
        "final_val_perplexity": history[-1]["val_perplexity"],
        "uniform_guess_perplexity": tok.vocab_size,
        "history": history,
        "sample": sample,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out / "sample.txt").write_text(sample, encoding="utf-8")
    tok.save(out / "tokenizer.json")
    torch.save(model.state_dict(), out / "model.pt")
    plot_history(history, out / "loss_curve.png", title=f"Tiny GPT ({n_params/1e6:.1f}M params)")
    log(f"\nSample:\n{sample}\n\nSaved to {out}/")
    return metrics


def plot_history(history: list[dict], path: str | Path, title: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [h["step"] for h in history]
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.plot(steps, [h["train_loss"] for h in history], label="train", color="#2a6fdb", lw=2)
    ax.plot(steps, [h["val_loss"] for h in history], label="validation", color="#e07a1f", lw=2)
    ax.set_xlabel("training step")
    ax.set_ylabel("cross-entropy loss (nats per char)")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the Lab 2 tiny GPT")
    p.add_argument("--data", required=True, help="path to a UTF-8 text file")
    p.add_argument("--out", default="runs/main")
    p.add_argument("--preset", choices=sorted(PRESETS), default="main")
    p.add_argument("--steps", type=int, help="override max_steps")
    p.add_argument("--device", help="cuda / mps / cpu (default: auto)")
    args = p.parse_args(argv)

    model_kw, train_kw = PRESETS[args.preset]
    gc, tc = GPTConfig(**model_kw), TrainConfig(**train_kw)
    if args.steps is not None:
        tc.max_steps = args.steps
    text = Path(args.data).read_text(encoding="utf-8")
    train(text, gc, tc, args.out, device=args.device)


if __name__ == "__main__":
    main()
