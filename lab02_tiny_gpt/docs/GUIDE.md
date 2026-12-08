# Lab 2 guide: build a tiny GPT yourself

**Goal:** a ~10.8M-parameter character-level GPT trained on TinyStories, where
*you* wrote the attention, the transformer block and the parameter formula.

**Interview questions this lab answers:** "What is a parameter?" "How does
pretraining work?" "What does attention actually compute?"

**Time:** about 10 hours across the week of Dec 7–13. Every step ends with a
test command. When it's green, move on.

**Who writes what**

| You write | Provided (scaffolding) |
|---|---|
| `CausalSelfAttention` (Step 2) | tokenizer, batching, config |
| `MLP` (Step 3) | `GPT` wrapper, embeddings, generation |
| `Block` (Step 4) | training loop, eval, plots, metrics |
| `count_parameters_formula` (Step 5) | all tests, CI, Colab notebook |

Rule: don't paste in an attention implementation from the internet or from an
AI. Read about it, close the tab, write it from your own understanding. That's
the only way the follow-up interview questions get easy.

---

## Step 0. Setup (20 min)

```bash
cd lab02_tiny_gpt
python -m venv .venv && source .venv/bin/activate
pip install -r ../requirements.txt
pytest -rs
```

You should see **13 passed, 19 skipped**. The skipped list is your TODO list.

## Step 1. Read the scaffolding (1 h)

Read `tiny_gpt/data.py`, then `GPT.forward` in `tiny_gpt/model.py`, then the
for-loop in `tiny_gpt/train.py`. Write answers in your notes (not code):

1. In `get_batch`, why is `y` the same as `x` shifted by one?
2. `GPT.forward` adds `wte(idx) + wpe(pos)`. What would the model lose without `wpe`?
3. The loss at step 0 should be about `ln(vocab_size)`. Why that number?
4. What does `lm_head.weight = self.wte.weight` save, and how many parameters?

Reading: CS336 lecture on the Transformer architecture; Hugging Face LLM
Course chapter 1 ("How do Transformers work?").

## Step 2. Causal self-attention (3 h), the core of the lab

Open `CausalSelfAttention` in `tiny_gpt/model.py`. The docstring lists the
required attributes. Build `forward(x)` in this order, printing shapes as you go:

1. `x` is `(B, T, C)`. Run it through `c_attn` to get `(B, T, 3C)`.
2. Split the last dim into **q, k, v, in that order**, each `(B, T, C)`.
3. Reshape each to `(B, n_head, T, head_size)` where `head_size = C // n_head`.
   (Hint: `view` then `transpose`.)
4. Scores: every query dotted with every key → `(B, n_head, T, T)`.
   Divide by `sqrt(head_size)`. Ask yourself why.
5. **Causal mask:** set scores where the key is *after* the query to `-inf`.
   A lower-triangular matrix (`torch.tril`) is the usual tool. Store it with
   `register_buffer(..., persistent=False)` so it moves to the GPU with the model
   but isn't counted as a parameter.
6. Softmax over the last dim → attention weights. Apply `attn_dropout`.
7. Weights @ v → `(B, n_head, T, head_size)`.
8. Put the heads back side by side → `(B, T, C)`. (`transpose`, then
   `.contiguous().view(...)`.)
9. `c_proj`, then `resid_dropout`. Return.

```bash
pytest tests/test_model.py -k attention -v
```

`test_attention_matches_pytorch_reference` compares your maths with PyTorch's
fused kernel to 5 decimal places. If only that one fails, check steps 2, 3 and 8.

**Checkpoint question:** why −inf before the softmax and not 0 after it?

## Step 3. MLP (30 min)

`c_fc` (C → 4C), GELU, `c_proj` (4C → C), dropout.

```bash
pytest tests/test_model.py -k mlp -v
```

**Checkpoint question:** attention mixes information *between* positions. What
does the MLP do that attention can't?

## Step 4. Transformer block (45 min)

Four attributes, two residual lines (see the docstring). Once this passes, the
whole model exists, so more tests come alive.

```bash
pytest tests/test_model.py -v
```

`test_model_can_memorise_one_batch` is the classic sanity check: a model that
can't overfit 4 sequences has a bug.

**Checkpoint question:** what would happen to gradients in a 6-block model
without the `x + ...` residual connections?

## Step 5. Count the parameters by hand (1.5 h)

First on paper, for the main config (V=128, T=256, d=384, L=6, bias on):

| Piece | Formula | Count |
|---|---|---|
| token embedding `wte` | V × d | |
| position embedding `wpe` | | |
| one `ln_1` (weight + bias) | | |
| one `c_attn` (weight + bias) | | |
| one attention `c_proj` | | |
| one `ln_2` | | |
| one `c_fc` | | |
| one MLP `c_proj` | | |
| **one block total** | | |
| × L blocks | | |
| final `ln_f` | | |
| `lm_head` | (tied!) | |
| **total** | | |

Then simplify one block to the form `a·d² + b·d`. What fraction of the total
sits in the blocks versus the embeddings?

Now code it in `tiny_gpt/params.py`, including `bias=False`.

```bash
pytest tests/test_params.py -v
```

Your formula must match `sum(p.numel())` **exactly** for four configs.
Stretch: `parameter_breakdown()` and a pie chart for your README.

## Step 6. Smoke-train on your laptop (15 min)

```bash
python -m tiny_gpt.train --data sample_data/tiny_sample.txt --preset smoke --out runs/smoke
pytest -rs      # should now be 32 passed, 0 skipped
```

Loss should fall from ~4.0 to ~2.4 in a few seconds. The sample will be
gibberish; that's expected for 0.1M parameters and 4 KB of text.

## Step 7. Real training on Colab (2 h, mostly waiting)

Open `notebooks/lab02_colab.ipynb` in Google Colab, choose
**Runtime → Change runtime type → T4 GPU**, and run the cells. It uploads your
code, runs the tests, downloads TinyStories, and trains the ~10.8M model
(3000 steps). Download `runs/main/` when it's done.

Write down: final validation loss, perplexity, tokens seen
(steps × batch × block size), wall-clock time, GPU.

## Step 8. Write the README (1 h)

Fill in `README.md` in this folder: **what I measured, what surprised me,
limits**. Use your real numbers and your real loss curve. Keep the disclosure
paragraph as is.

## Interview drill (do this out loud)

- "What's a parameter?" Point at a row of your table in Step 5.
- "Walk me through attention." Shapes from Step 2, from memory.
- "How does pretraining work?" The three commented lines in `train.py`.
- "Why does loss start where it does?" About ln(vocab size): uniform guessing.
- "What's perplexity?" exp(loss): roughly how many characters the model is
  still choosing between.
