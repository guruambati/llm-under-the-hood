# llm-under-the-hood

Small, measured experiments that answer common LLM interview questions with my
own numbers instead of definitions.

> **These are learning experiments**, following Stanford CS336 (Language
> Modeling from Scratch) and the Hugging Face LLM Course, run on public data.
> They are not production work.

| Lab | Question it answers | Status |
|---|---|---|
| [2. Tiny GPT](lab02_tiny_gpt/) | What is a parameter? How does pretraining work? | 🚧 in progress |
| 4. Inference and quantization | How much GPU memory do we need? Is a 4-bit model safe to ship? | planned |
| 1. Tokenizer | Why does the same document cost different amounts on different models? | optional |
| 3. Mini scaling study | Who decides the number of layers, and how? | optional |

Every lab has tests (shapes, formulas, fixed seeds), a plot from a real run,
and a README covering what I measured, what surprised me, and its limits.

## Run the tests

```bash
pip install -r requirements.txt
cd lab02_tiny_gpt && pytest -rs
```
