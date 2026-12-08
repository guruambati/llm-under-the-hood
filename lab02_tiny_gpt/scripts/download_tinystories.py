"""Download the TinyStories validation file (~19 MB) for Lab 2.

TinyStories (Eldan & Li, 2023) is a public synthetic dataset of short children's
stories, released on Hugging Face under CDLA-Sharing-1.0. The validation file
alone (~20M characters) is plenty for a 10M-parameter character model.

Usage:  python scripts/download_tinystories.py [--out data/tinystories_valid.txt]
"""

from __future__ import annotations

import argparse
import hashlib
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/tinystories_valid.txt")
    args = p.parse_args()

    out = Path(args.out)
    if out.exists():
        print(f"Already have {out} ({out.stat().st_size / 1e6:.1f} MB)")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL}")
    with urllib.request.urlopen(URL, timeout=120) as resp:  # noqa: S310 (fixed https URL)
        raw = resp.read()
    # Normalise line endings and the story separator so the vocabulary stays small
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("<|endoftext|>", "\n\n")
    out.write_text(text, encoding="utf-8")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    print(f"Saved {out}: {len(text):,} characters, sha256 {digest} (record this in your README)")


if __name__ == "__main__":
    main()
