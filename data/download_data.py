"""
Download a balanced Arabic + English text sample for training a bilingual tokenizer
(and, with larger limits, for small-scale pretraining).

Usage:
    pip install datasets
    python download_data.py --mb 50          # ~50 MB per source (good for tokenizer training)
    python download_data.py --mb 2000        # bigger slice for pretraining

Output:
    data/raw/en_fineweb_edu.txt
    data/raw/ar_fineweb2.txt
    data/raw/en_wikipedia.txt
    data/raw/ar_wikipedia.txt

Data is streamed, so nothing is fully downloaded - it stops once each file reaches the size limit.
`data/raw/` is in .gitignore: commit this script, not the data.
"""

import argparse
import os

from datasets import load_dataset

SOURCES = [
    # (output file, HF dataset id, config, split, text field)
    ("en_fineweb_edu.txt", "HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text"),
    ("ar_fineweb2.txt", "HuggingFaceFW/fineweb-2", "arb_Arab", "train", "text"),
    ("en_wikipedia.txt", "wikimedia/wikipedia", "20231101.en", "train", "text"),
    ("ar_wikipedia.txt", "wikimedia/wikipedia", "20231101.ar", "train", "text"),
]


def download(out_path, repo, config, split, field, max_bytes):
    ds = load_dataset(repo, config, split=split, streaming=True)
    written = 0
    docs = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for row in ds:
            text = (row.get(field) or "").strip()
            if not text:
                continue
            chunk = text + "\n\n"
            f.write(chunk)
            written += len(chunk.encode("utf-8"))
            docs += 1
            if written >= max_bytes:
                break
    print(f"{out_path}: {docs:,} docs, {written / 1e6:.1f} MB")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mb", type=int, default=50, help="MB of text per source")
    parser.add_argument("--out", default="data/raw", help="output folder")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    max_bytes = args.mb * 1_000_000
    for fname, repo, config, split, field in SOURCES:
        download(os.path.join(args.out, fname), repo, config, split, field, max_bytes)


if __name__ == "__main__":
    main()
