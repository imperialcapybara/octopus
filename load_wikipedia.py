"""Download some Wikipedia articles and prepare them for language_model.py.

    pip install datasets
    python load_wikipedia.py                                  # Simple English
    python load_wikipedia.py --config 20231101.en --out wiki_en

Everything goes into its own folder, so earlier datasets are not overwritten.
"""

import argparse
import os
from collections import Counter

import numpy as np

from bpe_tokenizer import UNK, BPETokenizer
from prepare_data import baselines, encode_fast

VOCAB_SIZE = 1000
TOKENIZER_SAMPLE = 1_000_000   # characters used to learn the merges
MAX_CHARACTERS = 150           # rarer characters become [UNK]


def fetch_articles(config, count):
    from datasets import load_dataset  # only needed for downloading

    stream = load_dataset("wikimedia/wikipedia", config,
                          split="train", streaming=True)
    # Shuffle so we don't just get the first (oldest) articles.
    stream = stream.shuffle(seed=0, buffer_size=10_000)
    return [row["text"] for row in stream.take(count)]


def prepare(articles, folder):
    # Keep the last 10% of ARTICLES for validation.
    split = int(len(articles) * 0.9)
    train_text = "\n\n".join(articles[:split])
    val_text = "\n\n".join(articles[split:])

    # Wikipedia has thousands of different characters. Keep the common ones.
    sample = train_text[:TOKENIZER_SAMPLE]
    common = {c for c, _ in Counter(sample).most_common(MAX_CHARACTERS)} | {"\n"}
    sample = "".join(c if c in common else " " for c in sample)

    print("Training the tokenizer (this can take a few minutes)...", flush=True)
    tokenizer = BPETokenizer(vocab_size=VOCAB_SIZE)
    tokenizer.train(sample)

    print("Encoding the articles...", flush=True)
    train_ids = encode_fast(tokenizer, train_text)
    val_ids = encode_fast(tokenizer, val_text)[:100_000]  # keeps evaluation quick

    os.makedirs(folder, exist_ok=True)
    tokenizer.save(os.path.join(folder, "bpe.json"))
    np.savez(os.path.join(folder, "data.npz"), train=train_ids, val=val_ids)

    vocab_size = len(tokenizer.token_to_id)
    unk_share = (val_ids == tokenizer.token_to_id[UNK]).mean()
    unigram, bigram = baselines(train_ids, val_ids, vocab_size)
    print(f"Articles: {len(articles):,}  Vocabulary: {vocab_size}")
    print(f"Tokens: {len(train_ids):,} train, {len(val_ids):,} validation")
    print(f"Unknown tokens in validation: {unk_share:.2%}")
    print(f"Baselines: frequency {unigram:.3f}, bigram {bigram:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="20231101.simple")
    parser.add_argument("--articles", type=int, default=5000)
    parser.add_argument("--out", default="wiki_simple")
    args = parser.parse_args()

    print(f"Downloading {args.articles:,} articles from {args.config}...", flush=True)
    prepare(fetch_articles(args.config, args.articles), args.out)