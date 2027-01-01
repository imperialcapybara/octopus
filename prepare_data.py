"""Turn a text file into token IDs ready for language model training.

Usage:
    python prepare_data.py               # downloads Tiny Shakespeare
    python prepare_data.py my_text.txt   # uses your own UTF-8 text file
"""

import os
import sys
import urllib.request

import numpy as np

from bpe_tokenizer import CHUNK_PATTERN, UNK, BPETokenizer

URL = ("https://raw.githubusercontent.com/karpathy/char-rnn/master/"
       "data/tinyshakespeare/input.txt")
VOCAB_SIZE = 500
TRAIN_FRACTION = 0.9


def encode_fast(tokenizer, text):
    """Same result as tokenizer.encode, but each distinct chunk is done once."""
    cache = {}
    ids = []
    for chunk in CHUNK_PATTERN.findall(text):
        if chunk not in cache:
            cache[chunk] = tokenizer.encode(chunk)
        ids.extend(cache[chunk])
    return np.array(ids, dtype=np.int32)


def get_batch(data, batch_size, context_length, rng):
    """Pick random windows. y is x shifted one token ahead."""
    starts = rng.integers(0, len(data) - context_length, size=batch_size)
    x = np.stack([data[s:s + context_length] for s in starts])
    y = np.stack([data[s + 1:s + context_length + 1] for s in starts])
    return x, y


def baselines(train_ids, val_ids, vocab_size):
    """Validation loss of two counting models, for the neural model to beat."""
    unigram = np.ones(vocab_size)          # start at 1 so nothing has zero chance
    np.add.at(unigram, train_ids, 1)
    unigram /= unigram.sum()

    bigram = np.ones((vocab_size, vocab_size))
    np.add.at(bigram, (train_ids[:-1], train_ids[1:]), 1)
    bigram /= bigram.sum(axis=1, keepdims=True)

    return (-np.log(unigram[val_ids[1:]]).mean(),
            -np.log(bigram[val_ids[:-1], val_ids[1:]]).mean())


def main():
    if len(sys.argv) > 1:
        path = sys.argv[1]
    else:
        path = "input.txt"
        if not os.path.exists(path):
            print("Downloading Tiny Shakespeare...")
            urllib.request.urlretrieve(URL, path)

    with open(path, "r", encoding="utf-8") as file:
        text = file.read()

    # Split first, so the tokenizer never learns from validation text.
    split = int(len(text) * TRAIN_FRACTION)
    train_text, val_text = text[:split], text[split:]

    print("Training the tokenizer...")
    tokenizer = BPETokenizer(vocab_size=VOCAB_SIZE)
    tokenizer.train(train_text)
    tokenizer.save("bpe.json")

    train_ids = encode_fast(tokenizer, train_text)
    val_ids = encode_fast(tokenizer, val_text)
    np.savez("data.npz", train=train_ids, val=val_ids)

    vocab_size = len(tokenizer.token_to_id)
    unk_id = tokenizer.token_to_id[UNK]
    print(f"Characters: {len(text):,}")
    print(f"Vocabulary: {vocab_size}")
    print(f"Tokens: {len(train_ids):,} train, {len(val_ids):,} validation")
    print(f"Characters per token: {len(train_text) / len(train_ids):.2f}")
    print(f"Unknown tokens in validation: {(val_ids == unk_id).sum()}")

    unigram_loss, bigram_loss = baselines(train_ids, val_ids, vocab_size)
    print(f"Baseline loss, token frequency only: {unigram_loss:.3f}")
    print(f"Baseline loss, previous token (bigram): {bigram_loss:.3f}")

    x, y = get_batch(train_ids, 4, 8, np.random.default_rng(0))
    assert np.array_equal(x[:, 1:], y[:, :-1])
    print("Example input: ", repr(tokenizer.decode(x[0].tolist())))
    print("Example target:", repr(tokenizer.decode(y[0].tolist())))

    # Sanity checks: the fast path and the saved tokenizer agree.
    sample = val_text[:5000]
    assert BPETokenizer.load("bpe.json").encode(sample) == encode_fast(tokenizer, sample).tolist()


if __name__ == "__main__":
    main()