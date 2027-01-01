"""A beginner-friendly Byte Pair Encoding (BPE) tokenizer.

This version starts from Unicode characters rather than raw bytes.
"""

import json
import re
from collections import Counter

PAD, UNK, BOS, EOS = "[PAD]", "[UNK]", "[BOS]", "[EOS]"
SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]  # list position = token ID

# A word or punctuation mark (keeping one leading space), or other whitespace.
# Every character matches something, so no text is lost.
CHUNK_PATTERN = re.compile(r" ?\w+| ?[^\w\s]|\s")


def merge_pair(symbols, pair):
    """Replace every adjacent occurrence of pair with one joined symbol."""
    result = []
    i = 0
    while i < len(symbols):
        if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == pair:
            result.append(symbols[i] + symbols[i + 1])
            i += 2
        else:
            result.append(symbols[i])
            i += 1
    return result


class BPETokenizer:
    def __init__(self, vocab_size=500):
        self.vocab_size = vocab_size  # the maximum size
        self.merges = []              # pairs, in the order learned
        self._set_vocab(SPECIAL_TOKENS)

    def _set_vocab(self, tokens):
        self.token_to_id = {token: i for i, token in enumerate(tokens)}
        self.id_to_token = {i: token for i, token in enumerate(tokens)}
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

    def train(self, text):
        """Learn a new vocabulary and merge rules from text."""
        # Count each distinct chunk once, remembering how often it appears.
        chunk_counts = Counter(CHUNK_PATTERN.findall(text))
        words = [(list(chunk), count) for chunk, count in chunk_counts.items()]

        tokens = SPECIAL_TOKENS + sorted(set(text))
        if self.vocab_size < len(tokens):
            raise ValueError(f"vocab_size must be at least {len(tokens)} for this text")
        known = set(tokens)
        merges = []

        while len(tokens) < self.vocab_size:
            pair_counts = Counter()
            for symbols, count in words:
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] += count
            if not pair_counts:
                break

            # Most frequent pair; ties are broken alphabetically.
            best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
            if pair_counts[best] < 2:
                break  # a pair seen once is not worth learning

            merges.append(best)
            words = [(merge_pair(symbols, best), count) for symbols, count in words]
            new_token = best[0] + best[1]
            if new_token not in known:
                tokens.append(new_token)
                known.add(new_token)

        self.merges = merges
        self._set_vocab(tokens)

    def _split_chunk(self, chunk):
        """Apply the learned merges to one chunk, earliest rule first."""
        symbols = list(chunk)
        while len(symbols) > 1:
            best = min(
                zip(symbols, symbols[1:]),
                key=lambda p: self.merge_ranks.get(p, float("inf")),
            )
            if best not in self.merge_ranks:
                break
            symbols = merge_pair(symbols, best)
        return symbols

    def tokenize(self, text):
        return [
            symbol
            for chunk in CHUNK_PATTERN.findall(text)
            for symbol in self._split_chunk(chunk)
        ]

    def encode(self, text, add_special_tokens=False):
        unknown_id = self.token_to_id[UNK]
        ids = [self.token_to_id.get(t, unknown_id) for t in self.tokenize(text)]
        if add_special_tokens:
            ids = [self.token_to_id[BOS]] + ids + [self.token_to_id[EOS]]
        return ids

    def decode(self, ids, skip_special_tokens=True):
        """Join tokens back together. [UNK] is always kept."""
        pieces = []
        for token_id in ids:
            if token_id not in self.id_to_token:
                raise ValueError(f"Unknown token ID: {token_id}")
            token = self.id_to_token[token_id]
            if skip_special_tokens and token in (PAD, BOS, EOS):
                continue
            pieces.append(token)
        return "".join(pieces)

    def save(self, path):
        data = {
            "vocab_size": self.vocab_size,
            "vocab": self.token_to_id,
            "merges": self.merges,
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        vocab = data["vocab"]
        tokens = sorted(vocab, key=vocab.get)
        ids_are_valid = [vocab[t] for t in tokens] == list(range(len(tokens)))
        if not ids_are_valid or tokens[:len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError("Invalid tokenizer vocabulary file")

        tokenizer = cls(vocab_size=data["vocab_size"])
        tokenizer.merges = [tuple(pair) for pair in data["merges"]]  # JSON has no tuples
        tokenizer._set_vocab(tokens)
        return tokenizer