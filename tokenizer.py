"""A simple word-level tokenizer using only the standard library."""

import json
import re
from collections import Counter

PAD, UNK, BOS, EOS = "[PAD]", "[UNK]", "[BOS]", "[EOS]"
SPECIAL_TOKENS = [PAD, UNK, BOS, EOS]  # list position = token ID

# Patterns are tried from left to right.
TOKEN_PATTERN = re.compile(
    r"\d+(?:[.,]\d+)+"      # numbers such as 3.14 or 1,000
    r"|\w+(?:['’-]\w+)*"    # words, including don't and well-known
    r"|[^\w\s]"             # any single punctuation mark or symbol
)

NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":", ")", "]", "}", "%", "”"}
NO_SPACE_AFTER = {"(", "[", "{", "$", "“"}


class Tokenizer:
    def __init__(self, lowercase=True):
        self.lowercase = lowercase
        self._set_vocab(SPECIAL_TOKENS)

    def _set_vocab(self, tokens):
        """Build both lookup tables from a list of tokens in ID order."""
        self.token_to_id = {token: i for i, token in enumerate(tokens)}
        self.id_to_token = {i: token for i, token in enumerate(tokens)}

    @property
    def vocab_size(self):
        return len(self.token_to_id)

    def tokenize(self, text):
        """Split text into word and punctuation tokens."""
        if self.lowercase:
            text = text.lower()
        return TOKEN_PATTERN.findall(text)

    def train(self, text):
        """Build a new vocabulary from text, replacing any old one."""
        counts = Counter(self.tokenize(text))
        words = sorted(counts, key=lambda word: (-counts[word], word))
        self._set_vocab(SPECIAL_TOKENS + words)

    def encode(self, text, add_special_tokens=False):
        """Convert text into a list of token IDs."""
        unknown_id = self.token_to_id[UNK]
        ids = [self.token_to_id.get(t, unknown_id) for t in self.tokenize(text)]
        if add_special_tokens:
            ids = [self.token_to_id[BOS]] + ids + [self.token_to_id[EOS]]
        return ids

    def decode(self, ids, skip_special_tokens=True):
        """Convert token IDs back into readable text.

        [UNK] is always kept, so that missing words stay visible.
        """
        pieces = []
        add_space = False        # no space before the first token
        inside_quotes = False    # tracks straight double quotes

        for token_id in ids:
            if token_id not in self.id_to_token:
                raise ValueError(f"Unknown token ID: {token_id}")
            token = self.id_to_token[token_id]

            if skip_special_tokens and token in (PAD, BOS, EOS):
                continue

            space_before = add_space and token not in NO_SPACE_BEFORE
            add_space = token not in NO_SPACE_AFTER

            if token == '"':
                if inside_quotes:
                    space_before = False   # closing quote hugs the word before
                else:
                    add_space = False      # opening quote hugs the word after
                inside_quotes = not inside_quotes

            if space_before:
                pieces.append(" ")
            pieces.append(token)

        return "".join(pieces)

    def save(self, path):
        """Save the settings and vocabulary as JSON."""
        data = {"lowercase": self.lowercase, "vocab": self.token_to_id}
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path):
        """Create a tokenizer from a saved JSON file."""
        with open(path, "r", encoding="utf-8") as file:
            data = json.load(file)

        vocab = data["vocab"]
        tokens = sorted(vocab, key=vocab.get)
        ids_are_valid = [vocab[t] for t in tokens] == list(range(len(tokens)))
        if not ids_are_valid or tokens[:len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise ValueError("Invalid tokenizer vocabulary file")

        tokenizer = cls(lowercase=data["lowercase"])
        tokenizer._set_vocab(tokens)
        return tokenizer