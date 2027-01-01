"""Demonstration and quick checks for tokenizer.py."""

import os
import tempfile

from tokenizer import Tokenizer

training_text = """
The octopus is a clever animal. The octopus has eight arms!
Can an octopus learn language? Yes, we think it can.
"""

tokenizer = Tokenizer()
tokenizer.train(training_text)
print("Vocabulary size:", tokenizer.vocab_size)

sentence = "The clever octopus can learn language."
ids = tokenizer.encode(sentence, add_special_tokens=True)
print("Original:", sentence)
print("Tokens:  ", tokenizer.tokenize(sentence))
print("IDs:     ", ids)
print("Decoded: ", tokenizer.decode(ids))
assert tokenizer.decode(ids) == sentence.lower()

unknown = tokenizer.decode(tokenizer.encode("The octopus plays chess."))
print("Unknown words:", unknown)
assert unknown == "the octopus [UNK] [UNK]."

# Save to a temporary folder, load again, and compare.
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "vocab.json")
    tokenizer.save(path)
    loaded = Tokenizer.load(path)
assert loaded.token_to_id == tokenizer.token_to_id
assert loaded.encode(sentence, add_special_tokens=True) == ids

# Punctuation, contractions, hyphens and numbers.
tricky = 'she said, "don\'t stop (the well-known test) at 3.14!"'
checker = Tokenizer()
checker.train(tricky)
assert checker.decode(checker.encode(tricky)) == tricky

print("All checks passed.")