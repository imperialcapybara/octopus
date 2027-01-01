"""Compare the BPE tokenizer with the word-level tokenizer."""

import os
import tempfile

from bpe_tokenizer import UNK, BPETokenizer
from tokenizer import Tokenizer

training_text = """
The octopus is a clever animal. The octopus has eight arms!
Can an octopus learn language? Yes, we think it can.
A clever learner is learning the language of the sea.
The learners learned that learning takes time.
"""
test_text = "The cleverest octopus relearns languages, doesn't it?"

bpe = BPETokenizer(vocab_size=150)
bpe.train(training_text)
word = Tokenizer(lowercase=False)  # keep case, as BPE does
word.train(training_text)

print("Test text:", test_text)
for name, tok in [("Word-level", word), ("BPE", bpe)]:
    ids = tok.encode(test_text)
    print(f"\n{name}")
    print("  Vocabulary size:", len(tok.token_to_id))
    print("  Token count:    ", len(ids))
    print("  Unknown tokens: ", ids.count(tok.token_to_id[UNK]))
    print("  Tokens:         ", tok.tokenize(test_text))
    print("  Decoded:        ", tok.decode(ids))

# Save, load, and check that behaviour is identical.
samples = [training_text, test_text, "  two  spaces,\ttab\nnewline ", "café 🐙 [PAD]", ""]
with tempfile.TemporaryDirectory() as folder:
    path = os.path.join(folder, "bpe.json")
    bpe.save(path)
    loaded = BPETokenizer.load(path)

assert loaded.merges == bpe.merges
assert loaded.token_to_id == bpe.token_to_id
for text in samples:
    ids = bpe.encode(text, add_special_tokens=True)
    assert loaded.encode(text, add_special_tokens=True) == ids
    assert loaded.decode(ids) == bpe.decode(ids)

# Text made of known characters is recovered exactly.
assert loaded.decode(loaded.encode(training_text)) == training_text
assert loaded.encode("🐙") == [loaded.token_to_id[UNK]]
assert len(loaded.token_to_id) <= 150
print("\nAll checks passed.")