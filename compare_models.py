"""Compare models trained on different datasets.

    python compare_models.py . wiki_simple

"." is the current folder (the Shakespeare model).
"""

import math
import os
import sys

import numpy as np

from bpe_tokenizer import BPETokenizer
from language_model import MODEL_FILE, evaluate, generate

PROMPTS = ["The city", "ROMEO:", "In 1990,"]

start_folder = os.getcwd()
for folder in sys.argv[1:] or ["."]:
    os.chdir(os.path.join(start_folder, folder))
    model = dict(np.load(MODEL_FILE))
    val_ids = np.load("data.npz")["val"]
    characters = len(BPETokenizer.load("bpe.json").decode(val_ids.tolist()))
    loss = evaluate(model, val_ids)
    # Vocabularies differ, so compare per character rather than per token.
    bits = loss * len(val_ids) / characters / math.log(2)

    print(f"\n===== {folder} =====")
    print(f"Validation loss {loss:.3f} per token, {bits:.2f} bits per character")
    for prompt in PROMPTS:
        print(f"\n--- {prompt!r} ---")
        print(generate(prompt, length=60, seed=0))