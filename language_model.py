"""Step 1 language model: embeddings + one hidden layer, NumPy only.

Run prepare_data.py first, then:
    python language_model.py check      # test the gradients
    python language_model.py train      # train and save language_model.npz
    python language_model.py generate "ROMEO:"
"""

import sys

import numpy as np

from bpe_tokenizer import SPECIAL_TOKENS, BPETokenizer

CONTEXT = 8        # how many previous tokens the model sees
EMBED = 48         # numbers used to describe each token
HIDDEN = 256
BATCH = 128
STEPS = 30_000
LEARNING_RATE = 0.1
MOMENTUM = 0.9
MODEL_FILE = "language_model.npz"


def create_model(vocab_size, rng, dtype=np.float32):
    def random(shape, scale):
        return (rng.standard_normal(shape) * scale).astype(dtype)

    return {
        "E": random((vocab_size, EMBED), 0.1),                          # embeddings
        "W1": random((CONTEXT * EMBED, HIDDEN), np.sqrt(2 / (CONTEXT * EMBED))),
        "b1": np.zeros(HIDDEN, dtype),
        "W2": random((HIDDEN, vocab_size), 0.01),  # small: start almost uniform
        "b2": np.zeros(vocab_size, dtype),
    }


def forward(model, x):
    """x holds token IDs, shape (batch, CONTEXT)."""
    # Look up each token's vector and place them side by side.
    inputs = model["E"][x].reshape(len(x), -1)
    hidden = np.maximum(0, inputs @ model["W1"] + model["b1"])  # ReLU
    scores = hidden @ model["W2"] + model["b2"]

    # Softmax: turn scores into probabilities.
    scores -= scores.max(axis=1, keepdims=True)  # avoids overflow
    probs = np.exp(scores)
    probs /= probs.sum(axis=1, keepdims=True)
    return inputs, hidden, probs


def loss_and_gradients(model, x, y):
    inputs, hidden, probs = forward(model, x)
    rows = np.arange(len(y))
    loss = -np.log(probs[rows, y] + 1e-12).mean()

    # Backpropagation, from the output back to the embeddings.
    d_scores = probs.copy()
    d_scores[rows, y] -= 1
    d_scores /= len(y)

    grads = {"W2": hidden.T @ d_scores, "b2": d_scores.sum(axis=0)}
    d_hidden = (d_scores @ model["W2"].T) * (hidden > 0)
    grads["W1"] = inputs.T @ d_hidden
    grads["b1"] = d_hidden.sum(axis=0)

    d_inputs = (d_hidden @ model["W1"].T).reshape(len(y), CONTEXT, EMBED)
    grads["E"] = np.zeros_like(model["E"])
    np.add.at(grads["E"], x, d_inputs)  # a repeated token adds up its gradients
    return loss, grads


def get_batch(data, starts):
    x = data[starts[:, None] + np.arange(CONTEXT)]
    y = data[starts + CONTEXT]
    return x, y


def evaluate(model, data):
    """Average loss over every position in data."""
    total, count = 0.0, 0
    for first in range(0, len(data) - CONTEXT, 1024):
        starts = np.arange(first, min(first + 1024, len(data) - CONTEXT))
        x, y = get_batch(data, starts)
        probs = forward(model, x)[2]
        total -= np.log(probs[np.arange(len(y)), y] + 1e-12).sum()
        count += len(y)
    return total / count


def check_gradients():
    """Compare backpropagation with a slow numerical estimate."""
    rng = np.random.default_rng(0)
    model = create_model(20, rng, dtype=np.float64)
    model["W2"] *= 50  # larger values make the check more meaningful
    x, y = rng.integers(0, 20, (5, CONTEXT)), rng.integers(0, 20, 5)
    grads = loss_and_gradients(model, x, y)[1]

    for name, weights in model.items():
        # Test the five entries with the largest gradients.
        for flat in np.argsort(np.abs(grads[name]).ravel())[-5:]:
            index = np.unravel_index(flat, weights.shape)
            original = weights[index]
            weights[index] = original + 1e-5
            up = loss_and_gradients(model, x, y)[0]
            weights[index] = original - 1e-5
            down = loss_and_gradients(model, x, y)[0]
            weights[index] = original
            numerical = (up - down) / 2e-5
            assert abs(numerical - grads[name][index]) < 1e-6, name
        print(f"{name}: gradient OK")


def train():
    data = np.load("data.npz")
    train_ids, val_ids = data["train"], data["val"]
    tokenizer = BPETokenizer.load("bpe.json")
    rng = np.random.default_rng(0)
    model = create_model(len(tokenizer.token_to_id), rng)
    velocity = {name: np.zeros_like(w) for name, w in model.items()}
    print(f"Parameters: {sum(w.size for w in model.values()):,}")
    print(f"Starting validation loss: {evaluate(model, val_ids):.3f}")

    for step in range(1, STEPS + 1):
        starts = rng.integers(0, len(train_ids) - CONTEXT, BATCH)
        loss, grads = loss_and_gradients(model, *get_batch(train_ids, starts))
        # Lower the learning rate for the last part of training.
        rate = LEARNING_RATE if step <= STEPS * 0.7 else LEARNING_RATE * 0.1
        for name in model:
            velocity[name] = MOMENTUM * velocity[name] - rate * grads[name]
            model[name] += velocity[name]

        if step % 5000 == 0:
            print(f"step {step:>6}  batch loss {loss:.3f}  "
                  f"validation loss {evaluate(model, val_ids):.3f}", flush=True)

    np.savez(MODEL_FILE, **model)
    print("Saved", MODEL_FILE)


def generate(prompt, length=100, temperature=0.8, seed=None):
    tokenizer = BPETokenizer.load("bpe.json")
    model = dict(np.load(MODEL_FILE))
    rng = np.random.default_rng(seed)

    prompt_ids = tokenizer.encode(prompt)
    # Fill a short prompt with newlines on the left.
    ids = [tokenizer.token_to_id["\n"]] * CONTEXT + prompt_ids
    new_ids = []
    for _ in range(length):
        probs = forward(model, np.array([ids[-CONTEXT:]]))[2][0].astype(np.float64)
        probs[:len(SPECIAL_TOKENS)] = 0  # never generate special tokens
        probs = probs ** (1 / temperature)
        next_id = int(rng.choice(len(probs), p=probs / probs.sum()))
        ids.append(next_id)
        new_ids.append(next_id)
    return prompt + tokenizer.decode(new_ids)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else "train"
    if command == "check":
        check_gradients()
    elif command == "train":
        train()
    elif command == "generate":
        print(generate(sys.argv[2] if len(sys.argv) > 2 else "ROMEO:"))
    else:
        print(__doc__)