"""Octopus: self-attention and a small Transformer, written in NumPy.

    python transformer.py check                  test the hand-written gradients
    python transformer.py train --layers 1 --heads 1 --no-mlp --out attention.npz
    python transformer.py train                  the full small Transformer
    python transformer.py generate --prompt "The "

Uses the data.npz and bpe.json made by your preparation scripts.
"""
import argparse
import time
import numpy as np

CONTEXT, DIM = 8, 48


# ---------- the model ----------

def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)      # avoids overflow
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def init_model(vocab, layers=2, heads=4, mlp=True, seed=0, dtype=np.float32):
    assert DIM % heads == 0, "heads must divide 48"
    rng = np.random.default_rng(seed)
    p = {}

    def weight(name, rows, cols, std=0.02):
        p[name] = (rng.standard_normal((rows, cols)) * std).astype(dtype)

    def norm(name):
        p[name + "_g"] = np.ones(DIM, dtype)
        p[name + "_b"] = np.zeros(DIM, dtype)

    weight("tok", vocab, DIM)                  # what each token means
    weight("pos", CONTEXT, DIM)                # where it sits
    for i in range(layers):
        norm(f"ln1_{i}")
        for m in ("q", "k", "v", "o"):
            weight(f"{m}_{i}", DIM, DIM, 0.08)
        if mlp:
            norm(f"ln2_{i}")
            weight(f"up_{i}", DIM, 4 * DIM, 0.08)
            weight(f"down_{i}", 4 * DIM, DIM, 0.04)
    norm("lnf")
    weight("out", DIM, vocab)
    p["bias"] = np.zeros(vocab, dtype)
    config = {"layers": layers, "heads": heads, "mlp": mlp}
    return p, config


def norm_forward(p, name, x):
    """Layer norm: give each token's vector mean 0 and variance 1."""
    mean = x.mean(-1, keepdims=True)
    std = np.sqrt(x.var(-1, keepdims=True) + 1e-5)
    z = (x - mean) / std
    return z * p[name + "_g"] + p[name + "_b"], (z, std)


def norm_backward(p, g, name, d, cache):
    z, std = cache
    g[name + "_g"] = (d * z).sum((0, 1))
    g[name + "_b"] = d.sum((0, 1))
    d = d * p[name + "_g"]
    return (d - d.mean(-1, keepdims=True)
            - z * (d * z).mean(-1, keepdims=True)) / std


def split(x, heads):       # (batch, time, DIM) -> (batch, heads, time, size)
    b, t, _ = x.shape
    return x.reshape(b, t, heads, -1).transpose(0, 2, 1, 3)


def join(x):               # the reverse of split
    b, h, t, s = x.shape
    return x.transpose(0, 2, 1, 3).reshape(b, t, h * s)


def forward(p, config, ids):
    t, heads = ids.shape[1], config["heads"]
    scale = 1 / np.sqrt(DIM // heads)
    future = np.triu(np.ones((t, t), bool), 1)   # tokens may not look ahead
    x = p["tok"][ids] + p["pos"][:t]
    caches = []
    for i in range(config["layers"]):
        c = {}
        # Self-attention: each token asks (q), others answer (k), share (v)
        h, c["ln1"] = norm_forward(p, f"ln1_{i}", x)
        q = split(h @ p[f"q_{i}"], heads)
        k = split(h @ p[f"k_{i}"], heads)
        v = split(h @ p[f"v_{i}"], heads)
        scores = q @ k.swapaxes(-1, -2) * scale
        scores = np.where(future, -1e9, scores)
        att = softmax(scores)                    # how much to look at whom
        mixed = join(att @ v)
        c["att"] = (h, q, k, v, att, mixed)
        x = x + mixed @ p[f"o_{i}"]
        # Feed-forward: each token thinks about what it gathered
        if config["mlp"]:
            h2, c["ln2"] = norm_forward(p, f"ln2_{i}", x)
            hidden = np.maximum(h2 @ p[f"up_{i}"], 0)
            c["mlp"] = (h2, hidden)
            x = x + hidden @ p[f"down_{i}"]
        caches.append(c)
    final, lnf = norm_forward(p, "lnf", x)
    logits = final @ p["out"] + p["bias"]
    return logits, (ids, caches, final, lnf)


def loss_and_grads(p, config, ids, targets):
    logits, (ids, caches, final, lnf) = forward(p, config, ids)
    b, t = ids.shape
    heads = config["heads"]
    scale = 1 / np.sqrt(DIM // heads)
    probs = softmax(logits)
    rows, cols = np.indices((b, t))
    loss = -np.log(probs[rows, cols, targets] + 1e-12).mean()

    g = {}
    flat = lambda a: a.reshape(-1, a.shape[-1])
    d = probs
    d[rows, cols, targets] -= 1
    d /= b * t
    g["out"] = flat(final).T @ flat(d)
    g["bias"] = d.sum((0, 1))
    dx = norm_backward(p, g, "lnf", d @ p["out"].T, lnf)

    for i in reversed(range(config["layers"])):
        c = caches[i]
        if config["mlp"]:
            h2, hidden = c["mlp"]
            g[f"down_{i}"] = flat(hidden).T @ flat(dx)
            dh = (dx @ p[f"down_{i}"].T) * (hidden > 0)
            g[f"up_{i}"] = flat(h2).T @ flat(dh)
            dx = dx + norm_backward(p, g, f"ln2_{i}", dh @ p[f"up_{i}"].T,
                                    c["ln2"])
        h, q, k, v, att, mixed = c["att"]
        g[f"o_{i}"] = flat(mixed).T @ flat(dx)
        dmix = split(dx @ p[f"o_{i}"].T, heads)
        dv = att.swapaxes(-1, -2) @ dmix
        datt = dmix @ v.swapaxes(-1, -2)
        ds = att * (datt - (datt * att).sum(-1, keepdims=True))   # softmax
        dq = join(ds @ k * scale)
        dk = join(ds.swapaxes(-1, -2) @ q * scale)
        dv = join(dv)
        dh = 0
        for m, dm in (("q", dq), ("k", dk), ("v", dv)):
            g[f"{m}_{i}"] = flat(h).T @ flat(dm)
            dh = dh + dm @ p[f"{m}_{i}"].T
        dx = dx + norm_backward(p, g, f"ln1_{i}", dh, c["ln1"])

    g["pos"] = np.zeros_like(p["pos"])
    g["pos"][:t] = dx.sum(0)
    g["tok"] = np.zeros_like(p["tok"])
    np.add.at(g["tok"], ids, dx)
    return loss, g


# ---------- data ----------

def load_data(path):
    """Returns {"train": (X, Y), "val": (X, Y)}, where Y is X shifted by one."""
    data = np.load(path)
    out = {}
    for part, words in (("train", ["train"]), ("val", ["val", "valid"])):
        keys = [k for k in data.files if any(w in k.lower() for w in words)]
        arrays = [data[k] for k in keys]
        X = next((a for a in arrays if a.ndim == 2 and a.shape[1] >= CONTEXT), None)
        y = next((a for a in arrays if a.ndim == 1), None)
        if X is not None and y is not None and len(X) == len(y):
            X = X[:, -CONTEXT:]
            Y = np.concatenate([X[:, 1:], y[:, None]], axis=1)
        elif X is None and y is not None:        # one long stream of token ids
            w = np.lib.stride_tricks.sliding_window_view(y, CONTEXT + 1)
            X, Y = w[:, :-1], w[:, 1:]
        else:
            raise SystemExit(f"I don't recognise {path}. Its arrays are: "
                             f"{ {k: data[k].shape for k in data.files} }")
        out[part] = (X, Y)
    return out


def evaluate(p, config, X, Y, limit=5000):
    """Loss for the token after a full context (same task as feed-forward)."""
    pick = np.linspace(0, len(X) - 1, min(limit, len(X))).astype(int)
    total = 0.0
    for s in range(0, len(pick), 256):
        idx = pick[s:s + 256]
        probs = softmax(forward(p, config, X[idx])[0][:, -1])
        total -= np.log(probs[np.arange(len(idx)), Y[idx, -1]] + 1e-12).sum()
    return total / len(pick)


# ---------- commands ----------

def train(args):
    data = load_data(args.data)
    X, Y = data["train"]
    vocab = 1 + int(max(a.max() for pair in data.values() for a in pair))
    p, config = init_model(vocab, args.layers, args.heads, not args.no_mlp)
    print(f"vocabulary {vocab}, parameters {sum(a.size for a in p.values()):,}")
    m = {k: np.zeros_like(a) for k, a in p.items()}      # Adam's memory
    s = {k: np.zeros_like(a) for k, a in p.items()}
    rng = np.random.default_rng(1)
    best, start = float("inf"), time.time()
    for step in range(1, args.steps + 1):
        idx = rng.integers(0, len(X), args.batch)
        loss, g = loss_and_grads(p, config, X[idx], Y[idx])
        lr = args.lr * min(1, step / 500)                 # warm up,
        lr *= 0.55 + 0.45 * np.cos(np.pi * step / args.steps)   # then cool down
        size = np.sqrt(sum((a * a).sum() for a in g.values()))
        clip = min(1.0, 1.0 / (size + 1e-8))
        for k in p:
            grad = g[k] * clip
            m[k] = 0.9 * m[k] + 0.1 * grad
            s[k] = 0.99 * s[k] + 0.01 * grad * grad
            p[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (
                np.sqrt(s[k] / (1 - 0.99 ** step)) + 1e-8)
        if step == 1 or step % 1000 == 0 or step == args.steps:
            val = evaluate(p, config, *data["val"])
            if val < best:
                best = val
                np.savez(args.out, **p, **{"cfg_" + k: v for k, v in config.items()})
            print(f"step {step:6d}  train {loss:.3f}  val {val:.3f}  "
                  f"{time.time() - start:.0f}s", flush=True)
    print(f"\nbest validation loss {best:.3f} "
          f"({args.data}; saved to {args.out})")
    print("Bits per character: multiply the loss by the same tokens-per-character"
          " factor as your feed-forward result.")


def generate(args):
    from bpe_tokenizer import BPETokenizer
    tokenizer = BPETokenizer.load(args.tokenizer)
    saved = np.load(args.out)
    p = {k: saved[k] for k in saved.files if not k.startswith("cfg_")}
    config = {k: saved["cfg_" + k].item() for k in ("layers", "heads", "mlp")}
    ids = list(tokenizer.encode(args.prompt))
    if not ids:
        raise SystemExit("Give a non-empty --prompt")
    rng = np.random.default_rng()
    for _ in range(args.length):
        logits = forward(p, config, np.array([ids[-CONTEXT:]]))[0][0, -1]
        probs = softmax(logits.astype(np.float64) / args.temperature)
        ids.append(int(rng.choice(len(probs), p=probs)))
    print(tokenizer.decode(ids))


def check(args):
    """Compare backprop with slow numerical gradients."""
    rng = np.random.default_rng(0)
    p, config = init_model(20, layers=2, heads=4, dtype=np.float64)
    for k in p:                                   # bigger values, clearer test
        p[k] = p[k] + rng.standard_normal(p[k].shape) * 0.1
    ids, targets = rng.integers(0, 20, (3, CONTEXT)), rng.integers(0, 20, (3, CONTEXT))
    _, g = loss_and_grads(p, config, ids, targets)
    worst = 0.0
    for k, a in p.items():
        for _ in range(4):
            j = tuple(rng.integers(0, n) for n in a.shape)
            if k == "tok":
                j = (ids[0, 0], j[1])
            old = a[j]
            a[j] = old + 1e-5
            up = loss_and_grads(p, config, ids, targets)[0]
            a[j] = old - 1e-5
            down = loss_and_grads(p, config, ids, targets)[0]
            a[j] = old
            num = (up - down) / 2e-5
            worst = max(worst, abs(num - g[k][j]) / max(abs(num) + abs(g[k][j]), 1e-6))
    print(f"largest relative error {worst:.2e}:", "PASS" if worst < 1e-4 else "FAIL")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["check", "train", "generate"])
    ap.add_argument("--data", default="data.npz")
    ap.add_argument("--tokenizer", default="bpe.json")
    ap.add_argument("--out", default="transformer.npz")
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--no-mlp", action="store_true")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--prompt", default="The ")
    ap.add_argument("--length", type=int, default=100)
    ap.add_argument("--temperature", type=float, default=0.8)
    args = ap.parse_args()
    {"train": train, "generate": generate, "check": check}[args.command](args)